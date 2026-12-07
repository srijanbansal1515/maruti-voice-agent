"""Text-mode evaluation: typed conversations with the real agent, checked by code.

    .venv/bin/python tests/eval/run_eval.py                    # all 10, on Groq
    .venv/bin/python tests/eval/run_eval.py --provider gemini
    .venv/bin/python tests/eval/run_eval.py --provider chain   # as in production
    .venv/bin/python tests/eval/run_eval.py --only 5,9         # just these scenarios

It is the live pipeline with the audio parts (VAD, Whisper, Piper) taken out.
"""

import argparse
import asyncio
import os
import statistics
import sys
import tempfile
import time
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import yaml
from dotenv import load_dotenv
from loguru import logger
from openai import RateLimitError
from pipecat.frames.frames import (
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from app import catalog, db
from app.agent import make_context, make_llm
from app.history import HistoryTrimmer
from app.llm_failover import PROVIDERS, CircuitBreaker, FailoverLLMService, build_chain
from app.prompts import ALL_FAILED, GREETING
from app.safety import SafetyGuard
from app.session import CallSession
from tests.eval.checks import Run, Turn, run_checks

HERE = Path(__file__).resolve().parent
REAL_DB = db.DB_PATH
EVAL_TODAY = date(2026, 12, 7)  # a Monday, so "Saturday" is the same date in every run
TURN_LIMIT = 180  # seconds before we call a turn stuck, including deliberate waiting
# Seconds between LLM calls. Groq allows 8,000 tokens a minute and we use over 2,000 a call.
DELAYS = {"groq": 20.0, "gemini": 5.0, "ollama": 0.0}


class EvalLLM(FailoverLLMService):
    """The live LLM service, plus a pause between calls and one retry on a 429 (too many
    requests). Waiting is added up, so that it can be left out of the reply times."""

    delay: float | None = None  # None = each provider's usual delay
    chain_mode = False  # failing over instead of retrying, like the live app
    last_call = float("-inf")  # shared by all scenarios, as they share one rate limit
    waited = 0.0
    calls = 0

    async def _wait(self, seconds: float):
        if seconds > 0:
            self.waited += seconds
            await asyncio.sleep(seconds)

    async def _stream(self, provider, params):
        for attempt in (1, 2):
            delay = DELAYS[provider.name] if EvalLLM.delay is None else EvalLLM.delay
            await self._wait(EvalLLM.last_call + delay - time.monotonic())
            EvalLLM.last_call = time.monotonic()
            self.calls += 1
            started = False
            try:
                async for chunk in super()._stream(provider, params):
                    started = True
                    yield chunk
                return
            except RateLimitError as e:
                pause = float(e.response.headers.get("retry-after", 20)) + 1
                if EvalLLM.chain_mode or attempt == 2 or started or pause > 90:  # over 90: probably the daily limit
                    raise
                logger.warning(f"[EVAL] rate limited, retrying once in {pause:.0f}s")
                await self._wait(pause)


class TextOutput(FrameProcessor):
    """Stands where the TTS normally is. Collects the reply as text, and notices when the
    agent has finished its turn."""

    def __init__(self):
        super().__init__()
        self.turn = Turn("")
        self.finished = asyncio.Event()
        self._used_tools = False  # did the current LLM response ask for a tool?

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
        elif isinstance(frame, TTSSpeakFrame):
            # A fixed line (greeting, safety message). Pass it on looking like an LLM reply,
            # so it is saved in the conversation, as it is in a live call.
            self.turn.reply += frame.text
            for f in (LLMFullResponseStartFrame(), LLMTextFrame(frame.text), LLMFullResponseEndFrame()):
                await self.push_frame(f)
            self.finished.set()
        else:
            self._note(frame)
            await self.push_frame(frame, direction)
            # A response that used a tool isn't the end: the LLM runs again with the result.
            if isinstance(frame, LLMFullResponseEndFrame) and not self._used_tools:
                self.finished.set()

    def _note(self, frame: Frame):
        if isinstance(frame, LLMFullResponseStartFrame):
            self._used_tools = False
            if self.turn.reply:
                self.turn.reply += " "
        elif isinstance(frame, LLMTextFrame):
            self.turn.reply += frame.text
        elif isinstance(frame, (FunctionCallsStartedFrame, FunctionCallInProgressFrame)):
            self._used_tools = True
        elif isinstance(frame, FunctionCallResultFrame):
            self.turn.tools.append(
                {"name": frame.function_name, "args": dict(frame.arguments), "result": frame.result}
            )


def read_rows(seeded: set[str]) -> dict[str, list[dict]]:
    with db.closing(db._connect()) as connection:
        return {
            table: [
                {**dict(r), "seeded": r["booking_id"] in seeded}
                for r in connection.execute(f"SELECT * FROM {table}")
            ]
            for table in db.ID_PREFIX
        }


class ProviderFailed(Exception):
    """The provider itself failed, which says nothing about how good the agent is."""


async def talk(scenario: dict, provider: str, turns: list[Turn]) -> Run:
    """Hold one scripted conversation. Fills `turns` as it goes, so that a conversation
    that breaks down halfway can still be shown."""
    seeded = set()
    for table, items in scenario.get("seed", {}).items():
        for item in items:
            seeded.add(db.save_booking(table, item)[1])

    output = TextOutput()

    async def on_provider(name, _model):
        output.turn.providers.append(name)

    llm = make_llm(
        await build_chain() if EvalLLM.chain_mode else [PROVIDERS[provider]],
        llm_class=EvalLLM,
        on_provider=on_provider,
        # One bad call shouldn't fail the next. A chain has a backup, so it waits as usual.
        breaker=CircuitBreaker() if EvalLLM.chain_mode else CircuitBreaker(cooldown=0),
    )
    session = CallSession()
    aggregators = LLMContextAggregatorPair(make_context())
    worker = PipelineWorker(
        Pipeline(
            [
                aggregators.user(),
                SafetyGuard(session),
                HistoryTrimmer(),
                llm,
                output,
                aggregators.assistant(),
            ]
        ),
        app_resources=session,
        enable_rtvi=False,
        cancel_on_idle_timeout=False,  # long waits for the rate limit are normal here
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())

    async def exchange(frame: Frame, turn: Turn):
        output.turn = turn
        output.finished.clear()
        start, waited, calls = time.monotonic(), llm.waited, llm.calls
        await worker.queue_frame(frame)
        try:
            async with asyncio.timeout(TURN_LIMIT):
                await output.finished.wait()
        except TimeoutError:
            raise ProviderFailed(f"no reply within {TURN_LIMIT}s") from None
        finally:
            turn.seconds = time.monotonic() - start - (llm.waited - waited)
            turn.llm_calls = llm.calls - calls
        await asyncio.sleep(0.3)  # let Pipecat save the reply in the conversation
        turn.bookings = sum(not r["seeded"] for t in read_rows(seeded).values() for r in t)
        if ALL_FAILED in turn.reply:
            raise ProviderFailed(f"{provider} could not answer (see the log above)")

    try:
        await exchange(TTSSpeakFrame(GREETING), Turn(""))
        for step in scenario["turns"]:
            step = {"say": step} if isinstance(step, str) else step
            for _ in range(step.get("max", 1)):
                turn = Turn(step["say"])
                turns.append(turn)
                message = {"role": "user", "content": turn.user}
                await exchange(LLMMessagesAppendFrame([message], run_llm=True), turn)
                if step.get("repeat_until") in [c["name"] for c in turn.tools]:
                    break
    finally:
        await worker.cancel()
        await asyncio.gather(running, return_exceptions=True)
    return Run(turns, read_rows(seeded))


async def evaluate(scenario: dict, provider: str) -> dict:
    turns: list[Turn] = []
    with tempfile.TemporaryDirectory() as folder:
        db.DB_PATH = Path(folder) / "eval.db"  # a new, empty database for each scenario
        assert db.DB_PATH != REAL_DB
        db.init_db()
        try:
            reasons = run_checks(await talk(scenario, provider, turns), scenario["checks"])
            verdict = "FAIL" if reasons else "PASS"
        except ProviderFailed as e:
            verdict, reasons = "ERROR", [str(e)]
    times = [t.seconds for t in turns] or [0.0]
    return {
        "name": scenario["name"],
        "verdict": verdict,
        "reasons": reasons,
        "turns": turns,
        "median": statistics.median(times),
        "max": max(times),
        "providers": sorted({p for t in turns for p in t.providers}) or ["none (fixed reply)"],
    }


# ---- Reporting ----


def table(results: list[dict]) -> str:
    lines = [
        "| Scenario | Result | Reason if failed | Turns | Median reply | Max reply | Provider |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        reason = "; ".join(r["reasons"]).replace("|", "\\|") or "-"
        lines.append(
            f"| {r['name']} | {r['verdict']} | {reason} | {len(r['turns'])}"
            f" | {r['median']:.1f} s | {r['max']:.1f} s | {', '.join(r['providers'])} |"
        )
    return "\n".join(lines)


def report(results: list[dict], provider: str) -> str:
    passed = sum(r["verdict"] == "PASS" for r in results)
    model = "production chain (Groq, then Gemini)"
    if provider in PROVIDERS:
        model = f"{provider} ({PROVIDERS[provider].model})"
    calls = sum(t.llm_calls for r in results for t in r["turns"])
    parts = [
        "# Evaluation results",
        f"{datetime.now():%d %B %Y, %H:%M}. Provider: {model}."
        f" **{passed} of {len(results)} passed**, using {calls} LLM calls.",
        "Reply time is from the typed message to the complete text reply. It includes tools,"
        " but not speech or rate-limit waiting.",
        table(results),
    ]
    for r in results:
        if r["verdict"] == "PASS":
            continue
        parts.append(f"## {r['verdict']}: {r['name']}")
        parts.append("\n".join(f"- {reason}" for reason in r["reasons"]))
        talk = []
        for number, t in enumerate(r["turns"], start=1):
            talk.append(f"{number}. Customer: {t.user}")
            talk += [f"     [tool] {c['name']} {c['args']} -> {c['result']}" for c in t.tools]
            talk.append(f"   Agent: {' '.join(t.reply.split())}")
        parts.append("```\n" + "\n".join(talk) + "\n```")
    return "\n\n".join(parts) + "\n"


async def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the agent with typed conversations.")
    parser.add_argument("--provider", choices=[*PROVIDERS, "chain"], default="groq")
    parser.add_argument("--delay", type=float, help="seconds between LLM calls")
    parser.add_argument("--only", help="scenario numbers, e.g. 5,9 (results aren't saved)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    EvalLLM.chain_mode = args.provider == "chain"
    if EvalLLM.chain_mode:
        os.environ["APP_ENV"] = "production"
    key = "GROQ_API_KEY" if EvalLLM.chain_mode else PROVIDERS[args.provider].key_env
    if key and not os.getenv(key):
        parser.error(f"{key} is not set in .env")
    logger.remove()
    logger.add(sys.stderr, level="WARNING", format="    {message}")
    EvalLLM.delay = args.delay
    catalog.today = lambda: EVAL_TODAY

    scenarios = yaml.safe_load((HERE / "scenarios.yaml").read_text(encoding="utf-8"))
    if args.only:
        wanted = {n.strip() for n in args.only.split(",")}
        scenarios = [s for s in scenarios if s["name"].split()[0] in wanted]

    results = []
    for scenario in scenarios:
        print(f"Running {scenario['name']}...", flush=True)
        results.append(await evaluate(scenario, args.provider))
        r = results[-1]
        print(f"  {r['verdict']} {'; '.join(r['reasons'])}", flush=True)

    print(f"\n{table(results)}")
    text = report(results, args.provider)
    if args.only:
        print("\n" + text)
    else:
        (HERE / "last_results.md").write_text(text, encoding="utf-8")
        print(f"\nSaved to {HERE / 'last_results.md'}")
    return 0 if all(r["verdict"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
