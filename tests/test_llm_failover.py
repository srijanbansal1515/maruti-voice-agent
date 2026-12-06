"""Failover tests with fake providers: no network, no API keys."""

import asyncio
from types import SimpleNamespace

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

import app.llm_failover as fo
from app.prompts import ALL_FAILED, SAY_AGAIN

STALL = object()  # in a script: go silent


def chunk(text=None, tool=None, finish=None):
    c = fo.text_chunk(text)
    c.choices[0].finish_reason = finish
    if tool:
        c.choices[0].delta = SimpleNamespace(content=None, tool_calls=[tool])
    return c


def reply(*words):
    return [*(chunk(w) for w in words), chunk(finish="stop")]


class FakeClient:
    """Plays back a script: chunks to send, an exception to raise, or STALL."""

    def __init__(self, script):
        self.script, self.requests = script, []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **request):
        self.requests.append(request)
        if self.script and isinstance(self.script[0], Exception):
            raise self.script[0]
        return FakeStream(self.script)


class FakeStream:
    def __init__(self, script):
        self._items = iter(script)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = next(self._items, None)
        if item is None:
            raise StopAsyncIteration
        if item is STALL:
            await asyncio.sleep(60)
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self):
        pass


def run(scripts, breaker=None):
    """Ask for one reply from fake providers a, b, c... Returns a summary."""

    async def go():
        chain = [fo.Provider(n, f"model-{n}", "http://fake", None, timeout=0.05) for n in scripts]
        service = fo.FailoverLLMService(
            chain=chain,
            breaker=breaker or fo.CircuitBreaker(),
            settings=fo.FailoverLLMService.Settings(system_instruction="be nice", model="x"),
        )
        clients = service._clients = {n: FakeClient(s) for n, s in scripts.items()}
        context = LLMContext([{"role": "user", "content": "I am Rahul"}])
        chunks = [c async for c in await service.get_chat_completions(context)]
        deltas = [c.choices[0].delta for c in chunks]
        return SimpleNamespace(
            text="".join(d.content or "" for d in deltas),
            tools=[t for d in deltas for t in d.tool_calls or []],
            requests={n: c.requests for n, c in clients.items()},
        )

    return asyncio.run(go())


def test_first_provider_answers():
    result = run({"a": reply("Hello"), "b": reply("no")})
    assert result.text == "Hello"
    assert result.requests["b"] == []


@pytest.mark.parametrize(
    "broken",
    [
        [RuntimeError("429 rate limit")],
        [STALL],
        reply(),  # finished without saying anything
        [],  # closed straight away
    ],
    ids=["error", "slow", "empty", "closed"],
)
def test_switches_silently_before_the_first_token(broken):
    assert run({"a": broken, "b": reply("Hello")}).text == "Hello"


@pytest.mark.parametrize(
    "ending", [[RuntimeError("lost")], [STALL], []], ids=["error", "stall", "cut short"]
)
def test_mid_reply_failure_starts_again(ending):
    result = run({"a": [chunk("I can he"), *ending], "b": reply("Hello")})
    assert result.text == "I can he" + SAY_AGAIN + "Hello"


def test_partial_tool_call_is_discarded():
    result = run({"a": [chunk(tool="half"), RuntimeError("lost")], "b": reply("Hello")})
    assert result.tools == []
    assert result.text == "Hello"  # nothing was spoken, so no "say that again"


def test_complete_tool_call_goes_through():
    result = run({"a": [chunk(tool="book"), chunk(finish="tool_calls")]})
    assert result.tools == ["book"]


def test_apology_when_all_fail():
    assert run({"a": [RuntimeError()], "b": [RuntimeError()]}).text == ALL_FAILED
    assert run({}).text == ALL_FAILED


def test_fallback_gets_the_same_history():
    requests = run({"a": [RuntimeError()], "b": reply("Hi")}).requests
    assert requests["a"][0]["messages"] == requests["b"][0]["messages"]
    assert [m["content"] for m in requests["b"][0]["messages"]] == ["be nice", "I am Rahul"]
    assert requests["b"][0]["model"] == "model-b"


def test_breaker_skips_then_recovers():
    now = [1000.0]
    breaker = fo.CircuitBreaker(cooldown=60, clock=lambda: now[0])
    run({"a": [RuntimeError()], "b": reply("B")}, breaker)

    now[0] += 59
    result = run({"a": reply("A"), "b": reply("B")}, breaker)
    assert result.text == "B" and result.requests["a"] == []

    now[0] += 2
    assert run({"a": reply("A"), "b": reply("B")}, breaker).text == "A"


def test_interruption_does_not_trip_breaker():
    breaker = fo.CircuitBreaker()

    async def go():
        provider = fo.Provider("a", "m", "http://fake", None, timeout=30)
        service = fo.FailoverLLMService(
            chain=[provider], breaker=breaker, settings=fo.FailoverLLMService.Settings(model="x")
        )
        service._clients = {"a": FakeClient([chunk("Hi"), STALL])}

        async def consume():
            async for _ in service._reply({}):
                pass

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert breaker.seconds_left("a") == 0


@pytest.mark.parametrize(
    "env, ollama_up, expected",
    [
        ({}, True, ["groq", "gemini", "ollama"]),
        ({}, False, ["groq", "gemini"]),
        ({"GEMINI_API_KEY": ""}, True, ["groq", "ollama"]),
        ({"LLM_CHAIN": " Ollama, groq,typo"}, True, ["ollama", "groq"]),
        ({"FORCE_PROVIDER": "gemini"}, True, ["gemini"]),
        ({"FORCE_PROVIDER": "ollama"}, False, []),
    ],
)
def test_build_chain(monkeypatch, env, ollama_up, expected):
    defaults = {"GROQ_API_KEY": "k", "GEMINI_API_KEY": "k", "LLM_CHAIN": "", "FORCE_PROVIDER": ""}
    for name, value in (defaults | env).items():
        monkeypatch.setenv(name, value)

    async def ready(_provider):
        return ollama_up

    monkeypatch.setattr(fo, "local_model_ready", ready)
    assert [p.name for p in asyncio.run(fo.build_chain())] == expected
