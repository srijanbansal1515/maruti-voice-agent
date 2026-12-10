"""Builds and runs the voice pipeline for one browser connection."""

import asyncio

from fastapi import WebSocket
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.tts_service import TTSService
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app.agent import make_context, make_llm
from app.config import PIPER_LENGTH_SCALE, production
from app.events import ToolEvents, event
from app.goodbye import GoodbyeGuard, GoodbyeWatcher
from app.history import HistoryTrimmer
from app.limits import max_call_seconds
from app.loop_guard import LoopGuard, LoopWatcher
from app.llm_failover import build_chain
from app.prompts import GREETING, NOT_HEARD, TIME_UP
from app.safety import SafetyGuard
from app.serializer import MIC_RATE, SPEAKER_RATE, BrowserSerializer
from app.session import CallSession
from app.timing import TimingObserver
from app.ui import UIProcessor


def make_tts() -> TTSService:
    """The voice. Each import is here because we only want to load the one we use."""
    if production():
        from app.edge_voice import EdgeTTSService

        return EdgeTTSService()
    from pipecat.services.piper.tts import PiperTTSService

    from app.voice import MODELS_DIR, SPEAKER_ID, VOICE

    return PiperTTSService(
        download_dir=MODELS_DIR,
        settings=PiperTTSService.Settings(
            voice=VOICE, speaker_id=SPEAKER_ID, length_scale=PIPER_LENGTH_SCALE
        ),
    )


async def run_pipeline(websocket: WebSocket, groq_api_key: str) -> None:
    async def send(type: str, **details) -> None:
        """Send a message to the web page."""
        await worker.queue_frame(event(type, **details))

    async def hang_up() -> None:
        # Not immediate: Pipecat first finishes everything already queued, like the farewell.
        await worker.stop_when_done()

    session = CallSession()  # this caller's own state
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True, audio_out_enabled=True, serializer=BrowserSerializer()
        ),
    )
    # stop_secs: how long a silence must last before we decide the user is done.
    # Pipecat's default of 0.2s cuts people off mid-sentence; higher feels slower.
    vad = VADProcessor(vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.6)))
    stt = GroqSTTService(
        api_key=groq_api_key,
        settings=GroqSTTService.Settings(model="whisper-large-v3-turbo"),
        ttfs_p99_latency=2.0,  # the longest we normally expect to wait for a transcript
    )
    llm = make_llm(
        await build_chain(),
        on_provider=lambda name, model: send("provider", name=name, model=model),
    )
    tts = make_tts()

    # The aggregators write both sides of the conversation into `context`.
    # The user one also handles barge-in: when VAD hears speech, it interrupts the bot.
    context = make_context()
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                # VAD already waited 0.6s, so answer as soon as the transcript arrives.
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0)]
            ),
            user_turn_stop_timeout=3.0,  # give up on a "turn" that had no words, e.g. a cough
            # Pipecat would ask the LLM to handle that, but Qwen rejects a conversation with
            # no user message yet (a cough during the greeting). We use a fixed line instead.
            empty_user_turn=None,
        ),
    )

    # Frames flow through this list in order.
    pipeline = Pipeline(
        [
            transport.input(),
            vad,
            stt,
            aggregators.user(),
            SafetyGuard(session),
            GoodbyeGuard(session, hang_up),
            LoopGuard(session, hang_up),
            HistoryTrimmer(),
            llm,
            GoodbyeWatcher(session, hang_up),
            LoopWatcher(session),
            ToolEvents(),
            tts,
            UIProcessor(),
            transport.output(),
            # After the speaker, so an interrupted reply isn't saved in full.
            aggregators.assistant(),
        ]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=MIC_RATE, audio_out_sample_rate=SPEAKER_RATE),
        observers=[TimingObserver(on_latency=lambda ms: send("latency", ms=ms))],
        app_resources=session,  # tools receive this as params.app_resources
        enable_rtvi=False,  # Pipecat's own client protocol; our page doesn't use it
    )

    @transport.event_handler("on_client_connected")
    async def on_connected(_transport, _websocket):
        logger.info("[WS] browser connected")
        # A fixed line needs no LLM call, so the greeting is instant.
        await worker.queue_frame(TTSSpeakFrame(GREETING))

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(_transport, _websocket):
        logger.info("[WS] browser disconnected")
        await worker.cancel()

    apologised = False

    @aggregators.user().event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(_aggregator, _strategy, message):
        nonlocal apologised
        if message.content:
            apologised = False
            return
        await send("status", value="listening")  # only noise: leave "thinking"
        if not apologised:  # once in a row, so a noisy room doesn't make the bot nag
            apologised = True
            await worker.queue_frame(TTSSpeakFrame(NOT_HEARD, append_to_context=False))

    @worker.event_handler("on_pipeline_error")
    async def on_error(_worker, frame):
        logger.error(f"[ERROR] {frame.error}")
        await send("error", text="Something went wrong. Please try again.")
        await send("status", value="listening")

    async def limit_call_time() -> None:
        await asyncio.sleep(max_call_seconds())
        if not session.ended:
            logger.info("[CALL] time limit reached")
            session.ended = True
            await send("ending")  # the page stops the mic
            farewell = TTSSpeakFrame(TIME_UP)
            farewell.interruptible = False
            await worker.queue_frame(farewell)
            await hang_up()
        await asyncio.sleep(30)  # time to finish speaking
        await worker.cancel()  # in case something got stuck

    # uvicorn already handles Ctrl+C, so Pipecat shouldn't.
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    timer = asyncio.create_task(limit_call_time())
    try:
        await runner.run()  # returns when the call ends
    finally:
        timer.cancel()
