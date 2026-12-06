"""Builds and runs the voice pipeline for one browser connection."""

from fastapi import WebSocket
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import OutputTransportMessageUrgentFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.workers.runner import WorkerRunner

from app.echo import EchoProcessor
from app.serializer import MIC_RATE, SPEAKER_RATE, BrowserSerializer
from app.timing import TimingObserver
from app.voice import MODELS_DIR, VOICE


async def run_pipeline(websocket: WebSocket, groq_api_key: str) -> None:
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
        # Also report "heard nothing", so a cough doesn't leave us stuck on "thinking".
        push_empty_transcripts=True,
    )
    tts = PiperTTSService(
        download_dir=MODELS_DIR, settings=PiperTTSService.Settings(voice=VOICE)
    )

    # Frames flow through this list in order.
    pipeline = Pipeline(
        [transport.input(), vad, stt, EchoProcessor(), tts, transport.output()]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=MIC_RATE, audio_out_sample_rate=SPEAKER_RATE),
        observers=[TimingObserver()],
        enable_rtvi=False,  # Pipecat's own client protocol; our page doesn't use it
    )

    @transport.event_handler("on_client_connected")
    async def on_connected(_transport, _websocket):
        logger.info("[WS] browser connected")

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(_transport, _websocket):
        logger.info("[WS] browser disconnected")
        await worker.cancel()

    @worker.event_handler("on_pipeline_error")
    async def on_error(_worker, frame):
        logger.error(f"[ERROR] {frame.error}")
        for message in (
            {"type": "error", "text": "Something went wrong. Please try again."},
            {"type": "status", "value": "listening"},
        ):
            await worker.queue_frame(OutputTransportMessageUrgentFrame(message=message))

    # uvicorn already handles Ctrl+C, so Pipecat shouldn't.
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await runner.run()  # returns when the browser disconnects
