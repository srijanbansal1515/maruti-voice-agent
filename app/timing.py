"""Logs speech start/stop, the transcript, tool calls and how long each stage took."""

from collections.abc import Awaitable, Callable

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection


class TimingObserver(BaseObserver):
    """Watches frames from outside the pipeline, so logging can't slow down or break it."""

    def __init__(self, on_latency: Callable[[int], Awaitable[None]] | None = None):
        # Every processor re-pushes a frame; we only want its first appearance.
        super().__init__(observe_every_push=False)
        self._on_latency = on_latency  # told how long each turn took, in ms
        self._clear_reply()
        self._vad_stop = self._speech_end = None

    def _clear_reply(self):
        self._llm_asked = self._first_token = None

    async def on_push_frame(self, data: FramePushed):
        # Some frames are sent both ways; counting one direction avoids duplicates.
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        frame, now = data.frame, data.timestamp / 1e9  # pipeline clock: ns -> seconds

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad_stop = self._speech_end = None
            logger.info("[VAD] user started speaking")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_stop = now
            # VAD only reports the stop after a silence, so speech really ended earlier.
            self._speech_end = now - frame.stop_secs
            logger.info(f"[VAD] user stopped speaking (after {frame.stop_secs:.1f}s of silence)")
        elif isinstance(frame, InterruptionFrame):
            self._clear_reply()  # any reply in progress was cancelled
        elif isinstance(frame, TranscriptionFrame):
            logger.info(f"[STT] {self._since(self._vad_stop, now)} | {frame.text!r}")
        elif isinstance(frame, LLMContextFrame) and isinstance(data.source, LLMUserAggregator):
            self._llm_asked = now
        elif isinstance(frame, LLMTextFrame) and self._llm_asked is not None:
            logger.info(f"[LLM] {self._since(self._llm_asked, now)} to first token")
            self._llm_asked, self._first_token = None, now
        elif isinstance(frame, FunctionCallInProgressFrame):
            logger.info(f"[TOOL] {frame.function_name} called with {dict(frame.arguments)}")
        elif isinstance(frame, FunctionCallResultFrame):
            logger.info(f"[TOOL] {frame.function_name} returned {str(frame.result)[:400]}")
        elif isinstance(frame, TTSAudioRawFrame) and self._first_token is not None:
            # Includes waiting for the LLM to finish its first sentence.
            logger.info(f"[TTS] {self._since(self._first_token, now)} from first token to audio")
            self._first_token = None
        elif isinstance(frame, BotStartedSpeakingFrame) and self._speech_end is not None:
            took = self._since(self._speech_end, now)
            logger.info(f"[TOTAL] {took} from end of user speech to first audio out")
            if self._on_latency:
                await self._on_latency(round((now - self._speech_end) * 1000))
            self._speech_end = None  # log once per turn

    @staticmethod
    def _since(start: float | None, now: float) -> str:
        return "n/a" if start is None else f"{(now - start) * 1000:.0f} ms"
