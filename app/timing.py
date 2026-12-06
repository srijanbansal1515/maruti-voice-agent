"""Logs speech start/stop, the transcript and how long each stage took."""

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    InterruptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection


class TimingObserver(BaseObserver):
    """Watches frames from outside the pipeline, so logging can't slow down or break it."""

    def __init__(self):
        # Every processor re-pushes a frame; we only want its first appearance.
        super().__init__(observe_every_push=False)
        self._stopped = self._transcribed = self._tts_asked = None

    async def on_push_frame(self, data: FramePushed):
        # Some frames are sent both ways; counting one direction avoids duplicates.
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        frame, now = data.frame, data.timestamp / 1e9  # pipeline clock: ns -> seconds

        if isinstance(frame, VADUserStartedSpeakingFrame):
            logger.info("[VAD] user started speaking")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._stopped = now
            logger.info(f"[VAD] user stopped speaking (after {frame.stop_secs:.1f}s of silence)")
        elif isinstance(frame, InterruptionFrame):
            self._tts_asked = None  # that reply was cancelled
        elif isinstance(frame, TranscriptionFrame):
            self._transcribed = now
            logger.info(f"[STT] {self._since(self._stopped, now)} | {frame.text!r}")
        elif isinstance(frame, TTSSpeakFrame):
            self._tts_asked = now
            logger.info(f"[ECHO] {self._since(self._transcribed, now)}")
        elif isinstance(frame, TTSAudioRawFrame) and self._tts_asked is not None:
            logger.info(f"[TTS] {self._since(self._tts_asked, now)} to first audio")
            self._tts_asked = None  # only the first audio chunk matters
        elif isinstance(frame, BotStartedSpeakingFrame):
            logger.info(f"[TOTAL] {self._since(self._stopped, now)} from VAD stop to bot speaking")

    @staticmethod
    def _since(start: float | None, now: float) -> str:
        return "n/a" if start is None else f"{(now - start) * 1000:.0f} ms"
