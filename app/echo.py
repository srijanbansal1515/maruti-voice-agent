"""The bot's "brain" for this step: repeats what the user said. An LLM replaces it later."""

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class EchoProcessor(FrameProcessor):
    def __init__(self):
        super().__init__()
        self._heard: list[str] = []  # pieces of the user's current turn

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            await self._on_transcript(frame)
            return  # used up here; only our reply goes on to TTS

        await self.push_frame(frame, direction)  # always pass other frames along

        if isinstance(frame, VADUserStartedSpeakingFrame):
            # Barge-in: cancels queued speech in TTS, the transport and the browser.
            await self.broadcast_interruption()
            await self._status("listening")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._status("thinking")
        elif isinstance(frame, BotStartedSpeakingFrame):
            await self._status("speaking")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._status("listening")

    async def _on_transcript(self, frame: TranscriptionFrame):
        if frame.text:
            self._heard.append(frame.text)
        # finalized=False means the user is already talking again, so keep
        # this piece and answer once they finish.
        if not frame.finalized:
            return
        text = " ".join(self._heard)
        self._heard.clear()
        if not text:  # VAD fired on a noise and Whisper heard no words
            await self._status("listening")
            return
        reply = f"You said: {text}"
        await self._send({"type": "transcript", "role": "user", "text": text})
        await self._send({"type": "transcript", "role": "bot", "text": reply})
        await self.push_frame(TTSSpeakFrame(reply))

    async def _status(self, value: str):
        await self._send({"type": "status", "value": value})

    async def _send(self, message: dict):
        await self.push_frame(OutputTransportMessageUrgentFrame(message=message))
