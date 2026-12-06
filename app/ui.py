"""Tells the web page what is happening: the status line and the transcript."""

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    LLMContextUserTurnFrame,
    OutputTransportMessageUrgentFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def status(value: str) -> OutputTransportMessageUrgentFrame:
    return OutputTransportMessageUrgentFrame(message={"type": "status", "value": value})


def transcript(role: str, text: str) -> OutputTransportMessageUrgentFrame:
    return OutputTransportMessageUrgentFrame(
        message={"type": "transcript", "role": role, "text": text}
    )


class UIProcessor(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

        if isinstance(frame, (VADUserStartedSpeakingFrame, BotStoppedSpeakingFrame)):
            await self.push_frame(status("listening"))
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self.push_frame(status("thinking"))
        elif isinstance(frame, BotStartedSpeakingFrame):
            await self.push_frame(status("speaking"))
        elif isinstance(frame, LLMContextUserTurnFrame):  # what the user said
            await self.push_frame(transcript("user", frame.text))
        elif isinstance(frame, TTSTextFrame):  # a sentence the bot is about to speak
            await self.push_frame(transcript("bot", frame.text))
