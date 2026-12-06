"""Translates between WebSocket messages and Pipecat frames.

Binary message = raw audio (16-bit mono PCM). Text message = JSON for the page.
"""

import json

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

MIC_RATE = 16000  # what Silero VAD and Whisper expect
SPEAKER_RATE = 24000


class BrowserSerializer(FrameSerializer):
    async def serialize(self, frame: Frame) -> str | bytes | None:
        """Server -> browser."""
        if isinstance(frame, InterruptionFrame):
            # Barge-in: the browser must drop audio it has already received.
            return json.dumps({"type": "interrupt"})
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return json.dumps(frame.message)
        return None  # other frames are internal to the pipeline

    async def deserialize(self, data: str | bytes) -> Frame | None:
        """Browser -> server. The page only ever sends mic audio."""
        if isinstance(data, bytes):
            return InputAudioRawFrame(audio=data, sample_rate=MIC_RATE, num_channels=1)
        return None
