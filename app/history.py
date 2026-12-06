"""Keeps the conversation short, so each LLM call stays fast and cheap."""

from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# A booking takes 10 to 12 turns; forgetting the start would lose the customer's details.
MAX_TURNS = 20


def keep_last_turns(messages: list, max_turns: int = MAX_TURNS) -> list:
    """A turn is a user message plus everything up to the next user message."""
    starts = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(starts) <= max_turns:
        return list(messages)
    return messages[starts[-max_turns] :]


class HistoryTrimmer(FrameProcessor):
    """Sits just before the LLM. An LLMContextFrame means "answer this conversation now"."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            frame.context.transform_messages(keep_last_turns)
        await self.push_frame(frame, direction)
