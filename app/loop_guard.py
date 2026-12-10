"""Notices when a call is stuck, and gives up politely if it stays stuck.

Plain code decides, not the LLM. It counts as stuck when the customer says the same thing
twice in a row, or the AI gives the same reply twice in a row. Each time we say LOOP_BREAK;
the 4th time in a row, ESCALATION, and we hang up.
"""

import re
from collections.abc import Awaitable, Callable

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    FunctionCallsStartedFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.events import event
from app.prompts import ESCALATION, LOOP_BREAK
from app.safety import unanswered
from app.session import CallSession

ESCALATE_AT = 4
# Short answers like "yes" or "no, it isn't" are often repeated for good reason.
MIN_WORDS = 4


def normalize(text: str) -> str:
    """Lowercase words only, so "Book it!" and "book it" count as the same."""
    text = text.lower().replace("'", "").replace("’", "")  # "isn't" stays one word
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


class LoopGuard(FrameProcessor):
    """Sits before the LLM."""

    def __init__(self, session: CallSession, hang_up: Callable[[], Awaitable[None]]):
        super().__init__()
        self._session, self._hang_up = session, hang_up

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._session.ended:
                return
            texts = unanswered(frame.context.get_messages())
            if texts:  # empty when the LLM is only being re-run after a tool
                if self._stuck(normalize(" ".join(reversed(texts)))):
                    await self._get_unstuck()
                    return
        await self.push_frame(frame, direction)

    def _stuck(self, user: str) -> bool:
        s = self._session
        user_repeated = user == s.last_user and len(user.split()) >= MIN_WORDS
        replies = s.last_replies
        bot_repeated = len(replies) == 2 and replies[0] == replies[1]
        s.last_user = user
        if not (user_repeated or bot_repeated):
            s.repeat_count = 0  # something new
            return False
        s.repeat_count += 1
        s.last_replies = []  # count a repeated reply once, not again every turn
        return True

    async def _get_unstuck(self):
        s = self._session
        if s.repeat_count < ESCALATE_AT:
            logger.info(f"[LOOP] stuck {s.repeat_count} time(s) in a row")
            await self.push_frame(TTSSpeakFrame(LOOP_BREAK))
            return
        logger.info("[LOOP] still stuck, giving up and hanging up")
        s.ended = True
        await self.push_frame(event("ending"))  # the page stops the mic
        speak = TTSSpeakFrame(ESCALATION)
        speak.interruptible = False
        await self.push_frame(speak)
        await self._hang_up()


class LoopWatcher(FrameProcessor):
    """Sits after the LLM, and remembers its last two replies."""

    def __init__(self, session: CallSession):
        super().__init__()
        self._session = session
        self._reply, self._used_tool = "", False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            return
        if isinstance(frame, LLMFullResponseStartFrame):
            self._reply, self._used_tool = "", False
        elif isinstance(frame, LLMTextFrame):
            self._reply += frame.text
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._used_tool = True  # "Let me check" before a tool isn't a real reply
        elif isinstance(frame, LLMFullResponseEndFrame):
            reply = normalize(self._reply)
            if reply and not self._used_tool:
                self._session.last_replies = [*self._session.last_replies, reply][-2:]
