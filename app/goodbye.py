"""Ends the call when the customer says bye.

Plain code decides, not the LLM, so the call reliably ends. There are two cases:
1. Only a goodbye ("Okay thank you, bye"): speak a fixed farewell and hang up.
2. A goodbye with a request ("Yes, book it. Bye"): the LLM handles the request first, and
   we hang up after its reply, if that says goodbye too.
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
from app.prompts import GOODBYE
from app.safety import unanswered
from app.session import CallSession

_BYE = re.compile(r"\b(?:good ?bye|bye)\b")
# Words that suggest the customer still wants something.
_REQUEST = re.compile(
    r"\?|\b(?:yes|yeah|book|confirm|cancel|change|check|call me|callback|want|need|what|when|where"
    r"|which|who|how|why|can|could|would|wait|before|don't|not|also|problem|one more)\b"
)
_MAX_WORDS = 15  # a longer message probably contains more than a goodbye


def says_bye(text: str) -> bool:
    return bool(_BYE.search(text.lower().replace("-", " ")))


def is_only_goodbye(text: str) -> bool:
    text = text.lower().replace("’", "'")
    return says_bye(text) and not _REQUEST.search(text) and len(text.split()) <= _MAX_WORDS


class GoodbyeGuard(FrameProcessor):
    """Sits before the LLM and handles case 1."""

    def __init__(self, session: CallSession, hang_up: Callable[[], Awaitable[None]]):
        super().__init__()
        self._session, self._hang_up = session, hang_up

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._session.ended:
                return  # we have said goodbye, so don't answer anything more
            texts = unanswered(frame.context.get_messages())
            if texts:  # empty when the LLM is only being re-run after a tool
                self._session.customer_said_bye = says_bye(texts[0])
                if is_only_goodbye(texts[0]):
                    logger.info("[CALL] customer said goodbye")
                    self._session.ended = True
                    await self.push_frame(event("ending"))  # the page stops the mic
                    speak = TTSSpeakFrame(GOODBYE)
                    speak.interruptible = False
                    await self.push_frame(speak)
                    await self._hang_up()
                    return
        await self.push_frame(frame, direction)


class GoodbyeWatcher(FrameProcessor):
    """Sits after the LLM and handles case 2."""

    def __init__(self, session: CallSession, hang_up: Callable[[], Awaitable[None]]):
        super().__init__()
        self._session, self._hang_up = session, hang_up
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
            self._used_tool = True  # not finished: the LLM will speak again about the result
        elif isinstance(frame, LLMFullResponseEndFrame):
            both = self._session.customer_said_bye and says_bye(self._reply)
            if both and not self._used_tool and not self._session.ended:
                logger.info("[CALL] customer and assistant both said goodbye")
                self._session.ended = True
                await self.push_frame(event("ending"))
                await self._hang_up()
