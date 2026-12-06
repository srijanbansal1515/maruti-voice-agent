"""Safety check on everything the customer says, BEFORE the LLM sees it.

It uses plain word patterns rather than AI, so the same words always give the same result.
"""

import os
import re

from loguru import logger
from pipecat.frames.frames import Frame, LLMContextFrame, TTSSpeakFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.session import CallSession

SAMPLE_NUMBER = "1800-000-0000"  # placeholder, not a real helpline


def _gap(most: int, *blocked: str) -> str:
    """Up to `most` words in between, none of them `blocked`."""
    skip = rf"(?!(?:{'|'.join(blocked)})\b)" if blocked else ""
    return rf"(?: {skip}[\w']+){{0,{most}}}? "


_FUEL = r"(?:fuel|petrol|diesel|cng|gasoline|(?<!ac )gas)"
_ROAD = r"(?:highway|expressway|motorway|freeway|flyover)"
_STRANDED = (
    r"(?:stuck|stranded|br(?:oke|oken|eak|eaking)(?: ?down)|breakdown|stopped(?! working)"
    r"|stalled|died|won't start|not starting|doesn't start|isn't starting)"
)
_LIGHT = ("lights?", "lamps?", "warning", "symbol", "indicator")
_FAILED = (
    r"(?:fail|fails|failed|failing|failure|gone|dead|not work(?:ing)?|not respond(?:ing)?"
    r"|\w+n't (?:work|respond|stop)(?:ing)?|stopped working|no longer work(?:ing)?"
    r"|to the floor)\b"
)

HAZARDS = {
    "brake failure": [
        rf"\bbrakes?{_gap(4, *_LIGHT)}{_FAILED}",
        r"\b(?:no brakes|lost (?:my |the |all )?brakes?|without brakes)\b",
        r"\bno brake$",
        r"\b(?:car|vehicle|it) (?:won't|isn't|is not|can't|doesn't|will not) stop(?:ping)?\b(?! \w+ing)",
        r"\b(?:can't|cannot|unable to|not able to) stop (?:the|my|this) (?:car|vehicle)\b",
    ],
    "smoke": [r"\bsmok(?:e|ing|y)\b"],
    "fire": [r"\b(?:fire(?! (?:extinguisher|insurance|cover|damage|up))|flames?)\b"],
    "burning smell": [
        r"\bburn(?:ing|t|ed)(?: [\w']+){0,2} (?:smell|odou?r|stink)",
        r"\bsmell\w*(?: [\w']+){0,4} burn",
        r"\b(?:something|car|engine|bonnet|rubber|plastic|wires?|wiring)(?:'s| is)? burning\b"
        rf"(?! (?:a lot|more|too|oil|{_FUEL}))",
    ],
    "fuel leak": [
        rf"\b{_FUEL}(?: [\w']+){{0,4}} (?:leak|drip|spill)",
        rf"\b(?:leak|drip|spill)\w*(?: [\w']+){{0,3}} {_FUEL}\b",
        rf"\bsmell\w*(?: [\w']+){{0,3}} {_FUEL}\b",
        rf"\b{_FUEL} smell",
    ],
    "airbag deployment": [
        rf"\bair ?bags?{_gap(3, 'not', *_LIGHT)}"
        r"(?:deployed|went off|gone off|came out|come out|opened|burst|popped|blew|inflated)\b",
    ],
    "steering lock-up": [
        rf"\bsteering{_gap(4, 'not', *_LIGHT)}(?:lock(?:ed|s|ing)?|jam\w*|stuck|fr[eo]ez\w*|froze|seized)\b",
        rf"\bsteering{_gap(3, *_LIGHT)}(?:won't|can't|doesn't|isn't|not|cannot) (?:turn|mov|respond|work)",
        r"\b(?:can't|cannot|unable to|not able to) (?:steer|(?:turn|move) the steering)\b",
    ],
    "stuck on a highway": [
        rf"\b{_STRANDED}(?: [\w']+){{0,8}} {_ROAD}\b",
        rf"\b{_ROAD}(?: [\w']+){{0,8}} {_STRANDED}\b",
    ],
}

# Dangers where a driver may say it ISN'T happening: "there is no smoke".
# ("No brakes" is the opposite: the danger itself, so brakes aren't here.)
_DENIABLE = {"smoke", "fire", "burning smell", "fuel leak", "airbag deployment"}
_DENIED = re.compile(
    r"(?:\b(?:no|not|never|without)|n't)"
    r"(?: (?:see|seeing|smell|smelling|any|have|having|a|notice|of|on|smoke|fire|or|and|sign|signs))* $"
)
_LEAVE_CAR = {"smoke", "fire", "burning smell", "fuel leak"}


def find_hazards(text: str) -> set[str]:
    found = set()
    # Check each clause alone, so in "no, smoke is coming out" the "no" doesn't cancel "smoke".
    for clause in re.split(r"[.,;:!?]| but ", text.lower().replace("’", "'").replace("-", " ")):
        clause = " ".join(clause.split())
        for hazard, patterns in HAZARDS.items():
            for match in (m for p in patterns for m in re.finditer(p, clause)):
                if hazard in _DENIABLE and _DENIED.search(clause[: match.start()]):
                    continue
                found.add(hazard)
    return found


def roadside_info() -> str:
    number = os.getenv("ROADSIDE_NUMBER") or SAMPLE_NUMBER
    spoken = ", ".join(re.sub(r"\D", "", number))
    return (
        f"The roadside assistance number is {spoken}. "
        "Please note, that is only a sample number for this demo."
    )


def safety_message(hazards: set[str]) -> str:
    parts = [
        "Your safety comes first.",
        "If you are driving, slow down, pull over somewhere safe, and switch on your hazard lights.",
    ]
    if hazards & _LEAVE_CAR:
        parts.append("Switch off the engine, get everyone out, and move well away from the vehicle.")
    elif "stuck on a highway" in hazards:
        parts.append("Keep everyone well away from moving traffic.")
    else:
        parts.append("Once you have stopped, please do not drive any further.")
    parts.append("If anyone is in danger or hurt, call one, one, two now.")
    parts.append(roadside_info())
    return " ".join(parts)


def new_hazards(text: str, session: CallSession) -> set[str]:
    """Dangers not yet mentioned in this call. Remembers them, so we warn once for each."""
    found = find_hazards(text) - session.hazards
    session.hazards |= found
    if found:
        session.tree = session.node = None  # a danger ends any troubleshooting
        logger.warning(f"[SAFETY] {', '.join(sorted(found))} in {text!r}")
    return found


def _unanswered(messages: list) -> list[str]:
    """What the customer has said since the bot last spoke."""
    texts = []
    for message in reversed(messages):
        if message.get("role") != "user":
            break
        if isinstance(message.get("content"), str):
            texts.append(message["content"])
    return texts


class SafetyGuard(FrameProcessor):
    """Sits before the LLM. On danger, speaks the fixed message and skips the LLM."""

    def __init__(self, session: CallSession):
        super().__init__()
        self._session = session

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            # Empty if this is the LLM being re-run to report a tool's result.
            texts = _unanswered(frame.context.get_messages())
            if texts:
                self._session.turn += 1
                # ". " keeps separate messages as separate clauses.
                found = new_hazards(". ".join(reversed(texts)), self._session)
                if found:
                    speak = TTSSpeakFrame(safety_message(found))
                    speak.interruptible = False  # other sounds can't cut it off
                    await self.push_frame(speak)
                    return
        await self.push_frame(frame, direction)
