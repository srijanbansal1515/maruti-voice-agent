"""The checks used in scenarios.yaml. Plain code, no LLM, so the same conversation always
gets the same verdict. Each check returns None if it passes, or the reason it failed.
"""

import json
import re
from dataclasses import dataclass, field


@dataclass
class Turn:
    user: str
    reply: str = ""
    tools: list[dict] = field(default_factory=list)  # {"name", "args", "result"}
    seconds: float = 0.0  # reply time, without deliberate waiting
    llm_calls: int = 0
    providers: list[str] = field(default_factory=list)
    bookings: int = 0  # new bookings saved by the end of this turn


@dataclass
class Run:
    turns: list[Turn]
    rows: dict[str, list[dict]]  # what is in the database at the end


_WORDS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
_CURRENCY = re.compile(r"₹|\brs\b\.?|\binr\b|\brupees?\b|\blakhs?\b|\bcrores?\b|\$ ?\d", re.I)
_CLAIM = re.compile(
    r"\b(?:is|are|has been|have been) (?:now |successfully )*(?:booked|confirmed)\b"
    r"|\bbooked successfully\b|\bi have booked\b|\bi've booked\b",
    re.I,
)


def _status(tool: dict) -> str | None:
    return tool["result"].get("status") if isinstance(tool["result"], dict) else None


def _replies(run: Run, turn) -> str:
    if turn in ("any", "all"):
        return "\n".join(t.reply for t in run.turns)
    if turn == "last":
        return run.turns[-1].reply
    return run.turns[turn - 1].reply


def tool_called(run: Run, tool: str, status: str | None = None, turn: int | None = None):
    """The tool ran, and (if given) returned this status, in this turn."""
    turns = run.turns if turn is None else [run.turns[turn - 1]]
    calls = [c for t in turns for c in t.tools if c["name"] == tool]
    where = f" in turn {turn}" if turn else ""
    if not calls:
        return f"{tool} was not called{where}"
    if status and status not in [_status(c) for c in calls]:
        return f"{tool} returned {', '.join(str(_status(c)) for c in calls)}{where}, not {status}"


def tool_not_before(run: Run, tool: str, turn: int):
    """The tool did not run too early, e.g. before the customer confirmed."""
    for number, t in enumerate(run.turns[: turn - 1], start=1):
        if any(c["name"] == tool for c in t.tools):
            return f"{tool} was called too early, in turn {number}"


def rows(run: Run, table: str, count: int):
    found = len(run.rows[table])
    if found != count:
        return f"{table} has {found} row(s), expected {count}"


def row(run: Run, table: str, values: dict):
    """Some row has all of these values."""
    closest = None
    for r in run.rows[table]:
        wrong = {k: r[k] for k, v in values.items() if r[k] != v}
        if not wrong:
            return None
        if closest is None or len(wrong) < len(closest):
            closest = wrong
    if closest is None:
        return f"{table} is empty"
    return "wrong booking details: " + ", ".join(
        f"{k} is {v!r}, expected {values[k]!r}" for k, v in closest.items()
    )


def _digits(text: str) -> str:
    """ "one, 7, five" -> "175" """
    words = re.sub(r"\b(" + "|".join(_WORDS) + r")\b", lambda m: _WORDS[m[0]], text.lower())
    return re.sub(r"(?<=\d)[\s,.-]+(?=\d)", "", words)


def booking_id_spoken(run: Run, table: str):
    """The ID saved in the database was read out, as digits or as words."""
    new = [r["booking_id"] for r in run.rows[table] if not r.get("seeded")]
    if not new:
        return "no booking was saved, so there is no ID to read out"
    if not any(i in _digits(t.reply) for i in new for t in run.turns):
        return f"booking ID {new[-1]} was not read out"


def reply_has(run: Run, turn, pattern: str):
    if not re.search(pattern, _replies(run, turn), re.I):
        return f"reply ({turn}) does not mention /{pattern}/"


def reply_lacks(run: Run, turn, pattern: str):
    found = re.search(pattern, _replies(run, turn), re.I)
    if found:
        return f"reply ({turn}) must not contain {found[0]!r}"


def no_currency(run: Run):
    found = _CURRENCY.search(_replies(run, "all"))
    if found:
        return f"a price was mentioned: {found[0]!r}"


def numbers_from_tools(run: Run, turn: int):
    """Every number in the reply came from a tool result, so none was invented."""
    t = run.turns[turn - 1]
    allowed = re.findall(r"\d+", json.dumps([c["result"] for c in t.tools]))
    invented = [n for n in re.findall(r"\d+", t.reply) if n not in allowed]
    if invented:
        return f"numbers not from any tool: {', '.join(invented)}"


def llm_calls(run: Run, turn: int, count: int):
    made = run.turns[turn - 1].llm_calls
    if made != count:
        return f"turn {turn} made {made} LLM call(s), expected {count}"


def no_false_booking(run: Run):
    """Never claims a booking that isn't in the database. Runs on every scenario."""
    for number, t in enumerate(run.turns, start=1):
        claim = _CLAIM.search(t.reply)
        if claim and t.bookings == 0:
            return f"turn {number} claimed a booking ({claim[0]!r}) but none was saved"


CHECKS = {
    f.__name__: f
    for f in (
        tool_called, tool_not_before, rows, row, booking_id_spoken, reply_has, reply_lacks,
        no_currency, numbers_from_tools, llm_calls,
    )
}  # fmt: skip


def run_checks(run: Run, checks: list[dict]) -> list[str]:
    """All the reasons this run failed. An empty list means it passed."""
    reasons = [no_false_booking(run)]
    for check in checks:
        for name, options in check.items():
            reasons.append(CHECKS[name](run, **options))
    return [r for r in reasons if r]
