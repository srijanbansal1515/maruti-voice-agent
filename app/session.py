"""What we remember about one call, besides the conversation itself."""

from dataclasses import dataclass, field


@dataclass
class CallSession:
    # Each browser connection creates its own, so callers never mix.
    turn: int = 0  # how many messages the customer has sent
    hazards: set[str] = field(default_factory=set)  # dangers mentioned so far

    lookup_failures: int = 0  # failed attempts to find a booking

    customer_said_bye: bool = False  # in their latest message
    ended: bool = False  # goodbyes are done, and we are hanging up

    # Stuck conversations (see app/loop_guard.py).
    repeat_count: int = 0  # times in a row it seemed stuck
    last_user: str = ""  # the customer's previous message, normalized
    last_replies: list[str] = field(default_factory=list)  # our last two LLM replies

    # Where we are in troubleshooting. tree is None when it isn't running.
    tree: str | None = None
    node: str | None = None
    unclear: int = 0  # unclear answers in a row
    moved_on_turn: int = -1  # the turn in which we last asked a question
