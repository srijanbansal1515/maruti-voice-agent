"""Stops strangers from using up the free API quota.

The counts are kept in memory, so a restart resets them. That's fine for one small server.
"""

import os
import time
from collections import defaultdict, deque
from collections.abc import Mapping
from urllib.parse import urlsplit

HOUR = 3600


def setting(name: str, default: int) -> int:
    return int(os.getenv(name) or default)


def max_call_seconds() -> int:
    return setting("MAX_CALL_SECONDS", 300)


class CallLimiter:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._active = 0
        self._starts: deque[float] = deque()  # when each recent call began
        self._starts_by_ip: dict[str, deque[float]] = defaultdict(deque)

    def try_start(self, ip: str | None) -> str | None:
        """Returns None if the call may begin, or a sentence saying why not.

        ip is None for the owner's own computer, which has no hourly limit.
        """
        if self._active >= setting("MAX_CONCURRENT_CALLS", 2):
            return "All lines are busy right now. Please try again in a few minutes."
        if ip is not None:
            self._forget_old_calls()
            if len(self._starts_by_ip[ip]) >= setting("CALLS_PER_IP_PER_HOUR", 5):
                return "You have reached the limit of calls for now. Please try again in an hour."
            if len(self._starts) >= setting("CALLS_PER_HOUR", 20):
                return "This demo has reached its limit of calls for now. Please try again later."
            self._starts.append(self._clock())
            self._starts_by_ip[ip].append(self._clock())
        self._active += 1
        return None

    def finish(self) -> None:
        self._active -= 1

    def _forget_old_calls(self) -> None:
        cutoff = self._clock() - HOUR
        for starts in (self._starts, *self._starts_by_ip.values()):
            while starts and starts[0] <= cutoff:
                starts.popleft()
        for ip in [ip for ip, starts in self._starts_by_ip.items() if not starts]:
            del self._starts_by_ip[ip]


LIMITER = CallLimiter()


def caller_ip(headers: Mapping[str, str], socket_ip: str | None) -> str | None:
    """The caller's IP address, or None for someone on this same computer.

    Behind Render or Cloudflare every connection seems to come from their proxy, so we read the
    real address from headers. A determined person could fake X-Forwarded-For, which is why
    there is also a limit on all calls together.
    """
    forwarded = headers.get("cf-connecting-ip") or headers.get("x-forwarded-for", "").split(",")[0]
    if forwarded.strip():
        return forwarded.strip()
    return None if socket_ip in ("127.0.0.1", "::1") else socket_ip or "unknown"


def from_our_page(headers: Mapping[str, str]) -> bool:
    """False if some other website is trying to use our server from a visitor's browser."""
    origin = headers.get("origin")  # browsers always send this for a WebSocket
    return origin is None or urlsplit(origin).netloc.lower() == headers.get("host", "").lower()
