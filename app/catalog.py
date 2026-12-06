"""What can be booked: dealers, models, service types, dates and time slots."""

import difflib
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

_data = json.loads(
    (Path(__file__).resolve().parent.parent / "data" / "dealers.json").read_text(encoding="utf-8")
)
DEALERS: list[dict] = _data["dealers"]
MODELS: list[str] = _data["models"]
SERVICE_TYPES: list[str] = _data["service_types"]
CITIES: list[str] = sorted({d["city"] for d in DEALERS})
DAYS_AHEAD = 14


def today() -> date:
    """Today in India, wherever the server happens to run."""
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()


def bookable_dates() -> list[date]:
    return [today() + timedelta(days=n) for n in range(1, DAYS_AHEAD + 1)]


def _simplify(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def best_match(text: str, options: list[str]) -> str | None:
    """Forgive small differences in speech: "wagon r" -> "WagonR", "Vitara" -> "Grand Vitara"."""
    wanted = _simplify(text)
    if len(wanted) < 2:
        return None
    simple = {_simplify(o): o for o in options}
    if wanted in simple:
        return simple[wanted]
    partial = [o for s, o in simple.items() if wanted in s or s in wanted]
    if len(partial) == 1:
        return partial[0]
    close = difflib.get_close_matches(wanted, simple, n=1, cutoff=0.75)
    return simple[close[0]] if close else None


def match_city(text: str) -> str | None:
    found = best_match(text, CITIES + list(_data["city_aliases"]))
    return _data["city_aliases"].get(found, found)


def dealers_in(city: str) -> list[dict]:
    return [d for d in DEALERS if d["city"] == city]


def match_dealer(text: str, city: str) -> dict | None:
    """Customers may use the dealer's name, its area, or both."""
    dealers = dealers_in(city)
    for label in (lambda d: d["name"], lambda d: d["area"]):
        found = best_match(text, [label(d) for d in dealers])
        if found:
            return next(d for d in dealers if label(d) == found)
    return None


def slots_on(dealer: dict, day: date) -> list[str]:
    """All of a dealer's slots that day, before removing booked ones."""
    if day.weekday() == 6:  # Sunday
        return []
    return dealer["saturday_slots"] if day.weekday() == 5 else dealer["weekday_slots"]


def parse_slot(text: str) -> str | None:
    """Turn "10 AM", "3 pm" or "15:00" into "15:00" style."""
    found = re.fullmatch(r"\s*(\d{1,2})(?::(\d{2}))?(?::00)?\s*([ap])?\.?\s*(?:m\.?)?\s*", text.lower())
    if not found:
        return None
    hour, minute, half = int(found[1]), int(found[2] or 0), found[3]
    if half == "p" and hour < 12:
        hour += 12
    elif half == "a" and hour == 12:
        hour = 0
    elif half is None and hour < 8:
        hour += 12  # nobody books a 3 in the morning test drive
    return f"{hour:02d}:{minute:02d}" if hour < 24 and minute < 60 else None


def spoken_slot(slot: str) -> str:
    """ "15:00" -> "3 PM" """
    hour = int(slot[:2])
    return f"{hour % 12 or 12} {'PM' if hour >= 12 else 'AM'}"


def spoken_date(day: date) -> str:
    return f"{day:%A} {day.day} {day:%B}"
