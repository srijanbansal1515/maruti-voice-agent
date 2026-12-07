"""Stores bookings in SQLite, a database that is just one file."""

import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "bookings.db"

# Booking IDs are 6 digits; the first says which kind it is, so they never clash.
ID_PREFIX = {"test_drives": "1", "service_bookings": "2"}

_COMMON = """
    id INTEGER PRIMARY KEY,
    booking_id TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    name TEXT NOT NULL,
    phone TEXT NOT NULL,
    city TEXT NOT NULL,
    dealer TEXT NOT NULL,
    date TEXT NOT NULL,
    slot TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'confirmed'
"""

# The unique indexes are what prevent double-booking. SQLite itself refuses a second
# confirmed booking for a slot, even if two customers confirm at the same instant.
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS test_drives ({_COMMON}, model TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS service_bookings
    ({_COMMON}, registration TEXT NOT NULL, service_type TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS callbacks (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    name TEXT NOT NULL,
    phone TEXT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
);
CREATE UNIQUE INDEX IF NOT EXISTS one_test_drive_per_slot
    ON test_drives (dealer, date, slot) WHERE status = 'confirmed';
CREATE UNIQUE INDEX IF NOT EXISTS one_service_per_slot
    ON service_bookings (dealer, date, slot) WHERE status = 'confirmed';
"""


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=5)
    connection.row_factory = sqlite3.Row  # lets us read columns by name
    return connection


def init_db() -> None:
    with closing(_connect()) as db:
        db.executescript(_SCHEMA)


def taken_slots(table: str, dealer: str, date: str) -> set[str]:
    with closing(_connect()) as db:
        rows = db.execute(
            f"SELECT slot FROM {table} WHERE dealer = ? AND date = ? AND status = 'confirmed'",
            (dealer, date),
        )
        return {row["slot"] for row in rows}


def save_booking(table: str, details: dict) -> tuple[str, str | None]:
    """Returns ("booked", id), ("already_booked", id) or ("slot_taken", None)."""
    # Values always go through ? placeholders, so nothing a customer says can run as SQL.
    # Table and column names can't be placeholders; they come only from our own code.
    columns = ["booking_id", "created_at", *details]
    sql = (
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)})"
    )
    with closing(_connect()) as db:
        for _ in range(5):  # more than one try only if a random ID is already used
            booking_id = f"{ID_PREFIX[table]}{secrets.randbelow(100_000):05d}"
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            try:
                with db:  # commits on success, undoes everything on error
                    db.execute(sql, (booking_id, now, *details.values()))
                return "booked", booking_id
            except sqlite3.IntegrityError:
                holder = db.execute(
                    f"SELECT * FROM {table} WHERE dealer = ? AND date = ? AND slot = ?"
                    " AND status = 'confirmed'",
                    (details["dealer"], details["date"], details["slot"]),
                ).fetchone()
                if holder is None:
                    continue  # it was the ID that clashed, not the slot
                # Same customer, same request? Then it's a repeat, not a clash. The name
                # is left out, because speech recognition may spell it differently.
                if all(holder[k] == v for k, v in details.items() if k != "name"):
                    return "already_booked", holder["booking_id"]
                return "slot_taken", None
    raise RuntimeError("could not generate a unique booking ID")


def recent_bookings(limit: int = 10) -> list[dict]:
    """The newest bookings of both kinds. Registration numbers are deliberately left out."""
    common = "booking_id, created_at, name, phone, city, dealer, date, slot, status"
    with closing(_connect()) as db:
        rows = db.execute(
            f"SELECT 'test_drive' AS kind, {common}, model AS item, id FROM test_drives"
            f" UNION ALL SELECT 'service', {common}, service_type, id FROM service_bookings"
            " ORDER BY created_at DESC, id DESC LIMIT ?",
            (limit,),
        )
        return [{k: row[k] for k in row.keys() if k != "id"} for row in rows]


def find_bookings(phone: str, booking_id: str = "", registration: str = "") -> list[dict]:
    """Bookings matching the phone number AND the booking ID or registration. At most 3."""
    common = "city, dealer, date, slot, status"
    if booking_id:
        sql = (
            f"SELECT 'test_drive' AS kind, {common}, model AS item FROM test_drives"
            " WHERE phone = :phone AND booking_id = :booking_id"
            f" UNION ALL SELECT 'service', {common}, service_type FROM service_bookings"
            " WHERE phone = :phone AND booking_id = :booking_id"
        )
    else:
        sql = (
            f"SELECT 'service' AS kind, {common}, service_type AS item FROM service_bookings"
            " WHERE phone = :phone AND registration = :registration ORDER BY date DESC LIMIT 3"
        )
    values = {"phone": phone, "booking_id": booking_id, "registration": registration}
    with closing(_connect()) as db:
        return [dict(row) for row in db.execute(sql, values)]


def save_callback(name: str, phone: str, reason: str) -> None:
    """Note a callback request. The same request twice is saved once."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT INTO callbacks (created_at, name, phone, reason) SELECT ?, ?, ?, ?"
            " WHERE NOT EXISTS (SELECT 1 FROM callbacks WHERE phone = ? AND reason = ?"
            " AND status = 'pending')",
            (now, name, phone, reason, phone, reason),
        )
