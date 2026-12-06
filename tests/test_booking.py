"""Booking tests. "Today" is fixed, and each test gets its own empty database."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from app import catalog, db
from app.prompts import build_system_prompt
from app.tools import booking

TODAY = date(2026, 12, 7)  # a Monday
TUESDAY, SATURDAY, SUNDAY = "2026-12-08", "2026-12-12", "2026-12-13"

DRIVE = dict(
    name="Rahul Sharma", phone="9876543210", city="Pune", model="Swift",
    dealer="Sahyadri Motors", date=TUESDAY, slot="10 AM",
)  # fmt: skip
SERVICE = dict(
    name="Priya Nair", phone="9123456780", registration="KA01AB1234", city="Bengaluru",
    dealer="Lakeview Cars", service_type="periodic service", date=TUESDAY, slot="3 PM",
)  # fmt: skip


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, "today", lambda: TODAY)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()


def rows(table):
    return db._connect().execute(f"SELECT * FROM {table}").fetchall()


def drive(**changes):
    return booking.reserve_test_drive(**{**DRIVE, **changes})


def service(**changes):
    return booking.reserve_service(**{**SERVICE, **changes})


# --- Happy paths ---


def test_book_test_drive():
    result = drive()
    assert result["status"] == "booked"
    assert len(result["booking_id"]) == 6 and result["booking_id"].isdigit()
    assert result["say_booking_id_as"] == ", ".join(result["booking_id"])
    [row] = rows("test_drives")
    assert (row["booking_id"], row["model"], row["slot"], row["status"]) == (
        result["booking_id"], "Swift", "10:00", "confirmed",
    )  # fmt: skip


def test_book_service():
    result = service()
    assert result["status"] == "booked"
    [row] = rows("service_bookings")
    assert (row["registration"], row["service_type"]) == ("KA01AB1234", "periodic service")


def test_spoken_variations_are_understood():
    result = drive(
        phone="+91 98765-43210", city="bangalore", model="wagon r", dealer="Indiranagar", slot="15:00"
    )
    assert result["status"] == "booked"
    [row] = rows("test_drives")
    assert tuple(row[k] for k in ("phone", "city", "model", "dealer", "slot")) == (
        "9876543210", "Bengaluru", "WagonR", "Garden City Motors", "15:00",
    )  # fmt: skip


# --- Validation ---


@pytest.mark.parametrize("phone", ["98765", "1234567890", "98765432101", "abc", ""])
def test_bad_phone(phone):
    result = drive(phone=phone)
    assert result["status"] == "invalid" and "10-digit" in result["message"]


@pytest.mark.parametrize("plate", ["KA01AB12", "1234", "HELLO", ""])
def test_bad_registration(plate):
    result = service(registration=plate)
    assert result["status"] == "invalid" and "registration" in result["message"]


@pytest.mark.parametrize("plate", ["ka 01 ab 1234", "DL3C1234", "MH-12-DE-1433", "22BH1234AA"])
def test_good_registration(plate):
    assert service(registration=plate)["status"] == "booked"


@pytest.mark.parametrize(
    "day", ["2026-12-06", "2026-12-07", "2026-12-22", "tomorrow"],
    ids=["past", "today", "too far", "not a date"],
)  # fmt: skip
def test_bad_date(day):
    result = drive(date=day)
    assert result["status"] == "invalid" and "date" in result["message"]


def test_last_allowed_date():
    assert drive(date="2026-12-21")["status"] == "booked"


@pytest.mark.parametrize(
    "result, hint",
    [
        (lambda: drive(model="Mustang"), "Swift"),
        (lambda: service(service_type="painting"), "periodic service"),
        (lambda: drive(city="Chennai"), "Mumbai"),
        (lambda: drive(dealer="Lakeview Cars"), "Sahyadri Motors"),  # a dealer in another city
        (lambda: drive(slot="sometime"), "10 AM"),
        (lambda: drive(name=""), "name"),
    ],
)
def test_errors_tell_the_agent_what_is_valid(result, hint):
    result = result()
    assert result["status"] == "invalid" and hint in result["message"]


def test_nothing_is_saved_when_invalid():
    drive(phone="123")
    assert rows("test_drives") == []


# --- Slots and double-booking ---


def test_time_that_is_not_offered():
    result = drive(slot="11 AM")
    assert result["status"] == "not_offered" and "10 AM" in result["message"]


def test_sunday_is_closed():
    assert drive(date=SUNDAY)["status"] == "not_offered"
    result = booking.availability("test_drive", "Pune", SUNDAY)
    assert result["status"] == "no_slots" and "Monday 14 December" in result["message"]


def test_slot_cannot_be_double_booked():
    drive()
    result = drive(name="Someone Else", phone="9000000000")
    assert result["status"] == "slot_taken"
    assert "booking_id" not in result
    assert "12 PM" in result["message"] and "Open that day: 12 PM" in result["message"]
    assert len(rows("test_drives")) == 1


def test_two_customers_at_the_same_instant():
    phones = [f"90000000{n:02d}" for n in range(8)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda p: drive(phone=p)["status"], phones))
    assert sorted(results) == ["booked"] + ["slot_taken"] * 7


def test_repeating_a_booking_returns_the_same_id():
    first, second = drive(), drive(name="Rahul Sarma")  # name heard differently
    assert second["status"] == "already_booked"
    assert second["booking_id"] == first["booking_id"]
    assert len(rows("test_drives")) == 1


def test_test_drives_and_services_have_separate_slots():
    shared = dict(city="Pune", dealer="Sahyadri Motors", date=TUESDAY, slot="10 AM")
    assert drive(**shared)["status"] == "booked"
    assert service(**shared)["status"] == "booked"


def test_customer_words_cannot_run_as_sql():
    name = "Bobby'); DROP TABLE test_drives;--"
    assert drive(name=name)["status"] == "booked"
    assert rows("test_drives")[0]["name"] == name


def test_availability_hides_taken_slots():
    drive()
    result = booking.availability("test_drive", "pune", TUESDAY)
    assert result["dealers"] == [
        {"dealer": "Sahyadri Motors", "area": "Kothrud", "slots": ["12 PM", "3 PM", "5 PM"]},
        {"dealer": "Deccan Cars", "area": "Hinjewadi", "slots": ["10 AM", "12 PM", "3 PM", "5 PM"]},
    ]


def test_saturday_has_fewer_slots():
    result = booking.availability("service", "Pune", SATURDAY)
    assert [d["slots"] for d in result["dealers"]] == [["10 AM", "12 PM"], ["12 PM"]]


def test_prompt_contains_the_calendar():
    prompt = build_system_prompt()
    assert "Today is Monday 7 December 2026" in prompt
    assert "Saturday 12 December: 2026-12-12" in prompt
