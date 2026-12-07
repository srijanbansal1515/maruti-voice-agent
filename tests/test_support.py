"""Tests for finding a booking and noting callbacks."""

import pytest

from app import db
from app.agent import make_context
from app.events import summarise_result
from app.session import CallSession
from app.tools import support

DRIVE = dict(
    name="Rahul", phone="9876543210", city="Pune", dealer="Deccan Cars",
    date="2026-12-08", slot="10:00", model="Swift",
)  # fmt: skip
SERVICE = dict(
    name="Priya", phone="9123456780", city="Delhi", dealer="Yamuna Cars",
    date="2026-12-09", slot="15:00", registration="KA01AB1234", service_type="AC service",
)  # fmt: skip


@pytest.fixture(autouse=True)
def ids(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    return (
        db.save_booking("test_drives", DRIVE)[1],
        db.save_booking("service_bookings", SERVICE)[1],
    )


def callbacks():
    with db.closing(db._connect()) as connection:
        return [dict(r) for r in connection.execute("SELECT * FROM callbacks")]


# --- Finding a booking ---


def test_phone_and_booking_id(ids):
    result = support.find(CallSession(), "+91 98765 43210", ", ".join(ids[0]))
    assert result["status"] == "booking_found"
    assert result["bookings"] == [
        {
            "type": "test drive", "for": "Swift", "dealer": "Deccan Cars, Pune",
            "date": "Tuesday 8 December", "time": "10 AM", "booking_status": "confirmed",
        }
    ]  # fmt: skip


def test_service_by_booking_id(ids):
    assert support.find(CallSession(), "9123456780", ids[1])["bookings"][0]["type"] == "service"


def test_phone_and_registration():
    result = support.find(CallSession(), "9123456780", registration="ka 01 ab 1234")
    assert result["bookings"][0]["for"] == "AC service"


def test_private_details_are_not_returned(ids):
    text = str(support.find(CallSession(), "9123456780", ids[1]))
    for secret in ("9123456780", "KA01AB1234", "Priya"):
        assert secret not in text


def test_one_detail_is_not_enough(ids):
    assert support.find(CallSession(), "9876543210")["status"] == "need_details"
    assert support.find(CallSession(), "", ids[0])["status"] == "need_details"


def test_both_details_must_belong_to_the_same_booking(ids):
    assert support.find(CallSession(), "9876543210", ids[1])["status"] == "not_found"
    assert support.find(CallSession(), "9876543210", registration="KA01AB1234")["status"] == "not_found"


def test_wrong_phone_and_wrong_id_look_the_same(ids):
    wrong_phone = support.find(CallSession(), "9000000000", ids[0])
    wrong_id = support.find(CallSession(), "9876543210", "199999" if ids[0] != "199999" else "199998")
    assert wrong_phone == wrong_id


def test_guessing_is_stopped(ids):
    session = CallSession()
    for _ in range(support.MAX_LOOKUP_FAILURES):
        result = support.find(session, "9000000000", ids[0])
    assert "advisor" in result["next"]
    # Even the right details don't work any more in this call...
    assert support.find(session, "9876543210", ids[0])["status"] == "not_found"
    # ...but another caller is not affected.
    assert support.find(CallSession(), "9876543210", ids[0])["status"] == "booking_found"


def test_bad_phone_is_explained_and_is_not_a_guess():
    session = CallSession()
    assert support.find(session, "123", "123456")["status"] == "invalid"
    assert session.lookup_failures == 0


# --- Callbacks ---


def test_callback_is_saved():
    result = support.note_callback("Asha Rao", "98765 43210", "Wants the Swift price")
    assert result["status"] == "callback_saved"
    assert "Asha Rao" in result["say"] and "noted your details" in result["say"]
    [row] = callbacks()
    assert (row["phone"], row["reason"], row["status"]) == (
        "9876543210", "Wants the Swift price", "pending",
    )  # fmt: skip


def test_same_callback_is_saved_once():
    for _ in range(2):
        support.note_callback("Asha Rao", "9876543210", "Wants the Swift price")
    assert len(callbacks()) == 1


@pytest.mark.parametrize("name, phone", [("Asha", "12345"), ("", "9876543210")])
def test_bad_callback_is_not_saved(name, phone):
    assert support.note_callback(name, phone, "Price")["status"] == "invalid"
    assert callbacks() == []


# --- Connections to the rest of the app ---


def test_llm_must_send_every_detail():
    tools = {t.name: t for t in make_context().tools.standard_tools}
    assert set(tools["find_booking"].required) == {"phone", "booking_id", "registration_number"}
    assert set(tools["request_callback"].required) == {"name", "phone", "reason"}


def test_page_summaries(ids):
    found = summarise_result(support.find(CallSession(), "9876543210", ids[0]))
    assert found["ok"] and found["summary"] == "1 booking(s) matched"
    assert summarise_result(support.note_callback("Asha", "9876543210", "Price"))["ok"]
