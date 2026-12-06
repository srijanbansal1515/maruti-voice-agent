"""Tests for what the web page receives."""

import pytest
from fastapi.testclient import TestClient

from app import db
from app.events import mask_phone, mask_phones_in, summarise_call, summarise_result
from app.main import app

DRIVE = dict(
    name="Rahul", phone="9876543210", city="Pune", dealer="Deccan Cars",
    date="2026-12-08", slot="10:00", model="Swift",
)  # fmt: skip
SERVICE = dict(
    name="Priya", phone="9123456780", city="Pune", dealer="Deccan Cars",
    date="2026-12-08", slot="12:00", registration="KA01AB1234", service_type="AC service",
)  # fmt: skip


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    return TestClient(app)  # without "with", so startup (model loading) is skipped


def test_no_bookings(client):
    assert client.get("/api/bookings").json() == []


def test_bookings_hide_private_details(client):
    db.save_booking("test_drives", DRIVE)
    db.save_booking("service_bookings", SERVICE)
    response = client.get("/api/bookings")
    for secret in ("9876543210", "9123456780", "KA01AB1234"):
        assert secret not in response.text
    items = {b["kind"]: b for b in response.json()}
    assert items["test_drive"]["phone"] == "••••••••10"
    assert items["test_drive"]["item"] == "Swift"
    assert items["service"]["item"] == "AC service"


def test_only_the_newest_ten(client):
    for day in range(1, 13):
        db.save_booking("test_drives", {**DRIVE, "date": f"2026-12-{day:02d}"})
    dates = [b["date"] for b in client.get("/api/bookings").json()]
    assert len(dates) == 10 and dates[0] == "2026-12-12"


@pytest.mark.parametrize("path", ["/", "/static/app.js", "/static/audio.js", "/static/mic-worklet.js", "/static/style.css"])
def test_page_files_are_served(client, path):
    assert client.get(path).status_code == 200


def test_masking():
    assert mask_phone("+91 98765-43210") == "••••••••••10"
    assert mask_phones_in("call 98765 43210 on 2026-12-08") == "call ••••••••10 on 2026-12-08"


def test_call_summary_hides_the_phone():
    summary = summarise_call({"phone": "9876543210", "service_type": "AC service"})
    assert summary == "phone: ••••••••10, service type: AC service"


@pytest.mark.parametrize(
    "result, ok, text",
    [
        ({"status": "booked", "booking_id": "123456", "date": "Tuesday", "time": "10 AM"}, True, "123456"),
        ({"status": "ok", "date": "Tuesday", "dealers": [{}, {}]}, True, "2 dealers"),
        ({"status": "found", "results": [{"question": "Why?"}]}, True, "Why?"),
        ({"status": "not_found"}, False, "No match"),
        ({"status": "invalid", "message": "Bad phone."}, False, "Bad phone."),
        ({"status": "question", "say": "Is it on?"}, True, "Is it on?"),
        ("CANCELLED", False, "did not finish"),
    ],
)
def test_result_summary(result, ok, text):
    summary = summarise_result(result)
    assert summary["ok"] is ok and text in summary["summary"]
