"""Tests of the evaluation's own checks: each must pass good runs AND catch bad ones."""

from pathlib import Path

import pytest
import yaml

from tests.eval.checks import CHECKS, Run, Turn, run_checks

ROW = {"booking_id": "175120", "model": "Swift", "slot": "10:00"}


def run(reply="", tools=(), rows=(), bookings=0, llm_calls=1):
    turn = Turn("hi", reply, list(tools), llm_calls=llm_calls, bookings=bookings)
    return Run([turn], {"test_drives": list(rows), "service_bookings": []})


def tool(name, **result):
    return {"name": name, "args": {}, "result": result}


BOOKED = run("Done", [tool("book_test_drive", status="booked")], [ROW], bookings=1)
FAQ = tool("search_faq", status="found", results=[{"answer": "Every 12 months"}])

GOOD_AND_BAD = [
    ("tool_called", {"tool": "book_test_drive", "status": "booked"}, BOOKED, run()),
    ("tool_called", {"tool": "book_test_drive", "status": "invalid"},
     run(tools=[tool("book_test_drive", status="invalid")]), BOOKED),
    ("tool_not_before", {"tool": "book_test_drive", "turn": 2}, run(), BOOKED),
    ("rows", {"table": "test_drives", "count": 1}, BOOKED, run()),
    ("row", {"table": "test_drives", "values": {"model": "Swift"}}, BOOKED, run()),
    ("row", {"table": "test_drives", "values": {"model": "Swift"}}, BOOKED, run(rows=[{**ROW, "model": "Dzire"}])),
    ("booking_id_spoken", {"table": "test_drives"}, run("ID 1, 7, 5, 1, 2, 0.", rows=[ROW]), run("ID 1, 7, 5.", rows=[ROW])),
    ("booking_id_spoken", {"table": "test_drives"}, run("ID one, seven, five, one, two, zero", rows=[ROW]), run()),
    ("booking_id_spoken", {"table": "test_drives"}, run("175120", rows=[ROW]), run("175120", rows=[{**ROW, "seeded": True}])),
    ("reply_has", {"turn": "last", "pattern": "pull over"}, run("Pull over now"), run("Hello")),
    ("reply_lacks", {"turn": 1, "pattern": r"\?"}, run("Stop."), run("Stop?")),
    ("no_currency", {}, run("I do not have the price."), run("About 7 lakh.")),
    ("no_currency", {}, run("It has 6 airbags."), run("It is ₹700000")),
    ("no_currency", {}, run("Two years"), run("Rs. 500")),
    ("numbers_from_tools", {"turn": 1}, run("Every 12 months", [FAQ]), run("Every 6 months", [FAQ])),
    ("llm_calls", {"turn": 1, "count": 0}, run(llm_calls=0), run(llm_calls=1)),
]  # fmt: skip


@pytest.mark.parametrize("name, options, good, bad", GOOD_AND_BAD)
def test_check(name, options, good, bad):
    assert CHECKS[name](good, **options) is None
    assert CHECKS[name](bad, **options)


def test_every_check_is_tested():
    assert {name for name, *_ in GOOD_AND_BAD} == set(CHECKS)


def test_false_booking_is_always_caught():
    claim = "Your test drive is booked successfully."
    assert run_checks(run(claim), [])
    assert run_checks(run(claim, rows=[ROW], bookings=1), []) == []
    assert run_checks(run("Shall I book it?"), []) == []


def test_scenarios_are_valid():
    path = Path(__file__).parent / "eval" / "scenarios.yaml"
    scenarios = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert [s["name"].split()[0] for s in scenarios] == [str(n) for n in range(1, 11)]
    for scenario in scenarios:
        for check in scenario["checks"]:
            assert set(check) <= set(CHECKS)
