"""Troubleshooting tests. They use the real embedding model."""

import pytest

from app import catalog, db
from app.safety import find_hazards
from app.session import CallSession
from app.tools import booking
from app.tools import troubleshoot as ts

ENDS = {"resolved", "book_service", "roadside_assistance"}


def all_paths():
    """Every route from a tree's first question to an ending, as (tree, answers, ending)."""

    def walk(tree, node_id, answers, seen):
        assert node_id not in seen, f"{tree['id']} loops at {node_id}"
        node = tree["nodes"][node_id]
        if "end" in node:
            yield tree["id"], answers, node
            return
        for option in node["options"]:
            # Answer with the option's first keyword, as a customer might.
            word = ts.COMMON_KEYWORDS.get(option["keywords"][0], option["keywords"])[0]
            yield from walk(tree, option["next"], [*answers, word], seen | {node_id})

    for tree in ts.TREES.values():
        yield from walk(tree, tree["start"], [], set())


PATHS = list(all_paths())


def begin(tree):
    session = CallSession(turn=1, tree=tree)
    ts._go_to(session, ts.TREES[tree]["start"])
    return session


def answer(session, text):
    session.turn += 1  # the customer speaks
    return ts.next_step(session, text)


@pytest.mark.parametrize("tree, answers, ending", PATHS, ids=lambda v: str(v)[:40])
def test_every_path(tree, answers, ending):
    session = begin(tree)
    for text in answers:
        result = answer(session, text)
    assert result["status"] == ending["end"]
    assert result["say"].startswith(ending["say"])
    assert session.tree is None  # finished
    if ending["end"] == "book_service":
        assert result["service_type"] in catalog.SERVICE_TYPES
    if ending["end"] == "roadside_assistance":
        assert "sample" in result["say"]


def test_trees_are_well_formed():
    assert len(ts.TREES) == 8 and "SAMPLE" in ts._data["note"]
    for tree in ts.TREES.values():
        reached = {tree["start"], tree["if_unclear"]}
        for node in tree["nodes"].values():
            assert node.get("end", "resolved") in ENDS
            assert sum(node["say"].count(c) for c in ".?!") <= 2, node["say"]
            reached |= {o["next"] for o in node.get("options", [])}
            for option in node.get("options", []):
                assert ts.choose(node["options"], option["label"]) is option
        assert reached == set(tree["nodes"])  # nothing missing, nothing unreachable
        assert "end" in tree["nodes"][tree["if_unclear"]]


@pytest.mark.parametrize(
    "description, tree",
    [
        ("My vehicle refuses to start this morning", "no_start"),
        ("The engine is cranking very slowly", "no_start"),
        ("AC is not giving cold air", "ac"),
        ("There is a squeaking sound whenever I press the brake", "brakes"),
        ("The brake feels soft", "brakes"),
        ("There is an orange engine light on my dashboard", "warning_light"),
        ("The airbag warning light came on", "warning_light"),
        ("My car keeps going to the left while driving", "steering"),
        ("The steering wheel is shaking", "steering"),
        ("I am getting very low mileage", "mileage"),
        ("My car battery gets drained every night", "battery_drain"),
        ("I hear a knocking sound from the engine", "noise"),
    ],
)
def test_finds_the_right_tree(description, tree):
    assert ts.find_tree(description)[0] == tree


@pytest.mark.parametrize(
    "description",
    ["The music system will not pair with my phone", "Who won the cricket match?", "My seat belt is torn", "The wipers are not working"],
)
def test_unknown_problem(description):
    session = CallSession()
    assert ts.start(session, description)["status"] == "no_match"
    assert session.tree is None


@pytest.mark.parametrize(
    "text, label",
    [
        ("Yes, it does", "yes"),
        ("Yeah, it feels spongy", "yes"),
        ("No, it's firm", "no"),
        ("It's not soft", "no"),
        ("It doesn't", "no"),
        ("I'm not sure", None),
        ("What do you mean?", None),
    ],
)
def test_understanding_answers(text, label):
    option = ts.choose(ts.TREES["brakes"]["nodes"]["pedal"]["options"], text)
    assert (option and option["label"]) == label


def test_unclear_answer_asks_again_then_gives_up_safely():
    session = begin("brakes")
    first = answer(session, "umm")
    assert first["status"] == "unclear" and first["say"] == ts.TREES["brakes"]["nodes"]["pedal"]["say"]
    assert answer(session, "banana")["status"] == "roadside_assistance"


def test_llm_cannot_answer_its_own_question():
    session = CallSession(turn=1)
    ts.start(session, "The AC is not cooling")
    assert ts.next_step(session, "yes")["status"] == "wait"  # customer hasn't spoken
    assert session.node == "flow"
    assert answer(session, "yes")["status"] == "question"


def test_starting_again_does_not_lose_the_place():
    session = begin("ac")
    answer(session, "yes")
    ts.start(session, "The AC is not cooling")
    assert session.node == "settings"


def test_two_callers_are_separate():
    one, two = begin("ac"), begin("brakes")
    answer(one, "yes")
    assert (one.node, two.node) == ("settings", "pedal")


def test_danger_stops_troubleshooting():
    session = begin("noise")
    result = answer(session, "yes and there is smoke")
    assert result["status"] == "safety" and "pull over" in result["say"]
    assert ts.start(session, "The AC is not cooling")["status"] == "safety"  # for the whole call


def test_our_own_questions_do_not_sound_like_danger():
    for tree in ts.TREES.values():
        for text in [*tree["examples"], *(n["say"] for n in tree["nodes"].values())]:
            assert find_hazards(text) == set(), text


def test_handoff_to_booking(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    session = CallSession(turn=1)
    ts.start(session, "The AC is not cooling")
    result = answer(session, "no")
    assert (result["status"], result["service_type"]) == ("book_service", "AC service")

    day = next(d for d in catalog.bookable_dates() if d.weekday() < 5)
    booked = booking.reserve_service(
        name="Asha Rao", phone="9876543210", registration="KA01AB1234", city="Pune",
        dealer="Deccan Cars", service_type=result["service_type"], date=day.isoformat(), slot="10 AM",
    )  # fmt: skip
    assert booked["status"] == "booked"
