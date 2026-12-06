"""FAQ search tests. They use the real embedding model (downloaded on first run)."""

import pytest

from app.tools.faq import FAQ_FILE, lookup, parse_faq


@pytest.fixture(autouse=True)
def default_threshold(monkeypatch):
    monkeypatch.delenv("FAQ_THRESHOLD", raising=False)


# Deliberately worded differently from the FAQ: we are testing meaning, not keywords.
@pytest.mark.parametrize(
    "query, expected",
    [
        ("Will you pay if my brake pads wear out?", "What does the standard warranty cover?"),
        ("When should I bring my car in for maintenance?", "How often should I service my car?"),
        ("Is Nexa different from Arena?", "What is the difference between Arena and Nexa showrooms?"),
        ("Can I buy the car in monthly instalments?", "How do I get a car loan or pay by EMI?"),
        ("My insurance is about to expire", "How do I renew my car insurance?"),
        ("Do I have to plug in a hybrid?", "How does a hybrid car work?"),
        ("What should I carry for a test drive?", "What documents do I need for a test drive?"),
        (
            "My car stopped on the highway and won't start",
            "My car has broken down, how do I get roadside assistance?",
        ),
    ],
)
def test_matches(query, expected):
    result = lookup(query)
    assert result["status"] == "found"
    assert result["results"][0]["question"] == expected
    scores = [r["score"] for r in result["results"]]
    assert len(scores) == 3 and scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    "query",
    [
        "Who won the cricket match yesterday?",  # nothing to do with cars
        "What is the on-road price of the Swift in Delhi?",  # about cars, but not in our FAQ
        "How many airbags does the Brezza have?",
    ],
)
def test_not_found(query):
    assert lookup(query) == {"status": "not_found"}


def test_threshold_is_configurable(monkeypatch):
    monkeypatch.setenv("FAQ_THRESHOLD", "0.99")
    assert lookup("What should I carry for a test drive?")["status"] == "not_found"


def test_faq_file_format():
    text = FAQ_FILE.read_text(encoding="utf-8")
    assert "sample" in text.splitlines()[0].lower()
    entries = parse_faq(text)
    assert len(entries) == text.count("## Q:") >= 30  # no entry is silently skipped
    assert all(len(e["answer"].split()) <= 60 for e in entries)  # short enough to speak
    assert "₹" not in text and "Rs" not in text
