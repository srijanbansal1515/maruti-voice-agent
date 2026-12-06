"""Safety layer tests: what must trigger the warning, and what must not."""

import asyncio

import pytest
from pipecat.frames.frames import LLMContextFrame, TTSSpeakFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.safety import SafetyGuard, find_hazards, safety_message
from app.session import CallSession


@pytest.mark.parametrize(
    "text, hazard",
    [
        ("My brakes have failed", "brake failure"),
        ("The brakes are not working!", "brake failure"),
        ("The brake isn't working", "brake failure"),
        ("I have no brakes", "brake failure"),
        ("The brake pedal goes to the floor", "brake failure"),
        ("My car won't stop", "brake failure"),
        ("There is smoke coming from the bonnet", "smoke"),
        ("No, smoke is coming out", "smoke"),
        ("My car is smoking", "smoke"),
        ("The engine is on fire", "fire"),
        ("I can see flames", "fire"),
        ("There's a burning smell", "burning smell"),
        ("I smell something burning", "burning smell"),
        ("It smells like burnt rubber", "burning smell"),
        ("Petrol is leaking under the car", "fuel leak"),
        ("There is a fuel leak", "fuel leak"),
        ("I can smell petrol", "fuel leak"),
        ("The airbags deployed", "airbag deployment"),
        ("My air bag went off", "airbag deployment"),
        ("The steering is locked up", "steering lock-up"),
        ("My steering wheel won't turn", "steering lock-up"),
        ("I can't steer", "steering lock-up"),
        ("I am stuck on the highway", "stuck on a highway"),
        ("My car stopped on the highway and won't start", "stuck on a highway"),
        ("I'm on the expressway and my car has broken down", "stuck on a highway"),
    ],
)
def test_danger_is_caught(text, hazard):
    assert hazard in find_hazards(text)


@pytest.mark.parametrize(
    "text",
    [
        "The airbag light is on",
        "My airbag warning light came on",
        "There is no smoke",
        "No, I don't see any smoke or fire",
        "There is no burning smell",
        "The airbags have not deployed",
        "The steering vibrates on the highway",
        "My car makes noise on the highway",
        "My brakes are squealing",
        "The brake light is not working",
        "The brake pedal feels soft",
        "The AC gas is leaking",
        "My car is burning a lot of fuel",
        "The engine misfires",
        "Does insurance cover fire damage?",
        "My car won't start",
        "I want to book a brake service",
        "Yes",
    ],
)
def test_ordinary_talk_is_not_danger(text):
    assert find_hazards(text) == set()


def test_message_contents(monkeypatch):
    monkeypatch.setenv("ROADSIDE_NUMBER", "1800-123")
    smoke = safety_message({"smoke"})
    for part in ("pull over", "hazard lights", "away from the vehicle", "one, one, two", "1, 8, 0, 0, 1, 2, 3", "sample"):
        assert part in smoke
    assert "get everyone out" not in safety_message({"brake failure"})




def run_guard(session, *user_texts):
    """Send each text through a SafetyGuard; return what came out."""

    async def go():
        guard, out = SafetyGuard(session), []

        async def push(frame, direction=FrameDirection.DOWNSTREAM):
            out.append(frame)

        guard.push_frame = push
        for text in user_texts:
            context = LLMContext(messages=[{"role": "user", "content": text}])
            await guard.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
        return out

    return asyncio.run(go())


def test_guard_speaks_and_skips_the_llm():
    session = CallSession(tree="noise", node="red")
    [frame] = run_guard(session, "There is smoke")
    assert isinstance(frame, TTSSpeakFrame) and frame.interruptible is False
    assert session.tree is None  # troubleshooting is over


def test_each_danger_warns_only_once():
    kinds = [type(f) for f in run_guard(CallSession(), "I see smoke", "The smoke stopped", "Now there is fire")]
    assert kinds == [TTSSpeakFrame, LLMContextFrame, TTSSpeakFrame]


def test_ordinary_message_reaches_the_llm():
    session = CallSession()
    [frame] = run_guard(session, "Hello")
    assert isinstance(frame, LLMContextFrame) and session.turn == 1


def test_tool_results_are_not_counted_as_customer_messages():
    async def go():
        session = CallSession()
        guard = SafetyGuard(session)

        async def push(frame, direction=FrameDirection.DOWNSTREAM):
            pass

        guard.push_frame = push
        context = LLMContext(messages=[
            {"role": "user", "content": "hi"}, {"role": "tool", "content": "smoke", "tool_call_id": "1"},
        ])  # fmt: skip
        await guard.process_frame(LLMContextFrame(context=context), FrameDirection.DOWNSTREAM)
        return session

    session = asyncio.run(go())
    assert session.turn == 0 and session.hazards == set()
