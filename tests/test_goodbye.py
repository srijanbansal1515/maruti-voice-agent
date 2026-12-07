"""Tests for ending the call."""

import asyncio

import pytest
from pipecat.frames.frames import (
    FunctionCallsStartedFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from app.goodbye import GoodbyeGuard, GoodbyeWatcher, is_only_goodbye, says_bye
from app.prompts import GOODBYE
from app.session import CallSession


@pytest.mark.parametrize(
    "text",
    ["Bye.", "Goodbye!", "Good bye", "Bye-bye", "Okay, thank you so much. Bye.", "No, that's all. Thank you, bye!"],
)
def test_goodbye(text):
    assert is_only_goodbye(text)


@pytest.mark.parametrize(
    "text",
    [
        "Yes, please book it. Bye.",
        "Before I say bye, what are your timings?",
        "Don't say bye yet",
        "Can you check my booking, bye",
        "Thank you",
        "I want to buy a car",
        "I came by the showroom",
        "The car is standing by",
    ],
)
def test_not_only_a_goodbye(text):
    assert not is_only_goodbye(text)


def test_bye_is_a_whole_word():
    assert not says_bye("buy, by, byte")


def run(processor_class, session, frames):
    """Send frames through; return (what came out, how many times it hung up)."""

    async def go():
        out, hung_up = [], []

        async def hang_up():
            hung_up.append(len(out))

        async def push(frame, direction=FrameDirection.DOWNSTREAM):
            out.append(frame)

        processor = processor_class(session, hang_up)
        processor.push_frame = push
        for frame in frames:
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
        return out, hung_up

    return asyncio.run(go())


def says(text):
    return LLMContextFrame(context=LLMContext(messages=[{"role": "user", "content": text}]))


def test_goodbye_is_spoken_and_then_we_hang_up():
    session = CallSession()
    out, hung_up = run(GoodbyeGuard, session, [says("Thank you, bye")])
    ending, speak = out
    assert ending.message == {"type": "ending"}
    assert isinstance(speak, TTSSpeakFrame) and speak.text == GOODBYE and not speak.interruptible
    assert "Goodbye" in GOODBYE and "Thank you" in GOODBYE
    assert hung_up == [2]  # only after the farewell was queued
    assert session.ended


def test_nothing_is_answered_after_goodbye():
    out, hung_up = run(GoodbyeGuard, CallSession(), [says("Bye"), says("Hello?")])
    assert len(out) == 2 and len(hung_up) == 1


def test_request_with_goodbye_goes_to_the_llm():
    session = CallSession()
    out, hung_up = run(GoodbyeGuard, session, [says("Yes, book it. Bye.")])
    assert isinstance(out[0], LLMContextFrame) and not hung_up
    assert session.customer_said_bye


def reply(text, *extra):
    return [LLMFullResponseStartFrame(), LLMTextFrame(text), *extra, LLMFullResponseEndFrame()]


def test_hangs_up_when_both_said_bye():
    session = CallSession(customer_said_bye=True)
    _, hung_up = run(GoodbyeWatcher, session, reply("It is booked. Goodbye!"))
    assert len(hung_up) == 1 and session.ended


@pytest.mark.parametrize(
    "customer_said_bye, frames",
    [
        (False, reply("Goodbye!")),  # only the assistant said bye
        (True, reply("Shall I book it?")),  # only the customer said bye
        (True, reply("Booking it. Goodbye!", FunctionCallsStartedFrame(function_calls=[]))),
    ],
)
def test_does_not_hang_up_too_early(customer_said_bye, frames):
    _, hung_up = run(GoodbyeWatcher, CallSession(customer_said_bye=customer_said_bye), frames)
    assert not hung_up
