"""Tests for noticing a stuck call, and giving up after the 4th time."""

from pipecat.frames.frames import LLMContextFrame, TTSSpeakFrame

from app.config import SUPPORT_PHONE
from app.loop_guard import LoopGuard, LoopWatcher, normalize
from app.prompts import ESCALATION, LOOP_BREAK
from app.session import CallSession
from tests.test_goodbye import reply, run, says

SAME = "I want to book a service"


def spoken(out):
    return [f.text for f in out if isinstance(f, TTSSpeakFrame)]


def to_llm(out):
    return sum(isinstance(f, LLMContextFrame) for f in out)


def watcher(session, _hang_up):
    return LoopWatcher(session)


def test_normalize():
    assert normalize("  Book it, PLEASE!! ") == "book it please"
    assert normalize("No, it isn't") == "no it isnt"


def test_repeat_counts_up_and_something_new_resets():
    session = CallSession()
    out, _ = run(LoopGuard, session, [says(SAME), says(SAME + "."), says("  i WANT to book a service!")])
    assert session.repeat_count == 2 and spoken(out) == [LOOP_BREAK, LOOP_BREAK]
    run(LoopGuard, session, [says("My car is a Swift in Pune")])
    assert session.repeat_count == 0


def test_short_answers_may_repeat():
    session = CallSession()
    out, _ = run(LoopGuard, session, [says("Yes."), says("yes"), says("No, it isn't"), says("No, it isn't")])
    assert session.repeat_count == 0 and to_llm(out) == 4


def test_fourth_repeat_escalates_and_hangs_up():
    session = CallSession()
    out, hung_up = run(LoopGuard, session, [says(SAME)] * 5)
    assert spoken(out) == [LOOP_BREAK, LOOP_BREAK, LOOP_BREAK, ESCALATION]
    assert out[-2].message == {"type": "ending"} and not out[-1].interruptible
    assert hung_up == [len(out)]  # only after the line was queued
    assert session.ended


def test_llm_is_not_called_after_escalation():
    session = CallSession()
    out, hung_up = run(LoopGuard, session, [says(SAME)] * 5 + [says("Hello? Something new now")])
    assert to_llm(out) == 1  # only the first message reached the LLM
    assert len(hung_up) == 1


def test_escalation_line_ends_without_a_question():
    assert "?" not in ESCALATION and ESCALATION.endswith("Goodbye.")
    assert SUPPORT_PHONE in ESCALATION


def test_same_ai_reply_twice_counts_once():
    session = CallSession()
    run(watcher, session, reply("Which city are you in?") + reply("Which city, are you in?"))
    assert session.last_replies == ["which city are you in"] * 2
    out, _ = run(LoopGuard, session, [says("Pune please, thank you"), says("Pune it is, thanks")])
    assert spoken(out) == [LOOP_BREAK] and to_llm(out) == 1
    assert session.repeat_count == 0  # the second message was new, and the AI had not repeated


def test_ai_replies_before_a_tool_are_ignored():
    from pipecat.frames.frames import FunctionCallsStartedFrame

    session = CallSession()
    checking = reply("Let me check.", FunctionCallsStartedFrame(function_calls=[]))
    run(watcher, session, checking + checking)
    assert session.last_replies == []
