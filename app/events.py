"""Tells the web page what the agent is doing: short summaries of each tool call."""

import re

from pipecat.frames.frames import (
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def event(type: str, **details) -> OutputTransportMessageUrgentFrame:
    """A message for the page. "Urgent" means Pipecat won't queue it behind speech."""
    return OutputTransportMessageUrgentFrame(message={"type": type, **details})


def mask_phone(phone: str) -> str:
    """Hide all but the last 2 digits: 9876543210 -> ••••••••10"""
    digits = re.sub(r"\D", "", phone)
    return "•" * len(digits[:-2]) + digits[-2:]


def mask_phones_in(text: str) -> str:
    """Mask anything in a sentence that looks like a phone number."""
    return re.sub(r"(?:\d[ -]?){9,}\d", lambda m: mask_phone(m[0]), text)


def summarise_call(arguments: dict) -> str:
    parts = []
    for name, value in arguments.items():
        value = mask_phone(str(value)) if name == "phone" else mask_phones_in(str(value))
        parts.append(f"{name.replace('_', ' ')}: {value}")
    return ", ".join(parts)


def summarise_result(result) -> dict:
    """What the page shows about a result, and whether it was good news."""
    if not isinstance(result, dict):  # Pipecat sends plain text if a call failed or was cut off
        return {"status": "stopped", "ok": False, "summary": "The call did not finish"}
    status = str(result.get("status", "done"))
    if "booking_id" in result:
        summary = f"Booking {result['booking_id']}: {result['date']}, {result['time']}"
    elif status == "booking_found":
        summary = f"{len(result['bookings'])} booking(s) matched"
    elif status == "found":
        summary = result["results"][0]["question"]
    elif "dealers" in result:
        summary = f"{len(result['dealers'])} dealers open on {result['date']}"
    else:
        summary = result.get("say") or result.get("message") or result.get("next") or "No match"
    good = {"ok", "found", "booked", "already_booked", "question", "resolved", "book_service",
            "booking_found", "callback_saved"}  # fmt: skip
    return {"status": status, "ok": status in good, "summary": summary}


class ToolEvents(FrameProcessor):
    """Sits between the LLM and the TTS. Any later, and the TTS would hold these frames
    back until it had finished speaking."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            return
        if isinstance(frame, FunctionCallInProgressFrame):
            summary = summarise_call(dict(frame.arguments))
            await self.push_frame(
                event("tool_call", id=frame.tool_call_id, name=frame.function_name, summary=summary)
            )
        elif isinstance(frame, FunctionCallResultFrame):
            summary = summarise_result(frame.result)
            await self.push_frame(
                event("tool_result", id=frame.tool_call_id, name=frame.function_name, **summary)
            )
