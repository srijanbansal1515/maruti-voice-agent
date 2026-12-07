"""Support tools: find an existing booking, and note a callback request.

find_booking needs TWO matching details, like a bank asking security questions, so that
knowing someone's phone number isn't enough to see their booking.
"""

import asyncio
import re
from datetime import date as Date

from loguru import logger
from pipecat.services.llm_service import FunctionCallParams

from app import catalog, db
from app.session import CallSession
from app.tools.booking import check_name, check_phone, check_registration

MAX_LOOKUP_FAILURES = 3  # per call, so nobody can keep guessing booking IDs
_TAKE_CALLBACK = (
    "Apologise, say you could not find it, and offer to note their first name, phone number and "
    "request so that an advisor can call back."
)


def find(session: CallSession, phone: str, booking_id: str = "", registration: str = "") -> dict:
    if session.lookup_failures >= MAX_LOOKUP_FAILURES:
        return {"status": "not_found", "next": _TAKE_CALLBACK}
    booking_id = re.sub(r"\D", "", booking_id or "")
    if not phone or not (booking_id or registration):
        return {
            "status": "need_details",
            "next": "Ask for the phone number, and either the booking ID or, for a service, the"
            " car's registration number.",
        }
    try:
        phone = check_phone(phone)
        registration = check_registration(registration) if registration and not booking_id else ""
    except ValueError as error:
        return {"status": "invalid", "message": str(error)}

    bookings = db.find_bookings(phone, booking_id, registration)
    if not bookings:
        session.lookup_failures += 1
        logger.info(f"[LOOKUP] no match ({session.lookup_failures} of {MAX_LOOKUP_FAILURES})")
        # Never says WHICH detail was wrong: that would help someone who is guessing.
        if session.lookup_failures >= 2:
            return {"status": "not_found", "next": _TAKE_CALLBACK}
        return {
            "status": "not_found",
            "next": "Say you could not find a booking with those details, and ask them to check"
            " both. If they cannot, offer an advisor callback.",
        }
    # No name, phone or registration number: only what the customer wants to know.
    return {
        "status": "booking_found",
        "bookings": [
            {
                "type": "test drive" if b["kind"] == "test_drive" else "service",
                "for": b["item"],
                "dealer": f"{b['dealer']}, {b['city']}",
                "date": catalog.spoken_date(Date.fromisoformat(b["date"])),
                "time": catalog.spoken_slot(b["slot"]),
                "booking_status": b["status"],
            }
            for b in bookings
        ],
    }


def note_callback(name: str, phone: str, reason: str) -> dict:
    try:
        name, phone = check_name(name), check_phone(phone)
    except ValueError as error:
        return {"status": "invalid", "message": str(error)}
    db.save_callback(name, phone, " ".join(reason.split())[:300])
    return {
        "status": "callback_saved",
        "say": f"Thank you so much, {name}. I have noted your details, and one of our advisors will"
        " call you back to help you with this.",
    }


# --- The LLM tools ---


# No argument is optional, because Qwen on Groq sometimes leaves optional ones out even when
# the customer gave them. Groq rejects a call with a missing argument, and we then retry it.
async def find_booking(
    params: FunctionCallParams, phone: str, booking_id: str, registration_number: str
):
    """Look up the customer's existing booking. Needs the phone number and one other detail.

    Args:
        phone: The 10-digit mobile number used for the booking.
        booking_id: The 6-digit booking ID the customer gave, or an empty string if they have none.
        registration_number: The car's registration number, or an empty string if not given.
    """
    result = await asyncio.to_thread(
        find, params.app_resources, phone, booking_id, registration_number
    )
    await params.result_callback(result)


async def request_callback(params: FunctionCallParams, name: str, phone: str, reason: str):
    """Note the customer's details so that a human advisor can call them back.

    Args:
        name: Customer's first name only.
        phone: 10-digit mobile number.
        reason: What they need, in one sentence, with any details they gave.
    """
    await params.result_callback(await asyncio.to_thread(note_callback, name, phone, reason))


SUPPORT_TOOLS = [find_booking, request_callback]
