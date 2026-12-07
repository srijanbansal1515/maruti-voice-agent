"""Booking tools: check_availability, book_test_drive and book_service.

Each tool returns a small dictionary that the LLM reads. Problems come back as plain
sentences, so the LLM knows what to ask the customer.
"""

import asyncio
import re
from datetime import date as Date
from typing import Annotated

from pipecat.services.llm_service import FunctionCallParams
from pydantic import AfterValidator, BaseModel, ValidationError, model_validator

from app import catalog, db


# --- Validation. Each check tidies a value up, or raises ValueError with a sentence. ---


def check_name(value: str) -> str:
    value = " ".join(value.split())
    if len(re.findall(r"[^\W\d_]", value)) < 2 or len(value) > 60:
        raise ValueError("The customer's name is missing or unclear.")
    return value


def check_phone(value: str) -> str:
    digits = re.sub(r"[^0-9]", "", value)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not re.fullmatch(r"[6-9][0-9]{9}", digits):
        raise ValueError(
            "The phone number must be a 10-digit Indian mobile number starting with 6, 7, 8 or 9."
        )
    return digits


def check_registration(value: str) -> str:
    plate = re.sub(r"[^A-Z0-9]", "", value.upper())
    usual = r"[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}"  # KA01AB1234
    bharat = r"[0-9]{2}BH[0-9]{4}[A-Z]{1,2}"  # 22BH1234AA, the all-India series
    if not re.fullmatch(f"{usual}|{bharat}", plate):
        raise ValueError("The registration number should look like KA 01 AB 1234.")
    return plate


def check_city(value: str) -> str:
    city = catalog.match_city(value)
    if not city:
        raise ValueError(f"We only have dealers in {', '.join(catalog.CITIES)}.")
    return city


def check_date(value: str) -> str:
    try:
        day = Date.fromisoformat(value.strip())
    except ValueError:
        raise ValueError("The date must be written as YYYY-MM-DD.") from None
    dates = catalog.bookable_dates()
    if not dates[0] <= day <= dates[-1]:
        raise ValueError(
            f"The date must be from {catalog.spoken_date(dates[0])}"
            f" to {catalog.spoken_date(dates[-1])}."
        )
    return day.isoformat()


def check_slot(value: str) -> str:
    slot = catalog.parse_slot(value)
    if not slot:
        raise ValueError("The time is unclear. It should look like 10 AM or 3 PM.")
    return slot


def check_model(value: str) -> str:
    model = catalog.best_match(value, catalog.MODELS)
    if not model:
        raise ValueError(f"We do not know that model. We have {', '.join(catalog.MODELS)}.")
    return model


def check_service_type(value: str) -> str:
    service = catalog.best_match(value, catalog.SERVICE_TYPES)
    if not service:
        raise ValueError(f"The service type must be one of: {', '.join(catalog.SERVICE_TYPES)}.")
    return service


class Booking(BaseModel):
    """What both kinds of booking have in common."""

    name: Annotated[str, AfterValidator(check_name)]
    phone: Annotated[str, AfterValidator(check_phone)]
    city: Annotated[str, AfterValidator(check_city)]
    dealer: str
    date: Annotated[str, AfterValidator(check_date)]
    slot: Annotated[str, AfterValidator(check_slot)]

    @model_validator(mode="after")  # runs last, when the city is known to be valid
    def check_dealer(self):
        dealer = catalog.match_dealer(self.dealer, self.city)
        if not dealer:
            names = ", ".join(d["name"] for d in catalog.dealers_in(self.city))
            raise ValueError(f"Our dealers in {self.city} are {names}.")
        self.dealer = dealer["name"]
        return self


class DriveBooking(Booking):
    model: Annotated[str, AfterValidator(check_model)]


class ServiceBooking(Booking):
    registration: Annotated[str, AfterValidator(check_registration)]
    service_type: Annotated[str, AfterValidator(check_service_type)]


def invalid(error: ValidationError) -> dict:
    messages = [str(e.get("ctx", {}).get("error", f"{e['loc']}: {e['msg']}")) for e in error.errors()]
    return {"status": "invalid", "message": " ".join(messages)}


# --- The work itself: ordinary functions, easy to test without an LLM. ---


def open_slots(table: str, dealer: dict, day: Date) -> list[str]:
    taken = db.taken_slots(table, dealer["name"], day.isoformat())
    return [s for s in catalog.slots_on(dealer, day) if s not in taken]


def availability(type: str, city: str, date: str) -> dict:
    kind = catalog.best_match(type, ["test_drive", "service"])
    if not kind:
        return {"status": "invalid", "message": "The type must be test_drive or service."}
    try:
        city, day = check_city(city), Date.fromisoformat(check_date(date))
    except ValueError as error:
        return {"status": "invalid", "message": str(error)}

    table = "test_drives" if kind == "test_drive" else "service_bookings"

    def dealers_on(day: Date) -> list[dict]:
        found = []
        for dealer in catalog.dealers_in(city):
            slots = open_slots(table, dealer, day)
            if slots:
                spoken = [catalog.spoken_slot(s) for s in slots]
                found.append({"dealer": dealer["name"], "area": dealer["area"], "slots": spoken})
        return found

    dealers = dealers_on(day)
    if dealers:
        return {"status": "ok", "date": catalog.spoken_date(day), "dealers": dealers}

    later = next((d for d in catalog.bookable_dates() if d > day and dealers_on(d)), None)
    message = f"Nothing is available in {city} on {catalog.spoken_date(day)}."
    if later:
        message += f" The next available day is {catalog.spoken_date(later)}."
    return {"status": "no_slots", "message": message}


def make_booking(table: str, booking: Booking) -> dict:
    day = Date.fromisoformat(booking.date)
    dealer = catalog.match_dealer(booking.dealer, booking.city)
    if booking.slot not in catalog.slots_on(dealer, day):
        status, booking_id = "not_offered", None
    else:
        status, booking_id = db.save_booking(table, booking.model_dump())

    if booking_id is None:
        when = f"{catalog.spoken_slot(booking.slot)} on {catalog.spoken_date(day)}"
        others = [catalog.spoken_slot(s) for s in open_slots(table, dealer, day)]
        message = f"{when} is not available at {dealer['name']}, so nothing was booked. "
        message += f"Open that day: {', '.join(others)}." if others else "No slots left that day."
        return {"status": status, "message": message}

    return {
        "status": status,
        "booking_id": booking_id,
        "say_booking_id_as": ", ".join(booking_id),
        "dealer": f"{dealer['name']}, {dealer['area']}",
        "date": catalog.spoken_date(day),
        "time": catalog.spoken_slot(booking.slot),
    }


def reserve_test_drive(**details) -> dict:
    try:
        return make_booking("test_drives", DriveBooking(**details))
    except ValidationError as error:
        return invalid(error)




def reserve_service(**details) -> dict:
    try:
        return make_booking("service_bookings", ServiceBooking(**details))
    except ValidationError as error:
        return invalid(error)


# --- The LLM tools. Pipecat shows the LLM these signatures and docstrings. ---
# Database work runs in a thread, so a slow disk can't pause anyone's audio.


async def check_availability(params: FunctionCallParams, type: str, city: str, date: str):
    """Find dealers and open time slots. Call this before offering any dealer or time.

    Args:
        type: Either "test_drive" or "service".
        city: The customer's city.
        date: The date as YYYY-MM-DD.
    """
    await params.result_callback(await asyncio.to_thread(availability, type, city, date))


async def book_test_drive(
    params: FunctionCallParams,
    name: str,
    phone: str,
    city: str,
    model: str,
    dealer: str,
    date: str,
    slot: str,
):
    """Book a test drive. Call only after the customer said yes to a summary of all details.

    Args:
        name: Customer's first name only.
        phone: 10-digit mobile number.
        city: City.
        model: Car model.
        dealer: Dealer name from check_availability.
        date: The date as YYYY-MM-DD.
        slot: Time, such as 10 AM.
    """
    result = await asyncio.to_thread(
        reserve_test_drive,
        name=name, phone=phone, city=city, model=model, dealer=dealer, date=date, slot=slot,
    )  # fmt: skip
    await params.result_callback(result)


async def book_service(
    params: FunctionCallParams,
    name: str,
    phone: str,
    registration_number: str,
    city: str,
    dealer: str,
    service_type: str,
    date: str,
    slot: str,
):
    """Book a vehicle service. Call only after the customer said yes to a summary of all details.

    Args:
        name: Customer's first name only.
        phone: 10-digit mobile number.
        registration_number: Vehicle registration, such as KA01AB1234.
        city: City.
        dealer: Dealer name from check_availability.
        service_type: The type of service.
        date: The date as YYYY-MM-DD.
        slot: Time, such as 10 AM.
    """
    result = await asyncio.to_thread(
        reserve_service,
        name=name, phone=phone, registration=registration_number, city=city, dealer=dealer,
        service_type=service_type, date=date, slot=slot,
    )  # fmt: skip
    await params.result_callback(result)


BOOKING_TOOLS = [check_availability, book_test_drive, book_service]
