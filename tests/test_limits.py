"""Tests for the quota limits, missing keys and saved embeddings."""

import asyncio

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app.main as main
from app import embeddings, llm_failover
from app.limits import CallLimiter, caller_ip, from_our_page
from app.memory import memory_used


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for name in ("MAX_CONCURRENT_CALLS", "CALLS_PER_IP_PER_HOUR", "CALLS_PER_HOUR"):
        monkeypatch.delenv(name, raising=False)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def call(limiter, ip):
    """Make a short call; return the refusal, if any."""
    refusal = limiter.try_start(ip)
    if not refusal:
        limiter.finish()
    return refusal


def test_two_calls_at_once():
    limiter = CallLimiter()
    assert limiter.try_start("a") is None and limiter.try_start("b") is None
    assert "busy" in limiter.try_start("c")
    limiter.finish()
    assert limiter.try_start("c") is None


def test_five_calls_an_hour_per_ip():
    clock = Clock()
    limiter = CallLimiter(clock)
    assert [call(limiter, "a") for _ in range(5)] == [None] * 5
    assert "You have reached" in call(limiter, "a")
    assert call(limiter, "b") is None  # someone else is fine
    clock.now = 3601
    assert call(limiter, "a") is None


def test_twenty_calls_an_hour_in_total():
    limiter = CallLimiter()
    assert [call(limiter, f"ip{n}") for n in range(20)] == [None] * 20
    assert "This demo has reached" in call(limiter, "another")


def test_refused_calls_do_not_count():
    limiter = CallLimiter()
    for _ in range(50):
        call(limiter, "a")
    assert call(limiter, "b") is None


def test_own_computer_has_no_hourly_limit():
    limiter = CallLimiter()
    assert [call(limiter, None) for _ in range(50)] == [None] * 50


def test_limits_can_be_changed(monkeypatch):
    monkeypatch.setenv("CALLS_PER_IP_PER_HOUR", "1")
    limiter = CallLimiter()
    assert call(limiter, "a") is None
    assert call(limiter, "a")


@pytest.mark.parametrize(
    "headers, socket_ip, expected",
    [
        ({}, "127.0.0.1", None),
        ({}, "203.0.113.5", "203.0.113.5"),
        ({"cf-connecting-ip": "1.2.3.4"}, "127.0.0.1", "1.2.3.4"),  # through a tunnel
        ({"x-forwarded-for": "1.2.3.4, 10.0.0.1"}, "10.0.0.2", "1.2.3.4"),
        ({"x-forwarded-for": "1.2.3.4"}, "127.0.0.1", "1.2.3.4"),
    ],
)
def test_caller_ip(headers, socket_ip, expected):
    assert caller_ip(headers, socket_ip) == expected


@pytest.mark.parametrize(
    "origin, ok",
    [(None, True), ("https://mine.com", True), ("https://evil.com", False), ("null", False)],
)
def test_other_websites_are_blocked(origin, ok):
    headers = {"host": "mine.com"} | ({"origin": origin} if origin else {})
    assert from_our_page(headers) is ok


# --- The real /ws address, with a fake voice pipeline ---


@pytest.fixture
def client(monkeypatch):
    async def get_agent():
        return fake_pipeline

    async def fake_pipeline(websocket, _key):
        await websocket.send_json({"type": "connected"})
        await websocket.receive_text()

    monkeypatch.setattr(main, "get_agent", get_agent)
    monkeypatch.setattr(main, "LIMITER", CallLimiter())
    monkeypatch.setenv("GROQ_API_KEY", "x")
    return TestClient(main.app)


def test_third_call_is_refused_and_a_finished_call_frees_its_place(client):
    for _ in range(2):
        with client.websocket_connect("/ws") as one, client.websocket_connect("/ws") as two:
            for ws in (one, two):
                types = [ws.receive_json()["type"] for _ in range(3)]
                assert types == ["waking", "ready", "connected"]
            with client.websocket_connect("/ws") as three:
                refusal = three.receive_json()
                assert refusal["type"] == "busy" and "busy" in refusal["text"]
            one.send_text("bye")
            two.send_text("bye")


def test_other_website_cannot_connect(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "https://evil.com"}):
            pass


def test_missing_groq_key_is_explained(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with client.websocket_connect("/ws") as ws:
        assert "GROQ_API_KEY" in ws.receive_json()["text"]
    assert client.get("/health").json() == {"status": "ok"}


def test_missing_gemini_key_and_unreachable_ollama_are_skipped(monkeypatch):
    async def unreachable(_provider):
        return False

    monkeypatch.setattr(llm_failover, "local_model_ready", unreachable)
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("FORCE_PROVIDER", raising=False)
    monkeypatch.setenv("LLM_CHAIN", "groq,gemini,ollama")
    assert [p.name for p in asyncio.run(llm_failover.build_chain())] == ["groq"]


# --- Startup ---


def test_embeddings_are_saved_and_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "SAVED", tmp_path)
    first = embeddings.embed_once(["hello"])
    monkeypatch.setattr(embeddings, "embed", lambda _: pytest.fail("should not be recomputed"))
    assert np.array_equal(embeddings.embed_once(["hello"]), first)


def test_memory_is_reported():
    assert "MB" in memory_used()
