"""Tests for production mode: cloud services only, fast startup, and the voice's backup."""

import asyncio
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import edge_voice, llm_failover
from app.edge_voice import RATE, EdgeTTSService, speech_range
from app.llm_failover import CircuitBreaker


def in_new_python(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=main.ROOT
    ).stdout


def test_server_starts_without_loading_anything_heavy():
    heavy = "('pipecat', 'onnxruntime', 'fastembed', 'openai', 'piper')"
    code = f"import sys, app.main; print([m for m in {heavy} if m in sys.modules])"
    assert in_new_python(code).strip() == "[]"


def test_piper_is_not_loaded_in_production():
    code = (
        "import os, sys; os.environ['APP_ENV'] = 'production'\n"
        "from app.pipeline import make_tts; print(type(make_tts()).__name__, 'piper' in sys.modules)"
    )
    assert in_new_python(code).strip() == "EdgeTTSService False"


@pytest.mark.parametrize(
    "chain, expected",
    [("", ["gemini", "groq"]), ("ollama,groq,gemini", ["groq", "gemini"])],
)
def test_no_local_llm_in_production(monkeypatch, chain, expected):
    async def reachable(_provider):
        return True

    monkeypatch.setattr(llm_failover, "local_model_ready", reachable)
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setenv("LLM_CHAIN", chain)
    monkeypatch.delenv("FORCE_PROVIDER", raising=False)
    assert [p.name for p in asyncio.run(llm_failover.build_chain())] == expected


def test_health_answers_while_loading_and_reports_a_failed_load(monkeypatch):
    import threading

    release = threading.Event()

    def slow_then_broken():
        release.wait(5)
        raise RuntimeError("broken")

    monkeypatch.setattr(main, "load_agent", slow_then_broken)
    monkeypatch.setenv("GROQ_API_KEY", "x")
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "waking"
            release.set()
            assert ws.receive_json()["type"] == "error"
        assert client.get("/health").status_code == 503
    del main.app.state.agent


# --- The voice ---


def test_silence_around_speech_is_cut():
    sound = np.zeros(RATE * 3, dtype=np.int16)
    sound[RATE : RATE * 2] = -5000
    start, end = speech_range(sound)
    assert start == RATE - RATE // 10 and abs(end - (RATE * 2 + RATE // 5)) <= 1
    assert speech_range(np.zeros(100, dtype=np.int16)) == (0, 0)


def speak(monkeypatch, edge, breaker=None, text="Hello."):
    """What the caller hears, as a list of 'edge' and 'piper'."""

    async def piper(_text):
        yield b"piper!", 22050

    async def run():
        tts = EdgeTTSService(breaker or CircuitBreaker())
        return [f.audio.decode().strip("!") async for f in tts.run_tts(text, "id")]

    monkeypatch.setattr(edge_voice, "edge_audio", edge)
    monkeypatch.setattr(edge_voice, "piper_audio", piper)
    return asyncio.run(run())


async def good(_text):
    yield b"edge"


async def broken(_text):
    raise RuntimeError("403")
    yield


async def breaks_halfway(_text):
    yield b"edge"
    raise RuntimeError("lost connection")


async def silent(_text):
    return
    yield


@pytest.mark.parametrize(
    "edge, heard",
    [
        (good, ["edge"]),
        (broken, ["piper"]),
        (silent, ["piper"]),
        (breaks_halfway, ["edge", "piper"]),  # Piper repeats the whole sentence
    ],
)
def test_piper_takes_over(monkeypatch, edge, heard):
    assert speak(monkeypatch, edge) == heard


def test_edge_is_left_alone_for_a_minute_after_failing(monkeypatch):
    breaker = CircuitBreaker()
    assert speak(monkeypatch, broken, breaker) == ["piper"]
    assert speak(monkeypatch, good, breaker) == ["piper"]


def test_nothing_to_say(monkeypatch):
    assert speak(monkeypatch, broken, text="...") == []


def test_slow_edge_gives_up(monkeypatch):
    class Slow:
        def __init__(self, *_args, **_kwargs):
            pass

        async def stream(self):
            await asyncio.sleep(10)
            yield {}

    async def run():
        return [x async for x in edge_voice.edge_audio("Hello")]

    monkeypatch.setattr(edge_voice, "WAIT", 0.05)
    monkeypatch.setattr(edge_voice.edge_tts, "Communicate", Slow)
    with pytest.raises(TimeoutError):
        asyncio.run(run())
