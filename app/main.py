"""Web server: serves the page at / and runs one voice pipeline per /ws connection."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from loguru import logger

from app.pipeline import run_pipeline
from app.voice import ensure_voice

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Pipecat is very chatty at DEBUG. INFO shows our own stage logs clearly.
logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss.SSS} | {level} | {message}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Code before `yield` runs once at startup, so the first caller never
    # has to wait for the voice download.
    ensure_voice()
    yield


app = FastAPI(title="Maruti Suzuki Voice Agent", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    """Simple check that the server is up."""
    return {"status": "ok"}


@app.websocket("/ws")
async def voice(websocket: WebSocket):
    await websocket.accept()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        await websocket.send_json({"type": "error", "text": "GROQ_API_KEY is missing in .env"})
        await websocket.close()
        return
    await run_pipeline(websocket, api_key)
