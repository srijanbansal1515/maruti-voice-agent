"""Web server: serves the page at / and runs one voice pipeline per /ws connection."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.db import init_db, recent_bookings
from app.embeddings import embed
from app.events import mask_phone
from app.limits import LIMITER, caller_ip, from_our_page
from app.memory import memory_used
from app.pipeline import run_pipeline
from app.tools.faq import get_index
from app.tools.troubleshoot import load_trees
from app.voice import ensure_voice, load_voice

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Pipecat is very chatty at DEBUG. INFO shows our own stage logs clearly.
logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss.SSS} | {level} | {message}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Code before `yield` runs once at startup, so the first caller never
    # has to wait for downloads or for the FAQ to be embedded.
    ensure_voice()
    load_voice()
    get_index()
    load_trees()
    init_db()
    embed(["warm up"])  # loads the embedding model
    logger.info(f"Server ready, using {memory_used()} of memory")
    yield


app = FastAPI(title="Maruti Suzuki Voice Agent", lifespan=lifespan)
# The page's CSS and JavaScript files.
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    """Simple check that the server is up."""
    return {"status": "ok"}


@app.get("/api/bookings")
def bookings():
    """Recent bookings for the page. Phone numbers never leave the server unmasked."""
    return [{**b, "phone": mask_phone(b["phone"])} for b in recent_bookings()]


@app.websocket("/ws")
async def voice(websocket: WebSocket):
    if not from_our_page(websocket.headers):
        await websocket.close()  # before accepting, so the browser gets "403 Forbidden"
        return
    await websocket.accept()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        await websocket.send_json({"type": "error", "text": "GROQ_API_KEY is missing in .env"})
        await websocket.close()
        return
    ip = caller_ip(websocket.headers, websocket.client.host if websocket.client else None)
    refusal = LIMITER.try_start(ip)
    if refusal:
        logger.warning(f"[LIMIT] call refused: {refusal}")
        await websocket.send_json({"type": "error", "text": refusal})
        await websocket.close()
        return
    try:
        await run_pipeline(websocket, api_key)
    finally:
        LIMITER.finish()
