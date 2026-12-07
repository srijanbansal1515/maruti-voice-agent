"""Web server: serves the page at / and runs one voice pipeline per /ws connection."""

import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Response, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.config import production
from app.limits import LIMITER, caller_ip, from_our_page
from app.memory import memory_used

# Only small imports here. The big ones (Pipecat and the models) are in load_agent().

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Pipecat is very chatty at DEBUG. INFO shows our own stage logs clearly.
logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss.SSS} | {level} | {message}")

NO_KEY = "The server's GROQ_API_KEY is not set, so calls can't start."


def load_agent():
    """Loads everything slow, so the first caller doesn't have to wait. Returns run_pipeline."""
    start = time.monotonic()
    from app.db import init_db
    from app.embeddings import embed
    from app.pipeline import run_pipeline
    from app.tools.faq import get_index
    from app.tools.troubleshoot import load_trees

    init_db()
    if not production():
        from app.voice import ensure_voice, load_voice

        ensure_voice()
        load_voice()
    get_index()
    load_trees()
    embed(["warm up"])  # loads the embedding model
    mode = "production" if production() else "development"
    took = time.monotonic() - start
    logger.info(f"Server ready in {took:.1f}s ({mode}), using {memory_used()} of memory")
    return run_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Loading runs in the background, so that /health and the page work immediately.
    logger.info(f"Server starting, using {memory_used()} of memory")
    if not os.getenv("GROQ_API_KEY"):
        logger.error(NO_KEY)
    app.state.agent = asyncio.create_task(asyncio.to_thread(load_agent))
    yield


app = FastAPI(title="Maruti Suzuki Voice Agent", lifespan=lifespan)
# The page's CSS and JavaScript files.
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


async def get_agent():
    """Waits until loading is done. shield: one caller hanging up must not cancel it for all."""
    return await asyncio.shield(app.state.agent)


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
async def health(response: Response):
    """Simple check that the server is up. Doesn't wait for loading."""
    agent = getattr(app.state, "agent", None)
    if agent and agent.done() and agent.exception():
        response.status_code = 503
        return {"status": "failed to load"}
    return {"status": "ok"}


@app.get("/api/bookings")
def bookings():
    """Recent bookings for the page. Phone numbers never leave the server unmasked."""
    from app.db import init_db, recent_bookings
    from app.events import mask_phone

    init_db()  # in case the page asks before loading is done
    return [{**b, "phone": mask_phone(b["phone"])} for b in recent_bookings()]


@app.websocket("/ws")
async def voice(websocket: WebSocket):
    if not from_our_page(websocket.headers):
        await websocket.close()  # before accepting, so the browser gets "403 Forbidden"
        return
    await websocket.accept()

    async def refuse(type: str, text: str):
        await websocket.send_json({"type": type, "text": text})
        await websocket.close()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return await refuse("error", NO_KEY)
    ip = caller_ip(websocket.headers, websocket.client.host if websocket.client else None)
    refusal = LIMITER.try_start(ip)
    if refusal:
        logger.warning(f"[LIMIT] call refused: {refusal}")
        return await refuse("busy", refusal)
    try:
        await websocket.send_json({"type": "waking"})
        try:
            run_pipeline = await get_agent()
        except Exception:
            logger.exception("The agent could not be loaded")
            return await refuse("error", "The server could not start. Please try again later.")
        await websocket.send_json({"type": "ready"})  # the page now turns on the mic
        await run_pipeline(websocket, api_key)
    finally:
        LIMITER.finish()
