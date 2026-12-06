"""search_faq: finds the FAQ entries closest in meaning to a question.

How it works: a small model turns each text into a list of numbers (an "embedding"),
and texts with similar meaning get similar numbers. We embed the FAQ once at startup,
embed each question as it comes, and pick the closest entries.
"""

import asyncio
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from loguru import logger
from pipecat.services.llm_service import FunctionCallParams

ROOT = Path(__file__).resolve().parent.parent.parent
FAQ_FILE = ROOT / "data" / "faq.md"
MODEL = "BAAI/bge-small-en-v1.5"
# Measured: questions our FAQ covers score about 0.69 and up, most others below 0.64.
DEFAULT_THRESHOLD = 0.65
TOP_K = 3


def parse_faq(text: str) -> list[dict]:
    """Split the file into chunks. One question with its answer = one chunk."""
    pairs = re.findall(r"^## Q: (.+)\nA: (.+)$", text, flags=re.MULTILINE)
    return [{"question": q.strip(), "answer": a.strip()} for q, a in pairs]


class FaqIndex:
    def __init__(self, entries: list[dict]):
        self.entries = entries
        self._model = TextEmbedding(MODEL, cache_dir=str(ROOT / "models" / "fastembed"))
        self._vectors = self._embed([f"{e['question']} {e['answer']}" for e in entries])

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(texts)))
        # Scale every vector to length 1; then a dot product IS the cosine similarity.
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, query: str) -> list[dict]:
        """The closest entries, best first. A score of 1.0 means identical meaning."""
        scores = self._vectors @ self._embed([query])[0]
        best = np.argsort(scores)[::-1][:TOP_K]
        return [{**self.entries[i], "score": round(float(scores[i]), 3)} for i in best]


@lru_cache(maxsize=1)  # build once, then reuse for every call
def get_index() -> FaqIndex:
    index = FaqIndex(parse_faq(FAQ_FILE.read_text(encoding="utf-8")))
    logger.info(f"FAQ ready: {len(index.entries)} entries")
    return index


def threshold() -> float:
    return float(os.getenv("FAQ_THRESHOLD") or DEFAULT_THRESHOLD)


def lookup(query: str) -> dict:
    """Search and apply the threshold. Weak matches are dropped so the LLM can't use them."""
    results = get_index().search(query)
    found = results[0]["score"] >= threshold()
    scores = ", ".join(f"{r['score']:.2f} {r['question']!r}" for r in results)
    logger.info(
        f"[FAQ] {query!r} -> {'found' if found else 'NOT FOUND'}"
        f" (threshold {threshold():.2f}) | {scores}"
    )
    if not found:
        return {"status": "not_found"}
    return {"status": "found", "results": results}


async def lookup_async(query: str) -> dict:
    # In a thread, so the embedding maths doesn't pause anyone's audio.
    return await asyncio.to_thread(lookup, query)


# Pipecat reads the signature and docstring below to describe this tool to the LLM.
async def search_faq(params: FunctionCallParams, query: str):
    """Look up the answer to a customer's question. Call this before answering any factual
    question about cars, warranty, service, finance, insurance, documents, accessories,
    roadside help, recalls or complaints.

    Args:
        query: The customer's question as one complete English sentence, including any
            details from earlier in the conversation.
    """
    try:
        result = await lookup_async(query)
    except Exception:
        # Always send a result back, or the LLM waits for one and the bot goes silent.
        logger.exception("[FAQ] search failed")
        result = {"status": "not_found"}
    await params.result_callback(result)
