"""Troubleshooting tools. The steps come from decision trees in data/troubleshoot.json.

Our code, not the LLM, remembers which step the customer is on. The LLM only passes
answers in and reads questions out, so it can't make up its own fixes.
"""

import asyncio
import json
import re
from functools import lru_cache

import numpy as np
from loguru import logger
from pipecat.services.llm_service import FunctionCallParams

from app.embeddings import ROOT, embed, embed_once
from app.safety import find_hazards, new_hazards, roadside_info, safety_message
from app.session import CallSession

_data = json.loads((ROOT / "data" / "troubleshoot.json").read_text(encoding="utf-8"))
TREES: dict[str, dict] = {t["id"]: t for t in _data["trees"]}
COMMON_KEYWORDS: dict[str, list[str]] = _data["common_keywords"]
# How close a description must be to a tree's examples. Measured: real matches score about
# 0.87 and up, other car problems ("my wipers are not working") up to about 0.74.
THRESHOLD = 0.80
MAX_UNCLEAR = 2
_UNSURE = re.compile(r"\b(?:not sure|unsure|don't know|no idea|can't tell|cannot tell|maybe)\b")


# --- Finding the right tree ---


@lru_cache(maxsize=1)
def _examples() -> tuple[list[str], np.ndarray]:
    pairs = [(t["id"], e) for t in TREES.values() for e in t["examples"]]
    return [tree for tree, _ in pairs], embed_once([example for _, example in pairs])


def load_trees() -> None:
    _examples()
    logger.info(f"Troubleshooting ready: {len(TREES)} trees")


def find_tree(description: str) -> tuple[str | None, float]:
    trees, vectors = _examples()
    scores = vectors @ embed([description])[0]
    best = int(np.argmax(scores))
    score = float(scores[best])
    return (trees[best] if score >= THRESHOLD else None), score


# --- Understanding an answer ---


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[^\w' ]", " ", text.lower().replace("’", "'")).split())


def _mentions(answer: str, keyword: str) -> bool:
    found = re.search(rf"\b{re.escape(keyword)}\b", answer)
    # "not soft" must not count as "soft"
    return bool(found) and not re.search(r"(?:\b(?:no|not)|n't)(?: \w+)? $", answer[: found.start()])


def choose(options: list[dict], answer: str) -> dict | None:
    """The option the customer means, or None if that's unclear."""
    answer = _clean(answer)
    for option in options:
        if answer == _clean(option["label"]):
            return option
    if _UNSURE.search(answer):
        return None

    def matches(option: dict) -> bool:
        words = [w for k in option["keywords"] for w in COMMON_KEYWORDS.get(k, [k])]
        return any(_mentions(answer, w) for w in words)

    chosen = [o for o in options if matches(o)]
    if len(chosen) > 1:  # "yes, it doesn't start": go by the first word
        first = answer.split()[0]
        chosen = [
            o for o in chosen
            if any(first in COMMON_KEYWORDS[k] for k in o["keywords"] if k in COMMON_KEYWORDS)
        ]  # fmt: skip
    return chosen[0] if len(chosen) == 1 else None


# --- Moving through a tree ---


def _go_to(session: CallSession, node_id: str) -> dict:
    """Move to a node, and describe it for the LLM."""
    node = TREES[session.tree]["nodes"][node_id]
    session.node, session.unclear, session.moved_on_turn = node_id, 0, session.turn
    if "end" not in node:
        options = [o["label"] for o in node["options"]]
        return {"status": "question", "say": node["say"], "options": options}

    logger.info(f"[TROUBLESHOOT] tree={session.tree} finished at {node_id}: {node['end']}")
    session.tree = session.node = None
    result = {"status": node["end"], "say": node["say"]}
    if node["end"] == "book_service":
        result["service_type"] = node["service_type"]
        result["next"] = f"Offer to book this service: {node['service_type']}."
    elif node["end"] == "roadside_assistance":
        result["say"] += " " + roadside_info()
    return result


def _safety_result(text: str, session: CallSession) -> dict | None:
    """Second net: the SafetyGuard checks the customer's words, this checks the LLM's."""
    danger = find_hazards(text)
    new_hazards(text, session)
    if danger or session.hazards:
        return {"status": "safety", "say": safety_message(danger or session.hazards)}
    return None


def start(session: CallSession, description: str) -> dict:
    if unsafe := _safety_result(description, session):
        return unsafe
    tree, score = find_tree(description)
    logger.info(f"[TROUBLESHOOT] {description!r} -> {tree or 'NO MATCH'} ({score:.2f})")
    if tree is None:
        return {
            "status": "no_match",
            "next": "Say you cannot diagnose this. Offer a general check-up or a human callback.",
        }
    if tree == session.tree:  # the LLM called this again instead of next_troubleshooting_step
        return _go_to(session, session.node)
    session.tree = tree
    return _go_to(session, TREES[tree]["start"])


def next_step(session: CallSession, answer: str) -> dict:
    if unsafe := _safety_result(answer, session):
        return unsafe
    if session.tree is None:
        return {"status": "not_started", "next": "Call start_troubleshooting first."}
    tree = TREES[session.tree]
    node = tree["nodes"][session.node]
    if session.moved_on_turn == session.turn:
        # The customer hasn't spoken since this question, so the LLM is guessing.
        return {"status": "wait", "say": node["say"], "next": "Ask this and wait for the answer."}

    option = choose(node["options"], answer)
    logger.info(
        f"[TROUBLESHOOT] tree={session.tree} node={session.node} answer={answer!r}"
        f" -> {option['next'] if option else 'UNCLEAR'}"
    )
    if option:
        return _go_to(session, option["next"])
    unclear = session.unclear + 1
    if unclear >= MAX_UNCLEAR:
        return _go_to(session, tree["if_unclear"])
    result = _go_to(session, session.node)  # ask the same question again
    session.unclear = unclear
    return {**result, "status": "unclear"}


# --- The LLM tools ---


async def start_troubleshooting(params: FunctionCallParams, issue_description: str):
    """Start diagnosing a problem with the customer's car. Returns the first question to ask.

    Args:
        issue_description: The problem in one short English sentence.
    """
    result = await asyncio.to_thread(start, params.app_resources, issue_description)
    await params.result_callback(result)


async def next_troubleshooting_step(params: FunctionCallParams, answer: str):
    """Give the customer's answer to the current troubleshooting question. Returns what to say next.

    Args:
        answer: The customer's answer, in their own words.
    """
    await params.result_callback(next_step(params.app_resources, answer))


TROUBLESHOOTING_TOOLS = [start_troubleshooting, next_troubleshooting_step]
