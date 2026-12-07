"""Turns text into numbers that capture its meaning. Shared by the FAQ and troubleshooting."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parent.parent
MODEL = "BAAI/bge-small-en-v1.5"
SAVED = ROOT / "models" / "embeddings"


@lru_cache(maxsize=1)  # load the model only once
def _model() -> TextEmbedding:
    # One thread and no memory pool: slightly slower, but uses much less memory.
    return TextEmbedding(
        MODEL,
        cache_dir=str(ROOT / "models" / "fastembed"),
        threads=1,
        enable_cpu_mem_arena=False,
    )


def embed(texts: list[str]) -> np.ndarray:
    vectors = np.array(list(_model().embed(texts)))
    # Scale every vector to length 1; then a dot product IS the cosine similarity.
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed_once(texts: list[str]) -> np.ndarray:
    """For texts that rarely change, like the FAQ: work it out once and save it to a file."""
    # The file is named after its contents, so editing the FAQ makes a new file.
    name = hashlib.sha256(json.dumps([MODEL, texts]).encode()).hexdigest()[:16]
    file = SAVED / f"{name}.npy"
    if file.exists():
        return np.load(file)
    vectors = embed(texts)
    SAVED.mkdir(parents=True, exist_ok=True)
    np.save(file, vectors)
    return vectors
