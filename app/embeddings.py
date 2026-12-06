"""Turns text into numbers that capture its meaning. Shared by the FAQ and troubleshooting."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parent.parent
MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)  # load the model only once
def _model() -> TextEmbedding:
    return TextEmbedding(MODEL, cache_dir=str(ROOT / "models" / "fastembed"))


def embed(texts: list[str]) -> np.ndarray:
    vectors = np.array(list(_model().embed(texts)))
    # Scale every vector to length 1; then a dot product IS the cosine similarity.
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
