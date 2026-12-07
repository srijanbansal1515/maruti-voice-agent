"""Downloads the models and precomputes the embeddings: python -m app.prepare

The Dockerfile runs this while building, so the server starts quickly and needs no downloads.
"""

from app.tools.faq import get_index
from app.tools.troubleshoot import load_trees
from app.voice import ensure_voice

if __name__ == "__main__":
    ensure_voice()
    get_index()
    load_trees()
