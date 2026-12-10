"""Development (your own computer) or production (the cloud)?"""

import os

# How fast the assistant speaks. Edge: a percentage, "+0%" is normal.
# Piper: how long each sound lasts, 1.0 is normal and smaller is faster (0.85 = about 15% faster).
EDGE_RATE = "+15%"
PIPER_LENGTH_SCALE = 0.85


def production() -> bool:
    """In production everything heavy runs in the cloud, because the server is tiny."""
    return os.getenv("APP_ENV", "").strip().lower() == "production"
