"""Development (your own computer) or production (the cloud)?"""

import os

# How fast the assistant speaks. Edge: a percentage, "+0%" is normal.
# Piper: how long each sound lasts, 1.0 is normal and smaller is faster (0.85 = about 15% faster).
EDGE_RATE = "+15%"
PIPER_LENGTH_SCALE = 0.85

# PLACEHOLDER, not a real helpline. Must not be relied on. Read out when we give up on a call.
SUPPORT_PHONE = "1800 000 0000"


def production() -> bool:
    """In production everything heavy runs in the cloud, because the server is tiny."""
    return os.getenv("APP_ENV", "").strip().lower() == "production"
