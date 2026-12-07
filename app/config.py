"""Development (your own computer) or production (the cloud)?"""

import os


def production() -> bool:
    """In production everything heavy runs in the cloud, because the server is tiny."""
    return os.getenv("APP_ENV", "").strip().lower() == "production"
