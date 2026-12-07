"""Downloads the Piper voice into models/ the first time the server starts."""

import os
from pathlib import Path

import certifi
from loguru import logger
from piper.download_voices import download_voice

# Labelled "US", but it contains 18 English speakers with different accents. Number 3 ("ksp")
# is an Indian man, recorded by Carnegie Mellon University and licensed for any use.
# For an Indian woman use 15 ("axb"), whose licence isn't stated.
VOICE = "en_US-arctic-medium"
SPEAKER_ID = 3
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def ensure_voice() -> None:
    model = MODELS_DIR / f"{VOICE}.onnx"
    if not model.exists():
        logger.info(f"Downloading Piper voice {VOICE} (about 77 MB, first run only)...")
        MODELS_DIR.mkdir(exist_ok=True)
        # Python from python.org on macOS has no root certificates, so HTTPS
        # downloads fail unless we point it at certifi's list.
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        download_voice(VOICE, MODELS_DIR)
    logger.info(f"Piper voice ready: {VOICE} ({model.stat().st_size / 1e6:.1f} MB)")
