"""Downloads the Piper voice into models/ the first time the server starts."""

import os
from pathlib import Path

import certifi
from loguru import logger
from piper.download_voices import download_voice

# Piper has no Indian English voice, so this is a British one.
VOICE = "en_GB-jenny_dioco-medium"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def ensure_voice() -> None:
    model = MODELS_DIR / f"{VOICE}.onnx"
    if not model.exists():
        logger.info(f"Downloading Piper voice {VOICE} (about 63 MB, first run only)...")
        MODELS_DIR.mkdir(exist_ok=True)
        # Python from python.org on macOS has no root certificates, so HTTPS
        # downloads fail unless we point it at certifi's list.
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        download_voice(VOICE, MODELS_DIR)
    logger.info(f"Piper voice ready: {VOICE} ({model.stat().st_size / 1e6:.1f} MB)")
