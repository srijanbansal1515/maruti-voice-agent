"""The Piper voice: downloads it the first time, and loads it only once."""

import os
from functools import lru_cache
from pathlib import Path

import certifi
import onnxruntime
from loguru import logger
from pipecat.services.piper.tts import PiperVoice, SynthesisConfig  # noqa: F401
from piper.download_voices import download_voice

# Labelled "US", but it contains 18 English speakers with different accents. Number 3 ("ksp")
# is an Indian man, recorded by Carnegie Mellon University and licensed for any use.
# For an Indian woman use 15 ("axb"), whose licence isn't stated.
VOICE = "en_US-arctic-medium"
SPEAKER_ID = 3
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


_piper_load = PiperVoice.load


@lru_cache(maxsize=1)
def _load_once(model_path: Path, use_cuda: bool = False) -> PiperVoice:
    # By default, Piper keeps the memory that its longest sentence needed (160 MB or more).
    # These settings give it back after each sentence.
    options = onnxruntime.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.intra_op_num_threads = int(os.getenv("PIPER_THREADS") or 0)  # 0 = automatic
    # Piper has no way to pass these in, so it gets ours when it asks for the default ones.
    default = onnxruntime.SessionOptions
    onnxruntime.SessionOptions = lambda: options
    try:
        return _piper_load(model_path, use_cuda=use_cuda)
    finally:
        onnxruntime.SessionOptions = default


# Pipecat loads the voice again for every call. This makes all calls share one copy.
# (Piper allows several calls to use a voice at the same time.)
PiperVoice.load = staticmethod(_load_once)


def load_voice() -> PiperVoice:
    """The voice, loading it if this is the first time."""
    return PiperVoice.load(MODELS_DIR / f"{VOICE}.onnx", use_cuda=False)  # as Pipecat calls it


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
