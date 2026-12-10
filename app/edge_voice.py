"""Production's text to speech: Microsoft Edge's free online voice, with Piper as a backup.

Edge's voice needs almost no CPU here, but it is an unofficial service that may stop working
at any time. If it does, we load Piper, so the caller still hears something.
"""

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing

import edge_tts
import miniaudio
import numpy as np
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

from app.config import EDGE_RATE, PIPER_LENGTH_SCALE
from app.llm_failover import CircuitBreaker

VOICE = "en-IN-PrabhatNeural"  # an Indian man, like our Piper voice
RATE = 24000
WAIT = 6.0  # longest wait for the next piece, in seconds. Piper is even slower on a tiny server
BATCH = 3  # decode after every 3 pieces, about 0.4 seconds of speech
QUIET = 300  # anything softer than this (out of 32,767) counts as silence
BREAKER = CircuitBreaker()  # after a failure, use Piper for a minute before trying Edge again


def decode(mp3: bytes) -> np.ndarray:
    sound = miniaudio.decode(
        mp3, output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1, sample_rate=RATE
    )
    return np.frombuffer(sound.samples, dtype=np.int16)


def speech_range(sound: np.ndarray) -> tuple[int, int]:
    """Where the speech starts and ends, leaving out the long silences Edge adds around it."""
    loud = np.flatnonzero(np.abs(sound.astype(np.int32)) > QUIET)
    if not loud.size:
        return 0, 0
    start, end = loud[0] - RATE // 10, loud[-1] + RATE // 5  # keep a little, to sound natural
    return max(0, int(start)), min(len(sound), int(end))


async def edge_audio(text: str) -> AsyncIterator[bytes]:
    """Streams the speech as it arrives. Raises an error if Edge is slow or broken."""
    mp3, pieces, sent, finished = b"", 0, 0, False
    stream = edge_tts.Communicate(text, VOICE, rate=EDGE_RATE, max_retries=0).stream()
    async with aclosing(stream):
        while not finished:
            try:
                piece = await asyncio.wait_for(anext(stream), WAIT)
            except StopAsyncIteration:
                finished = True
            else:
                if piece["type"] != "audio":
                    continue
                mp3 += piece["data"]
                pieces += 1
                if pieces % BATCH:
                    continue
            # MP3 pieces depend on earlier ones, so decode everything again and keep only what
            # is new. It sounds wasteful, but decoding 10 seconds takes about 2 ms.
            sound = decode(mp3)
            start, end = speech_range(sound)
            sent = max(sent, start)
            if end > sent:
                yield sound[sent:end].tobytes()
                sent = end


async def piper_audio(text: str) -> AsyncIterator[tuple[bytes, int]]:
    def load():
        from app.voice import load_voice  # here, not at the top: Piper is big, rarely needed

        return load_voice()

    voice = await asyncio.to_thread(load)

    from app.voice import SPEAKER_ID, SynthesisConfig

    config = SynthesisConfig(speaker_id=SPEAKER_ID, length_scale=PIPER_LENGTH_SCALE)
    sentences = voice.synthesize(text, config)
    while (chunk := await asyncio.to_thread(next, sentences, None)) is not None:
        yield chunk.audio_int16_bytes, chunk.sample_rate


class EdgeTTSService(TTSService):
    def __init__(self, breaker: CircuitBreaker = BREAKER):
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model=None, voice=VOICE, language=None),
        )
        self._breaker = breaker

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Pipecat calls this for each sentence."""
        if not any(c.isalnum() for c in text):
            return  # nothing to say, like "..."
        try:
            async with aclosing(self._speak(text)) as audio:
                async for pcm, rate in audio:
                    yield TTSAudioRawFrame(pcm, rate, 1, context_id=context_id)
        except Exception as e:
            logger.error(f"[TTS] no voice works: {type(e).__name__} {e}")
            yield ErrorFrame(error=f"Speech failed: {e}")

    async def _speak(self, text: str) -> AsyncIterator[tuple[bytes, int]]:
        if not self._breaker.seconds_left("edge"):
            spoke, start = False, time.monotonic()
            try:
                async with aclosing(edge_audio(text)) as audio:
                    async for pcm in audio:
                        if not spoke:
                            took = (time.monotonic() - start) * 1000
                            logger.info(f"[TTS] edge took {took:.0f} ms to its first sound")
                        spoke = True
                        yield pcm, RATE
                if spoke:
                    return
                raise RuntimeError("no sound")
            except Exception as e:
                # If it broke mid-sentence, Piper repeats the sentence: better than losing half.
                self._breaker.trip("edge")
                logger.warning(f"[TTS] edge failed, using Piper: {type(e).__name__} {e}"[:200])
        async with aclosing(piper_audio(text)) as audio:
            async for sound in audio:
                yield sound
