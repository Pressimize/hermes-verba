"""Amplitude gate for 16-bit PCM WAV and Ogg/Opus. Not a voice activity detector."""

from __future__ import annotations

import io
import math
import sys
import wave
from array import array
from typing import Callable, Optional

from .decode import MAX_INPUT_BYTES, SAMPLE_RATE, decode

DEFAULT_THRESHOLD = 100  # int16 RMS, about -50 dBFS


def is_silent(path: str, threshold: float = DEFAULT_THRESHOLD) -> Optional[bool]:
    """True: no 30 ms window reaches *threshold*. None: cannot tell (damaged, unsupported, no decoder)."""
    try:
        with open(path, "rb") as source:
            head = source.read(4)
            if head == b"OggS":
                pcm = decode(head + source.read(MAX_INPUT_BYTES), "ogg")
                return None if pcm is None else _quiet(io.BytesIO(pcm).read, SAMPLE_RATE * 30 // 1000 * 2, threshold)
        with wave.open(path, "rb") as wav:
            if wav.getsampwidth() != 2:
                return None
            frames = max(1, wav.getframerate() * 30 // 1000)
            return _quiet(wav.readframes, frames, threshold)
    except (OSError, EOFError, wave.Error):
        return None


def _quiet(read: Callable[[int], bytes], size: int, threshold: float) -> bool:
    while True:
        data = read(size)
        samples = array("h")
        samples.frombytes(data[: len(data) - len(data) % 2])
        if not samples:
            return True
        if sys.byteorder == "big":
            samples.byteswap()
        if math.sqrt(sum(s * s for s in samples) / len(samples)) >= threshold:
            return False
