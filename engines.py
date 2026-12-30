"""Local speech recognition on the CPU: faster-whisper (CTranslate2), Parakeet (sherpa-onnx) and
Cohere Transcribe (transcribe.cpp).

All load from an installed model folder and never reach the network. Vendor packages are
imported on first use.
"""

from __future__ import annotations

import importlib.util
import math
import os
import struct
import tempfile
import threading
import time
import wave
from array import array
from pathlib import Path
from typing import Any, Mapping, Optional

from .decode import MAX_INPUT_BYTES, SAMPLE_RATE, decode

REQUIRES = {"faster-whisper": ("faster_whisper",), "parakeet": ("sherpa_onnx", "numpy"),
            "cohere-transcribe": ("transcribe_cpp", "numpy")}
LANGUAGES = ("de", "en")
WINDOW = 30  # seconds decoded at once; bounds memory and allows cancellation


def missing(family: str) -> list[str]:
    return [name for name in REQUIRES[family] if importlib.util.find_spec(name) is None]


def _int(value: Any, default: int, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return max(low, min(value, high))


def load_options(family: str, options: Mapping[str, Any]) -> tuple:
    """Settings that need a new model instance when they change."""
    return (_int(options.get("cpu_threads"), min(4, os.cpu_count() or 1), 1, 64),)


def _stop(cancel: Optional[threading.Event], deadline: float) -> None:
    if (cancel is not None and cancel.is_set()) or time.monotonic() >= deadline:
        raise TimeoutError("cancelled or out of time")


class Whisper:
    def __init__(self, folder: Path, threads: int):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(str(folder), device="cpu", compute_type="int8",
                                  cpu_threads=threads, local_files_only=True)

    def transcribe(self, path: str, *, language, prompt, options, timeout, cancel) -> str:
        deadline = time.monotonic() + timeout
        kwargs = {
            "language": language, "initial_prompt": prompt or options.get("prompt") or None,
            "hotwords": options.get("hotwords") or None,
            "beam_size": _int(options.get("beam_size"), 5, 1, 10),
            "vad_filter": options.get("vad_filter") is True,
        }
        segments, info = self.model.transcribe(path, **kwargs)
        if language is None and info.language not in LANGUAGES:
            # Only German and English are supported: repeat with the likelier of the two.
            scores = dict(info.all_language_probs or [])
            kwargs["language"] = max(LANGUAGES, key=lambda code: scores.get(code, 0.0))
            segments, info = self.model.transcribe(path, **kwargs)
        parts = []
        for segment in segments:  # decoding happens while iterating
            _stop(cancel, deadline)
            parts.append(segment.text)
        return "".join(parts).strip()


def read_audio(path: str):
    """(sample rate, float32 samples) of 16-bit PCM WAV, Ogg/Opus, MP3 or FLAC."""
    import numpy

    with open(path, "rb") as source:
        head = source.read(4)
        fmt = {b"OggS": "ogg", b"fLaC": "flac"}.get(head)
        if fmt is None and (head[:3] == b"ID3" or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
            fmt = "mp3"
        if fmt:
            pcm = decode(head + source.read(MAX_INPUT_BYTES), fmt)
            if pcm is None:
                raise ValueError("audio could not be decoded")
            return SAMPLE_RATE, numpy.frombuffer(pcm, "<i2").astype("float32") / 32768
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        data = numpy.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype("float32") / 32768
        channels = wav.getnchannels()
        if channels > 1:
            data = data[: len(data) // channels * channels].reshape(-1, channels).mean(axis=1)
        return wav.getframerate(), data


def windows(samples, rate: int, seconds: int = WINDOW):
    """Cut long audio at the quietest 100 ms of each window's last five seconds."""
    size, step = seconds * rate, rate // 10
    start = 0
    while len(samples) - start > size:
        tail = range(start + size - 5 * rate, start + size - step, step)
        cut = min(tail, key=lambda i: float(abs(samples[i:i + step]).sum())) + step // 2
        yield samples[start:cut]
        start = cut
    yield samples[start:]


class Parakeet:
    def __init__(self, folder: Path, threads: int):
        import sherpa_onnx

        self.model = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(folder / "encoder.int8.onnx"), decoder=str(folder / "decoder.int8.onnx"),
            joiner=str(folder / "joiner.int8.onnx"), tokens=str(folder / "tokens.txt"),
            num_threads=threads, model_type="nemo_transducer", provider="cpu")

    def transcribe(self, path: str, *, language, prompt, options, timeout, cancel) -> str:
        # The model detects the language itself and takes neither a hint nor a prompt.
        deadline = time.monotonic() + timeout
        rate, samples = read_audio(path)
        parts = []
        for window in windows(samples, rate):
            _stop(cancel, deadline)
            stream = self.model.create_stream()
            stream.accept_waveform(rate, window)
            self.model.decode_stream(stream)
            parts.append(stream.result.text.strip())
        return " ".join(p for p in parts if p)


def resample(samples, rate: int, target: int = SAMPLE_RATE):
    """Band-limited (FFT) rate conversion of one window."""
    import numpy

    length = round(len(samples) * target / rate)
    if rate == target or not length:
        return samples[:length]
    spectrum = numpy.fft.rfft(samples)
    return (numpy.fft.irfft(spectrum[: length // 2 + 1], length) * (length / len(samples))).astype("float32")


class CohereTranscribe:
    def __init__(self, folder: Path, threads: int):
        import transcribe_cpp

        self.model = transcribe_cpp.Model(str(folder / "cohere-transcribe-2.0-nano-Q8_0.gguf"), backend="cpu")
        self.session = self.model.session(n_threads=threads)

    def transcribe(self, path: str, *, language, prompt, options, timeout, cancel) -> str:
        # The model takes a language but no prompt or vocabulary. Without a language it detects one of
        # its 14 and does not say which, so automatic mode cannot be narrowed to German and English.
        deadline = time.monotonic() + timeout
        rate, samples = read_audio(path)
        parts = []
        for window in windows(samples, rate):
            _stop(cancel, deadline)
            pcm = resample(window, rate)
            if len(pcm):
                parts.append(self.session.run(pcm, language=language).text.strip())
        return " ".join(p for p in parts if p)


ENGINES = {"faster-whisper": Whisper, "parakeet": Parakeet, "cohere-transcribe": CohereTranscribe}


def word_error_rate(reference: str, hypothesis: str) -> float:
    def words(text):
        return "".join(c if c.isalnum() else " " for c in text.lower()).split()

    ref, hyp = words(reference), words(hypothesis)
    row = list(range(len(hyp) + 1))
    for i, expected in enumerate(ref, 1):
        previous, row[0] = row[0], i
        for j, got in enumerate(hyp, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (expected != got))
    return row[-1] / max(len(ref), 1)


def _tone(path: str) -> None:
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(i / 6)))
                                 for i in range(SAMPLE_RATE)))


def check(meta: Mapping[str, Any], folder: str, args: Mapping[str, Any]) -> dict:
    """Smoke test (synthetic tone: proves loading and decoding, not accuracy) or benchmark."""
    family = meta["family"]
    started = time.monotonic()
    model = ENGINES[family](Path(folder), *load_options(family, {}))
    report: dict[str, Any] = {"seconds_load": round(time.monotonic() - started, 3)}

    def transcribe(path, language):
        return model.transcribe(path, language=language, prompt=None, options={}, timeout=600, cancel=None)

    if args.get("bench"):
        if not args.get("input"):
            raise ValueError("bench needs --input with an audio file")
        rate, samples = read_audio(args["input"])
        begun = time.monotonic()
        text = transcribe(args["input"], args["language"])
        report.update(seconds_inference=round(time.monotonic() - begun, 3),
                      seconds_audio=round(len(samples) / rate, 3), transcript=text)
        if args.get("reference"):
            report["word_error_rate"] = round(word_error_rate(args["reference"], text), 4)
        return report
    with tempfile.TemporaryDirectory() as work:
        tone = os.path.join(work, "tone.wav")
        _tone(tone)
        for language in meta["languages"]:
            if not isinstance(transcribe(tone, language), str):
                raise TypeError("engine returned no text")
    return report
