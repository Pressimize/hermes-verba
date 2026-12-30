"""Speech recognition on the user's own CrispASR server, meant to run Cohere Transcribe 2 Nano (Q8).

OpenAI multipart ``POST /v1/audio/transcriptions`` and ``GET /v1/models``. CrispASR runs the model it was
started with, whatever ``model`` says. Ogg is decoded here, so the server only ever gets WAV.
"""

from __future__ import annotations

import io
import re
import time
import wave

from . import catalogs
from .cloud import json_field, multipart
from .cloud_stt import MAX_UPLOAD_BYTES, _audio
from .decode import DEFAULT_TIMEOUT, SAMPLE_RATE, decode
from .routing import StageError
from .selfhosted import SelfHosted


def _wav(path: str, timeout: float) -> bytes:
    fmt, _, data = _audio(path)
    if fmt == "wav":
        return data
    pcm = decode(data, fmt, max(0.1, min(timeout, DEFAULT_TIMEOUT)))
    if pcm is None:
        raise StageError("unsupported_audio")
    if len(pcm) > MAX_UPLOAD_BYTES:
        raise StageError("too_large")
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(SAMPLE_RATE)
        target.writeframes(pcm)
    return out.getvalue()


class CrispASR(SelfHosted):
    name = "crispasr"
    key_name = "CRISPASR_API_KEY"
    key_pattern = r"CRISPASR_[A-Z0-9_]{1,40}"
    discovers = ("models",)
    default_model = "cohere-transcribe-2-nano-q8"

    def discover(self, client, credential):
        url, key = credential.split("\n", 1)
        reply = client.json(url + "/v1/models", {"Authorization": f"Bearer {key}"})
        # CrispASR reports the loaded model as its file path on the server: keep the file name.
        return {"models": [catalogs.model(re.split(r"[/\\]", item["id"])[-1])
                           for item in catalogs.rows(reply.get("data")) if isinstance(item.get("id"), str)]}

    def transcribe(self, path, *, language, prompt=None, model=None, options=None, timeout=30.0, cancel=None):
        # Cohere takes no prompt or vocabulary.
        deadline = time.monotonic() + timeout
        url, key = self.server(options), self.key(options)
        chosen = self.info(model, language, options)["id"]
        data = _wav(path, timeout)
        # Always sent: without it the server applies its own default, which may be English.
        fields = [("model", chosen), ("response_format", "json"), ("language", language or "auto")]
        reply = self.post(url + "/v1/audio/transcriptions", {"Authorization": f"Bearer {key}"},
                          multipart(fields, "file", "audio.wav", "audio/wav", data),
                          deadline - time.monotonic(), cancel)
        return json_field(reply, "text")
