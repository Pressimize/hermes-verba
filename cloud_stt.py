"""Cloud speech recognition: Groq, Mistral Voxtral, OpenRouter and Fish Audio.

Endpoints and curated model IDs checked against the vendors' documentation and API descriptions on
2026-12-29.
"""

from __future__ import annotations

import base64
from typing import Any, Mapping

from . import catalogs
from .cloud import CloudStage, json_body, json_field, multipart
from .routing import StageError

MAX_UPLOAD_BYTES = 25 * 1000 * 1000


def _audio(path: str) -> tuple[str, str, bytes]:
    """(format, MIME type, data). Only WAV and Ogg can pass the silence check, so only they upload."""
    with open(path, "rb") as source:
        data = source.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise StageError("too_large")
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "wav", "audio/wav", data
    if data.startswith(b"OggS"):
        return "ogg", "audio/ogg", data
    raise StageError("unsupported_audio")


def _terms(options: Mapping[str, Any]) -> list[str]:
    value = options.get("vocabulary")
    if not isinstance(value, list):
        return []
    return [term.strip() for term in value if isinstance(term, str) and term.strip()][:100]


def _prompt(prompt: Any, options: Mapping[str, Any]) -> str:
    text = prompt or options.get("prompt") or ", ".join(_terms(options))
    return text if isinstance(text, str) else ""


class Groq(CloudStage):
    name = "groq"
    key_name = "GROQ_API_KEY"
    discovers = ("models",)
    models_url = "https://api.groq.com/openai/v1/models"
    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    models = {"whisper-large-v3-turbo": None, "whisper-large-v3": None}
    default_model = "whisper-large-v3-turbo"

    def discover(self, client, credential):
        reply = client.json(self.models_url, {"Authorization": f"Bearer {credential}"})
        models = []
        for item in catalogs.rows(reply.get("data")):
            model_id = item.get("id")
            # The list has no capability field: Groq's transcription models are the Whisper ones.
            if not isinstance(model_id, str) or "whisper" not in model_id:
                continue
            record = catalogs.model(model_id, codes=["en"] if model_id.endswith("-en") else [])
            if record and item.get("active") is False:
                record.update(deprecated=True, note="bei Groq nicht mehr aktiv")
            models.append(record)
        return {"models": models}

    def transcribe(self, path, *, language, prompt=None, model=None, options=None, timeout=30.0, cancel=None):
        options = options or {}
        chosen, key = self.model(model, language, options), self.key()
        fmt, mime, data = _audio(path)
        fields = [("model", chosen), ("response_format", "json")]
        if language:
            fields.append(("language", language))
        if _prompt(prompt, options):
            fields.append(("prompt", _prompt(prompt, options)))
        reply = self.post(self.url, {"Authorization": f"Bearer {key}"},
                          multipart(fields, "file", f"audio.{fmt}", mime, data), timeout, cancel)
        return json_field(reply, "text")


class Mistral(CloudStage):
    name = "mistral"
    key_name = "MISTRAL_API_KEY"
    discovers = ("models",)
    models_url = "https://api.mistral.ai/v1/models"
    url = "https://api.mistral.ai/v1/audio/transcriptions"
    models = dict.fromkeys((
        "voxtral-mini-transcribe-3-1", "voxtral-small-transcribe-3-1",
        "voxtral-mini-transcribe-3-0", "voxtral-small-transcribe-3-0"))
    default_model = "voxtral-mini-transcribe-3-1"

    def discover(self, client, credential):
        reply = client.json(self.models_url, {"Authorization": f"Bearer {credential}"})
        return {"models": catalogs.mistral_models(reply, "audio_transcription")}

    def transcribe(self, path, *, language, prompt=None, model=None, options=None, timeout=30.0, cancel=None):
        chosen, key = self.model(model, language, options), self.key()
        fmt, mime, data = _audio(path)
        fields = [("model", chosen)]
        if language:
            fields.append(("language", language))
        fields += [("context_bias", term) for term in _terms(options or {})]  # takes no free prompt
        reply = self.post(self.url, {"Authorization": f"Bearer {key}"},
                          multipart(fields, "file", f"audio.{fmt}", mime, data), timeout, cancel)
        return json_field(reply, "text")


class OpenRouter(CloudStage):
    name = "openrouter"
    key_name = "OPENROUTER_API_KEY"
    discovers = ("models",)
    url = "https://openrouter.ai/api/v1/audio/transcriptions"
    # model -> takes ``keyterms`` (else ``prompt``, honoured by some of its providers only)
    models = {
        "mistralai/voxtral-mini-transcribe-3-1": True,
        "mistralai/voxtral-small-transcribe-3-1": True,
        "openai/whisper-large-v3-turbo": False,
        "openai/whisper-large-v3": False,
        "openai/gpt-4o-mini-transcribe": True,
        "openai/gpt-4o-transcribe": True,
    }
    default_model = "mistralai/voxtral-mini-transcribe-3-1"

    def describe(self, model_id):
        return {"keyterms": self.models[model_id]}

    def discover(self, client, credential):
        """Both public lists, so no key is sent: expiry from the model list, the rest from the other."""
        listing = client.json("https://openrouter.ai/api/v1/models", params={"output_modalities": "transcription"})
        details = client.json("https://openrouter.ai/api/v1/audio/transcriptions/models")
        extra = {}
        for item in catalogs.rows(details.get("data")):
            for output in item.get("output_modalities") or []:
                if isinstance(output, dict) and output.get("type") == "transcription":
                    extra[item.get("id")] = output
        models = []
        for item in catalogs.rows(listing.get("data")):
            model_id = item.get("id")
            if not isinstance(model_id, str) or model_id.endswith(":batch"):  # asynchronous only
                continue
            output = extra.get(model_id)
            codes = (output or {}).get("languages")
            # Without the details nothing is known about its options: keep the curated value.
            known = {} if output is None else {
                "keyterms": "keyterms" in (output.get("supported_parameters") or {})}
            record = catalogs.model(model_id, item.get("name"), codes, **known)
            expires = catalogs.text(item.get("expiration_date"), 10)
            if record and expires:
                record.update(deprecated=True, note=f"wird am {expires} abgeschaltet")
            models.append(record)
        return {"models": models}

    def transcribe(self, path, *, language, prompt=None, model=None, options=None, timeout=30.0, cancel=None):
        options = options or {}
        record = self.info(model, language, options)
        chosen, key = record["id"], self.key()
        fmt, _, data = _audio(path)
        request: dict[str, Any] = {
            "model": chosen, "input_audio": {"data": base64.b64encode(data).decode("ascii"), "format": fmt}}
        if language:
            request["language"] = language
        if record.get("keyterms"):
            if _terms(options):
                request["keyterms"] = _terms(options)
        elif _prompt(prompt, options):
            request["prompt"] = _prompt(prompt, options)
        reply = self.post(self.url, {"Authorization": f"Bearer {key}"}, json_body(request), timeout, cancel)
        return json_field(reply, "text")


class FishAudio(CloudStage):
    name = "fish-audio"  # Fish has no list of its recognition models: curated only
    key_name = "FISH_API_KEY"
    url = "https://api.fish.audio/v1/asr"
    # model -> takes ``keyterms``. ``transcribe-1`` retires on 2026-12-31 and is left out.
    models = {"transcribe-2-pro": True, "transcribe-1-pro": False}
    default_model = "transcribe-2-pro"

    def describe(self, model_id):
        return {"keyterms": self.models[model_id]}

    def transcribe(self, path, *, language, prompt=None, model=None, options=None, timeout=30.0, cancel=None):
        chosen, key = self.model(model, language, options), self.key()
        fmt, mime, data = _audio(path)
        # Plain text: no speaker markers and no "[laughter]" cues.
        fields = [("diarize", "false"), ("tag_audio_events", "false")]
        if language:
            fields.append(("language", language))
        if self.models[chosen]:
            fields += [("keyterms", term) for term in _terms(options or {})]
        # The model is a header; without an exact one Fish bills its old default.
        reply = self.post(self.url, {"Authorization": f"Bearer {key}", "model": chosen},
                          multipart(fields, "audio", f"audio.{fmt}", mime, data), timeout, cancel)
        return json_field(reply, "text")


STAGES = {"groq": Groq, "mistral": Mistral, "openrouter": OpenRouter, "fish-audio": FishAudio}
