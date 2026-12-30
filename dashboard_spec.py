"""What the dashboard page shows and accepts for Verba. ``dashboard/plugin_api.py`` reads this."""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from . import STAGES as ADAPTERS
from . import cloud_stt, crispasr, engines
from .cloud import secret
from .models import load_catalog
from .provider import VerbaProvider

TITLE = "Verba – Spracherkennung"
INTRO = "Wandelt Aufnahmen in Text um. Die Stufen werden von oben nach unten versucht, bis eine antwortet."
TEST_NOTE = ("Der Test sendet einen selbst erzeugten Ton von einer Sekunde, keine Aufnahme von dir. Er zeigt, "
             "ob eine Stufe antwortet, nicht wie gut sie Sprache erkennt.")
SECTION = "stt"
KEYS = [
    {"name": "CRISPASR_API_KEY", "label": "CrispASR (eigener Server)"},
    {"name": "GROQ_API_KEY", "label": "Groq"},
    {"name": "MISTRAL_API_KEY", "label": "Mistral"},
    {"name": "OPENROUTER_API_KEY", "label": "OpenRouter"},
    {"name": "FISH_API_KEY", "label": "Fish Audio"},
]
FAMILIES = {"faster-whisper": "faster-whisper (Whisper, mehrsprachig)",
            "parakeet": "Parakeet (NVIDIA, erkennt die Sprache selbst)",
            "cohere-transcribe": "Cohere Transcribe 2 Nano (mehrsprachig; automatisch auch andere Sprachen als DE/EN)"}

GLOBAL_FIELDS = [
    {"key": "local_only", "label": "Nur lokal", "type": "bool"},
    {"key": "language", "label": "Sprache", "type": "select", "target": "hermes",
     "options": [{"value": "auto", "label": "Automatisch (Deutsch oder Englisch)"},
                 {"value": "de", "label": "Deutsch"}, {"value": "en", "label": "Englisch"},
                 {"value": "", "label": "Wie in Hermes (stt.language, Vorgabe: Englisch)"}],
     "help": "Sprachhinweis, den Hermes an Verba übergibt (stt.verba.language). Ohne ihn gilt stt.language, "
             "und das steht bei Hermes auf Englisch: deutsche Aufnahmen kommen dann übersetzt zurück."},
    {"key": "chain_timeout", "label": "Zeitlimit der ganzen Kette (s)", "type": "number", "min": 1, "max": 600,
     "placeholder": "60"},
    {"key": "silence_threshold", "label": "Stille-Schwelle (RMS)", "type": "number", "min": 0, "max": 32767,
     "placeholder": "100",
     "help": "Lautstärke-Schwelle, unter der eine Aufnahme als Stille gilt und keine Stufe sie bekommt."},
]

_THREADS = {"key": "cpu_threads", "label": "CPU-Threads", "type": "int", "min": 1, "max": 64, "placeholder": "4"}
_VOCABULARY = {"key": "vocabulary", "label": "Fachbegriffe (ein Eintrag je Zeile)", "type": "list"}
_PROMPT = {"key": "prompt", "label": "Prompt (Kontext für die Erkennung)", "type": "text"}


_MODEL = {"key": "model", "label": "Modell", "type": "model"}  # options come from the stage's catalog


def _cloud(stage: str, label: str, fields: list) -> dict[str, Any]:
    return {"label": label, "key_name": cloud_stt.STAGES[stage].key_name,
            "default_model": cloud_stt.STAGES[stage].default_model,
            "sends": f"die Aufnahme (und Sprache, Prompt, Fachbegriffe) an {label}",
            "fields": [_MODEL, *fields]}


def _variants(family: str) -> list[dict[str, str]]:
    """The offline model catalog's variants of a local family."""
    return [{"value": meta["variant"], "label": meta["variant"]} for meta in load_catalog().values()
            if meta["family"] == family]


STAGES: dict[str, dict[str, Any]] = {
    "faster-whisper": {"label": "faster-whisper (CPU)", "fields": [
        {"key": "model", "label": "Modellvariante", "type": "select",
         "options": [{"value": "", "label": "Aktives Modell"}, {"value": "auto", "label": "Automatisch nach freiem RAM"}]
         + _variants("faster-whisper")},
        {"key": "beam_size", "label": "Beam-Größe", "type": "int", "min": 1, "max": 10, "placeholder": "5"},
        {"key": "vad_filter", "label": "Sprechpausen herausfiltern (VAD)", "type": "bool"},
        _THREADS, _PROMPT,
        {"key": "hotwords", "label": "Hotwords", "type": "text"}]},
    "parakeet": {"label": "Parakeet (CPU)", "fields": [_THREADS]},
    "cohere-transcribe": {"label": "Cohere Transcribe (CPU)", "fields": [_THREADS]},
    "crispasr": {"label": "CrispASR (eigener Server)", "key_name": crispasr.CrispASR.key_name, "self_hosted": True,
                 "default_model": crispasr.CrispASR.default_model,
                 "sends": "die Aufnahme (und Sprache) an deinen CrispASR-Server", "fields": [
        {"key": "base_url", "label": "Server-Adresse", "type": "url", "required": True,
         "help": "Zum Beispiel https://crispasr.example.org. http nur für private Adressen."},
        {"key": "model", "label": "Modell", "type": "model", "manual": True},
        {"key": "key_env", "label": "Name des Schlüssels in .env (leer = CRISPASR_API_KEY)", "type": "text",
         "pattern": crispasr.CrispASR.key_pattern}]},
    "groq": _cloud("groq", "Groq", [_PROMPT, _VOCABULARY]),
    "mistral": _cloud("mistral", "Mistral", [_VOCABULARY]),
    "openrouter": _cloud("openrouter", "OpenRouter", [
        dict(_PROMPT, unless="keyterms"), _VOCABULARY]),
    "fish-audio": _cloud("fish-audio", "Fish Audio", [
        dict(_VOCABULARY, needs="keyterms")]),
}


def missing(stage: str) -> list[str]:
    """What keeps *stage* from running, without contacting anyone."""
    if ADAPTERS[stage].remote:
        name = ADAPTERS[stage].key_name
        return [] if secret(name) else [f"Schlüssel {name}"]
    out = [f"Python-Paket {package}" for package in engines.missing(stage)]
    store = ADAPTERS[stage]._store()
    if not any(meta["family"] == stage and store.usable(model_id) for model_id, meta in store.catalog.items()):
        out.append("aktiviertes Modell")
    return out


def run_test(settings: Mapping[str, Any], language: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="verba-test-") as work:
        tone = os.path.join(work, "tone.wav")
        engines._tone(tone)
        audio = Path(tone).read_bytes()
        provider = VerbaProvider(lambda: settings, ADAPTERS, cancelled=lambda: False)
        result = provider.transcribe(tone, language=language or None)
    status = "silence" if result.get("no_speech") else "ok" if result["success"] else "failed"
    return {"status": status, "attempts": result.get("attempts", []), "transcript": result.get("transcript", ""),
            "audio": base64.b64encode(audio).decode("ascii"), "mime": "audio/wav", "audio_label": "Gesendeter Testton"}
