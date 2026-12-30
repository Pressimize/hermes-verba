"""Verba: the Hermes transcription provider over the stage router.

Stage contract: ``remote``, ``is_available()`` and
``transcribe(path, *, language, prompt, model, options, timeout, cancel) -> str``.
An empty transcript (or ``routing.Silence``) means no speech and ends the chain.
``options`` is the stage's own chain entry. ``language`` is "de", "en" or None (automatic).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Mapping, Optional

from agent.transcription_provider import TranscriptionProvider

from .routing import Router, Silence, interrupted
from .silence import DEFAULT_THRESHOLD, is_silent

logger = logging.getLogger(__name__)


def normalize_language(language: Optional[str]) -> Optional[str]:
    code = (language or "").strip().lower().replace("_", "-").split("-")[0]
    if code in ("", "auto"):
        return None
    if code in ("de", "en"):
        return code
    raise ValueError("unsupported language")


class VerbaProvider(TranscriptionProvider):
    def __init__(
        self,
        settings: Callable[[], Mapping[str, Any]],
        stages: Mapping[str, Any],
        *,
        silence_check: Callable[..., Optional[bool]] = is_silent,
        cancelled: Callable[[], bool] = interrupted,
    ):
        self._settings = settings
        self._router = Router(stages)
        self._silence_check = silence_check
        self._cancelled = cancelled

    @property
    def name(self) -> str:
        return "verba"

    def is_available(self) -> bool:
        try:
            return self._router.available(self._settings())
        except Exception:
            return False

    def transcribe(
        self, file_path: str, *, model: Optional[str] = None, language: Optional[str] = None, **extra: Any,
    ) -> dict[str, Any]:
        # ``model`` is ignored on purpose: model IDs differ per vendor, each chain entry sets its own.
        try:
            code = normalize_language(language)
        except ValueError:
            return self._envelope("Verba supports German, English or automatic detection only")
        try:
            settings = self._settings()
            silent = self._silence_check(file_path, settings.get("silence_threshold", DEFAULT_THRESHOLD))
            if silent is True:
                return self._envelope(no_speech=True)

            def call(stage, entry, timeout, cancel):
                text = stage.transcribe(
                    file_path, language=code, prompt=extra.get("prompt"),
                    model=entry.get("model"), options=dict(entry), timeout=timeout, cancel=cancel)
                if not isinstance(text, str):
                    raise TypeError("transcript must be str")
                if not text.strip():
                    raise Silence
                return text.strip()

            outcome = self._router.run(
                settings, call, cancelled=self._cancelled,
                # Never upload audio that has not been shown to carry a signal.
                remote_block="" if silent is False else "silence_unverified")
        except Exception:
            return self._envelope("Verba failed before routing; check its settings")
        logger.info("verba %s: %s", outcome.status, outcome.summary())
        if outcome.status == "ok":
            return self._envelope(transcript=outcome.value, attempts=outcome.attempts)
        if outcome.status == "silence":
            return self._envelope(no_speech=True, attempts=outcome.attempts)
        return self._envelope(f"Verba {outcome.status}: {outcome.summary()}", attempts=outcome.attempts)

    def _envelope(self, error: str = "", *, transcript: str = "", **extra: Any) -> dict[str, Any]:
        result = {"success": not error, "transcript": transcript, "provider": self.name, **extra}
        if error:
            result["error"] = error
        return result
