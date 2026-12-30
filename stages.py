"""Router stages over the installed local models."""

from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Optional

from . import engines
from .models import ModelError, Store


def fitting_variant(store: Store, family: str) -> Optional[str]:
    """``model: auto``: the hungriest tested variant whose *measured* peak fits free memory."""
    try:
        import psutil
    except ImportError:
        return None
    free = psutil.virtual_memory().available * 0.8
    tested = store.state()["tested"]
    fits = [(report["peak_rss_bytes"], store.catalog[model_id]["variant"])
            for model_id, report in tested.items()
            if store.usable(model_id) and store.catalog[model_id]["family"] == family
            and report.get("peak_rss_bytes") and report["peak_rss_bytes"] <= free]
    return max(fits)[1] if fits else None


class LocalStage:
    remote = False

    def __init__(self, family: str, store: Callable[[], Store]):
        self.family, self._store = family, store
        self._lock = threading.Lock()
        self._loaded: tuple = (None, None)

    def is_available(self) -> bool:
        if engines.missing(self.family):
            return False
        store = self._store()
        return any(meta["family"] == self.family and store.usable(model_id)
                   for model_id, meta in store.catalog.items())

    def _model(self, store: Store, model_id: str, options: Mapping[str, Any]):
        load = engines.load_options(self.family, options)
        key = (str(store.path(model_id)), store.meta(model_id)["revision"], load)
        if self._loaded[0] != key:
            self._loaded = (None, None)  # release the old model before loading the next one
            if not store.verify(model_id):
                raise ModelError("model files are damaged")
            self._loaded = (key, engines.ENGINES[self.family](store.path(model_id), *load))
        return self._loaded[1]

    def transcribe(self, path: str, *, language, prompt=None, model=None, options=None, timeout=30.0,
                   cancel=None) -> str:
        options = options or {}
        store = self._store()
        if model == "auto":
            model = fitting_variant(store, self.family)
        model_id = store.resolve(self.family, model)
        if not self._lock.acquire(timeout=timeout):
            raise TimeoutError("engine busy")
        try:
            return self._model(store, model_id, options).transcribe(
                path, language=language, prompt=prompt, options=options, timeout=timeout, cancel=cancel)
        finally:
            self._lock.release()
