"""Verba: offline-first speech recognition chains for Hermes Agent."""

from __future__ import annotations

import sys
from typing import Any

from . import catalogs, cli, cloud_stt, crispasr, engines
from .models import Store, load_catalog, profile_root
from .provider import VerbaProvider
from .stages import LocalStage


def store() -> Store:
    return Store(profile_root("verba"), load_catalog())


def catalog_folder():
    return profile_root("verba").with_name("verba-catalog")


STAGES: dict[str, Any] = {family: LocalStage(family, store) for family in engines.ENGINES}
STAGES.update({name: stage(cache=catalogs.Cache(catalog_folder))
               for name, stage in {"crispasr": crispasr.CrispASR, **cloud_stt.STAGES}.items()})

_KEYS = ("local_only", "chain_timeout", "chain", "silence_threshold")


def register(ctx) -> None:
    def settings() -> dict[str, Any]:
        # Read per call so edits apply without a restart and follow the active profile.
        found = {key: ctx.get_config(key) for key in _KEYS}
        return {key: value for key, value in found.items() if value is not None}

    ctx.register_transcription_provider(VerbaProvider(settings, STAGES))
    ctx.register_cli_command(
        "verba", "Manage local speech recognition models", cli.setup,
        lambda args: sys.exit(cli.run(args, store(), engines.missing)))
