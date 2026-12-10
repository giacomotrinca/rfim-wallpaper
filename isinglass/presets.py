"""Simulation presets loaded from ``presets.toml``.

A preset bundles physics and look parameters, so ``--preset ossidiana`` is a
complete recipe.  Every value can still be overridden on the command line.
"""
from __future__ import annotations

import tomllib

from ._paths import data_dir

PRESETS_FILE = data_dir() / "presets.toml"

DEFAULT_PRESET = "ossidiana"


def load_presets() -> dict[str, dict]:
    with PRESETS_FILE.open("rb") as f:
        return tomllib.load(f)


def get_preset(name: str) -> dict:
    presets = load_presets()
    if name not in presets:
        raise ValueError(
            f"unknown preset: {name!r}. Available: {', '.join(sorted(presets))}"
        )
    return dict(presets[name])
