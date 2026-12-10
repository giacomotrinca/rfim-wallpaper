"""Filesystem helpers that work from source, from a wheel and from a frozen binary."""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP = "isinglass"
_THIS = Path(__file__).resolve().parent


def data_dir() -> Path:
    """Directory containing the package data files (``colors.toml``, ``presets.toml``).

    Under a PyInstaller ``onefile`` build, ``sys._MEIPASS`` points at the temporary
    extraction directory (where the bundled ``.toml`` files live); otherwise the
    package directory on disk is used.
    """
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        return Path(frozen) / APP
    return _THIS


def default_output_dir() -> Path:
    """Pictures directory for generated wallpapers.

    Order: ``$ISINGLASS_OUT_DIR`` → ``$XDG_PICTURES_DIR/isinglass`` →
    ``~/Pictures/isinglass`` → ``~/.local/share/isinglass``.
    """
    override = os.environ.get("ISINGLASS_OUT_DIR")
    if override:
        return Path(override).expanduser()
    pictures = os.environ.get("XDG_PICTURES_DIR")
    base = Path(pictures).expanduser() if pictures else Path.home() / "Pictures"
    return base / APP


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
