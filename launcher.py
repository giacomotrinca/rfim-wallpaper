"""PyInstaller entry point.

A standalone top-level script avoids the relative-import issues that arise when
packaging ``isinglass/__main__.py`` directly as the entry point.
"""
from isinglass.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
