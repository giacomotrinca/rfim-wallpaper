"""Quick visual audit for a folder of rendered frames.

Usage::

    python tools/audit_images.py examples

Reports luminance distribution, clipping, saturation and high-frequency
energy. These are regression signals, not a definition of beauty.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def _box3(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, 1, mode="edge")
    return sum(p[dy : dy + x.shape[0], dx : dx + x.shape[1]] for dy in range(3) for dx in range(3)) / 9.0


def audit(path: Path) -> dict:
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.float32) / 255.0
    luma = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    mx = a.max(-1)
    mn = a.min(-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    hf = luma - _box3(luma)
    return {
        "file": path.name,
        "size": f"{im.width}x{im.height}",
        "L_mean": float(luma.mean()),
        "L_p05": float(np.percentile(luma, 5)),
        "L_p95": float(np.percentile(luma, 95)),
        "clip_high": float((luma > 0.998).mean()),
        "clip_low": float((luma < 0.002).mean()),
        "sat": float(sat.mean()),
        "hf": float(hf.std()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="examples")
    ap.add_argument("--pattern", default="*.png")
    args = ap.parse_args()
    files = sorted(Path(args.folder).glob(args.pattern))
    if not files:
        raise SystemExit(f"no images matching {args.pattern} in {args.folder}")
    print(f"{'file':24s} {'size':11s} {'L':>6s} {'p05':>6s} {'p95':>6s} {'clip+':>7s} {'clip-':>7s} {'sat':>6s} {'hf':>7s}")
    for f in files:
        m = audit(f)
        print(
            f"{m['file']:24s} {m['size']:11s} {m['L_mean']:6.3f} {m['L_p05']:6.3f} {m['L_p95']:6.3f} "
            f"{m['clip_high']:7.3%} {m['clip_low']:7.3%} {m['sat']:6.3f} {m['hf']:7.4f}"
        )


if __name__ == "__main__":
    main()
