"""Small differentiable image filters shared by the model and the renderer.

Everything here works on 2-D float tensors and keeps the tensor on its device,
so the same code runs on CPU and CUDA.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gaussian_kernel(sigma: float, device: torch.device | None = None) -> torch.Tensor:
    """Normalised 1-D Gaussian kernel."""
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    r = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    g = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    return g / g.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur with replicate padding on a 2-D field."""
    if sigma <= 0:
        return x
    g = gaussian_kernel(sigma, x.device)
    r = g.numel() // 2
    x4 = x.reshape(1, 1, x.shape[0], x.shape[1])
    x4 = F.pad(x4, (r, r, r, r), mode="replicate")
    x4 = F.conv2d(x4, g.view(1, 1, 1, -1))
    x4 = F.conv2d(x4, g.view(1, 1, -1, 1))
    return x4.view(x.shape[0], x.shape[1])


def sobel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sobel gradients of a 2-D field (replicate padding)."""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=x.device,
    ).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)
    x4 = x.reshape(1, 1, x.shape[0], x.shape[1])
    x4 = F.pad(x4, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(x4, kx).view(x.shape)
    gy = F.conv2d(x4, ky).view(x.shape)
    return gx, gy


def boundary(mask: torch.Tensor) -> torch.Tensor:
    """Per-cell boundary intensity (0..4) of a boolean mask."""
    b = torch.zeros_like(mask, dtype=torch.float32)
    dh = mask[:, 1:] != mask[:, :-1]
    b[:, :-1] += dh.float()
    b[:, 1:] += dh.float()
    dv = mask[1:, :] != mask[:-1, :]
    b[:-1, :] += dv.float()
    b[1:, :] += dv.float()
    return b


def normalized(t: torch.Tensor, quantile: float = 0.995) -> torch.Tensor:
    """Robust normalisation: divide by a high quantile instead of the max.

    A single hot spot can no longer dictate the exposure of the whole frame.
    """
    if t.numel() == 0:
        return t
    q = torch.quantile(t.flatten(), quantile)
    if float(q) <= 1e-8:
        return torch.zeros_like(t)
    return (t / q).clamp(0.0, 1.0)


def resize(x: torch.Tensor, size: tuple[int, int], mode: str = "bilinear") -> torch.Tensor:
    """Resize a 2-D field to ``(H, W)``."""
    if (x.shape[0], x.shape[1]) == size:
        return x
    out = F.interpolate(
        x.reshape(1, 1, x.shape[0], x.shape[1]),
        size=size,
        mode=mode,
        align_corners=False if mode in ("bilinear", "bicubic") else None,
    )
    return out.view(size[0], size[1])


def smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
