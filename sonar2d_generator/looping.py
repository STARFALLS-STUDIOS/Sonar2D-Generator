"""Automatic loop seam correction for generated sprite sequences."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from PIL import Image


def _blend_premultiplied(a: Image.Image, b: Image.Image, t: float) -> Image.Image:
    aa = np.asarray(a.convert("RGBA"), dtype=np.float32) / 255.0
    bb = np.asarray(b.convert("RGBA"), dtype=np.float32) / 255.0
    alpha_a, alpha_b = aa[..., 3:4], bb[..., 3:4]
    rgb_a, rgb_b = aa[..., :3] * alpha_a, bb[..., :3] * alpha_b
    alpha = alpha_a * (1 - t) + alpha_b * t
    rgb = rgb_a * (1 - t) + rgb_b * t
    rgb = np.where(alpha > 1e-6, rgb / np.maximum(alpha, 1e-6), 0)
    out = np.concatenate([rgb, alpha], axis=2)
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8), "RGBA")


def correct_loop_seam(frames: Sequence[Image.Image], blend_frames: int = 4) -> list[Image.Image]:
    """Crossfade the final frames to the first frame; last frame becomes first.

    Keeps frame count unchanged. Use on generative one-cycle clips with noticeable
    endpoint drift. Procedural periodic cycles can disable this to avoid a short
    dissolve at the seam.
    """
    if not frames: raise ValueError("Cannot loop-correct an empty sequence.")
    output = [f.convert("RGBA").copy() for f in frames]
    k = min(max(1, int(blend_frames)), max(1, len(output) - 1))
    start = len(output) - k
    first = output[0]
    for j in range(k):
        t = (j + 1) / k
        output[start + j] = _blend_premultiplied(output[start + j], first, t)
    output[-1] = first.copy()
    return output


def seam_error(frames: Sequence[Image.Image]) -> float:
    if len(frames) < 2: return 0.0
    a = np.asarray(frames[-1].convert("RGBA"), dtype=np.float32)
    b = np.asarray(frames[0].convert("RGBA"), dtype=np.float32)
    return float(np.mean(np.abs(a - b)) / 255.0)
