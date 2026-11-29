"""Godot 2D lighting helpers shared by the Level Forge exporters."""
from __future__ import annotations

from pathlib import Path
import math

import numpy as np
from PIL import Image


def make_radial_torch_texture(size: int = 256, *, edge_softness: float = 1.65) -> Image.Image:
    """Create a soft radial alpha texture suitable for Light2D/PointLight2D."""
    if size < 32 or size > 1024:
        raise ValueError("Torch light texture size must be between 32 and 1024 pixels.")
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = (size - 1) * 0.5
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / max(cx, 1.0)
    falloff = np.clip(1.0 - radius, 0.0, 1.0)
    alpha = np.power(falloff, float(edge_softness))
    # Slightly soften the outer edge to avoid a hard circular boundary.
    alpha[radius >= 1.0] = 0.0
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def normalize_ambient_color(value, *, dark_default=(0.055, 0.065, 0.095)) -> tuple[float, float, float, float]:
    """Validate room ambient color supplied as normalized RGB(A) components."""
    if value is None:
        return (*dark_default, 1.0)
    if not isinstance(value, (list, tuple)) or len(value) not in (3, 4):
        raise ValueError("ambient_color must be [r,g,b] or [r,g,b,a] with values from 0 to 1.")
    values = [float(x) for x in value]
    if not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in values):
        raise ValueError("ambient_color values must be finite numbers between 0 and 1.")
    if len(values) == 3:
        values.append(1.0)
    return tuple(values)


def godot_color(values: tuple[float, float, float, float], *, godot4: bool) -> str:
    r, g, b, a = values
    if godot4:
        return f"Color({r:.4f}, {g:.4f}, {b:.4f}, {a:.4f})"
    return f"Color( {r:.4f}, {g:.4f}, {b:.4f}, {a:.4f} )"
