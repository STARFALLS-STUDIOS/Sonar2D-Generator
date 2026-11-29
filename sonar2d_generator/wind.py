"""Procedural, loopable wind deformation for grass and foliage sprites."""
from __future__ import annotations
import math
import cv2
import numpy as np
from PIL import Image


def generate_wind_frames(image: Image.Image, frame_count: int, *, fps: int = 8,
                         anchor_x: float = 0.5, anchor_y: float = 0.94,
                         strength: float = 0.055, direction: float = 1.0,
                         gusts_per_loop: float = 1.0, blade_flutter: float = 0.25) -> list[Image.Image]:
    """Animate a plant around a fixed root using a spatially varying displacement field.

    `strength` is a fraction of image width. Phase sampling is periodic, so the
    first and next-loop pose agree without a video diffusion model.
    """
    if frame_count < 2: raise ValueError("Wind animation needs at least two frames.")
    if fps < 1: raise ValueError("FPS must be positive.")
    rgba = image.convert("RGBA"); arr = np.asarray(rgba)
    h, w = arr.shape[:2]
    ax = float(np.clip(anchor_x, 0, 1)) * (w - 1)
    ay = float(np.clip(anchor_y, 0, 1)) * (h - 1)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    height = np.clip((ay - gy) / max(1.0, ay), 0, 1)
    x_norm = (gx / max(1, w - 1)) - float(anchor_x)
    output = []
    for i in range(frame_count):
        phase = 2 * math.pi * i / frame_count * float(gusts_per_loop)
        local_phase = phase + height * 1.3 + x_norm * float(blade_flutter) * 4
        amplitude = float(strength) * w
        dx = float(direction) * amplitude * (height ** 1.7) * np.sin(local_phase)
        dx += float(direction) * amplitude * 0.18 * (height ** 2) * np.sin(phase * 2 + x_norm * 5)
        dy = -amplitude * 0.05 * (height ** 1.5) * np.cos(local_phase + .7)
        # The root pin is exact; deformation fades smoothly to zero at anchor and below it.
        weight = np.clip((ay - gy) / max(1.0, ay * .12), 0, 1)
        dx *= weight; dy *= weight
        map_x = np.clip(gx - dx, 0, w - 1).astype(np.float32)
        map_y = np.clip(gy - dy, 0, h - 1).astype(np.float32)
        warped = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
        output.append(Image.fromarray(warped, "RGBA"))
    return output
