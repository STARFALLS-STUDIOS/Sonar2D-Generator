"""Shared painted-mask helpers for foreground hands and mount occluders."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter


def painted_mask_from_editor(
    editor_value: Any,
    expected_size: tuple[int, int] | None = None,
    *,
    min_fraction: float = 0.00005,
    max_fraction: float = 0.90,
    label: str = "foreground mask",
) -> Image.Image:
    """Read alpha-painted ImageEditor layers as a grayscale selection mask.

    White means selected. The editor should be prefilled with the source image
    and one empty transparent paint layer. A magenta composite fallback handles
    clients that return a flattened editor value only.
    """
    if editor_value is None:
        raise ValueError(f"Paint the {label} before generating.")

    mask: Image.Image | None = None
    if isinstance(editor_value, Image.Image):
        mask = editor_value.convert("L")
    elif isinstance(editor_value, dict):
        layer_masks: list[Image.Image] = []
        for layer in editor_value.get("layers") or []:
            if layer is None:
                continue
            layer_img = layer if isinstance(layer, Image.Image) else Image.fromarray(np.asarray(layer))
            layer_masks.append(layer_img.convert("RGBA").getchannel("A"))
        if layer_masks:
            size = layer_masks[0].size
            combined = np.zeros((size[1], size[0]), dtype=np.uint8)
            for layer_mask in layer_masks:
                if layer_mask.size != size:
                    layer_mask = layer_mask.resize(size, Image.Resampling.NEAREST)
                combined = np.maximum(combined, np.asarray(layer_mask, dtype=np.uint8))
            mask = Image.fromarray(combined, "L")
        else:
            composite = editor_value.get("composite")
            background = editor_value.get("background")
            if composite is not None and background is not None:
                comp = composite if isinstance(composite, Image.Image) else Image.fromarray(np.asarray(composite))
                base = background if isinstance(background, Image.Image) else Image.fromarray(np.asarray(background))
                comp_arr = np.asarray(comp.convert("RGB"), dtype=np.int16)
                base_arr = np.asarray(base.convert("RGB"), dtype=np.int16)
                diff = np.max(np.abs(comp_arr - base_arr), axis=2)
                magenta = (comp_arr[..., 0] > comp_arr[..., 1] + 35) & (comp_arr[..., 2] > comp_arr[..., 1] + 35)
                mask = Image.fromarray(((diff > 25) & magenta).astype(np.uint8) * 255, "L")
    else:
        raise ValueError(f"Unsupported {label} editor data. Reopen the editor and paint the selected region.")

    if mask is None:
        raise ValueError(f"No paint layer was returned for the {label}.")
    if expected_size and mask.size != expected_size:
        mask = mask.resize(expected_size, Image.Resampling.NEAREST)
    arr = np.asarray(mask, dtype=np.uint8)
    fraction = float(np.count_nonzero(arr > 8)) / float(arr.size)
    if fraction < min_fraction:
        raise ValueError(f"The {label} is empty or too small. Paint the region clearly.")
    if fraction > max_fraction:
        raise ValueError(f"The {label} covers too much of the image. Paint only the foreground part.")
    return mask


def extract_masked_overlay(
    source: Image.Image,
    editor_value: Any,
    *,
    label: str = "foreground region",
    feather_px: float = 0.6,
) -> tuple[Image.Image, Image.Image]:
    """Extract a painted region into a full-canvas transparent RGBA layer."""
    rgba = source.convert("RGBA")
    mask = painted_mask_from_editor(editor_value, rgba.size, label=label)
    if feather_px > 0:
        # Small edge feather prevents a hard, cut-paper boundary without
        # substantially changing the artist-painted silhouette.
        mask = mask.filter(ImageFilter.GaussianBlur(radius=float(feather_px)))
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32)
    selection = np.asarray(mask, dtype=np.float32) / 255.0
    alpha = np.clip(alpha * selection, 0, 255).astype(np.uint8)
    result = rgba.copy()
    result.putalpha(Image.fromarray(alpha, "L"))
    return result, mask
