# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

"""Technical QA for generated sprite-animation sequences.

The report is advisory. It never drops, blurs, resizes, or substitutes frames.
It checks frame presence, canvas consistency, temporal change, silhouette area,
and loop closure. Frames with incompatible canvas sizes are reported instead
of being compared with array operations that would crash.
"""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np
from PIL import Image


def _rgba(frame: Image.Image) -> np.ndarray:
    return np.asarray(frame.convert("RGBA"), dtype=np.uint8)


def _subject_mask(array: np.ndarray) -> np.ndarray:
    alpha = array[..., 3]
    if np.any(alpha < 250):
        return alpha > 8
    # Opaque video frames have no alpha silhouette; estimate a border key.
    # This intentionally errs on the conservative side and is only a QA cue.
    border = np.concatenate(
        (array[0, :, :3], array[-1, :, :3], array[:, 0, :3], array[:, -1, :3]),
        axis=0,
    )
    key = np.median(border, axis=0)
    distance = np.max(np.abs(array[..., :3].astype(np.int16) - key), axis=-1)
    return distance > 10


def _compare_pair(first: np.ndarray, second: np.ndarray, first_mask: np.ndarray,
                  second_mask: np.ndarray) -> dict[str, Any]:
    if first.shape != second.shape:
        return {
            "compatible_canvas": False,
            "mean_rgb_abs_difference": None,
            "changed_pixel_fraction": None,
            "subject_mask_iou": None,
        }
    diff = np.abs(second.astype(np.int16) - first.astype(np.int16))
    union = int((first_mask | second_mask).sum())
    intersection = int((first_mask & second_mask).sum())
    return {
        "compatible_canvas": True,
        "mean_rgb_abs_difference": round(float(diff[..., :3].mean()), 4),
        "changed_pixel_fraction": round(float((np.max(diff[..., :3], axis=-1) > 16).mean()), 6),
        "subject_mask_iou": round(float(intersection / max(1, union)), 6),
    }


def analyze_animation_frames(frames: Sequence[Image.Image], *, loop: bool = True) -> dict[str, Any]:
    """Analyze frames without changing them; tolerate inconsistent frame sizes."""
    if not frames:
        raise ValueError("Cannot analyze an empty frame sequence.")

    arrays = [_rgba(frame) for frame in frames]
    sizes = sorted({(int(array.shape[1]), int(array.shape[0])) for array in arrays})
    masks = [_subject_mask(array) for array in arrays]
    canvas_areas = np.asarray(
        [max(1, int(array.shape[0] * array.shape[1])) for array in arrays], dtype=np.float64
    )
    subject_areas = np.asarray([int(mask.sum()) for mask in masks], dtype=np.float64)
    area_ratio = subject_areas / canvas_areas

    warnings: list[str] = []
    if len(sizes) != 1:
        warnings.append("Frames have different canvas sizes; incompatible transitions were not compared.")

    min_subject_area = np.maximum(24.0, canvas_areas * 0.001)
    missing = [int(i) for i, area in enumerate(subject_areas) if area < min_subject_area[i]]
    if missing:
        warnings.append(f"Potentially empty or missing-subject frames: {missing}.")

    if len(area_ratio) > 1:
        nonzero = area_ratio[area_ratio > 1e-6]
        if nonzero.size and float(nonzero.max() / max(1e-6, nonzero.min())) > 2.4:
            warnings.append("The foreground area changes sharply across frames; inspect identity/silhouette drift.")

    transitions = []
    comparable_changes: list[float] = []
    for index in range(1, len(arrays)):
        metrics = _compare_pair(arrays[index - 1], arrays[index], masks[index - 1], masks[index])
        transition = {"from": index - 1, "to": index, **metrics}
        transitions.append(transition)
        if metrics["compatible_canvas"]:
            comparable_changes.append(float(metrics["changed_pixel_fraction"]))

    if comparable_changes and all(value < 0.002 for value in comparable_changes):
        warnings.append("Animation appears nearly static; inspect motion amplitude and keyframe spacing.")
    if any(value > 0.48 for value in comparable_changes):
        warnings.append("One or more adjacent frames change over a large part of the canvas; inspect for a jump or scene drift.")

    seam = None
    if loop and len(arrays) > 1:
        seam = _compare_pair(arrays[0], arrays[-1], masks[0], masks[-1])
        if not seam["compatible_canvas"]:
            warnings.append("Loop endpoints have different canvas sizes; loop seam could not be measured.")
        elif seam["changed_pixel_fraction"] > 0.12 or seam["subject_mask_iou"] < 0.72:
            warnings.append("Loop seam may be visible; inspect the first/last transition before export.")

    transition_penalty = float(np.mean(comparable_changes)) if comparable_changes else 0.0
    area_variation = float(np.std(area_ratio) / max(1e-6, float(np.mean(area_ratio)))) if len(area_ratio) else 0.0
    score = 100.0 - min(35.0, transition_penalty * 55.0) - min(25.0, area_variation * 25.0) - min(35.0, len(warnings) * 7.0)
    return {
        "version": 2,
        "frame_count": len(arrays),
        "canvas_sizes": [list(value) for value in sizes],
        "loop": bool(loop),
        "subject_area_fraction": {
            "min": round(float(area_ratio.min()), 6),
            "max": round(float(area_ratio.max()), 6),
            "mean": round(float(area_ratio.mean()), 6),
        },
        "transitions": transitions,
        "loop_seam": seam,
        "score": round(float(max(0.0, min(100.0, score))), 2),
        "warnings": warnings,
        "score_scope": "Technical frame-presence and temporal-change heuristics only; not an aesthetic or identity guarantee.",
    }
