# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

"""Loop-seam analysis and correction for sprite sequences.

The correction preserves the first frame and eases the tail toward it. Unlike
naive endpoint replacement, it never copies frame zero into the final slot, so
the exported loop does not contain a duplicated still frame at the seam.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LoopCorrectionReport:
    enabled: bool
    applied: bool
    frame_count: int
    blend_frames: int
    seam_error_before: float
    seam_error_after: float
    improvement_fraction: float
    protected_indices: tuple[int, ...]
    method: str = "optical-flow closure with premultiplied-alpha fallback"
    reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "applied": self.applied,
            "frame_count": self.frame_count,
            "blend_frames": self.blend_frames,
            "seam_error_before": round(self.seam_error_before, 6),
            "seam_error_after": round(self.seam_error_after, 6),
            "improvement_fraction": round(self.improvement_fraction, 6),
            "protected_indices": list(self.protected_indices),
            "method": self.method,
            "reason": self.reason,
        }


def _validate_frames(frames: Sequence[Image.Image]) -> tuple[Image.Image, ...]:
    if not frames:
        raise ValueError("Cannot loop-correct an empty sequence.")
    converted = tuple(frame.convert("RGBA") for frame in frames)
    sizes = {frame.size for frame in converted}
    if len(sizes) != 1:
        raise ValueError("Loop correction requires every frame to use the same canvas size.")
    return converted


def _blend_premultiplied(a: Image.Image, b: Image.Image, t: float) -> Image.Image:
    """Blend RGBA in premultiplied-alpha space to avoid dark edge halos."""
    weight = float(np.clip(t, 0.0, 1.0))
    aa = np.asarray(a.convert("RGBA"), dtype=np.float32) / 255.0
    bb = np.asarray(b.convert("RGBA"), dtype=np.float32) / 255.0
    alpha_a, alpha_b = aa[..., 3:4], bb[..., 3:4]
    rgb_a, rgb_b = aa[..., :3] * alpha_a, bb[..., :3] * alpha_b
    alpha = alpha_a * (1.0 - weight) + alpha_b * weight
    rgb = rgb_a * (1.0 - weight) + rgb_b * weight
    rgb = np.divide(rgb, np.maximum(alpha, 1e-6), out=np.zeros_like(rgb), where=alpha > 1e-6)
    out = np.concatenate([rgb, alpha], axis=2)
    return Image.fromarray(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8), "RGBA")



def _flow_warp_toward_reference(source: Image.Image, target: Image.Image, amount: float) -> Image.Image | None:
    """Motion-compensate a tail frame toward the loop-start image.

    Dense flow is estimated between the source and target silhouettes, then the
    source is backward-warped by a fractional displacement.  A very small
    premultiplied-alpha color refinement handles residual illumination/texture
    differences.  Returning None asks the caller to use the deterministic
    alpha-safe blend fallback (for flat images or unavailable OpenCV).
    """
    try:
        import cv2
        src = np.asarray(source.convert("RGBA"), dtype=np.uint8)
        dst = np.asarray(target.convert("RGBA"), dtype=np.uint8)
        def gray_over_neutral(rgba: np.ndarray) -> np.ndarray:
            alpha = rgba[..., 3:4].astype(np.float32) / 255.0
            rgb = rgba[..., :3].astype(np.float32) * alpha + 127.0 * (1.0 - alpha)
            return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        source_gray, target_gray = gray_over_neutral(src), gray_over_neutral(dst)
        if hasattr(cv2, "DISOpticalFlow_create"):
            # DIS is more reliable than Farneback for thin sprite silhouettes
            # and modest translations; FAST keeps the tail-only correction
            # practical on ordinary desktop CPUs.
            flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(
                source_gray, target_gray, None,
            )
        else:
            flow = cv2.calcOpticalFlowFarneback(
                source_gray, target_gray, None,
                pyr_scale=0.5, levels=3, winsize=15, iterations=5,
                poly_n=7, poly_sigma=1.5, flags=0,
            )
        if flow is None or not np.isfinite(flow).all():
            return None
        magnitude = np.linalg.norm(flow, axis=2)
        if float(np.percentile(magnitude, 95)) < 0.35:
            return None
        h, w = src.shape[:2]
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = grid_x - flow[..., 0].astype(np.float32) * float(np.clip(amount, 0.0, 1.0))
        map_y = grid_y - flow[..., 1].astype(np.float32) * float(np.clip(amount, 0.0, 1.0))
        warped = cv2.remap(
            src, map_x, map_y, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
        warped_image = Image.fromarray(warped, "RGBA")
        # A small mix removes residual flow/texture error without cross-fading
        # two visibly displaced silhouettes (the common ghosting failure).
        return _blend_premultiplied(warped_image, target, min(0.16, amount * 0.16))
    except Exception:
        return None

def seam_error(frames: Sequence[Image.Image]) -> float:
    """Return normalized pixel error between the final and first frame."""
    if len(frames) < 2:
        return 0.0
    first, last = frames[0].convert("RGBA"), frames[-1].convert("RGBA")
    if first.size != last.size:
        return 1.0
    a = np.asarray(last, dtype=np.float32)
    b = np.asarray(first, dtype=np.float32)
    return float(np.mean(np.abs(a - b)) / 255.0)


def correct_loop_seam_with_report(
    frames: Sequence[Image.Image],
    blend_frames: int = 4,
    *,
    protected_indices: Sequence[int] = (),
    max_blend: float = 0.90,
    min_seam_error: float = 0.002,
) -> tuple[list[Image.Image], LoopCorrectionReport]:
    """Ease the end of a sequence toward the start and return a QA report.

    Frame zero is always preserved. Additional indices (usually a supplied
    middle keyframe) can be protected. The final frame is intentionally *not*
    replaced with frame zero: the residual movement avoids a duplicated-frame
    pause when a sprite sheet is played cyclically.

    The operation only changes the last ``blend_frames`` frames. It is skipped
    for already-closed loops and for protected tails, so deterministic cycles
    are not unnecessarily blurred.
    """
    normalized = _validate_frames(frames)
    count = len(normalized)
    before = seam_error(normalized)
    k = min(max(1, int(blend_frames)), max(1, count - 1)) if count > 1 else 0
    protected = {0}
    protected.update(int(index) for index in protected_indices if 0 <= int(index) < count)
    output = [frame.copy() for frame in normalized]

    # A supplied final keyframe is an artist-authored endpoint.  Altering it
    # would violate exact keyframe preservation; changing only the preceding
    # frames cannot repair an incompatible endpoint, so report the conflict.
    final_protected = count > 1 and (count - 1) in protected
    eligible = [index for index in range(max(1, count - k), count) if index not in protected]
    reason = None
    methods: set[str] = set()
    applied = bool(count >= 3 and eligible and before > float(min_seam_error) and not final_protected)
    if final_protected and before > float(min_seam_error):
        reason = "final_keyframe_protected_loop_endpoint_may_remain_open"
    elif before <= float(min_seam_error):
        reason = "seam_already_within_tolerance"
    elif count < 3:
        reason = "at_least_three_frames_required"
    elif not eligible:
        reason = "all_candidate_tail_frames_are_protected"
    if applied:
        first = normalized[0]
        tail_start = max(1, count - k)
        for index in eligible:
            phase = (index - tail_start + 1) / max(1, count - tail_start + 1)
            eased = phase * phase * (3.0 - 2.0 * phase)
            weight = float(np.clip(max_blend, 0.0, 0.95)) * eased
            flowed = _flow_warp_toward_reference(normalized[index], first, weight)
            if flowed is not None:
                output[index] = flowed
                methods.add("optical-flow")
            else:
                output[index] = _blend_premultiplied(normalized[index], first, weight)
                methods.add("premultiplied-alpha fallback")

    after = seam_error(output)
    # Do not ship a correction that measurably worsens the actual seam. If the
    # flow estimate is unsuitable for this artwork, retry the deterministic
    # alpha-safe blend; if even that fails, restore the unmodified sequence.
    if applied and after > before + 1e-8:
        fallback = [frame.copy() for frame in normalized]
        for index in eligible:
            phase = (index - max(1, count - k) + 1) / max(1, k + 1)
            eased = phase * phase * (3.0 - 2.0 * phase)
            weight = float(np.clip(max_blend, 0.0, 0.95)) * eased
            fallback[index] = _blend_premultiplied(normalized[index], normalized[0], weight)
        fallback_error = seam_error(fallback)
        if fallback_error < after and fallback_error <= before:
            output, after = fallback, fallback_error
            methods = {"premultiplied-alpha fallback"}
        elif before <= after:
            output = [frame.copy() for frame in normalized]
            after = before
            applied = False
            methods.clear()
            reason = "correction_reverted_because_seam_error_did_not_improve"
    improvement = (before - after) / before if before > 1e-9 else 0.0
    method = ("optical-flow motion compensation with alpha-safe color refinement" if "optical-flow" in methods
              else "premultiplied-alpha crossfade fallback" if "premultiplied-alpha fallback" in methods
              else "no pixels changed")
    report = LoopCorrectionReport(
        enabled=True,
        applied=applied,
        frame_count=count,
        blend_frames=k,
        seam_error_before=before,
        seam_error_after=after,
        improvement_fraction=float(improvement),
        protected_indices=tuple(sorted(protected)),
        method=method,
        reason=reason,
    )
    return output, report


def correct_loop_seam(
    frames: Sequence[Image.Image],
    blend_frames: int = 4,
    *,
    protected_indices: Sequence[int] = (),
    max_blend: float = 0.90,
) -> list[Image.Image]:
    """Backward-compatible list-returning wrapper around the reported variant."""
    output, _report = correct_loop_seam_with_report(
        frames, blend_frames, protected_indices=protected_indices, max_blend=max_blend,
    )
    return output
