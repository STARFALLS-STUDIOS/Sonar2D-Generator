"""Automatic 2D rig placement from a single character image.

For humanoids this uses the optional MediaPipe Pose Landmarker image task when
available. Other profiles use a silhouette-bounds fit of the profile template.
The result is always normalized to the original image coordinates (0..1) and
remains editable in the visual rig editor.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .rigs import RIG_PROFILES, default_rig, validate_rig


def _foreground_mask(image: Image.Image) -> np.ndarray:
    """Build a conservative foreground mask from alpha or a sampled border colour."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    height, width = rgba.shape[:2]
    alpha = rgba[..., 3]
    transparent_ratio = float(np.mean(alpha < 250))
    if transparent_ratio > 0.02:
        mask = alpha > 12
    else:
        rgb = rgba[..., :3].astype(np.float32)
        band = max(2, min(24, int(round(min(width, height) * 0.025))))
        border = np.concatenate((
            rgb[:band].reshape(-1, 3), rgb[-band:].reshape(-1, 3),
            rgb[:, :band].reshape(-1, 3), rgb[:, -band:].reshape(-1, 3),
        ), axis=0)
        background = np.median(border, axis=0)
        distance = np.linalg.norm(rgb - background, axis=2)
        candidate = distance > 28.0
        coverage = float(candidate.mean())
        if not 0.008 <= coverage <= 0.94:
            # Use a robust luminance contrast fallback for near-white or near-black
            # borders where corner pixels are not representative.
            luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            border_luma = np.median(np.concatenate((
                luminance[:band].ravel(), luminance[-band:].ravel(),
                luminance[:, :band].ravel(), luminance[:, -band:].ravel(),
            )))
            candidate = np.abs(luminance - border_luma) > 20.0
        mask = candidate
    # Fill narrow gaps in illustration silhouettes without erasing separate limbs.
    import cv2
    kernel_size = max(3, min(9, int(round(min(width, height) * 0.006)) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=1)
    return cleaned.astype(bool)


def _subject_bounds(image: Image.Image) -> tuple[float, float, float, float]:
    """Estimate normalized content bounds using alpha or border-colour contrast."""
    mask = _foreground_mask(image)
    height, width = mask.shape
    ys, xs = np.where(mask)
    if len(xs) < 8:
        return 0.0, 0.0, 1.0, 1.0
    pad_x = max(1, int(width * 0.015))
    pad_y = max(1, int(height * 0.015))
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(width - 1, int(xs.max()) + pad_x)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(height - 1, int(ys.max()) + pad_y)
    return x0 / width, y0 / height, (x1 + 1) / width, (y1 + 1) / height


def _row_band_quantiles(
    mask: np.ndarray, y0: int, y1: int, x_min: float, x_max: float,
    quantiles: tuple[float, ...] = (0.15, 0.85),
) -> tuple[float, ...] | None:
    """Return robust horizontal foreground quantiles for a cropped row band."""
    height, width = mask.shape
    values: list[np.ndarray] = []
    lo = max(0, int(round(x_min * width)))
    hi = min(width, int(round(x_max * width)))
    for row in range(max(0, y0), min(height, y1)):
        xs = np.flatnonzero(mask[row, lo:hi]) + lo
        if len(xs) >= 4:
            values.append(xs.astype(np.float32) / max(1, width))
    if not values:
        return None
    joined = np.concatenate(values)
    return tuple(float(v) for v in np.quantile(joined, quantiles))


def _lower_limb_centres(mask: np.ndarray, y0: int, y1: int, centre_x: float) -> tuple[float, float] | None:
    """Find left/right lower-limb column peaks, excluding a wide cape/tail silhouette."""
    import cv2
    height, width = mask.shape
    lo = max(0, int(round((centre_x - 0.24) * width)))
    hi = min(width, int(round((centre_x + 0.24) * width)))
    if hi - lo < 8:
        return None
    profile = mask[max(0, y0):min(height, y1), lo:hi].sum(axis=0).astype(np.float32)
    if not np.any(profile):
        return None
    sigma = max(2.0, width * 0.006)
    smoothed = cv2.GaussianBlur(profile.reshape(1, -1), (0, 0), sigmaX=sigma).ravel()
    peaks = [i for i in range(1, len(smoothed) - 1) if smoothed[i] >= smoothed[i - 1] and smoothed[i] >= smoothed[i + 1]]
    left = [p for p in peaks if (lo + p) / width < centre_x - 0.025]
    right = [p for p in peaks if (lo + p) / width > centre_x + 0.025]
    if not left or not right:
        return None
    left_peak = max(left, key=lambda p: smoothed[p])
    right_peak = max(right, key=lambda p: smoothed[p])
    left_x, right_x = (lo + left_peak) / width, (lo + right_peak) / width
    if right_x - left_x < 0.075:
        return None
    return float(left_x), float(right_x)


def _fit_stylized_humanoid(image: Image.Image, rig: dict[str, Any]) -> dict[str, Any] | None:
    """Fit a humanoid skeleton to a character illustration, not its cape/bounding box.

    Uses the head/torso centreline, arm-band contours, and separate lower-leg column
    peaks. This is a deterministic fallback for painted game sprites when MediaPipe
    cannot identify a human pose (e.g. masked, armoured, cloaked, or stylized heroes).
    """
    mask = _foreground_mask(image)
    height, width = mask.shape
    ys, xs = np.where(mask)
    if len(xs) < max(100, int(width * height * 0.005)):
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    subject_h = y1 - y0
    if subject_h < height * 0.35:
        return None

    # A top/head band gives a stable body axis even when a cape, tail, or wing
    # dominates the full silhouette's bounding-box centre.
    head_rows = []
    for row in range(y0, min(y1, y0 + int(subject_h * 0.18))):
        row_x = np.flatnonzero(mask[row])
        if len(row_x) >= 4:
            head_rows.append(float(np.median(row_x)) / width)
    if not head_rows:
        return None
    head_x = float(np.median(head_rows))

    core_rows = []
    for row in range(y0 + int(subject_h * 0.18), y0 + int(subject_h * 0.60)):
        row_x = np.flatnonzero(mask[row]) / width
        row_x = row_x[(row_x >= head_x - 0.24) & (row_x <= head_x + 0.24)]
        if len(row_x) >= 4:
            core_rows.append(float(np.median(row_x)))
    if not core_rows:
        return None
    core_x = float(np.median(core_rows))
    side_window = (core_x - 0.24, core_x + 0.24)

    shoulders = _row_band_quantiles(
        mask, y0 + int(subject_h * 0.22), y0 + int(subject_h * 0.34), *side_window
    )
    elbows = _row_band_quantiles(
        mask, y0 + int(subject_h * 0.34), y0 + int(subject_h * 0.46), *side_window
    )
    wrists = _row_band_quantiles(
        mask, y0 + int(subject_h * 0.46), y0 + int(subject_h * 0.58), *side_window
    )
    toes = _row_band_quantiles(
        mask, y0 + int(subject_h * 0.92), y1, *side_window
    )
    legs = _lower_limb_centres(mask, y0 + int(subject_h * 0.70), y0 + int(subject_h * 0.98), core_x)
    if not all((shoulders, elbows, wrists, toes, legs)):
        return None

    # Position joints along the observed subject height. Ratios are intentionally
    # separated into anatomical stations so a long cape does not shift the torso.
    def yy(frac: float) -> float:
        return float(np.clip((y0 + subject_h * frac) / height, 0.0, 1.0))

    left_leg_x, right_leg_x = legs
    anchor_positions = {
        "head": (head_x, yy(0.105)),
        "neck": (core_x, yy(0.175)),
        "chest": (core_x, yy(0.26)),
        "spine": (core_x, yy(0.34)),
        "pelvis": (core_x, yy(0.41)),
        "left_shoulder": (shoulders[0], yy(0.27)),
        "right_shoulder": (shoulders[1], yy(0.27)),
        "left_elbow": (elbows[0], yy(0.40)),
        "right_elbow": (elbows[1], yy(0.40)),
        "left_wrist": (wrists[0], yy(0.52)),
        "right_wrist": (wrists[1], yy(0.52)),
        "left_hip": (0.58 * core_x + 0.42 * left_leg_x, yy(0.45)),
        "right_hip": (0.58 * core_x + 0.42 * right_leg_x, yy(0.45)),
        "left_knee": (left_leg_x, yy(0.74)),
        "right_knee": (right_leg_x, yy(0.74)),
        "left_ankle": (left_leg_x, yy(0.90)),
        "right_ankle": (right_leg_x, yy(0.90)),
        "left_toe": (toes[0], yy(0.96)),
        "right_toe": (toes[1], yy(0.96)),
    }
    nodes_by_name = {node["name"]: node for node in rig["nodes"]}
    for name, point in anchor_positions.items():
        if name in nodes_by_name:
            nodes_by_name[name]["x"] = float(np.clip(point[0], 0.0, 1.0))
            nodes_by_name[name]["y"] = float(np.clip(point[1], 0.0, 1.0))
    report = {
        "method": "stylized-humanoid-silhouette-fit",
        "coordinate_space": "normalized source-image coordinates",
        "subject_bounds": [x0 / width, y0 / height, x1 / width, y1 / height],
        "body_axis_x": core_x,
        "head_axis_x": head_x,
        "leg_anchors_x": [left_leg_x, right_leg_x],
        "note": "Silhouette-based initialization for stylized artwork; inspect and fine-tune joints before export.",
    }
    rig["auto_rig"] = report
    return validate_rig(rig)


def fit_template_to_image(image: Image.Image | str | Path, profile: str = "Humanoid") -> dict[str, Any]:
    """Fit a starter rig to visible artwork, avoiding cape/tail-driven bbox offsets."""
    if profile not in RIG_PROFILES:
        raise ValueError(f"Unknown rig profile: {profile}")
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            return fit_template_to_image(opened.copy(), profile)
    rig = deepcopy(default_rig(profile))
    if profile == "Humanoid":
        artwork_fit = _fit_stylized_humanoid(image, rig)
        if artwork_fit is not None:
            return artwork_fit
    x0, y0, x1, y1 = _subject_bounds(image)
    width = max(0.05, x1 - x0)
    height = max(0.05, y1 - y0)
    for node in rig["nodes"]:
        node["x"] = float(np.clip(x0 + float(node["x"]) * width, 0.0, 1.0))
        node["y"] = float(np.clip(y0 + float(node["y"]) * height, 0.0, 1.0))
    rig["auto_rig"] = {"method": "profile-template-fit", "bounds": [x0, y0, x1, y1]}
    return validate_rig(rig)


def _landmark_xy(landmarks: list[Any], index: int, fallback: tuple[float, float]) -> tuple[float, float, float]:
    if index >= len(landmarks):
        return fallback[0], fallback[1], 0.0
    point = landmarks[index]
    try:
        x, y = float(point.x), float(point.y)
        visibility = float(getattr(point, "visibility", 1.0))
        presence = float(getattr(point, "presence", 1.0))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return fallback[0], fallback[1], 0.0
    confidence = min(visibility, presence)
    if not np.isfinite([x, y, confidence]).all() or confidence < 0.20:
        return fallback[0], fallback[1], 0.0
    return float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0)), confidence



def map_pose_landmarks_to_rig(landmarks: list[Any], base_rig: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map MediaPipe's 33 image landmarks onto the Humanoid rig's joint names."""
    rig = deepcopy(base_rig)
    template = {str(n["name"]): (float(n["x"]), float(n["y"])) for n in rig["nodes"]}

    def get(idx: int, name: str) -> tuple[float, float, float]:
        return _landmark_xy(landmarks, idx, template[name])

    def midpoint(a: tuple[float, float, float], b: tuple[float, float, float], fallback_name: str):
        if a[2] >= .20 and b[2] >= .20:
            return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(a[2], b[2])
        if a[2] >= .20:
            return a
        if b[2] >= .20:
            return b
        return (*template[fallback_name], 0.0)

    mapped: dict[str, tuple[float, float, float]] = {}
    for name, idx in {
        "left_shoulder": 11, "left_elbow": 13, "left_wrist": 15,
        "right_shoulder": 12, "right_elbow": 14, "right_wrist": 16,
        "left_hip": 23, "left_knee": 25, "left_ankle": 27, "left_toe": 31,
        "right_hip": 24, "right_knee": 26, "right_ankle": 28, "right_toe": 32,
    }.items():
        mapped[name] = get(idx, name)

    shoulders = midpoint(mapped["left_shoulder"], mapped["right_shoulder"], "chest")
    hips = midpoint(mapped["left_hip"], mapped["right_hip"], "pelvis")
    ears = midpoint(get(7, "head"), get(8, "head"), "head")
    nose = get(0, "head")
    if ears[2] >= .2 and nose[2] >= .2:
        head = (0.70 * ears[0] + 0.30 * nose[0], 0.70 * ears[1] + 0.30 * nose[1], min(ears[2], nose[2]))
    else:
        head = ears if ears[2] >= .2 else nose
    chest = shoulders
    spine = midpoint(chest, hips, "spine")
    neck = midpoint(chest, head, "neck")
    mapped.update({"pelvis": hips, "spine": spine, "chest": chest, "neck": neck, "head": head})

    used = 0
    confidence_values = []
    for node in rig["nodes"]:
        name = str(node["name"])
        if name not in mapped:
            continue
        x, y, confidence = mapped[name]
        if confidence >= .20:
            node["x"] = float(np.clip(x, 0.0, 1.0))
            node["y"] = float(np.clip(y, 0.0, 1.0))
            used += 1
            confidence_values.append(confidence)
    if used < 9:
        raise RuntimeError(f"Only {used} useful joints were detected. Try a clearer full-body reference image.")
    report = {
        "method": "mediapipe-pose-landmarker",
        "landmarks_used": used,
        "mean_confidence": float(np.mean(confidence_values)) if confidence_values else 0.0,
        "coordinate_space": "normalized source image coordinates",
    }
    rig["auto_rig"] = report
    return validate_rig(rig), report

def _auto_humanoid_from_mediapipe(
    image: Image.Image,
    base_rig: dict[str, Any],
    *,
    progress: Callable[[str], None] | None = None,
    model_variant: str = "Lite",
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RuntimeError("MediaPipe is not installed. Install the optional mocap dependencies to use landmark auto-rigging.") from exc

    from .motion_capture import resolve_pose_model

    if progress:
        progress("Preparing the pose landmark model…")
    model_path = resolve_pose_model(model_variant, progress=progress)
    rgba = image.convert("RGBA")
    # Alpha-composite over a neutral mid-gray to help pose detection on transparent PNGs.
    background = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
    background.alpha_composite(rgba)
    rgb = np.asarray(background.convert("RGB"), dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.25,
        min_pose_presence_confidence=0.25,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)
    poses = getattr(result, "pose_landmarks", None) or []
    if not poses:
        raise RuntimeError("No human pose was detected. Try a clear, full-body, front or side-view character image.")

    # Fit a safe template first, then replace confident landmarks with detected coordinates.
    rig, report = map_pose_landmarks_to_rig(list(poses[0]), base_rig)
    return rig, report


def auto_rig_from_image(
    image: Image.Image | str | Path,
    profile: str = "Humanoid",
    *,
    progress: Callable[[str], None] | None = None,
    model_variant: str = "Lite",
    allow_template_fallback: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Automatically place profile joints and return (rig, method report).

    Humanoids use MediaPipe when available. If it is unavailable or cannot find a
    pose, the optional fallback returns an image-bounds-fitted rig template; the
    report explicitly says that it is a template estimate for manual review.
    """
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            return auto_rig_from_image(opened.copy(), profile, progress=progress,
                                       model_variant=model_variant,
                                       allow_template_fallback=allow_template_fallback)
    base = fit_template_to_image(image, profile)
    if profile == "Humanoid":
        base_report = dict(base.get("auto_rig", {}))
        if allow_template_fallback and base_report.get("method") == "stylized-humanoid-silhouette-fit":
            # For game artwork with a clean alpha/flat background, silhouette anchors
            # are often more reliable than a human pose model that may mistake a
            # beaked helmet, cape, armour, or stylized proportions for anatomy.
            report = {**base_report, "review_required": True}
            rig = deepcopy(base)
            rig["auto_rig"] = report
            if progress:
                progress("Stylized character artwork detected. Fitted the rig to the head, torso, arms and separate legs; review the joints before animating.")
            return validate_rig(rig), report
        try:
            rig, report = _auto_humanoid_from_mediapipe(
                image, base, progress=progress, model_variant=model_variant
            )
            return rig, report
        except Exception as exc:
            if not allow_template_fallback:
                raise
            # Preserve any image-aware fit report when MediaPipe is unavailable.
            report = dict(base.get("auto_rig", {}))
            report.setdefault("method", "profile-template-fit")
            report["warning"] = str(exc)
            report.setdefault("coordinate_space", "normalized source image coordinates")
            rig = deepcopy(base)
            rig["auto_rig"] = report
            if progress:
                progress("Pose landmarks unavailable; fitted a starter rig to the visible artwork bounds. Please review joint placement.")
            return validate_rig(rig), report
    report = dict(base.get("auto_rig", {}))
    report.setdefault("method", "profile-template-fit")
    report["warning"] = "This anatomy uses a profile template fitted to the visible image bounds. Review each joint visually."
    report.setdefault("coordinate_space", "normalized source image coordinates")
    rig = deepcopy(base)
    rig["auto_rig"] = report
    if progress:
        progress("Fitted the selected anatomy template to the image bounds. Review and adjust the joints.")
    return validate_rig(rig), report
