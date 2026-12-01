"""Phone-video motion capture and retargeting for Soñar2D Generator.

Uses MediaPipe Pose Landmarker Tasks when the optional ``mocap`` extra is
installed. One view is the normal 2D capture path. A second synchronized view
can recover joints hidden in the primary view using confidence-weighted,
body-local fusion of MediaPipe's per-view world landmarks. This is not calibrated
stereo triangulation; camera calibration is required for metric 3D reconstruction.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import urllib.request
from typing import Any, Callable

import cv2
import numpy as np

MODEL_URLS = {
    "Lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "Full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    "Heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
}
POSE_CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
    (0, 11), (0, 12),
)


@dataclass(frozen=True)
class MotionCaptureConfig:
    sample_fps: int = 12
    max_frames: int = 360
    model_variant: str = "Full"
    max_side: int = 960
    min_confidence: float = 0.35
    smoothing: float = 0.35
    max_gap_frames: int = 5
    secondary_offset_ms: int = 0
    sync_tolerance_ms: int | None = None

    def validate(self) -> "MotionCaptureConfig":
        if not 1 <= int(self.sample_fps) <= 30:
            raise ValueError("Motion-capture sampling FPS must be between 1 and 30.")
        if not 4 <= int(self.max_frames) <= 1800:
            raise ValueError("Maximum capture frames must be between 4 and 1800.")
        if self.model_variant not in MODEL_URLS:
            raise ValueError("Pose model must be Lite, Full or Heavy.")
        if not 256 <= int(self.max_side) <= 1920:
            raise ValueError("Maximum processing side must be between 256 and 1920 pixels.")
        if not 0.0 <= float(self.min_confidence) <= 1.0:
            raise ValueError("Minimum landmark confidence must be between 0 and 1.")
        if not 0.0 <= float(self.smoothing) <= 0.95:
            raise ValueError("Smoothing must be between 0 and 0.95.")
        if not 0 <= int(self.max_gap_frames) <= 30:
            raise ValueError("Maximum gap interpolation must be between 0 and 30 frames.")
        if abs(int(self.secondary_offset_ms)) > 60000:
            raise ValueError("Second-camera sync offset must be within +/- 60 seconds.")
        if self.sync_tolerance_ms is not None and not 1 <= int(self.sync_tolerance_ms) <= 5000:
            raise ValueError("Second-camera sync tolerance must be between 1 and 5000 milliseconds.")
        return self


def _cache_model_dir() -> Path:
    # Keep the Pose Landmarker model alongside the other Soñar2D-cached models,
    # including a custom cache root chosen in the GTK Settings page.
    try:
        from .runtime import get_cache_root
        return get_cache_root() / "mediapipe"
    except Exception:
        override = os.environ.get("SONAR2D_MODEL_CACHE_DIR")
        if override:
            return Path(override).expanduser() / "mediapipe"
        xdg = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
        return xdg / "sonar2d-generator" / "mediapipe"


def resolve_pose_model(variant: str = "Full", cache_dir: str | Path | None = None,
                       progress: Callable[[str], None] | None = None) -> Path:
    """Ensure the pinned MediaPipe .task model is available in Soñar2D's cache."""
    if variant not in MODEL_URLS:
        raise ValueError(f"Unknown MediaPipe pose model: {variant}")
    root = Path(cache_dir).expanduser() if cache_dir else _cache_model_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"pose_landmarker_{variant.lower()}.task"
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    temporary = path.with_suffix(path.suffix + ".download")
    temporary.unlink(missing_ok=True)
    if progress:
        progress(f"Downloading MediaPipe Pose Landmarker ({variant})…")
    request = urllib.request.Request(MODEL_URLS[variant], headers={"User-Agent": "Sonar2D-Generator/0.18"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                downloaded += len(chunk)
                if progress and total:
                    progress(f"Downloading pose model… {downloaded / total:.0%}")
        if temporary.stat().st_size < 1_000_000:
            raise RuntimeError("Downloaded pose model is unexpectedly small; check the network response.")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def _landmarks_to_array(landmarks: Any) -> np.ndarray:
    """Convert MediaPipe landmark objects to [x,y,z,visibility,presence]."""
    values = np.zeros((33, 5), dtype=np.float32)
    if not landmarks:
        return values
    for index, item in enumerate(list(landmarks)[:33]):
        try:
            xyz = [float(getattr(item, axis, 0.0)) for axis in ("x", "y", "z")]
            visibility = float(getattr(item, "visibility", 1.0))
            presence = float(getattr(item, "presence", 1.0))
        except (TypeError, ValueError, OverflowError):
            continue
        if not np.isfinite(xyz).all():
            continue
        values[index, :3] = xyz
        values[index, 3] = visibility if math.isfinite(visibility) else 0.0
        values[index, 4] = presence if math.isfinite(presence) else 0.0
    return values


def _pick_pose(result: Any, previous_center: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    poses = getattr(result, "pose_landmarks", None) or []
    worlds = getattr(result, "pose_world_landmarks", None) or []
    if not poses:
        return np.zeros((33, 5), np.float32), np.zeros((33, 5), np.float32)
    # Select a visible torso on the first sample, then prefer the detection
    # closest to the previously selected pelvis center. This reduces identity
    # switching when another person briefly enters the frame.
    best_index = 0
    best_score = float("-inf")
    for index, pose in enumerate(poses):
        arr = _landmarks_to_array(pose)
        torso = arr[[11, 12, 23, 24], 3:5]
        visibility = float(np.mean(_confidence(arr)[[11, 12, 23, 24]])) if torso.size else 0.0
        hips = arr[[23, 24], :2]
        center = tuple(np.mean(hips, axis=0).tolist()) if np.isfinite(hips).all() else tuple(np.mean(arr[[11, 12], :2], axis=0).tolist())
        continuity_penalty = 0.0
        if previous_center is not None and all(math.isfinite(v) for v in center):
            continuity_penalty = min(1.0, math.dist(center, previous_center)) * 0.65
        score = visibility - continuity_penalty
        if score > best_score:
            best_score, best_index = score, index
    image_pose = _landmarks_to_array(poses[best_index])
    world_pose = _landmarks_to_array(worlds[best_index]) if best_index < len(worlds) else np.zeros((33, 5), np.float32)
    return image_pose, world_pose


def _video_timestamp(cap: Any, frame_index: int, source_fps: float, previous_ms: int) -> int:
    raw = float(cap.get(cv2.CAP_PROP_POS_MSEC))
    fallback = frame_index * 1000.0 / max(source_fps, 1.0)
    candidate = raw if math.isfinite(raw) and raw > previous_ms else fallback
    timestamp = max(int(round(candidate)), previous_ms + 1)
    return timestamp


def _draw_pose(frame: np.ndarray, landmarks: np.ndarray, confidence: float = 0.2) -> np.ndarray:
    output = frame.copy()
    height, width = output.shape[:2]
    good = np.asarray(landmarks)
    for start, end in POSE_CONNECTIONS:
        if min(good[start, 3], good[end, 3]) < confidence:
            continue
        a = (int(round(good[start, 0] * width)), int(round(good[start, 1] * height)))
        b = (int(round(good[end, 0] * width)), int(round(good[end, 1] * height)))
        if all(-width <= value <= width * 2 for value in (a[0], b[0])) and all(-height <= value <= height * 2 for value in (a[1], b[1])):
            cv2.line(output, a, b, (50, 225, 255), max(1, min(width, height) // 240), cv2.LINE_AA)
    for point in good:
        if point[3] >= confidence:
            x, y = int(round(point[0] * width)), int(round(point[1] * height))
            if 0 <= x < width and 0 <= y < height:
                cv2.circle(output, (x, y), max(2, min(width, height) // 100), (255, 190, 40), -1, cv2.LINE_AA)
    return output


def _scan_video(video_path: str | Path, config: MotionCaptureConfig, model_path: Path,
                preview_path: Path | None = None,
                progress: Callable[[str, float], None] | None = None) -> dict[str, Any]:
    """Decode and track one video. Frames are streamed; only compact pose arrays are retained."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RuntimeError(
            "Motion capture requires MediaPipe Tasks. Install it with: "
            "python -m pip install 'mediapipe>=1.1.0,<2' or use the Soñar2D Motion Capture setup option."
        ) from exc

    path = Path(video_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {path}. Try MP4 (H.264) or MOV from the phone.")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(source_fps) or source_fps < 1.0 or source_fps > 240.0:
        source_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / source_fps if total_frames > 0 else 0.0
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=2,
        min_pose_detection_confidence=config.min_confidence,
        min_pose_presence_confidence=config.min_confidence,
        min_tracking_confidence=max(0.2, config.min_confidence),
        output_segmentation_masks=False,
    )
    samples: list[dict[str, Any]] = []
    writer = None
    writer_size: tuple[int, int] | None = None
    preview_still_path = preview_path.with_suffix(".png") if preview_path is not None else None
    preview_temp_path = preview_path.with_name(preview_path.stem + ".partial" + preview_path.suffix) if preview_path is not None else None
    preview_writer_unavailable = False
    previous_center: tuple[float, float] | None = None
    frame_index = -1
    previous_timestamp = -1
    next_sample_ms = 0.0
    sample_interval = 1000.0 / config.sample_fps
    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while len(samples) < config.max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                frame_index += 1
                timestamp_ms = _video_timestamp(cap, frame_index, source_fps, previous_timestamp)
                if timestamp_ms + 0.5 < next_sample_ms:
                    previous_timestamp = timestamp_ms
                    continue
                previous_timestamp = timestamp_ms
                height, width = bgr.shape[:2]
                if min(width, height) <= 0:
                    continue
                scale = min(1.0, config.max_side / max(width, height))
                if scale < 1.0:
                    process_bgr = cv2.resize(bgr, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
                else:
                    process_bgr = bgr
                rgb = cv2.cvtColor(process_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                # Tasks VIDEO mode requires strictly monotonic timestamps.
                task_timestamp = max(timestamp_ms, samples[-1]["timestamp_ms"] + 1 if samples else 0)
                result = landmarker.detect_for_video(mp_image, task_timestamp)
                image_pose, world_pose = _pick_pose(result, previous_center)
                torso_center = image_pose[[23, 24], :2]
                if float(np.mean(_confidence(image_pose)[[23, 24]])) >= config.min_confidence and np.isfinite(torso_center).all():
                    previous_center = tuple(np.mean(torso_center, axis=0).tolist())
                sample = {
                    "frame": len(samples),
                    "timestamp_ms": task_timestamp,
                    "width": int(width),
                    "height": int(height),
                    "landmarks": image_pose.tolist(),
                    "world_landmarks": world_pose.tolist(),
                }
                samples.append(sample)
                if preview_path is not None:
                    overlay = _draw_pose(bgr, image_pose)
                    if len(samples) == 1 and preview_still_path is not None:
                        preview_path.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(preview_still_path), overlay)
                    if writer is None and not preview_writer_unavailable:
                        preview_path.parent.mkdir(parents=True, exist_ok=True)
                        if preview_temp_path is not None:
                            preview_temp_path.unlink(missing_ok=True)
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(preview_temp_path), fourcc, float(config.sample_fps), (width, height))
                        if not writer.isOpened():
                            writer.release()
                            writer = None
                            preview_writer_unavailable = True
                        else:
                            writer_size = (width, height)
                    if writer is not None:
                        if writer_size != (width, height):
                            overlay = cv2.resize(overlay, writer_size, interpolation=cv2.INTER_AREA)
                        writer.write(overlay)
                next_sample_ms += sample_interval
                if progress and (len(samples) % 8 == 0 or len(samples) == 1):
                    fraction = min(0.95, frame_index / max(1, total_frames)) if total_frames > 0 else 0.0
                    progress(f"Tracking {path.name}: {len(samples)} sampled frames", fraction)
    except Exception:
        if writer is not None:
            writer.release()
            writer = None
        if preview_temp_path is not None:
            preview_temp_path.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if len(samples) < 2:
        if preview_temp_path is not None:
            preview_temp_path.unlink(missing_ok=True)
        raise ValueError(f"Only {len(samples)} usable samples were read from {path}. The video may be too short or corrupt.")
    if preview_temp_path is not None and preview_temp_path.is_file() and preview_temp_path.stat().st_size > 0:
        preview_temp_path.replace(preview_path)
    elif preview_temp_path is not None:
        preview_temp_path.unlink(missing_ok=True)
    return {
        "source": str(path), "source_fps": source_fps, "duration_seconds": duration,
        "sample_fps": config.sample_fps, "sample_count": len(samples), "samples": samples,
        "preview_video": str(preview_path) if preview_path is not None and preview_path.is_file() else None,
        "preview_still": str(preview_still_path) if preview_still_path is not None and preview_still_path.is_file() else None,
        "preview_encoder_unavailable": bool(preview_writer_unavailable),
    }


def _confidence(landmarks: np.ndarray) -> np.ndarray:
    values = np.asarray(landmarks, dtype=np.float32)
    visibility = np.nan_to_num(values[:, 3], nan=0.0, posinf=0.0, neginf=0.0)
    presence = np.nan_to_num(values[:, 4], nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(visibility, 0.0, 1.0) * np.clip(presence, 0.0, 1.0)


def _body_local_world(world: np.ndarray) -> np.ndarray | None:
    """Make a body-local 2D view from MediaPipe world landmarks for cross-view fallback."""
    world = np.asarray(world, dtype=np.float32)
    if world.shape != (33, 5) or float(np.mean(_confidence(world)[[11, 12, 23, 24]])) < 0.15:
        return None
    points = world[:, :3]
    torso_points = points[[11, 12, 23, 24]]
    if not np.isfinite(torso_points).all():
        return None
    shoulder_mid = (points[11] + points[12]) * 0.5
    hip_mid = (points[23] + points[24]) * 0.5
    horizontal = points[12] - points[11]
    shoulder_width = float(np.linalg.norm(horizontal))
    vertical = hip_mid - shoulder_mid
    if shoulder_width < 1e-4:
        return None
    x_axis = horizontal / shoulder_width
    vertical = vertical - np.dot(vertical, x_axis) * x_axis
    torso_height = float(np.linalg.norm(vertical))
    if torso_height < 1e-4:
        return None
    y_axis = vertical / torso_height
    relative = points - hip_mid
    return np.column_stack((relative @ x_axis / shoulder_width, relative @ y_axis / torso_height)).astype(np.float32)


def _map_body_local_to_primary(canonical: np.ndarray, primary_landmarks: np.ndarray,
                               primary_width: int, primary_height: int) -> np.ndarray | None:
    primary = np.asarray(primary_landmarks, dtype=np.float32)
    shoulder_mid = (primary[11, :2] + primary[12, :2]) * 0.5
    hip_mid = (primary[23, :2] + primary[24, :2]) * 0.5
    h = (primary[12, :2] - primary[11, :2]) * np.array([primary_width, primary_height], np.float32)
    shoulder_width = float(np.linalg.norm(h))
    v = (hip_mid - shoulder_mid) * np.array([primary_width, primary_height], np.float32)
    primary_conf = _confidence(primary)
    if shoulder_width < 1.0 or float(np.mean(primary_conf[[11, 12, 23, 24]])) < 0.12:
        return None
    x_axis = h / shoulder_width
    v = v - np.dot(v, x_axis) * x_axis
    torso_height = float(np.linalg.norm(v))
    if torso_height < 1.0:
        return None
    y_axis = v / torso_height
    hip_px = hip_mid * np.array([primary_width, primary_height], np.float32)
    mapped_px = hip_px + canonical[:, :1] * shoulder_width * x_axis + canonical[:, 1:2] * torso_height * y_axis
    return mapped_px / np.array([primary_width, primary_height], np.float32)


def fuse_dual_views(primary: dict[str, Any], secondary: dict[str, Any] | None,
                    config: MotionCaptureConfig) -> dict[str, Any]:
    """Align a second view by timestamps and recover occluded joints in body-local space."""
    primary_samples = primary["samples"]
    if secondary is None:
        fused = [dict(sample, fusion="single-view") for sample in primary_samples]
        return {**primary, "samples": fused, "view_count": 1, "fusion_method": "single-view 2D landmarks"}

    secondary_samples = secondary["samples"]
    secondary_times = [int(s["timestamp_ms"]) + int(config.secondary_offset_ms) for s in secondary_samples]
    tolerance = config.sync_tolerance_ms or int(round(500.0 / config.sample_fps))
    fused_samples = []
    secondary_cursor = 0
    for p_sample in primary_samples:
        timestamp = int(p_sample["timestamp_ms"])
        while secondary_cursor + 1 < len(secondary_times) and secondary_times[secondary_cursor + 1] < timestamp:
            secondary_cursor += 1
        candidates = [secondary_cursor]
        if secondary_cursor + 1 < len(secondary_times):
            candidates.append(secondary_cursor + 1)
        candidate = min(candidates, key=lambda i: abs(secondary_times[i] - timestamp))
        s_sample = secondary_samples[candidate] if abs(secondary_times[candidate] - timestamp) <= tolerance else None
        p_landmarks = np.asarray(p_sample["landmarks"], dtype=np.float32)
        fused = p_landmarks.copy()
        recovered = 0
        if s_sample is not None:
            secondary_world = np.asarray(s_sample["world_landmarks"], dtype=np.float32)
            canonical = _body_local_world(secondary_world)
            mapped = _map_body_local_to_primary(
                canonical, p_landmarks, int(p_sample["width"]), int(p_sample["height"])
            ) if canonical is not None else None
            if mapped is not None:
                p_conf = _confidence(p_landmarks)
                s_conf = _confidence(secondary_world)
                for joint in range(33):
                    if s_conf[joint] <= p_conf[joint] * 0.75 or s_conf[joint] < config.min_confidence:
                        continue
                    weight_secondary = float(np.clip((s_conf[joint] - p_conf[joint]) / max(s_conf[joint], 1e-6), 0.0, 0.85))
                    if p_conf[joint] < config.min_confidence:
                        weight_secondary = 1.0
                        recovered += 1
                    fused[joint, :2] = (1.0 - weight_secondary) * fused[joint, :2] + weight_secondary * mapped[joint]
                    fused[joint, 3] = max(fused[joint, 3], min(1.0, s_conf[joint]))
                    fused[joint, 4] = max(fused[joint, 4], min(1.0, s_conf[joint]))
        fused_sample = dict(p_sample)
        fused_sample["landmarks"] = fused.tolist()
        fused_sample["fusion"] = "dual-view body-local confidence fusion" if s_sample is not None else "primary-only (no synchronized secondary frame)"
        fused_sample["secondary_timestamp_ms"] = int(secondary_times[candidate]) if s_sample is not None else None
        fused_sample["secondary_recovered_joints"] = int(recovered)
        fused_samples.append(fused_sample)
    recovered_total = sum(s.get("secondary_recovered_joints", 0) for s in fused_samples)
    return {
        **primary, "samples": fused_samples, "view_count": 2,
        "secondary_source": secondary.get("source"),
        "secondary_offset_ms": int(config.secondary_offset_ms),
        "fusion_method": "confidence-weighted body-local dual-view fallback; not calibrated stereo triangulation",
        "secondary_recovered_joint_samples": recovered_total,
    }


def stabilize_landmarks(samples: list[dict[str, Any]], *, min_confidence: float = 0.35,
                         smoothing: float = 0.35, max_gap_frames: int = 5) -> list[dict[str, Any]]:
    """Repair short detection gaps, reject isolated spikes, and smooth the 33 landmark tracks."""
    if not samples:
        raise ValueError("No motion-capture samples to stabilize.")
    data = np.asarray([s["landmarks"] for s in samples], dtype=np.float32)
    if data.ndim != 3 or data.shape[1:] != (33, 5):
        raise ValueError("Each mocap sample must contain 33 x/y/z/visibility/presence landmarks.")
    out = data.copy()
    timestamps_ms = np.asarray([int(s["timestamp_ms"]) for s in samples], dtype=np.int64)
    if np.any(np.diff(timestamps_ms) <= 0):
        raise ValueError("Motion-capture timestamps must be strictly increasing.")
    timestamps = timestamps_ms.astype(np.float64) / 1000.0
    for joint in range(33):
        confidence = _confidence(data[:, joint, :])
        valid = np.isfinite(data[:, joint, :3]).all(axis=1) & (confidence >= min_confidence)
        # Detect isolated single-frame spikes by checking whether the next sample
        # returns near the previous one. Real direction changes remain untouched.
        for index in range(1, len(samples) - 1):
            if valid[index - 1] and valid[index] and valid[index + 1]:
                d1 = float(np.linalg.norm(data[index, joint, :2] - data[index - 1, joint, :2]))
                d2 = float(np.linalg.norm(data[index + 1, joint, :2] - data[index, joint, :2]))
                bridge = float(np.linalg.norm(data[index + 1, joint, :2] - data[index - 1, joint, :2]))
                if d1 > 0.30 and d2 > 0.30 and bridge < 0.12:
                    valid[index] = False
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices) == 0:
            out[:, joint, 0:3] = np.nan
            out[:, joint, 3:5] = 0.0
            continue
        # Interpolate bounded gaps only; never invent an entire unseen limb.
        for left, right in zip(valid_indices[:-1], valid_indices[1:]):
            gap = int(right - left - 1)
            if 0 < gap <= max_gap_frames:
                for coordinate in range(3):
                    out[left + 1:right, joint, coordinate] = np.interp(
                        timestamps[left + 1:right], [timestamps[left], timestamps[right]],
                        [out[left, joint, coordinate], out[right, joint, coordinate]],
                    )
                out[left + 1:right, joint, 3:5] = np.minimum(out[left, joint, 3:5], out[right, joint, 3:5]) * 0.8
                valid[left + 1:right] = True
        smooth_amount = float(np.clip(smoothing, 0.0, 0.95))
        if smooth_amount > 0:
            valid_now = np.flatnonzero(valid)
            alpha = 1.0 - smooth_amount
            for coordinate in range(3):
                values = out[valid_now, joint, coordinate].astype(np.float64)
                forward = values.copy()
                backward = values.copy()
                for position in range(1, len(values)):
                    forward[position] = alpha * values[position] + (1.0 - alpha) * forward[position - 1]
                for position in range(len(values) - 2, -1, -1):
                    backward[position] = alpha * values[position] + (1.0 - alpha) * backward[position + 1]
                out[valid_now, joint, coordinate] = ((forward + backward) * 0.5).astype(np.float32)
        out[~valid, joint, 3:5] = 0.0
    result = []
    for index, sample in enumerate(samples):
        item = dict(sample)
        item["landmarks"] = out[index].tolist()
        result.append(item)
    return result


def _valid_joint_points(sample: dict[str, Any], min_confidence: float) -> dict[str, tuple[float, float]]:
    lm = np.asarray(sample["landmarks"], dtype=np.float32)
    width, height = max(1, int(sample["width"])), max(1, int(sample["height"]))
    conf = _confidence(lm)
    def point(index: int) -> tuple[float, float] | None:
        if conf[index] < min_confidence or not np.isfinite(lm[index, :2]).all():
            return None
        return float(lm[index, 0] * width), float(lm[index, 1] * height)
    def midpoint(a: tuple[float, float] | None, b: tuple[float, float] | None):
        if a is None or b is None:
            return a or b
        return ((a[0] + b[0]) * .5, (a[1] + b[1]) * .5)
    lh, rh = point(23), point(24)
    ls, rs = point(11), point(12)
    hip = midpoint(lh, rh)
    shoulder = midpoint(ls, rs)
    nose = point(0)
    if hip is None or shoulder is None:
        return {}
    spine = (hip[0] + (shoulder[0] - hip[0]) * .62, hip[1] + (shoulder[1] - hip[1]) * .62)
    neck = (shoulder[0] + ((nose or shoulder)[0] - shoulder[0]) * .55,
            shoulder[1] + ((nose or shoulder)[1] - shoulder[1]) * .55)
    result: dict[str, tuple[float, float] | None] = {
        "pelvis": hip, "spine": spine, "chest": shoulder, "neck": neck,
        "head": nose or neck,
        "left_shoulder": ls, "left_elbow": point(13), "left_wrist": point(15),
        "right_shoulder": rs, "right_elbow": point(14), "right_wrist": point(16),
        "left_hip": lh, "left_knee": point(25), "left_ankle": point(27), "left_toe": point(31),
        "right_hip": rh, "right_knee": point(26), "right_ankle": point(28), "right_toe": point(32),
    }
    return {name: value for name, value in result.items() if value is not None}


def _angle_delta(target_vector: tuple[float, float], base_vector: tuple[float, float]) -> float:
    target = math.degrees(math.atan2(target_vector[1], target_vector[0]))
    base = math.degrees(math.atan2(base_vector[1], base_vector[0]))
    return (target - base + 180.0) % 360.0 - 180.0


def unwrap_angle_sequence(values: list[float] | tuple[float, ...]) -> list[float]:
    """Unwrap wrapped joint angles so adjacent keyframes take the short path."""
    result: list[float] = []
    previous: float | None = None
    for raw in values:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("Joint-angle sequences must contain finite values.")
        if previous is not None:
            while value - previous > 180.0:
                value -= 360.0
            while value - previous < -180.0:
                value += 360.0
        result.append(value)
        previous = value
    return result


def retarget_track_to_keyframes(track: dict[str, Any], rig: dict[str, Any], *, frame_count: int = 32,
                                min_confidence: float = 0.35, root_motion: float = 0.25,
                                loop: bool = False, loop_blend_frames: int = 4) -> dict[str, Any]:
    """Convert a fused track to rig keyframes, optionally easing the motion into a loop.

    Loop closure works in joint-angle space (using the shortest equivalent angle)
    and normalized root translation. The first pose remains untouched; the final
    keyframe is eased toward the start without being replaced by an exact copy.
    """
    from .rigs import validate_rig

    rig = validate_rig(rig)
    if rig.get("profile") != "Humanoid":
        raise ValueError("Phone-video pose capture currently retargets to the Humanoid rig profile.")
    samples = track.get("samples") or []
    if len(samples) < 2:
        raise ValueError("Track needs at least two valid samples.")
    if not 4 <= int(frame_count) <= 1800:
        raise ValueError("Retarget frame count must be between 4 and 1800.")
    indices = np.linspace(0, len(samples) - 1, int(frame_count)).round().astype(int)
    base_nodes = {node["name"]: (float(node["x"]), float(node["y"])) for node in rig["nodes"]}
    children: dict[str, list[str]] = {name: [] for name in base_nodes}
    for node in rig["nodes"]:
        if node.get("parent") is not None:
            children[node["parent"]].append(node["name"])
    ordered = []
    def walk(name: str):
        ordered.append(name)
        for child in children[name]:
            walk(child)
    walk(rig["root"])
    keyframes = []
    root_positions = []
    for output_index, sample_index in enumerate(indices):
        sample = samples[int(sample_index)]
        target = _valid_joint_points(sample, min_confidence)
        if "pelvis" not in target or "chest" not in target:
            raise ValueError(
                f"Pose confidence is too low around capture frame {sample_index}. "
                "Try a clearer, brighter full-body video or lower the visibility threshold slightly."
            )
        # Fill non-essential missing rig joints from the rest pose. The renderer
        # still has a complete skeleton and will not create exploding coordinates.
        for name, position in base_nodes.items():
            target.setdefault(name, (position[0] * int(sample["width"]), position[1] * int(sample["height"])))
        local_angles: dict[str, float] = {}
        world_angles: dict[str, float] = {}
        for name in ordered:
            child_candidates = [child for child in children[name] if child in target]
            if not child_candidates:
                parent_name = next((node.get("parent") for node in rig["nodes"] if node["name"] == name), None)
                world_angles[name] = world_angles.get(parent_name, 0.0) if parent_name else 0.0
                continue
            child = child_candidates[0]
            base_parent = (base_nodes[name][0] * 512.0, base_nodes[name][1] * 768.0)
            base_child = (base_nodes[child][0] * 512.0, base_nodes[child][1] * 768.0)
            base_vector = (base_child[0] - base_parent[0], base_child[1] - base_parent[1])
            target_vector = (target[child][0] - target[name][0], target[child][1] - target[name][1])
            if math.hypot(*target_vector) < 1e-3 or math.hypot(*base_vector) < 1e-3:
                desired_world = world_angles.get(name, 0.0)
            else:
                desired_world = _angle_delta(target_vector, base_vector)
            parent = next((node.get("parent") for node in rig["nodes"] if node["name"] == name), None)
            inherited = world_angles.get(parent, 0.0) if parent else 0.0
            local = (desired_world - inherited + 180.0) % 360.0 - 180.0
            local_angles[name] = round(local, 3)
            world_angles[name] = inherited + local
        root = target[rig["root"]]
        root_positions.append((root[0] / max(1, int(sample["width"])), root[1] / max(1, int(sample["height"]))))
        keyframes.append({"frame": output_index, "angles": local_angles})
    # Convert wrapped [-180, 180] angles to continuous curves before the rig
    # renderer interpolates between keyframes. This prevents a captured turn
    # crossing +179/-179 degrees from snapping through the opposite direction.
    angle_names = sorted(set().union(*(keyframe["angles"].keys() for keyframe in keyframes)))
    for name in angle_names:
        unwrapped = unwrap_angle_sequence([keyframe["angles"].get(name, 0.0) for keyframe in keyframes])
        for keyframe, value in zip(keyframes, unwrapped):
            keyframe["angles"][name] = round(value, 3)
    x0, y0 = root_positions[0]
    for keyframe, (x, y) in zip(keyframes, root_positions):
        keyframe["root_offset"] = [
            round(float(np.clip((x - x0) * root_motion, -0.20, 0.20)), 5),
            round(float(np.clip((y - y0) * root_motion, -0.16, 0.16)), 5),
        ]

    loop_report = {"enabled": bool(loop), "applied": False, "blend_frames": 0,
                   "angular_error_before_degrees": 0.0, "angular_error_after_degrees": 0.0,
                   "root_error_before": 0.0, "root_error_after": 0.0,
                   "method": "shortest-angle and normalized-root eased closure"}
    if loop and len(keyframes) >= 4:
        blend_count = min(max(1, int(loop_blend_frames)), len(keyframes) - 1)
        names = sorted(angle_names)
        def angular_error() -> float:
            values = []
            for name in names:
                a = float(keyframes[0]["angles"].get(name, 0.0))
                b = float(keyframes[-1]["angles"].get(name, 0.0))
                values.append(abs((b - a + 180.0) % 360.0 - 180.0))
            return float(np.mean(values)) if values else 0.0
        def root_error() -> float:
            a = np.asarray(keyframes[0].get("root_offset", [0.0, 0.0]), dtype=np.float64)
            b = np.asarray(keyframes[-1].get("root_offset", [0.0, 0.0]), dtype=np.float64)
            return float(np.linalg.norm(b - a))
        angular_before = angular_error()
        root_before = root_error()
        # Find the nearest equivalent first angle (e.g. 0° and 360° are the
        # same orientation) so full turns do not get flattened into reversals.
        targets = {}
        for name in names:
            first_value = float(keyframes[0]["angles"].get(name, 0.0))
            last_value = float(keyframes[-1]["angles"].get(name, first_value))
            targets[name] = first_value + round((last_value - first_value) / 360.0) * 360.0
        root_target = list(keyframes[0].get("root_offset", [0.0, 0.0]))
        # Tail-only smoothstep keeps the beginning intact and leaves a little
        # residual movement on the last frame to avoid a duplicated still.
        tail_start = len(keyframes) - blend_count
        for index in range(tail_start, len(keyframes)):
            phase = (index - tail_start + 1) / (blend_count + 1)
            weight = 0.90 * (phase * phase * (3.0 - 2.0 * phase))
            for name in names:
                current = float(keyframes[index]["angles"].get(name, 0.0))
                keyframes[index]["angles"][name] = round(current * (1.0 - weight) + targets[name] * weight, 3)
            current_root = keyframes[index].get("root_offset", [0.0, 0.0])
            keyframes[index]["root_offset"] = [
                round(float(current_root[axis]) * (1.0 - weight) + float(root_target[axis]) * weight, 5)
                for axis in range(2)
            ]
        loop_report.update({
            "applied": True, "blend_frames": blend_count,
            "angular_error_before_degrees": round(angular_before, 5),
            "angular_error_after_degrees": round(angular_error(), 5),
            "root_error_before": round(root_before, 7),
            "root_error_after": round(root_error(), 7),
        })

    return {
        "schema": "sonar2d.motion-capture.keyframes.v1",
        "source": "MediaPipe Pose Landmarker",
        "frame_count": int(frame_count),
        "rig_profile": "Humanoid",
        "loop_correction": loop_report,
        "keyframes": keyframes,
    }


def analyze_motion_capture(primary_video: str | Path, *, secondary_video: str | Path | None = None,
                           config: MotionCaptureConfig | None = None, output_dir: str | Path | None = None,
                           progress: Callable[[str, float], None] | None = None) -> dict[str, Any]:
    """Track one or two phone videos and persist stable, editable pose data."""
    config = (config or MotionCaptureConfig()).validate()
    primary_path = Path(primary_video).expanduser()
    if not primary_path.is_file():
        raise FileNotFoundError(f"Primary video not found: {primary_path}")
    if secondary_video:
        secondary_path = Path(secondary_video).expanduser()
        if not secondary_path.is_file():
            raise FileNotFoundError(f"Second-angle video not found: {secondary_path}")
        try:
            if primary_path.resolve() == secondary_path.resolve():
                raise ValueError("Choose two different video files for the primary and second camera angles.")
        except OSError:
            pass
    else:
        secondary_path = None
    root = Path(output_dir).expanduser() if output_dir else Path(os.environ.get("SONAR2D_OUTPUT_DIR", Path.cwd() / "outputs")) / "motion_capture"
    root.mkdir(parents=True, exist_ok=True)
    model_path = resolve_pose_model(
        config.model_variant,
        progress=(lambda message: progress(message, 0.01)) if progress else None,
    )
    primary_preview = root / "primary_pose_preview.mp4"
    if progress:
        progress("Tracking the primary phone video…", 0.02)
    primary = _scan_video(primary_path, config, model_path, primary_preview,
                          (lambda text, frac: progress(text, 0.02 + 0.43 * frac)) if progress else None)
    secondary = None
    secondary_preview = None
    if secondary_path:
        secondary_preview = root / "secondary_pose_preview.mp4"
        if progress:
            progress("Tracking the second camera angle…", 0.47)
        secondary = _scan_video(secondary_path, config, model_path, secondary_preview,
                                (lambda text, frac: progress(text, 0.47 + 0.35 * frac)) if progress else None)
    if progress:
        progress("Synchronizing views and stabilizing landmark tracks…", 0.84)
    fused = fuse_dual_views(primary, secondary, config)
    fused["samples"] = stabilize_landmarks(
        fused["samples"], min_confidence=config.min_confidence,
        smoothing=config.smoothing, max_gap_frames=config.max_gap_frames,
    )
    fused["config"] = asdict(config)
    fused["primary_preview"] = primary.get("preview_video")
    fused["primary_preview_still"] = primary.get("preview_still")
    fused["secondary_preview"] = secondary.get("preview_video") if secondary else None
    fused["secondary_preview_still"] = secondary.get("preview_still") if secondary else None
    fused["stability"] = {
        "smoothing": config.smoothing,
        "short_gap_interpolation_frames": config.max_gap_frames,
        "confidence_threshold": config.min_confidence,
        "samples": len(fused["samples"]),
        "frames_with_secondary_recovery": sum(1 for s in fused["samples"] if s.get("secondary_recovered_joints", 0)),
    }
    path = root / "motion_capture_track.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(fused, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    fused["track_path"] = str(path)
    if progress:
        progress("Motion tracking complete.", 1.0)
    return fused


def save_retarget_keyframes(track: dict[str, Any], rig: dict[str, Any], output_path: str | Path,
                            *, frame_count: int = 32, min_confidence: float = 0.35,
                            root_motion: float = 0.25) -> str:
    data = retarget_track_to_keyframes(track, rig, frame_count=frame_count,
                                       min_confidence=min_confidence, root_motion=root_motion)
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
    return str(path)
