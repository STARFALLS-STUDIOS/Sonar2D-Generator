"""Optical-flow motion analysis and timestamp suggestions for Foley/SFX."""
from __future__ import annotations
from dataclasses import asdict
from typing import Sequence
import numpy as np
import cv2
from PIL import Image

from .audio import SoundCue


def analyze_motion_events(frames: Sequence[Image.Image], *, fps: int, subject_type: str,
                          action: str = "custom", max_events: int = 8) -> tuple[list[SoundCue], dict]:
    """Estimate motion accents using optical-flow magnitude.

    These are heuristic event proposals with confidence scores, not semantic
    contact detection. User review remains important, particularly for limbs.
    """
    if len(frames) < 2: return [], {"motion_energy": [], "events": []}
    gray = []
    masks = []
    for frame in frames:
        rgba = np.asarray(frame.convert("RGBA"))
        rgb = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)
        gray.append(cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(rgba[..., 3], (160,160), interpolation=cv2.INTER_AREA) > 12)
    energies = []
    for i in range(1, len(gray)):
        flow = cv2.calcOpticalFlowFarneback(gray[i-1], gray[i], None, 0.5, 3, 17, 3, 5, 1.1, 0)
        mag = np.linalg.norm(flow, axis=2)
        active = masks[i] | masks[i-1]
        value = float(np.mean(mag[active])) if np.any(active) else float(np.mean(mag))
        energies.append(value)
    e = np.asarray(energies, dtype=np.float32)
    if len(e) >= 3:
        e = np.convolve(e, np.array([.2, .6, .2], dtype=np.float32), mode="same")
    median = float(np.median(e)); p80 = float(np.percentile(e, 80)); peak_threshold = max(median * 1.25, p80 * .72, 0.10)
    candidates = []
    for i, value in enumerate(e):
        left = e[i-1] if i > 0 else -1
        right = e[i+1] if i + 1 < len(e) else -1
        if value >= peak_threshold and value >= left and value >= right:
            candidates.append((i, float(value)))
    # Avoid clustered micro-events; keep strongest event in each 180 ms neighborhood.
    selected = []
    for idx, value in sorted(candidates, key=lambda x: x[1], reverse=True):
        if all(abs(idx - prior[0]) >= max(1, int(round(.18 * fps))) for prior in selected):
            selected.append((idx, value))
    selected = sorted(selected[:max_events])

    st = subject_type.lower()
    if "plant" in st or "foliage" in st:
        prompt = "a close natural rustle of leaves and grass blades moving in a gust of wind"
        label = "foliage_rustle"
    elif "prop" in st or "object" in st:
        prompt = "a short tactile clunk and rattle from a game prop moving"
        label = "prop_movement"
    elif "particle" in st or "effect" in st:
        prompt = "a short magical energy whoosh with a crisp sparkling crackle"
        label = "effect_accent"
    elif "creature" in st:
        prompt = "a creature footfall or body movement impact with a subtle organic rustle"
        label = "creature_movement"
    else:
        prompt = "a single footstep impact with clothing and gear movement"
        label = "character_footfall"

    cues = []
    for idx, value in selected:
        start = max(0.0, (idx + 1) / float(fps))
        duration = min(.35, max(.16, 2.2 / float(fps)))
        max_duration = max(0.05, len(frames) / float(fps) - start)
        duration = min(duration, max_duration)
        confidence = float(np.clip((value - median) / max(peak_threshold - median, 1e-5), 0.25, 0.95))
        if duration > 0:
            cues.append(SoundCue(start, duration, prompt, event_type=label, confidence=confidence, frame_index=idx+1, source="optical_flow"))
    report = {
        "motion_energy": [round(float(x), 5) for x in e],
        "peak_threshold": float(peak_threshold),
        "events": [asdict(c) for c in cues],
        "method": "Farneback optical-flow magnitude peaks",
        "limitation": "Heuristic movement accents; does not identify semantic foot contact, wing impact or exact physical collision.",
    }
    return cues, report


def analyze_rig_events(poses: Sequence[dict[str, tuple[float, float]]], rig: dict,
                       *, fps: int, loop: bool = True) -> tuple[list[SoundCue], dict]:
    """Suggest Foley timestamps from known rig joint trajectories.

    This is more specific than raw optical flow for rigged sprites: foot nodes
    produce contact candidates, wing tips produce flap accents, and flexible
    appendages produce movement/rustle accents. Events remain suggestions.
    """
    if len(poses) < 3:
        return [], {"events": [], "method": "rig trajectory analysis"}
    profile = str(rig.get("profile", "")).lower()
    node_roles = {n["name"]: str(n.get("role", "")).lower() for n in rig.get("nodes", [])}
    if profile in ("humanoid", "quadruped", "six-legged insect"):
        selected_names = [n for n, role in node_roles.items() if role == "foot"]
        kind = "footfall"
        prompt = "a short grounded foot contact with a slight clothing, paw or leg movement"
    elif profile == "bird":
        selected_names = [n for n, role in node_roles.items() if role in ("wing_tip", "wing")]
        kind = "wing_flap"
        prompt = "a close wing flap with a soft air whoosh and feather rustle"
    elif profile == "fish":
        selected_names = [n for n, role in node_roles.items() if role in ("tail", "fin")]
        kind = "fin_stroke"
        prompt = "a short watery fin and tail stroke with a soft water swish"
    elif profile == "serpent":
        selected_names = [n for n, role in node_roles.items() if role == "spine"]
        kind = "body_slither"
        prompt = "a subtle reptile body sliding and scales brushing against the ground"
    elif profile == "plant / grass":
        selected_names = [n for n, role in node_roles.items() if role in ("leaf", "leaf_tip", "stem")]
        kind = "foliage_rustle"
        prompt = "leaves and blades of grass rustling in a light gust"
    elif profile == "hinged prop":
        selected_names = [n for n, role in node_roles.items() if role in ("hinge", "lid")]
        kind = "prop_hinge"
        prompt = "a wooden or metal hinge moving with a short creak and clunk"
    else:
        selected_names = []
        kind = "movement"
        prompt = "a short movement accent"

    candidates: list[tuple[int, float, str]] = []
    for name in selected_names:
        values = np.asarray([pose.get(name, (0, 0))[1] for pose in poses], dtype=np.float32)
        # For feet, screen-space y peaks represent the lowest/contact end of a step.
        # For wings/appendages any strong local vertical reversal is a useful cue.
        signal = values
        if len(signal) >= 5:
            signal = np.convolve(signal, np.array([.2, .6, .2]), mode="same")
        for i in range(len(signal)):
            left = signal[(i - 1) % len(signal)] if loop else (signal[i - 1] if i else signal[i])
            right = signal[(i + 1) % len(signal)] if loop else (signal[i + 1] if i + 1 < len(signal) else signal[i])
            is_peak = signal[i] >= left and signal[i] > right
            is_trough = signal[i] <= left and signal[i] < right
            if is_peak or (profile == "bird" and is_trough):
                # Confidence favours a clear position change around the extremum.
                contrast = abs(float(signal[i] - (left + right) / 2))
                candidates.append((i, float(np.clip(.55 + contrast * 5, .55, .92)), name))

    min_gap = max(1, int(round(.18 * fps)))
    chosen: list[tuple[int, float, str]] = []
    for idx, conf, name in sorted(candidates, key=lambda x: x[1], reverse=True):
        if all(abs(idx - prev[0]) >= min_gap for prev in chosen):
            chosen.append((idx, conf, name))
    chosen.sort(key=lambda x: x[0])
    cues = []
    duration_total = len(poses) / float(fps)
    for idx, conf, name in chosen[:10]:
        start = idx / float(fps)
        duration = min(.28, max(.14, 2.0 / fps), max(.05, duration_total - start))
        if duration > 0:
            cues.append(SoundCue(start, duration, prompt, event_type=kind, confidence=conf,
                                 frame_index=idx, source="rig_pose"))
    report = {
        "method": "Known rig joint trajectories",
        "rig_profile": rig.get("profile"),
        "tracked_joints": selected_names,
        "events": [asdict(cue) for cue in cues],
        "limitation": "Pose-derived event suggestions; exact foot-floor collision still depends on rig placement and floor contact settings.",
    }
    return cues, report
