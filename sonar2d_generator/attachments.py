"""2D hand, weapon and tool attachment for pose-guided sprite animation.

Attachment transforms are driven by rig wrist positions. Transparent prop PNGs are
recommended. One-hand mode follows the forearm direction; two-hand mode maps two
editable grip points onto both hand joints using a similarity transform.
"""
from __future__ import annotations

from typing import Any
import math

import cv2
import numpy as np
from PIL import Image

from .rigs import validate_rig

HANDLING_MODES = [
    "Right hand",
    "Left hand",
    "Two-handed grip",
    "Offhand / shield",
    "Back mount",
    "Hip mount",
    "Draw from holster",
    "Holster to back",
]


def _find_joint(pose: dict[str, tuple[float, float]], candidates: tuple[str, ...]) -> tuple[float, float] | None:
    for name in candidates:
        if name in pose:
            return pose[name]
    return None


def _point(value: tuple[float, float], size: tuple[int, int]) -> np.ndarray:
    return np.array([float(value[0]) * size[0], float(value[1]) * size[1]], dtype=np.float32)


def _single_hand_matrix(
    prop_size: tuple[int, int], canvas_size: tuple[int, int],
    grip: tuple[float, float], target: tuple[float, float],
    direction: tuple[float, float], scale: float, angle_offset: float,
) -> np.ndarray:
    pw, ph = prop_size
    cw, ch = canvas_size
    gx, gy = float(grip[0]) * pw, float(grip[1]) * ph
    tx, ty = float(target[0]) * cw, float(target[1]) * ch
    dx, dy = float(direction[0]), float(direction[1])
    angle = math.atan2(dy, dx) + math.radians(float(angle_offset))
    ca, sa = math.cos(angle) * scale, math.sin(angle) * scale
    a, b = ca, -sa
    c, d = sa, ca
    return np.array([[a, b, tx - a * gx - b * gy], [c, d, ty - c * gx - d * gy]], dtype=np.float32)


def _two_hand_matrix(
    prop_size: tuple[int, int], canvas_size: tuple[int, int],
    grip_a: tuple[float, float], grip_b: tuple[float, float],
    target_a: tuple[float, float], target_b: tuple[float, float],
    user_scale: float, angle_offset: float,
) -> np.ndarray:
    pw, ph = prop_size
    cw, ch = canvas_size
    pa = np.array([grip_a[0] * pw, grip_a[1] * ph], dtype=np.float32)
    pb = np.array([grip_b[0] * pw, grip_b[1] * ph], dtype=np.float32)
    qa = _point(target_a, canvas_size)
    qb = _point(target_b, canvas_size)
    src_vec = pb - pa
    dst_vec = qb - qa
    src_len = float(np.linalg.norm(src_vec))
    dst_len = float(np.linalg.norm(dst_vec))
    if src_len < 1.0 or dst_len < 1.0:
        raise ValueError("Two-handed attachment needs two distinct grip points and two distinct wrist joints.")
    angle = math.atan2(float(dst_vec[1]), float(dst_vec[0])) - math.atan2(float(src_vec[1]), float(src_vec[0]))
    angle += math.radians(float(angle_offset))
    scale = (dst_len / src_len) * float(user_scale)
    ca, sa = math.cos(angle) * scale, math.sin(angle) * scale
    a, b, c, d = ca, -sa, sa, ca
    return np.array([[a, b, qa[0] - a * pa[0] - b * pa[1]],
                     [c, d, qa[1] - c * pa[0] - d * pa[1]]], dtype=np.float32)


def _lerp(a: tuple[float, float], b: tuple[float, float], t: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _hand_similarity_matrix(
    canvas_size: tuple[int, int],
    source_elbow: tuple[float, float], source_wrist: tuple[float, float],
    target_elbow: tuple[float, float], target_wrist: tuple[float, float],
) -> np.ndarray:
    """Map a painted source hand layer from its source forearm to a posed forearm."""
    width, height = canvas_size
    se = _point(source_elbow, canvas_size)
    sw = _point(source_wrist, canvas_size)
    te = _point(target_elbow, canvas_size)
    tw = _point(target_wrist, canvas_size)
    sv = sw - se
    tv = tw - te
    sl = float(np.linalg.norm(sv))
    tl = float(np.linalg.norm(tv))
    if sl < 1.0 or tl < 1.0:
        raise ValueError("Hand foreground alignment requires visible elbow and wrist landmarks.")
    # Preserve the hand's size when a pose shortens the projected forearm.
    ratio = float(np.clip(tl / sl, 0.72, 1.38))
    angle = math.atan2(float(tv[1]), float(tv[0])) - math.atan2(float(sv[1]), float(sv[0]))
    ca, sa = math.cos(angle) * ratio, math.sin(angle) * ratio
    a, b, c, d = ca, -sa, sa, ca
    tx = tw[0] - a * sw[0] - b * sw[1]
    ty = tw[1] - c * sw[0] - d * sw[1]
    return np.array([[a, b, tx], [c, d, ty]], dtype=np.float32)


def _warp_hand_layer(
    layer: Image.Image,
    base_pose: dict[str, tuple[float, float]],
    pose: dict[str, tuple[float, float]],
    side: str,
    canvas_size: tuple[int, int],
) -> Image.Image:
    elbow_name, wrist_name = f"{side}_elbow", f"{side}_wrist"
    if elbow_name not in base_pose or wrist_name not in base_pose or elbow_name not in pose or wrist_name not in pose:
        raise ValueError(f"The {side} hand layer needs {elbow_name} and {wrist_name} rig joints.")
    matrix = _hand_similarity_matrix(
        canvas_size, base_pose[elbow_name], base_pose[wrist_name], pose[elbow_name], pose[wrist_name]
    )
    transformed = cv2.warpAffine(
        np.asarray(layer.convert("RGBA")), matrix, canvas_size,
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    return Image.fromarray(transformed, "RGBA")


def _punch_hand_hole(actor: Image.Image, hand_layers: list[Image.Image]) -> Image.Image:
    """Remove the source hand pixels so the prop can sit between body and hand."""
    rgba = np.asarray(actor.convert("RGBA")).copy()
    if not hand_layers:
        return Image.fromarray(rgba, "RGBA")
    masks = [np.asarray(layer.getchannel("A"), dtype=np.uint8) for layer in hand_layers]
    combined = np.maximum.reduce(masks)
    # A 1 px dilation hides the original hand edge under the foreground cutout.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    expanded = cv2.dilate(combined, kernel, iterations=1)
    keep = 1.0 - (expanded.astype(np.float32) / 255.0)
    rgba[..., 3] = np.clip(rgba[..., 3].astype(np.float32) * keep, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def attach_prop_frames(
    actor_frames: list[Image.Image],
    prop_image: Image.Image,
    rig: dict[str, Any],
    poses: list[dict[str, tuple[float, float]]],
    *,
    handling: str = "Right hand",
    grip: tuple[float, float] = (0.12, 0.5),
    secondary_grip: tuple[float, float] = (0.38, 0.5),
    scale: float = 1.0,
    angle_offset: float = 0.0,
    opacity: float = 1.0,
    prop_over_character: bool = False,
    right_hand_layer: Image.Image | None = None,
    left_hand_layer: Image.Image | None = None,
) -> tuple[list[Image.Image], list[Image.Image], list[Image.Image], dict[str, Any]]:
    """Attach a prop and optionally put painted hand cutouts in front of its handle.

    ``right_hand_layer`` and ``left_hand_layer`` are full-canvas RGBA cutouts
    extracted from the source character image using painted foreground masks.
    They are reoriented around the matching elbow/wrist vector for each frame.
    Returns final actor frames, prop-only layers, combined foreground-hand
    layers and attachment metadata.
    """
    rig = validate_rig(rig)
    if not actor_frames or len(actor_frames) != len(poses):
        raise ValueError("Actor frames and pose sequence must be non-empty and have matching lengths.")
    if handling not in HANDLING_MODES:
        raise ValueError(f"Unsupported item handling mode: {handling}")
    if rig.get("profile") != "Humanoid":
        raise ValueError("Handheld weapons and tools currently require a Humanoid rig with wrist joints.")
    if not (0.05 <= float(scale) <= 4.0):
        raise ValueError("Prop scale must be between 0.05 and 4.0.")
    if not (0.0 <= float(opacity) <= 1.0):
        raise ValueError("Prop opacity must be between 0 and 1.")
    if any(not (0 <= float(v) <= 1) for v in (*grip, *secondary_grip)):
        raise ValueError("Prop grip points must be normalized between 0 and 1.")

    base_pose = {node["name"]: (float(node["x"]), float(node["y"])) for node in rig["nodes"]}
    if right_hand_layer is not None:
        right_hand_layer = right_hand_layer.convert("RGBA")
        if right_hand_layer.size != actor_frames[0].size:
            right_hand_layer = right_hand_layer.resize(actor_frames[0].size, Image.Resampling.LANCZOS)
    if left_hand_layer is not None:
        left_hand_layer = left_hand_layer.convert("RGBA")
        if left_hand_layer.size != actor_frames[0].size:
            left_hand_layer = left_hand_layer.resize(actor_frames[0].size, Image.Resampling.LANCZOS)
    if handling == "Two-handed grip" and ((right_hand_layer is None) != (left_hand_layer is None)):
        raise ValueError("For a two-handed prop, paint both foreground hand masks or leave both empty to use legacy depth compositing.")
    prop = prop_image.convert("RGBA")
    if prop.getchannel("A").getbbox() is None:
        raise ValueError("The uploaded weapon/tool PNG is fully transparent.")
    prop_rgba = np.asarray(prop).copy()
    prop_rgba[..., 3] = np.clip(prop_rgba[..., 3].astype(np.float32) * float(opacity), 0, 255).astype(np.uint8)
    prop_h, prop_w = prop_rgba.shape[:2]
    layers: list[Image.Image] = []
    hand_foreground_frames: list[Image.Image] = []
    composites: list[Image.Image] = []

    for idx, (actor, pose) in enumerate(zip(actor_frames, poses)):
        rgba = actor.convert("RGBA")
        width, height = rgba.size
        right = _find_joint(pose, ("right_wrist", "right_hand"))
        left = _find_joint(pose, ("left_wrist", "left_hand"))
        right_elbow = _find_joint(pose, ("right_elbow", "right_forearm", "right_shoulder"))
        left_elbow = _find_joint(pose, ("left_elbow", "left_forearm", "left_shoulder"))
        chest = _find_joint(pose, ("chest", "spine", "pelvis"))
        hip = _find_joint(pose, ("right_hip", "pelvis", "spine"))

        if handling in ("Right hand", "Draw from holster", "Holster to back"):
            if right is None:
                raise ValueError("The selected rig has no right_wrist joint.")
            if handling == "Draw from holster":
                mount = hip or (0.58, 0.62)
                t = idx / max(1, len(actor_frames) - 1)
                t = t * t * (3 - 2 * t)
                target = _lerp(mount, right, t)
            elif handling == "Holster to back":
                mount = chest or (0.55, 0.38)
                t = idx / max(1, len(actor_frames) - 1)
                t = t * t * (3 - 2 * t)
                target = _lerp(right, mount, t)
            else:
                target = right
            elbow = right_elbow or (target[0] - .08, target[1] - .08)
            direction = (target[0] - elbow[0], target[1] - elbow[1])
            matrix = _single_hand_matrix(prop.size, rgba.size, grip, target, direction, float(scale), float(angle_offset))
        elif handling in ("Left hand", "Offhand / shield"):
            if left is None:
                raise ValueError("The selected rig has no left_wrist joint.")
            target = left
            elbow = left_elbow or (target[0] + .08, target[1] - .08)
            direction = (target[0] - elbow[0], target[1] - elbow[1])
            matrix = _single_hand_matrix(prop.size, rgba.size, grip, target, direction, float(scale), float(angle_offset))
        elif handling == "Two-handed grip":
            if right is None or left is None:
                raise ValueError("Two-handed grip requires right_wrist and left_wrist joints.")
            matrix = _two_hand_matrix(prop.size, rgba.size, grip, secondary_grip, right, left,
                                      float(scale), float(angle_offset))
        elif handling == "Back mount":
            target = chest or (0.54, 0.40)
            matrix = _single_hand_matrix(prop.size, rgba.size, grip, target, (0.0, -1.0), float(scale), float(angle_offset))
        elif handling == "Hip mount":
            target = hip or (0.58, 0.62)
            matrix = _single_hand_matrix(prop.size, rgba.size, grip, target, (0.0, 1.0), float(scale), float(angle_offset))
        else:  # defensive: all handling values are covered above
            raise ValueError(f"Unhandled prop mode: {handling}")

        transformed = cv2.warpAffine(
            prop_rgba, matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
        layer = Image.fromarray(transformed, "RGBA")
        current_hand_layers: list[Image.Image] = []
        if right_hand_layer is not None and handling in ("Right hand", "Two-handed grip", "Draw from holster", "Holster to back"):
            current_hand_layers.append(_warp_hand_layer(right_hand_layer, base_pose, pose, "right", rgba.size))
        if left_hand_layer is not None and handling in ("Left hand", "Two-handed grip", "Offhand / shield"):
            current_hand_layers.append(_warp_hand_layer(left_hand_layer, base_pose, pose, "left", rgba.size))

        # Punch the original hand out, put the weapon at the chosen depth, then
        # restore the hand cutout as the topmost layer. This creates a true
        # prop-between-palm-and-fingers composition instead of a global z-order toggle.
        actor_without_hand = _punch_hand_hole(rgba, current_hand_layers)
        if prop_over_character:
            composite = Image.alpha_composite(actor_without_hand, layer)
        else:
            composite = Image.alpha_composite(layer, actor_without_hand)
        hand_foreground = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
        for hand_layer in current_hand_layers:
            hand_foreground = Image.alpha_composite(hand_foreground, hand_layer)
        composite = Image.alpha_composite(composite, hand_foreground)
        layers.append(layer)
        hand_foreground_frames.append(hand_foreground)
        composites.append(composite)

    report = {
        "handling": handling,
        "grip_primary_normalized": [float(grip[0]), float(grip[1])],
        "grip_secondary_normalized": [float(secondary_grip[0]), float(secondary_grip[1])],
        "scale": float(scale),
        "angle_offset_degrees": float(angle_offset),
        "opacity": float(opacity),
        "prop_over_character": bool(prop_over_character),
        "foreground_hand_layers": {
            "right": right_hand_layer is not None and handling in ("Right hand", "Two-handed grip", "Draw from holster", "Holster to back"),
            "left": left_hand_layer is not None and handling in ("Left hand", "Two-handed grip", "Offhand / shield"),
        },
        "frame_count": len(actor_frames),
        "method": "Prop transform + hand-mask cutout + elbow/wrist similarity-warped foreground hand layer",
    }
    return composites, layers, hand_foreground_frames, report
