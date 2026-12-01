"""Pose-guided 2D sprite rigging with editable anatomy-specific skeletons.

This is deterministic 2D mesh deformation, not hidden-geometry reconstruction.
The operator should adjust the default normalized joint locations to the asset.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from typing import Any
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

RIG_PROFILES = [
    "Humanoid", "Quadruped", "Six-legged insect", "Serpent", "Fish",
    "Bird", "Plant / grass", "Hinged prop",
]


def _node(name: str, parent: str | None, x: float, y: float, role: str = "joint") -> dict[str, Any]:
    return {"name": name, "parent": parent, "x": float(x), "y": float(y), "role": role}


def default_rig(profile: str = "Humanoid") -> dict[str, Any]:
    """Return a side-view starter rig in normalized image coordinates."""
    if profile == "Humanoid":
        nodes = [
            _node("pelvis", None, .50, .56, "root"), _node("spine", "pelvis", .50, .43, "torso"),
            _node("chest", "spine", .50, .34, "torso"), _node("neck", "chest", .50, .27),
            _node("head", "neck", .50, .19, "head"),
            _node("left_shoulder", "chest", .43, .36, "shoulder"), _node("left_elbow", "left_shoulder", .39, .47, "elbow"),
            _node("left_wrist", "left_elbow", .37, .56, "hand"),
            _node("right_shoulder", "chest", .57, .36, "shoulder"), _node("right_elbow", "right_shoulder", .62, .46, "elbow"),
            _node("right_wrist", "right_elbow", .64, .55, "hand"),
            _node("left_hip", "pelvis", .44, .59, "hip"), _node("left_knee", "left_hip", .42, .75, "knee"),
            _node("left_ankle", "left_knee", .40, .91, "foot"), _node("left_toe", "left_ankle", .45, .93, "foot_tip"),
            _node("right_hip", "pelvis", .56, .59, "hip"), _node("right_knee", "right_hip", .58, .75, "knee"),
            _node("right_ankle", "right_knee", .60, .91, "foot"), _node("right_toe", "right_ankle", .65, .93, "foot_tip"),
        ]
    elif profile == "Quadruped":
        nodes = [
            _node("torso", None, .50, .50, "root"), _node("neck", "torso", .68, .43), _node("head", "neck", .80, .38, "head"),
            _node("tail_1", "torso", .34, .46, "tail"), _node("tail_2", "tail_1", .20, .42, "tail"),
            _node("front_left_hip", "torso", .66, .54, "leg_front"), _node("front_left_knee", "front_left_hip", .70, .70, "knee"), _node("front_left_foot", "front_left_knee", .73, .88, "foot"),
            _node("front_right_hip", "torso", .62, .53, "leg_front"), _node("front_right_knee", "front_right_hip", .65, .69, "knee"), _node("front_right_foot", "front_right_knee", .68, .88, "foot"),
            _node("rear_left_hip", "torso", .36, .53, "leg_rear"), _node("rear_left_knee", "rear_left_hip", .31, .69, "knee"), _node("rear_left_foot", "rear_left_knee", .28, .88, "foot"),
            _node("rear_right_hip", "torso", .40, .54, "leg_rear"), _node("rear_right_knee", "rear_right_hip", .36, .70, "knee"), _node("rear_right_foot", "rear_right_knee", .33, .88, "foot"),
        ]
    elif profile == "Six-legged insect":
        nodes = [_node("thorax", None, .50, .52, "root"), _node("head", "thorax", .68, .47, "head"),
                 _node("antenna_l", "head", .75, .37, "antenna"), _node("antenna_r", "head", .72, .39, "antenna")]
        for side, sign in (("left", -1), ("right", 1)):
            for idx, x0 in enumerate((.39, .50, .61), 1):
                hip = f"{side}_leg{idx}_hip"; knee = f"{side}_leg{idx}_knee"; foot = f"{side}_leg{idx}_foot"
                nodes.extend([_node(hip, "thorax", x0, .55, f"leg_{idx}"),
                              _node(knee, hip, x0 + sign * .10, .69, "knee"),
                              _node(foot, knee, x0 + sign * .19, .84, "foot")])
    elif profile == "Serpent":
        nodes = [_node("body_0", None, .76, .54, "root")]
        for i in range(1, 8):
            nodes.append(_node(f"body_{i}", f"body_{i-1}", .76 - i * .075, .54, "spine"))
        nodes.append(_node("head", "body_7", .13, .52, "head"))
    elif profile == "Fish":
        nodes = [_node("body", None, .50, .52, "root"), _node("head", "body", .72, .48, "head"),
                 _node("tail_1", "body", .32, .53, "tail"), _node("tail_2", "tail_1", .18, .51, "tail"),
                 _node("tail_fin", "tail_2", .08, .49, "fin"), _node("top_fin", "body", .49, .38, "fin"),
                 _node("bottom_fin", "body", .48, .66, "fin")]
    elif profile == "Bird":
        nodes = [_node("body", None, .50, .53, "root"), _node("neck", "body", .64, .45), _node("head", "neck", .74, .38, "head"),
                 _node("left_wing", "body", .43, .43, "wing"), _node("left_wing_tip", "left_wing", .31, .30, "wing_tip"),
                 _node("right_wing", "body", .56, .43, "wing"), _node("right_wing_tip", "right_wing", .69, .30, "wing_tip"),
                 _node("tail", "body", .35, .58, "tail"), _node("left_leg", "body", .46, .64, "leg"), _node("left_foot", "left_leg", .44, .86, "foot"),
                 _node("right_leg", "body", .55, .64, "leg"), _node("right_foot", "right_leg", .57, .86, "foot")]
    elif profile == "Plant / grass":
        nodes = [_node("root", None, .50, .94, "root"), _node("stem_1", "root", .50, .72, "stem"),
                 _node("stem_2", "stem_1", .51, .48, "stem"), _node("stem_3", "stem_2", .52, .24, "stem"),
                 _node("blade_left", "stem_2", .35, .35, "leaf"), _node("blade_left_tip", "blade_left", .20, .15, "leaf_tip"),
                 _node("blade_right", "stem_2", .65, .36, "leaf"), _node("blade_right_tip", "blade_right", .83, .14, "leaf_tip"),
                 _node("top_leaf", "stem_3", .60, .08, "leaf_tip")]
    elif profile == "Hinged prop":
        nodes = [_node("base", None, .50, .75, "root"), _node("hinge", "base", .50, .50, "hinge"),
                 _node("lid_tip", "hinge", .85, .43, "lid")]
    else:
        raise ValueError(f"Unknown rig profile: {profile}")
    return {"profile": profile, "root": nodes[0]["name"], "nodes": nodes}


def validate_rig(rig: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(rig, dict) or not isinstance(rig.get("nodes"), list) or not rig["nodes"]:
        raise ValueError("Rig JSON must contain a non-empty 'nodes' list.")
    names = set()
    for node in rig["nodes"]:
        if not isinstance(node, dict) or not node.get("name"):
            raise ValueError("Every rig node needs a name.")
        name = str(node["name"])
        if name in names:
            raise ValueError(f"Duplicate rig joint name: {name}")
        names.add(name)
        for axis in ("x", "y"):
            value = float(node.get(axis, -1))
            if not 0 <= value <= 1:
                raise ValueError(f"Rig joint {name}: {axis} must be normalized from 0 to 1.")
    root = rig.get("root", rig["nodes"][0]["name"])
    if root not in names:
        raise ValueError("Rig root must name one of the nodes.")
    for node in rig["nodes"]:
        parent = node.get("parent")
        if parent is not None and parent not in names:
            raise ValueError(f"Rig joint {node['name']} references missing parent {parent}.")
    # Verify a single connected tree and reject cycles.
    by_name = {node["name"]: node for node in rig["nodes"]}
    visited: set[str] = set()
    def visit(name: str, active: set[str]) -> None:
        if name in active:
            raise ValueError("Rig hierarchy contains a cycle.")
        if name in visited:
            return
        active.add(name); visited.add(name)
        for child in rig["nodes"]:
            if child.get("parent") == name:
                visit(child["name"], active)
        active.remove(name)
    visit(root, set())
    if visited != names:
        raise ValueError("All rig joints must be connected to the selected root.")
    clean = {**rig, "root": root}
    return clean



def fit_rig_coordinates_to_canvas(
    rig: dict[str, Any], source_size: tuple[int, int], canvas_size: tuple[int, int]
) -> dict[str, Any]:
    """Transform normalized source-image joints through the same contain-fit as fit_canvas.

    Auto-rig and the GTK editor store normalized coordinates in the uploaded image.
    The animation pipeline letterboxes that image into its output canvas; joints must
    receive the identical scale and offset or the skeleton no longer overlays the
    pixels (notably on portrait images placed in a taller output canvas).
    """
    clean = deepcopy(validate_rig(rig))
    if clean.get("coordinate_space") == "normalized-output-canvas":
        return clean
    source_w, source_h = (int(source_size[0]), int(source_size[1]))
    canvas_w, canvas_h = (int(canvas_size[0]), int(canvas_size[1]))
    if min(source_w, source_h, canvas_w, canvas_h) <= 0:
        raise ValueError("Source and canvas dimensions must be positive.")

    # PIL.Image.thumbnail only shrinks; reproduce its contain geometry using
    # rounded target dimensions so normalized control points match the raster.
    scale = min(1.0, canvas_w / source_w, canvas_h / source_h)
    fitted_w = max(1, min(canvas_w, int(round(source_w * scale))))
    fitted_h = max(1, min(canvas_h, int(round(source_h * scale))))
    offset_x = (canvas_w - fitted_w) // 2
    offset_y = (canvas_h - fitted_h) // 2

    for node in clean["nodes"]:
        node["x"] = float((float(node["x"]) * fitted_w + offset_x) / canvas_w)
        node["y"] = float((float(node["y"]) * fitted_h + offset_y) / canvas_h)

    auto = clean.get("auto_rig")
    if isinstance(auto, dict):
        bounds = auto.get("subject_bounds")
        if isinstance(bounds, (list, tuple)) and len(bounds) == 4:
            x0, y0, x1, y1 = (float(v) for v in bounds)
            auto["subject_bounds_source"] = list(bounds)
            auto["subject_bounds"] = [
                (x0 * fitted_w + offset_x) / canvas_w,
                (y0 * fitted_h + offset_y) / canvas_h,
                (x1 * fitted_w + offset_x) / canvas_w,
                (y1 * fitted_h + offset_y) / canvas_h,
            ]
        for key in ("body_axis_x", "head_axis_x"):
            if key in auto:
                auto[key] = float((float(auto[key]) * fitted_w + offset_x) / canvas_w)
        if isinstance(auto.get("leg_anchors_x"), (list, tuple)):
            auto["leg_anchors_x"] = [
                float((float(value) * fitted_w + offset_x) / canvas_w) for value in auto["leg_anchors_x"]
            ]
        auto["coordinate_space"] = "normalized output-canvas coordinates"

    clean["coordinate_space"] = "normalized-output-canvas"
    clean["canvas_fit_transform"] = {
        "source_size": [source_w, source_h],
        "canvas_size": [canvas_w, canvas_h],
        "fitted_size": [fitted_w, fitted_h],
        "offset": [offset_x, offset_y],
        "scale": scale,
        "method": "PIL thumbnail contain-fit (no crop)",
    }
    return validate_rig(clean)


def _solve_two_bone_knee(
    hip: tuple[float, float], ankle: tuple[float, float],
    upper_length: float, lower_length: float, reference_knee: tuple[float, float],
) -> tuple[float, float]:
    """Place a 2D knee while preserving the source upper/lower leg lengths."""
    hx, hy = hip
    ax, ay = ankle
    dx, dy = ax - hx, ay - hy
    distance = max(1e-6, math.hypot(dx, dy))
    l1 = max(1e-6, float(upper_length))
    l2 = max(1e-6, float(lower_length))
    min_d = abs(l1 - l2) + 1e-6
    max_d = max(min_d, l1 + l2 - 1e-6)
    target_d = min(max(distance, min_d), max_d)
    ux, uy = dx / distance, dy / distance
    # If the requested pose is out of reach, move the target ankle only for the
    # IK calculation; the visible foot anchor remains exactly where it was pinned.
    along = (l1 * l1 - l2 * l2 + target_d * target_d) / (2.0 * target_d)
    height_sq = max(0.0, l1 * l1 - along * along)
    height = math.sqrt(height_sq)
    px, py = -uy, ux
    rx, ry = reference_knee[0] - hx, reference_knee[1] - hy
    side = 1.0 if rx * px + ry * py >= 0 else -1.0
    return (hx + ux * along + side * px * height, hy + uy * along + side * py * height)


def _foot_contact_weight(phase: float, side: str) -> float:
    """Smooth alternating stance weight for in-place humanoid walk/run cycles."""
    swing = math.sin(phase + (0.65 if side == "left" else math.pi + 0.65))
    # A short blend around contact transitions avoids snapping the foot to ground.
    return float(np.clip((-swing + 0.16) / 0.32, 0.0, 1.0))


def _apply_humanoid_foot_contacts(
    current: dict[str, tuple[float, float]],
    base: dict[str, tuple[float, float]],
    action: str,
    phase: float,
) -> dict[str, tuple[float, float]]:
    """Pin idle feet and constrain the stance foot during walk/run in-place cycles."""
    text = (action or "").lower()
    is_idle = "idle" in text
    is_gait = any(token in text for token in ("walk", "run", "sprint", "fast locomotion", "sneak", "strafe"))
    if not (is_idle or is_gait):
        return current

    out = dict(current)
    for side in ("left", "right"):
        hip_name = f"{side}_hip"
        knee_name = f"{side}_knee"
        ankle_name = f"{side}_ankle"
        toe_name = f"{side}_toe"
        if not all(name in out and name in base for name in (hip_name, knee_name, ankle_name, toe_name)):
            continue
        weight = 1.0 if is_idle else _foot_contact_weight(phase, side)
        if weight <= 0.0:
            continue
        base_ankle = base[ankle_name]
        base_toe = base[toe_name]
        current_ankle = out[ankle_name]
        target_ankle = (
            current_ankle[0] * (1.0 - weight) + base_ankle[0] * weight,
            current_ankle[1] * (1.0 - weight) + base_ankle[1] * weight,
        )
        current_toe = out[toe_name]
        target_toe = (
            current_toe[0] * (1.0 - weight) + base_toe[0] * weight,
            current_toe[1] * (1.0 - weight) + base_toe[1] * weight,
        )
        base_hip = base[hip_name]
        base_knee = base[knee_name]
        upper_len = math.dist(base_hip, base_knee)
        lower_len = math.dist(base_knee, base_ankle)
        solved_knee = _solve_two_bone_knee(
            out[hip_name], target_ankle, upper_len, lower_len, base_knee
        )
        candidate_knee = out[knee_name]
        out[knee_name] = (
            candidate_knee[0] * (1.0 - weight) + solved_knee[0] * weight,
            candidate_knee[1] * (1.0 - weight) + solved_knee[1] * weight,
        )
        out[ankle_name] = target_ankle
        out[toe_name] = target_toe
    return out

def parse_rig_json(text: str, profile: str) -> dict[str, Any]:
    if not (text or "").strip():
        return validate_rig(default_rig(profile))
    try:
        rig = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Rig JSON error at line {exc.lineno}: {exc.msg}") from exc
    return validate_rig(rig)


def _motion_angles(profile: str, nodes: list[dict[str, Any]], phase: float, action: str,
                   amplitude: float, secondary: float, progress: float = 0.0) -> tuple[dict[str, float], tuple[float, float]]:
    """Generate local joint rotations (degrees) and normalized root translation.

    Presets are deterministic and frame-indexed. Transition presets use ``progress``
    so they remain one-shots even when the UI's global timing control is set to Loop.
    """
    angles: dict[str, float] = {}
    offset_x = 0.0
    offset_y = 0.0
    action_l = action.lower()
    t = float(np.clip(progress, 0.0, 1.0))
    pulse = math.sin(math.pi * t)
    smooth = t * t * (3.0 - 2.0 * t)
    s = math.sin(phase)
    c = math.cos(phase)
    is_fast = "run" in action_l or "fast" in action_l or "sprint" in action_l
    is_walk = "walk" in action_l or "crawl" in action_l or "sneak" in action_l or "strafe" in action_l
    is_jump = "jump" in action_l or "hop" in action_l or "flip" in action_l or "vault" in action_l or "hurdle" in action_l
    is_attack = any(word in action_l for word in ("attack", "strike", "slash", "thrust", "stab", "chop", "bash", "throw"))
    is_idle = "idle" in action_l
    is_duck = "duck" in action_l or "crouch" in action_l or "sneak" in action_l or "prone" in action_l
    duck_factor = (0.55 + 0.08 * math.sin(phase)) if "sneak" in action_l else 1.0 if "prone" in action_l else pulse
    is_turn = action_l.startswith("turn:") or action_l.startswith("turn ")
    is_mounted = "mounted" in action_l or "riding" in action_l or "gallop" in action_l
    gait_amp = 0.0 if is_idle else amplitude * (1.0 if is_fast else 0.62 if is_walk else 0.8)

    for node in nodes:
        name = node["name"].lower()
        role = str(node.get("role", "joint")).lower()
        value = 0.0
        if profile == "Humanoid":
            if "left_hip" in name: value = gait_amp * 34 * s
            elif "right_hip" in name: value = -gait_amp * 34 * s
            elif "left_knee" in name: value = 26 * gait_amp * max(0.0, math.sin(phase + .65))
            elif "right_knee" in name: value = 26 * gait_amp * max(0.0, math.sin(phase + math.pi + .65))
            elif "left_shoulder" in name: value = -gait_amp * 24 * s
            elif "right_shoulder" in name: value = gait_amp * 24 * s
            elif "elbow" in name: value = 9 * gait_amp * (1 + c)
            elif role == "torso": value = 2.5 * secondary * s
        elif profile == "Quadruped":
            if "front_left_hip" in name: value = gait_amp * 27 * s
            elif "front_right_hip" in name: value = -gait_amp * 27 * s
            elif "rear_left_hip" in name: value = -gait_amp * 27 * s
            elif "rear_right_hip" in name: value = gait_amp * 27 * s
            elif "knee" in name: value = 18 * gait_amp * max(0.0, math.sin(phase + (0 if "left" in name else math.pi)))
            elif role == "tail": value = secondary * 14 * math.sin(phase + .65)
            elif role == "head": value = 3 * math.sin(phase * 2)
        elif profile == "Six-legged insect":
            if "_hip" in name:
                leg_index = int(name.split("leg")[1].split("_")[0])
                side_phase = 0 if "left" in name else math.pi
                tripod = 0 if leg_index in (1, 3) else math.pi
                value = gait_amp * 28 * math.sin(phase + side_phase + tripod)
            elif "_knee" in name:
                leg_index = int(name.split("leg")[1].split("_")[0])
                value = 20 * gait_amp * max(0, math.sin(phase + (leg_index % 2) * math.pi))
            elif role == "antenna": value = secondary * 20 * math.sin(phase * 2 + (0 if "l" in name else 1))
        elif profile == "Serpent":
            if role == "spine":
                idx = int(name.split("_")[1]) if "_" in name else 1
                value = amplitude * 16 * math.sin(phase + idx * .62)
        elif profile == "Fish":
            if role == "tail": value = amplitude * 30 * math.sin(phase + (1 if "1" in name else 2.2))
            elif role == "fin": value = secondary * 12 * math.sin(phase * 2)
        elif profile == "Bird":
            if role == "wing": value = amplitude * (40 if is_fast else 25) * math.sin(phase * (2 if is_fast else 1))
            elif role == "wing_tip": value = secondary * 20 * math.sin(phase * 2 + .5)
            elif role == "tail": value = secondary * 12 * s
            elif role == "leg": value = 7 * math.sin(phase)
        elif profile == "Plant / grass":
            if role == "stem": value = amplitude * 13 * math.sin(phase + .35)
            elif role in ("leaf", "leaf_tip"): value = amplitude * (20 if role == "leaf_tip" else 13) * math.sin(phase + .8 + (0.3 if "left" in name else 0))
        elif profile == "Hinged prop":
            if role == "hinge":
                if is_attack or "open" in action_l: value = 42 * amplitude * (0.5 - 0.5 * math.cos(phase))
                else: value = 10 * secondary * s

        # Shared action overrides for humanoid rigs. These are joint-local rotations.
        if profile == "Humanoid":
            if is_mounted:
                # Riding posture: hips remain seated, knees clamp to the mount,
                # elbows stay bent around reins, and hands stay near the chest.
                bounce = math.sin(phase * 2.0)
                if "left_hip" in name or "right_hip" in name:
                    value = (24 if "left" in name else -24) + 4 * secondary * bounce
                elif "left_knee" in name or "right_knee" in name:
                    value = 52 + 7 * secondary * math.sin(phase * 2.0 + (0 if "left" in name else math.pi))
                elif "left_shoulder" in name:
                    value = -36 if "attack" not in action_l and "ranged" not in action_l else -10
                elif "right_shoulder" in name:
                    value = 38 if "attack" not in action_l and "ranged" not in action_l else 72 * (0.5 + 0.5 * math.sin(math.pi * t))
                elif "elbow" in name:
                    value = -48 if "left" in name else -38
                elif role == "torso":
                    value = -5 + 5 * secondary * bounce
                if "mounted melee" in action_l and "right_shoulder" in name:
                    value += 85 * math.sin(math.pi * max(0.0, min(1.0, (t - .12) / .68)))
                if "mounted ranged" in action_l and "right_elbow" in name:
                    value -= 22
                if "mounted steer" in action_l and ("shoulder" in name or "hip" in name):
                    value += (1 if "right" in name else -1) * 12 * math.sin(phase)
            if is_duck:
                if "left_hip" in name or "right_hip" in name: value += 28 * amplitude * duck_factor
                if "left_knee" in name or "right_knee" in name: value += 48 * amplitude * duck_factor
                if "spine" in name or "chest" in name: value -= 8 * amplitude * duck_factor
                if "head" in name: value += 5 * secondary * duck_factor
            if "slide" in action_l:
                if "left_hip" in name: value += 18 * pulse
                if "right_hip" in name: value -= 38 * pulse
                if "left_knee" in name or "right_knee" in name: value += 34 * pulse
                if "spine" in name: value -= 18 * pulse
                if "shoulder" in name: value += 15 * pulse
            if "roll" in action_l or "tumble" in action_l:
                if name == "pelvis": value += 360 * t
                if "knee" in name or "elbow" in name: value += 55 * pulse
                if "shoulder" in name: value += 20 * pulse
            if "dodge" in action_l:
                direction = -1 if "left" in action_l else 1 if "right" in action_l else 0
                if "shoulder" in name: value += direction * 24 * pulse
                if "hip" in name: value -= direction * 20 * pulse
                if "knee" in name: value += 24 * pulse
                if "spine" in name: value -= direction * 22 * pulse
            if "vault" in action_l:
                # Hand-assisted vault: arms reach and plant, knees tuck, then extend.
                reach = math.sin(math.pi * min(1.0, max(0.0, (t - .08) / .58)))
                if "shoulder" in name: value += (70 if "right" in name else -70) * reach
                if "elbow" in name: value -= 45 * reach
                if "hip" in name: value -= 35 * pulse
                if "knee" in name: value += 65 * pulse
            elif "hurdle" in action_l or "jump" in action_l or "hop" in action_l or "flip" in action_l:
                if "shoulder" in name: value -= 22 * pulse
                if "knee" in name: value += 48 * pulse
                if "hip" in name: value -= 20 * pulse
                if "flip" in action_l and name == "pelvis": value += (360 if "back" in action_l else -360) * t
            if "climb" in action_l or "mantle" in action_l or "wall run" in action_l:
                if "shoulder" in name: value += (55 if "right" in name else -55) * math.sin(phase)
                if "elbow" in name: value -= 30 * max(0.0, math.sin(phase + .5))
                if "hip" in name: value += 22 * math.sin(phase + math.pi)
                if "knee" in name: value += 38 * max(0.0, math.sin(phase + .8))
            if "prone" in action_l:
                if "shoulder" in name: value += 45 * math.sin(phase)
                if "elbow" in name: value -= 30 * max(0.0, math.sin(phase))
                if "hip" in name or "knee" in name: value += 18 * math.sin(phase + math.pi)
            if "land" in action_l or "recover" in action_l:
                if "hip" in name: value += 25 * pulse
                if "knee" in name: value += 65 * pulse
                if "spine" in name: value -= 12 * pulse
            if "weapon slash" in action_l or "attack" in action_l or "strike" in action_l:
                swing = math.sin(math.pi * min(1.0, max(0.0, (t - .18) / .62)))
                if "right_shoulder" in name: value += 90 * swing
                if "right_elbow" in name: value -= 38 * swing
                if "spine" in name: value += 18 * swing
            if "overhead" in action_l:
                if "shoulder" in name: value += 115 * (1 - smooth) - 35 * smooth
                if "elbow" in name: value -= 35 * pulse
                if "spine" in name: value -= 12 * pulse
            if "thrust" in action_l or "stab" in action_l:
                if "right_shoulder" in name: value += 70 * smooth
                if "right_elbow" in name: value -= 20 * smooth
                if "spine" in name: value += 14 * smooth
            if "aim" in action_l or "fire" in action_l:
                if "right_shoulder" in name: value += 60
                if "right_elbow" in name: value -= 25
                if "right_wrist" in name: value += 4 * math.sin(phase * 4)
                if "spine" in name: value -= 5
            if "block" in action_l or "shield" in action_l:
                if "left_shoulder" in name: value -= 75
                if "left_elbow" in name: value -= 35
                if "spine" in name: value -= 10 * pulse
            if "tool swing" in action_l or "chop" in action_l:
                if "right_shoulder" in name: value += 95 * (1 - smooth)
                if "right_elbow" in name: value -= 30 * pulse
            if "pick up" in action_l or "interact" in action_l:
                if "hip" in name: value += 28 * pulse
                if "knee" in name: value += 45 * pulse
                if "right_shoulder" in name: value += 65 * smooth
                if "right_elbow" in name: value -= 35 * pulse
            if "throw" in action_l:
                if "right_shoulder" in name: value += 115 * smooth
                if "right_elbow" in name: value -= 20 * pulse
                if "spine" in name: value += 24 * pulse
            if "draw weapon" in action_l or "holster weapon" in action_l:
                sign = -1 if "draw" in action_l else 1
                if "right_shoulder" in name: value += sign * 65 * pulse
                if "right_elbow" in name: value -= 28 * pulse
            if "weapon-ready" in action_l or "weapon ready" in action_l:
                if "right_shoulder" in name: value += 48
                if "right_elbow" in name: value -= 24
            if "walk with weapon" in action_l or "run with weapon" in action_l:
                if "right_shoulder" in name: value += 42 - 8 * s
                if "right_elbow" in name: value -= 24
            if "reload" in action_l:
                if "right_shoulder" in name: value += 42
                if "left_shoulder" in name: value += 38
                if "right_elbow" in name or "left_elbow" in name: value -= 48
            if "weapon swap" in action_l:
                if "right_shoulder" in name: value += 65 * pulse
                if "left_shoulder" in name: value -= 55 * pulse
                if "elbow" in name: value -= 28 * pulse
            if "parry" in action_l or "counter" in action_l:
                if "right_shoulder" in name: value += 72 * pulse
                if "left_shoulder" in name: value -= 45 * pulse
                if "elbow" in name: value -= 25 * pulse
            if "carry / hold object" in action_l:
                if "left_shoulder" in name: value += 35
                if "right_shoulder" in name: value -= 35
                if "left_elbow" in name or "right_elbow" in name: value -= 35
            if "get up" in action_l:
                if "shoulder" in name: value += 45 * pulse
                if "elbow" in name: value -= 38 * pulse
                if "hip" in name: value += 35 * pulse
                if "knee" in name: value += 48 * pulse
            if "turn:" in action_l or action_l.startswith("turn "):
                if "head" in name: value += 18 * math.sin(math.pi * t)
                if "shoulder" in name: value += (1 if "right" in name else -1) * 12 * math.sin(math.pi * t)
                if "hip" in name: value += (1 if "right" in name else -1) * 8 * math.sin(math.pi * t)

        if is_attack and profile not in ("Plant / grass", "Hinged prop", "Humanoid"):
            if "front_left_hip" in name or role in ("head", "wing"):
                value += 30 * amplitude * max(0.0, math.sin(phase))

        if is_jump:
            offset_y += -0.085 * max(0.0, pulse)
            value *= 0.72

        angles[node["name"]] = value

    # Root translation, in normalized canvas units.
    if profile in ("Humanoid", "Quadruped", "Six-legged insect", "Bird") and (is_fast or is_walk):
        offset_y += -0.018 * (1 - math.cos(phase * 2)) * amplitude
    if is_idle:
        offset_y += -0.004 * (1 - math.cos(phase))
    if is_mounted and profile == "Humanoid":
        offset_y += -0.012 * math.sin(phase * 2.0) * amplitude
    if "duck" in action_l or "crouch" in action_l:
        offset_y += .045 * amplitude * pulse
    elif "sneak" in action_l:
        offset_y += .035 * amplitude
    if "slide" in action_l:
        offset_y += .055 * pulse
        offset_x += (-.16 if "left" in action_l or "slide" in action_l else .16) * t
    if "dodge left" in action_l:
        offset_x -= .14 * pulse
    elif "dodge right" in action_l:
        offset_x += .14 * pulse
    elif "dodge backward" in action_l:
        offset_y += .025 * pulse
    if "vault" in action_l or "hurdle" in action_l or "jump" in action_l or "hop" in action_l or "flip" in action_l:
        offset_y -= .12 * pulse
    if "roll" in action_l or "tumble" in action_l:
        offset_y += .04 * amplitude * pulse
        offset_x += .10 * (t - .5)
    if "crawl" in action_l or "prone" in action_l:
        offset_y += .07 * amplitude
    if "land" in action_l or "recover" in action_l:
        offset_y += .035 * pulse
    if "get up" in action_l:
        offset_y += .07 * (1.0 - smooth)
    if "strafe left" in action_l:
        offset_x -= .08 * math.sin(math.pi * t)
    elif "strafe right" in action_l:
        offset_x += .08 * math.sin(math.pi * t)
    return angles, (offset_x, offset_y)



ONE_SHOT_ACTION_TOKENS = (
    "turn:", "turn ", "duck", "crouch", "slide", "roll", "tumble", "dodge", "vault",
    "hurdle", "climb", "mantle", "land", "recover", "draw weapon", "holster weapon",
    "slash", "overhead", "thrust", "stab", "aim", "fire", "block", "shield", "tool swing",
    "chop", "pick up", "throw", "backflip", "front flip", "jump", "hop", "fall", "collapse", "wall run", "break",
    "360 spin", "reload", "weapon swap", "parry", "get up", "dodge roll", "sprint + slide",
    "mounted melee attack", "mounted ranged attack",
)


def is_one_shot_rig_action(action: str) -> bool:
    """Return whether a preset is a transition/action that should not be looped by default."""
    text = (action or "").lower()
    return any(token in text for token in ONE_SHOT_ACTION_TOKENS)

def _custom_pose_data(
    custom_pose_json: str | None, frame_index: int, frame_count: int
) -> tuple[dict[str, float] | None, tuple[float, float]]:
    """Interpolate custom joint angles and optional normalized root translation.

    Legacy files containing only ``angles`` remain compatible. New motion-capture
    files can add ``root_offset: [x, y]`` to keyframes for tracked body travel.
    """
    if not (custom_pose_json or "").strip():
        return None, (0.0, 0.0)
    try:
        data = json.loads(custom_pose_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Custom pose JSON error at line {exc.lineno}: {exc.msg}") from exc
    keys = data.get("keyframes") if isinstance(data, dict) else None
    if not isinstance(keys, list) or not keys:
        raise ValueError("Custom pose JSON needs a non-empty 'keyframes' list.")
    if any(not isinstance(key, dict) for key in keys):
        raise ValueError("Every custom pose keyframe must be an object.")
    keys = sorted(keys, key=lambda k: int(k.get("frame", 0)))
    before = max((k for k in keys if int(k.get("frame", 0)) <= frame_index), default=keys[0], key=lambda k: int(k.get("frame", 0)))
    after = min((k for k in keys if int(k.get("frame", 0)) >= frame_index), default=keys[-1], key=lambda k: int(k.get("frame", 0)))
    a, b = int(before.get("frame", 0)), int(after.get("frame", frame_count - 1))
    t = 0.0 if b == a else float(np.clip((frame_index - a) / (b - a), 0.0, 1.0))
    left = before.get("angles", {}); right = after.get("angles", {})
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("Custom pose keyframe 'angles' must be an object.")
    names = set(left) | set(right)
    angles = {name: (1 - t) * float(left.get(name, 0)) + t * float(right.get(name, 0)) for name in names}
    offset_a = before.get("root_offset", (0.0, 0.0))
    offset_b = after.get("root_offset", (0.0, 0.0))
    if not isinstance(offset_a, (list, tuple)) or len(offset_a) != 2 or not isinstance(offset_b, (list, tuple)) or len(offset_b) != 2:
        raise ValueError("Custom pose root_offset must be [x, y] normalized values.")
    offset = tuple(float((1 - t) * float(offset_a[i]) + t * float(offset_b[i])) for i in range(2))
    if any(not math.isfinite(value) or abs(value) > 1.0 for value in offset):
        raise ValueError("Custom pose root_offset values must be finite and within -1 to 1.")
    if any(not math.isfinite(value) for value in angles.values()):
        raise ValueError("Custom pose angles must contain finite numeric values.")
    return angles, offset


def _custom_angles(custom_pose_json: str | None, frame_index: int, frame_count: int) -> dict[str, float] | None:
    """Backward-compatible helper returning only the interpolated joint angles."""
    angles, _root_offset = _custom_pose_data(custom_pose_json, frame_index, frame_count)
    return angles


def generate_pose_sequence(rig: dict[str, Any], action: str, frame_count: int, *, amplitude: float = 1.0,
                           secondary_motion: float = 0.65, loop: bool = True,
                           custom_pose_json: str | None = None) -> list[dict[str, tuple[float, float]]]:
    rig = validate_rig(rig)
    profile = rig.get("profile", "Humanoid")
    nodes = rig["nodes"]
    children: dict[str, list[dict[str, Any]]] = {n["name"]: [] for n in nodes}
    by_name = {n["name"]: n for n in nodes}
    for n in nodes:
        if n.get("parent") is not None:
            children[n["parent"]].append(n)
    base = {n["name"]: (float(n["x"]), float(n["y"])) for n in nodes}
    root = rig["root"]
    frames = []
    action_l = action.lower()
    transition_action = any(token in action_l for token in (
        "turn:", "turn ", "duck", "crouch", "slide", "roll", "tumble", "dodge", "vault",
        "hurdle", "climb", "mantle", "wall run", "land", "recover", "draw weapon", "holster weapon", "break",
        "slash", "overhead", "thrust", "stab", "aim", "fire", "block", "shield", "tool swing",
        "chop", "pick up", "throw", "backflip", "front flip", "get up", "reload", "weapon swap", "parry", "dodge roll", "sprint + slide",
        "mounted melee attack", "mounted ranged attack",
    ))
    for frame_i in range(frame_count):
        phase = 2 * math.pi * frame_i / (frame_count if loop else max(1, frame_count - 1))
        progress = frame_i / max(1, frame_count - 1)
        # Transition/action presets use a stable start-to-end envelope, independent of loop mode.
        action_phase = 2 * math.pi * progress if transition_action else phase
        angles, root_offset = _motion_angles(
            profile, nodes, action_phase, action, float(amplitude), float(secondary_motion), progress
        )
        custom, custom_root_offset = _custom_pose_data(custom_pose_json, frame_i, frame_count)
        if custom is not None:
            angles.update(custom)
        root_offset = (root_offset[0] + custom_root_offset[0], root_offset[1] + custom_root_offset[1])
        current: dict[str, tuple[float, float]] = {
            root: (base[root][0] + root_offset[0], base[root][1] + root_offset[1])
        }
        def walk(parent_name: str, parent_world_angle: float) -> None:
            parent = by_name[parent_name]
            this_angle = parent_world_angle + math.radians(float(angles.get(parent_name, 0.0)))
            px, py = current[parent_name]
            bx, by = base[parent_name]
            for child in children[parent_name]:
                cx, cy = base[child["name"]]
                dx, dy = cx - bx, cy - by
                ca, sa = math.cos(this_angle), math.sin(this_angle)
                current[child["name"]] = (px + dx * ca - dy * sa, py + dx * sa + dy * ca)
                walk(child["name"], this_angle)
        walk(root, 0.0)
        if profile == "Humanoid" and custom is None:
            current = _apply_humanoid_foot_contacts(current, base, action, phase)
        frames.append(current)
    return frames



def turn_scale_for_action(action: str, progress: float) -> float | None:
    """Horizontal depth cue for rig-mode turns; negative scale represents passing the edge-on point."""
    text = (action or "").lower()
    if not (text.startswith("turn:") or text.startswith("turn ")):
        return None
    degrees = 360.0 if "360" in text else 90.0 if "(90)" in text or "90" in text else 180.0
    eased = float(np.clip(progress, 0.0, 1.0))
    eased = eased * eased * (3 - 2 * eased)
    scale = math.cos(math.radians(degrees) * eased)
    # Never collapse to a zero-width raster; a thin edge-on silhouette is more useful.
    if abs(scale) < 0.08:
        scale = 0.08 if scale >= 0 else -0.08
    return scale


def apply_turn_transform(image: Image.Image, scale_x: float) -> Image.Image:
    """Apply a 2.5D horizontal squash/flip for a rig-mode turn transition."""
    rgba = image.convert("RGBA")
    w, h = rgba.size
    cx = (w - 1) * 0.5
    matrix = np.array([[scale_x, 0.0, cx * (1.0 - scale_x)], [0.0, 1.0, 0.0]], dtype=np.float32)
    out = cv2.warpAffine(
        np.asarray(rgba), matrix, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    return Image.fromarray(out, "RGBA")


def transform_pose_for_turn(pose: dict[str, tuple[float, float]], scale_x: float) -> dict[str, tuple[float, float]]:
    """Move attachment/joint anchors with the same screen-space turn transform."""
    return {name: (0.5 + (float(x) - 0.5) * scale_x, float(y)) for name, (x, y) in pose.items()}

def draw_pose_guide(image_size: tuple[int, int], rig: dict[str, Any], poses: list[dict[str, tuple[float, float]]]) -> list[Image.Image]:
    w, h = image_size
    nodes = {n["name"]: n for n in rig["nodes"]}
    guides = []
    for pose in poses:
        guide = Image.new("RGB", (w, h), (18, 18, 24))
        draw = ImageDraw.Draw(guide)
        for node in rig["nodes"]:
            parent = node.get("parent")
            if parent is None: continue
            x1, y1 = pose[parent]; x2, y2 = pose[node["name"]]
            draw.line((int(x1*w), int(y1*h), int(x2*w), int(y2*h)), fill=(80, 220, 255), width=max(2, min(w, h)//160))
        for name, (x, y) in pose.items():
            r = max(3, min(w, h)//70)
            draw.ellipse((int(x*w-r), int(y*h-r), int(x*w+r), int(y*h+r)), fill=(255, 190, 45))
        guides.append(guide)
    return guides


def warp_sprite_to_pose(image: Image.Image, rig: dict[str, Any], base_pose: dict[str, tuple[float, float]],
                        target_pose: dict[str, tuple[float, float]], *, strength: float = 1.0) -> Image.Image:
    """Warp a sprite with inverse-distance control-point displacement.

    This is a lightweight 2D puppet deformation. It preserves the input artwork
    and does not synthesize unseen sides or separate occluded limbs.
    """
    rgba = image.convert("RGBA")
    w, h = rgba.size
    names = [n["name"] for n in rig["nodes"]]
    src = np.array([[base_pose[n][0] * w, base_pose[n][1] * h] for n in names], np.float32)
    dst = np.array([[target_pose[n][0] * w, target_pose[n][1] * h] for n in names], np.float32)
    # Add stationary edge anchors to prevent global drift and edge tearing.
    anchors = np.array([[0,0],[w/2,0],[w-1,0],[0,h/2],[w-1,h/2],[0,h-1],[w/2,h-1],[w-1,h-1]], np.float32)
    src = np.vstack([src, anchors]); dst = np.vstack([dst, anchors])
    displacement = (dst - src) * float(np.clip(strength, 0, 1.5))

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    accum_x = np.zeros((h, w), np.float32); accum_y = np.zeros((h, w), np.float32); total = np.zeros((h, w), np.float32)
    # Chunk rows to cap temporary memory use on Colab.
    sigma2 = max(16.0, (min(w, h) * 0.025) ** 2)
    for start in range(0, h, 48):
        end = min(h, start + 48)
        gx = grid_x[start:end, :, None]; gy = grid_y[start:end, :, None]
        dx = gx - dst[None, None, :, 0]; dy = gy - dst[None, None, :, 1]
        weights = 1.0 / (dx*dx + dy*dy + sigma2) ** 1.35
        weights_sum = np.sum(weights, axis=2) + 1e-8
        accum_x[start:end] = np.sum(weights * displacement[None, None, :, 0], axis=2) / weights_sum
        accum_y[start:end] = np.sum(weights * displacement[None, None, :, 1], axis=2) / weights_sum
    map_x = np.clip(grid_x - accum_x, 0, w - 1).astype(np.float32)
    map_y = np.clip(grid_y - accum_y, 0, h - 1).astype(np.float32)
    arr = np.asarray(rgba)
    warped = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
    return Image.fromarray(warped, "RGBA")


def generate_rigged_animation(image: Image.Image, rig: dict[str, Any], action: str, frame_count: int, *,
                              amplitude: float = 1.0, secondary_motion: float = 0.65, loop: bool = True,
                              custom_pose_json: str | None = None) -> tuple[list[Image.Image], list[Image.Image], list[dict[str, tuple[float, float]]]]:
    rig = validate_rig(rig)
    rgba = image.convert("RGBA")
    base = {n["name"]: (float(n["x"]), float(n["y"])) for n in rig["nodes"]}
    poses = generate_pose_sequence(rig, action, frame_count, amplitude=amplitude, secondary_motion=secondary_motion,
                                   loop=loop, custom_pose_json=custom_pose_json)
    frames = []
    transformed_poses = []
    for idx, pose in enumerate(poses):
        frame = warp_sprite_to_pose(rgba, rig, base, pose, strength=1.0)
        scale_x = turn_scale_for_action(action, idx / max(1, frame_count - 1))
        if scale_x is not None:
            frame = apply_turn_transform(frame, scale_x)
            pose = transform_pose_for_turn(pose, scale_x)
        frames.append(frame)
        transformed_poses.append(pose)
    guides = draw_pose_guide(rgba.size, rig, transformed_poses)
    return frames, guides, transformed_poses


def infer_rig_action(action: str, custom_prompt: str = "") -> str:
    """Map user-authored custom prose onto a simple procedural rig motion family.

    Use custom_pose_json for exact per-joint choreography when the prose is not
    expressible as one of these coarse motion families.
    """
    if action != "Custom":
        return action
    text = (custom_prompt or "").lower()
    if (("jump over" in text or "dodge over" in text or "vault" in text or "obstacle" in text)
            and ("hand" in text or "hands" in text or "plant" in text)):
        return "Run + vault over object (hand-assisted)"
    if "dodge roll" in text or "rolling dodge" in text:
        return "Dodge roll"
    if "carry" in text and "both hands" in text:
        return "Carry / hold object"
    mapping = [
        (("vault", "clear an obstacle", "hand plant", "parkour"), "Run + vault over object (hand-assisted)"),
        (("hurdle", "jump over"), "Run + hurdle jump"),
        (("dodge left", "evade left"), "Dodge left"),
        (("dodge right", "evade right"), "Dodge right"),
        (("dodge backward", "evade backward"), "Dodge backward"),
        (("dodge", "evade"), "Dodge backward"),
        (("duck", "crouch"), "Duck / crouch"),
        (("slide", "sliding"), "Slide"),
        (("roll", "tumble"), "Roll / tumble"),
        (("backflip", "back flip"), "Backflip"),
        (("frontflip", "front flip"), "Front flip"),
        (("front to back", "face to back"), "Turn: Front to Back (180)"),
        (("back to front", "back to face"), "Turn: Back to Front (180)"),
        (("turn right to left", "right to left"), "Turn: Right to Left (180)"),
        (("full 360", "turn 360", "360 spin"), "Turn: Full 360 spin"),
        (("front to left",), "Turn: Front to Left (90)"),
        (("front to right",), "Turn: Front to Right (90)"),
        (("right to back",), "Turn: Right to Back (90)"),
        (("back to left",), "Turn: Back to Left (90)"),
        (("right to front",), "Turn: Right to Front (90)"),
        (("back to right",), "Turn: Back to Right (90)"),
        (("left to back",), "Turn: Left to Back (90)"),
        (("turn", "rotate body", "face around"), "Turn: Left to Right (180)"),
        (("weapon ready", "ready stance with weapon"), "Weapon-ready idle"),
        (("walk with weapon", "walk holding weapon"), "Walk with weapon"),
        (("run with weapon", "run holding weapon"), "Run with weapon"),
        (("carry object", "hold object with both hands"), "Carry / hold object"),
        (("draw weapon", "draw sword", "unsheathe", "unsheath"), "Draw weapon"),
        (("holster", "sheathe", "sheath weapon"), "Holster weapon"),
        (("reload", "magazine"), "Reload ranged weapon"),
        (("weapon swap", "switch weapon"), "Weapon swap"),
        (("parry", "counterattack", "counter attack"), "Guard / parry counter"),
        (("get up", "stand up from ground", "recover from prone"), "Get up from ground"),
        (("dodge roll", "rolling dodge"), "Dodge roll"),
        (("sprint slide", "sprint then slide"), "Sprint + slide"),
        (("two handed", "overhead strike", "greatsword"), "Two-handed overhead strike"),
        (("slash", "sword swing", "swing weapon"), "One-handed weapon slash"),
        (("thrust", "stab", "spear"), "Weapon thrust / stab"),
        (("aim", "shoot", "fire weapon", "recoil"), "Aim / fire recoil"),
        (("block", "shield", "parry"), "Block / shield bash"),
        (("chop", "axe", "pickaxe", "tool swing"), "Tool swing / chop"),
        (("pick up", "pickup", "grab object", "interact"), "Pick up / interact"),
        (("throw", "toss", "release object"), "Throw / release"),
        (("climb", "mantle", "wall run"), "Climb / mantle"),
        (("prone", "belly crawl", "crawl low"), "Crawl / prone"),
        (("strafe left",), "Strafe left"),
        (("strafe right",), "Strafe right"),
        (("sneak", "stealth"), "Sneak / stealth walk"),
        (("jump", "hop", "leap"), "Jump / hop"),
        (("attack", "strike", "swipe", "bite", "punch"), "Attack / strike"),
        (("run", "sprint", "gallop", "scuttle fast", "flap", "wing beat", "wingbeat", "fly"), "Run / fast locomotion"),
        (("walk", "crawl", "scuttle", "slither", "swim"), "Walk / crawl"),
        (("idle", "breathe", "hover", "wait"), "Idle / subtle motion"),
        (("open", "close", "hinge"), "Open / close"),
        (("wind", "sway", "flutter", "gust"), "Wind sway / flutter"),
        (("spin", "rotate"), "Rotate / spin"),
    ]
    for words, preset in mapping:
        if any(word in text for word in words):
            return preset
    return "Idle / subtle motion"
