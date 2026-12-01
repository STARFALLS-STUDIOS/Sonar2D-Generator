"""Automatic part-layer extraction and 2D linear-blend skeletal skinning.

The decomposer uses a fitted skeleton plus the source alpha silhouette to create
editable per-bone cutout layers. Small joint underlaps are extrapolated with
OpenCV inpainting. A single flat image cannot reveal the true appearance of
fully hidden surfaces; the manifest records those limitations explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .rigs import validate_rig


@dataclass(frozen=True)
class BoneSpec:
    name: str
    parent: str
    child: str
    group: str
    z_order: int
    rest_parent: tuple[float, float]
    rest_child: tuple[float, float]


def _bone_group(parent: str, child: str, profile: str) -> tuple[str, int]:
    """Return an editable layer group and painter's order for a skeleton edge."""
    p, c = parent.lower(), child.lower()
    if profile == "Humanoid":
        if c == "head" or p in {"neck", "head"}:
            return "head", 50
        if any(token in c for token in ("left_shoulder", "left_elbow", "left_wrist")) or "left_" in p and any(t in p for t in ("shoulder", "elbow")):
            return "left_arm", 20
        if any(token in c for token in ("right_shoulder", "right_elbow", "right_wrist")) or "right_" in p and any(t in p for t in ("shoulder", "elbow")):
            return "right_arm", 60
        if any(token in c for token in ("left_hip", "left_knee", "left_ankle", "left_toe")) or p.startswith("left_") and any(t in p for t in ("hip", "knee", "ankle")):
            return "left_leg", 10
        if any(token in c for token in ("right_hip", "right_knee", "right_ankle", "right_toe")) or p.startswith("right_") and any(t in p for t in ("hip", "knee", "ankle")):
            return "right_leg", 40
        if c in {"spine", "chest", "neck"} or p in {"pelvis", "spine", "chest"}:
            return "torso", 30
        return "body_detail", 35
    if any(token in c for token in ("tail", "fin", "wing", "blade", "antenna")):
        return "appendage", 40
    if "foot" in c or "foot" in p:
        return "feet", 20
    if "leg" in c or "knee" in c or "hip" in c:
        return "limbs", 20
    if "head" in c:
        return "head", 50
    return "body", 30


def build_bone_specs(rig: dict[str, Any]) -> list[BoneSpec]:
    """Create one skinning edge per parent-child link in the rig tree."""
    clean = validate_rig(rig)
    nodes = {str(n["name"]): n for n in clean["nodes"]}
    specs: list[BoneSpec] = []
    profile = str(clean.get("profile", "Humanoid"))
    for node in clean["nodes"]:
        parent = node.get("parent")
        if parent is None:
            continue
        parent = str(parent)
        child = str(node["name"])
        group, z_order = _bone_group(parent, child, profile)
        pnode, cnode = nodes[parent], nodes[child]
        specs.append(BoneSpec(
            name=f"{parent}__{child}", parent=parent, child=child, group=group,
            z_order=z_order,
            rest_parent=(float(pnode["x"]), float(pnode["y"])),
            rest_child=(float(cnode["x"]), float(cnode["y"])),
        ))
    if not specs:
        raise ValueError("The rig has no parent-child bones to skin.")
    return specs


def _point_segment_distance_map(width: int, height: int, a: tuple[float, float], b: tuple[float, float]) -> np.ndarray:
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    length_sq = max(1e-6, vx * vx + vy * vy)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    t = np.clip(((xx - ax) * vx + (yy - ay) * vy) / length_sq, 0.0, 1.0)
    dx = xx - (ax + t * vx)
    dy = yy - (ay + t * vy)
    return np.sqrt(dx * dx + dy * dy, dtype=np.float32)


def _foreground_mask(rgba: Image.Image) -> np.ndarray:
    alpha = np.asarray(rgba.convert("RGBA").getchannel("A"), dtype=np.uint8)
    if np.any(alpha < 250):
        return alpha > 8
    # For opaque images, reuse the conservative silhouette estimator. This is a
    # proposal only; users can refine the mask before exporting production layers.
    from .rig_autofit import _foreground_mask as estimate_mask
    return estimate_mask(rgba)


def _bone_pixel_points(spec: BoneSpec, size: tuple[int, int]) -> tuple[tuple[float, float], tuple[float, float]]:
    w, h = size
    return (
        (spec.rest_parent[0] * max(1, w - 1), spec.rest_parent[1] * max(1, h - 1)),
        (spec.rest_child[0] * max(1, w - 1), spec.rest_child[1] * max(1, h - 1)),
    )


def compute_skin_weights(
    image_size: tuple[int, int], rig: dict[str, Any], *,
    foreground_mask: np.ndarray | None = None, max_influences: int = 4,
) -> tuple[list[BoneSpec], np.ndarray, np.ndarray, np.ndarray]:
    """Compute compact per-pixel bone indices and normalized linear-blend weights.

    Returns (bones, top_indices, top_weights, foreground_mask). Background pixels
    receive no deformation. Up to four nearest bones influence each visible pixel.
    """
    width, height = map(int, image_size)
    if width < 2 or height < 2:
        raise ValueError("Skinning requires an image at least 2x2 pixels.")
    if max_influences < 1 or max_influences > 8:
        raise ValueError("max_influences must be between 1 and 8.")
    bones = build_bone_specs(rig)
    if foreground_mask is None:
        fg = np.ones((height, width), dtype=bool)
    else:
        fg = np.asarray(foreground_mask, dtype=bool)
        if fg.shape != (height, width):
            raise ValueError("Foreground mask dimensions do not match the sprite.")
    best_distances: list[np.ndarray] = []
    for bone in bones:
        a, b = _bone_pixel_points(bone, (width, height))
        segment_len = max(1.0, math.dist(a, b))
        # A broad but bounded influence radius smooths transitions between bones.
        sigma = max(4.0, min(min(width, height) * 0.055, segment_len * 0.38))
        distance = _point_segment_distance_map(width, height, a, b)
        score = np.exp(-0.5 * np.square(distance / sigma), dtype=np.float32)
        best_distances.append(score)
    score_stack = np.stack(best_distances, axis=-1)
    # Restrict the blend to the strongest nearby edges to avoid distant limbs
    # exerting a visible influence across the entire cloak/body silhouette.
    k = min(int(max_influences), len(bones))
    candidate_idx = np.argpartition(score_stack, -k, axis=-1)[..., -k:]
    candidate_weights = np.take_along_axis(score_stack, candidate_idx, axis=-1)
    order = np.argsort(candidate_weights, axis=-1)[..., ::-1]
    indices = np.take_along_axis(candidate_idx, order, axis=-1).astype(np.uint8)
    weights = np.take_along_axis(candidate_weights, order, axis=-1).astype(np.float32)
    weights_sum = weights.sum(axis=-1, keepdims=True)
    weights = np.divide(weights, np.maximum(weights_sum, 1e-8), out=np.zeros_like(weights), where=weights_sum > 0)

    # Pixels too far from every edge still need a stable attachment; bind those
    # residual silhouette pixels to the pelvis/spine torso edge rather than letting
    # them remain stationary or blend weakly across the whole character.
    fallback_bone = next((i for i, b in enumerate(bones) if b.parent == "pelvis" and b.child == "spine"), None)
    if fallback_bone is None:
        fallback_bone = next((i for i, b in enumerate(bones) if b.group == "torso"), 0)
    weak = fg & (score_stack.max(axis=-1) < 1e-4)
    if np.any(weak):
        indices[weak, :] = np.uint8(fallback_bone)
        weights[weak, :] = 0.0
        weights[weak, 0] = 1.0

    # Ground-contact regions around ankle-to-toe bones are hard-pinned to the
    # foot bone. When the pose generator holds the ankle/toe anchors, the shoe
    # artwork follows those fixed transforms rather than averaging with the shin.
    foot_pin_radius = max(6.0, min(width, height) * 0.024)
    for bone_index, bone in enumerate(bones):
        if not (bone.child.endswith("_toe") or "foot" in bone.child.lower()):
            continue
        a, b = _bone_pixel_points(bone, (width, height))
        foot_region = fg & (_point_segment_distance_map(width, height, a, b) <= foot_pin_radius)
        if np.any(foot_region):
            indices[foot_region, :] = np.uint8(bone_index)
            weights[foot_region, :] = 0.0
            weights[foot_region, 0] = 1.0

    weights[~fg] = 0.0
    indices[~fg] = 0
    return bones, indices, weights, fg


def _affine_for_bone(
    source_parent: tuple[float, float], source_child: tuple[float, float],
    target_parent: tuple[float, float], target_child: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return forward and inverse 2D similarity transforms for a bone."""
    sx, sy = source_child[0] - source_parent[0], source_child[1] - source_parent[1]
    tx, ty = target_child[0] - target_parent[0], target_child[1] - target_parent[1]
    source_len = max(1e-5, math.hypot(sx, sy))
    target_len = math.hypot(tx, ty)
    scale = float(np.clip(target_len / source_len, 0.65, 1.55))
    angle = math.atan2(ty, tx) - math.atan2(sy, sx)
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    linear = np.array([[c, -s], [s, c]], dtype=np.float32)
    src_p = np.asarray(source_parent, dtype=np.float32)
    dst_p = np.asarray(target_parent, dtype=np.float32)
    translation = dst_p - linear @ src_p
    forward = np.concatenate([linear, translation[:, None]], axis=1)
    inverse_linear = np.linalg.inv(linear).astype(np.float32)
    inverse_translation = -inverse_linear @ translation
    inverse = np.concatenate([inverse_linear, inverse_translation[:, None]], axis=1)
    return forward, inverse


def skin_sprite_linear_blend(
    image: Image.Image, rig: dict[str, Any], base_pose: dict[str, tuple[float, float]],
    target_pose: dict[str, tuple[float, float]], *,
    skin_weights: tuple[list[BoneSpec], np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Image.Image:
    """Deform a sprite with inverse-mapped 2D linear-blend skeletal skinning."""
    rgba = image.convert("RGBA")
    width, height = rgba.size
    if skin_weights is None:
        alpha = np.asarray(rgba.getchannel("A")) > 8
        skin_weights = compute_skin_weights(rgba.size, rig, foreground_mask=alpha)
    bones, bone_indices, bone_weights, foreground = skin_weights
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    map_x = np.zeros((height, width), dtype=np.float32)
    map_y = np.zeros((height, width), dtype=np.float32)
    total = np.zeros((height, width), dtype=np.float32)

    node_by_name = {str(n["name"]): n for n in validate_rig(rig)["nodes"]}
    for bone_index, bone in enumerate(bones):
        if bone.parent not in base_pose or bone.child not in base_pose or bone.parent not in target_pose or bone.child not in target_pose:
            continue
        src_p = (base_pose[bone.parent][0] * (width - 1), base_pose[bone.parent][1] * (height - 1))
        src_c = (base_pose[bone.child][0] * (width - 1), base_pose[bone.child][1] * (height - 1))
        dst_p = (target_pose[bone.parent][0] * (width - 1), target_pose[bone.parent][1] * (height - 1))
        dst_c = (target_pose[bone.child][0] * (width - 1), target_pose[bone.child][1] * (height - 1))
        _, inverse = _affine_for_bone(src_p, src_c, dst_p, dst_c)
        inv_x = inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]
        inv_y = inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]
        influence = np.sum(np.where(bone_indices == bone_index, bone_weights, 0.0), axis=-1)
        map_x += inv_x * influence
        map_y += inv_y * influence
        total += influence

    # Pixels outside the character remain at their exact original location.
    valid = total > 1e-6
    map_x[valid] /= total[valid]
    map_y[valid] /= total[valid]
    map_x[~valid] = xx[~valid]
    map_y[~valid] = yy[~valid]
    map_x = np.clip(map_x, 0, width - 1).astype(np.float32)
    map_y = np.clip(map_y, 0, height - 1).astype(np.float32)

    source = np.asarray(rgba, dtype=np.uint8)
    alpha = source[..., 3].astype(np.float32) / 255.0
    # Premultiply before remapping to prevent dark/colored fringes at transparent edges.
    premultiplied = source[..., :3].astype(np.float32) * alpha[..., None]
    warped_rgb = cv2.remap(premultiplied, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    warped_alpha = cv2.remap(source[..., 3], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    out_rgb = np.zeros_like(warped_rgb, dtype=np.uint8)
    visible = warped_alpha > 0.5
    out_rgb[visible] = np.clip(warped_rgb[visible] * (255.0 / warped_alpha[visible, None]), 0, 255).astype(np.uint8)
    output = np.dstack([out_rgb, np.clip(warped_alpha, 0, 255).astype(np.uint8)])
    return Image.fromarray(output, "RGBA")


def _draw_capsule(mask: np.ndarray, a: tuple[float, float], b: tuple[float, float], radius: int) -> None:
    h, w = mask.shape
    cv2.line(mask, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), 255, max(1, radius * 2), cv2.LINE_AA)
    cv2.circle(mask, (int(round(a[0])), int(round(a[1]))), max(1, radius), 255, -1, cv2.LINE_AA)
    cv2.circle(mask, (int(round(b[0])), int(round(b[1]))), max(1, radius), 255, -1, cv2.LINE_AA)


def _build_humanoid_group_masks(
    foreground: np.ndarray, rig: dict[str, Any], bones: list[BoneSpec],
    primary_bone: np.ndarray, overlap_px: int,
) -> tuple[dict[str, np.ndarray], dict[str, list[BoneSpec]]]:
    """Build coherent artist-facing body regions from the humanoid skeleton.

    This deliberately uses anatomical capsules and a shoulder/hip torso hull
    instead of simply merging nearest-bone pixels. Residual silhouette regions
    (often capes, coat tails or large accessories) remain independently editable.
    """
    height, width = foreground.shape
    nodes = {str(n["name"]): n for n in rig["nodes"]}

    def point(name: str) -> tuple[int, int] | None:
        if name not in nodes:
            return None
        return (
            int(round(float(nodes[name]["x"]) * max(1, width - 1))),
            int(round(float(nodes[name]["y"]) * max(1, height - 1))),
        )

    def chain(names: list[str], thickness: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        points = [point(name) for name in names]
        points = [p for p in points if p is not None]
        if len(points) == 1:
            cv2.circle(mask, points[0], max(2, thickness // 2), 255, -1, cv2.LINE_AA)
        for a, b in zip(points, points[1:]):
            _draw_capsule(mask, a, b, max(2, thickness // 2))
        return mask > 0

    min_dim = min(width, height)
    arm_width = max(12, int(min_dim * 0.062))
    leg_width = max(14, int(min_dim * 0.072))
    group_masks: dict[str, np.ndarray] = {}

    # Head/helmet region uses a fitted ellipse between head and neck.
    head = point("head")
    neck = point("neck")
    if head and neck:
        center = ((head[0] + neck[0]) // 2, int(head[1] * 0.65 + neck[1] * 0.35))
        axes = (max(8, int(width * 0.105)), max(10, int(height * 0.072)))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
        group_masks["head"] = (mask > 0) & foreground

    # Torso uses an expanded quadrilateral bounded by shoulders and hips.
    ls, rs, lh, rh = (point(n) for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    if all(v is not None for v in (ls, rs, lh, rh)):
        core_left = min(ls[0], lh[0])
        core_right = max(rs[0], rh[0])
        expand = max(6, int((core_right - core_left) * 0.22), int(width * 0.018))
        poly = np.array([
            [max(0, ls[0] - expand), max(0, ls[1] - int(height * .012))],
            [min(width - 1, rs[0] + expand), max(0, rs[1] - int(height * .012))],
            [min(width - 1, rh[0] + expand), min(height - 1, rh[1] + int(height * .045))],
            [max(0, lh[0] - expand), min(height - 1, lh[1] + int(height * .045))],
        ], dtype=np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, poly, 255, lineType=cv2.LINE_AA)
        spine = point("spine")
        chest = point("chest")
        if spine and chest:
            _draw_capsule(mask, spine, chest, max(3, int(width * .04)))
        dilate = max(3, int(min_dim * .018))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1))
        mask = cv2.dilate(mask, k, iterations=1)
        group_masks["torso"] = (mask > 0) & foreground

    # Arms and legs are continuous chains rather than tiny per-bone fragments.
    for side in ("left", "right"):
        arm = chain([f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"], arm_width)
        leg = chain([f"{side}_hip", f"{side}_knee", f"{side}_ankle", f"{side}_toe"], leg_width)
        if np.any(arm):
            group_masks[f"{side}_arm"] = arm & foreground
        if np.any(leg):
            group_masks[f"{side}_leg"] = leg & foreground

    claimed = np.zeros((height, width), dtype=bool)
    for mask in group_masks.values():
        claimed |= mask
    residual = foreground & (~claimed)
    if np.any(residual):
        group_masks["silhouette_extras"] = residual

    # Give every source pixel a deterministic owner so all groups cover the cutout.
    union = np.zeros((height, width), dtype=bool)
    for mask in group_masks.values():
        union |= mask
    missing = foreground & (~union)
    if np.any(missing):
        group_masks.setdefault("body_detail", np.zeros((height, width), dtype=bool))
        group_masks["body_detail"] |= missing

    group_bones: dict[str, list[BoneSpec]] = {}
    for bone in bones:
        group_bones.setdefault(bone.group, []).append(bone)
    # Map skeleton-derived group names to the bones that drive the group.
    group_bones["head"] = [b for b in bones if b.group == "head"]
    group_bones["torso"] = [b for b in bones if b.group == "torso"]
    group_bones["left_arm"] = [b for b in bones if b.group == "left_arm"]
    group_bones["right_arm"] = [b for b in bones if b.group == "right_arm"]
    group_bones["left_leg"] = [b for b in bones if b.group == "left_leg"]
    group_bones["right_leg"] = [b for b in bones if b.group == "right_leg"]
    group_bones.setdefault("silhouette_extras", [b for b in bones if b.group in {"torso", "appendage", "body_detail"}])
    group_bones.setdefault("body_detail", [b for b in bones if b.group == "torso"])
    return group_masks, group_bones


def decompose_character_layers(
    image: Image.Image, rig: dict[str, Any], output_dir: str | Path | None = None, *,
    overlap_px: int | None = None, max_influences: int = 4,
) -> tuple[dict[str, Image.Image], dict[str, Any], tuple[list[BoneSpec], np.ndarray, np.ndarray, np.ndarray]]:
    """Automatically extract overlapping per-bone PNG layers and a skin-weight map.

    Existing visible pixels are partitioned by nearest skeletal edge. Each layer
    receives a small overlap margin and a short geometric underlap extension at
    joints. This creates a usable editable starting rig; review and AI inpainting
    are still needed when a limb is substantially hidden in the source view.
    """
    rgba = image.convert("RGBA")
    width, height = rgba.size
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    foreground = _foreground_mask(rgba)
    if np.count_nonzero(foreground) < max(64, int(width * height * 0.002)):
        raise ValueError("Too little foreground was found to build character layers. Check the source alpha/background mask.")
    bones, indices, weights, foreground = compute_skin_weights(
        rgba.size, rig, foreground_mask=foreground, max_influences=max_influences
    )
    primary = indices[..., 0]
    overlap = int(overlap_px if overlap_px is not None else max(3, min(14, round(min(width, height) * 0.012))))
    overlap = int(np.clip(overlap, 2, 32))
    kernel_size = overlap * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    rgb = np.asarray(rgba.convert("RGB"), dtype=np.uint8)
    inpaint_source = rgb.copy()
    # OpenCV inpainting can fill transparent source pixels near a joint using
    # local visible color. It is deliberately limited to short bone extensions.
    all_hidden = np.zeros((height, width), dtype=np.uint8)
    per_bone_masks: list[tuple[BoneSpec, np.ndarray, np.ndarray, int, int]] = []
    for index, bone in enumerate(bones):
        label = (primary == index) & foreground
        if not np.any(label):
            continue
        a, b = _bone_pixel_points(bone, rgba.size)
        length = max(1.0, math.dist(a, b))
        dist_map = _point_segment_distance_map(width, height, a, b)
        local_dist = dist_map[label]
        # Robust local half-width; cap it so a wide cloak does not become a limb.
        radius = int(np.clip(np.percentile(local_dist, 72) if local_dist.size else length * .08, 3, min(28, max(4, length * .12))))
        selected = cv2.dilate(label.astype(np.uint8) * 255, kernel, iterations=1)
        direction = np.asarray(b, dtype=np.float32) - np.asarray(a, dtype=np.float32)
        direction /= max(1e-5, float(np.linalg.norm(direction)))
        extension = min(length * .08, max(float(overlap), float(radius * .45)))
        cap_a = tuple((np.asarray(a) - direction * extension).tolist())
        cap_b = tuple((np.asarray(b) + direction * extension).tolist())
        capsule = np.zeros((height, width), dtype=np.uint8)
        _draw_capsule(capsule, cap_a, cap_b, radius + overlap // 2)
        hidden = (capsule > 0) & (~foreground)
        # Limit hidden extrapolation to the immediate end zones rather than filling
        # whole transparent gaps; large hidden limbs remain flagged for review.
        hidden_count = int(np.count_nonzero(hidden))
        if hidden_count:
            all_hidden[hidden] = 255
        part_mask = np.maximum(selected, (capsule > 0).astype(np.uint8) * 255)
        per_bone_masks.append((bone, part_mask, label, radius, hidden_count))

    inpaint_method = "none"
    if np.any(all_hidden):
        try:
            inpaint_source = cv2.inpaint(rgb, all_hidden, 4, cv2.INPAINT_TELEA)
            inpaint_method = "opencv-telea-short-joint-underlap"
        except cv2.error:
            inpaint_source = rgb.copy()
            inpaint_method = "unavailable"

    layers: dict[str, Image.Image] = {}
    layer_records = []
    layer_root = Path(output_dir) if output_dir is not None else None
    if layer_root:
        (layer_root / "parts").mkdir(parents=True, exist_ok=True)
        (layer_root / "masks").mkdir(parents=True, exist_ok=True)

    for bone, part_mask, label, radius, hidden_count in sorted(per_bone_masks, key=lambda item: (item[0].z_order, item[0].name)):
        name = bone.name.replace("/", "_")
        visible_mask = (part_mask > 0) & foreground
        hidden_mask = (part_mask > 0) & (~foreground)
        layer_rgb = rgb.copy()
        if inpaint_method != "none" and hidden_count:
            layer_rgb[hidden_mask] = inpaint_source[hidden_mask]
        layer_alpha = np.zeros((height, width), dtype=np.uint8)
        layer_alpha[visible_mask] = alpha[visible_mask]
        # Underlap is semi-opaque and placed behind adjacent visible parts.
        if hidden_count:
            layer_alpha[hidden_mask] = 220
        alpha_img = Image.fromarray(layer_alpha, "L").filter(ImageFilter.GaussianBlur(radius=0.45))
        layer = Image.fromarray(np.dstack([layer_rgb, np.asarray(alpha_img)]).astype(np.uint8), "RGBA")
        layers[name] = layer
        visible_pixels = int(np.count_nonzero(visible_mask))
        mask_path = f"masks/{name}.png"
        part_path = f"parts/{name}.png"
        if layer_root:
            layer.save(layer_root / part_path)
            Image.fromarray((part_mask > 0).astype(np.uint8) * 255, "L").save(layer_root / mask_path)
        layer_records.append({
            "name": name, "group": bone.group, "parent": bone.parent, "child": bone.child,
            "z_order": int(bone.z_order), "pivot": list(bone.rest_parent),
            "endpoint": list(bone.rest_child), "visible_pixels": visible_pixels,
            "overlap_radius_px": overlap, "estimated_half_width_px": radius,
            "underlap_pixels": int(hidden_count), "layer_file": part_path,
            "mask_file": mask_path, "requires_review": True,
        })

    # Store a compact, deterministic rest-pose weight map for round-tripping.
    if layer_root:
        np.savez_compressed(
            layer_root / "skinning_weights.npz",
            bone_indices=indices.astype(np.uint8), bone_weights=weights.astype(np.float16),
            foreground_mask=foreground.astype(np.uint8),
            bone_names=np.asarray([b.name for b in bones]),
        )
    # Build coherent high-level anatomical groups in addition to the fine
    # per-bone layers. This keeps arms, legs and torso usable as artist-facing
    # cutouts while preserving individual bone masks for advanced skin editing.
    if str(rig.get("profile", "Humanoid")) == "Humanoid":
        group_masks, group_bones = _build_humanoid_group_masks(foreground, rig, bones, primary, overlap)
    else:
        group_masks = {}
        group_bones = {}
        for bone_index, bone in enumerate(bones):
            group_masks.setdefault(bone.group, np.zeros((height, width), dtype=bool))
            group_masks[bone.group] |= (primary == bone_index)
            group_bones.setdefault(bone.group, []).append(bone)
        # Preserve disconnected or distant silhouette details as an independent group.
        union = np.zeros((height, width), dtype=bool)
        for group_mask in group_masks.values():
            union |= group_mask
        residual = foreground & (~union)
        if np.any(residual):
            group_masks["silhouette_extras"] = residual
            group_bones.setdefault("silhouette_extras", [])

    grouped_records = []
    if layer_root:
        (layer_root / "parts" / "groups").mkdir(parents=True, exist_ok=True)
        (layer_root / "masks" / "groups").mkdir(parents=True, exist_ok=True)
    group_z = {"silhouette_extras": 5, "left_leg": 10, "right_leg": 15, "left_arm": 20, "torso": 30, "body_detail": 32, "head": 45, "right_arm": 55}
    for group_name, raw_group_mask in sorted(group_masks.items(), key=lambda item: group_z.get(item[0], 35)):
        if not np.any(raw_group_mask):
            continue
        expanded = cv2.dilate(raw_group_mask.astype(np.uint8) * 255, kernel, iterations=1)
        group_visible = (expanded > 0) & foreground
        group_hidden = np.zeros((height, width), dtype=bool)
        group_bone_names = {b.name for b in group_bones.get(group_name, [])}
        for matching in per_bone_masks:
            if matching[0].name in group_bone_names:
                group_hidden |= (matching[1] > 0) & (~foreground)
        group_rgb = rgb.copy()
        if inpaint_method != "none" and np.any(group_hidden):
            group_rgb[group_hidden] = inpaint_source[group_hidden]
        group_alpha = np.zeros((height, width), dtype=np.uint8)
        group_alpha[group_visible] = alpha[group_visible]
        group_alpha[group_hidden] = 220
        group_alpha_img = Image.fromarray(group_alpha, "L").filter(ImageFilter.GaussianBlur(radius=0.45))
        group_layer = Image.fromarray(np.dstack([group_rgb, np.asarray(group_alpha_img)]).astype(np.uint8), "RGBA")
        group_slug = group_name.replace("/", "_")
        group_part_path = f"parts/groups/{group_slug}.png"
        group_mask_path = f"masks/groups/{group_slug}.png"
        if layer_root:
            group_layer.save(layer_root / group_part_path)
            Image.fromarray((expanded > 0).astype(np.uint8) * 255, "L").save(layer_root / group_mask_path)
        anchor_pairs = {
            "head": ("neck", "head"),
            "torso": ("pelvis", "chest"),
            "left_arm": ("left_shoulder", "left_wrist"),
            "right_arm": ("right_shoulder", "right_wrist"),
            "left_leg": ("left_hip", "left_ankle"),
            "right_leg": ("right_hip", "right_ankle"),
            "silhouette_extras": ("pelvis", "spine"),
        }
        anchor_parent, anchor_child = anchor_pairs.get(group_name, ("pelvis", "spine"))
        grouped_records.append({
            "name": group_name,
            "bones": sorted(group_bone_names),
            "pivot_node": anchor_parent,
            "endpoint_node": anchor_child,
            "z_order": group_z.get(group_name, 35),
            "visible_pixels": int(np.count_nonzero(group_visible)),
            "underlap_pixels": int(np.count_nonzero(group_hidden)),
            "layer_file": group_part_path,
            "mask_file": group_mask_path,
            "recommended_for_manual_review": True,
        })

    hidden_total = int(np.count_nonzero(all_hidden))
    foreground_total = max(1, int(np.count_nonzero(foreground)))
    report = {
        "version": 1,
        "method": "automatic rig-guided per-bone cutout decomposition",
        "skinning_method": "2D inverse-mapped linear blend skinning",
        "coordinate_space": "normalized source image",
        "source_size": [width, height],
        "foreground_pixels": foreground_total,
        "part_layer_count": len(grouped_records),
        "group_layers": grouped_records,
        "bone_layer_count": len(layer_records),
        "bone_layers": layer_records,
        "overlap_margin_px": overlap,
        "underlap_fill_method": inpaint_method,
        "underlap_pixels": hidden_total,
        "underlap_fraction_of_foreground": round(hidden_total / foreground_total, 6),
        "silhouette_extras_pixels": int(np.count_nonzero(group_masks.get("silhouette_extras", np.zeros((height, width), dtype=bool)))),
        "hidden_surface_reconstruction": "short geometric/inpainted joint underlaps only; fully occluded anatomy is not recovered from a single image",
        "review_required": True,
        "warnings": [
            "The part labels are inferred from the editable skeleton and foreground silhouette; review each exported layer before production use.",
            "A single image cannot reveal the true shape or texture of fully hidden limbs/surfaces. Use the hidden-part inpainting editor for substantial occlusions.",
        ],
    }
    if layer_root:
        (layer_root / "layer_manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        Image.fromarray(foreground.astype(np.uint8) * 255, "L").save(layer_root / "foreground_mask.png")
    return layers, report, (bones, indices, weights, foreground)


def generate_layered_rigged_animation(
    image: Image.Image, rig: dict[str, Any], action: str, frame_count: int, *,
    amplitude: float = 1.0, secondary_motion: float = 0.65, loop: bool = True,
    custom_pose_json: str | None = None, output_dir: str | Path | None = None,
) -> tuple[list[Image.Image], list[Image.Image], list[dict[str, tuple[float, float]]], dict[str, Any]]:
    """Generate a pose sequence using skeletal skinning and emit editable part layers."""
    from .rigs import generate_pose_sequence, turn_scale_for_action, apply_turn_transform, transform_pose_for_turn, draw_pose_guide

    clean = validate_rig(rig)
    rgba = image.convert("RGBA")
    # Decompose once. The returned compact weights are reused for every frame;
    # this avoids recomputing full-resolution bone distance maps twice.
    layers, report, skin_weights = decompose_character_layers(
        rgba, clean, output_dir=output_dir
    )
    bones, indices, weights, foreground = skin_weights
    # All layer images are already written to output_dir; free their PIL buffers
    # before frame rendering to lower peak memory on CPU-only systems.
    del layers, skin_weights
    base = {n["name"]: (float(n["x"]), float(n["y"])) for n in clean["nodes"]}
    poses = generate_pose_sequence(
        clean, action, frame_count, amplitude=amplitude,
        secondary_motion=secondary_motion, loop=loop, custom_pose_json=custom_pose_json,
    )
    frames: list[Image.Image] = []
    transformed_poses = []
    for idx, pose in enumerate(poses):
        frame = skin_sprite_linear_blend(
            rgba, clean, base, pose, skin_weights=(bones, indices, weights, foreground)
        )
        scale_x = turn_scale_for_action(action, idx / max(1, frame_count - 1))
        if scale_x is not None:
            frame = apply_turn_transform(frame, scale_x)
            pose = transform_pose_for_turn(pose, scale_x)
        frames.append(frame)
        transformed_poses.append(pose)
    guides = draw_pose_guide(rgba.size, clean, transformed_poses)
    report["animation_action"] = action
    report["frame_count"] = int(frame_count)
    report["loop"] = bool(loop)
    report["parts_are_editable_assets"] = True
    return frames, guides, transformed_poses, report
