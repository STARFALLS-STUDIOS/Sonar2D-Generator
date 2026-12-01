# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

"""Transparent-part 2D skeletal animation.

This engine deliberately does not reconstruct parts from a flattened sprite.
Artists provide one transparent PNG per independently moving body part. Every
part PNG must use the same full-canvas dimensions and preserve its original
registration/pivot location. The rig rotates/translates each part around named
joints, then composites the layers in explicit z-order.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import io
import json
import math
import zipfile

import cv2
import numpy as np
from PIL import Image


# The filenames are intentionally explicit: they also serve as a checklist in
# the UI. Optional costume/prop layers may be added with a custom manifest.
HUMANOID_PARTS: dict[str, tuple[str, str, int]] = {
    "torso": ("pelvis", "chest", 30),
    "head": ("neck", "head", 60),
    "upper_arm_left": ("left_shoulder", "left_elbow", 18),
    "forearm_left": ("left_elbow", "left_wrist", 16),
    "hand_left": ("left_elbow", "left_wrist", 22),
    "upper_arm_right": ("right_shoulder", "right_elbow", 42),
    "forearm_right": ("right_elbow", "right_wrist", 44),
    "hand_right": ("right_elbow", "right_wrist", 48),
    "thigh_left": ("left_hip", "left_knee", 12),
    "shin_left": ("left_knee", "left_ankle", 10),
    "foot_left": ("left_ankle", "left_toe", 14),
    "thigh_right": ("right_hip", "right_knee", 36),
    "shin_right": ("right_knee", "right_ankle", 34),
    "foot_right": ("right_ankle", "right_toe", 38),
}

# These templates use the rig node names from rigs.py. Additional anatomy
# (tails, wings, antennae, armor, hair, capes, etc.) is added through a manifest.
PART_PIVOT_OVERRIDES = {
    # Head art turns around the neck, while the wrist/hand and foot layers
    # rotate around their attachment joints rather than the limb origin.
    "hand_left": "left_wrist",
    "hand_right": "right_wrist",
    "foot_left": "left_ankle",
    "foot_right": "right_ankle",
    "hinge": "hinge",
}


ANATOMY_TEMPLATES = {
    "Humanoid": HUMANOID_PARTS,
    "Quadruped": {
        "torso": ("torso", "neck", 30), "head": ("neck", "head", 60),
        "tail_base": ("torso", "tail_1", 8), "tail_tip": ("tail_1", "tail_2", 6),
        "front_leg_upper_left": ("front_left_hip", "front_left_knee", 18),
        "front_leg_lower_left": ("front_left_knee", "front_left_foot", 16),
        "front_leg_upper_right": ("front_right_hip", "front_right_knee", 42),
        "front_leg_lower_right": ("front_right_knee", "front_right_foot", 44),
        "rear_leg_upper_left": ("rear_left_hip", "rear_left_knee", 12),
        "rear_leg_lower_left": ("rear_left_knee", "rear_left_foot", 10),
        "rear_leg_upper_right": ("rear_right_hip", "rear_right_knee", 36),
        "rear_leg_lower_right": ("rear_right_knee", "rear_right_foot", 34),
    },
    "Six-legged insect": {
        "thorax": ("thorax", "head", 30), "head": ("thorax", "head", 60),
        "antenna_left": ("head", "antenna_l", 65), "antenna_right": ("head", "antenna_r", 66),
        **{f"{side}_leg{idx}_upper": (f"{side}_leg{idx}_hip", f"{side}_leg{idx}_knee", 10 + idx * 4 + (20 if side == "right" else 0))
           for side in ("left", "right") for idx in (1, 2, 3)},
        **{f"{side}_leg{idx}_lower": (f"{side}_leg{idx}_knee", f"{side}_leg{idx}_foot", 8 + idx * 4 + (20 if side == "right" else 0))
           for side in ("left", "right") for idx in (1, 2, 3)},
    },
    "Serpent": {
        **{f"body_segment_{idx}": (f"body_{idx-1}", f"body_{idx}", 20 + idx) for idx in range(1, 8)},
        "head": ("body_7", "head", 60),
    },
    "Fish": {
        "body": ("body", "head", 30), "head": ("body", "head", 60),
        "tail_base": ("body", "tail_1", 12), "tail_fin": ("tail_2", "tail_fin", 8),
        "tail_stem": ("tail_1", "tail_2", 10), "top_fin": ("body", "top_fin", 44),
        "bottom_fin": ("body", "bottom_fin", 16),
    },
    "Bird": {
        "body": ("body", "neck", 30), "neck": ("body", "head", 38), "head": ("neck", "head", 60),
        "left_wing": ("body", "left_wing", 18), "left_wing_tip": ("left_wing", "left_wing_tip", 16),
        "right_wing": ("body", "right_wing", 42), "right_wing_tip": ("right_wing", "right_wing_tip", 44),
        "tail": ("body", "tail", 10), "left_leg": ("body", "left_leg", 20),
        "left_foot": ("left_leg", "left_foot", 18), "right_leg": ("body", "right_leg", 48),
        "right_foot": ("right_leg", "right_foot", 46),
    },
    "Plant / grass": {
        "root_stem": ("root", "stem_1", 20), "middle_stem": ("stem_1", "stem_2", 22),
        "upper_stem": ("stem_2", "stem_3", 24), "left_blade": ("stem_2", "blade_left", 10),
        "left_blade_tip": ("blade_left", "blade_left_tip", 8), "right_blade": ("stem_2", "blade_right", 32),
        "right_blade_tip": ("blade_right", "blade_right_tip", 34), "top_leaf": ("stem_3", "top_leaf", 40),
    },
    "Hinged prop": {
        "base": ("base", "hinge", 10), "hinge": ("hinge", "lid_tip", 20), "lid": ("hinge", "lid_tip", 30),
    },
    "Custom anatomy": {},
}


@dataclass(frozen=True)
class PartLayer:
    name: str
    image: Image.Image
    bone_start: str
    bone_end: str
    z_order: int
    required: bool = True
    pivot_node: str | None = None

    def report(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "bone": [self.bone_start, self.bone_end],
            "pivot_node": self.pivot_node or self.bone_start,
            "z_order": int(self.z_order),
            "size": list(self.image.size),
            "alpha_bbox": list(self.image.getchannel("A").getbbox() or (0, 0, 0, 0)),
            "required": bool(self.required),
        }


@dataclass
class PartBundle:
    parts: list[PartLayer]
    rig_profile: str
    canvas_size: tuple[int, int]
    manifest: dict[str, Any]
    rest_composite: Image.Image


def default_part_manifest(profile: str = "Humanoid") -> str:
    records = []
    for name, (start, end, z) in ANATOMY_TEMPLATES.get(profile, {}).items():
        records.append({
            "name": name,
            "file": f"{name}.png",
            "bone": [start, end],
            "pivot_node": PART_PIVOT_OVERRIDES.get(name, start),
            "z_order": z,
            "required": True,
        })
    payload = {
        "version": 1,
        "profile": profile,
        "canvas": "All PNGs use the same full-canvas dimensions and original registration.",
        "parts": records,
        "notes": [
            "Export each body part as a transparent PNG on the same canvas size.",
            "Keep the original pixel position; do not crop individual layers.",
            "Separate every joint that must bend (upper/lower arms, thighs/shins, etc.).",
            "Extend artwork a few pixels underneath neighboring parts to prevent joint gaps.",
            "Add custom layers by appending another part with a valid two-node bone mapping.",
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _file_name(value: Any) -> str:
    if isinstance(value, Mapping):
        raw = value.get("path") or value.get("name") or value.get("orig_name")
        return Path(str(raw)).name if raw else "upload"
    if isinstance(value, (str, Path)):
        return Path(str(value)).name
    if hasattr(value, "path") and getattr(value, "path"):
        return Path(str(value.path)).name
    if hasattr(value, "name") and getattr(value, "name"):
        return Path(str(value.name)).name
    return str(value)


def _read_uploaded_pngs(files: Any) -> dict[str, Image.Image]:
    if files is None:
        raise ValueError("Upload the transparent PNG body parts first.")
    if not isinstance(files, (list, tuple)):
        files = [files]
    images: dict[str, Image.Image] = {}
    for item in files:
        if item is None:
            continue
        if isinstance(item, Mapping):
            raw_path = item.get("path") or item.get("name")
            if not raw_path:
                raise ValueError("Could not resolve the uploaded body-part file path.")
            path = Path(str(raw_path))
        elif isinstance(item, (str, Path)):
            path = Path(item)
        else:
            raw_path = getattr(item, "path", None) or getattr(item, "name", None)
            if not raw_path:
                raise ValueError("Could not resolve the uploaded body-part file path.")
            path = Path(str(raw_path))
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for entry in archive.infolist():
                    if entry.is_dir() or Path(entry.filename).suffix.lower() != ".png":
                        continue
                    # Ignore path traversal and non-image metadata entries.
                    if Path(entry.filename).is_absolute() or ".." in Path(entry.filename).parts:
                        continue
                    name = Path(entry.filename).stem.lower()
                    with archive.open(entry) as handle:
                        with Image.open(io.BytesIO(handle.read())) as opened:
                            image = opened.convert("RGBA").copy()
                    if name in images:
                        raise ValueError(f"Duplicate part filename: {name}.png")
                    images[name] = image
        else:
            if path.suffix.lower() != ".png":
                raise ValueError(f"{path.name}: body parts must be transparent PNG files (or a ZIP of PNGs).")
            with Image.open(path) as opened:
                image = opened.convert("RGBA").copy()
            name = path.stem.lower()
            if name in images:
                raise ValueError(f"Duplicate part filename: {name}.png")
            images[name] = image
    if not images:
        raise ValueError("No PNG body parts were found in the upload.")
    return images


def load_part_bundle(
    files: Any,
    profile: str = "Humanoid",
    manifest_text: str = "",
) -> PartBundle:
    """Load transparent part PNGs and validate canvas, alpha and bone mapping.

    Files must all be full-canvas layers of identical dimensions. This explicit
    contract prevents accidental missing limbs caused by different crop origins.
    """
    images = _read_uploaded_pngs(files)
    if manifest_text and manifest_text.strip():
        try:
            manifest = json.loads(manifest_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Part manifest JSON is invalid: {exc}") from exc
    else:
        manifest = json.loads(default_part_manifest(profile))

    if not isinstance(manifest, dict) or not isinstance(manifest.get("parts"), list):
        raise ValueError("Part manifest must be a JSON object containing a 'parts' array.")
    entries = manifest["parts"]
    if not entries:
        raise ValueError("Part manifest contains no parts.")

    sizes = {image.size for image in images.values()}
    if len(sizes) != 1:
        details = ", ".join(f"{name}.png={image.width}x{image.height}" for name, image in sorted(images.items()))
        raise ValueError("All body-part PNGs must have identical full-canvas dimensions. " + details)
    canvas_size = next(iter(sizes))
    if canvas_size[0] < 16 or canvas_size[1] < 16:
        raise ValueError("Part canvas is too small; use at least 16x16 pixels.")

    layers: list[PartLayer] = []
    used_files: set[str] = set()
    seen_names: set[str] = set()
    seen_files: set[str] = set()
    missing_required: list[str] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest part #{index + 1} must be an object.")
        name = str(entry.get("name", "")).strip().lower()
        file_name = Path(str(entry.get("file", f"{name}.png"))).stem.lower()
        bone = entry.get("bone")
        if not name:
            raise ValueError(f"Manifest part #{index + 1} has no name.")
        if name in seen_names:
            raise ValueError(f"Duplicate part name in manifest: {name}.")
        if file_name in seen_files:
            raise ValueError(f"Multiple manifest entries reference {file_name}.png.")
        seen_names.add(name)
        seen_files.add(file_name)
        if not isinstance(bone, (list, tuple)) or len(bone) != 2 or not all(str(v).strip() for v in bone):
            raise ValueError(f"Part '{name}' must define bone as [start_node, end_node].")
        required = bool(entry.get("required", True))
        image = images.get(file_name)
        if image is None:
            if required:
                missing_required.append(f"{file_name}.png")
            continue
        alpha = np.asarray(image.getchannel("A"), dtype=np.uint8)
        if int(alpha.max()) == 0:
            raise ValueError(f"Part '{file_name}.png' is fully transparent.")
        if not np.any(alpha == 0):
            raise ValueError(f"Part '{file_name}.png' must contain fully transparent pixels outside the artwork; export it as an RGBA PNG.")
        used_files.add(file_name)
        layers.append(PartLayer(
            name=name, image=image, bone_start=str(bone[0]), bone_end=str(bone[1]),
            z_order=int(entry.get("z_order", index * 10)), required=required,
            pivot_node=str(entry.get("pivot_node", bone[0])),
        ))

    if missing_required:
        raise ValueError("Missing required part PNGs (all body-part layers): " + ", ".join(missing_required) + ".")
    # Every uploaded PNG must be consumed by the manifest. This catches typos
    # such as upperarm_left.png instead of upper_arm_left.png.
    unexpected = sorted(set(images) - used_files)
    if unexpected:
        raise ValueError("Unmapped PNG files: " + ", ".join(f"{name}.png" for name in unexpected) + ". Add them to the part manifest or rename them.")
    if not layers:
        raise ValueError("No usable body-part layers were loaded.")

    rest = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    for layer in sorted(layers, key=lambda item: item.z_order):
        rest.alpha_composite(layer.image)
    normalized_manifest = {
        **manifest,
        "version": 1,
        "profile": profile,
        "canvas_size": list(canvas_size),
        "parts": [layer.report() | {"file": f"{layer.name}.png"} for layer in layers],
        "input_files": sorted(f"{name}.png" for name in images),
        "all_parts_supplied_by_user": True,
        "reconstruction": "none; this workflow animates the uploaded transparent layers and does not infer missing parts",
    }
    return PartBundle(layers, profile, canvas_size, normalized_manifest, rest)

def inspect_part_uploads(files: Any, profile: str = "Humanoid", manifest_text: str = "") -> tuple[str, Image.Image | None]:
    """Return a live UI readiness summary and rest-pose composite preview."""
    if files is None or files == []:
        return ("Upload the transparent PNG parts listed in the manifest.", None)
    try:
        bundle = load_part_bundle(files, profile, manifest_text)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        return (f"Not ready — {exc}", None)
    names = ", ".join(part.name for part in sorted(bundle.parts, key=lambda item: item.z_order))
    return (f"Ready — {len(bundle.parts)} parts validated ({bundle.canvas_size[0]} × {bundle.canvas_size[1]}). Draw order: {names}.", bundle.rest_composite)


def _part_affine(
    start_rest: tuple[float, float], end_rest: tuple[float, float],
    start_pose: tuple[float, float], end_pose: tuple[float, float],
    pivot_rest: tuple[float, float], pivot_pose: tuple[float, float],
    size: tuple[int, int],
) -> np.ndarray:
    width, height = size
    sx = (end_rest[0] - start_rest[0]) * max(1, width - 1)
    sy = (end_rest[1] - start_rest[1]) * max(1, height - 1)
    tx = (end_pose[0] - start_pose[0]) * max(1, width - 1)
    ty = (end_pose[1] - start_pose[1]) * max(1, height - 1)
    rest_len = max(1e-5, math.hypot(sx, sy))
    target_len = max(1e-5, math.hypot(tx, ty))
    # Segment artwork is rigid. The pose solver owns joint placement; avoid
    # stretching a limb to force mismatched pivots together.
    scale = 1.0
    angle = math.atan2(ty, tx) - math.atan2(sy, sx)
    cosine, sine = math.cos(angle) * scale, math.sin(angle) * scale
    matrix = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)
    src = np.array([pivot_rest[0] * (width - 1), pivot_rest[1] * (height - 1)], dtype=np.float32)
    dst = np.array([pivot_pose[0] * (width - 1), pivot_pose[1] * (height - 1)], dtype=np.float32)
    translation = dst - matrix @ src
    return np.concatenate([matrix, translation[:, None]], axis=1)


def transform_part(layer: PartLayer, base_pose: Mapping[str, tuple[float, float]],
                   target_pose: Mapping[str, tuple[float, float]]) -> Image.Image:
    if layer.bone_start not in base_pose or layer.bone_end not in base_pose:
        raise ValueError(f"Part '{layer.name}' references missing rig nodes: {layer.bone_start}, {layer.bone_end}.")
    if layer.bone_start not in target_pose or layer.bone_end not in target_pose:
        raise ValueError(f"Pose is missing rig nodes for part '{layer.name}'.")
    pivot_node = layer.pivot_node or layer.bone_start
    if pivot_node not in base_pose or pivot_node not in target_pose:
        raise ValueError(f"Part '{layer.name}' references missing pivot node: {pivot_node}.")
    matrix = _part_affine(
        base_pose[layer.bone_start], base_pose[layer.bone_end],
        target_pose[layer.bone_start], target_pose[layer.bone_end],
        base_pose[pivot_node], target_pose[pivot_node], layer.image.size,
    )
    source = np.asarray(layer.image.convert("RGBA"), dtype=np.uint8)
    alpha = source[..., 3].astype(np.float32) / 255.0
    premul = source[..., :3].astype(np.float32) * alpha[..., None]
    warped_rgb = cv2.warpAffine(premul, matrix, layer.image.size, flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    warped_alpha = cv2.warpAffine(source[..., 3], matrix, layer.image.size, flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    rgb = np.zeros_like(warped_rgb, dtype=np.uint8)
    visible = warped_alpha > 0.5
    rgb[visible] = np.clip(warped_rgb[visible] * (255.0 / warped_alpha[visible, None]), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, np.clip(warped_alpha, 0, 255).astype(np.uint8)]), "RGBA")


def composite_part_frames(part_frames: Mapping[str, Image.Image], parts: Sequence[PartLayer],
                          size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    by_name = {part.name: part for part in parts}
    for name in sorted(part_frames, key=lambda key: by_name[key].z_order):
        canvas.alpha_composite(part_frames[name])
    return canvas


def generate_part_animation(
    bundle: PartBundle, rig: dict[str, Any], action: str, frame_count: int, *,
    amplitude: float = 1.0, secondary_motion: float = 0.65, loop: bool = True,
    custom_pose_json: str | None = None,
) -> tuple[list[Image.Image], list[dict[str, Image.Image]], list[dict[str, tuple[float, float]]], dict[str, Any]]:
    """Animate uploaded PNG layers as independent rigid skeletal parts.

    Returns composites, per-frame per-part layers, poses and a machine-readable
    report. Because every required image part is present before the first frame,
    no limb can disappear due to a missing source segment or a flattened-source warp.
    """
    from .rigs import generate_pose_sequence, validate_rig

    clean_rig = validate_rig(rig)
    base_pose = {str(n["name"]): (float(n["x"]), float(n["y"])) for n in clean_rig["nodes"]}
    if bundle.rig_profile not in ("Custom anatomy", clean_rig.get("profile")):
        raise ValueError(
            f"Part upload template '{bundle.rig_profile}' does not match rig profile '{clean_rig.get('profile')}'. "
            "Select the matching anatomy or use Custom anatomy with an edited part manifest."
        )
    missing_nodes = sorted({
        name for part in bundle.parts
        for name in (part.bone_start, part.bone_end, part.pivot_node or part.bone_start)
        if name not in base_pose
    })
    if missing_nodes:
        raise ValueError("The rig is missing nodes required by uploaded parts: " + ", ".join(missing_nodes))
    poses = generate_pose_sequence(
        clean_rig, action, int(frame_count), amplitude=float(amplitude),
        secondary_motion=float(secondary_motion), loop=bool(loop), custom_pose_json=custom_pose_json,
    )
    all_part_frames: list[dict[str, Image.Image]] = []
    composites: list[Image.Image] = []
    for pose in poses:
        transformed = {part.name: transform_part(part, base_pose, pose) for part in bundle.parts}
        all_part_frames.append(transformed)
        composites.append(composite_part_frames(transformed, bundle.parts, bundle.canvas_size))
    report = {
        "engine": "user-supplied transparent parts / rigid 2D skeletal skinning",
        "profile": bundle.rig_profile,
        "frame_count": len(composites),
        "loop": bool(loop),
        "canvas_size": list(bundle.canvas_size),
        "part_count": len(bundle.parts),
        "parts": [part.report() for part in sorted(bundle.parts, key=lambda item: item.z_order)],
        "source_policy": "Every articulated region is supplied by the user as a separate transparent PNG; no automatic hidden-part reconstruction is performed.",
        "joint_policy": "Each uploaded part is rigidly transformed around its named rig bone. For bending, split the limb into separate segments at every joint.",
    }
    return composites, all_part_frames, poses, report


def fit_part_bundle(bundle: PartBundle, width: int, height: int) -> PartBundle:
    """Fit every registered part to one output canvas without changing alignment."""
    from dataclasses import replace
    from .export import fit_canvas

    size = (int(width), int(height))
    parts = [replace(part, image=fit_canvas(part.image, *size)) for part in bundle.parts]
    rest = Image.new("RGBA", size, (0, 0, 0, 0))
    for part in sorted(parts, key=lambda item: item.z_order):
        rest.alpha_composite(part.image)
    manifest = dict(bundle.manifest)
    manifest["output_canvas_size"] = list(size)
    return PartBundle(parts, bundle.rig_profile, size, manifest, rest)
