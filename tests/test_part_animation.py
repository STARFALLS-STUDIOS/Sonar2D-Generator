# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from sonar2d_generator.part_animation import (
    ANATOMY_TEMPLATES, PartLayer, PartBundle, default_part_manifest, load_part_bundle,
    transform_part, composite_part_frames,
)


def _rgba_part(size, shape):
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle(shape, fill=(210, 65, 80, 255))
    return image


def test_humanoid_template_has_explicit_independent_art_parts():
    manifest = json.loads(default_part_manifest("Humanoid"))
    names = {part["name"] for part in manifest["parts"]}
    assert {
        "torso", "head", "upper_arm_left", "forearm_left", "hand_left",
        "upper_arm_right", "forearm_right", "hand_right", "thigh_left",
        "shin_left", "foot_left", "thigh_right", "shin_right", "foot_right",
    } == names


def test_load_part_bundle_rejects_missing_required_transparent_parts(tmp_path):
    _rgba_part((128, 160), (44, 30, 84, 90)).save(tmp_path / "torso.png")
    _rgba_part((128, 160), (48, 5, 80, 25)).save(tmp_path / "head.png")
    with pytest.raises(ValueError, match="Missing required part"):
        load_part_bundle([str(tmp_path / "torso.png"), str(tmp_path / "head.png")])


def test_load_custom_bundle_checks_transparency_and_common_canvas(tmp_path):
    torso = _rgba_part((128, 160), (44, 30, 84, 90))
    hand = _rgba_part((128, 160), (70, 70, 92, 82))
    torso.save(tmp_path / "torso.png")
    hand.save(tmp_path / "hand.png")
    manifest = json.dumps({"version": 1, "parts": [
        {"name": "torso", "file": "torso.png", "bone": ["root", "chest"], "z_order": 10},
        {"name": "hand", "file": "hand.png", "bone": ["wrist", "hand"], "z_order": 20},
    ]})
    bundle = load_part_bundle([str(tmp_path / "torso.png"), str(tmp_path / "hand.png")], "Custom anatomy", manifest)
    assert bundle.canvas_size == (128, 160)
    assert [p.name for p in bundle.parts] == ["torso", "hand"]
    assert bundle.rest_composite.getchannel("A").getbbox() is not None
    assert bundle.manifest["all_parts_supplied_by_user"] is True


def test_load_part_bundle_rejects_inconsistent_canvas_sizes(tmp_path):
    _rgba_part((128, 160), (44, 30, 84, 90)).save(tmp_path / "torso.png")
    _rgba_part((96, 160), (30, 50, 70, 70)).save(tmp_path / "hand.png")
    manifest = json.dumps({"parts": [
        {"name": "torso", "file": "torso.png", "bone": ["root", "chest"]},
        {"name": "hand", "file": "hand.png", "bone": ["wrist", "hand"]},
    ]})
    with pytest.raises(ValueError, match="identical full-canvas dimensions"):
        load_part_bundle([str(tmp_path / "torso.png"), str(tmp_path / "hand.png")], "Custom anatomy", manifest)


def test_load_part_bundle_rejects_opaque_png(tmp_path):
    Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(tmp_path / "torso.png")
    manifest = json.dumps({"parts": [
        {"name": "torso", "file": "torso.png", "bone": ["root", "chest"]},
    ]})
    with pytest.raises(ValueError, match="fully transparent pixels"):
        load_part_bundle([str(tmp_path / "torso.png")], "Custom anatomy", manifest)


def test_transform_part_moves_only_uploaded_layer_and_keeps_alpha():
    layer_image = _rgba_part((128, 160), (54, 50, 74, 95))
    layer = PartLayer("upper_arm", layer_image, "shoulder", "elbow", 10)
    base = {"shoulder": (.50, .40), "elbow": (.66, .55)}
    target = {"shoulder": (.50, .40), "elbow": (.60, .64)}
    result = transform_part(layer, base, target)
    assert result.mode == "RGBA"
    assert result.size == layer_image.size
    assert result.getchannel("A").getbbox() is not None
    assert np.asarray(result.getchannel("A")).sum() > 0
    assert result.getchannel("A").getbbox() != layer_image.getchannel("A").getbbox()


def test_composite_respects_explicit_z_order():
    back = Image.new("RGBA", (32, 32), (255, 0, 0, 255))
    front = Image.new("RGBA", (32, 32), (0, 0, 255, 255))
    parts = [
        PartLayer("front", front, "a", "b", 20),
        PartLayer("back", back, "a", "b", 10),
    ]
    result = composite_part_frames({"front": front, "back": back}, parts, (32, 32))
    assert result.getpixel((10, 10)) == (0, 0, 255, 255)


def test_part_animation_keeps_every_required_limb_visible_and_moves_the_leg(monkeypatch):
    import sys
    import types
    from sonar2d_generator.part_animation import generate_part_animation

    nodes = [
        {"name": "root", "parent": None, "x": 0.5, "y": 0.5},
        {"name": "hip", "parent": "root", "x": 0.5, "y": 0.58},
        {"name": "knee", "parent": "hip", "x": 0.42, "y": 0.73},
        {"name": "ankle", "parent": "knee", "x": 0.43, "y": 0.88},
        {"name": "toe", "parent": "ankle", "x": 0.52, "y": 0.90},
        {"name": "chest", "parent": "root", "x": 0.5, "y": 0.35},
    ]
    rig = {"profile": "Custom anatomy", "root": "root", "nodes": nodes}
    base = {n["name"]: (n["x"], n["y"]) for n in nodes}

    def fake_poses(_rig, _action, frame_count, **_kwargs):
        poses = []
        for index in range(frame_count):
            pose = dict(base)
            if index % 2:
                pose["knee"] = (0.36, 0.70)
                pose["ankle"] = (0.43, 0.82)
                pose["toe"] = (0.54, 0.84)
            poses.append(pose)
        return poses

    fake_rigs = types.ModuleType("sonar2d_generator.rigs")
    fake_rigs.validate_rig = lambda value: value
    fake_rigs.generate_pose_sequence = fake_poses
    monkeypatch.setitem(sys.modules, "sonar2d_generator.rigs", fake_rigs)

    size = (128, 160)
    torso = PartLayer("torso", _rgba_part(size, (45, 40, 80, 95)), "root", "chest", 20)
    thigh = PartLayer("thigh_left", _rgba_part(size, (48, 78, 65, 112)), "hip", "knee", 10)
    shin = PartLayer("shin_left", _rgba_part(size, (43, 110, 63, 145)), "knee", "ankle", 8)
    foot = PartLayer("foot_left", _rgba_part(size, (50, 140, 85, 151)), "ankle", "toe", 12)
    transparent = Image.new("RGBA", size, (0, 0, 0, 0))
    parts = [torso, thigh, shin, foot]
    rest = Image.new("RGBA", size, (0, 0, 0, 0))
    for part in sorted(parts, key=lambda item: item.z_order):
        rest.alpha_composite(part.image)
    bundle = PartBundle(parts, "Custom anatomy", size, {"parts": []}, rest)

    frames, layers_by_frame, poses, report = generate_part_animation(bundle, rig, "Walk", 4)
    assert len(frames) == 4
    assert len(layers_by_frame) == 4
    for frame_layers in layers_by_frame:
        assert set(frame_layers) == {"torso", "thigh_left", "shin_left", "foot_left"}
        assert all(layer.getchannel("A").getbbox() is not None for layer in frame_layers.values())
    assert frames[0].tobytes() != frames[1].tobytes()
    assert report["part_count"] == 4


def test_all_builtin_templates_reference_known_rig_node_names():
    from sonar2d_generator.part_animation import ANATOMY_TEMPLATES
    known = {
        "Humanoid": {"pelvis", "spine", "chest", "neck", "head", "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist", "left_hip", "left_knee", "left_ankle", "left_toe", "right_hip", "right_knee", "right_ankle", "right_toe"},
        "Quadruped": {"torso", "neck", "head", "tail_1", "tail_2", "front_left_hip", "front_left_knee", "front_left_foot", "front_right_hip", "front_right_knee", "front_right_foot", "rear_left_hip", "rear_left_knee", "rear_left_foot", "rear_right_hip", "rear_right_knee", "rear_right_foot"},
        "Six-legged insect": {"thorax", "head", "antenna_l", "antenna_r", *{f"{side}_leg{idx}_{joint}" for side in ("left", "right") for idx in (1, 2, 3) for joint in ("hip", "knee", "foot")}},
        "Serpent": {"head", *{f"body_{idx}" for idx in range(8)}},
        "Fish": {"body", "head", "tail_1", "tail_2", "tail_fin", "top_fin", "bottom_fin"},
        "Bird": {"body", "neck", "head", "left_wing", "left_wing_tip", "right_wing", "right_wing_tip", "tail", "left_leg", "left_foot", "right_leg", "right_foot"},
        "Plant / grass": {"root", "stem_1", "stem_2", "stem_3", "blade_left", "blade_left_tip", "blade_right", "blade_right_tip", "top_leaf"},
        "Hinged prop": {"base", "hinge", "lid_tip"},
    }
    for profile, parts in ANATOMY_TEMPLATES.items():
        if profile == "Custom anatomy":
            continue
        for part, (start, end, _z) in parts.items():
            assert start in known[profile], (profile, part, start)
            assert end in known[profile], (profile, part, end)
    for profile in ANATOMY_TEMPLATES:
        if profile == "Custom anatomy":
            continue
        manifest = json.loads(default_part_manifest(profile))
        for part in manifest["parts"]:
            assert part["pivot_node"] in known[profile], (profile, part["name"], part["pivot_node"])


def test_default_humanoid_manifest_places_hand_pivots_at_wrists():
    manifest = json.loads(default_part_manifest("Humanoid"))
    pivots = {part["name"]: part.get("pivot_node") for part in manifest["parts"]}
    assert pivots["hand_left"] == "left_wrist"
    assert pivots["hand_right"] == "right_wrist"


def test_humanoid_head_pivot_is_neck_and_required_parts_are_reported_together(tmp_path):
    from sonar2d_generator.part_animation import default_part_manifest, load_part_bundle
    manifest = json.loads(default_part_manifest("Humanoid"))
    pivots = {part["name"]: part["pivot_node"] for part in manifest["parts"]}
    assert pivots["head"] == "neck"
    # A single supplied PNG should report the complete missing set, not stop at
    # whichever missing layer happens to appear first in the manifest.
    image = _rgba_part((128, 160), (50, 50, 75, 110))
    image.save(tmp_path / "torso.png")
    with pytest.raises(ValueError, match=r"Missing required part PNGs.*head.png.*upper_arm_left.png"):
        load_part_bundle([str(tmp_path / "torso.png")], "Humanoid")


def test_part_manifest_rejects_duplicate_layer_names(tmp_path):
    from sonar2d_generator.part_animation import load_part_bundle
    image = _rgba_part((64, 64), (20, 20, 40, 40))
    image.save(tmp_path / "torso.png")
    manifest = json.dumps({"parts": [
        {"name": "torso", "file": "torso.png", "bone": ["root", "chest"]},
        {"name": "torso", "file": "torso.png", "bone": ["root", "chest"]},
    ]})
    with pytest.raises(ValueError, match="Duplicate part name"):
        load_part_bundle([str(tmp_path / "torso.png")], "Custom anatomy", manifest)


def test_live_upload_inspector_returns_composite_and_missing_part_summary(tmp_path):
    from sonar2d_generator.part_animation import inspect_part_uploads
    image = _rgba_part((128, 160), (44, 30, 84, 90))
    image.save(tmp_path / "torso.png")
    status, preview = inspect_part_uploads([str(tmp_path / "torso.png")], "Humanoid")
    assert status.startswith("Not ready")
    assert "head.png" in status and "upper_arm_left.png" in status
    assert preview is None


def test_live_upload_inspector_shows_ready_preview_for_complete_humanoid(tmp_path):
    from sonar2d_generator.part_animation import inspect_part_uploads
    manifest = json.loads(default_part_manifest("Humanoid"))
    paths = []
    for index, part in enumerate(manifest["parts"]):
        image = _rgba_part((128, 160), (8 + index * 2, 20, 35 + index * 2, 55))
        path = tmp_path / part["file"]
        image.save(path)
        paths.append(str(path))
    status, preview = inspect_part_uploads(paths, "Humanoid")
    assert status.startswith("Ready — 14 parts validated")
    assert preview is not None
    assert preview.size == (128, 160)
    assert preview.getchannel("A").getbbox() is not None


def test_load_part_bundle_rejects_canvas_with_no_fully_transparent_pixels(tmp_path):
    image = Image.new("RGBA", (64, 64), (255, 0, 0, 128))
    image.save(tmp_path / "part.png")
    manifest = json.dumps({"parts": [
        {"name": "part", "file": "part.png", "bone": ["root", "tip"]},
    ]})
    with pytest.raises(ValueError, match="fully transparent pixels"):
        load_part_bundle([str(tmp_path / "part.png")], "Custom anatomy", manifest)
