from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw

from sonar2d_generator.rigs import default_rig, generate_pose_sequence
from sonar2d_generator.skeletal_skinning import (
    build_bone_specs, compute_skin_weights, decompose_character_layers,
    skin_sprite_linear_blend, generate_layered_rigged_animation,
)


def _humanoid_sprite(size=(160, 240)):
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    w, h = size
    # A stylized humanoid silhouette with separate arms and legs.
    draw.ellipse((w*.40, h*.06, w*.60, h*.23), fill=(180, 60, 50, 255))
    draw.rounded_rectangle((w*.37, h*.22, w*.63, h*.54), radius=12, fill=(45, 45, 62, 255))
    draw.line((w*.39, h*.30, w*.20, h*.54), fill=(45, 45, 62, 255), width=13)
    draw.line((w*.61, h*.30, w*.80, h*.54), fill=(45, 45, 62, 255), width=13)
    draw.line((w*.45, h*.51, w*.40, h*.82), fill=(35, 35, 45, 255), width=15)
    draw.line((w*.55, h*.51, w*.60, h*.82), fill=(35, 35, 45, 255), width=15)
    draw.line((w*.40, h*.82, w*.36, h*.94), fill=(30, 30, 38, 255), width=13)
    draw.line((w*.60, h*.82, w*.64, h*.94), fill=(30, 30, 38, 255), width=13)
    draw.line((w*.36, h*.94, w*.43, h*.95), fill=(25, 25, 32, 255), width=11)
    draw.line((w*.64, h*.94, w*.71, h*.95), fill=(25, 25, 32, 255), width=11)
    return image


def test_bone_specs_follow_validated_humanoid_hierarchy():
    bones = build_bone_specs(default_rig("Humanoid"))
    assert len(bones) == 18
    assert any(b.group == "head" for b in bones)
    assert any(b.group == "torso" for b in bones)
    assert any(b.group == "left_arm" for b in bones)
    assert any(b.group == "right_leg" for b in bones)


def test_skin_weights_are_finite_normalized_and_background_is_unweighted():
    image = _humanoid_sprite()
    alpha = np.asarray(image.getchannel("A")) > 8
    bones, indices, weights, foreground = compute_skin_weights(image.size, default_rig(), foreground_mask=alpha)
    assert indices.shape == weights.shape
    assert indices.shape[:2] == alpha.shape
    assert np.isfinite(weights).all()
    sums = weights.sum(axis=-1)
    assert np.allclose(sums[foreground], 1.0, atol=1e-5)
    assert np.all(sums[~foreground] == 0)
    assert len(bones) == 18


def test_decomposer_writes_editable_layers_masks_manifest_and_weights(tmp_path):
    image = _humanoid_sprite()
    layers, report, weights = decompose_character_layers(image, default_rig(), tmp_path)
    assert len(layers) >= 10
    assert report["bone_layer_count"] >= 10
    assert report["part_layer_count"] >= 6
    assert len(report["group_layers"]) == report["part_layer_count"]
    assert report["skinning_method"] == "2D inverse-mapped linear blend skinning"
    assert report["review_required"] is True
    assert report["hidden_surface_reconstruction"].startswith("short geometric")
    assert (tmp_path / "layer_manifest.json").exists()
    assert (tmp_path / "skinning_weights.npz").exists()
    assert len(list((tmp_path / "parts").glob("*.png"))) == len(layers)
    assert len(list((tmp_path / "masks").glob("*.png"))) == len(layers)
    assert len(list((tmp_path / "parts" / "groups").glob("*.png"))) == report["part_layer_count"]
    loaded = json.loads((tmp_path / "layer_manifest.json").read_text())
    assert loaded["part_layer_count"] == len(report["group_layers"])


def test_identity_pose_skinning_preserves_source_pixels():
    image = _humanoid_sprite()
    rig = default_rig()
    pose = {n["name"]: (n["x"], n["y"]) for n in rig["nodes"]}
    skinned = skin_sprite_linear_blend(image, rig, pose, pose)
    a = np.asarray(image).astype(np.int16)
    b = np.asarray(skinned).astype(np.int16)
    assert np.mean(np.abs(a - b)) < 0.15


def test_skinning_moves_limb_and_preserves_canvas_and_alpha():
    image = _humanoid_sprite()
    rig = default_rig()
    base = {n["name"]: (n["x"], n["y"]) for n in rig["nodes"]}
    target = dict(base)
    target["left_elbow"] = (target["left_elbow"][0] - 0.035, target["left_elbow"][1] - 0.02)
    target["left_wrist"] = (target["left_wrist"][0] - 0.07, target["left_wrist"][1] - 0.04)
    result = skin_sprite_linear_blend(image, rig, base, target)
    assert result.size == image.size
    assert result.mode == "RGBA"
    assert np.asarray(result).sum() > 0
    assert np.asarray(result.getchannel("A")).max() == 255


def test_layered_animation_exports_one_frame_per_pose_and_layer_report(tmp_path):
    image = _humanoid_sprite()
    frames, guides, poses, report = generate_layered_rigged_animation(
        image, default_rig(), "Idle / subtle motion", 8, output_dir=tmp_path
    )
    assert len(frames) == len(guides) == len(poses) == 8
    assert report["part_layer_count"] >= 6
    assert report["bone_layer_count"] >= 10
    assert report["skinning_method"].startswith("2D inverse-mapped")
    assert (tmp_path / "layer_manifest.json").exists()


def test_layered_animation_keeps_idle_feet_fixed_in_pose_sequence():
    rig = default_rig("Humanoid")
    poses = generate_pose_sequence(rig, "Idle / subtle motion", 16)
    for name in ("left_ankle", "right_ankle", "left_toe", "right_toe"):
        positions = [pose[name] for pose in poses]
        assert max(p[0] for p in positions) - min(p[0] for p in positions) < 1e-6
        assert max(p[1] for p in positions) - min(p[1] for p in positions) < 1e-6


def test_layers_are_rgba_and_masks_are_grayscale(tmp_path):
    image = _humanoid_sprite()
    layers, report, _ = decompose_character_layers(image, default_rig(), tmp_path)
    first = next(iter(layers.values()))
    assert first.mode == "RGBA"
    from PIL import Image as PILImage
    mask = PILImage.open(next((tmp_path / "masks").glob("*.png")))
    assert mask.mode == "L"


def test_auto_layer_decomposition_rejects_empty_alpha():
    image = Image.new("RGBA", (80, 120), (0, 0, 0, 0))
    import pytest
    with pytest.raises(ValueError, match="Too little foreground"):
        decompose_character_layers(image, default_rig())


def test_layered_metadata_describes_review_and_single_image_limits():
    _, report, _ = decompose_character_layers(_humanoid_sprite(), default_rig())
    assert report["review_required"] is True
    assert any("single image" in warning.lower() for warning in report["warnings"])


def test_sprite_export_zip_contains_layered_character_assets(tmp_path):
    import zipfile
    from sonar2d_generator.export import package_sprite_outputs
    image = _humanoid_sprite()
    layer_dir = tmp_path / "character_layers"
    frames, guides, poses, report = generate_layered_rigged_animation(
        image, default_rig(), "Idle / subtle motion", 4, output_dir=layer_dir
    )
    result = package_sprite_outputs(
        frames, tmp_path, output_frame_count=4, columns=2,
        cell_width=image.width, cell_height=image.height,
        pose_guide_frames=guides, metadata={"layered_skinning_report": report},
    )
    with zipfile.ZipFile(result["zip"]) as archive:
        names = archive.namelist()
    assert "character_layers/layer_manifest.json" in names
    assert any(name.startswith("character_layers/parts/groups/") for name in names)
    assert any(name.startswith("character_layers/parts/") and "/groups/" not in name for name in names)
    assert "character_layers/skinning_weights.npz" in names


def test_foot_pixels_are_pinned_to_ankle_toe_bones():
    image = _humanoid_sprite()
    rig = default_rig()
    alpha = np.asarray(image.getchannel("A")) > 8
    bones, indices, weights, foreground = compute_skin_weights(image.size, rig, foreground_mask=alpha)
    for side in ("left", "right"):
        foot_index = next(i for i, bone in enumerate(bones) if bone.child == f"{side}_toe")
        toe = next(node for node in rig["nodes"] if node["name"] == f"{side}_toe")
        x, y = int(toe["x"] * (image.width - 1)), int(toe["y"] * (image.height - 1))
        yy, xx = np.mgrid[0:image.height, 0:image.width]
        candidates = foreground & (((xx - x) ** 2 + (yy - y) ** 2) <= 12 ** 2)
        assert candidates.any()
        cy, cx = np.argwhere(candidates)[np.argmin((np.argwhere(candidates)[:, 1] - x) ** 2 + (np.argwhere(candidates)[:, 0] - y) ** 2)]
        assert int(indices[cy, cx, 0]) == foot_index
        assert float(weights[cy, cx, 0]) == 1.0
        assert float(weights[cy, cx, 1:].sum()) == 0.0
