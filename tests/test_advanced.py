import numpy as np
from PIL import Image, ImageDraw
import pytest

from sonar2d_generator.rigs import RIG_PROFILES, default_rig, generate_pose_sequence, generate_rigged_animation, parse_rig_json
from sonar2d_generator.wind import generate_wind_frames
from sonar2d_generator.looping import correct_loop_seam, seam_error
from sonar2d_generator.normals import temporal_smooth_normals
from sonar2d_generator.motion_analysis import analyze_motion_events


def test_all_rig_profiles_generate_pose_sequences():
    for profile in RIG_PROFILES:
        rig = default_rig(profile)
        sequence = generate_pose_sequence(rig, "Walk / crawl", 12)
        assert len(sequence) == 12
        assert set(sequence[0]) == {node["name"] for node in rig["nodes"]}


def test_rigged_sprite_frames_and_guides_have_expected_shape():
    image = Image.new("RGBA", (80, 100), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((30, 5, 50, 25), fill=(220, 40, 40, 255))
    draw.rectangle((35, 22, 45, 65), fill=(40, 150, 220, 255))
    draw.line((38, 60, 25, 95), fill=(255, 255, 255, 255), width=6)
    frames, guides, poses = generate_rigged_animation(image, default_rig("Humanoid"), "Run", 8)
    assert len(frames) == len(guides) == len(poses) == 8
    assert frames[0].size == (80, 100)
    assert guides[0].mode == "RGB"


def test_custom_rig_json_and_validation():
    rig = default_rig("Fish")
    parsed = parse_rig_json(__import__("json").dumps(rig), "Humanoid")
    assert parsed["profile"] == "Fish"
    with pytest.raises(ValueError):
        parse_rig_json('{"nodes": []}', "Humanoid")


def test_wind_animation_returns_loopable_rgba_frames():
    image = Image.new("RGBA", (96, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    d.line((48, 120, 48, 20), fill=(35, 160, 60, 255), width=8)
    d.line((48, 65, 20, 35), fill=(50, 190, 80, 255), width=5)
    frames = generate_wind_frames(image, 12, anchor_x=.5, anchor_y=.94, strength=.06)
    assert len(frames) == 12
    assert all(f.mode == "RGBA" and f.size == image.size for f in frames)


def test_loop_seam_correction_reduces_seam_without_duplicate_endpoint():
    frames = [Image.new("RGBA", (12, 12), (i * 20, 10, 20, 255)) for i in range(8)]
    corrected = correct_loop_seam(frames, blend_frames=3)
    assert len(corrected) == len(frames)
    assert seam_error(corrected) < seam_error(frames)
    assert corrected[0].getpixel((0, 0)) == frames[0].getpixel((0, 0))
    assert corrected[-1].getpixel((0, 0)) != corrected[0].getpixel((0, 0))


def test_temporal_normals_preserve_count_and_normalized_encoding():
    colors = [Image.new("RGBA", (24, 24), (100, 100, 100, 255)) for _ in range(4)]
    normals = [Image.new("RGBA", (24, 24), (*color, 255)) for color in [(255,128,128),(128,128,255),(255,128,128),(128,128,255)]]
    smoothed = temporal_smooth_normals(colors, normals, strength=.4, loop=True)
    assert len(smoothed) == 4
    assert all(frame.size == (24, 24) for frame in smoothed)
    def adjacent_difference(sequence):
        arrays = [np.asarray(frame, dtype=np.float32)[..., :3] for frame in sequence]
        return float(np.mean([np.abs(arrays[i] - arrays[(i + 1) % len(arrays)]).mean() for i in range(len(arrays))]))
    assert adjacent_difference(smoothed) < adjacent_difference(normals)


def test_motion_analysis_returns_timestamps_for_sequence():
    frames = []
    for i in range(10):
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(image)
        d.ellipse((8 + i * 4, 25, 24 + i * 4, 41), fill=(255, 255, 255, 255))
        frames.append(image)
    cues, report = analyze_motion_events(frames, fps=8, subject_type="Humanoid", action="Run")
    assert len(report["motion_energy"]) == len(frames) - 1
    assert "method" in report
    assert all(c.start_seconds >= 0 for c in cues)


def test_rig_motion_analysis_suggests_pose_timed_footfalls():
    from sonar2d_generator.motion_analysis import analyze_rig_events
    rig = default_rig("Humanoid")
    poses = generate_pose_sequence(rig, "Run / fast locomotion", 16, loop=True)
    cues, report = analyze_rig_events(poses, rig, fps=8, loop=True)
    assert report["method"] == "Known rig joint trajectories"
    assert len(cues) > 0
    assert all(c.source == "rig_pose" for c in cues)
    assert all(c.event_type == "footfall" for c in cues)


def test_custom_pose_keyframes_interpolate_named_angles():
    import json
    rig = default_rig("Humanoid")
    custom = json.dumps({"keyframes": [
        {"frame": 0, "angles": {"left_hip": 0}},
        {"frame": 4, "angles": {"left_hip": 40}},
    ]})
    poses = generate_pose_sequence(rig, "Idle", 5, loop=False, custom_pose_json=custom)
    assert len(poses) == 5
    assert poses[0]["left_knee"] != poses[4]["left_knee"]


def test_reconstruction_mask_is_read_from_editor_alpha_layer():
    from sonar2d_generator.reconstruction import mask_from_editor
    background = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    layer = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    ImageDraw.Draw(layer).rectangle((10, 12, 20, 24), fill=(255, 0, 255, 255))
    mask = mask_from_editor({"background": background, "layers": [layer], "composite": background})
    assert mask.size == (40, 40)
    assert mask.getpixel((15, 18)) > 200
    assert mask.getpixel((2, 2)) == 0


def test_reconstruction_mask_rejects_empty_paint_layer():
    from sonar2d_generator.reconstruction import mask_from_editor
    empty = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="No painted"):
        mask_from_editor({"background": empty, "layers": [empty], "composite": empty})


def test_reconstruction_creates_missing_part_under_original_sprite():
    from types import SimpleNamespace
    from sonar2d_generator.reconstruction import reconstruct_hidden_parts

    class FakeInpaint:
        def __call__(self, **kwargs):
            # Model-generated red content throughout the image; the helper should
            # keep it only inside the painted area and composite the source on top.
            return SimpleNamespace(images=[Image.new("RGB", kwargs["image"].size, (240, 20, 20))])

    source = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(source).rectangle((8, 8, 28, 55), fill=(20, 60, 220, 255))
    mask = Image.new("L", source.size, 0)
    ImageDraw.Draw(mask).rectangle((32, 18, 52, 48), fill=255)
    completed, part_layer, report = reconstruct_hidden_parts(
        source, mask, "a matching missing blue armored forearm", pipeline=FakeInpaint(),
        composite_mode="Behind original (transparent sprite)", max_side=256,
    )
    assert completed.size == source.size
    assert part_layer.getpixel((40, 32))[3] > 0
    assert completed.getpixel((16, 20)) == (20, 60, 220, 255)
    assert completed.getpixel((40, 32))[0] > 150
    assert report["model_id"]
    assert report["interpretation"].startswith("AI-generated plausible")


def test_reconstruction_replace_mode_overlays_masked_pixels():
    from types import SimpleNamespace
    from sonar2d_generator.reconstruction import reconstruct_hidden_parts

    class FakeInpaint:
        def __call__(self, **kwargs):
            return SimpleNamespace(images=[Image.new("RGB", kwargs["image"].size, (250, 10, 10))])

    source = Image.new("RGBA", (64, 64), (10, 20, 30, 255))
    mask = Image.new("L", source.size, 0)
    ImageDraw.Draw(mask).rectangle((20, 20, 40, 40), fill=255)
    completed, _, report = reconstruct_hidden_parts(
        source, mask, "red repaired surface", pipeline=FakeInpaint(),
        composite_mode="Replace masked region", max_side=256,
    )
    assert completed.getpixel((30, 30))[0] > 200
    assert completed.getpixel((2, 2)) == (10, 20, 30, 255)
    assert report["composite_mode"] == "Replace masked region"


def test_reconstruction_behind_mode_requires_transparency():
    from sonar2d_generator.reconstruction import reconstruct_hidden_parts
    source = Image.new("RGBA", (64, 64), (10, 20, 30, 255))
    mask = Image.new("L", source.size, 0)
    ImageDraw.Draw(mask).rectangle((20, 20, 40, 40), fill=255)
    with pytest.raises(ValueError, match="transparent PNG"):
        reconstruct_hidden_parts(
            source, mask, "missing tail segment", pipeline=object(),
            composite_mode="Behind original (transparent sprite)", max_side=256,
        )


def test_idle_humanoid_keeps_both_feet_fixed_while_upper_body_can_breathe():
    from sonar2d_generator.rigs import fit_rig_coordinates_to_canvas
    source_rig = default_rig("Humanoid")
    rig = fit_rig_coordinates_to_canvas(source_rig, (1236, 1273), (512, 768))
    base = {node["name"]: (node["x"], node["y"]) for node in rig["nodes"]}
    poses = generate_pose_sequence(rig, "Idle / subtle motion", 16, loop=True)
    for side in ("left", "right"):
        for joint in ("ankle", "toe"):
            name = f"{side}_{joint}"
            assert all(pose[name] == pytest.approx(base[name], abs=1e-10) for pose in poses)
    # The idle remains alive: the pelvis moves slightly for breathing.
    assert any(np.linalg.norm(np.subtract(pose["pelvis"], base["pelvis"])) > 1e-4 for pose in poses)


def test_walk_run_stance_foot_is_pinned_to_its_ground_anchor():
    from sonar2d_generator.rigs import fit_rig_coordinates_to_canvas
    rig = fit_rig_coordinates_to_canvas(default_rig("Humanoid"), (1236, 1273), (512, 768))
    base = {node["name"]: (node["x"], node["y"]) for node in rig["nodes"]}
    poses = generate_pose_sequence(rig, "Run / fast locomotion", 16, loop=True)
    # At phase pi the left leg is in its stance half-cycle.
    assert poses[8]["left_ankle"] == pytest.approx(base["left_ankle"], abs=1e-10)
    assert poses[8]["left_toe"] == pytest.approx(base["left_toe"], abs=1e-10)
    # At phase zero the right leg is in stance.
    assert poses[0]["right_ankle"] == pytest.approx(base["right_ankle"], abs=1e-10)
    assert poses[0]["right_toe"] == pytest.approx(base["right_toe"], abs=1e-10)


def test_custom_keyframes_override_automatic_foot_contact_lock():
    import json
    from sonar2d_generator.rigs import fit_rig_coordinates_to_canvas
    rig = fit_rig_coordinates_to_canvas(default_rig("Humanoid"), (1236, 1273), (512, 768))
    custom = json.dumps({"keyframes": [
        {"frame": 0, "angles": {"left_hip": 0}},
        {"frame": 4, "angles": {"left_hip": 40}},
    ]})
    poses = generate_pose_sequence(rig, "Idle", 5, loop=False, custom_pose_json=custom)
    assert poses[0]["left_knee"] != poses[4]["left_knee"]


def test_loop_correction_uses_motion_compensated_warp_for_translated_subject():
    from sonar2d_generator.looping import correct_loop_seam_with_report

    def frame_at(x):
        image = Image.new("RGBA", (96, 64), (0, 0, 0, 0))
        ImageDraw.Draw(image).ellipse((x - 8, 22, x + 8, 42), fill=(230, 80, 30, 255))
        return image

    frames = [frame_at(20), frame_at(22), frame_at(25), frame_at(28), frame_at(31)]
    corrected, report = correct_loop_seam_with_report(frames, blend_frames=3)
    assert len(corrected) == len(frames)
    assert corrected[0].tobytes() == frames[0].tobytes()
    assert report.applied is True
    assert "optical-flow" in report.method
    assert report.seam_error_after < report.seam_error_before


def test_loop_correction_never_overwrites_protected_final_keyframe():
    from sonar2d_generator.looping import correct_loop_seam_with_report

    frames = [Image.new("RGBA", (48, 48), (i * 50, 20, 30, 255)) for i in range(5)]
    corrected, report = correct_loop_seam_with_report(frames, blend_frames=3, protected_indices=(4,))
    assert corrected[-1].tobytes() == frames[-1].tobytes()
    assert corrected[0].tobytes() == frames[0].tobytes()
    assert report.applied is False
    assert report.reason == "final_keyframe_protected_loop_endpoint_may_remain_open"
