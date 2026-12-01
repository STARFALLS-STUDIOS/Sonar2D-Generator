from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sonar2d_generator.motion_capture import (
    MotionCaptureConfig,
    _body_local_world,
    _map_body_local_to_primary,
    fuse_dual_views,
    retarget_track_to_keyframes,
    stabilize_landmarks,
    unwrap_angle_sequence,
    _confidence,
    _pick_pose,
)
from sonar2d_generator.rigs import default_rig, generate_pose_sequence


def _sample_landmarks(*, left_elbow_conf=0.95, shift=0.0):
    points = np.zeros((33, 5), dtype=np.float32)
    coords = {
        0: (.50, .12),
        11: (.40, .30), 12: (.60, .30),
        13: (.31 + shift, .46), 14: (.69, .46),
        15: (.28 + shift, .61), 16: (.72, .61),
        23: (.44 + shift, .57), 24: (.56 + shift, .57),
        25: (.42, .74), 26: (.58, .74),
        27: (.41, .91), 28: (.59, .91),
        31: (.45, .94), 32: (.63, .94),
    }
    for index, (x, y) in coords.items():
        confidence = left_elbow_conf if index in (13, 15) else .95
        points[index] = [x, y, 0.0, confidence, confidence]
    return points


def _world_from_image(points):
    # Synthetic meter-like world points arranged with the hips as origin.
    world = np.zeros((33, 5), dtype=np.float32)
    hip = (points[23, :3] + points[24, :3]) * .5
    shoulder = (points[11, :3] + points[12, :3]) * .5
    for i in range(33):
        x = (points[i, 0] - .5) * 0.5
        y = (points[i, 1] - .57) * 1.0
        world[i] = [x, y, 0.0, points[i, 3], points[i, 4]]
    return world


def _sample(index, points, world=None):
    return {
        "frame": index,
        "timestamp_ms": index * 80,
        "width": 1280,
        "height": 720,
        "landmarks": points.tolist(),
        "world_landmarks": (world if world is not None else _world_from_image(points)).tolist(),
    }


def test_motion_capture_config_validates_limits():
    assert MotionCaptureConfig().validate().sample_fps == 12
    with pytest.raises(ValueError):
        MotionCaptureConfig(sample_fps=60).validate()
    with pytest.raises(ValueError):
        MotionCaptureConfig(model_variant="Unknown").validate()
    with pytest.raises(ValueError):
        MotionCaptureConfig(secondary_offset_ms=90000).validate()


def test_body_local_world_pose_and_primary_mapping_are_finite():
    image_pose = _sample_landmarks()
    world_pose = _world_from_image(image_pose)
    canonical = _body_local_world(world_pose)
    assert canonical is not None
    assert canonical.shape == (33, 2)
    mapped = _map_body_local_to_primary(canonical, image_pose, 1280, 720)
    assert mapped is not None
    assert mapped.shape == (33, 2)
    assert np.isfinite(mapped).all()


def test_dual_view_confidence_fusion_recovers_occluded_primary_joints():
    primary_points = _sample_landmarks(left_elbow_conf=.05)
    secondary_points = _sample_landmarks(left_elbow_conf=.98, shift=.02)
    primary = {"source": "front.mp4", "sample_fps": 12, "samples": [_sample(0, primary_points)]}
    secondary = {"source": "side.mp4", "sample_fps": 12, "samples": [_sample(0, secondary_points)]}
    result = fuse_dual_views(primary, secondary, MotionCaptureConfig())
    assert result["view_count"] == 2
    assert "not calibrated stereo" in result["fusion_method"]
    assert result["secondary_recovered_joint_samples"] >= 1
    fused = np.asarray(result["samples"][0]["landmarks"])
    assert fused[13, 3] > primary_points[13, 3]
    assert result["samples"][0]["fusion"].startswith("dual-view")


def test_dual_view_sync_offset_rejects_unmatched_secondary_frame():
    primary = {"source": "a.mp4", "sample_fps": 12, "samples": [_sample(0, _sample_landmarks())]}
    secondary_sample = _sample(0, _sample_landmarks())
    secondary_sample["timestamp_ms"] = 4000
    secondary = {"source": "b.mp4", "sample_fps": 12, "samples": [secondary_sample]}
    result = fuse_dual_views(primary, secondary, MotionCaptureConfig(sync_tolerance_ms=30))
    assert result["secondary_recovered_joint_samples"] == 0
    assert "primary-only" in result["samples"][0]["fusion"]


def test_stabilization_interpolates_short_gaps_and_suppresses_isolated_spikes():
    samples = [_sample(i, _sample_landmarks(shift=i * .01)) for i in range(6)]
    missing = np.asarray(samples[2]["landmarks"], dtype=np.float32)
    missing[:, 3:5] = 0.0
    samples[2]["landmarks"] = missing.tolist()
    # A one-frame x-coordinate spike which immediately returns is rejected.
    spike = np.asarray(samples[4]["landmarks"], dtype=np.float32)
    spike[15, 0] = .95
    samples[4]["landmarks"] = spike.tolist()
    result = stabilize_landmarks(samples, min_confidence=.3, smoothing=.0, max_gap_frames=2)
    data = np.asarray([s["landmarks"] for s in result])
    assert data[2, 11, 3] > 0
    assert data[4, 15, 0] < .8


def test_retarget_track_builds_editable_joint_angles_and_root_offsets():
    samples = [_sample(i, _sample_landmarks(shift=i * .012)) for i in range(10)]
    rig = default_rig("Humanoid")
    track = {"samples": samples, "view_count": 1}
    data = retarget_track_to_keyframes(track, rig, frame_count=16, min_confidence=.2)
    assert data["schema"] == "sonar2d.motion-capture.keyframes.v1"
    assert len(data["keyframes"]) == 16
    assert "left_shoulder" in data["keyframes"][0]["angles"]
    assert len(data["keyframes"][0]["root_offset"]) == 2
    assert data["keyframes"][-1]["root_offset"][0] != 0
    # The generated JSON is directly accepted by the existing rig renderer.
    poses = generate_pose_sequence(rig, "Custom", 16, loop=False, custom_pose_json=json.dumps(data))
    assert len(poses) == 16
    assert poses[-1]["pelvis"][0] > poses[0]["pelvis"][0]


def test_retarget_refuses_non_humanoid_and_empty_tracks():
    with pytest.raises(ValueError, match="Humanoid"):
        retarget_track_to_keyframes({"samples": [_sample(0, _sample_landmarks())] * 2}, default_rig("Quadruped"))
    with pytest.raises(ValueError, match="two valid samples"):
        retarget_track_to_keyframes({"samples": []}, default_rig("Humanoid"))


def test_custom_root_offset_is_validated_and_interpolated():
    rig = default_rig("Humanoid")
    custom = {
        "keyframes": [
            {"frame": 0, "angles": {}, "root_offset": [0, 0]},
            {"frame": 3, "angles": {}, "root_offset": [.12, -.04]},
        ]
    }
    poses = generate_pose_sequence(rig, "Custom", 4, loop=False, custom_pose_json=json.dumps(custom))
    assert poses[-1]["pelvis"][0] == pytest.approx(.62)
    assert poses[-1]["pelvis"][1] == pytest.approx(.52)
    bad = {"keyframes": [{"frame": 0, "angles": {}, "root_offset": [3, 0]}]}
    with pytest.raises(ValueError, match="within -1 to 1"):
        generate_pose_sequence(rig, "Custom", 4, custom_pose_json=json.dumps(bad))


def test_motion_capture_module_does_not_import_mediapipe_at_module_import():
    import sys
    assert "mediapipe" not in sys.modules


def test_angle_unwrapping_uses_short_path_across_180_degrees():
    values = unwrap_angle_sequence([170.0, 179.0, -179.0, -170.0])
    assert values == pytest.approx([170.0, 179.0, 181.0, 190.0])
    assert max(abs(b - a) for a, b in zip(values, values[1:])) < 20


def test_stabilization_rejects_non_monotonic_timestamps():
    samples = [_sample(0, _sample_landmarks()), _sample(1, _sample_landmarks())]
    samples[1]["timestamp_ms"] = samples[0]["timestamp_ms"]
    with pytest.raises(ValueError, match="strictly increasing"):
        stabilize_landmarks(samples)


def test_landmark_confidence_sanitizes_nan_and_infinite_values():
    points = _sample_landmarks()
    points[13, 3] = np.nan
    points[14, 4] = np.inf
    confidence = _confidence(points)
    assert confidence[13] == 0
    assert confidence[14] == 0
    assert np.isfinite(confidence).all()


def test_pose_selection_prefers_previous_person_when_two_are_visible():
    from types import SimpleNamespace

    first = _sample_landmarks()
    second = _sample_landmarks(shift=.32)
    def objects(points):
        return [SimpleNamespace(x=float(x), y=float(y), z=float(z), visibility=float(v), presence=float(p))
                for x, y, z, v, p in points]
    result = SimpleNamespace(
        pose_landmarks=[objects(first), objects(second)],
        pose_world_landmarks=[objects(_world_from_image(first)), objects(_world_from_image(second))],
    )
    selected, _world = _pick_pose(result, previous_center=(.82, .57))
    assert selected[23, 0] == pytest.approx(second[23, 0])


def test_motion_capture_refuses_same_file_as_both_camera_angles(tmp_path):
    from sonar2d_generator.motion_capture import analyze_motion_capture
    path = tmp_path / "same.mp4"
    path.write_bytes(b"not a valid video, but identity is checked first")
    with pytest.raises(ValueError, match="two different video files"):
        analyze_motion_capture(path, secondary_video=path, output_dir=tmp_path / "out")


def test_motion_capture_model_cache_uses_the_shared_runtime_cache(tmp_path, monkeypatch):
    from sonar2d_generator.motion_capture import _cache_model_dir
    from sonar2d_generator.runtime import set_runtime_preferences
    import os
    monkeypatch.setenv("SONAR2D_LOCAL_MODE", "1")
    monkeypatch.setenv("SONAR2D_SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.delenv("SONAR2D_MODEL_CACHE_DIR", raising=False)
    custom = tmp_path / "studio-models"
    set_runtime_preferences("CPU", custom)
    assert _cache_model_dir() == custom / "mediapipe"


def test_video_scanner_handles_streamed_frames_and_finalizes_preview(tmp_path, monkeypatch):
    import sys
    import types
    import cv2
    from sonar2d_generator.motion_capture import _scan_video

    source = tmp_path / "phone.mp4"
    source.write_bytes(b"mock video container")
    frame = np.zeros((72, 96, 3), dtype=np.uint8)

    class FakeCapture:
        def __init__(self, _path):
            self.index = 0
            self.released = False
        def isOpened(self):
            return True
        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 12
            if prop == cv2.CAP_PROP_POS_MSEC:
                return self.index * 1000.0 / 30.0
            return 0.0
        def read(self):
            if self.index >= 12:
                return False, None
            self.index += 1
            return True, frame.copy()
        def release(self):
            self.released = True

    class FakeWriter:
        last = None
        def __init__(self, path, _fourcc, _fps, _size):
            self.path = Path(path)
            self.opened = True
            self.frames = 0
            FakeWriter.last = self
        def isOpened(self):
            return self.opened
        def write(self, _frame):
            self.frames += 1
        def release(self):
            self.path.write_bytes(b"fake-mp4-preview")

    class FakeLandmarker:
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False
        def detect_for_video(self, _image, _timestamp):
            return types.SimpleNamespace(
                pose_landmarks=[[
                    types.SimpleNamespace(x=float(x), y=float(y), z=0.0, visibility=.95, presence=.95)
                    for x, y, *_ in _sample_landmarks()
                ]],
                pose_world_landmarks=[[
                    types.SimpleNamespace(x=float(x), y=float(y), z=0.0, visibility=.95, presence=.95)
                    for x, y, *_ in _world_from_image(_sample_landmarks())
                ]],
            )

    class FakeLandmarkerFactory:
        @staticmethod
        def create_from_options(_options):
            return FakeLandmarker()

    mp = types.ModuleType("mediapipe")
    mp.ImageFormat = types.SimpleNamespace(SRGB=1)
    mp.Image = lambda image_format, data: types.SimpleNamespace(image_format=image_format, data=data)
    tasks = types.ModuleType("mediapipe.tasks")
    python_module = types.ModuleType("mediapipe.tasks.python")
    python_module.BaseOptions = lambda model_asset_path: types.SimpleNamespace(model_asset_path=model_asset_path)
    vision = types.ModuleType("mediapipe.tasks.python.vision")
    vision.RunningMode = types.SimpleNamespace(VIDEO="VIDEO")
    vision.PoseLandmarkerOptions = lambda **kwargs: kwargs
    vision.PoseLandmarker = FakeLandmarkerFactory
    python_module.vision = vision
    tasks.python = python_module
    mp.tasks = tasks
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", python_module)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", vision)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(cv2, "VideoWriter", FakeWriter)
    monkeypatch.setattr(cv2, "VideoWriter_fourcc", lambda *_args: 0)
    preview = tmp_path / "preview.mp4"
    result = _scan_video(source, MotionCaptureConfig(sample_fps=10, max_frames=20), tmp_path / "pose.task", preview)
    assert result["sample_count"] >= 3
    timestamps = [sample["timestamp_ms"] for sample in result["samples"]]
    assert all(b > a for a, b in zip(timestamps, timestamps[1:]))
    assert preview.is_file()
    assert preview.with_suffix(".png").is_file()
    assert not preview.with_name(preview.stem + ".partial" + preview.suffix).exists()
    assert FakeWriter.last.frames == result["sample_count"]


def test_landmark_array_marks_nonfinite_points_as_missing():
    from types import SimpleNamespace
    from sonar2d_generator.motion_capture import _landmarks_to_array
    result = [SimpleNamespace(x=float("nan"), y=.2, z=0.0, visibility=.9, presence=.9)]
    points = _landmarks_to_array(result)
    assert np.isfinite(points).all()
    assert points[0, 3] == 0
    assert points[0, 4] == 0


def test_body_local_world_rejects_nonfinite_torso_landmarks():
    world = _world_from_image(_sample_landmarks())
    world[11, 0] = np.nan
    assert _body_local_world(world) is None


def test_loop_retarget_corrects_joint_and_root_seam_without_replacing_first_pose():
    samples = [_sample(i, _sample_landmarks(shift=i * .012)) for i in range(10)]
    rig = default_rig("Humanoid")
    plain = retarget_track_to_keyframes({"samples": samples}, rig, frame_count=16, min_confidence=.2)
    looped = retarget_track_to_keyframes(
        {"samples": samples}, rig, frame_count=16, min_confidence=.2,
        loop=True, loop_blend_frames=5,
    )
    report = looped["loop_correction"]
    assert report["enabled"] and report["applied"]
    assert looped["keyframes"][0] == plain["keyframes"][0]
    assert report["root_error_after"] < report["root_error_before"]
    assert looped["keyframes"][-1]["root_offset"] != looped["keyframes"][0]["root_offset"]


def test_pose_control_renderer_tracks_rescaled_keyframes():
    from sonar2d_generator.mocap_control import render_pose_control_frames, _rescale_keyframe_timeline
    rig = default_rig("Humanoid")
    keyframes = {
        "frame_count": 4,
        "keyframes": [
            {"frame": 0, "angles": {"left_shoulder": -15}, "root_offset": [0, 0]},
            {"frame": 3, "angles": {"left_shoulder": 35}, "root_offset": [.02, 0]},
        ],
    }
    scaled = _rescale_keyframe_timeline(keyframes, 49)
    assert scaled["keyframes"][-1]["frame"] == 48
    frames = render_pose_control_frames(rig, keyframes, width=256, height=384, frame_count=49, loop=True)
    assert len(frames) == 49
    assert all(frame.size == (256, 384) and frame.mode == "RGB" for frame in frames)
    assert len({frame.tobytes() for frame in frames}) > 1
