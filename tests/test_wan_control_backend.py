# SPDX-License-Identifier: GPL-3.0-or-later
from types import SimpleNamespace
import sys
import types

from PIL import Image

from sonar2d_generator import wan_control_backend


def test_wan_control_uses_reference_and_pose_video(monkeypatch, tmp_path):
    control_file = tmp_path / "pose.mp4"
    control_file.write_bytes(b"fixture")
    recorded = {}

    class FakeVideoData:
        def __init__(self, path, *, height, width):
            recorded["video"] = (path, height, width)

    fake_diffsynth = types.ModuleType("diffsynth")
    fake_utils = types.ModuleType("diffsynth.utils")
    fake_data = types.ModuleType("diffsynth.utils.data")
    fake_data.VideoData = FakeVideoData
    monkeypatch.setitem(sys.modules, "diffsynth", fake_diffsynth)
    monkeypatch.setitem(sys.modules, "diffsynth.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "diffsynth.utils.data", fake_data)

    class Pipeline:
        def __call__(self, **kwargs):
            recorded.update(kwargs)
            return SimpleNamespace(frames=[[Image.new("RGB", (64, 64), (i * 10, 20, 30)) for i in range(49)]])

    monkeypatch.setattr(wan_control_backend, "_load_pipeline", lambda model_id: (recorded.update(model_id=model_id) or Pipeline()))
    frames = wan_control_backend.generate_control_video_frames(
        Image.new("RGBA", (64, 64), (255, 0, 0, 255)), control_file, "follow pose", "bad hands",
        width=64, height=64, num_frames=12, num_inference_steps=14, guidance_scale=4.5, seed=99,
    )
    assert len(frames) == 12
    assert recorded["model_id"] == wan_control_backend.CONTROL_MODEL_ID
    assert recorded["video"] == (str(control_file), 64, 64)
    assert recorded["reference_image"].size == (64, 64)
    assert recorded["prompt"] == "follow pose"
    assert recorded["num_frames"] == 49
