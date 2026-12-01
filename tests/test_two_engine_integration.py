# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

"""Regression coverage for the two user-facing animation workflows."""
from __future__ import annotations

import importlib
import json
import os
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw


def _app(monkeypatch):
    monkeypatch.setenv("SONAR2D_SKIP_GRADIO_UI", "1")
    import app
    return importlib.reload(app)


def test_keyframe_anchors_are_restored_exactly(monkeypatch):
    app = _app(monkeypatch)
    start = Image.new("RGBA", (24, 24), (255, 0, 0, 255))
    middle = Image.new("RGBA", (24, 24), (0, 255, 0, 255))
    final = Image.new("RGBA", (24, 24), (0, 0, 255, 255))
    generated = [Image.new("RGBA", (24, 24), (i, i, i, 255)) for i in range(9)]
    result = app._apply_keyframe_anchors(generated, start, middle, final, loop=False)
    assert result[0].tobytes() == start.tobytes()
    assert result[4].tobytes() == middle.tobytes()
    assert result[-1].tobytes() == final.tobytes()


def test_gradio_visibility_has_a_distinct_manual_parts_workflow(monkeypatch):
    app = _app(monkeypatch)
    modes = {
        "AI image-to-video": (True, False, True),
        "Layered skeletal animation": (False, True, False),
        "Pose-guided 2D rig": (True, False, False),
        "Grass / foliage wind simulation": (True, False, False),
        "Mount / multi-rider composition": (True, False, False),
    }
    for mode, expected in modes.items():
        updates = app._animation_mode_visibility(mode)
        assert len(updates) == 17
        visible = [item.get("visible") for item in updates]
        assert (visible[0], visible[2], visible[12]) == expected
        expected_prompts = mode != "Grass / foliage wind simulation"
        assert (visible[14], visible[15], visible[16]) == (
            mode == "AI image-to-video", expected_prompts, expected_prompts,
        )
        assert visible[6] == (mode in ("AI image-to-video", "Pose-guided 2D rig"))


def test_gtk_builder_accepts_manual_parts_without_a_flattened_sprite(monkeypatch):
    monkeypatch.setenv("SONAR2D_SKIP_GRADIO_UI", "1")
    from sonar2d_generator.gtk_app import build_sprite_generation_kwargs

    result = build_sprite_generation_kwargs(None, {
        "animation_mode": "Layered skeletal animation",
        "part_files": ["parts.zip"],
        "part_manifest_text": '{"parts": []}',
        "subject_type": "Humanoid",
        "action": "Walk / crawl",
        "inference_steps": 20,
        "seed": 77,
    })
    assert result["image"] is None
    assert result["part_files"] == ["parts.zip"]
    assert result["part_manifest_text"] == '{"parts": []}'
    assert result["inference_steps"] == 20
    assert result["seed"] == 77


def test_gtk_job_loads_middle_and_final_keyframe_images(monkeypatch, tmp_path):
    app = _app(monkeypatch)
    from sonar2d_generator import gtk_app

    start = tmp_path / "start.png"
    middle = tmp_path / "middle.png"
    final = tmp_path / "final.png"
    Image.new("RGBA", (16, 16), (200, 10, 10, 255)).save(start)
    Image.new("RGBA", (16, 16), (10, 200, 10, 255)).save(middle)
    Image.new("RGBA", (16, 16), (10, 10, 200, 255)).save(final)
    captured = {}

    def fake_run_generation(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(app, "run_generation", fake_run_generation)
    result = gtk_app._run_sprite_job(str(start), {
        "animation_mode": "AI image-to-video",
        "middle_image_path": str(middle),
        "final_image_path": str(final),
        "frame_count": 8,
        "action": "Walk / crawl",
    }, lambda *_args, **_kwargs: None)
    assert result == "ok"
    assert captured["middle_image"].getpixel((0, 0)) == (10, 200, 10, 255)
    assert captured["final_image"].getpixel((0, 0)) == (10, 10, 200, 255)


def test_manual_parts_export_end_to_end_without_ai_or_source_sprite(monkeypatch, tmp_path):
    app = _app(monkeypatch)
    from sonar2d_generator.gtk_app import build_sprite_generation_kwargs
    from sonar2d_generator.part_animation import ANATOMY_TEMPLATES
    from sonar2d_generator.rigs import default_rig

    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    filenames = []
    names = list(ANATOMY_TEMPLATES["Humanoid"])
    for index, name in enumerate(names):
        image = Image.new("RGBA", (128, 160), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        x = 8 + (index % 5) * 20
        y = 12 + (index // 5) * 35
        draw.rectangle((x, y, min(126, x + 12), min(158, y + 20)), fill=(40 + index * 10, 90, 160, 255))
        path = parts_dir / f"{name}.png"
        image.save(path)
        filenames.append(str(path))

    app.OUTPUTS = tmp_path / "out"
    kwargs = build_sprite_generation_kwargs(None, {
        "animation_mode": "Layered skeletal animation",
        "part_files": filenames,
        "subject_type": "Humanoid",
        "rig_profile": "Humanoid",
        "action": "Walk / crawl",
        "frame_count": 4,
        "columns": 2,
        "fps": 8,
    })
    kwargs.update({
        "width": 128,
        "height": 160,
        "num_frames": 4,
        "rig_json_text": json.dumps(default_rig("Humanoid")),
        "remove_bg": False,
        "create_normals": False,
        "make_sound": False,
        "correct_loop": False,
        "progress": lambda *_args, **_kwargs: None,
    })
    result = app.run_generation(**kwargs)
    status, gif, color_sheet, normal_sheet, video, audio, pose_sheet, cues, archive, *_ = result
    assert "artist-supplied" in status.lower()
    assert Path(color_sheet).is_file()
    assert Path(gif).is_file()
    assert Path(archive).is_file()
    with zipfile.ZipFile(archive) as bundle:
        names_in_archive = bundle.namelist()
    source_parts = [name for name in names_in_archive if name.startswith("character_parts/source/") and name.endswith(".png")]
    animated_parts = [name for name in names_in_archive if name.startswith("character_parts/animated/") and name.endswith(".png")]
    part_sheets = [name for name in names_in_archive if name.startswith("character_parts/sprite_sheets/") and name.endswith(".png")]
    assert len(source_parts) == 14
    assert len(animated_parts) == 14 * 4
    assert len(part_sheets) == 14
    assert "character_parts/parts_manifest.json" in names_in_archive
    assert "frame_quality_report.json" in names_in_archive
