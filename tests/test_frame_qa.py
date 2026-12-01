# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

from PIL import Image, ImageDraw
from sonar2d_generator.frame_qa import analyze_animation_frames


def _frame(x, size=(96, 96)):
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle((x, 25, x + 20, 70), fill=(200, 70, 60, 255))
    return im


def test_frame_qa_detects_static_sequence():
    frames = [_frame(20) for _ in range(8)]
    report = analyze_animation_frames(frames, loop=True)
    assert any("nearly static" in warning for warning in report["warnings"])
    assert report["frame_count"] == 8


def test_frame_qa_detects_missing_subject_frame():
    frames = [_frame(15), Image.new("RGBA", (96, 96), (0, 0, 0, 0)), _frame(35)]
    report = analyze_animation_frames(frames, loop=False)
    assert any("empty or missing-subject" in warning for warning in report["warnings"])


def test_frame_qa_reports_loop_seam():
    frames = [_frame(5), _frame(25), _frame(45), _frame(70)]
    report = analyze_animation_frames(frames, loop=True)
    assert report["loop_seam"] is not None
    assert any("Loop seam" in warning for warning in report["warnings"])


def test_frame_qa_accepts_variable_transparency_and_reports_canvas():
    frames = [_frame(10), _frame(14), _frame(18)]
    report = analyze_animation_frames(frames, loop=False)
    assert report["canvas_sizes"] == [[96, 96]]
    assert report["score_scope"].startswith("Technical")


def test_frame_qa_reports_different_canvas_sizes_without_crashing():
    frames = [_frame(10, (96, 96)), _frame(18, (128, 96)), _frame(25, (96, 96))]
    report = analyze_animation_frames(frames, loop=True)
    assert report["canvas_sizes"] == [[96, 96], [128, 96]]
    assert any("different canvas sizes" in warning for warning in report["warnings"])
    assert report["transitions"][0]["compatible_canvas"] is False
    assert report["loop_seam"]["compatible_canvas"] is True


def test_frame_qa_handles_different_sized_loop_endpoints():
    frames = [_frame(10, (96, 96)), _frame(20, (128, 96))]
    report = analyze_animation_frames(frames, loop=True)
    assert report["loop_seam"]["compatible_canvas"] is False
    assert any("Loop endpoints" in warning for warning in report["warnings"])
