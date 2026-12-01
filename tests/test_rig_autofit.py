from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from sonar2d_generator.rig_autofit import (
    auto_rig_from_image,
    fit_template_to_image,
    map_pose_landmarks_to_rig,
)
from sonar2d_generator.rigs import default_rig, validate_rig


def _transparent_humanoid():
    image = Image.new("RGBA", (240, 400), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((88, 25, 152, 95), fill=(210, 180, 150, 255))
    draw.rounded_rectangle((82, 92, 158, 230), radius=24, fill=(40, 100, 180, 255))
    draw.line((90, 120, 30, 210), fill=(210, 180, 150, 255), width=20)
    draw.line((150, 120, 210, 210), fill=(210, 180, 150, 255), width=20)
    draw.line((105, 220, 82, 355), fill=(35, 35, 40, 255), width=24)
    draw.line((135, 220, 160, 355), fill=(35, 35, 40, 255), width=24)
    return image


def test_fit_template_uses_alpha_bounds_and_keeps_normalized_coordinates():
    image = _transparent_humanoid()
    rig = fit_template_to_image(image, "Humanoid")
    assert rig["auto_rig"]["method"] in {"profile-template-fit", "stylized-humanoid-silhouette-fit"}
    assert all(0.0 <= node["x"] <= 1.0 and 0.0 <= node["y"] <= 1.0 for node in rig["nodes"])
    # Content is inset in this test image, so the default pelvis is inset too.
    pelvis = next(n for n in rig["nodes"] if n["name"] == "pelvis")
    assert 0.30 < pelvis["x"] < 0.70
    assert 0.30 < pelvis["y"] < 0.80


def test_stylized_artwork_prefers_silhouette_fit_over_pose_model(monkeypatch):
    import sonar2d_generator.rig_autofit as module

    def should_not_run(*args, **kwargs):
        raise AssertionError("A clean stylized silhouette should be fitted before optional MediaPipe inference.")

    monkeypatch.setattr(module, "_auto_humanoid_from_mediapipe", should_not_run)
    rig, report = auto_rig_from_image(_transparent_humanoid(), "Humanoid")
    assert report["method"] == "stylized-humanoid-silhouette-fit"
    assert report["review_required"] is True
    assert rig["auto_rig"]["method"] == report["method"]
    assert validate_rig(rig)


def test_auto_rig_preserves_generic_fit_report_when_mediapipe_is_unavailable(monkeypatch):
    import sonar2d_generator.rig_autofit as module

    base = default_rig("Humanoid")
    base["auto_rig"] = {"method": "profile-template-fit", "bounds": [0.1, 0.1, 0.9, 0.95]}
    monkeypatch.setattr(module, "fit_template_to_image", lambda *_args, **_kwargs: base)

    def unavailable(*args, **kwargs):
        raise RuntimeError("No useful full-body landmarks")

    monkeypatch.setattr(module, "_auto_humanoid_from_mediapipe", unavailable)
    rig, report = auto_rig_from_image(_transparent_humanoid(), "Humanoid")
    assert report["method"] == "profile-template-fit"
    assert "warning" in report
    assert report["bounds"] == [0.1, 0.1, 0.9, 0.95]
    assert validate_rig(rig)


def test_auto_rig_non_humanoid_profiles_use_fitted_profile_template():
    for profile in ("Quadruped", "Six-legged insect", "Serpent", "Fish", "Bird", "Plant / grass", "Hinged prop"):
        rig, report = auto_rig_from_image(_transparent_humanoid(), profile)
        assert rig["profile"] == profile
        assert report["method"] == "profile-template-fit"
        assert all(0 <= n["x"] <= 1 and 0 <= n["y"] <= 1 for n in rig["nodes"])


def test_pose_landmark_mapping_sets_humanoid_joints_and_coordinates():
    landmarks = [SimpleNamespace(x=.5, y=.5, visibility=1.0, presence=1.0) for _ in range(33)]
    values = {
        0: (.50, .12), 7: (.46, .14), 8: (.54, .14),
        11: (.39, .30), 12: (.61, .30),
        13: (.30, .43), 14: (.70, .43), 15: (.24, .56), 16: (.76, .56),
        23: (.44, .58), 24: (.56, .58),
        25: (.42, .76), 26: (.58, .76), 27: (.40, .91), 28: (.60, .91),
        31: (.43, .94), 32: (.63, .94),
    }
    for index, (x, y) in values.items():
        landmarks[index] = SimpleNamespace(x=x, y=y, visibility=.95, presence=.95)
    rig, report = map_pose_landmarks_to_rig(landmarks, default_rig("Humanoid"))
    assert report["method"] == "mediapipe-pose-landmarker"
    assert report["landmarks_used"] >= 15
    nodes = {n["name"]: n for n in rig["nodes"]}
    assert nodes["left_shoulder"]["x"] == pytest.approx(.39)
    assert nodes["right_knee"]["y"] == pytest.approx(.76)
    assert nodes["pelvis"]["x"] == pytest.approx(.50)
    assert nodes["head"]["y"] < nodes["chest"]["y"]


def test_pose_mapping_rejects_insufficient_landmarks():
    landmarks = [SimpleNamespace(x=.5, y=.5, visibility=0.0, presence=0.0) for _ in range(33)]
    with pytest.raises(RuntimeError, match="useful joints"):
        map_pose_landmarks_to_rig(landmarks, default_rig("Humanoid"))


def test_visual_editor_is_default_and_json_is_an_explicit_advanced_toggle():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert "GTKRigEditor(Gtk" in source
    assert 'Advanced: edit rig as JSON' in source
    assert 'self.mocap_rig_editor.widget.set_visible(not text_mode)' in source
    assert 'self.anim_rig_editor.widget.set_visible(not text_mode)' in source
    assert 'Auto-rig from character image' in source
    assert 'Visual rider-seat editor' in (Path(__file__).resolve().parents[1] / "sonar2d_generator" / "gtk_rig_editor.py").read_text(encoding="utf-8")


def test_rig_coordinates_follow_pil_contain_fit_for_portrait_to_tall_canvas():
    from sonar2d_generator.rigs import fit_rig_coordinates_to_canvas
    rig = default_rig("Humanoid")
    source = {node["name"]: (node["x"], node["y"]) for node in rig["nodes"]}
    fitted = fit_rig_coordinates_to_canvas(rig, (1236, 1273), (512, 768))
    nodes = {node["name"]: node for node in fitted["nodes"]}
    assert nodes["head"]["y"] > source["head"][1]
    assert nodes["pelvis"]["y"] < source["pelvis"][1]
    assert nodes["left_ankle"]["y"] < source["left_ankle"][1]
    assert fitted["coordinate_space"] == "normalized-output-canvas"
    assert fitted["canvas_fit_transform"]["offset"][1] > 0


def test_rig_canvas_transform_is_idempotent_and_does_not_mutate_editor_rig():
    from sonar2d_generator.rigs import fit_rig_coordinates_to_canvas
    rig = default_rig("Humanoid")
    original = [(node["x"], node["y"]) for node in rig["nodes"]]
    first = fit_rig_coordinates_to_canvas(rig, (1236, 1273), (512, 768))
    second = fit_rig_coordinates_to_canvas(first, (1236, 1273), (512, 768))
    assert [(node["x"], node["y"]) for node in rig["nodes"]] == original
    for a, b in zip(first["nodes"], second["nodes"]):
        assert a["x"] == pytest.approx(b["x"])
        assert a["y"] == pytest.approx(b["y"])
