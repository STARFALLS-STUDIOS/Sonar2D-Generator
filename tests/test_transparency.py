from types import ModuleType
import sys

import numpy as np
from PIL import Image, ImageDraw

from sonar2d_generator import transparency
from sonar2d_generator.transparency import remove_background, remove_background_with_report


def _reset_rembg(monkeypatch):
    monkeypatch.setattr(transparency, "_SESSION", None)
    monkeypatch.setattr(transparency, "_REMBG_DISABLED", False)
    monkeypatch.setattr(transparency, "_REMBG_FAILURE_NOTE", "")


def _character_on_white(size=(256, 384)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((100, 20, 156, 78), fill=(20, 20, 24))
    draw.polygon([(92, 75), (164, 75), (194, 235), (62, 235)], fill=(40, 30, 45))
    draw.polygon([(105, 225), (150, 225), (138, 365), (110, 365)], fill=(20, 20, 24))
    draw.polygon([(110, 330), (80, 376), (135, 376)], fill=(20, 20, 24))
    return image


def test_background_removal_uses_builtin_cpu_when_rembg_is_missing(monkeypatch):
    _reset_rembg(monkeypatch)
    monkeypatch.delitem(sys.modules, "rembg", raising=False)
    image = _character_on_white()
    result, report = remove_background_with_report(image)
    alpha = np.asarray(result.getchannel("A"))
    assert report.applied
    assert report.method == "opencv-edge-background"
    assert alpha[0, 0] < 20
    assert alpha[180, 128] > 240
    assert np.mean(alpha == 0) > 0.25


def test_background_removal_falls_back_when_rembg_model_setup_fails(monkeypatch):
    _reset_rembg(monkeypatch)
    fake = ModuleType("rembg")

    def fail_session(*_args, **_kwargs):
        raise OSError("model download is unavailable")

    fake.new_session = fail_session
    fake.remove = lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("not available"))
    monkeypatch.setitem(sys.modules, "rembg", fake)
    result, report = remove_background_with_report(_character_on_white())
    assert result.mode == "RGBA"
    assert report.applied
    assert report.method == "opencv-edge-background"
    assert "CPU fallback" in report.message


def test_transparent_source_keeps_existing_alpha_without_loading_optional_model(monkeypatch):
    _reset_rembg(monkeypatch)
    fake = ModuleType("rembg")
    fake.new_session = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not load rembg"))
    monkeypatch.setitem(sys.modules, "rembg", fake)
    image = Image.new("RGBA", (32, 32), (10, 20, 30, 0))
    result, report = remove_background_with_report(image)
    assert result.getchannel("A").getextrema() == (0, 0)
    assert report.method == "existing-alpha"


def test_legacy_remove_background_api_never_requires_rembg(monkeypatch):
    _reset_rembg(monkeypatch)
    monkeypatch.delitem(sys.modules, "rembg", raising=False)
    result = remove_background(_character_on_white())
    assert result.mode == "RGBA"
    assert result.getchannel("A").getextrema()[0] < 255


def test_cpu_matte_reports_and_applies_edge_decontamination(monkeypatch):
    _reset_rembg(monkeypatch)
    monkeypatch.delitem(sys.modules, "rembg", raising=False)
    result, report = remove_background_with_report(_character_on_white())
    assert report.applied
    assert report.edge_decontamination is True
    assert report.matte_quality in {"uniform-border", "review-edges"}
    assert "decontamination" in report.message
    alpha = np.asarray(result.getchannel("A"))
    assert np.any((alpha > 8) & (alpha < 247))
