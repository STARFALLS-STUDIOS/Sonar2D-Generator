# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

from PIL import Image, ImageDraw
import pytest

from sonar2d_generator import wan_backend


def _frame(colour, size=(64, 64)):
    return Image.new("RGBA", size, colour)


def _fake_segment(start, end, prompt, negative_prompt, frame_count, width, height, steps, guidance, seed):
    # Deterministic stand-in for model output; use a visible changing sequence.
    frames = []
    for i in range(7):
        frame = Image.new("RGBA", (width, height), (20 + i * 10, 30, 40, 255))
        frames.append(frame)
    return frames


def test_first_image_only_outputs_exact_count_and_start_anchor(monkeypatch):
    monkeypatch.setattr(wan_backend, "_generate_segment", _fake_segment)
    start = _frame((255, 0, 0, 255))
    frames = wan_backend.generate_video_frames(start, "walk", "", width=64, height=64, num_frames=12, loop=False)
    assert len(frames) == 12
    assert frames[0].getpixel((0, 0)) == (255, 0, 0, 255)


def test_first_last_keyframes_are_preserved_exactly(monkeypatch):
    monkeypatch.setattr(wan_backend, "_generate_segment", _fake_segment)
    start = _frame((255, 0, 0, 255))
    last = _frame((0, 255, 0, 255))
    frames = wan_backend.generate_video_frames(start, "turn", "", width=64, height=64,
                                               num_frames=16, last_image=last, loop=False)
    assert len(frames) == 16
    assert frames[0].getpixel((0, 0)) == (255, 0, 0, 255)
    assert frames[-1].getpixel((0, 0)) == (0, 255, 0, 255)


def test_middle_and_last_are_stitched_at_exact_indices(monkeypatch):
    monkeypatch.setattr(wan_backend, "_generate_segment", _fake_segment)
    start = _frame((255, 0, 0, 255))
    middle = _frame((0, 0, 255, 255))
    last = _frame((0, 255, 0, 255))
    frames = wan_backend.generate_video_frames(start, "vault", "", width=64, height=64,
                                               num_frames=16, middle_image=middle, last_image=last, loop=False)
    assert len(frames) == 16
    assert frames[0].getpixel((0, 0)) == (255, 0, 0, 255)
    assert frames[8].getpixel((0, 0)) == (0, 0, 255, 255)
    assert frames[-1].getpixel((0, 0)) == (0, 255, 0, 255)


def test_loop_without_final_image_omits_closure_sample_without_duplicate_hold(monkeypatch):
    monkeypatch.setattr(wan_backend, "_generate_segment", _fake_segment)
    start = _frame((220, 10, 40, 255))
    frames = wan_backend.generate_video_frames(start, "idle", "", width=64, height=64,
                                               num_frames=12, loop=True)
    assert len(frames) == 12
    assert frames[0].getpixel((0, 0)) == start.getpixel((0, 0))
    assert frames[-1].getpixel((0, 0)) != frames[0].getpixel((0, 0))


def test_video_backend_rejects_non_multiple_of_16_canvas(monkeypatch):
    monkeypatch.setattr(wan_backend, "_generate_segment", _fake_segment)
    with pytest.raises(ValueError, match="multiples of 16"):
        wan_backend.generate_video_frames(_frame((1, 2, 3, 255)), "x", "", width=63, height=64, num_frames=8)


def test_t4_does_not_select_entropack_int8(monkeypatch):
    class FakeTorch:
        __version__ = "2.10.0"

    class FakeQuant:
        def __init__(self, method):
            self.method = method

    monkeypatch.setattr(wan_backend.importlib.util, "find_spec", lambda name: None)
    config, route = wan_backend._select_quantization(FakeTorch(), FakeQuant, (7, 5))
    assert config is None
    assert route == "accelerator_offload_no_quantization"


def test_t4_prefers_bitsandbytes_nf4_when_available(monkeypatch):
    class FakeTorch:
        __version__ = "2.8.0+cu126"

    class FakeQuant:
        def __init__(self, method):
            self.method = method

    monkeypatch.setattr(wan_backend.importlib.util, "find_spec", lambda name: object() if name == "bitsandbytes" else None)
    config, route = wan_backend._select_quantization(FakeTorch(), FakeQuant, (7, 5))
    assert config.method == "bitsandbytes_nf4"
    assert route == "bitsandbytes_nf4"


def test_ampere_can_use_entropack_only_with_required_torch(monkeypatch):
    class FakeTorch:
        __version__ = "2.10.0+cu128"

    class FakeQuant:
        def __init__(self, method):
            self.method = method

    monkeypatch.setattr(wan_backend.importlib.util, "find_spec", lambda name: object() if name == "entropack" else None)
    config, route = wan_backend._select_quantization(FakeTorch(), FakeQuant, (8, 0))
    assert config.method == "entropack_lossy_quant_int8_raw"
    assert route == "entropack_int8"


def test_ampere_with_old_torch_does_not_use_entropack_int8(monkeypatch):
    class FakeTorch:
        __version__ = "2.8.0+cu126"

    class FakeQuant:
        def __init__(self, method):
            self.method = method

    monkeypatch.setattr(wan_backend.importlib.util, "find_spec", lambda name: object() if name == "entropack" else None)
    config, route = wan_backend._select_quantization(FakeTorch(), FakeQuant, (8, 0))
    assert config is None
    assert route == "accelerator_offload_no_quantization"


def test_keyframe_preparation_preserves_aspect_ratio_with_letterbox():
    wide = Image.new("RGBA", (64, 32), (200, 20, 30, 255))
    fitted = wan_backend._fit_model_canvas(wide, 64, 64)
    assert fitted.size == (64, 64)
    assert fitted.getpixel((0, 0)) == (128, 128, 128, 255)
    assert fitted.getpixel((10, 20)) == (200, 20, 30, 255)


def test_wan_cache_uses_the_persistent_app_cache_preference(monkeypatch, tmp_path):
    monkeypatch.delenv("SONAR2D_MODEL_CACHE", raising=False)
    monkeypatch.setenv("SONAR2D_MODEL_CACHE_DIR", str(tmp_path / "custom-cache"))
    assert wan_backend._cache_root() == tmp_path / "custom-cache" / "wan"

def test_wan_cache_environment_override_takes_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("SONAR2D_MODEL_CACHE_DIR", str(tmp_path / "settings-cache"))
    monkeypatch.setenv("SONAR2D_MODEL_CACHE", str(tmp_path / "explicit-wan-cache"))
    assert wan_backend._cache_root() == tmp_path / "explicit-wan-cache"


def test_middle_keyframe_loop_keeps_exact_middle_and_no_duplicate_end(monkeypatch):
    monkeypatch.setattr(wan_backend, "_generate_segment", _fake_segment)
    start = _frame((220, 10, 40, 255))
    middle = _frame((20, 80, 240, 255))
    frames = wan_backend.generate_video_frames(
        start, "walk", "", width=64, height=64, num_frames=12, middle_image=middle, loop=True,
    )
    assert len(frames) == 12
    assert frames[0].getpixel((0, 0)) == start.getpixel((0, 0))
    assert frames[6].getpixel((0, 0)) == middle.getpixel((0, 0))
    assert frames[-1].getpixel((0, 0)) != start.getpixel((0, 0))


def test_accelerator_detection_distinguishes_nvidia_cuda_from_rocm():
    from types import SimpleNamespace

    class FakeCuda:
        def is_available(self):
            return True
        def get_device_properties(self, _index):
            return SimpleNamespace(name="Test GPU", total_memory=8 * 1024 ** 3)
        def get_device_capability(self, _index):
            return (8, 6)
        def is_bf16_supported(self):
            return True

    cuda_torch = SimpleNamespace(
        cuda=FakeCuda(), version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    detected = wan_backend._detect_accelerator(cuda_torch)
    assert detected["kind"] == "cuda"
    assert detected["device"] == "cuda"
    assert detected["nvidia_quantization_allowed"] is True

    rocm_torch = SimpleNamespace(
        cuda=FakeCuda(), version=SimpleNamespace(hip="6.2"),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    detected = wan_backend._detect_accelerator(rocm_torch)
    assert detected["kind"] == "rocm"
    assert detected["device"] == "cuda"  # PyTorch ROCm API namespace
    assert detected["nvidia_quantization_allowed"] is False


def test_accelerator_detection_supports_mps_and_reports_cpu_explicitly():
    from types import SimpleNamespace

    mps_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    assert wan_backend._detect_accelerator(mps_torch)["kind"] == "mps"

    cpu_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    assert wan_backend._detect_accelerator(cpu_torch)["kind"] == "cpu"


def test_ai_pipeline_never_silently_falls_back_to_cpu(monkeypatch):
    from types import SimpleNamespace
    import sys

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(wan_backend, "_PIPELINE", None)
    monkeypatch.setattr(wan_backend, "_PIPELINE_MODEL_ID", None)
    with pytest.raises(RuntimeError, match="will not silently switch.*CPU inference"):
        wan_backend._load_pipeline(wan_backend.MODEL_ID)
