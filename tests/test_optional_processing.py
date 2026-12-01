from PIL import Image

from sonar2d_generator import normals
from sonar2d_generator.optional_processing import estimate_normals_safely


def test_normals_use_marigold_when_available(monkeypatch):
    frames = [Image.new("RGBA", (24, 24), (120, 80, 40, 255))]
    expected = [Image.new("RGBA", (24, 24), (128, 128, 255, 255))]
    monkeypatch.setattr(normals, "estimate_sequence", lambda *_args, **_kwargs: expected)
    monkeypatch.setattr(normals, "unload_normals_pipeline", lambda: None)
    monkeypatch.setattr("sonar2d_generator.optional_processing.is_low_memory_cpu_runtime", lambda **_kwargs: (False, 8.0))
    result, method, warning = estimate_normals_safely(frames)
    assert result is expected
    assert method == "Marigold Normals"
    assert warning is None


def test_normals_fall_back_to_cpu_if_model_unavailable(monkeypatch):
    frames = [Image.new("RGBA", (24, 24), (120, 80, 40, 255)) for _ in range(3)]
    monkeypatch.setattr(normals, "estimate_sequence", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("model unavailable")))
    monkeypatch.setattr(normals, "unload_normals_pipeline", lambda: None)
    monkeypatch.setattr("sonar2d_generator.optional_processing.is_low_memory_cpu_runtime", lambda **_kwargs: (False, 8.0))
    monkeypatch.setattr(normals, "height_gradient_normal_map", lambda frame, strength=2.0, **_kwargs: frame.copy())
    result, method, warning = estimate_normals_safely(frames)
    assert len(result) == len(frames)
    assert method == "CPU height-gradient fallback"
    assert "RuntimeError" in warning
    assert "CPU height-gradient" in warning


def test_low_memory_cpu_runtime_is_detected_without_torch_import(monkeypatch):
    from sonar2d_generator import optional_processing
    monkeypatch.setattr(optional_processing, "available_ram_gib", lambda: 1.0)
    monkeypatch.setattr("sonar2d_generator.runtime.get_compute_mode", lambda: "cpu")
    low, available = optional_processing.is_low_memory_cpu_runtime(minimum_available_gib=5.0)
    assert low is True
    assert available == 1.0


def test_low_memory_skips_large_normals_model_and_uses_cpu(monkeypatch):
    frames = [Image.new("RGBA", (24, 24), (120, 80, 40, 255))]
    monkeypatch.setattr("sonar2d_generator.optional_processing.is_low_memory_cpu_runtime", lambda **_kwargs: (True, 1.1))
    monkeypatch.setattr(normals, "estimate_sequence", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("Marigold should not load")))
    monkeypatch.setattr(normals, "height_gradient_normal_map", lambda frame, strength=2.0, **_kwargs: frame.copy())
    result, method, warning = estimate_normals_safely(frames)
    assert len(result) == 1
    assert method == "CPU height-gradient fallback"
    assert "1.1 GiB" in warning
