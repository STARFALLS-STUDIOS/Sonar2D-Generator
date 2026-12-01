from __future__ import annotations

import sys
from types import SimpleNamespace

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


import numpy as np
import pytest
from PIL import Image

from sonar2d_generator import runtime


class _FakeDevice:
    name = "Intel(R) HD Graphics 4400"
    vendor = "Intel Corporation"
    version = "OpenCL 1.2 Beignet"
    driver_version = "1.3.2"
    opencl_c_version = "OpenCL C 1.2"
    global_mem_size = 1_500_000_000
    type = 4


class _FakePlatform:
    name = "Intel OpenCL"
    vendor = "Intel Corporation"

    def get_devices(self, device_type=None):
        return [_FakeDevice()]


class _FakeCL:
    device_type = SimpleNamespace(GPU=4)
    mem_flags = SimpleNamespace(READ_ONLY=1, COPY_HOST_PTR=2, WRITE_ONLY=4)

    @staticmethod
    def get_platforms():
        return [_FakePlatform()]

    @staticmethod
    def Context(devices):
        assert devices and devices[0].name == "Intel(R) HD Graphics 4400"
        return object()


def test_detects_intel_hd4400_opencl_device(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", _FakeCL)
    runtime._INTEL_OPENCL_INFO_CACHE = None
    info = runtime.get_intel_opencl_info(refresh=True)
    assert info["available"] is True
    assert info["device_name"] == "Intel(R) HD Graphics 4400"
    assert info["opencl_c_version"] == "OpenCL C 1.2"


def test_intel_opencl_compute_mode_maps_torch_inference_to_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", _FakeCL)
    runtime._INTEL_OPENCL_INFO_CACHE = None
    assert runtime.normalize_compute_mode("intel") == "GPU (OpenCL image operations)"
    assert runtime.get_compute_device_for_backend_mode("GPU (OpenCL image operations)") == "cpu"


def test_intel_opencl_mode_rejects_missing_opencl_driver(monkeypatch, tmp_path):
    class FakeCL:
        device_type = SimpleNamespace(GPU=4)
        @staticmethod
        def get_platforms():
            return []
    monkeypatch.setitem(sys.modules, "pyopencl", FakeCL)
    runtime._INTEL_OPENCL_INFO_CACHE = None
    # PyTorch inference remains CPU even if the optional image driver disappears.
    assert runtime.get_compute_device_for_backend_mode("GPU (OpenCL image operations)") == "cpu"
    monkeypatch.setenv("SONAR2D_SETTINGS_FILE", str(tmp_path / "settings.json"))
    with pytest.raises(RuntimeError, match="no compatible GPU context"):
        runtime.set_runtime_preferences("GPU (OpenCL image operations)", tmp_path / "cache")


def test_intel_opencl_height_normal_kernel_is_opencl12_and_writes_rgba(monkeypatch):
    from sonar2d_generator import intel_opencl

    class FakeBuffer:
        def __init__(self, context, flags, size=None, hostbuf=None):
            self.data = np.array(hostbuf, copy=True) if hostbuf is not None else np.zeros(size, dtype=np.uint8)

    class FakeProgram:
        def __init__(self, context, source):
            assert "__kernel void height_to_normal" in source
        def build(self, options):
            assert options == ["-cl-std=CL1.2"]
            return self
        def height_to_normal(self, queue, global_size, local_size, gray, alpha, selection, output,
                             width, height, strength, use_selection):
            assert tuple(global_size) == (width, height)
            output.data[:] = np.tile(np.array([128, 128, 255, 255], dtype=np.uint8), width * height)

    class FakeQueue:
        def __init__(self, context, device=None):
            self.finished = False
        def finish(self):
            self.finished = True

    class FakeCL(_FakeCL):
        Buffer = FakeBuffer
        Program = FakeProgram
        CommandQueue = FakeQueue
        @staticmethod
        def enqueue_copy(queue, destination, source):
            destination[:] = source.data.reshape(destination.shape)

    monkeypatch.setitem(sys.modules, "pyopencl", FakeCL)
    monkeypatch.setattr(intel_opencl, "_compiled_program", lambda key: (
        FakeCL, object(), _FakeDevice(), FakeProgram(object(), intel_opencl._HEIGHT_NORMAL_KERNEL)
    ))
    runtime._INTEL_OPENCL_INFO_CACHE = None
    image = Image.new("RGBA", (8, 6), (100, 120, 140, 255))
    result = intel_opencl.height_gradient_normal_map(image)
    assert result.mode == "RGBA"
    assert result.size == image.size
    array = np.asarray(result)
    assert np.all(array[..., 0] == 128)
    assert np.all(array[..., 2] == 255)


def test_intel_opencl_is_an_optional_extra_not_a_default_dependency():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert "pyopencl" in data["project"]["optional-dependencies"]["opencl-image"][0].lower()
    assert not any("pyopencl" in requirement.lower() for requirement in data["project"]["dependencies"])


def test_setup_has_separate_intel_opencl_choice_and_does_not_install_driver():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "setup_runtime.py").read_text(encoding="utf-8")
    assert "--opencl-image" in source
    assert "pyopencl>=2025.2.6" in source
    assert "This never installs a system graphics driver" in source
    assert "pyopencl>=2025.2.6" in source
    assert "GPU (OpenCL image operations)" in source


def test_low_memory_normals_use_intel_opencl_when_detected(monkeypatch):
    from sonar2d_generator import optional_processing
    from sonar2d_generator import intel_opencl

    monkeypatch.setenv("SONAR2D_COMPUTE_MODE", "GPU (OpenCL image operations)")
    monkeypatch.setattr(optional_processing, "available_ram_gib", lambda: 2.0)
    monkeypatch.setattr(runtime, "get_intel_opencl_info", lambda **kwargs: {
        "available": True, "device_name": "Intel(R) HD Graphics 4400"
    })
    sentinel = Image.new("RGBA", (4, 4), (128, 128, 255, 255))
    calls = []
    monkeypatch.setattr(intel_opencl, "height_gradient_normal_map", lambda frame, **kwargs: calls.append(frame) or sentinel)
    frames = [Image.new("RGBA", (4, 4), (40, 50, 60, 255))]
    result, method, warning = optional_processing.estimate_normals_safely(frames)
    assert result == [sentinel]
    assert method == "OpenCL image-operation height-gradient normals"
    assert "OpenCL GPU" in warning
    assert calls == frames


def test_intel_opencl_failure_falls_back_to_cpu_normals(monkeypatch):
    from sonar2d_generator import optional_processing
    from sonar2d_generator import intel_opencl
    from sonar2d_generator import normals

    monkeypatch.setenv("SONAR2D_COMPUTE_MODE", "GPU (OpenCL image operations)")
    monkeypatch.setattr(optional_processing, "available_ram_gib", lambda: 2.0)
    monkeypatch.setattr(runtime, "get_intel_opencl_info", lambda **kwargs: {
        "available": True, "device_name": "Intel(R) HD Graphics 4400"
    })
    cpu_result = Image.new("RGBA", (4, 4), (128, 128, 255, 255))
    monkeypatch.setattr(intel_opencl, "height_gradient_normal_map", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kernel failed")))
    monkeypatch.setattr(normals, "height_gradient_normal_map", lambda *a, **k: cpu_result)
    result, method, warning = optional_processing.estimate_normals_safely([Image.new("RGB", (4, 4))])
    assert result == [cpu_result]
    assert method == "CPU height-gradient fallback"
    assert "OpenCL image processing failed" in warning


def test_setup_intel_choice_installs_cpu_torch_and_pyopencl_but_no_driver(monkeypatch, tmp_path):
    import json
    import subprocess
    import setup_runtime

    commands = []
    monkeypatch.setattr(setup_runtime, "_system_intel_opencl_preflight", lambda: (True, "Compatible OpenCL image-processing platform listed by clinfo."))
    monkeypatch.setattr(setup_runtime, "_install_torch", lambda python, choice, force=False: commands.append(("torch", choice, force)))
    monkeypatch.setattr(setup_runtime, "_run", lambda command, **kwargs: commands.append(tuple(command)))
    payload = json.dumps({"available": True, "device_name": "Intel(R) HD Graphics 4400"})
    monkeypatch.setattr(
        setup_runtime.subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=payload + "\n", stderr=""),
    )
    assert setup_runtime._install_intel_opencl(tmp_path / "python") is True
    assert commands[0] == ("torch", "1", True)
    string_items = [item for command in commands if isinstance(command, tuple) for item in command if isinstance(item, str)]
    assert any("pyopencl>=2025.2.6" in item for item in string_items)
    assert any("set_runtime_preferences" in item for item in string_items)
    assert not any("intel-opencl-icd" in item or "beignet" in item for item in string_items)


def test_detects_intel_hd4400_pci_hardware_without_opencl_or_lspci(tmp_path, monkeypatch):
    pci_root = tmp_path / "pci"
    drm_root = tmp_path / "drm"
    device = pci_root / "0000:00:02.0"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x8086\n")
    (device / "device").write_text("0x041e\n")
    (device / "class").write_text("0x030000\n")
    (device / "subsystem_vendor").write_text("0x1043\n")
    (device / "subsystem_device").write_text("0x8534\n")
    driver = tmp_path / "drivers" / "i915"
    driver.mkdir(parents=True)
    (device / "driver").symlink_to(driver, target_is_directory=True)
    node = drm_root / "renderD128"
    node.mkdir(parents=True)
    (node / "device").symlink_to(device, target_is_directory=True)

    devices = runtime.get_intel_graphics_devices(pci_root=pci_root, drm_root=drm_root)
    assert len(devices) == 1
    assert devices[0]["name"] == "Intel HD Graphics 4400"
    assert devices[0]["pci_id"] == "8086:041e"
    assert devices[0]["generation"] == "Haswell / Gen7"
    assert devices[0]["driver"] == "i915"
    assert devices[0]["render_nodes"] == "/dev/dri/renderD128"


def test_opencl_status_reports_zero_platforms_without_claiming_gpu_failure(monkeypatch):
    import subprocess
    import shutil
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/clinfo")
    monkeypatch.setattr(
        subprocess, "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="", stderr=""),
    )
    assert "zero OpenCL platforms" in runtime.get_system_opencl_status()


def test_intel_opencl_mode_is_hidden_when_gpu_context_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyopencl", type("NoCL", (), {"get_platforms": staticmethod(lambda: [])}))
    runtime._INTEL_OPENCL_INFO_CACHE = None
    modes = runtime.get_available_compute_modes(refresh=True)
    assert "GPU (OpenCL image operations)" not in modes
    assert modes == ("Auto", "CPU", "GPU (NVIDIA CUDA)", "GPU (AMD ROCm)")


def test_saved_intel_opencl_mode_falls_back_to_auto_without_context(monkeypatch, tmp_path):
    monkeypatch.setenv("SONAR2D_LOCAL_MODE", "1")
    monkeypatch.setenv("SONAR2D_SETTINGS_FILE", str(tmp_path / "settings.json"))
    runtime.save_settings({"compute_mode": "GPU (OpenCL image operations)"})
    monkeypatch.setitem(sys.modules, "pyopencl", type("NoCL", (), {"get_platforms": staticmethod(lambda: [])}))
    runtime._INTEL_OPENCL_INFO_CACHE = None
    assert runtime.get_compute_mode() == "Auto"


def test_intel_opencl_setup_skips_pyopencl_when_clinfo_has_zero_platforms(monkeypatch, tmp_path, capsys):
    import setup_runtime
    commands = []
    monkeypatch.setattr(setup_runtime, "_system_intel_opencl_preflight", lambda: (False, "clinfo reports zero OpenCL platforms."))
    monkeypatch.setattr(setup_runtime, "_install_torch", lambda *a, **k: commands.append("torch"))
    monkeypatch.setattr(setup_runtime, "_run", lambda *a, **k: commands.append("pip"))
    assert setup_runtime._install_intel_opencl(tmp_path / "python") is False
    assert commands == []
    output = capsys.readouterr().out
    assert "zero OpenCL platforms" in output
    assert "No optional OpenCL binding or graphics driver will be installed" in output


def test_system_info_reports_intel_hardware_separately_from_compute(monkeypatch):
    device = {
        "name": "Intel HD Graphics 4400",
        "generation": "Haswell / Gen7",
        "pci_id": "8086:041e",
        "driver": "i915",
        "render_nodes": "/dev/dri/renderD128",
    }
    monkeypatch.setattr(runtime, "get_intel_graphics_devices", lambda: [device])
    monkeypatch.setattr(runtime, "get_intel_graphics_hardware", lambda: [
        "Intel HD Graphics 4400 · Haswell / Gen7 · PCI 8086:041e · driver i915 · render /dev/dri/renderD128"
    ])
    monkeypatch.setattr(runtime, "get_intel_opencl_info", lambda **kwargs: {
        "available": False, "error": "No OpenCL platform", "device_name": "Not detected"
    })
    monkeypatch.setattr(runtime, "get_system_opencl_status", lambda: "Unavailable — clinfo reports zero OpenCL platforms")
    monkeypatch.setattr(runtime, "get_intel_pytorch_xpu_status", lambda *a, **k: "Unavailable — Haswell / Gen7 is not a supported PyTorch XPU target")
    class FakeTorch:
        class cuda:
            @staticmethod
            def is_available():
                return False
    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    info = runtime.get_system_info()
    assert info["gpu_name"] == "Intel HD Graphics 4400"
    assert info["gpu_backend"] == "Intel integrated graphics detected"
    assert "Limited" in info["gpu_compute_status"]
    assert info["active_device"].startswith("CPU inference")
    assert "zero OpenCL platforms" in info["intel_opencl"]
    assert "PyTorch XPU target" in info["intel_pytorch_xpu"]
    assert "/dev/dri/renderD128" in info["intel_hardware"]


def test_setup_opencl_preflight_parses_clinfo_zero_and_intel_device(monkeypatch):
    import shutil
    import subprocess
    import setup_runtime
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/clinfo")
    monkeypatch.setattr(
        subprocess, "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="Number of platforms 0\n", stderr=""),
    )
    available, reason = setup_runtime._system_intel_opencl_preflight()
    assert available is False
    assert "zero OpenCL platforms" in reason

    monkeypatch.setattr(
        subprocess, "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0,
            stdout="Platform #0: Intel(R) OpenCL\n `-- Device #0: Intel(R) HD Graphics 4400\n",
            stderr="",
        ),
    )
    available, reason = setup_runtime._system_intel_opencl_preflight()
    assert available is True
    assert "OpenCL image-processing platform" in reason
