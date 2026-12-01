import json
import re

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.24.1"
NOTEBOOK = ROOT / "Soñar2D Generator_AI_Colab.ipynb"


def test_project_identity_and_version_are_current():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    gtk_app = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'name = "sonar2d-generator"' in pyproject
    assert 'license = "GPL-3.0-only"' in pyproject
    assert 'Development Status :: 3 - Alpha' in pyproject
    assert 'License :: OSI Approved' not in pyproject
    assert f'version = "{VERSION}"' in pyproject
    assert 'opencl-image = ["pyopencl>=2025.2.6"]' in pyproject
    package_init = (ROOT / "sonar2d_generator" / "__init__.py").read_text(encoding="utf-8")
    assert f'__version__ = "{VERSION}"' in package_init
    assert f"version: {VERSION}" in citation
    assert f"Soñar2D Generator v{VERSION}" in app
    assert f'APP_VERSION = "{VERSION}"' in gtk_app
    assert f'"{VERSION}"' in (ROOT / "setup_runtime.py").read_text(encoding="utf-8")


def test_colab_notebook_targets_the_real_repository_and_filename():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert 'https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator.git' in sources
    assert "YOUR_USERNAME" not in sources
    assert "YOUR_REPO" not in sources
    assert ("MODEL_" + "LICENSES.md") not in sources
    assert notebook["metadata"]["colab"]["name"] == NOTEBOOK.name
    assert "launch(share=True" in sources  # Colab explicitly exposes its UI link.


def test_manifest_references_existing_release_files():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for required in (
        "README.md", "LICENSE-CODE", "LICENSE-ASSETS", "NOTICE.md",
        "README-LICENSING.md", "CITATION.cff", "pyproject.toml",
        "Soñar2D*ipynb", "requirements-local.txt", "requirements-mocap.txt", "launch_local.py", "launch_gtk.py", "local_dashboard.py",
        "install_desktop.sh", "recursive-include share *", "recursive-include scripts *.py",
    ):
        assert required in manifest
    assert (ROOT / "Soñar2D Generator_AI_Colab.ipynb").is_file()
    assert (ROOT / "docs" / "LOCAL_DASHBOARD.md").is_file()
    assert (ROOT / "docs" / "GTK_DESKTOP.md").is_file()
    assert (ROOT / "docs" / "MOTION_CAPTURE.md").is_file()
    assert "include LICENSE NOTICE.md" not in manifest


def test_no_dangling_removed_model_license_document_references():
    excluded = {"CHANGELOG.md"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.name in excluded:
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", "build", "dist"} for part in path.parts):
            continue
        if path.suffix.lower() not in {".md", ".py", ".ipynb", ".txt", ".toml", ".yml", ".cff", ".in"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        assert ("MODEL_" + "LICENSES.md") not in text, f"Dangling model-license reference in {path.relative_to(ROOT)}"


def test_readme_relative_links_resolve():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("https://", "http://", "mailto:", "#")):
            continue
        target_path = target.split("#", 1)[0]
        if target_path:
            assert (ROOT / target_path).exists(), f"Broken README link: {target}"

def test_local_launcher_does_not_create_public_share_link_by_default():
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    main_block = app_source.split('if __name__ == "__main__":', 1)[1]
    assert "launch(share=True)" not in main_block
    assert "launch(share=False)" in main_block


def test_local_dashboard_entrypoint_and_runtime_cache_are_present():
    assert (ROOT / "launch_local.py").is_file()
    assert (ROOT / "local_dashboard.py").is_file()
    runtime = (ROOT / "sonar2d_generator" / "runtime.py").read_text(encoding="utf-8")
    launcher = (ROOT / "launch_local.py").read_text(encoding="utf-8")
    assert "configure_model_cache" in runtime
    assert "get_compute_device" in runtime
    assert '"share": args.share' in launcher
    assert 'action="store_true"' in launcher


def test_colab_and_local_launch_paths_are_separate():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "launch(share=True" in sources
    assert "SONAR2D_LOCAL_MODE" not in sources


def test_runtime_device_preferences_and_cache_safety(tmp_path, monkeypatch):
    from sonar2d_generator import runtime

    settings_file = tmp_path / "settings.json"
    cache_root = tmp_path / "cache-root"
    monkeypatch.setenv("SONAR2D_SETTINGS_FILE", str(settings_file))
    monkeypatch.setenv("SONAR2D_LOCAL_MODE", "1")
    monkeypatch.delenv("SONAR2D_COMPUTE_MODE", raising=False)
    runtime.set_runtime_preferences("CPU", str(cache_root))
    assert runtime.get_compute_mode() == "CPU"
    assert runtime.get_hf_hub_cache() == cache_root / "huggingface" / "hub"
    model_dir = runtime.get_hf_hub_cache() / "models--example--tiny-model" / "snapshots" / "test"
    model_dir.mkdir(parents=True)
    (model_dir / "weights.bin").write_bytes(b"weights")
    summary = runtime.get_cache_summary()
    assert summary["size_bytes"] > 0
    cleared = runtime.clear_model_cache()
    assert cleared["size_bytes"] == 0
    assert runtime.get_hf_hub_cache().exists()


def test_runtime_rejects_invalid_compute_mode():
    from sonar2d_generator.runtime import normalize_compute_mode
    import pytest
    with pytest.raises(ValueError):
        normalize_compute_mode("TPU")


def test_runtime_cpu_device_does_not_require_cuda():
    from sonar2d_generator.runtime import get_compute_device
    class FakeCuda:
        @staticmethod
        def is_available():
            return False
    class FakeTorch:
        cuda = FakeCuda()
        float16 = "float16"
        float32 = "float32"
    assert get_compute_device(FakeTorch) == "cpu"




def test_runtime_explicit_gpu_mode_fails_when_cuda_is_missing(monkeypatch):
    import pytest
    from sonar2d_generator import runtime

    class FakeCuda:
        @staticmethod
        def is_available():
            return False

    class FakeTorch:
        cuda = FakeCuda()
        float16 = "float16"
        float32 = "float32"

    monkeypatch.setenv("SONAR2D_COMPUTE_MODE", "GPU (CUDA)")
    with pytest.raises(RuntimeError, match="cannot detect.*CUDA"):
        runtime.get_compute_device(FakeTorch)


def test_runtime_dtype_uses_float32_on_cpu():
    from sonar2d_generator.runtime import get_torch_dtype

    class FakeTorch:
        float16 = "float16"
        float32 = "float32"

    assert get_torch_dtype(FakeTorch, "cpu") == "float32"
    assert get_torch_dtype(FakeTorch, "cuda") == "float16"


def test_local_video_backend_uses_cpu_dtype_and_persistent_cache(tmp_path, monkeypatch):
    import sys
    import types
    from sonar2d_generator import video_backend

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    calls = {}

    class FakePipeline:
        def to(self, device):
            calls["device"] = device
            return self

    class FakePipelineClass:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["model_id"] = model_id
            calls["kwargs"] = kwargs
            return FakePipeline()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.I2VGenXLPipeline = FakePipelineClass
    cache_root = tmp_path / "models"
    monkeypatch.setenv("SONAR2D_LOCAL_MODE", "1")
    monkeypatch.setenv("SONAR2D_COMPUTE_MODE", "CPU")
    monkeypatch.setenv("SONAR2D_MODEL_CACHE_DIR", str(cache_root))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setattr(video_backend, "_PIPE", None)
    try:
        pipe = video_backend.get_pipeline()
        assert isinstance(pipe, FakePipeline)
        assert calls["device"] == "cpu"
        assert calls["kwargs"]["torch_dtype"] == "fp32"
        assert calls["kwargs"]["cache_dir"] == str(cache_root / "huggingface" / "hub")
    finally:
        video_backend._PIPE = None


def test_local_cache_environment_override_takes_precedence(tmp_path, monkeypatch):
    from sonar2d_generator.runtime import get_cache_root

    saved = tmp_path / "saved-cache"
    override = tmp_path / "env-cache"
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"cache_root": str(saved)}), encoding="utf-8")
    monkeypatch.setenv("SONAR2D_SETTINGS_FILE", str(settings_file))
    monkeypatch.setenv("SONAR2D_MODEL_CACHE_DIR", str(override))
    assert get_cache_root() == override


def test_colab_mode_does_not_force_local_cache(monkeypatch, tmp_path):
    from sonar2d_generator.runtime import configure_model_cache, get_model_cache_kwargs, get_compute_mode

    settings_file = tmp_path / "settings.json"
    settings_file.write_text(json.dumps({"compute_mode": "CPU"}), encoding="utf-8")
    monkeypatch.setenv("SONAR2D_SETTINGS_FILE", str(settings_file))
    monkeypatch.delenv("SONAR2D_LOCAL_MODE", raising=False)
    monkeypatch.delenv("SONAR2D_COMPUTE_MODE", raising=False)
    assert configure_model_cache() is None
    assert get_model_cache_kwargs() == {}
    assert get_compute_mode() == "Auto"


def test_cache_clear_refuses_a_symlinked_hub_directory(tmp_path, monkeypatch):
    import pytest
    from sonar2d_generator.runtime import clear_model_cache

    root = tmp_path / "root"
    target = tmp_path / "outside"
    target.mkdir()
    (target / "keep.bin").write_bytes(b"do-not-delete")
    (root / "huggingface").mkdir(parents=True)
    (root / "huggingface" / "hub").symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("SONAR2D_LOCAL_MODE", "1")
    monkeypatch.setenv("SONAR2D_MODEL_CACHE_DIR", str(root))
    monkeypatch.delenv("SONAR2D_SETTINGS_FILE", raising=False)
    with pytest.raises(RuntimeError, match="symlink"):
        clear_model_cache()
    assert (target / "keep.bin").read_bytes() == b"do-not-delete"


def test_full_app_builds_in_local_mode_without_gradio_share(tmp_path):
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env["SONAR2D_LOCAL_MODE"] = "1"
    env["SONAR2D_MODEL_CACHE_DIR"] = str(tmp_path / "local-models")
    env["SONAR2D_SETTINGS_FILE"] = str(tmp_path / "settings.json")
    result = subprocess.run(
        [sys.executable, "-c", "import app; assert app.LOCAL_MODE and app.demo is not None"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_local_dependencies_allow_gradio_5_and_6():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"gradio>=5.0,<7.0"' in pyproject
    colab_requirements = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    assert "gradio>=5.0,<6.0" in colab_requirements


def test_assets_license_covers_original_studio_models():
    assets = (ROOT / "LICENSE-ASSETS").read_text(encoding="utf-8").lower()
    licensing = (ROOT / "README-LICENSING.md").read_text(encoding="utf-8").lower()
    assert "model weights/checkpoints" in assets
    assert "original trained model weights/checkpoints" in licensing
    assert "third-party model checkpoints" in licensing


def test_runtime_detects_amd_rocm_and_uses_pytorch_cuda_device_namespace(monkeypatch):
    from types import SimpleNamespace
    from sonar2d_generator import runtime

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

    class FakeTorch:
        cuda = FakeCuda()
        version = SimpleNamespace(hip="7.2.1", cuda=None)
        float16 = "float16"
        float32 = "float32"

    monkeypatch.setenv("SONAR2D_COMPUTE_MODE", "GPU (AMD ROCm)")
    assert runtime.get_gpu_backend(FakeTorch) == "AMD ROCm"
    # ROCm-enabled PyTorch deliberately uses the 'cuda' device string.
    assert runtime.get_compute_device(FakeTorch) == "cuda"
    assert runtime.get_torch_dtype(FakeTorch, "cuda") == "float16"


def test_runtime_detects_nvidia_cuda_backend(monkeypatch):
    from types import SimpleNamespace
    from sonar2d_generator import runtime

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

    class FakeTorch:
        cuda = FakeCuda()
        version = SimpleNamespace(hip=None, cuda="12.8")
        float16 = "float16"
        float32 = "float32"

    monkeypatch.setenv("SONAR2D_COMPUTE_MODE", "GPU (NVIDIA CUDA)")
    assert runtime.get_gpu_backend(FakeTorch) == "NVIDIA CUDA"
    assert runtime.get_compute_device(FakeTorch) == "cuda"


def test_runtime_rejects_amd_mode_when_installed_torch_is_not_rocm(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from sonar2d_generator import runtime

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

    class FakeTorch:
        cuda = FakeCuda()
        version = SimpleNamespace(hip=None, cuda="12.8")

    monkeypatch.setenv("SONAR2D_COMPUTE_MODE", "GPU (AMD ROCm)")
    with pytest.raises(RuntimeError, match="ROCm/HIP"):
        runtime.get_compute_device(FakeTorch)


def test_runtime_keeps_legacy_cuda_setting_as_nvidia_alias():
    from sonar2d_generator.runtime import normalize_compute_mode
    assert normalize_compute_mode("GPU (CUDA)") == "GPU (NVIDIA CUDA)"
    assert normalize_compute_mode("ROCm") == "GPU (AMD ROCm)"


def test_amd_rocm_install_docs_and_settings_are_included():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    settings = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    docs = ROOT / "docs" / "AMD_ROCM.md"
    assert docs.is_file()
    assert "GPU (AMD ROCm)" in readme
    assert "get_available_compute_modes" in settings
    assert "torch.version.hip" in docs.read_text(encoding="utf-8")


def test_optional_audio_backend_avoids_nvidia_capability_query_on_rocm():
    from types import SimpleNamespace
    from sonar2d_generator.audio_backend import _select_audio_dtype

    class FakeCuda:
        @staticmethod
        def get_device_capability(_index):
            raise AssertionError("NVIDIA SM capability must not be queried on AMD ROCm")

    class FakeTorch:
        cuda = FakeCuda()
        version = SimpleNamespace(hip="7.2.1", cuda=None)
        float16 = "float16"
        float32 = "float32"
        bfloat16 = "bfloat16"

    assert _select_audio_dtype(FakeTorch, "cuda") == "float16"


def test_optional_audio_backend_retains_nvidia_dtype_selection():
    from types import SimpleNamespace
    from sonar2d_generator.audio_backend import _select_audio_dtype

    class FakeCuda:
        @staticmethod
        def get_device_capability(_index):
            return (8, 0)

    class FakeTorch:
        cuda = FakeCuda()
        version = SimpleNamespace(hip=None, cuda="12.8")
        float16 = "float16"
        float32 = "float32"
        bfloat16 = "bfloat16"

    assert _select_audio_dtype(FakeTorch, "cuda") == "bfloat16"
    assert _select_audio_dtype(FakeTorch, "cpu") == "float32"


def test_video_loader_uses_amd_rocm_torch_device_namespace(monkeypatch, tmp_path):
    import sys
    import types
    from sonar2d_generator import video_backend

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
    fake_torch.version = types.SimpleNamespace(hip="7.2.1", cuda=None)
    fake_torch.Generator = lambda device: types.SimpleNamespace(device=device)
    calls = {}

    class FakePipeline:
        def enable_model_cpu_offload(self):
            calls["offload"] = True
        def to(self, device):
            calls["device"] = device
            return self

    class FakePipelineClass:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["model_id"] = model_id
            calls["kwargs"] = kwargs
            return FakePipeline()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.I2VGenXLPipeline = FakePipelineClass
    cache_root = tmp_path / "models"
    monkeypatch.setenv("SONAR2D_LOCAL_MODE", "1")
    monkeypatch.setenv("SONAR2D_COMPUTE_MODE", "GPU (AMD ROCm)")
    monkeypatch.setenv("SONAR2D_MODEL_CACHE_DIR", str(cache_root))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setattr(video_backend, "_PIPE", None)
    try:
        video_backend.get_pipeline()
        assert calls["kwargs"]["torch_dtype"] == "fp16"
        assert calls["kwargs"]["variant"] == "fp16"
        assert calls["kwargs"]["cache_dir"] == str(cache_root / "huggingface" / "hub")
        assert calls["offload"] is True
    finally:
        video_backend._PIPE = None


def test_numpy_dependency_has_no_pre_python314_upper_cap():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "numpy>=1.26; python_version < '3.14'" in pyproject
    assert "numpy<2" not in pyproject
    assert "numpy>=2.5.5; python_version >= '3.14'" in pyproject
    assert "opencv-contrib-python>=5.1.0.95; python_version >= '3.14'" in pyproject
    assert 'requires-python = ">=3.10,<3.15"' in pyproject


def test_default_local_ai_extra_is_torch_free():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    ai = project["optional-dependencies"]["ai"]
    assert not any(item.lower().startswith(("torch", "accelerate")) for item in ai)
    assert "accelerate" not in "\n".join(ai).lower()


def test_motion_capture_is_documented_and_optional_dependency_is_listed():
    guide = (ROOT / "docs" / "MOTION_CAPTURE.md").read_text(encoding="utf-8")
    requirements = (ROOT / "requirements-mocap.txt").read_text(encoding="utf-8")
    gtk_docs = (ROOT / "docs" / "GTK_DESKTOP.md").read_text(encoding="utf-8")
    assert "MediaPipe Pose Landmarker" in guide
    assert "not calibrated stereo triangulation" in guide
    assert "phone video" in gtk_docs.lower()
    assert "mediapipe" in requirements.lower()


def test_gradio_motion_capture_upload_is_available_for_colab_and_local_browser():
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    notebook_source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    requirements = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    assert "Motion Capture — import pre-recorded phone video(s)" in app_source
    assert 'sources=["upload"]' in app_source
    assert "run_motion_capture_upload" in app_source
    assert "run_motion_capture_sprite_export" in app_source
    assert "requirements-mocap.txt" in requirements
    assert "mediapipe>=1.1.0,<2" in (ROOT / "requirements-mocap.txt").read_text(encoding="utf-8")
    assert "No webcam" in notebook_source
    assert "Motion Capture — import pre-recorded phone video(s)" in notebook_source


def test_motion_capture_documentation_covers_gtk_and_colab_upload_paths():
    doc = (ROOT / "docs" / "MOTION_CAPTURE.md").read_text(encoding="utf-8")
    assert "native GTK desktop application" in doc
    assert "Google Colab" in doc
    assert "pre-recorded" in doc
    assert "No live camera" in doc


def test_gradio_motion_capture_upload_callback_creates_track_and_keyframe_files(tmp_path, monkeypatch):
    import app
    from sonar2d_generator import motion_capture

    primary = tmp_path / "primary.mp4"
    secondary = tmp_path / "secondary.mp4"
    primary.write_bytes(b"primary video placeholder")
    secondary.write_bytes(b"secondary video placeholder")
    monkeypatch.setattr(app, "OUTPUTS", tmp_path / "outputs")
    captured = {}

    def fake_analyze(primary_path, *, secondary_video=None, config=None, output_dir=None, progress=None):
        captured["primary"] = primary_path
        captured["secondary"] = secondary_video
        captured["config"] = config
        output_dir.mkdir(parents=True, exist_ok=True)
        track_path = output_dir / "motion_capture_track.json"
        track_path.write_text("{}", encoding="utf-8")
        return {
            "samples": [{"timestamp_ms": 0}],
            "view_count": 2 if secondary_video else 1,
            "fusion_method": "test dual view" if secondary_video else "single view",
            "secondary_recovered_joint_samples": 3,
            "stability": {"samples": 1},
            "track_path": str(track_path),
            "primary_preview": None,
            "primary_preview_still": None,
        }

    monkeypatch.setattr(motion_capture, "analyze_motion_capture", fake_analyze)
    monkeypatch.setattr(motion_capture, "retarget_track_to_keyframes", lambda *a, **k: {"keyframes": []})
    result = app.run_motion_capture_upload(
        str(primary), str(secondary), "Lite", 10, 120, .4, .2, 3, 125,
        20, .3, "", progress=lambda *a, **k: None,
    )
    assert captured["primary"] == str(primary)
    assert captured["secondary"] == str(secondary)
    assert captured["config"].sample_fps == 10
    assert result[3] and Path(result[3]).is_file()
    assert result[4] and Path(result[4]).is_file()
    assert result[5] == result[4]
    assert "2 uploaded video(s)" in result[0]


def test_gradio_motion_capture_upload_rejects_missing_primary_video():
    import app
    import pytest
    with pytest.raises(app.gr.Error, match="Upload the primary video"):
        app.run_motion_capture_upload(None, None, "Full", 12, 120, .35, .35, 5, 0, 32, .25, "", progress=lambda *a, **k: None)


def test_gradio_motion_capture_sprite_callback_uses_shared_retarget_pipeline(tmp_path, monkeypatch):
    import app
    from sonar2d_generator import gtk_app

    sprite = tmp_path / "character.png"
    keyframes = tmp_path / "keyframes.json"
    sprite.write_bytes(b"image placeholder")
    keyframes.write_text("{}", encoding="utf-8")
    captured = {}
    sentinel = tuple(f"result-{i}" for i in range(13))

    def fake_export(image_path, keyframes_path, rig_json, frame_count, fps, normals, progress, **kwargs):
        captured.update(image=image_path, keyframes=keyframes_path, frames=frame_count, fps=fps, normals=normals, options=kwargs)
        return sentinel

    monkeypatch.setattr(gtk_app, "_run_motion_capture_sprite_job", fake_export)
    result = app.run_motion_capture_sprite_export(
        str(sprite), str(keyframes), "{ }", 24, 15, True,
        ai_negative_prompt="no flicker", ai_guidance_scale=6.5, progress=lambda *a, **k: None,
    )
    assert captured["image"] == str(sprite)
    assert captured["keyframes"] == str(keyframes)
    assert captured["frames"] == 24 and captured["fps"] == 15 and captured["normals"] is True
    assert captured["options"]["output_engine"] == "Rig retarget (local)"
    assert captured["options"]["ai_negative_prompt"] == "no flicker"
    assert captured["options"]["guidance_scale"] == 6.5
    assert result == (sentinel[0], sentinel[1], sentinel[4], sentinel[2], sentinel[3], sentinel[8])


def test_colab_installs_one_opencv_distribution_variant():
    requirements = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    mocap_requirements = (ROOT / "requirements-mocap.txt").read_text(encoding="utf-8")
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = "\n".join("".join(c.get("source", [])) for c in notebook["cells"])
    assert "opencv-contrib-python>=" in requirements
    assert "opencv-python-headless" not in requirements
    assert "mediapipe>=" in mocap_requirements
    assert "conflicting_opencv" in sources
    assert "opencv-contrib-python-headless" in sources

def test_background_removal_is_automatic_without_rembg():
    source = (ROOT / "sonar2d_generator" / "transparency.py").read_text(encoding="utf-8")
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "_opencv_background_cutout" in source
    assert "remove_background_with_report" in app_source
    assert "rembg required" not in app_source.lower()
    assert "automatic cpu fallback" in app_source.lower()


def test_optional_enrichment_failures_do_not_abort_sprite_export():
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    optional_source = (ROOT / "sonar2d_generator" / "optional_processing.py").read_text(encoding="utf-8")
    assert "CPU height-gradient fallback" in optional_source
    assert "sound effects were not rendered" in app_source.lower()
    assert "optional_feature_warnings" in app_source
    assert "write_cue_manifest" in app_source



def test_legacy_graphics_details_are_kept_out_of_general_product_copy():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    guide = (ROOT / "docs" / "INTEL_OPENCL.md").read_text(encoding="utf-8")
    settings = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert "HD Graphics 4400" not in readme
    assert "HD Graphics 4400" not in settings
    assert "PyTorch XPU" in guide and "not supported" in guide
    assert "8086:041e" in guide
    assert "get_available_compute_modes" in settings
    assert "recursive-include docs *.md" in (ROOT / "MANIFEST.in").read_text(encoding="utf-8")


def test_release_includes_rig_coordinate_alignment_and_production_docs():
    rig_source = (ROOT / "sonar2d_generator" / "rigs.py").read_text(encoding="utf-8")
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "fit_rig_coordinates_to_canvas" in rig_source
    assert app_source.count("fit_rig_coordinates_to_canvas(") >= 2
    assert "_apply_humanoid_foot_contacts" in rig_source
    assert (ROOT / "docs" / "PRODUCTION_SPRITE_WORKFLOW.md").is_file()
    assert "layered" in readme.lower()


def test_layered_skeletal_feature_is_documented_and_packaged():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert (root / "sonar2d_generator" / "skeletal_skinning.py").is_file()
    assert (root / "docs" / "LAYERED_SKELETAL_ANIMATION.md").is_file()
    assert (root / "docs" / "AI_VIDEO_ENGINE_ASSESSMENT.md").is_file()
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "layered skeletal" in readme.lower()
    assert "AI image-to-video assessment" in readme
    app = (root / "app.py").read_text(encoding="utf-8")
    assert "generate_layered_rigged_animation" in app


def test_general_product_copy_does_not_center_on_one_gpu_vendor():
    root = Path(__file__).resolve().parents[1]
    public_files = [
        root / "README.md",
        root / "docs" / "GTK_DESKTOP.md",
        root / "docs" / "LINUX_PACKAGE.md",
        root / "docs" / "LOCAL_DASHBOARD.md",
        root / "packaging" / "linux" / "DEBIAN" / "control",
    ]
    for path in public_files:
        text = path.read_text(encoding="utf-8")
        assert "Intel HD Graphics 4400" not in text
        assert "Intel OpenCL" not in text
    assert "opencl-image" in (root / "pyproject.toml").read_text(encoding="utf-8")


def test_public_alpha_release_links_and_workflow_match_project_version():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    linux_doc = (ROOT / "docs" / "LINUX_PACKAGE.md").read_text(encoding="utf-8")
    release_workflow = (ROOT / ".github" / "workflows" / "release-linux.yml").read_text(encoding="utf-8")
    assert "Public Alpha" in readme
    assert "sonar2d-generator_0.24.1_amd64.deb" in readme
    assert "releases/download/v0.24.1/sonar2d-generator_0.24.1_amd64.deb" in readme
    assert "sonar2d-generator_0.24.1_amd64.deb" in linux_doc
    assert "releases/download/v0.24.1/sonar2d-generator_0.24.1_amd64.deb" in linux_doc
    assert "prerelease: true" in release_workflow
    assert "make_latest: false" in release_workflow
    assert "fail_on_unmatched_files: true" in release_workflow
    assert "softprops/action-gh-release@v3" in release_workflow
    assert "dist/*.deb" in release_workflow and "dist/SHA256SUMS" in release_workflow


def test_python310_test_dependencies_and_toml_fallback_are_declared():
    requirements = (ROOT / "requirements-test.txt").read_text(encoding="utf-8")
    assert 'tomli>=2.0.1; python_version < "3.11"' in requirements
    for filename in ("test_intel_opencl.py", "test_linux_package.py", "test_release_integrity.py"):
        source = (ROOT / "tests" / filename).read_text(encoding="utf-8")
        assert "except ModuleNotFoundError" in source
        assert "import tomli as tomllib" in source
