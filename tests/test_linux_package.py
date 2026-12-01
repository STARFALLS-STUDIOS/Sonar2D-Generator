from __future__ import annotations

import re

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_pytorch_index_url_validator_accepts_official_cpu_cuda_rocm_indexes():
    from setup_runtime import validate_pytorch_index_url

    assert validate_pytorch_index_url("https://download.pytorch.org/whl/cpu") == "https://download.pytorch.org/whl/cpu"
    assert validate_pytorch_index_url("https://download.pytorch.org/whl/cu128/") == "https://download.pytorch.org/whl/cu128"
    assert validate_pytorch_index_url("https://download.pytorch.org/whl/rocm7.1") == "https://download.pytorch.org/whl/rocm7.1"


@pytest.mark.parametrize("url", [
    "http://download.pytorch.org/whl/cpu",
    "https://evil.example/whl/cu128",
    "https://download.pytorch.org.evil.example/whl/cu128",
    "https://download.pytorch.org/other/cu128",
    "file:///tmp/wheels",
])
def test_pytorch_index_url_validator_rejects_untrusted_or_malformed_urls(url):
    from setup_runtime import validate_pytorch_index_url

    with pytest.raises(ValueError):
        validate_pytorch_index_url(url)


def test_linux_executable_package_metadata_and_launcher_exist():
    control = (ROOT / "packaging/linux/DEBIAN/control").read_text(encoding="utf-8")
    launcher = ROOT / "packaging/linux/sonar2d-generator"
    setup_launcher = ROOT / "packaging/linux/sonar2d-generator-setup"
    desktop = (ROOT / "packaging/linux/sonar2d-generator.desktop").read_text(encoding="utf-8")
    assert "Package: sonar2d-generator" in control
    assert "Architecture: amd64" in control
    build_script = (ROOT / "scripts/build_linux_deb.sh").read_text(encoding="utf-8")
    assert "python3 -m pip wheel --no-deps" in build_script
    assert '"${STAGE}/usr/share/sonar2d-generator/wheels"' in build_script
    assert "gir1.2-gtk-4.0" in control and "gir1.2-adw-1" in control
    assert launcher.is_file() and setup_launcher.is_file()
    assert "sonar2d-generator" in desktop and "Terminal=false" in desktop
    assert "x-terminal-emulator" in launcher.read_text(encoding="utf-8")


def test_runtime_bootstrap_never_uses_sudo_or_runs_pip_as_root():
    source = (ROOT / "setup_runtime.py").read_text(encoding="utf-8")
    assert "venv.EnvBuilder(system_site_packages=True" in source
    assert '"-m", "pip", "install"' in source
    assert "sudo" not in source
    assert "--index-url" in source
    assert "--only-binary=numpy,opencv-contrib-python" in source
    assert "Creating a private Soñar2D Python environment" not in source
    assert "your home directory" not in source


def test_readme_documents_the_real_deb_and_not_a_self_contained_offline_bundle():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "sonar2d-generator_0.24.1_amd64.deb" in readme
    assert "releases/download/v0.24.1/sonar2d-generator_0.24.1_amd64.deb" in readme
    assert "PyTorch and model weights are not bundled" in readme
    assert "Windows packaging" in readme


def test_installed_local_app_writes_outputs_to_user_data_directory():
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'if LOCAL_MODE:' in app_source
    assert 'SONAR2D_OUTPUT_DIR' in app_source
    assert 'sonar2d-generator" / "outputs"' in app_source
    assert 'OUTPUTS.mkdir(parents=True, exist_ok=True)' in app_source


def test_runtime_can_force_reinstall_a_different_torch_backend():
    source = (ROOT / "setup_runtime.py").read_text(encoding="utf-8")
    assert 'should_offer_torch = install_torch or' in source
    assert 'command.append("--force-reinstall")' in source


def test_debian_package_control_version_matches_project_metadata():
    import re
    metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', metadata, flags=re.MULTILINE)
    assert match
    version = match.group(1)
    control = (ROOT / "packaging/linux/DEBIAN/control").read_text(encoding="utf-8")
    assert f"Version: {version}-1" in control


def test_release_workflow_builds_and_uploads_linux_assets_on_version_tags():
    workflow = (ROOT / ".github/workflows/release-linux.yml").read_text(encoding="utf-8")
    assert '"v*.*.*"' in workflow
    assert "scripts/build_linux_deb.sh" in workflow
    assert "softprops/action-gh-release@v3" in workflow
    assert "prerelease: true" in workflow
    assert "make_latest: false" in workflow
    assert "fail_on_unmatched_files: true" in workflow
    assert "dist/*.deb" in workflow and "dist/SHA256SUMS" in workflow


def test_package_launcher_requires_the_runtime_version_marker():
    launcher = (ROOT / "packaging/linux/sonar2d-generator").read_text(encoding="utf-8")
    assert "EXPECTED_VERSION" in launcher
    assert '"${INSTALLED_VERSION}" != "${EXPECTED_VERSION}"' in launcher


def test_setup_runtime_exposes_later_pytorch_install_command():
    setup = (ROOT / "setup_runtime.py").read_text(encoding="utf-8")
    assert '"--install-torch"' in setup
    assert "--force-reinstall" in setup


def test_python_314_dependency_specs_do_not_force_numpy_126_source_build():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    colab = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    test_req = (ROOT / "requirements-test.txt").read_text(encoding="utf-8")
    assert "numpy>=1.26; python_version < '3.14'" in pyproject
    assert "numpy>=1.26,<2" not in pyproject + colab + test_req
    assert "numpy>=2.5.5; python_version >= '3.14'" in pyproject
    assert "numpy>=2.5.5; python_version >= \"3.14\"" in colab + test_req
    assert "opencv-contrib-python>=5.1.0.95; python_version >= \"3.14\"" in colab + test_req
    assert "Python :: 3.14" in pyproject
    assert 'requires-python = ">=3.10,<3.15"' in pyproject


def test_setup_installs_packaged_wheel_and_uses_staging_fallback():
    source = (ROOT / "setup_runtime.py").read_text(encoding="utf-8")
    assert "sonar2d_generator-*.whl" in source
    assert "writable staged source copy" in source
    assert "shutil.copytree" in source
    assert "--only-binary=numpy,opencv-contrib-python" in source


def test_setup_rejects_python_versions_outside_tested_range():
    source = (ROOT / "setup_runtime.py").read_text(encoding="utf-8")
    assert "(3, 10) <= sys.version_info[:2] < (3, 15)" in source


def test_requirements_files_never_build_numpy_or_opencv_from_source():
    for filename in ("requirements-local.txt", "requirements-colab.txt", "requirements-test.txt"):
        content = (ROOT / filename).read_text(encoding="utf-8")
        assert "--only-binary=numpy,opencv-contrib-python" in content


def test_default_ai_extra_does_not_pull_torch_or_accelerate():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ai_extra = pyproject["project"]["optional-dependencies"]["ai"]
    assert not any(dep.lower().startswith(("torch", "accelerate")) for dep in ai_extra)
    assert not any(dep.lower().startswith(("torch", "accelerate")) for dep in pyproject["project"]["dependencies"])


def test_cpu_torch_installer_uses_only_the_official_cpu_wheel_index(monkeypatch, tmp_path):
    import setup_runtime
    calls = []
    monkeypatch.setattr(setup_runtime, "_run", lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr(setup_runtime, "_install_accelerate_without_resolving_torch", lambda python: calls.append(["accelerate-no-deps"]))
    monkeypatch.setattr(setup_runtime, "_remove_local_nvidia_runtime_packages", lambda python: [])
    setup_runtime._install_torch(tmp_path / "python", "1")
    command = calls[0]
    assert "--index-url" in command
    assert command[command.index("--index-url") + 1] == "https://download.pytorch.org/whl/cpu"
    assert "--only-binary=torch" in command
    assert not any("cu" in item.lower() or "rocm" in item.lower() or "nvidia" in item.lower() for item in command)
    assert calls[2] == ["accelerate-no-deps"]


def test_accelerate_installs_without_resolving_or_replacing_torch(monkeypatch, tmp_path):
    import setup_runtime
    calls = []
    monkeypatch.setattr(setup_runtime, "_run", lambda command, **kwargs: calls.append(command))
    setup_runtime._install_accelerate_without_resolving_torch(tmp_path / "python")
    command = calls[0]
    assert "--no-deps" in command
    assert "accelerate>=0.34.0" in command
    assert "torch" not in command


def test_cpu_cleanup_only_targets_local_nvidia_and_cuda_distributions(monkeypatch, tmp_path):
    import json
    import subprocess
    import setup_runtime
    calls = []
    inventory = json.dumps([
        {"name": "nvidia-cudnn-cu13"},
        {"name": "nvidia-cublas-cu13"},
        {"name": "cuda-toolkit"},
        {"name": "torch"},
        {"name": "numpy"},
    ])
    monkeypatch.setattr(setup_runtime.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=inventory, stderr=""))
    monkeypatch.setattr(setup_runtime, "_run", lambda command, **kwargs: calls.append(command))
    removed = setup_runtime._remove_local_nvidia_runtime_packages(tmp_path / "python")
    assert removed == ["cuda-toolkit", "nvidia-cublas-cu13", "nvidia-cudnn-cu13"]
    assert calls and calls[0][calls[0].index("uninstall") + 2:] == removed


def test_setup_defaults_to_cpu_without_gpu_runtime_packages():
    source = (ROOT / "setup_runtime.py").read_text(encoding="utf-8")
    assert 'input("PyTorch option [1 - CPU-only]: ")' in source
    assert "CPU-only [DEFAULT]" in source
    assert "does not install NVIDIA CUDA" in source
    assert 'parser.add_argument("--cpu-only"' in source


def test_torch_status_reports_existing_unavailable_cuda_build(monkeypatch, tmp_path):
    import json
    import subprocess
    import setup_runtime
    payload = json.dumps({"version": "2.x", "cuda_build": True, "hip_build": False, "available": False})
    monkeypatch.setattr(
        setup_runtime.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout=payload + "\n", stderr=""),
    )
    assert setup_runtime._torch_status(tmp_path / "python") == json.loads(payload)


def test_cpu_cleanup_also_removes_local_triton_wheel(monkeypatch, tmp_path):
    import json
    import subprocess
    import setup_runtime
    calls = []
    inventory = json.dumps([{"name": "triton"}, {"name": "torch"}])
    monkeypatch.setattr(setup_runtime.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=inventory, stderr=""))
    monkeypatch.setattr(setup_runtime, "_run", lambda command, **kwargs: calls.append(command))
    removed = setup_runtime._remove_local_nvidia_runtime_packages(tmp_path / "python")
    assert removed == ["triton"]
    assert calls[0][-1] == "triton"


def test_setup_runtime_removes_conflicting_opencv_variants_from_managed_venv(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import setup_runtime

    python = tmp_path / "venv" / "bin" / "python"
    calls = []
    payload = json.dumps([
        {"name": "opencv-python-headless"},
        {"name": "opencv-contrib-python-headless"},
        {"name": "opencv-contrib-python"},
    ])

    def fake_run(command, **kwargs):
        calls.append(command)
        class Result:
            returncode = 0
            stdout = payload
        return Result()

    monkeypatch.setattr(setup_runtime.subprocess, "run", fake_run)
    monkeypatch.setattr(setup_runtime, "_run", lambda command: calls.append(command))
    removed = setup_runtime._remove_conflicting_opencv_variants(python)
    assert removed == ["opencv-contrib-python-headless", "opencv-python-headless"]
    assert calls[-1][-2:] == ["opencv-contrib-python-headless", "opencv-python-headless"]
