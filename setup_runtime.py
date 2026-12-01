"""First-run user-space Python runtime bootstrap for the Linux .deb package.

This script is run as the logged-in desktop user, never as root. It prepares the
Soñar2D-managed application runtime, installs the application dependencies, and
offers a hardware-appropriate PyTorch install choice. Model weights are downloaded
later into the persistent Hugging Face cache when a feature is first used.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import venv
from pathlib import Path

APP_VERSION = "0.24.1"
APP_ROOT = Path(os.environ.get("SONAR2D_APP_ROOT", Path(__file__).resolve().parent)).resolve()


def runtime_home() -> Path:
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")).expanduser()
    return data_home / "sonar2d-generator"


def runtime_venv() -> Path:
    return runtime_home() / "venv"


def validate_pytorch_index_url(value: str) -> str:
    """Accept only official HTTPS PyTorch wheel indexes for accelerator setup."""
    parsed = urllib.parse.urlparse((value or "").strip())
    if parsed.scheme != "https" or parsed.hostname != "download.pytorch.org":
        raise ValueError(
            "Use an HTTPS wheel index hosted at download.pytorch.org, copied from the official PyTorch selector."
        )
    if not parsed.path.startswith("/whl/"):
        raise ValueError("The PyTorch wheel index URL must include a /whl/ path.")
    return value.strip().rstrip("/")


def _run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def _remove_local_nvidia_runtime_packages(python: Path) -> list[str]:
    """Remove orphaned CUDA/NVIDIA wheels from this managed venv only.

    `--local` prevents touching packages inherited from the operating system's
    system-site-packages. This is only called after the user explicitly chooses
    the CPU-only PyTorch runtime.
    """
    result = subprocess.run(
        [str(python), "-m", "pip", "list", "--local", "--format=json"],
        check=False, capture_output=True, text=True,
    )
    if result.returncode != 0:
        return []
    try:
        distributions = json.loads(result.stdout or "[]")
    except json.JSONDecodeError:
        return []
    packages = sorted({
        item.get("name", "") for item in distributions
        if item.get("name", "").lower().startswith(("nvidia-", "cuda-"))
        or item.get("name", "").lower() == "triton"
    })
    if packages:
        print("Removing unused NVIDIA/CUDA packages from the Soñar2D runtime: " + ", ".join(packages))
        _run([str(python), "-m", "pip", "uninstall", "-y", *packages])
    return packages



def _remove_conflicting_opencv_variants(python: Path) -> list[str]:
    """Keep exactly one OpenCV wheel family in the Soñar2D-managed venv.

    MediaPipe depends on opencv-contrib-python. The ordinary, headless, and
    contrib wheels all install the same ``cv2`` namespace and must not coexist.
    This function only inspects/uninstalls packages installed locally in the
    dedicated Soñar2D venv; system-site-packages are excluded by pip --local.
    """
    result = subprocess.run(
        [str(python), "-m", "pip", "list", "--local", "--format=json"],
        check=False, capture_output=True, text=True,
    )
    if result.returncode != 0:
        return []
    try:
        installed = {str(item.get("name", "")).lower() for item in json.loads(result.stdout or "[]")}
    except (json.JSONDecodeError, TypeError):
        return []
    conflicts = sorted(installed.intersection({
        "opencv-python", "opencv-python-headless", "opencv-contrib-python-headless",
    }))
    if conflicts:
        print(
            "Removing conflicting OpenCV wheel variants from the Soñar2D runtime: "
            + ", ".join(conflicts)
        )
        _run([str(python), "-m", "pip", "uninstall", "-y", *conflicts])
    return conflicts

def _install_accelerate_without_resolving_torch(python: Path) -> None:
    """Install Accelerate after a hardware-specific Torch build is selected.

    `--no-deps` is deliberate: Accelerate depends on Torch, and asking pip to
    resolve that dependency again from PyPI can replace a CPU-only wheel with a
    CUDA-enabled build and download NVIDIA libraries.
    """
    _run([
        str(python), "-m", "pip", "install", "--upgrade", "--no-deps",
        "accelerate>=0.34.0",
    ])


def _install_torch(python: Path, choice: str, *, force: bool = False) -> None:
    if choice in {"4", "5"}:
        print("Skipping PyTorch. Rigging, foliage, mask editing, and other non-torch tools remain available.")
        return
    if choice == "1":
        index = "https://download.pytorch.org/whl/cpu"
        label = "CPU-only"
    elif choice in {"2", "3"}:
        label = "NVIDIA CUDA" if choice == "2" else "AMD ROCm"
        print(
            f"\nOpen https://pytorch.org/get-started/locally/ and select {label}.\n"
            "Copy the official pip wheel index URL (the value after --index-url)."
        )
        index = validate_pytorch_index_url(input("PyTorch wheel index URL: "))
    else:
        raise ValueError("Choose 1, 2, 3, 4, or 5.")
    if choice == "1":
        print(
            "Installing the CPU-only PyTorch wheel. This does not install NVIDIA CUDA, "
            "cuDNN, NCCL, or AMD ROCm packages."
        )
    else:
        print(f"Installing PyTorch ({label}). This may download several hundred MB of accelerator runtime packages.")
    command = [str(python), "-m", "pip", "install", "--upgrade"]
    if force:
        command.append("--force-reinstall")
    command.extend(["--only-binary=torch", "torch", "--index-url", index])
    _run(command)
    check = (
        "import torch; "
        "print('PyTorch:', torch.__version__); "
        "print('GPU available:', torch.cuda.is_available()); "
        "print('HIP:', getattr(torch.version, 'hip', None)); "
        "print('CUDA:', getattr(torch.version, 'cuda', None)); "
        "assert (torch.version.cuda is None and getattr(torch.version, 'hip', None) is None) "
        "if " + repr(choice == "1") + " else True, "
        "'CPU-only selection unexpectedly installed a CUDA/ROCm PyTorch build'"
    )
    _run([str(python), "-c", check])
    if choice == "1":
        _remove_local_nvidia_runtime_packages(python)
    _install_accelerate_without_resolving_torch(python)


def _torch_status(python: Path) -> dict | None:
    """Return the installed Torch build/backend; None means Torch is unavailable."""
    code = (
        "import json, torch; "
        "print(json.dumps({"
        "'version': torch.__version__, "
        "'cuda_build': getattr(torch.version, 'cuda', None) is not None, "
        "'hip_build': getattr(torch.version, 'hip', None) is not None, "
        "'available': bool(torch.cuda.is_available())"
        "}))"
    )
    result = subprocess.run(
        [str(python), "-c", code], check=False, capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None


def _has_torch(python: Path) -> bool:
    return _torch_status(python) is not None



def _system_intel_opencl_preflight() -> tuple[bool, str]:
    """Check the OS OpenCL stack before installing the optional PyOpenCL binding.

    PyOpenCL cannot create a missing system ICD. On systems with clinfo, require
    an Intel platform/device to be listed. If clinfo is absent, a registered ICD
    file is a necessary but not sufficient signal; PyOpenCL performs the final
    context check later.
    """
    clinfo = shutil.which("clinfo")
    if clinfo:
        try:
            result = subprocess.run(
                [clinfo, "-l"], check=False, capture_output=True, text=True, timeout=4.0,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"Could not run clinfo: {exc}"
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        platform_lines = [line for line in output.splitlines() if line.strip().lower().startswith("platform #")]
        if result.returncode != 0 or not platform_lines:
            return False, "clinfo reports zero OpenCL platforms. The system has no registered working OpenCL implementation."
        if "intel" not in output.lower():
            return False, "OpenCL platforms exist, but no compatible GPU device is listed for image processing."
        return True, "Compatible OpenCL image-processing platform listed by clinfo."

    icd_files = []
    for folder in (Path("/etc/OpenCL/vendors"), Path("/usr/share/OpenCL/vendors")):
        try:
            icd_files.extend(folder.glob("*.icd"))
        except OSError:
            pass
    if icd_files:
        return True, "An OpenCL ICD file is registered; the PyOpenCL context probe will verify it."
    return False, "No clinfo utility or registered OpenCL vendor ICD was found."

def _install_intel_opencl(python: Path) -> bool:
    """Prepare CPU Torch plus the optional OpenCL image-processing host binding.

    This never installs a system graphics driver. Legacy Haswell graphics need
    a compatible OpenCL ICD already present in the OS; modern Intel XPU PyTorch
    wheels do not target HD Graphics 4400.
    """
    available, reason = _system_intel_opencl_preflight()
    if not available:
        print(
            "OpenCL image processing is not available: " + reason + "\n"
            "No optional OpenCL binding or graphics driver will be installed. Keeping CPU inference active. "
            "The option appears only after `clinfo -l` lists a compatible GPU device."
        )
        return False
    _install_torch(python, "1", force=True)
    print("Installing the optional PyOpenCL host binding (no graphics driver is installed).")
    _run([
        str(python), "-m", "pip", "install", "--upgrade", "--only-binary=pyopencl",
        "pyopencl>=2025.2.6",
    ])
    probe_code = (
        "import json; from sonar2d_generator.runtime import get_intel_opencl_info; "
        "print(json.dumps(get_intel_opencl_info(refresh=True)))"
    )
    result = subprocess.run([str(python), "-c", probe_code], check=False, capture_output=True, text=True)
    info = None
    if result.returncode == 0:
        try:
            info = json.loads(result.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            info = None
    if not info or not info.get("available"):
        details = (info or {}).get("error") or result.stderr.strip() or "No compatible OpenCL image-processing GPU was enumerated."
        print(
            "The OpenCL host binding is installed, but no working image-processing GPU was detected. "
            "The application will keep CPU inference selected. Install a compatible system OpenCL ICD, "
            "then choose OpenCL image operations in Settings. Details: " + details
        )
        return False
    select_code = (
        "from sonar2d_generator.runtime import get_cache_root,set_runtime_preferences; "
        "set_runtime_preferences('GPU (OpenCL image operations)', get_cache_root()); "
        "print('OpenCL image acceleration enabled; AI inference remains CPU.')"
    )
    _run([str(python), "-c", select_code])
    print(f"OpenCL image-processing device detected: {info.get('device_name')}")
    return True


def setup_runtime(*, skip_torch: bool = False, install_torch: bool = False, cpu_only: bool = False, intel_opencl: bool = False, no_pause: bool = False) -> int:
    venv_path = runtime_venv()
    python = venv_path / "bin" / "python"
    first_install = not python.is_file()
    marker = runtime_home() / "setup-version.txt"
    setup_was_completed = marker.is_file()

    if not ((3, 10) <= sys.version_info[:2] < (3, 15)):
        raise RuntimeError(
            f"Soñar2D Generator supports Python 3.10–3.14; detected {sys.version.split()[0]}. "
            "Install a supported Python runtime and rerun setup."
        )
    if not (APP_ROOT / "pyproject.toml").is_file():
        raise RuntimeError(f"Application source not found at {APP_ROOT}.")

    if first_install:
        print("Preparing the Soñar2D managed application runtime.")
        print("System GTK bindings will be reused; Python packages are isolated in the Soñar2D runtime area.")
        runtime_home().mkdir(parents=True, exist_ok=True)
        venv.EnvBuilder(system_site_packages=True, with_pip=True).create(venv_path)
    else:
        print("Updating the existing Soñar2D managed runtime.")

    _run([str(python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    # OpenCV wheel variants share the same cv2 namespace. MediaPipe requires
    # opencv-contrib-python, so remove older base/headless variants from this
    # managed venv before pip installs the app and its optional mocap extra.
    _remove_conflicting_opencv_variants(python)
    # The official .deb ships a prebuilt pure-Python wheel. Installing from this wheel
    # avoids pip writing egg-info/build files into root-owned /opt application files.
    wheel_dir = Path(os.environ.get(
        "SONAR2D_WHEEL_DIR", "/usr/share/sonar2d-generator/wheels"
    )).expanduser()
    packaged_wheels = sorted(wheel_dir.glob("sonar2d_generator-*.whl")) if wheel_dir.is_dir() else []
    if packaged_wheels:
        project_spec = f"{packaged_wheels[-1]}[local,ai,mocap]"
        print(f"Installing Soñar2D from its packaged wheel: {packaged_wheels[-1]}")
    else:
        # A source checkout or developer install may not have a bundled wheel.
        # Stage it under the writable application-data area before invoking pip.
        staged_source = runtime_home() / "staging" / APP_VERSION
        if staged_source.exists():
            shutil.rmtree(staged_source)
        staged_source.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            APP_ROOT,
            staged_source,
            ignore=shutil.ignore_patterns(
                ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
                "build", "dist", "*.egg-info", "*.pyc", "outputs", "models", "checkpoints",
            ),
        )
        project_spec = f"{staged_source}[local,ai,mocap]"
        print(f"Installing Soñar2D from a writable staged source copy: {staged_source}")
    install_command = [
        str(python), "-m", "pip", "install", "--upgrade",
        "--only-binary=numpy,opencv-contrib-python", project_spec,
    ]
    _run(install_command)

    existing_torch = _torch_status(python)
    needs_torch = existing_torch is None
    # A CUDA/HIP build that cannot see its accelerator is commonly inherited from
    # another setup or left in the managed runtime by an interrupted installation.
    # Offer the CPU-default repair instead of silently keeping heavyweight runtime
    # packages on a machine with no working supported GPU.
    unusable_gpu_build = bool(
        existing_torch
        and (existing_torch.get("cuda_build") or existing_torch.get("hip_build"))
        and not existing_torch.get("available")
    )
    should_offer_torch = install_torch or unusable_gpu_build or (needs_torch and (first_install or not setup_was_completed))
    if sum((bool(install_torch), bool(skip_torch), bool(cpu_only), bool(intel_opencl))) > 1:
        raise ValueError("Choose only one of --install-torch, --cpu-only, --opencl-image, or --skip-torch.")
    if intel_opencl:
        _install_intel_opencl(python)
    elif cpu_only:
        _install_torch(python, "1", force=True)
    elif should_offer_torch and not skip_torch:
        intel_opencl_ready, intel_opencl_reason = _system_intel_opencl_preflight()
        menu = [
            "  1) CPU-only [DEFAULT] — installs the CPU wheel only; no NVIDIA/CUDA or ROCm packages",
            "  2) NVIDIA CUDA — only for a compatible NVIDIA GPU and driver",
            "  3) AMD ROCm — only for a supported AMD GPU/Linux/ROCm setup",
        ]
        if intel_opencl_ready:
            menu.append("  4) OpenCL image processing — compatible GPU platform detected; AI inference remains CPU")
            skip_choice = "5"
        else:
            print("Optional image-processing acceleration hidden: " + intel_opencl_reason)
            skip_choice = "4"
        menu.append(f"  {skip_choice}) Skip PyTorch for now (rigging/foliage and non-torch features only)")
        print(
            "\nChoose the PyTorch runtime for this computer:\n"
            + "\n".join(menu)
            + "\n\nNo accelerator is required. For CPU-only use, press Enter for option 1."
        )
        if unusable_gpu_build:
            print("An existing CUDA/ROCm PyTorch build cannot access its accelerator. CPU-only replacement is recommended.")
        if sys.stdin.isatty():
            choice = input("PyTorch option [1 - CPU-only]: ").strip() or "1"
        else:
            print("No interactive terminal detected; skipping PyTorch. Add CPU support later with: sonar2d-generator-setup --cpu-only")
            choice = skip_choice
        if choice == "4" and intel_opencl_ready:
            _install_intel_opencl(python)
        elif choice in {"1", "2", "3"}:
            _install_torch(python, choice, force=(install_torch or unusable_gpu_build))
        elif choice == skip_choice:
            _install_torch(python, "5")
        else:
            raise ValueError(f"Choose 1, 2, 3, or {skip_choice}.")
    elif not skip_torch and _has_torch(python):
        # Install the optional offload helper only after a PyTorch runtime exists.
        # This must never cause pip to resolve/replace the selected Torch backend.
        _install_accelerate_without_resolving_torch(python)
    elif needs_torch and (skip_torch or setup_was_completed):
        print("PyTorch is not installed. Motion capture and deterministic rig tools can still run; add CPU inference later with: sonar2d-generator-setup --cpu-only")

    # Validate that GTK introspection remains visible inside the venv.
    gtk_check = (
        "import gi; gi.require_version('Gtk','4.0'); gi.require_version('Adw','1'); "
        "from gi.repository import Gtk, Adw; print('GTK', Gtk.get_major_version(), 'libadwaita ready')"
    )
    _run([str(python), "-c", gtk_check])

    runtime_home().mkdir(parents=True, exist_ok=True)
    marker = runtime_home() / "setup-version.txt"
    marker.write_text(APP_VERSION + "\n", encoding="utf-8")
    print(
        f"\nSoñar2D Generator {APP_VERSION} runtime is ready.\n"
        "Launch it from the applications menu or run: sonar2d-generator"
    )
    if not no_pause and sys.stdin.isatty():
        input("Press Enter to close this setup window.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the Soñar2D Generator Linux runtime.")
    parser.add_argument("--skip-torch", action="store_true", help="Install app dependencies but skip PyTorch.")
    parser.add_argument("--install-torch", action="store_true", help="Open the CPU/CUDA/ROCm PyTorch installation chooser and allow replacing an existing build.")
    parser.add_argument("--cpu-only", action="store_true", help="Install/replace PyTorch with the CPU-only wheel and remove local NVIDIA/CUDA wheels from the Soñar2D runtime.")
    parser.add_argument("--opencl-image", "--intel-opencl", dest="intel_opencl", action="store_true", help="Enable optional OpenCL image-processing kernels only when a compatible system GPU context is present.")
    parser.add_argument("--no-pause", action="store_true", help="Do not wait for Enter after setup.")
    args = parser.parse_args(argv)
    try:
        return setup_runtime(skip_torch=args.skip_torch, install_torch=args.install_torch, cpu_only=args.cpu_only, intel_opencl=args.intel_opencl, no_pause=args.no_pause)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError, EOFError, KeyboardInterrupt) as exc:
        print(f"\nSetup failed: {exc}", file=sys.stderr)
        print("You can rerun the setup with: sonar2d-generator-setup", file=sys.stderr)
        if not args.no_pause and sys.stdin.isatty():
            input("Press Enter to close this setup window.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
