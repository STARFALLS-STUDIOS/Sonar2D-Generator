"""Shared local compute, model-cache, and persistent settings utilities.

The Colab path deliberately retains Hugging Face's default cache behavior. The
local launcher opts into a dedicated, persistent Soñar2D cache and explicit
CPU/CUDA device selection before importing model backends.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

OPENCL_IMAGE_MODE = "GPU (OpenCL image operations)"
INTEL_OPENCL_MODE = OPENCL_IMAGE_MODE  # legacy settings/API alias
# Optional image processing is added only after a working OpenCL GPU context
# is verified. Display-adapter detection alone never implies compute availability.
VALID_COMPUTE_MODES = ("Auto", "CPU", "GPU (NVIDIA CUDA)", "GPU (AMD ROCm)")


def get_available_compute_modes(*, refresh: bool = False) -> tuple[str, ...]:
    """Return only compute modes that can actually be honored on this system."""
    modes = list(VALID_COMPUTE_MODES)
    if intel_opencl_is_available(refresh=refresh):
        modes.append(OPENCL_IMAGE_MODE)
    return tuple(modes)


def _default_cache_root() -> Path:
    configured = os.environ.get("SONAR2D_MODEL_CACHE_DIR")
    if configured:
        return Path(configured).expanduser()
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
    return xdg_cache / "sonar2d-generator"


def _settings_path() -> Path:
    explicit = os.environ.get("SONAR2D_SETTINGS_FILE")
    if explicit:
        return Path(explicit).expanduser()
    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")).expanduser()
    return xdg_config / "sonar2d-generator" / "settings.json"


def load_settings() -> dict[str, Any]:
    """Load persisted local preferences; malformed files safely fall back to defaults."""
    try:
        value = json.loads(_settings_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def save_settings(values: dict[str, Any]) -> None:
    """Atomically persist the supplied settings dictionary."""
    path = _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def get_cache_root() -> Path:
    """Directory containing the dedicated Hugging Face cache and optional weights."""
    settings = load_settings()
    configured = os.environ.get("SONAR2D_MODEL_CACHE_DIR") or settings.get("cache_root")
    return Path(configured).expanduser() if configured else _default_cache_root()


def get_hf_hub_cache() -> Path:
    """The exact directory passed as cache_dir to Hugging Face model loaders."""
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit and not os.environ.get("SONAR2D_LOCAL_MODE"):
        return Path(explicit).expanduser()
    return get_cache_root() / "huggingface" / "hub"


def configure_model_cache() -> Path | None:
    """Configure a dedicated local cache before Diffusers/Transformers are imported.

    Returns None in Colab/non-local mode so the notebook keeps its normal cache.
    Explicit ``cache_dir`` arguments are also supplied to model loaders, allowing
    the cache directory to be changed from the local dashboard during a session.
    """
    if os.environ.get("SONAR2D_LOCAL_MODE") != "1":
        return None
    root = get_cache_root()
    hf_home = root / "huggingface"
    hub_cache = hf_home / "hub"
    try:
        hub_cache.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Cannot create the model cache at {hub_cache}: {exc}") from exc
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hub_cache)
    os.environ["SONAR2D_MODEL_CACHE_DIR"] = str(root)
    return hub_cache


def get_model_cache_kwargs() -> dict[str, str]:
    """Return cache_dir kwargs for HF loaders, without changing Colab defaults."""
    if os.environ.get("SONAR2D_LOCAL_MODE") == "1":
        return {"cache_dir": str(get_hf_hub_cache())}
    return {}


def get_compute_mode() -> str:
    """Return Auto, CPU, an AI inference accelerator, or optional OpenCL image operations."""
    override = os.environ.get("SONAR2D_COMPUTE_MODE")
    if override:
        normalized = normalize_compute_mode(override)
        if normalized == OPENCL_IMAGE_MODE and not intel_opencl_is_available():
            return "Auto"
        return normalized
    # The Colab/legacy app path does not consume local desktop preferences.
    if os.environ.get("SONAR2D_LOCAL_MODE") != "1":
        return "Auto"
    value = load_settings().get("compute_mode", "Auto")
    try:
        normalized = normalize_compute_mode(value)
    except ValueError:
        return "Auto"
    # A saved Intel OpenCL preference must not survive as an active choice when
    # the system no longer exposes a usable Intel GPU ICD. Keep inference safe.
    if normalized == OPENCL_IMAGE_MODE and not intel_opencl_is_available():
        return "Auto"
    return normalized


def normalize_compute_mode(value: str) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        "auto": "Auto", "automatic": "Auto",
        "cpu": "CPU",
        "gpu": "GPU (NVIDIA CUDA)",
        "cuda": "GPU (NVIDIA CUDA)",
        "gpu (cuda)": "GPU (NVIDIA CUDA)",
        "nvidia": "GPU (NVIDIA CUDA)",
        "nvidia cuda": "GPU (NVIDIA CUDA)",
        "gpu (nvidia cuda)": "GPU (NVIDIA CUDA)",
        "amd": "GPU (AMD ROCm)",
        "rocm": "GPU (AMD ROCm)",
        "hip": "GPU (AMD ROCm)",
        "gpu (amd rocm)": "GPU (AMD ROCm)",
        "gpu (rocm)": "GPU (AMD ROCm)",
        "intel": OPENCL_IMAGE_MODE,
        "opencl": OPENCL_IMAGE_MODE,
        "intel opencl": OPENCL_IMAGE_MODE,
        "gpu (intel opencl)": OPENCL_IMAGE_MODE,
        "gpu (intel opencl · image operations)": OPENCL_IMAGE_MODE,
        "gpu (opencl image operations)": OPENCL_IMAGE_MODE,
        "gpu (intel opencl · image operations only)": OPENCL_IMAGE_MODE,
        "intel hd graphics 4400": OPENCL_IMAGE_MODE,
    }
    if text not in aliases:
        raise ValueError("Choose Auto, CPU, a supported inference GPU, or GPU (OpenCL image operations).")
    return aliases[text]


_INTEL_OPENCL_INFO_CACHE: dict[str, Any] | None = None


def get_intel_opencl_info(*, refresh: bool = False) -> dict[str, Any]:
    """Detect an Intel GPU exposed by the system OpenCL ICD.

    This is deliberately independent of PyTorch. Intel HD Graphics 4400 is a
    Haswell/Gen7.5 device and is not a supported PyTorch XPU target; Soñar2D
    uses OpenCL only for lightweight image kernels when a compatible driver is
    already installed. The application never installs or replaces graphics drivers.
    """
    global _INTEL_OPENCL_INFO_CACHE
    if _INTEL_OPENCL_INFO_CACHE is not None and not refresh:
        return dict(_INTEL_OPENCL_INFO_CACHE)
    result: dict[str, Any] = {
        "available": False,
        "backend": "OpenCL image operations",
        "device_name": "Not detected",
        "platform_name": "Unavailable",
        "device_version": "Unknown",
        "driver_version": "Unknown",
        "opencl_c_version": "Unknown",
        "global_memory_bytes": 0,
        "error": None,
    }
    try:
        import pyopencl as cl
        platforms = cl.get_platforms()
        candidates = []
        for platform in platforms:
            try:
                devices = platform.get_devices(device_type=cl.device_type.GPU)
            except Exception:
                continue
            for device in devices:
                vendor = str(getattr(device, "vendor", ""))
                platform_vendor = str(getattr(platform, "vendor", ""))
                if "intel" not in vendor.lower() and "intel" not in platform_vendor.lower():
                    continue
                candidates.append((platform, device))
        if not candidates:
            result["error"] = "No compatible OpenCL image-processing device was enumerated by the installed system driver."
        else:
            platform, device = candidates[0]
            # Create a context now; some stale ICD entries enumerate a device but
            # fail at context creation. Such a device must not be offered as usable.
            cl.Context(devices=[device])
            result.update({
                "available": True,
                "device_name": str(getattr(device, "name", "Intel GPU")).strip(),
                "platform_name": str(getattr(platform, "name", "OpenCL" )).strip(),
                "device_version": str(getattr(device, "version", "Unknown")),
                "driver_version": str(getattr(device, "driver_version", "Unknown")),
                "opencl_c_version": str(getattr(device, "opencl_c_version", "Unknown")),
                "global_memory_bytes": int(getattr(device, "global_mem_size", 0) or 0),
                "error": None,
            })
    except ImportError:
        result["error"] = "PyOpenCL is not installed in the Soñar2D runtime; system OpenCL availability has not been probed by PyOpenCL."
    except Exception as exc:
        result["error"] = f"OpenCL probe failed: {type(exc).__name__}: {exc}"
    _INTEL_OPENCL_INFO_CACHE = dict(result)
    return result


def get_intel_opencl_device(*, refresh: bool = False):
    """Return (pyopencl module, selected Intel GPU device) or raise an actionable error."""
    info = get_intel_opencl_info(refresh=refresh)
    if not info.get("available"):
        raise RuntimeError(info.get("error") or "No usable OpenCL image-processing device was detected.")
    import pyopencl as cl
    for platform in cl.get_platforms():
        for device in platform.get_devices(device_type=cl.device_type.GPU):
            vendor = str(getattr(device, "vendor", ""))
            platform_vendor = str(getattr(platform, "vendor", ""))
            if "intel" in vendor.lower() or "intel" in platform_vendor.lower():
                if str(getattr(device, "name", "")).strip() == info["device_name"]:
                    return cl, device
    raise RuntimeError("The OpenCL image-processing device disappeared after detection. Refresh the system driver or select Auto/CPU.")


def intel_opencl_is_available(*, refresh: bool = False) -> bool:
    return bool(get_intel_opencl_info(refresh=refresh).get("available"))


def get_gpu_backend(torch_module=None) -> str:
    """Identify an available PyTorch GPU backend as AMD ROCm or NVIDIA CUDA."""
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            return "Unavailable"
    try:
        if not bool(torch_module.cuda.is_available()):
            return "Unavailable"
    except Exception:
        return "Unavailable"
    version = getattr(torch_module, "version", None)
    hip_version = getattr(version, "hip", None) if version is not None else None
    if hip_version:
        return "AMD ROCm"
    cuda_version = getattr(version, "cuda", None) if version is not None else None
    # Compatibility for lightweight test shims / legacy builds which expose
    # torch.cuda but omit torch.version metadata.
    if cuda_version or version is None or not hasattr(version, "hip"):
        return "NVIDIA CUDA"
    return "Unavailable"


def get_compute_device_for_backend_mode(mode: str, torch_module=None) -> str:
    """Resolve a preference to the PyTorch device string, validating the backend.

    PyTorch's ROCm build intentionally exposes the CUDA API and uses the
    ``cuda`` device string. ``torch.version.hip`` identifies AMD ROCm builds.
    """
    normalized = normalize_compute_mode(mode)
    if normalized == "CPU":
        return "cpu"
    if normalized == INTEL_OPENCL_MODE:
        # This device is not a PyTorch CUDA/ROCm/XPU device. Torch/Diffusers
        # operations remain on CPU. OpenCL availability is validated when the
        # preference is saved and checked again by the image-kernel caller; if a
        # driver disappears later, model inference can still safely use CPU.
        return "cpu"
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError as exc:
            if normalized == "Auto":
                return "cpu"
            raise RuntimeError("GPU mode requires a compatible CUDA- or ROCm-enabled PyTorch build.") from exc
    backend = get_gpu_backend(torch_module)
    if normalized == "GPU (NVIDIA CUDA)" and backend != "NVIDIA CUDA":
        raise RuntimeError(
            "GPU (NVIDIA CUDA) is selected, but PyTorch cannot detect CUDA on a working NVIDIA device. "
            "Install a CUDA-enabled PyTorch build matching your driver, or select Auto/CPU."
        )
    if normalized == "GPU (AMD ROCm)" and backend != "AMD ROCm":
        raise RuntimeError(
            "GPU (AMD ROCm) is selected, but PyTorch cannot detect an available ROCm/HIP device. "
            "Install the ROCm-enabled PyTorch build supported by your exact AMD GPU and Linux distribution."
        )
    if normalized == "Auto":
        return "cuda" if backend in {"AMD ROCm", "NVIDIA CUDA"} else "cpu"
    # AMD ROCm PyTorch uses the 'cuda' device string by design.
    return "cuda"


def get_compute_device(torch_module=None) -> str:
    """Resolve the selected mode to a PyTorch device string.

    OpenCL image mode is intentionally returned as ``cpu`` here: it only accelerates
    explicit OpenCL image kernels, not PyTorch/Diffusers inference.
    """
    mode = get_compute_mode()
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError as exc:
            if mode in {"Auto", "CPU", INTEL_OPENCL_MODE}:
                return "cpu"
            raise RuntimeError("GPU mode needs a compatible CUDA- or ROCm-enabled PyTorch build.") from exc
    return get_compute_device_for_backend_mode(mode, torch_module)

def get_torch_dtype(torch_module, device: str | None = None):
    """Use half precision on CUDA and full precision on CPU for compatibility."""
    resolved = device or get_compute_device(torch_module)
    return torch_module.float16 if resolved == "cuda" else torch_module.float32


def set_runtime_preferences(compute_mode: str, cache_root: str | Path) -> dict[str, str]:
    """Validate and persist device/cache settings for subsequent model loads."""
    normalized = normalize_compute_mode(compute_mode)
    root = Path(cache_root).expanduser().resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe = root / ".sonar2d-write-test"
        probe.write_text("ok", encoding="ascii")
        probe.unlink()
    except OSError as exc:
        raise RuntimeError(f"The selected model-cache folder is not writable: {root}: {exc}") from exc

    # Validate explicitly selected GPU backend before persisting a setting that cannot be honored.
    if normalized == INTEL_OPENCL_MODE:
        if not intel_opencl_is_available(refresh=True):
            details = get_intel_opencl_info().get("error") or "No OpenCL image-processing device is available."
            raise RuntimeError(
                "OpenCL image processing was selected, but no compatible GPU context was detected. "
                f"{details} Install a compatible system OpenCL driver and the optional OpenCL host binding, "
                "or choose Auto/CPU. PyTorch model inference remains on CPU for this optional image-processing mode."
            )
    elif normalized in {"GPU (NVIDIA CUDA)", "GPU (AMD ROCm)"}:
        get_compute_device_for_backend_mode(normalized)

    values = load_settings()
    values.update({"compute_mode": normalized, "cache_root": str(root)})
    save_settings(values)
    os.environ["SONAR2D_MODEL_CACHE_DIR"] = str(root)
    os.environ["SONAR2D_COMPUTE_MODE"] = normalized
    if os.environ.get("SONAR2D_LOCAL_MODE") == "1":
        configure_model_cache()
    return {"compute_mode": normalized, "cache_root": str(root)}


def get_compute_device_for_mode(mode: str) -> str:
    """Resolve a proposed mode without changing the saved preference."""
    return get_compute_device_for_backend_mode(mode)


def _format_bytes(number: int) -> str:
    value = float(number)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def list_cached_models() -> list[dict[str, str]]:
    """List cached Hugging Face model repositories from this application's cache."""
    cache_dir = get_hf_hub_cache()
    if not cache_dir.exists():
        return []
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir(cache_dir=str(cache_dir))
        rows = []
        for repo in sorted(info.repos, key=lambda item: item.repo_id.lower()):
            rows.append({
                "model": repo.repo_id,
                "type": repo.repo_type,
                "size": _format_bytes(int(repo.size_on_disk)),
                "revisions": str(len(repo.revisions)),
            })
        return rows
    except Exception:
        rows = []
        for path in sorted(cache_dir.glob("models--*")):
            if path.is_dir():
                model = path.name[len("models--"):].replace("--", "/")
                size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
                rows.append({"model": model, "type": "model", "size": _format_bytes(size), "revisions": "?"})
        return rows


def get_cache_summary() -> dict[str, Any]:
    cache_dir = get_hf_hub_cache()
    rows = list_cached_models()
    total_size = 0
    if cache_dir.exists():
        total_size = sum(path.stat().st_size for path in cache_dir.rglob("*") if path.is_file())
    return {
        "root": str(get_cache_root()),
        "hub_cache": str(cache_dir),
        "models": rows,
        "model_count": len(rows),
        "size_bytes": total_size,
        "size_human": _format_bytes(total_size),
    }


def clear_model_cache() -> dict[str, Any]:
    """Remove only this application's Hugging Face Hub cache, never other caches."""
    expected_path = get_cache_root() / "huggingface" / "hub"
    if expected_path.is_symlink():
        raise RuntimeError("Refusing to clear cache: the dedicated Hub cache path is a symlink.")
    cache_dir = get_hf_hub_cache().resolve()
    safe_root = expected_path.resolve()
    if cache_dir != safe_root:
        raise RuntimeError("Refusing to clear cache: the target directory is outside the dedicated Soñar2D cache.")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return get_cache_summary()


_INTEL_PCI_GRAPHICS_NAMES = {
    # Intel Gen7 / Haswell integrated graphics identifiers. This is deliberately
    # a small explicit table: unknown IDs are reported generically, not guessed.
    "041e": "Intel HD Graphics 4400",
    "0a16": "Intel HD Graphics 4400",
    "0a06": "Intel HD Graphics 4400",
    "0412": "Intel HD Graphics 4600",
    "0416": "Intel HD Graphics 4600",
    "0a1e": "Intel HD Graphics 4200",
    "0a26": "Intel HD Graphics 5000",
    "0a2e": "Intel Iris Graphics 5100",
    "0d22": "Intel Iris Pro Graphics 5200",
}


def get_intel_graphics_devices(
    *,
    pci_root: str | Path = "/sys/bus/pci/devices",
    drm_root: str | Path = "/sys/class/drm",
) -> list[dict[str, str]]:
    """Detect Intel PCI display hardware independently of OpenCL/PyTorch.

    PCI vendor/device IDs, the bound kernel driver and DRM render nodes are
    read from sysfs. This detects the display GPU even when no OpenCL ICD is
    installed. It intentionally makes no claim about compute capability.
    """
    root = Path(pci_root)
    drm = Path(drm_root)
    devices: list[dict[str, str]] = []
    if not root.exists():
        return devices
    for path in sorted(root.glob("*")):
        try:
            vendor = (path / "vendor").read_text(encoding="ascii").strip().lower()
            class_code = (path / "class").read_text(encoding="ascii").strip().lower()
            if vendor != "0x8086" or not class_code.startswith("0x03"):
                continue
            device_id = (path / "device").read_text(encoding="ascii").strip().lower().removeprefix("0x")
            subsystem_vendor = (path / "subsystem_vendor").read_text(encoding="ascii").strip().lower().removeprefix("0x") if (path / "subsystem_vendor").exists() else ""
            subsystem_device = (path / "subsystem_device").read_text(encoding="ascii").strip().lower().removeprefix("0x") if (path / "subsystem_device").exists() else ""
            driver_link = path / "driver"
            try:
                driver = driver_link.resolve().name if driver_link.exists() else "not bound"
            except OSError:
                driver = "unknown"
            render_nodes: list[str] = []
            try:
                for node in drm.glob("renderD*"):
                    device_link = node / "device"
                    if device_link.exists() and device_link.resolve() == path.resolve():
                        render_nodes.append(f"/dev/dri/{node.name}")
            except OSError:
                pass
            name = _INTEL_PCI_GRAPHICS_NAMES.get(device_id, "Intel integrated graphics")
            generation = "Haswell / Gen7" if device_id in {"041e", "0a16", "0a06", "0412", "0416", "0a1e", "0a26", "0a2e", "0d22"} else "Intel graphics"
            devices.append({
                "name": name,
                "vendor_id": "8086",
                "device_id": device_id,
                "pci_id": f"8086:{device_id}",
                "pci_address": path.name,
                "generation": generation,
                "driver": driver,
                "render_nodes": ", ".join(sorted(render_nodes)) or "none detected",
                "subsystem_id": f"{subsystem_vendor}:{subsystem_device}" if subsystem_vendor and subsystem_device else "unknown",
            })
        except (OSError, UnicodeError):
            continue
    return devices


def get_intel_graphics_hardware() -> list[str]:
    """Return readable Intel GPU identities without requiring an OpenCL driver."""
    output = []
    for device in get_intel_graphics_devices():
        output.append(
            f"{device['name']} · {device['generation']} · PCI {device['pci_id']} · "
            f"driver {device['driver']} · render {device['render_nodes']}"
        )
    return output


def get_system_opencl_status() -> str:
    """Summarize the system OpenCL ICD state without installing any driver."""
    import subprocess
    import shutil
    clinfo = shutil.which("clinfo")
    if clinfo:
        try:
            result = subprocess.run([clinfo, "-l"], check=False, capture_output=True, text=True, timeout=3.0)
            output = (result.stdout or "") + "\n" + (result.stderr or "")
            platform_lines = [line.strip() for line in output.splitlines() if line.strip().lower().startswith("platform #")]
            if result.returncode == 0 and not platform_lines:
                return "Unavailable — clinfo reports zero OpenCL platforms"
            if platform_lines:
                return "System OpenCL platforms: " + "; ".join(platform_lines[:3])
            return "Unavailable — clinfo could not enumerate OpenCL platforms"
        except (OSError, subprocess.SubprocessError):
            pass
    vendor_files = []
    for folder in (Path("/etc/OpenCL/vendors"), Path("/usr/share/OpenCL/vendors")):
        try:
            vendor_files.extend(folder.glob("*.icd"))
        except OSError:
            pass
    if not vendor_files:
        return "Unavailable — no OpenCL vendor ICD is registered"
    return "Not verified — vendor ICD file exists, but clinfo is unavailable"


def get_intel_pytorch_xpu_status(torch_module=None, *, haswell: bool = False) -> str:
    """Report PyTorch XPU separately from PCI detection and OpenCL support."""
    if haswell:
        return "Unavailable — Haswell / Gen7 is not a supported PyTorch XPU target"
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            return "Unavailable — PyTorch is not installed"
    xpu = getattr(torch_module, "xpu", None)
    if xpu is None:
        return "Unavailable — this PyTorch build has no XPU backend"
    try:
        if xpu.is_available():
            count = int(xpu.device_count())
            names = [str(xpu.get_device_name(index)) for index in range(count)]
            return "Available — " + ", ".join(names)
    except Exception as exc:
        return f"Unavailable — PyTorch XPU probe failed: {type(exc).__name__}: {exc}"
    return "Unavailable — no supported Intel XPU device is exposed to PyTorch"

def get_system_info() -> dict[str, str]:
    """Collect CPU, memory, compute-backend and independent Intel GPU diagnostics."""
    import platform

    intel_devices = get_intel_graphics_devices()
    primary_intel = intel_devices[0] if intel_devices else None
    haswell = bool(primary_intel and primary_intel.get("generation") == "Haswell / Gen7")
    intel_opencl = get_intel_opencl_info(refresh=True)
    opencl_system = get_system_opencl_status() if primary_intel else "Not applicable"
    info = {
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": str(os.cpu_count() or "unknown"),
        "device_mode": get_compute_mode(),
        "gpu_backend": "Unavailable",
        "active_device": "CPU (PyTorch not installed)",
        "gpu_name": "Not detected",
        "gpu_memory": "Unavailable",
        "gpu_compute_status": "No supported GPU compute backend detected",
        "intel_hardware": "; ".join(get_intel_graphics_hardware()) or "Not detected",
        "intel_opencl": opencl_system,
        "intel_pytorch_xpu": get_intel_pytorch_xpu_status(haswell=haswell) if primary_intel else "Not applicable — no Intel display GPU detected",
        "ram": "Unavailable",
        "swap": "Unavailable",
    }
    try:
        import psutil
        info["ram"] = f"{_format_bytes(psutil.virtual_memory().total)} total · {_format_bytes(psutil.virtual_memory().available)} available"
        swap = psutil.swap_memory()
        info["swap"] = f"{_format_bytes(swap.total)} total · {_format_bytes(swap.free)} available · {swap.percent:.1f}% used"
    except Exception:
        pass

    torch_module = None
    try:
        import torch as torch_module
        device = get_compute_device(torch_module)
        backend = get_gpu_backend(torch_module)
        info["gpu_backend"] = backend
        info["active_device"] = f"GPU ({backend})" if device == "cuda" else "CPU"
        if device == "cuda":
            info["gpu_name"] = torch_module.cuda.get_device_name(0)
            props = torch_module.cuda.get_device_properties(0)
            info["gpu_memory"] = _format_bytes(int(props.total_memory))
            info["gpu_compute_status"] = f"Available — {backend}"
        elif not primary_intel:
            info["gpu_compute_status"] = "Unavailable — using CPU inference"
    except Exception as exc:
        info["active_device"] = f"CPU inference · {type(exc).__name__}: {exc}"

    if primary_intel:
        info["intel_hardware"] = "; ".join(get_intel_graphics_hardware())
        info["intel_pytorch_xpu"] = get_intel_pytorch_xpu_status(torch_module, haswell=haswell)
        # Preserve an active discrete NVIDIA/AMD backend on hybrid systems.
        # Only promote the Intel iGPU to the headline GPU when no other
        # PyTorch compute backend is actually available.
        if not str(info.get("gpu_compute_status", "")).startswith("Available —"):
            info["gpu_name"] = primary_intel["name"]
            info["gpu_memory"] = "Shared system memory (integrated graphics; no dedicated VRAM)"
            info["gpu_backend"] = "Intel integrated graphics detected"
            info["gpu_compute_status"] = "Limited — display/graphics device detected; no supported PyTorch GPU backend"
            info["active_device"] = f"CPU inference · {primary_intel['name']} detected; PyTorch XPU unavailable"
        if intel_opencl.get("available"):
            info["intel_opencl"] = (
                f"Available — {intel_opencl['device_name']} · {intel_opencl['device_version']} · "
                f"driver {intel_opencl['driver_version']}"
            )
            if get_compute_mode() == OPENCL_IMAGE_MODE:
                info["gpu_compute_status"] = "Limited — OpenCL image kernels only; AI inference remains CPU"
                info["active_device"] = f"CPU inference + OpenCL image kernels ({intel_opencl['device_name']})"
        else:
            if get_compute_mode() == OPENCL_IMAGE_MODE:
                info["device_mode"] = "Auto (optional image acceleration unavailable; using CPU)"
            info["intel_opencl"] = opencl_system
    elif intel_opencl.get("available"):
        info["intel_opencl"] = f"Available — {intel_opencl['device_name']}"

    return info


# Configure the dedicated cache before a backend can import Diffusers/Transformers.
configure_model_cache()
