"""Failure-safe CPU fallbacks for optional sprite enrichments."""
from __future__ import annotations

from typing import Sequence
from PIL import Image


def _refined_cpu_normals(frames, *, pixel_art=False, seamless=False, silhouette_strength=0.72, flip_green=False, detail_strength=0.42):
    from . import normals
    results = []
    for frame in frames:
        profile = bool(pixel_art or normals.detect_pixel_art_profile(frame))
        results.append(normals.height_gradient_normal_map(
            frame, strength=2.0, pixel_art=profile, seamless=seamless,
            silhouette_strength=silhouette_strength, detail_strength=detail_strength,
            flip_green=flip_green,
        ))
    return results


def estimate_normals_safely(
    frames: Sequence[Image.Image], *, steps: int = 10, flip_green: bool = False,
    pixel_art: bool = False, detail_strength: float = 0.42, silhouette_strength: float = 0.72,
    seamless: bool = False,
) -> tuple[list[Image.Image], str, str | None]:
    """Use Marigold when available, otherwise create CPU height-gradient normals.

    The approximation is intentionally explicit in the returned method string
    and warning so metadata never claims the learned model ran when it did not.
    """
    from . import normals
    from .runtime import get_compute_mode, get_intel_opencl_info, INTEL_OPENCL_MODE
    low_memory, available = is_low_memory_cpu_runtime(minimum_available_gib=5.0)
    mode = get_compute_mode()
    intel_info = get_intel_opencl_info() if (low_memory or mode == INTEL_OPENCL_MODE) else {"available": False}
    if mode == INTEL_OPENCL_MODE and not intel_info.get("available"):
        fallback = _refined_cpu_normals(frames, pixel_art=pixel_art, seamless=seamless, detail_strength=detail_strength, silhouette_strength=silhouette_strength, flip_green=flip_green)
        return fallback, "CPU height-gradient fallback", (
            "OpenCL image acceleration became unavailable during generation; used CPU height-gradient normals. "
            "The main sprite export continued."
        )
    if low_memory:
        if intel_info.get("available"):
            from .intel_opencl import height_gradient_normal_map
            try:
                from .normals import detect_pixel_art_profile
                if (seamless or flip_green or pixel_art or detail_strength != 0.42 or silhouette_strength != 0.72
                        or any(detect_pixel_art_profile(frame) for frame in frames)):
                    raise RuntimeError("Requested normal-map edge/channel profile requires the refined CPU image path")
                fallback = [height_gradient_normal_map(frame, strength=2.0) for frame in frames]
                available_text = f"{available:.1f} GiB" if available is not None else "limited memory"
                warning = (
                    f"Only {available_text} of RAM is available. Used the detected Intel OpenCL GPU "
                    f"({intel_info.get('device_name')}) for lightweight height-gradient normals; "
                    "diffusion-based models remain on CPU."
                )
                return fallback, "OpenCL image-operation height-gradient normals", warning
            except Exception as exc:
                fallback = _refined_cpu_normals(frames, pixel_art=pixel_art, seamless=seamless, detail_strength=detail_strength, silhouette_strength=silhouette_strength, flip_green=flip_green)
                available_text = f"{available:.1f} GiB" if available is not None else "limited memory"
                warning = (
                    f"OpenCL image processing failed ({type(exc).__name__}: {exc}) with only "
                    f"{available_text} RAM available; used CPU height-gradient normals instead."
                )
                return fallback, "CPU height-gradient fallback", warning
        fallback = _refined_cpu_normals(frames, pixel_art=pixel_art, seamless=seamless, detail_strength=detail_strength, silhouette_strength=silhouette_strength, flip_green=flip_green)
        available_text = f"{available:.1f} GiB" if available is not None else "limited memory"
        warning = (
            f"Only {available_text} of RAM is available and no compatible accelerator is active; "
            "used CPU height-gradient normals to avoid a large diffusion-model load."
        )
        return fallback, "CPU height-gradient fallback", warning
    if mode == INTEL_OPENCL_MODE and not low_memory:
        from .intel_opencl import height_gradient_normal_map
        try:
            from .normals import detect_pixel_art_profile
            if (seamless or flip_green or pixel_art or detail_strength != 0.42 or silhouette_strength != 0.72
                    or any(detect_pixel_art_profile(frame) for frame in frames)):
                raise RuntimeError("Requested normal-map edge/channel profile requires the refined CPU image path")
            result = [height_gradient_normal_map(frame, strength=2.0) for frame in frames]
            return result, "OpenCL image-operation height-gradient normals", None
        except Exception as exc:
            result = _refined_cpu_normals(frames, pixel_art=pixel_art, seamless=seamless, detail_strength=detail_strength, silhouette_strength=silhouette_strength, flip_green=flip_green)
            return result, "CPU height-gradient fallback", f"OpenCL image processing failed ({type(exc).__name__}: {exc}); CPU normals were used."
    try:
        result = normals.estimate_sequence(
            frames, steps=steps, flip_green=flip_green, pixel_art=pixel_art,
            detail_strength=detail_strength, silhouette_strength=silhouette_strength, seamless=seamless,
        )
        return result, "Marigold Normals", None
    except Exception as exc:
        fallback = _refined_cpu_normals(frames, pixel_art=pixel_art, seamless=seamless, detail_strength=detail_strength, silhouette_strength=silhouette_strength, flip_green=flip_green)
        warning = (
            f"Marigold normal estimation was unavailable ({type(exc).__name__}); "
            "approximate CPU height-gradient normal maps were generated instead."
        )
        return fallback, "CPU height-gradient fallback", warning
    finally:
        normals.unload_normals_pipeline()


def available_ram_gib() -> float | None:
    """Return currently available physical RAM without requiring psutil."""
    try:
        import psutil
        return float(psutil.virtual_memory().available) / (1024 ** 3)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as stream:
            fields = {}
            for line in stream:
                if line.startswith(("MemAvailable:", "MemFree:", "Buffers:", "Cached:")):
                    key, value, *_ = line.split()
                    fields[key.rstrip(":")] = int(value) * 1024
            available = fields.get("MemAvailable")
            if available is None:
                available = sum(fields.get(key, 0) for key in ("MemFree", "Buffers", "Cached"))
            return float(available) / (1024 ** 3) if available else None
    except (OSError, ValueError):
        return None


def is_low_memory_cpu_runtime(*, minimum_available_gib: float = 5.0) -> tuple[bool, float | None]:
    """Detect low-memory, non-accelerated runtimes without importing Torch unnecessarily.

    On CPU-only machines this avoids importing the large Torch package merely to
    discover that there is no GPU. CUDA/ROCm probing happens only when the device
    node or an explicit runtime setting indicates an accelerator may be present.
    """
    from pathlib import Path
    try:
        from .runtime import get_compute_mode
        mode = get_compute_mode()
    except Exception:
        mode = "auto"

    accelerated = mode in {"GPU (NVIDIA CUDA)", "GPU (AMD ROCm)"}
    if mode == "auto":
        has_gpu_device = Path("/dev/nvidiactl").exists() or Path("/dev/kfd").exists()
        if has_gpu_device:
            try:
                import torch
                accelerated = bool(torch.cuda.is_available())
            except Exception:
                accelerated = False

    available = available_ram_gib()
    return (not accelerated and available is not None and available < float(minimum_available_gib)), available
