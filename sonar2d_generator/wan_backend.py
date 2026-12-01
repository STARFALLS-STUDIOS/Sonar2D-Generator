# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

"""Local first/middle/last-frame video generation using Wan2.1-Fun 1.3B.

The model weights are Apache-2.0 and are downloaded once from Hugging Face into
the application model cache. DiffSynth-Studio is an Apache-2.0 runtime used to
run the open weights. No hosted inference API, subscription account, generation
credits or per-call service is used.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import gc
import importlib.util
import os

from PIL import Image

MODEL_ID = "alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP"
CONTROL_MODEL_ID = "alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control"
MODEL_LICENSE = "Apache-2.0"
DIFFSYNTH_COMMIT = "f1a21def4c78aebe8c83b8872f424d7eff029412"
_PIPELINE = None
_PIPELINE_MODEL_ID: str | None = None


def _cache_root() -> Path:
    """Use the app's persistent cache preference, with a dedicated Wan subfolder."""
    configured = os.environ.get("SONAR2D_MODEL_CACHE")
    if configured:
        root = Path(configured).expanduser()
    else:
        # Respect the cache path selected in the GTK/local dashboard instead of
        # silently putting the video checkpoint on a different drive.
        from .runtime import get_cache_root
        root = get_cache_root() / "wan"
    root.mkdir(parents=True, exist_ok=True)
    return root


def unload_pipeline() -> None:
    global _PIPELINE, _PIPELINE_MODEL_ID
    _PIPELINE = None
    _PIPELINE_MODEL_ID = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        elif hasattr(torch, "backends") and getattr(torch.backends, "mps", None) is not None:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    except Exception:
        pass


def _detect_accelerator(torch: Any) -> dict[str, Any]:
    """Prefer available GPUs without silently falling back to CPU inference.

    PyTorch ROCm intentionally exposes its accelerator through ``torch.cuda``;
    ``torch.version.hip`` distinguishes it from NVIDIA CUDA. DiffSynth documents
    MPS as another supported device selection for Apple Silicon.
    """
    if bool(torch.cuda.is_available()):
        is_rocm = getattr(getattr(torch, "version", None), "hip", None) is not None
        props = torch.cuda.get_device_properties(0)
        capability = None
        if not is_rocm:
            try:
                capability = tuple(int(x) for x in torch.cuda.get_device_capability(0))
            except Exception:
                capability = None
        try:
            bf16 = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16 = False
        return {
            "device": "cuda", "kind": "rocm" if is_rocm else "cuda",
            "device_name": str(props.name),
            "total_memory_gb": round(float(props.total_memory) / (1024 ** 3), 2),
            "compute_capability": list(capability) if capability else None,
            "bfloat16_supported": bf16,
            "nvidia_quantization_allowed": not is_rocm,
        }
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None:
        try:
            if bool(mps.is_available()):
                return {
                    "device": "mps", "kind": "mps", "device_name": "Apple Silicon GPU",
                    "total_memory_gb": None, "compute_capability": None,
                    "bfloat16_supported": False, "nvidia_quantization_allowed": False,
                }
        except Exception:
            pass
    return {
        "device": "cpu", "kind": "cpu", "device_name": "CPU",
        "total_memory_gb": None, "compute_capability": None,
        "bfloat16_supported": False, "nvidia_quantization_allowed": False,
    }


def _select_quantization(torch: Any, QuantizeConfig: Any, gpu_capability: tuple[int, int], *, allow_nvidia: bool = True):
    """Choose a quantizer only on NVIDIA GPU architectures it supports.

    EntroPack INT8 needs SM80+ and CUDA PyTorch 2.10+. bitsandbytes NF4 is
    retained as the fallback for NVIDIA cards such as T4/SM75. ROCm and MPS
    avoid NVIDIA-specific quantizers and use DiffSynth device offload instead.
    """
    if not allow_nvidia:
        return None, "accelerator_native_offload"
    major, minor = gpu_capability
    torch_version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
    has_entropack = importlib.util.find_spec("entropack") is not None
    if (major, minor) >= (8, 0) and torch_version >= (2, 10) and has_entropack:
        return QuantizeConfig(method="entropack_lossy_quant_int8_raw"), "entropack_int8"
    has_bitsandbytes = importlib.util.find_spec("bitsandbytes") is not None
    if has_bitsandbytes:
        return QuantizeConfig(method="bitsandbytes_nf4"), "bitsandbytes_nf4"
    return None, "accelerator_offload_no_quantization"


def runtime_capabilities() -> dict[str, Any]:
    """Report supported accelerator information without downloading weights."""
    try:
        import torch
    except Exception as exc:
        return {"torch_available": False, "error": str(exc), "cuda_available": False,
                "device": "unavailable", "ai_video_supported": False}
    accelerator = _detect_accelerator(torch)
    return {
        "torch_available": True,
        "torch_version": str(torch.__version__),
        "cuda_available": accelerator["kind"] == "cuda",
        "rocm_available": accelerator["kind"] == "rocm",
        "mps_available": accelerator["kind"] == "mps",
        "accelerator_available": accelerator["kind"] in ("cuda", "rocm", "mps"),
        "ai_video_supported": accelerator["kind"] in ("cuda", "rocm", "mps"),
        **accelerator,
    }


def _load_pipeline(model_id: str = MODEL_ID):
    global _PIPELINE, _PIPELINE_MODEL_ID
    if _PIPELINE is not None and _PIPELINE_MODEL_ID == model_id:
        return _PIPELINE
    if _PIPELINE is not None and _PIPELINE_MODEL_ID != model_id:
        unload_pipeline()
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("AI video generation requires a working PyTorch installation for a supported accelerator.") from exc

    accelerator = _detect_accelerator(torch)
    device = accelerator["device"]
    if device == "cpu":
        raise RuntimeError(
            "AI video generation requires a supported accelerator (NVIDIA CUDA, AMD ROCm, or Apple MPS). "
            "Soñar2D will not silently switch this heavyweight video model to CPU inference. "
            "Use the CPU-compatible rig/Layered workflows or install an accelerator-enabled PyTorch build."
        )

    try:
        from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
        from diffsynth.core.quant import QuantizeConfig
    except Exception as exc:
        raise RuntimeError(
            "The free local AI engine requires DiffSynth-Studio and its non-PyTorch runtime dependencies. "
            "Run the supplied AI setup script, then restart Soñar2D. The setup preserves your existing PyTorch build."
        ) from exc

    cache_root = _cache_root()
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(cache_root)
    os.environ["DIFFSYNTH_DOWNLOAD_SOURCE"] = "HuggingFace"
    dtype = torch.bfloat16 if accelerator["bfloat16_supported"] else torch.float16
    vram_config = {
        "offload_dtype": dtype,
        "offload_device": "cpu",
        "onload_dtype": dtype,
        "onload_device": device,
        "preparing_dtype": dtype,
        "preparing_device": device,
        "computation_dtype": dtype,
        "computation_device": device,
    }
    quantization_route = "accelerator_native_offload"
    if device == "cuda" and accelerator["nvidia_quantization_allowed"]:
        capability = tuple(accelerator.get("compute_capability") or (0, 0))
        try:
            quant_config, quantization_route = _select_quantization(
                torch, QuantizeConfig, capability, allow_nvidia=True,
            )
        except Exception as exc:
            quant_config, quantization_route = None, f"accelerator_offload_no_quantization (quantizer unavailable: {exc})"
        if quant_config is not None:
            vram_config["quantize"] = quant_config

    configs = [
        ModelConfig(
            model_id=model_id, origin_file_pattern="diffusion_pytorch_model*.safetensors",
            download_source="huggingface", local_model_path=str(cache_root), **vram_config,
        ),
        ModelConfig(
            model_id=model_id, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
            download_source="huggingface", local_model_path=str(cache_root), **vram_config,
        ),
        ModelConfig(
            model_id=model_id, origin_file_pattern="Wan2.1_VAE.pth",
            download_source="huggingface", local_model_path=str(cache_root), **vram_config,
        ),
        ModelConfig(
            model_id=model_id, origin_file_pattern="models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
            download_source="huggingface", local_model_path=str(cache_root), **vram_config,
        ),
    ]
    tokenizer_config = ModelConfig(
        model_id="Wan-AI/Wan2.1-T2V-1.3B",
        origin_file_pattern="google/umt5-xxl/",
        download_source="huggingface", local_model_path=str(cache_root),
    )
    try:
        load_kwargs = {
            "torch_dtype": dtype,
            "device": device,
            "model_configs": configs,
            "tokenizer_config": tokenizer_config,
        }
        if accelerator["total_memory_gb"] is not None:
            load_kwargs["vram_limit"] = max(4.0, float(accelerator["total_memory_gb"] - 2.0))
        _PIPELINE = WanVideoPipeline.from_pretrained(**load_kwargs)
        _PIPELINE_MODEL_ID = model_id
        print(
            f"Soñar2D local AI engine: {accelerator['device_name']} ({accelerator['kind']}), "
            f"device={device}, dtype={dtype}, quantization={quantization_route}."
        )
    except Exception as exc:
        unload_pipeline()
        raise RuntimeError(
            f"Could not load {model_id}. This checkpoint is about 19 GB plus shared components. "
            "Check free disk space, accelerator runtime, GPU memory and optional AI dependencies. "
            f"Selected route: {quantization_route}. Original error: {exc}"
        ) from exc
    return _PIPELINE

def _fit_model_canvas(image: Image.Image, width: int, height: int) -> Image.Image:
    """Contain a keyframe on the model canvas without stretching its aspect ratio."""
    width, height = int(width), int(height)
    rgba = image.convert("RGBA")
    rgba.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (width, height), (128, 128, 128, 255))
    x = (width - rgba.width) // 2
    y = (height - rgba.height) // 2
    canvas.alpha_composite(rgba, (x, y))
    return canvas


def _sample_exact(frames: Sequence[Image.Image], count: int) -> list[Image.Image]:
    if not frames:
        raise RuntimeError("The local video model returned an empty frame sequence.")
    if count <= 1:
        return [frames[0].copy()]
    if len(frames) == count:
        return [frame.copy() for frame in frames]
    import numpy as np
    indices = np.linspace(0, len(frames) - 1, int(count)).round().astype(int)
    return [frames[int(index)].copy() for index in indices]


def _generate_segment(
    start: Image.Image,
    end: Image.Image | None,
    prompt: str,
    negative_prompt: str,
    frame_count: int,
    width: int,
    height: int,
    inference_steps: int,
    guidance_scale: float,
    seed: int,
    model_id: str = MODEL_ID,
) -> list[Image.Image]:
    pipe = _load_pipeline(model_id)
    start_rgb = _fit_model_canvas(start, int(width), int(height)).convert("RGB")
    end_rgb = _fit_model_canvas(end, int(width), int(height)).convert("RGB") if end is not None else None
    # 49 is a supported short clip length for this model family; output frames
    # are sampled to the exact sprite-sheet count requested by the user.
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        input_image=start_rgb,
        end_image=end_rgb,
        seed=int(seed),
        height=int(height),
        width=int(width),
        num_frames=49,
        num_inference_steps=int(inference_steps),
        cfg_scale=float(guidance_scale),
        tiled=True,
    )
    frames = result.frames[0] if hasattr(result, "frames") else result
    normalized: list[Image.Image] = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            normalized.append(frame.convert("RGBA"))
        else:
            normalized.append(Image.fromarray(frame).convert("RGBA"))
    return normalized


def generate_video_frames(
    image: Image.Image,
    prompt: str,
    negative_prompt: str,
    *,
    width: int,
    height: int,
    num_frames: int,
    num_inference_steps: int = 20,
    guidance_scale: float = 5.0,
    seed: int = 1234,
    middle_image: Image.Image | None = None,
    last_image: Image.Image | None = None,
    loop: bool = True,
) -> list[Image.Image]:
    """Generate start→middle→end motion without duplicating a loop endpoint.

    For a generated loop with no explicit final keyframe, the model is asked to
    close at the start image and one sampled closure frame is discarded. The
    returned N frames therefore represent samples over [0, 1), not [0, 1],
    avoiding the duplicate first/last still that used to pause the sprite loop.
    """
    count = int(num_frames)
    if count < 4:
        raise ValueError("At least four output frames are required.")
    if int(width) % 16 or int(height) % 16:
        raise ValueError("AI video width and height must be multiples of 16.")
    start = _fit_model_canvas(image, int(width), int(height))
    middle = _fit_model_canvas(middle_image, int(width), int(height)) if middle_image is not None else None
    end = _fit_model_canvas(last_image, int(width), int(height)) if last_image is not None else None

    if middle is None:
        auto_close = bool(loop and end is None)
        target_end = end if end is not None else (start if auto_close else None)
        sample_count = count + 1 if auto_close else count
        raw = _generate_segment(start, target_end, prompt, negative_prompt, sample_count, width, height,
                                num_inference_steps, guidance_scale, seed)
        sampled = _sample_exact(raw, sample_count)
        frames = sampled[:-1] if auto_close else sampled
        frames[0] = start.copy()
        if end is not None:
            frames[-1] = end.copy()
        return frames

    middle_index = count // 2
    first_count = middle_index + 1
    second_visible_count = count - middle_index
    auto_close = bool(loop and end is None)
    first_raw = _generate_segment(start, middle, prompt, negative_prompt, first_count,
                                  width, height, num_inference_steps, guidance_scale, seed)
    target_end = end if end is not None else (start if auto_close else None)
    second_sample_count = second_visible_count + 1 if auto_close else second_visible_count
    second_raw = _generate_segment(middle, target_end, prompt, negative_prompt, second_sample_count,
                                   width, height, num_inference_steps, guidance_scale, seed + 1)
    first = _sample_exact(first_raw, first_count)
    second = _sample_exact(second_raw, second_sample_count)
    if auto_close:
        second = second[:-1]  # omit the repeated loop-start closure sample
    first[0] = start.copy()
    first[-1] = middle.copy()
    second[0] = middle.copy()
    if end is not None:
        second[-1] = end.copy()
    return first + second[1:]

