"""Image-to-video generation backend using I2VGen-XL via Diffusers.

The model is downloaded from Hugging Face at runtime; no model weights are bundled.
"""
from __future__ import annotations

from typing import Sequence

from PIL import Image

from .runtime import get_compute_device, get_model_cache_kwargs, get_torch_dtype

MODEL_ID = "ali-vilab/i2vgen-xl"
_PIPE = None


def get_pipeline():
    """Load the pipeline using the shared Auto/CPU/CUDA preference."""
    global _PIPE
    if _PIPE is not None:
        return _PIPE

    import torch
    from diffusers import I2VGenXLPipeline

    device = get_compute_device(torch)
    dtype = get_torch_dtype(torch, device)
    load_kwargs = get_model_cache_kwargs()
    if device == "cuda":
        load_kwargs["variant"] = "fp16"
    _PIPE = I2VGenXLPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
        **load_kwargs,
    )
    # CPU offload reduces VRAM on GPU; in forced CPU mode the whole model stays on CPU.
    if device == "cuda":
        _PIPE.enable_model_cpu_offload()
    else:
        _PIPE.to(device)
    if hasattr(_PIPE, "enable_vae_slicing"):
        _PIPE.enable_vae_slicing()
    if hasattr(_PIPE, "enable_vae_tiling"):
        _PIPE.enable_vae_tiling()
    return _PIPE


def unload_pipeline() -> None:
    """Release model memory before loading the normal-estimation model."""
    global _PIPE
    if _PIPE is not None:
        del _PIPE
        _PIPE = None
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def generate_video_frames(
    image: Image.Image,
    prompt: str,
    negative_prompt: str,
    *,
    width: int = 512,
    height: int = 768,
    num_frames: int = 16,
    num_inference_steps: int = 50,
    guidance_scale: float = 9.0,
    seed: int = 1234,
) -> list[Image.Image]:
    """Generate an image-conditioned clip and return its frames as RGB PIL images."""
    import torch

    if num_frames < 8 or num_frames > 32:
        raise ValueError("I2VGen-XL frame count must be between 8 and 32.")
    if width % 8 or height % 8:
        raise ValueError("Video width and height must be multiples of 8.")
    if num_inference_steps < 50:
        raise ValueError("Use at least 50 inference steps; the model documentation warns that fewer DDIM steps can give poor results.")

    pipe = get_pipeline()
    generator = torch.Generator(device=get_compute_device(torch)).manual_seed(int(seed))
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=image.convert("RGB"),
        width=int(width),
        height=int(height),
        target_fps=8,
        num_frames=int(num_frames),
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        decode_chunk_size=1,
        generator=generator,
        output_type="pil",
    )
    frames: Sequence[Image.Image] = result.frames[0]
    return [frame.convert("RGB") for frame in frames]
