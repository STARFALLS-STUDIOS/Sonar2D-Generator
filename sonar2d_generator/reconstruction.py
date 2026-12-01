"""AI-assisted completion of missing or occluded sprite regions.

The model proposes plausible painted content inside a user-painted mask. It does
not recover the ground-truth unseen side of an object. The reconstructed region
can be composited behind the original RGBA sprite to preserve foreground overlaps.
"""
from __future__ import annotations

from typing import Any, Callable
import gc
import os

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .runtime import get_compute_device, get_model_cache_kwargs, get_torch_dtype

MODEL_ID = os.environ.get("SONAR2D_GENERATOR_INPAINT_MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-inpainting")
_PIPELINE = None


def editor_value_from_image(image: Image.Image | None) -> dict[str, Any] | None:
    """Prefill a Gradio ImageEditor with a source layer and blank paint layer."""
    if image is None:
        return None
    background = image.convert("RGBA")
    blank = Image.new("RGBA", background.size, (0, 0, 0, 0))
    return {"background": background, "layers": [blank], "composite": background.copy()}


def mask_from_editor(editor_value: Any, expected_size: tuple[int, int] | None = None) -> Image.Image:
    """Convert ImageEditor transparent paint layers (or a grayscale mask) to L mask.

    White pixels mean "generate here". The preferred UI uses a dedicated magenta
    brush layer; its alpha channel defines the painted region.
    """
    if editor_value is None:
        raise ValueError("Paint a mask over the missing area first.")

    if isinstance(editor_value, Image.Image):
        mask = editor_value.convert("L")
    elif isinstance(editor_value, dict):
        layers = editor_value.get("layers") or []
        layer_masks: list[Image.Image] = []
        for layer in layers:
            if layer is None:
                continue
            layer_img = layer if isinstance(layer, Image.Image) else Image.fromarray(np.asarray(layer))
            rgba = layer_img.convert("RGBA")
            alpha = rgba.getchannel("A")
            # Alpha marks brushed pixels even if the brush color is changed.
            layer_masks.append(alpha)
        if layer_masks:
            mask = Image.new("L", layer_masks[0].size, 0)
            for layer_mask in layer_masks:
                if layer_mask.size != mask.size:
                    layer_mask = layer_mask.resize(mask.size, Image.Resampling.NEAREST)
                mask = Image.fromarray(np.maximum(np.asarray(mask), np.asarray(layer_mask)).astype(np.uint8), "L")
        else:
            # Fallback for clients that send only a composite: detect magenta mask strokes.
            composite = editor_value.get("composite")
            background = editor_value.get("background")
            if composite is None or background is None:
                raise ValueError("The mask editor did not provide a paint layer. Draw over the missing area in magenta.")
            comp = np.asarray((composite if isinstance(composite, Image.Image) else Image.fromarray(np.asarray(composite))).convert("RGB"), dtype=np.int16)
            base = np.asarray((background if isinstance(background, Image.Image) else Image.fromarray(np.asarray(background))).convert("RGB"), dtype=np.int16)
            diff = np.max(np.abs(comp - base), axis=2)
            magenta = (comp[..., 0] > comp[..., 1] + 35) & (comp[..., 2] > comp[..., 1] + 35)
            mask = Image.fromarray(((diff > 25) & magenta).astype(np.uint8) * 255, "L")
    else:
        raise ValueError("Unsupported mask editor data. Reopen the mask editor and paint the missing region.")

    if expected_size and mask.size != expected_size:
        mask = mask.resize(expected_size, Image.Resampling.NEAREST)
    arr = np.asarray(mask, dtype=np.uint8)
    fraction = float(np.count_nonzero(arr > 16)) / float(arr.size)
    if fraction < 0.001:
        raise ValueError("No painted reconstruction mask was detected. Paint over the missing limb/surface in magenta.")
    if fraction > 0.85:
        raise ValueError("The reconstruction mask covers over 85% of the image. Paint only the missing region.")
    return mask


def _load_pipeline():
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline
    except Exception as exc:  # pragma: no cover - depends on external model runtime
        raise RuntimeError(
            "AI part reconstruction needs Diffusers and PyTorch. Install the local AI extras or run the Colab dependency-install cell, then restart the application/runtime."
        ) from exc

    device = get_compute_device(torch)
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=get_torch_dtype(torch, device),
        **get_model_cache_kwargs(),
    )
    if device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    # CPU offload is the primary T4 memory saver. VAE slicing further reduces peaks.
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    _PIPELINE = pipe
    return _PIPELINE


def unload_reconstruction_pipeline() -> None:
    """Release cached inpainting weights from GPU/CPU RAM."""
    global _PIPELINE
    if _PIPELINE is not None:
        del _PIPELINE
        _PIPELINE = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _multiple_of_8(value: float) -> int:
    return max(64, int(round(value / 8.0)) * 8)


def reconstruct_hidden_parts(
    source: Image.Image,
    mask: Image.Image,
    prompt: str,
    *,
    seed: int = 1234,
    steps: int = 25,
    guidance_scale: float = 7.5,
    max_side: int = 512,
    composite_mode: str = "Behind original (transparent sprite)",
    pipeline=None,
    background_remover: Callable[[Image.Image], Image.Image] | None = None,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Generate a missing region and return (completed_sprite, parts_layer, report).

    composite_mode:
      * Behind original: generated pixels are placed under the source RGBA sprite.
        This preserves the original torso/body over a newly generated hidden limb.
      * Replace masked region: generated pixels are composited over the source.

    The caller should provide a carefully painted mask around the desired missing
    part. One input image cannot reveal the true appearance of unseen surfaces;
    this process generates a plausible completion from visible context + prompt.
    """
    if not (prompt or "").strip():
        raise ValueError("Describe the missing part in the reconstruction prompt.")
    if not 10 <= int(steps) <= 40:
        raise ValueError("Inpainting steps must be between 10 and 40 for the Colab T4 preset.")
    if max_side < 256 or max_side > 768:
        raise ValueError("max_side must be between 256 and 768 pixels.")
    source_rgba = source.convert("RGBA")
    mask_l = mask.convert("L")
    if mask_l.size != source_rgba.size:
        mask_l = mask_l.resize(source_rgba.size, Image.Resampling.NEAREST)
    mask_arr = np.asarray(mask_l, dtype=np.uint8)
    if not np.any(mask_arr > 16):
        raise ValueError("The reconstruction mask is empty.")

    if composite_mode.startswith("Behind") and source_rgba.getchannel("A").getextrema() == (255, 255):
        raise ValueError(
            "Behind-original mode needs a transparent PNG so the new part can sit behind the existing sprite. "
            "Enable background removal or choose 'Replace masked region'."
        )

    # Expand the user brush slightly to prevent unfilled seams at its boundary.
    binary = (mask_arr > 16).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    expanded = cv2.dilate(binary, kernel, iterations=1)
    generation_mask = Image.fromarray(expanded, "L")

    width, height = source_rgba.size
    scale = min(1.0, float(max_side) / max(width, height))
    small_w = _multiple_of_8(width * scale)
    small_h = _multiple_of_8(height * scale)
    small_size = (small_w, small_h)

    # Diffusion models do not preserve alpha. Use a neutral matte for generation;
    # alpha is reconstructed from the painted mask (and optional foreground removal).
    matte = Image.new("RGBA", source_rgba.size, (128, 128, 128, 255))
    matte.alpha_composite(source_rgba)
    base_small = matte.convert("RGB").resize(small_size, Image.Resampling.LANCZOS)
    mask_small = generation_mask.resize(small_size, Image.Resampling.NEAREST)

    pipe = pipeline if pipeline is not None else _load_pipeline()
    try:
        import torch
        generator = torch.Generator(device=get_compute_device(torch)).manual_seed(int(seed))
    except Exception:
        generator = None
    result = pipe(
        prompt=prompt.strip(),
        image=base_small,
        mask_image=mask_small,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale),
        strength=0.99,
        generator=generator,
    ).images[0].convert("RGB")
    generated = result.resize(source_rgba.size, Image.Resampling.LANCZOS)

    # Build a generated part layer from only the mask area. In behind-original mode,
    # foreground extraction avoids placing a matte-colored rectangle behind the sprite.
    generated_rgba = generated.convert("RGBA")
    alpha_source = generation_mask
    extraction_note = "painted mask alpha"
    if composite_mode.startswith("Behind") and background_remover is not None:
        try:
            cutout = background_remover(generated)
            generated_rgba = cutout.convert("RGBA")
            extraction_note = "background-removal alpha intersected with painted mask"
        except Exception:
            # Fall back to the user-defined shape if optional rembg is unavailable/failed.
            extraction_note = "painted mask alpha (background removal unavailable)"
    alpha = np.asarray(alpha_source, dtype=np.uint8)
    if composite_mode.startswith("Behind") and generated_rgba.getchannel("A").getextrema() != (255, 255):
        alpha = np.minimum(alpha, np.asarray(generated_rgba.getchannel("A"), dtype=np.uint8))
    alpha_img = Image.fromarray(alpha, "L").filter(ImageFilter.GaussianBlur(radius=1.25))
    generated_rgba.putalpha(alpha_img)

    if composite_mode.startswith("Behind"):
        completed = generated_rgba.copy()
        completed.alpha_composite(source_rgba)
    else:
        completed = source_rgba.copy()
        completed.alpha_composite(generated_rgba)

    report = {
        "model_id": MODEL_ID,
        "prompt": prompt.strip(),
        "seed": int(seed),
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
        "composite_mode": composite_mode,
        "mask_coverage": round(float(np.count_nonzero(mask_arr > 16)) / float(mask_arr.size), 6),
        "generation_resolution": [small_w, small_h],
        "alpha_method": extraction_note,
        "interpretation": "AI-generated plausible completion; not ground-truth recovery of unseen geometry.",
    }
    return completed, generated_rgba, report
