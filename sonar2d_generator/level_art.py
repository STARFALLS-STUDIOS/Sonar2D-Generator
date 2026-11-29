"""Biome profiling and optional AI environment-art generation for Level Forge.

All deterministic profile extraction is CPU-only. Diffusion inference is optional,
loads only when requested, and is deliberately serialized for Colab T4 VRAM.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable
import gc
import hashlib
import os

import numpy as np
from PIL import Image, ImageOps

ART_MODEL_ID = os.environ.get(
    "SONAR2D_GENERATOR_LEVEL_ART_MODEL_ID",
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
)
_ART_PIPELINE = None


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#%02X%02X%02X" % rgb


def _color_words(rgb: tuple[int, int, int]) -> list[str]:
    r, g, b = rgb
    maximum, minimum = max(rgb), min(rgb)
    saturation = (maximum - minimum) / max(1, maximum)
    brightness = sum(rgb) / 3
    words = []
    if b > r * 1.12 and b > g * 1.04:
        words.append("cool blue and cyan color palette")
    elif g > r * 1.08 and g > b * 1.03:
        words.append("lush green and moss color palette")
    elif r > b * 1.15 and r > g * 1.06:
        words.append("warm amber and earthy color palette")
    elif maximum - minimum < 24:
        words.append("muted stone and neutral color palette")
    else:
        words.append("balanced natural fantasy color palette")
    if brightness < 75:
        words.append("dark low-key atmosphere")
    elif brightness > 185:
        words.append("bright softly illuminated atmosphere")
    if saturation > 0.48:
        words.append("rich saturated environmental colors")
    return words


def analyze_biome_reference(
    images: Iterable[Image.Image],
    biome_prompt: str = "",
    semantic_summaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a reusable biome style profile from reference images and color statistics."""
    refs = [im.convert("RGB") for im in images if im is not None]
    if not refs:
        raise ValueError("At least one image is required to analyze a biome.")
    samples: list[np.ndarray] = []
    for image in refs[:16]:
        thumb = ImageOps.fit(image, (128, 72), method=Image.Resampling.LANCZOS)
        arr = np.asarray(thumb, dtype=np.uint8).reshape(-1, 3)
        # Quantize to 5-bit RGB and choose common colors; deterministic and lightweight.
        quantized = (arr // 8) * 8 + 4
        samples.append(quantized)
    all_pixels = np.concatenate(samples, axis=0)
    keys = [tuple(int(v) for v in row) for row in all_pixels]
    frequent = Counter(keys).most_common(8)
    palette = [
        {"hex": _hex(rgb), "rgb": list(rgb), "share": round(count / len(keys), 4)}
        for rgb, count in frequent
    ]
    dominant = tuple(palette[0]["rgb"])
    words = _color_words(dominant)
    all_arr = all_pixels.astype(np.float32)
    luminance = float(np.mean(all_arr @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)))
    profile_prompt = ", ".join(words)
    if biome_prompt.strip():
        profile_prompt = biome_prompt.strip() + ", " + profile_prompt
    summary_labels: Counter[str] = Counter()
    for item in semantic_summaries or []:
        for name, share in (item.get("class_shares") or {}).items():
            summary_labels[str(name)] += float(share)
    semantic_motifs = [name for name, _ in summary_labels.most_common(5)]
    if semantic_motifs:
        profile_prompt += ", recurring environment motifs: " + ", ".join(semantic_motifs)
    palette_prompt = ", ".join(item["hex"] for item in palette[:6])
    if palette_prompt:
        profile_prompt += ", strict shared color palette " + palette_prompt
    profile_prompt += ", coherent hand-painted 2D metroidvania environment art, layered side-scrolling composition, consistent material language and lighting"
    return {
        "schema_version": "1.0",
        "source_image_count": len(refs),
        "dominant_palette": palette,
        "mean_luminance": round(luminance, 2),
        "visual_descriptors": words,
        "semantic_reference_hints": dict(summary_labels),
        "user_biome_notes": biome_prompt.strip(),
        "shared_style_prompt": profile_prompt,
        "consistency_seed_policy": "stable global style prompt; deterministic per-room seed offset",
    }


ROOM_VARIATIONS = [
    "wide entrance chamber with a readable main path and distant landmark silhouettes",
    "vertical shaft with staggered stone ledges, hanging roots and deep background layers",
    "narrow winding passage with embedded crystals and broken rock shelves",
    "large sanctuary chamber with a central ancient structure and side platforms",
    "flooded lower cavern with reflective pools and raised walkways",
    "overgrown grove with layered foliage, fallen trunks and stepping-stone platforms",
    "collapsed bridge room with suspended fragments and a deep atmospheric drop",
    "quiet save-point alcove with a small shrine and protected platform",
    "hazard chamber with separated safe ledges and environmental warning details",
    "ancient machinery room with pipes, gears, stone supports and layered platforms",
    "wind-swept cliff chamber with distant silhouettes and broken ledges",
    "hidden treasure nook with a small side passage and decorative foreground framing",
]


def build_room_art_prompt(
    biome_profile: dict[str, Any],
    room: dict[str, Any],
    index: int,
    extra_notes: str = "",
) -> str:
    """Create a per-room prompt that reuses a shared biome bible."""
    shared = str(biome_profile.get("shared_style_prompt", ""))
    room_detail = str(room.get("environment_prompt") or room.get("name") or "exploration chamber").strip()
    if not room.get("environment_prompt"):
        room_detail = f"{room_detail}; {ROOM_VARIATIONS[index % len(ROOM_VARIATIONS)]}"
    palette = ", ".join(p["hex"] for p in biome_profile.get("dominant_palette", [])[:5])
    pieces = [
        shared,
        f"new distinct room: {room_detail}",
        f"use color accents related to this reference palette: {palette}" if palette else "coherent restricted biome palette",
        "side-view 2D platformer environment background, no characters, no UI, no text, no watermark",
    ]
    if extra_notes.strip():
        pieces.append(extra_notes.strip())
    return ", ".join(piece for piece in pieces if piece)


def _load_art_pipeline():
    global _ART_PIPELINE
    if _ART_PIPELINE is not None:
        return _ART_PIPELINE
    try:
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline
    except Exception as exc:  # pragma: no cover - external runtime
        raise RuntimeError(
            "Environment-art generation requires the Colab Diffusers/Torch install. "
            "Run the notebook dependency cell and restart the runtime if prompted."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("AI environment generation requires a CUDA GPU. Select a Colab T4 runtime.")
    try:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            ART_MODEL_ID,
            torch_dtype=torch.float16,
            use_safetensors=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {ART_MODEL_ID}. Check internet access and model access terms; "
            "some repositories require accepting a license and logging in with a Hugging Face token."
        ) from exc
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    _ART_PIPELINE = pipe
    return pipe


def unload_level_art_pipeline() -> None:
    global _ART_PIPELINE
    if _ART_PIPELINE is not None:
        del _ART_PIPELINE
        _ART_PIPELINE = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def generate_environment_image(
    reference: Image.Image,
    prompt: str,
    *,
    seed: int = 1234,
    strength: float = 0.58,
    steps: int = 20,
    guidance_scale: float = 7.0,
    max_side: int = 512,
    pipeline=None,
) -> Image.Image:
    """Generate a new room illustration conditioned on a biome reference image."""
    if not 0.25 <= float(strength) <= 0.9:
        raise ValueError("Environment image strength must be between 0.25 and 0.90.")
    if not 8 <= int(steps) <= 40:
        raise ValueError("Environment generation steps must be between 8 and 40 for the T4 preset.")
    if not 256 <= int(max_side) <= 768:
        raise ValueError("Environment generation max side must be between 256 and 768 pixels.")
    if not prompt.strip():
        raise ValueError("A room environment prompt is required.")
    import torch
    source = reference.convert("RGB")
    scale = min(1.0, float(max_side) / max(source.size))
    width = max(64, int(round(source.width * scale / 8.0)) * 8)
    height = max(64, int(round(source.height * scale / 8.0)) * 8)
    working = ImageOps.fit(source, (width, height), method=Image.Resampling.LANCZOS)
    pipe = pipeline if pipeline is not None else _load_art_pipeline()
    generator = torch.Generator(device="cuda").manual_seed(int(seed) & 0x7FFFFFFF)
    result = pipe(
        prompt=prompt,
        negative_prompt="character, person, creature, interface, text, logo, watermark, blurry, low quality, inconsistent perspective",
        image=working,
        strength=float(strength),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale),
        generator=generator,
    ).images[0]
    return result.convert("RGB").resize(source.size, Image.Resampling.LANCZOS)


def room_seed(global_seed: int, room_id: str) -> int:
    digest = hashlib.sha256(str(room_id).encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], "big")
    return (int(global_seed) + offset) & 0x7FFFFFFF
