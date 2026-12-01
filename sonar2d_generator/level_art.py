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

from .runtime import get_compute_device, get_model_cache_kwargs, get_torch_dtype

ART_MODEL_ID = os.environ.get(
    "SONAR2D_GENERATOR_LEVEL_ART_MODEL_ID",
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
)
OUTPAINT_MODEL_ID = os.environ.get(
    "SONAR2D_GENERATOR_LEVEL_OUTPAINT_MODEL_ID",
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
)
_ART_PIPELINE = None
_OUTPAINT_PIPELINE = None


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
            "Environment-art generation requires Diffusers and PyTorch. Install the local AI extras or run the Colab dependency-install cell, then restart the application/runtime."
        ) from exc
    device = get_compute_device(torch)
    try:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            ART_MODEL_ID,
            torch_dtype=get_torch_dtype(torch, device),
            use_safetensors=True,
            **get_model_cache_kwargs(),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {ART_MODEL_ID}. Check internet access and model access terms; "
            "some repositories require accepting a license and logging in with a Hugging Face token."
        ) from exc
    if device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    _ART_PIPELINE = pipe
    return pipe


def unload_level_art_pipeline() -> None:
    global _ART_PIPELINE, _OUTPAINT_PIPELINE
    if _ART_PIPELINE is not None:
        del _ART_PIPELINE
        _ART_PIPELINE = None
    if _OUTPAINT_PIPELINE is not None:
        del _OUTPAINT_PIPELINE
        _OUTPAINT_PIPELINE = None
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
    generator = torch.Generator(device=get_compute_device(torch)).manual_seed(int(seed) & 0x7FFFFFFF)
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


DIRECTION_OPPOSITES = {"right": "left", "left": "right", "up": "down", "down": "up"}


def connected_room_art_plan(room_ids: list[str], connections: list[dict[str, str]]) -> list[dict[str, str | None]]:
    """Return a deterministic spanning-forest plan for extending art through a room graph.

    Every connection is treated as a navigable portal. The plan intentionally
    selects one parent per room (even in cyclic graphs) so AI generation never
    overwrites a room multiple times. Disconnected components receive their own
    style-reference root.
    """
    ids = [str(value) for value in room_ids]
    adjacency: dict[str, list[tuple[str, str]]] = {room_id: [] for room_id in ids}
    for edge in connections:
        src, dst = str(edge["from"]), str(edge["to"])
        direction = str(edge.get("direction", "right")).lower()
        if src not in adjacency or dst not in adjacency or direction not in DIRECTION_OPPOSITES:
            continue
        adjacency[src].append((dst, direction))
        adjacency[dst].append((src, DIRECTION_OPPOSITES[direction]))
    plan: list[dict[str, str | None]] = []
    visited: set[str] = set()
    for root in ids:
        if root in visited:
            continue
        visited.add(root)
        plan.append({"room_id": root, "parent_room": None, "direction": None})
        queue = [root]
        while queue:
            parent = queue.pop(0)
            for child, direction in adjacency[parent]:
                if child in visited:
                    continue
                visited.add(child)
                plan.append({"room_id": child, "parent_room": parent, "direction": direction})
                queue.append(child)
    return plan


def _load_outpaint_pipeline():
    """Load the local Stable Diffusion inpainting checkpoint for room extension."""
    global _OUTPAINT_PIPELINE
    if _OUTPAINT_PIPELINE is not None:
        return _OUTPAINT_PIPELINE
    try:
        import torch
        from diffusers import StableDiffusionInpaintPipeline
    except Exception as exc:  # pragma: no cover - optional runtime
        raise RuntimeError(
            "Connected room extension requires the optional Diffusers/PyTorch installation. "
            "Install the local AI extras; model weights are cached locally after the first run."
        ) from exc
    device = get_compute_device(torch)
    try:
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            OUTPAINT_MODEL_ID,
            torch_dtype=get_torch_dtype(torch, device),
            use_safetensors=True,
            **get_model_cache_kwargs(),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the room outpainting checkpoint {OUTPAINT_MODEL_ID}. "
            "Check network access, available disk space, Hugging Face cache permissions and model terms."
        ) from exc
    if device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    if hasattr(pipe, "enable_attention_slicing"):
        try:
            pipe.enable_attention_slicing("max")
        except TypeError:
            pipe.enable_attention_slicing()
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    _OUTPAINT_PIPELINE = pipe
    return pipe


def _make_extension_canvas(source: Image.Image, direction: str, max_side: int) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Create a 2x context canvas and an inpaint mask for one adjacent room."""
    if direction not in DIRECTION_OPPOSITES:
        raise ValueError(f"Unknown room extension direction: {direction}")
    rgb = source.convert("RGB")
    scale = min(1.0, float(max_side) / max(rgb.size))
    width = max(128, int(round(rgb.width * scale / 8.0)) * 8)
    height = max(128, int(round(rgb.height * scale / 8.0)) * 8)
    # Room backgrounds in this app are normally 16:9. Each room crop is allowed
    # up to 512px on its long side; the 2-room canvas is processed one neighbor
    # at a time, using the runtime's selected accelerator and VAE/attention memory
    # optimizations. The source room itself is never stretched to fit.
    working = ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS)
    horizontal = direction in {"left", "right"}
    canvas_size = (width * 2, height) if horizontal else (width, height * 2)
    src_arr = np.asarray(working, dtype=np.uint8)
    if horizontal:
        canvas_arr = np.empty((height, width * 2, 3), dtype=np.uint8)
        if direction == "right":
            canvas_arr[:, :width] = src_arr
            canvas_arr[:, width:] = src_arr[:, -1:, :]
            source_box = (0, 0, width, height); child_box = (width, 0, width * 2, height)
            seam_box = (max(0, width - 32), 0, width * 2, height)
        else:
            canvas_arr[:, width:] = src_arr
            canvas_arr[:, :width] = src_arr[:, :1, :]
            source_box = (width, 0, width * 2, height); child_box = (0, 0, width, height)
            seam_box = (0, 0, min(width * 2, width + 32), height)
    else:
        canvas_arr = np.empty((height * 2, width, 3), dtype=np.uint8)
        if direction == "down":
            canvas_arr[:height] = src_arr
            canvas_arr[height:] = src_arr[-1:, :, :]
            source_box = (0, 0, width, height); child_box = (0, height, width, height * 2)
            seam_box = (0, max(0, height - 32), width, height * 2)
        else:
            canvas_arr[height:] = src_arr
            canvas_arr[:height] = src_arr[:1, :, :]
            source_box = (0, height, width, height * 2); child_box = (0, 0, width, height)
            seam_box = (0, 0, width, min(height * 2, height + 32))
    mask = np.zeros((canvas_size[1], canvas_size[0]), dtype=np.uint8)
    mask[seam_box[1]:seam_box[3], seam_box[0]:seam_box[2]] = 255
    # The child region is fully generated. On the parent side, feather a short
    # overlap strip so the model can repair floor/architecture continuity without
    # repainting the full existing room. Diffusers consumes a grayscale mask; the
    # soft ramp avoids a hard inpaint cutoff at the shared doorway.
    if horizontal:
        if direction == "right":
            x0 = max(0, width - 32)
            ramp = np.linspace(0, 255, width - x0, dtype=np.uint8)
            mask[:, x0:width] = ramp[None, :]
            mask[:, width:] = 255
        else:
            x1 = min(width * 2, width + 32)
            ramp = np.linspace(255, 0, x1, dtype=np.uint8)[:x1]
            mask[:, :x1] = np.maximum(mask[:, :x1], ramp[None, :])
            mask[:, :width] = 255
    else:
        if direction == "down":
            y0 = max(0, height - 32)
            ramp = np.linspace(0, 255, height - y0, dtype=np.uint8)
            mask[y0:height, :] = ramp[:, None]
            mask[height:, :] = 255
        else:
            y1 = min(height * 2, height + 32)
            ramp = np.linspace(255, 0, y1, dtype=np.uint8)[:y1]
            mask[:y1, :] = np.maximum(mask[:y1, :], ramp[:, None])
            mask[:height, :] = 255
    return Image.fromarray(canvas_arr, "RGB"), Image.fromarray(mask, "L"), source_box, child_box


def generate_connected_room_extension(
    parent_image: Image.Image,
    prompt: str,
    direction: str,
    *,
    seed: int = 1234,
    strength: float = 0.92,
    steps: int = 24,
    guidance_scale: float = 7.0,
    max_side: int = 512,
    pipeline=None,
) -> tuple[Image.Image, Image.Image]:
    """Outpaint a new connected room from the actual neighbor image.

    Returns a slightly seam-adjusted parent image and its new adjacent child. Both
    crops come from one inpainted canvas, so the shared edge is generated together
    instead of asking two independent img2img calls to match. A feathered seam mask
    keeps most of the parent room while letting the model repair only the boundary.
    """
    if not 0.70 <= float(strength) <= 1.0:
        raise ValueError("Connected room extension strength must be between 0.70 and 1.00.")
    if not 8 <= int(steps) <= 50:
        raise ValueError("Connected room extension steps must be between 8 and 50.")
    if not 256 <= int(max_side) <= 768:
        raise ValueError("Connected room extension max side must be between 256 and 768 pixels.")
    if not prompt.strip():
        raise ValueError("A connected room extension prompt is required.")
    working, mask, parent_box, child_box = _make_extension_canvas(parent_image, direction, max_side)
    if pipeline is None:
        # Real model inference requires the configured PyTorch runtime.
        import torch
        pipe = _load_outpaint_pipeline()
        generator = torch.Generator(device=get_compute_device(torch)).manual_seed(int(seed) & 0x7FFFFFFF)
    else:
        # Injected pipelines are also used by lightweight integrations and tests.
        # They may not need PyTorch at all, so do not make it a mandatory import.
        pipe = pipeline
        try:
            import torch
        except ModuleNotFoundError:
            generator = None
        else:
            generator = torch.Generator(device=get_compute_device(torch)).manual_seed(int(seed) & 0x7FFFFFFF)
    result = pipe(
        prompt=prompt,
        negative_prompt=(
            "character, person, creature, user interface, text, logo, watermark, blurry, low detail, "
            "broken architecture, duplicate doorway, inconsistent camera, different art style, "
            "different horizon, abrupt floor discontinuity"
        ),
        image=working, mask_image=mask, strength=float(strength),
        num_inference_steps=int(steps), guidance_scale=float(guidance_scale), generator=generator,
    ).images[0].convert("RGB")
    parent = result.crop(parent_box)
    child = result.crop(child_box)
    target_size = parent_image.size
    parent = parent.resize(target_size, Image.Resampling.LANCZOS)
    child = child.resize(target_size, Image.Resampling.LANCZOS)
    return parent, child
