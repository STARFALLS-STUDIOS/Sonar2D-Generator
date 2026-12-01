"""Optional SAM 2.1 automatic mask proposals for Level Forge."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import os

import numpy as np
from PIL import Image, ImageDraw

from .runtime import get_cache_root, get_compute_device

_PIPELINE = None


def _load_generator():
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE
    default_repo = get_cache_root() / "sam2" if os.environ.get("SONAR2D_LOCAL_MODE") == "1" else Path("/content/sam2")
    repo = Path(os.environ.get("SONAR2D_GENERATOR_SAM2_REPO", str(default_repo)))
    checkpoint = Path(os.environ.get("SONAR2D_GENERATOR_SAM2_CHECKPOINT", str(repo / "checkpoints" / "sam2.1_hiera_tiny.pt")))
    config = os.environ.get("SONAR2D_GENERATOR_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_t.yaml")
    if not checkpoint.is_file():
        raise RuntimeError(
            "SAM 2.1 is optional and is not installed. Install SAM2 and place its repository/checkpoint under the configured model-cache root (sam2/), or continue by painting the terrain mask manually."
        )
    try:
        import torch
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except Exception as exc:
        raise RuntimeError(
            "Could not import SAM 2. Install the optional SAM2 package in this Python environment, then restart the application."
        ) from exc
    device = get_compute_device(torch)
    previous_cwd = os.getcwd()
    try:
        # Upstream SAM2 examples resolve configs relative to the cloned repository root.
        os.chdir(repo)
        model = build_sam2(config, str(checkpoint), device=device)
    finally:
        os.chdir(previous_cwd)
    _PIPELINE = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=16,
        points_per_batch=32,
        pred_iou_thresh=0.80,
        stability_score_thresh=0.88,
        box_nms_thresh=0.65,
        crop_n_layers=0,
        min_mask_region_area=96,
    )
    return _PIPELINE


def propose_image_masks(image: Image.Image, max_proposals: int = 24) -> tuple[list[np.ndarray], list[tuple[Image.Image, str]]]:
    """Generate object/region mask candidates and a labeled preview gallery."""
    if image is None:
        raise ValueError("Upload a reference image before asking SAM2 for mask proposals.")
    generator = _load_generator()
    import torch
    source = image.convert("RGB")
    arr = np.asarray(source)
    with torch.inference_mode():
        proposals = generator.generate(arr)
    # Prioritize useful region sizes; discard tiny fragments and whole-image masks.
    image_area = arr.shape[0] * arr.shape[1]
    valid = [p for p in proposals if 0.003 * image_area <= int(p.get("area", 0)) <= 0.92 * image_area]
    valid.sort(key=lambda p: (float(p.get("stability_score", 0.0)), float(p.get("predicted_iou", 0.0)), int(p.get("area", 0))), reverse=True)
    valid = valid[: max(1, min(48, int(max_proposals)))]
    masks: list[np.ndarray] = []
    gallery: list[tuple[Image.Image, str]] = []
    thumb_size = (min(360, source.width), min(240, source.height))
    for index, item in enumerate(valid):
        mask = np.asarray(item["segmentation"], dtype=bool)
        masks.append(mask)
        base = source.copy()
        overlay = Image.new("RGBA", source.size, (25, 220, 135, 0))
        alpha = Image.fromarray((mask.astype(np.uint8) * 105), "L")
        overlay.putalpha(alpha)
        base = base.convert("RGBA")
        base.alpha_composite(overlay)
        preview = base.convert("RGB")
        preview.thumbnail(thumb_size, Image.Resampling.LANCZOS)
        caption = f"Mask {index} | area {int(item.get('area', mask.sum()))} | stability {float(item.get('stability_score', 0)):.2f}"
        ImageDraw.Draw(preview).rectangle((0, 0, preview.width, 22), fill=(10, 16, 24))
        ImageDraw.Draw(preview).text((6, 5), caption, fill=(255, 255, 255))
        gallery.append((preview, caption))
    if not masks:
        raise RuntimeError("SAM 2 did not return useful mask candidates. Paint the terrain manually or try a higher-resolution reference.")
    return masks, gallery


def mask_editor_payload(image: Image.Image, masks: list[np.ndarray] | None, selected_index: int) -> dict[str, Image.Image]:
    """Build a Gradio ImageEditor value containing a chosen proposal as magenta paint."""
    if image is None:
        raise ValueError("Upload the primary room reference first.")
    if not masks:
        raise ValueError("Generate SAM2 proposals before applying one.")
    idx = int(selected_index)
    if idx < 0 or idx >= len(masks):
        raise ValueError(f"Mask index must be between 0 and {len(masks) - 1}.")
    mask = Image.fromarray((np.asarray(masks[idx], dtype=np.uint8) * 255), "L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    rgba = Image.new("RGBA", image.size, (255, 0, 255, 0))
    rgba.putalpha(mask)
    background = image.convert("RGBA")
    composite = background.copy()
    composite.alpha_composite(rgba)
    return {"background": background, "layers": [rgba], "composite": composite}


def unload_segmentation_pipeline() -> None:
    global _PIPELINE
    if _PIPELINE is not None:
        del _PIPELINE
        _PIPELINE = None
    try:
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
