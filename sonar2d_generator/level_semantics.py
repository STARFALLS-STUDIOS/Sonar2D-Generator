"""Optional semantic surface proposals for Level Forge using Apache-2.0 DPT ADE20K.

The model identifies scene classes; a geometric post-process produces a candidate
solid mask. It is a proposal, not a guarantee that every predicted surface is safe
or walkable in a particular game. Review in the terrain editor before export.
"""
from __future__ import annotations

import gc
import os
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .runtime import get_compute_device, get_model_cache_kwargs, get_torch_dtype

MODEL_ID = os.environ.get("SONAR2D_GENERATOR_LEVEL_SEMANTIC_MODEL_ID", "Intel/dpt-large-ade")
_MODEL = None
_PROCESSOR = None

# ADE20K classes whose pixels often correspond to solid/walkable game surfaces.
# The list intentionally excludes vertical architecture such as walls and trees.
WALKABLE_LABEL_HINTS = (
    "floor", "earth", "grass", "sand", "rock", "stone", "road", "sidewalk",
    "path", "stairs", "stairway", "bridge", "field", "hill", "land", "ground",
)


def _load_model():
    global _MODEL, _PROCESSOR
    if _MODEL is not None and _PROCESSOR is not None:
        return _PROCESSOR, _MODEL
    try:
        import torch
        from transformers import AutoImageProcessor, DPTForSemanticSegmentation
    except Exception as exc:  # pragma: no cover - external runtime
        raise RuntimeError("Semantic platform proposals need Transformers and PyTorch. Install the AI extras, then select Auto, CPU, or an available CUDA device in the runtime dashboard.") from exc
    device = get_compute_device(torch)
    load_kwargs = get_model_cache_kwargs()
    try:
        _PROCESSOR = AutoImageProcessor.from_pretrained(MODEL_ID, **load_kwargs)
        _MODEL = DPTForSemanticSegmentation.from_pretrained(
            MODEL_ID, torch_dtype=get_torch_dtype(torch, device), use_safetensors=True,
            **load_kwargs,
        ).to(device).eval()
    except Exception as exc:
        _PROCESSOR = None
        _MODEL = None
        raise RuntimeError(
            f"Could not load semantic model {MODEL_ID}. Check Hugging Face access and model terms."
        ) from exc
    return _PROCESSOR, _MODEL


def unload_semantic_pipeline() -> None:
    global _MODEL, _PROCESSOR
    if _MODEL is not None:
        del _MODEL
    _MODEL = None
    _PROCESSOR = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _label_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(value).lower()).strip()


def infer_semantic_classes(image: Image.Image, *, processor=None, model=None) -> dict[str, Any]:
    """Return semantic label index map and resized class-confidence array."""
    import torch
    from torch.nn import functional as F
    if processor is None or model is None:
        processor, model = _load_model()
    source = image.convert("RGB")
    inputs = processor(images=source, return_tensors="pt")
    device = get_compute_device(torch)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
        logits = F.interpolate(
            outputs.logits.float(), size=(source.height, source.width),
            mode="bilinear", align_corners=False,
        )
        probabilities = torch.softmax(logits, dim=1)[0]
        class_map = torch.argmax(probabilities, dim=0).byte().cpu().numpy()
        confidence = torch.max(probabilities, dim=0).values.cpu().numpy()
    id2label = getattr(model.config, "id2label", {}) or {}
    labels = {int(k): str(v) for k, v in id2label.items()}
    return {"class_map": class_map, "confidence": confidence, "labels": labels}


def semantic_platform_mask(
    image: Image.Image,
    *,
    confidence_threshold: float = 0.24,
    min_component_fraction: float = 0.00035,
    processor=None,
    model=None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Infer editable walkable/solid-surface candidates with per-class confidence."""
    if not 0.05 <= float(confidence_threshold) <= 0.9:
        raise ValueError("Semantic confidence threshold must be between 0.05 and 0.90.")
    result = infer_semantic_classes(image, processor=processor, model=model)
    class_map = result["class_map"]
    confidence = result["confidence"]
    labels = result["labels"]
    selected: list[tuple[int, str]] = []
    for class_id, label in labels.items():
        clean = _label_name(label)
        if any(hint == clean or hint in clean for hint in WALKABLE_LABEL_HINTS):
            selected.append((class_id, label))
    if not selected:
        return Image.new("L", image.size, 0), {
            "model": MODEL_ID, "selected_classes": [], "candidate_pixel_share": 0.0,
            "warning": "No recognized ADE20K ground/floor/rock/grass class was returned. Paint the terrain manually.",
        }
    mask = np.zeros(class_map.shape, dtype=np.uint8)
    class_shares = {}
    for class_id, label in selected:
        class_pixels = (class_map == class_id) & (confidence >= float(confidence_threshold))
        mask[class_pixels] = 255
        class_shares[str(label)] = round(float(class_pixels.mean()), 5)
    # Bridge small segmentation gaps but preserve ledges and isolated platforms.
    h, w = mask.shape
    close_size = max(3, int(round(min(h, w) * 0.012)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    count, labels_cc, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), 8)
    min_area = max(8, int(mask.size * float(min_component_fraction)))
    cleaned = np.zeros_like(mask)
    kept_components = 0
    for component_id in range(1, count):
        if int(stats[component_id, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels_cc == component_id] = 255
            kept_components += 1
    # Small dilation helps collision contours cover the visible ground edge.
    cleaned = cv2.dilate(cleaned, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    report = {
        "model": MODEL_ID,
        "selected_classes": [name for _, name in selected],
        "class_shares": class_shares,
        "candidate_pixel_share": round(float(np.mean(cleaned > 0)), 5),
        "components_kept": kept_components,
        "confidence_threshold": float(confidence_threshold),
        "warning": "AI semantic candidate only: inspect and refine the magenta terrain mask before shipping. ADE20K labels do not understand your game's collision rules.",
    }
    return Image.fromarray(cleaned, "L"), report


def semantic_mask_editor_payload(reference: Image.Image, mask: Image.Image) -> dict[str, Any]:
    """Convert semantic mask to a magenta Gradio ImageEditor layer."""
    from PIL import Image
    background = reference.convert("RGBA")
    alpha = mask.convert("L").resize(background.size, Image.Resampling.NEAREST)
    layer = Image.new("RGBA", background.size, (255, 0, 255, 0))
    layer.putalpha(alpha)
    composite = background.copy()
    preview = Image.new("RGBA", background.size, (255, 0, 255, 0))
    preview.putalpha(alpha.point(lambda value: int(value * 0.45)))
    composite.alpha_composite(preview)
    return {"background": background, "layers": [layer], "composite": composite}
