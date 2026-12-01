"""Automatic foreground extraction with optional AI and built-in OpenCV fallback.

Background removal must not block sprite generation merely because the optional
rembg/ONNX package or its model weights are not installed. Prefer rembg when it
is available; otherwise use an edge-connected background segmentation method
that works especially well for common game-art exports on solid/clean backdrops.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
import warnings

import numpy as np
from PIL import Image

_SESSION = None
_REMBG_DISABLED = False
_REMBG_FAILURE_NOTE = ""


@dataclass
class BackgroundRemovalReport:
    applied: bool
    method: str
    background_fraction: float
    message: str
    edge_decontamination: bool = False
    matte_quality: str = "needs-review"

    def to_dict(self) -> dict:
        return asdict(self)


def _as_rgba_result(image: Image.Image, alpha: np.ndarray) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    alpha = np.asarray(alpha, dtype=np.uint8)
    if alpha.shape != rgba.shape[:2]:
        raise ValueError("Foreground alpha dimensions do not match the source image.")
    rgba[..., 3] = np.minimum(rgba[..., 3], alpha)
    return Image.fromarray(rgba, "RGBA")


def _opencv_background_cutout(image: Image.Image) -> tuple[Image.Image, BackgroundRemovalReport]:
    """Remove a border-connected matte using OpenCV, without extra packages.

    The fast path models a mostly uniform edge background in Lab color space,
    then removes only color-similar components connected to the image border.
    This preserves similarly colored regions enclosed inside the subject. For a
    visibly non-uniform border, GrabCut is attempted with a conservative border
    background prior and central foreground prior.
    """
    try:
        import cv2
    except Exception as exc:  # pragma: no cover - required dependency in normal installs
        return image.convert("RGBA"), BackgroundRemovalReport(
            False, "none", 0.0,
            f"OpenCV fallback unavailable ({exc}); source kept unchanged.",
        )

    original = image.convert("RGBA")
    rgba = np.asarray(original, dtype=np.uint8)
    height, width = rgba.shape[:2]
    if width < 16 or height < 16:
        return original, BackgroundRemovalReport(
            False, "none", 0.0, "Image is too small for automatic background segmentation; source kept unchanged.",
        )

    # Bound the segmentation working set for large phone images and upscale the
    # alpha afterward. It keeps CPU/RAM usage predictable on modest systems.
    max_side = 1280
    scale = min(1.0, max_side / max(width, height))
    work_width = max(16, int(round(width * scale)))
    work_height = max(16, int(round(height * scale)))
    rgb = np.asarray(original.convert("RGB").resize((work_width, work_height), Image.Resampling.LANCZOS))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    band = max(2, min(h, w) // 32)
    border = np.concatenate((
        lab[:band].reshape(-1, 3),
        lab[-band:].reshape(-1, 3),
        lab[:, :band].reshape(-1, 3),
        lab[:, -band:].reshape(-1, 3),
    ), axis=0)
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - background, axis=1)
    spread = float(np.percentile(border_distance, 90)) if border_distance.size else 0.0
    threshold = float(np.clip(9.0 + spread * 2.4, 13.0, 34.0))
    distance = np.linalg.norm(lab - background.reshape(1, 1, 3), axis=2)

    background_mask = None
    method = "opencv-edge-background"
    if spread <= 12.0:
        similar = (distance <= threshold).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(similar, connectivity=8)
        edge_labels = np.unique(np.concatenate((
            labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1],
        )))
        edge_labels = edge_labels[edge_labels != 0]
        if edge_labels.size:
            background_mask = np.isin(labels, edge_labels).astype(np.uint8) * 255

    # Non-uniform backdrops or an unconvincing color-key result use GrabCut.
    if background_mask is None or not (0.015 <= float(np.mean(background_mask > 0)) <= 0.92):
        method = "opencv-grabcut"
        mask = np.full((h, w), cv2.GC_PR_FGD, dtype=np.uint8)
        mask[:band, :] = cv2.GC_BGD
        mask[-band:, :] = cv2.GC_BGD
        mask[:, :band] = cv2.GC_BGD
        mask[:, -band:] = cv2.GC_BGD
        # Border-colored areas are probable background. Clear central pixels
        # are probable foreground; the remaining area is decided by GrabCut.
        mask[distance <= threshold] = cv2.GC_PR_BGD
        ellipse = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(ellipse, (w // 2, h // 2), (max(1, int(w * .28)), max(1, int(h * .42))),
                    0, 0, 360, 1, -1)
        mask[(ellipse > 0) & (distance > threshold * 1.35)] = cv2.GC_FGD
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        try:
            cv2.grabCut(rgb, mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
            foreground = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
            background_mask = (~foreground).astype(np.uint8) * 255
        except Exception as exc:
            return original, BackgroundRemovalReport(
                False, "none", 0.0,
                f"Automatic segmentation could not confidently separate the subject ({exc}); source kept unchanged.",
            )

    background_fraction = float(np.mean(background_mask > 0))
    foreground_fraction = 1.0 - background_fraction
    if not (0.015 <= background_fraction <= 0.92 and foreground_fraction >= 0.05):
        return original, BackgroundRemovalReport(
            False, "none", background_fraction,
            "No reliable background region was found; source kept unchanged so no character pixels are lost.",
        )

    # Remove a one-pixel matte fringe, then feather the cutout edge very lightly.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    background_mask = cv2.dilate(background_mask, kernel, iterations=1)
    foreground_alpha = 255 - background_mask
    foreground_alpha = cv2.GaussianBlur(foreground_alpha, (0, 0), 0.75)
    if scale != 1.0:
        alpha_image = Image.fromarray(foreground_alpha, "L").resize(
            original.size, Image.Resampling.BILINEAR
        )
        foreground_alpha = np.asarray(alpha_image, dtype=np.uint8)

    # Decontaminate anti-aliased edge colours against the sampled border matte.
    # Without this step, a dark character extracted from a white studio backdrop
    # retains a pale fringe even though its alpha channel looks transparent.
    edge_alpha = foreground_alpha.astype(np.float32) / 255.0
    source_rgb = np.asarray(original.convert("RGB"), dtype=np.float32)
    work_border = np.concatenate((
        rgb[:band].reshape(-1, 3), rgb[-band:].reshape(-1, 3),
        rgb[:, :band].reshape(-1, 3), rgb[:, -band:].reshape(-1, 3),
    ), axis=0)
    background_rgb = np.median(work_border, axis=0).astype(np.float32)
    corrected = (source_rgb - background_rgb[None, None, :] * (1.0 - edge_alpha[..., None]))
    corrected /= np.maximum(edge_alpha[..., None], 0.12)
    # Restrict colour correction to partially transparent edge pixels; solid
    # character pixels, including white eyes/teeth/cloth, remain untouched.
    edge_weight = np.clip((0.985 - edge_alpha) / 0.70, 0.0, 1.0)
    edge_weight[edge_alpha < 0.08] = 0.0
    rgb_out = source_rgb * (1.0 - edge_weight[..., None]) + np.clip(corrected, 0, 255) * edge_weight[..., None]
    rgb_out[foreground_alpha <= 1] = 0
    rgba_out = np.dstack((np.clip(rgb_out, 0, 255).astype(np.uint8), foreground_alpha))
    result = Image.fromarray(rgba_out, "RGBA")
    matte_quality = "uniform-border" if spread <= 7.0 else "review-edges"
    report = BackgroundRemovalReport(
        True, method, background_fraction,
        "Background isolated with CPU segmentation and anti-aliased edge decontamination. Review fine hair, feather and cape edges before game export.",
        edge_decontamination=True, matte_quality=matte_quality,
    )
    return result, report


def remove_background_with_report(
    image: Image.Image, model_name: str = "u2net", *, prefer_ai: bool = True,
) -> tuple[Image.Image, BackgroundRemovalReport]:
    """Remove a backdrop automatically; optional rembg is an enhancement only.

    An existing alpha channel is preserved as-is. When rembg is absent, fails to
    download weights, or errors during inference, OpenCV takes over. If no safe
    cutout can be produced, the original RGBA image is returned and generation
    is still allowed to continue.
    """
    global _SESSION, _REMBG_DISABLED, _REMBG_FAILURE_NOTE
    original = image.convert("RGBA")
    alpha = np.asarray(original.getchannel("A"), dtype=np.uint8)
    if np.any(alpha < 255):
        return original, BackgroundRemovalReport(
            False, "existing-alpha", 0.0, "Source already contains transparency; existing alpha preserved.",
            edge_decontamination=False, matte_quality="existing-alpha",
        )

    if prefer_ai and not _REMBG_DISABLED:
        try:
            from rembg import new_session, remove
            if _SESSION is None:
                _SESSION = new_session(model_name, providers=["CPUExecutionProvider"])
            buffer = BytesIO()
            original.convert("RGB").save(buffer, format="PNG")
            result = remove(buffer.getvalue(), session=_SESSION, only_mask=False, alpha_matting=False)
            cutout = Image.open(BytesIO(result)).convert("RGBA")
            if cutout.size != original.size:
                cutout = cutout.resize(original.size, Image.Resampling.LANCZOS)
            return cutout, BackgroundRemovalReport(
                True, f"rembg:{model_name}",
                1.0 - float(np.mean(np.asarray(cutout.getchannel("A")) > 0)),
                "Background removed with the optional AI segmenter.",
                edge_decontamination=False, matte_quality="AI-segmentation",
            )
        except Exception as exc:
            # Disable this optional backend for the current process after a
            # failed import/model download/inference; do not retry it for every
            # frame in a video and repeatedly stall the user.
            _REMBG_DISABLED = True
            _REMBG_FAILURE_NOTE = f"AI background removal unavailable ({type(exc).__name__}). "
            ai_note = _REMBG_FAILURE_NOTE + "Using built-in CPU fallback. "
    elif _REMBG_DISABLED:
        ai_note = _REMBG_FAILURE_NOTE + "Using built-in CPU fallback. "
    else:
        ai_note = ""

    try:
        cutout, report = _opencv_background_cutout(original)
    except Exception as exc:
        # Optional preprocessing must never prevent the primary animation job.
        cutout = original
        report = BackgroundRemovalReport(
            False, "none", 0.0,
            f"Built-in background segmentation failed ({type(exc).__name__}); source kept unchanged.",
        )
    report.message = ai_note + report.message
    if not report.applied and report.method != "existing-alpha":
        warnings.warn(report.message, RuntimeWarning, stacklevel=2)
    return cutout, report


def remove_background(image: Image.Image, model_name: str = "u2net") -> Image.Image:
    """Backward-compatible API returning a cutout without requiring rembg."""
    result, _report = remove_background_with_report(image, model_name=model_name)
    return result
