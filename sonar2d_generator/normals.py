"""Per-frame screen-space normal estimation using Marigold Normals."""
from __future__ import annotations

from typing import Sequence
import numpy as np
from PIL import Image

from .runtime import get_compute_device, get_model_cache_kwargs, get_torch_dtype

# Apache-2.0 checkpoint. It is the earlier Marigold normals checkpoint;
# v1.1 is newer but uses a different license, so this project defaults to v0.1.
NORMALS_MODEL_ID = "prs-eth/marigold-normals-v0-1"
_NORMALS_PIPE = None


def get_normals_pipeline():
    global _NORMALS_PIPE
    if _NORMALS_PIPE is not None:
        return _NORMALS_PIPE

    import torch
    from diffusers import MarigoldNormalsPipeline

    device = get_compute_device(torch)
    _NORMALS_PIPE = MarigoldNormalsPipeline.from_pretrained(
        NORMALS_MODEL_ID,
        torch_dtype=get_torch_dtype(torch, device),
        **get_model_cache_kwargs(),
    )
    if device == "cuda":
        _NORMALS_PIPE.enable_model_cpu_offload()
    else:
        _NORMALS_PIPE.to(device)
    return _NORMALS_PIPE


def unload_normals_pipeline() -> None:
    global _NORMALS_PIPE
    if _NORMALS_PIPE is not None:
        del _NORMALS_PIPE
        _NORMALS_PIPE = None
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def detect_pixel_art_profile(image: Image.Image) -> bool:
    """Heuristically detect hard-edged, limited-palette pixel art.

    This deliberately errs on the side of *not* classifying smooth painted art
    as pixel art. Users can still force the pixel profile from the UI.
    """
    rgba = image.convert("RGBA")
    rgb = np.asarray(rgba.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    # Palette size is measured after a small quantization to ignore tiny JPG noise.
    quantized = (rgb // 8).astype(np.uint8)
    palette_size = int(np.unique(quantized.reshape(-1, 3), axis=0).shape[0])
    if palette_size < 2 or palette_size > 192:
        return False
    if min(w, h) < 24:
        # Tiny photographs, flat icons and solid placeholders must not be
        # auto-classified solely because they cannot be downsampled. They need
        # actual hard colour boundaries to qualify as pixel art.
        edges = np.any(rgb[1:, :, :] != rgb[:-1, :, :], axis=2).sum()
        edges += np.any(rgb[:, 1:, :] != rgb[:, :-1, :], axis=2).sum()
        return palette_size <= 32 and edges >= max(2, (w * h) // 12)
    # Pixel art tends to be exactly representable by a smaller nearest-neighbor
    # grid. Test common integer cell sizes and compare in source resolution.
    best_error = float("inf")
    for factor in (2, 3, 4, 6):
        if w // factor < 8 or h // factor < 8:
            continue
        reduced = rgba.resize((max(1, w // factor), max(1, h // factor)), Image.Resampling.BOX)
        restored = reduced.resize((w, h), Image.Resampling.NEAREST)
        a = np.asarray(rgba.convert("RGB"), dtype=np.int16)
        b = np.asarray(restored.convert("RGB"), dtype=np.int16)
        best_error = min(best_error, float(np.abs(a - b).mean()))
    # Small sprites and palette-limited images get a slightly wider threshold.
    threshold = 6.0 if max(w, h) <= 256 else 3.8
    return palette_size <= 128 and best_error <= threshold


def _edge_aware_height_field(lightness: np.ndarray, *, pixel_art: bool, seamless: bool, blur_radius: float = 1.2) -> np.ndarray:
    """Build a perceptual height field, using explicit periodic padding for tiles."""
    import cv2
    if pixel_art:
        return lightness.astype(np.float32, copy=True)
    h, w = lightness.shape[:2]
    working = np.tile(lightness, (3, 3)) if seamless else lightness
    working = cv2.bilateralFilter(working, 5, 0.08, max(1.0, float(blur_radius) * 1.8))
    coarse = cv2.GaussianBlur(working, (0, 0), max(0.1, float(blur_radius)), borderType=cv2.BORDER_REFLECT101)
    fine = working - cv2.GaussianBlur(working, (0, 0), max(0.35, float(blur_radius) * 0.55), borderType=cv2.BORDER_REFLECT101)
    mixed = 0.78 * coarse + 0.22 * fine
    if seamless:
        return mixed[h:2 * h, w:2 * w]
    return mixed


def _scharr_gradients(field: np.ndarray, *, seamless: bool) -> tuple[np.ndarray, np.ndarray]:
    """Compute Scharr derivatives with true periodic edges when requested."""
    import cv2
    if seamless:
        padded = np.pad(field, ((1, 1), (1, 1)), mode="wrap")
        gx = cv2.Scharr(padded, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_CONSTANT)[1:-1, 1:-1] / 32.0
        gy = cv2.Scharr(padded, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_CONSTANT)[1:-1, 1:-1] / 32.0
        return gx, gy
    return (
        cv2.Scharr(field, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_REFLECT101) / 32.0,
        cv2.Scharr(field, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REFLECT101) / 32.0,
    )


def _silhouette_gradients(foreground: np.ndarray, *, seamless: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance-to-alpha-boundary gradients, optionally evaluated periodically."""
    import cv2
    source = (foreground > 0).astype(np.uint8)
    h, w = source.shape[:2]
    if seamless:
        working = np.tile(source, (3, 3))
        distance_working = cv2.distanceTransform(working, cv2.DIST_L2, 3)
        distance = distance_working[h:2 * h, w:2 * w]
    else:
        distance = cv2.distanceTransform(source, cv2.DIST_L2, 3)
    gx, gy = _scharr_gradients(distance.astype(np.float32), seamless=seamless)
    return distance.astype(np.float32), gx, gy


def estimate_normal_map(
    image: Image.Image,
    alpha: Image.Image | None = None,
    *,
    steps: int = 10,
    flip_green: bool = False,
    pixel_art: bool = False,
) -> Image.Image:
    """Estimate a screen-space normal map, mask it by alpha, and return RGBA.

    Marigold normals are camera/screen-space estimates (not physically measured
    mesh normals). The model documents X right, Y up, Z toward the viewer.
    """
    if not 10 <= int(steps) <= 50:
        raise ValueError("Marigold Normals v0.1 is documented for 10–50 denoising steps.")
    pipe = get_normals_pipeline()
    rgb = image.convert("RGB")
    output = pipe(image=rgb, num_inference_steps=int(steps), ensemble_size=1)
    prediction = output.prediction
    if hasattr(prediction, "detach"):
        prediction = prediction.detach().float().cpu().numpy()
    prediction = np.asarray(prediction)
    if prediction.ndim == 4:
        prediction = prediction[0]
    if prediction.shape[0] == 3:
        prediction = np.moveaxis(prediction, 0, -1)
    elif prediction.shape[-1] != 3:
        raise RuntimeError(f"Unexpected normals tensor shape: {prediction.shape}")

    # Model output is a unit-vector field in [-1, 1]. Convert to standard RGB encoding.
    vectors = np.nan_to_num(prediction, nan=0.0, posinf=1.0, neginf=-1.0)
    vectors = np.clip(vectors, -1.0, 1.0)
    if flip_green:
        vectors[..., 1] *= -1.0
    rgb8 = np.clip((vectors * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    normal_resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
    normal = Image.fromarray(rgb8, mode="RGB").resize(rgb.size, normal_resample).convert("RGBA")

    if alpha is not None:
        mask = alpha.convert("L").resize(rgb.size, Image.Resampling.BILINEAR)
        normal.putalpha(mask)
        # Keep transparent pixels at the neutral +Z normal, avoiding black fringes in atlases.
        arr = np.asarray(normal).copy()
        transparent = arr[..., 3] == 0
        arr[transparent, 0] = 128
        arr[transparent, 1] = 128
        arr[transparent, 2] = 255
        normal = Image.fromarray(arr, mode="RGBA")
    return normal


def estimate_sequence(
    frames: Sequence[Image.Image],
    *,
    steps: int = 10,
    flip_green: bool = False,
    pixel_art: bool = False,
    detail_strength: float = 0.42,
    silhouette_strength: float = 0.72,
    seamless: bool = False,
) -> list[Image.Image]:
    """Estimate, align and refine a normal frame for every input sprite frame.

    The learned estimator provides broad form; an edge-aware material relief
    pass adds per-pixel contours and silhouette bevels. Pixel-art profile is
    auto-detected unless explicitly forced, and seamless textures use periodic
    derivatives. Every result preserves source dimensions and alpha exactly.
    """
    result: list[Image.Image] = []
    for frame in frames:
        rgba = frame.convert("RGBA")
        alpha = rgba.getchannel("A")
        pixel_profile = bool(pixel_art or detect_pixel_art_profile(rgba))
        # Replace transparent pixels with neutral gray before inference to reduce edge artifacts.
        bg = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
        bg.alpha_composite(rgba)
        # Channel convention is applied after all refinement, so user-requested
        # DirectX green flipping affects the model and added gradients equally.
        normal = estimate_normal_map(
            bg.convert("RGB"), alpha, steps=steps, flip_green=False, pixel_art=pixel_profile,
        )
        result.append(refine_normal_map(
            rgba, normal, detail_strength=detail_strength,
            silhouette_strength=silhouette_strength, pixel_art=pixel_profile,
            seamless=seamless, flip_green=flip_green,
        ))
    return result


def temporal_smooth_normals(
    color_frames: Sequence[Image.Image],
    normal_frames: Sequence[Image.Image],
    *,
    strength: float = 0.35,
    loop: bool = True,
    bidirectional: bool = True,
) -> list[Image.Image]:
    """Reduce frame-to-frame normal flicker by optical-flow warping and blending.

    The color sequence supplies motion vectors. Normals are reprojected from an
    adjacent frame into the current frame, blended as vectors, then renormalized.
    This is a screen-space temporal stabilizer, not physically based temporal
    reconstruction; too much strength can smear genuinely changing surfaces.
    """
    if len(color_frames) != len(normal_frames):
        raise ValueError("Color and normal frame counts must match for temporal smoothing.")
    if not normal_frames:
        return []
    strength = float(np.clip(strength, 0.0, 0.95))
    output = [frame.convert("RGBA").copy() for frame in normal_frames]
    if strength <= 0 or len(output) < 2:
        return output
    import cv2

    def as_vectors(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
        vec = arr[..., :3] * 2.0 - 1.0
        norm = np.linalg.norm(vec, axis=2, keepdims=True)
        vec = vec / np.maximum(norm, 1e-6)
        return vec.astype(np.float32), arr[..., 3].astype(np.float32)

    vectors = [as_vectors(frame)[0] for frame in output]
    alphas = [as_vectors(frame)[1] for frame in output]
    grays = [cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2GRAY) for frame in color_frames]
    h, w = grays[0].shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def pass_direction(indices: list[int], neighbor_fn):
        for i in indices:
            j = neighbor_fn(i)
            # Flow is computed current -> neighbor, so remapping the neighbor at
            # (x + flow) samples the matching pixel for the current coordinate.
            flow = cv2.calcOpticalFlowFarneback(grays[i], grays[j], None, 0.5, 3, 19, 3, 5, 1.1, 0)
            map_x = xx + flow[..., 0]
            map_y = yy + flow[..., 1]
            warped = cv2.remap(vectors[j], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            warped_alpha = cv2.remap(alphas[j], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = np.clip(warped_alpha * alphas[i], 0.0, 1.0)[..., None]
            blend = strength * valid
            mixed = vectors[i] * (1.0 - blend) + warped * blend
            mixed /= np.maximum(np.linalg.norm(mixed, axis=2, keepdims=True), 1e-6)
            vectors[i] = mixed

    if loop:
        pass_direction(list(range(1, len(output))), lambda i: i - 1)
        pass_direction([0], lambda i: len(output) - 1)
        if bidirectional:
            pass_direction(list(range(len(output)-2, -1, -1)), lambda i: (i + 1) % len(output))
    else:
        pass_direction(list(range(1, len(output))), lambda i: i - 1)
        if bidirectional:
            pass_direction(list(range(len(output)-2, -1, -1)), lambda i: i + 1)

    result = []
    for vec, alpha in zip(vectors, alphas):
        rgb = np.clip((vec * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        a = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        arr = np.dstack([rgb, a])
        transparent = a == 0
        arr[transparent, 0] = 128; arr[transparent, 1] = 128; arr[transparent, 2] = 255
        result.append(Image.fromarray(arr, "RGBA"))
    return result


def apply_selective_normal_mask(
    normal_map: Image.Image,
    mask: Image.Image,
    *,
    strength: float = 1.0,
) -> Image.Image:
    """Keep detailed normals only under a selected mask; flatten the rest to +Z.

    Godot's 2D normal-map convention is X+, Y+, Z+. Unselected pixels are
    encoded as (128, 128, 255), so those surfaces receive diffuse lighting but
    no generated directional surface variation.
    """
    strength = float(np.clip(strength, 0.0, 3.0))
    rgba = np.asarray(normal_map.convert("RGBA"), dtype=np.float32).copy()
    selected = np.asarray(mask.convert("L").resize(normal_map.size, Image.Resampling.NEAREST)) > 127
    vectors = rgba[..., :3] / 127.5 - 1.0
    vectors[..., :2] *= strength
    vectors /= np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    rgb = np.clip((vectors * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    rgb[~selected] = (128, 128, 255)
    rgba[..., :3] = rgb
    rgba[..., 3] = 255
    return Image.fromarray(rgba.astype(np.uint8), "RGBA")


def _unit_vectors_from_normal(normal_map: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    rgba = np.asarray(normal_map.convert("RGBA"), dtype=np.float32) / 255.0
    vectors = rgba[..., :3] * 2.0 - 1.0
    vectors /= np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    return vectors.astype(np.float32), rgba[..., 3].astype(np.float32)


def _encode_normal_vectors(vectors: np.ndarray, alpha: np.ndarray) -> Image.Image:
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    rgb = np.clip((vectors * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    a = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    result = np.dstack([rgb, a])
    transparent = a == 0
    result[transparent, 0] = 128
    result[transparent, 1] = 128
    result[transparent, 2] = 255
    return Image.fromarray(result, "RGBA")


def refine_normal_map(
    image: Image.Image,
    normal_map: Image.Image,
    *,
    detail_strength: float = 0.42,
    silhouette_strength: float = 0.72,
    pixel_art: bool = False,
    seamless: bool = False,
    flip_green: bool = False,
) -> Image.Image:
    """Add edge-aware pixel detail and alpha-silhouette depth to a normal map.

    This is a deterministic refinement pass, not a replacement for a learned
    normal estimator. It improves the per-pixel alignment and preserves alpha;
    the model's large-scale shape estimate remains the primary signal.
    """
    import cv2

    source = image.convert("RGBA")
    resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
    base = normal_map.convert("RGBA").resize(source.size, resample)
    base_vectors, _ = _unit_vectors_from_normal(base)
    rgba = np.asarray(source, dtype=np.uint8)
    rgb = rgba[..., :3]
    alpha = rgba[..., 3].astype(np.float32) / 255.0
    detail_strength = float(np.clip(detail_strength, 0.0, 2.0))
    silhouette_strength = float(np.clip(silhouette_strength, 0.0, 2.0))

    # Use perceptual lightness and an edge-preserving filter rather than a raw
    # RGB-to-gray gradient. Pixel-art users explicitly bypass smoothing.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0].astype(np.float32) / 255.0
    height_field = _edge_aware_height_field(lightness, pixel_art=pixel_art, seamless=seamless, blur_radius=1.2)
    gx, gy = _scharr_gradients(height_field, seamless=seamless)
    # Normalize detail over a stable range. This keeps a subtle material grain
    # from overwhelming the primary normal estimate.
    detail_x = -gx * 5.5 * detail_strength
    detail_y = -gy * 5.5 * detail_strength

    # The alpha silhouette provides a controllable bevel cue. The influence is
    # limited to a narrow interior band so it does not turn the whole sprite into
    # a sphere. It also avoids treating transparent RGB fringes as real geometry.
    silhouette_x = np.zeros_like(detail_x)
    silhouette_y = np.zeros_like(detail_y)
    foreground = (alpha > 0.02).astype(np.uint8)
    if silhouette_strength > 0 and np.any(foreground) and np.any(foreground == 0):
        distance, dx, dy = _silhouette_gradients(foreground, seamless=seamless)
        band = np.exp(-distance / max(2.0, min(source.size) * 0.035))
        silhouette_x = -dx * band * silhouette_strength * 0.52
        silhouette_y = -dy * band * silhouette_strength * 0.52

    vectors = base_vectors.copy()
    vectors[..., 0] += detail_x + silhouette_x
    vectors[..., 1] += detail_y + silhouette_y
    # Keep Z positive for a 2D-facing surface while re-normalizing the vector.
    vectors[..., 2] = np.maximum(vectors[..., 2], 0.08)
    if flip_green:
        vectors[..., 1] *= -1.0
    vectors /= np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    result = _encode_normal_vectors(vectors, alpha)
    return result


def height_gradient_normal_map(
    image: Image.Image,
    mask: Image.Image | None = None,
    *,
    strength: float = 2.0,
    blur_radius: float = 1.2,
    pixel_art: bool = False,
    seamless: bool = False,
    silhouette_strength: float = 0.8,
    detail_strength: float = 0.42,
    flip_green: bool = False,
) -> Image.Image:
    """Build a multi-scale, alpha-aware relief normal map without model weights.

    The CPU path uses edge-preserving lightness gradients and a shallow bevel
    around transparent silhouettes. ``pixel_art`` disables blur and uses hard
    nearest-neighbour pixel geometry; ``seamless`` uses wraparound derivatives
    for repeating textures. This is an approximation, not a learned surface
    reconstruction.
    """
    import cv2
    from PIL import ImageFilter

    rgba = image.convert("RGBA")
    rgb = np.asarray(rgba.convert("RGB"), dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0].astype(np.float32) / 255.0
    height = _edge_aware_height_field(lightness, pixel_art=pixel_art, seamless=seamless, blur_radius=blur_radius)
    gx, gy = _scharr_gradients(height, seamless=seamless)
    detail_gain = float(np.clip(detail_strength, 0.0, 2.0)) / 0.42 if detail_strength is not None else 1.0
    nx = -gx * float(strength) * detail_gain * 5.5
    ny = -gy * float(strength) * detail_gain * 5.5
    nz = np.ones_like(nx)

    alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255.0
    foreground = (alpha > 0.02).astype(np.uint8)
    if silhouette_strength > 0 and np.any(foreground) and np.any(foreground == 0):
        distance, dx, dy = _silhouette_gradients(foreground, seamless=seamless)
        band = np.exp(-distance / max(2.0, min(rgba.size) * 0.035))
        nx -= dx * band * float(silhouette_strength) * 0.52
        ny -= dy * band * float(silhouette_strength) * 0.52

    if flip_green:
        ny *= -1.0
    vectors = np.stack([nx, ny, nz], axis=-1)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    encoded = np.clip((vectors * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    if mask is not None:
        selected = np.asarray(mask.convert("L").resize(rgba.size, Image.Resampling.NEAREST)) > 127
        encoded[~selected] = (128, 128, 255)
    alpha_channel = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    return Image.fromarray(np.dstack([encoded, alpha_channel]), "RGBA")

