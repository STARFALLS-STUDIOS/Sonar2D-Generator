"""Per-frame screen-space normal estimation using Marigold Normals."""
from __future__ import annotations

from typing import Sequence
import numpy as np
from PIL import Image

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

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Select a Colab GPU runtime to estimate normal maps.")

    _NORMALS_PIPE = MarigoldNormalsPipeline.from_pretrained(
        NORMALS_MODEL_ID,
        torch_dtype=torch.float16,
    )
    _NORMALS_PIPE.enable_model_cpu_offload()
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


def estimate_normal_map(
    image: Image.Image,
    alpha: Image.Image | None = None,
    *,
    steps: int = 4,
    flip_green: bool = False,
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
    normal = Image.fromarray(rgb8, mode="RGB").resize(rgb.size, Image.Resampling.BILINEAR).convert("RGBA")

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
    steps: int = 4,
    flip_green: bool = False,
) -> list[Image.Image]:
    """Estimate normal maps sequentially to keep GPU memory usage low."""
    result: list[Image.Image] = []
    for frame in frames:
        rgba = frame.convert("RGBA")
        alpha = rgba.getchannel("A")
        # Replace transparent pixels with neutral gray before inference to reduce edge artifacts.
        bg = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
        bg.alpha_composite(rgba)
        normal = estimate_normal_map(bg.convert("RGB"), alpha, steps=steps, flip_green=flip_green)
        result.append(normal)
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


def height_gradient_normal_map(
    image: Image.Image,
    mask: Image.Image | None = None,
    *,
    strength: float = 2.0,
    blur_radius: float = 1.2,
) -> Image.Image:
    """Fast CPU approximate normal map from luminance gradients.

    This fallback is useful on Colab T4 when users want selective normals but
    do not want to download/run Marigold. It is a bump approximation, not a
    learned geometric normal estimate.
    """
    from PIL import ImageFilter
    rgb = image.convert("RGB")
    gray = np.asarray(rgb.convert("L").filter(ImageFilter.GaussianBlur(max(0.0, float(blur_radius)))), dtype=np.float32) / 255.0
    gy, gx = np.gradient(gray)
    nx = -gx * float(strength) * 8.0
    ny = -gy * float(strength) * 8.0
    nz = np.ones_like(nx)
    vectors = np.stack([nx, ny, nz], axis=-1)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    encoded = np.clip((vectors * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    if mask is not None:
        selected = np.asarray(mask.convert("L").resize(rgb.size, Image.Resampling.NEAREST)) > 127
        encoded[~selected] = (128, 128, 255)
    alpha = np.asarray(image.convert("RGBA").getchannel("A"), dtype=np.uint8)
    return Image.fromarray(np.dstack([encoded, alpha]), "RGBA")
