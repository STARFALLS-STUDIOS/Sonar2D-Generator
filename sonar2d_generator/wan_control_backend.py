# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS
"""Local Wan2.1-Fun Control inference for mocap-guided sprite animation."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image

from .wan_backend import CONTROL_MODEL_ID, _fit_model_canvas, _load_pipeline, _sample_exact


def generate_control_video_frames(
    reference_image: Image.Image,
    control_video_path: str | Path,
    prompt: str,
    negative_prompt: str,
    *,
    width: int,
    height: int,
    num_frames: int,
    num_inference_steps: int = 30,
    guidance_scale: float = 5.0,
    seed: int = 1234,
) -> list[Image.Image]:
    """Generate frames conditioned on both the character reference and mocap pose video.

    Inference is local and accelerator-backed through the shared DiffSynth
    pipeline/cache. No CPU fallback or hosted endpoint is used.
    """
    source = Path(control_video_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Pose-control video not found: {source}")
    if int(width) % 16 or int(height) % 16:
        raise ValueError("AI video dimensions must be divisible by 16.")
    if not 4 <= int(num_frames) <= 32:
        raise ValueError("Output frame count must be between 4 and 32.")
    try:
        from diffsynth.utils.data import VideoData
    except Exception as exc:
        raise RuntimeError("Wan pose-guided animation requires the configured DiffSynth-Studio AI runtime.") from exc

    pipe = _load_pipeline(CONTROL_MODEL_ID)
    control = VideoData(str(source), height=int(height), width=int(width))
    reference = _fit_model_canvas(reference_image, int(width), int(height)).convert("RGB")
    try:
        result = pipe(
            prompt=str(prompt),
            negative_prompt=str(negative_prompt),
            control_video=control,
            reference_image=reference,
            seed=int(seed),
            height=int(height),
            width=int(width),
            num_frames=49,
            num_inference_steps=int(num_inference_steps),
            cfg_scale=float(guidance_scale),
            tiled=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Wan Control inference failed. Check accelerator support, available GPU memory, the cached Control checkpoint, "
            f"and the pose-control MP4. Original error: {exc}"
        ) from exc
    raw = result.frames[0] if hasattr(result, "frames") else result
    frames: list[Image.Image] = []
    for frame in raw:
        if isinstance(frame, Image.Image):
            frames.append(frame.convert("RGBA"))
        else:
            frames.append(Image.fromarray(frame).convert("RGBA"))
    return _sample_exact(frames, int(num_frames))
