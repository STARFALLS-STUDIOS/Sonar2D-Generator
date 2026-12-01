"""Optional MOSS-SoundEffect-v2 audio backend.

Install instructions are in the Colab notebook. This model is loaded only when
sound cues are requested, and is unloaded before video/normal inference starts.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

from .audio import SoundCue, mix_sound_cues, write_cue_manifest
from .runtime import get_compute_device, get_model_cache_kwargs, get_torch_dtype

MODEL_ID = "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
_AUDIO_PIPE = None


def _select_audio_dtype(torch, device: str):
    """Choose a supported dtype without using NVIDIA-only capability queries on ROCm."""
    if device != "cuda":
        return torch.float32
    hip_version = getattr(getattr(torch, "version", None), "hip", None)
    if hip_version:
        # ROCm/HIP does not expose NVIDIA SM compute-capability semantics.
        return torch.float16
    capability = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if capability[0] >= 8 else torch.float16


def get_audio_pipeline():
    global _AUDIO_PIPE
    if _AUDIO_PIPE is not None:
        return _AUDIO_PIPE

    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    try:
        import torch
        from moss_soundeffect_v2 import MossSoundEffectPipeline
    except ImportError as exc:
        raise RuntimeError(
            "Sound generation is optional. Install the MOSS-SoundEffect-v2 package in this Python environment, then restart the application. The model backend may have additional hardware requirements."
        ) from exc

    device = get_compute_device(torch)
    dtype = _select_audio_dtype(torch, device)
    _AUDIO_PIPE = MossSoundEffectPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device=device,
        **get_model_cache_kwargs(),
    )
    return _AUDIO_PIPE


def unload_audio_pipeline() -> None:
    global _AUDIO_PIPE
    if _AUDIO_PIPE is not None:
        del _AUDIO_PIPE
        _AUDIO_PIPE = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def generate_soundtrack(
    cues: list[SoundCue],
    output_dir: Path,
    *,
    animation_duration: float,
    inference_steps: int = 30,
    cfg_scale: float = 4.0,
) -> tuple[Path, Path]:
    """Generate each SFX cue and mix it into an animation-length WAV timeline.

    The model is text-to-audio, not video-conditioned. Exact synchronization is
    achieved by placing each cue at the editable start time supplied by the user.
    """
    if not cues:
        raise ValueError("No sound cues were provided.")
    if not 10 <= int(inference_steps) <= 100:
        raise ValueError("Sound inference steps must be between 10 and 100.")

    pipe = get_audio_pipeline()
    event_dir = output_dir / "audio" / "events"
    event_dir.mkdir(parents=True, exist_ok=True)
    cue_files: list[tuple[SoundCue, Path]] = []
    for index, cue in enumerate(cues):
        cue_path = event_dir / f"cue_{index:02d}.wav"
        # MOSS is most reliable with a little generation context. The mixer trims
        # the result to the exact cue duration and timeline location.
        generation_seconds = max(2.0, min(10.0, cue.duration_seconds + 0.75))
        waveform = pipe(
            prompt=cue.prompt,
            seconds=generation_seconds,
            num_inference_steps=int(inference_steps),
            cfg_scale=float(cfg_scale),
        )
        pipe.save_audio(waveform, str(cue_path))
        cue_files.append((cue, cue_path))

    manifest = write_cue_manifest(cues, output_dir / "audio" / "sound_cues.json")
    soundtrack = mix_sound_cues(
        cue_files,
        output_dir / "audio" / "animation_soundtrack.wav",
        animation_duration=animation_duration,
    )
    return soundtrack, manifest
