"""Sound-cue parsing and timeline mixing utilities (no AI model required)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence
import json

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class SoundCue:
    start_seconds: float
    duration_seconds: float
    prompt: str
    event_type: str | None = None
    confidence: float | None = None
    frame_index: int | None = None
    source: str = "manual"


def parse_sound_cues(text: str, animation_duration: float) -> list[SoundCue]:
    """Parse one cue per line: start_seconds | duration_seconds | sound prompt."""
    cues: list[SoundCue] = []
    for line_number, raw in enumerate((text or "").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|", maxsplit=2)]
        if len(parts) != 3:
            raise ValueError(
                f"Sound cue line {line_number}: use start_seconds | duration_seconds | prompt."
            )
        try:
            start = float(parts[0])
            duration = float(parts[1])
        except ValueError as exc:
            raise ValueError(f"Sound cue line {line_number}: start and duration must be numbers.") from exc
        prompt = parts[2]
        if start < 0:
            raise ValueError(f"Sound cue line {line_number}: start time cannot be negative.")
        if duration <= 0:
            raise ValueError(f"Sound cue line {line_number}: duration must be positive.")
        if not prompt:
            raise ValueError(f"Sound cue line {line_number}: prompt cannot be empty.")
        if start >= animation_duration:
            raise ValueError(
                f"Sound cue line {line_number}: start time must be inside the {animation_duration:.2f}s animation."
            )
        if start + duration > animation_duration + 1e-6:
            raise ValueError(
                f"Sound cue line {line_number}: cue ends after the {animation_duration:.2f}s animation."
            )
        cues.append(SoundCue(start, duration, prompt))
    return cues


def write_cue_manifest(cues: Sequence[SoundCue], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(cue) for cue in cues], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def _resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio
    if len(audio) == 0:
        return audio
    target_length = max(1, round(len(audio) * target_rate / source_rate))
    old_x = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    new_x = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
    channels = [np.interp(new_x, old_x, audio[:, channel]) for channel in range(audio.shape[1])]
    return np.stack(channels, axis=1).astype(np.float32)


def mix_sound_cues(
    cue_files: Sequence[tuple[SoundCue, Path]],
    output_path: Path,
    *,
    animation_duration: float,
    sample_rate: int = 48_000,
    master_gain: float = 0.85,
) -> Path:
    """Mix separate cue WAVs at their exact user-specified start times."""
    if animation_duration <= 0:
        raise ValueError("Animation duration must be positive.")
    total_samples = max(1, int(round(animation_duration * sample_rate)))
    mix = np.zeros((total_samples, 2), dtype=np.float32)

    for cue, wav_path in cue_files:
        clip, clip_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
        clip = _resample_linear(clip, int(clip_rate), sample_rate)
        if clip.shape[1] == 1:
            clip = np.repeat(clip, 2, axis=1)
        elif clip.shape[1] > 2:
            clip = clip[:, :2]
        desired = max(0, int(round(cue.duration_seconds * sample_rate)))
        clip = clip[:desired]
        start = int(round(cue.start_seconds * sample_rate))
        end = min(total_samples, start + len(clip))
        if end > start:
            mix[start:end] += clip[: end - start] * float(master_gain)

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98:
        mix *= 0.98 / peak
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), np.clip(mix, -1.0, 1.0), sample_rate, subtype="PCM_16")
    return output_path
