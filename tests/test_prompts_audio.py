import numpy as np
import soundfile as sf
import pytest
from pathlib import Path

from sonar2d_generator.audio import SoundCue, mix_sound_cues, parse_sound_cues
from sonar2d_generator.prompts import build_prompt


def test_prompt_supports_plant_and_custom_motion():
    prompt = build_prompt(
        "Custom",
        "A clump of blue grass sways left and right in a strong wind.",
        "Plant / grass / foliage",
        "Side view",
        "Loop",
    )
    assert "grass" in prompt.lower()
    assert "attachment points" in prompt.lower()
    assert "loopable" in prompt.lower()


def test_prompt_supports_non_humanoid_creature():
    prompt = build_prompt("Run / fast locomotion", "", "Non-humanoid creature")
    assert "non-humanoid" in prompt.lower()
    assert "appropriate to this subject" in prompt


def test_custom_requires_prompt():
    with pytest.raises(ValueError, match="Enter a custom animation prompt"):
        build_prompt("Custom", "", "Prop / object")


def test_parse_sound_cues():
    cues = parse_sound_cues(
        "# cue list\n0.0 | 0.4 | two quick footsteps\n0.8 | 0.5 | a short growl",
        2.0,
    )
    assert len(cues) == 2
    assert cues[0] == SoundCue(0.0, 0.4, "two quick footsteps")


def test_parse_sound_cues_rejects_out_of_range():
    with pytest.raises(ValueError, match="ends after"):
        parse_sound_cues("1.5 | 0.8 | long rustle", 2.0)


def test_mix_cues_places_audio_at_requested_time(tmp_path: Path):
    sample_rate = 1000
    clip = np.ones((500, 1), dtype=np.float32) * 0.25
    clip_path = tmp_path / "clip.wav"
    sf.write(clip_path, clip, sample_rate)
    cue = SoundCue(0.5, 0.5, "short test sound")
    output_path = tmp_path / "mixed.wav"
    mix_sound_cues([(cue, clip_path)], output_path, animation_duration=2.0, sample_rate=sample_rate)

    mixed, sr = sf.read(output_path, always_2d=True)
    assert sr == sample_rate
    assert mixed.shape == (2000, 2)
    assert np.max(np.abs(mixed[:400])) == pytest.approx(0.0)
    assert np.mean(mixed[500:900]) > 0.15
    assert np.max(np.abs(mixed[1000:])) == pytest.approx(0.0)
