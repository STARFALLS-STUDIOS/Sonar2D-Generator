# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

import pytest

from sonar2d_generator.engine_contracts import (
    ENGINE_SPECS, get_engine_ui_state, validate_engine_inputs,
)


def test_ai_engine_requires_only_start_and_shows_optional_keyframes():
    state = get_engine_ui_state("AI image-to-video")
    assert state["required_inputs"] == ["start_sprite"]
    assert state["optional_inputs"] == ["middle_keyframe", "final_keyframe"]
    assert state["visible"]["middle_keyframe"]
    assert state["visible"]["final_keyframe"]
    validate_engine_inputs("AI image-to-video", {"start_sprite": object()})


def test_layered_engine_requires_user_part_pngs_not_a_flattened_sprite():
    state = get_engine_ui_state("Layered skeletal animation")
    assert state["required_inputs"] == ["part_uploads"]
    assert state["visible"]["part_uploads"]
    assert not state["visible"]["start_sprite"]
    with pytest.raises(ValueError, match="transparent PNG body parts"):
        validate_engine_inputs("Layered skeletal animation", {})
    validate_engine_inputs("Layered skeletal animation", {"part_uploads": ["torso.png"]})


def test_mount_requires_one_to_four_riders():
    with pytest.raises(ValueError, match="between one and four"):
        validate_engine_inputs("Mount / multi-rider composition", {
            "start_sprite": object(), "mount_uploads": [],
        })
    with pytest.raises(ValueError, match="between one and four"):
        validate_engine_inputs("Mount / multi-rider composition", {
            "start_sprite": object(), "mount_uploads": [1, 2, 3, 4, 5],
        })
    validate_engine_inputs("Mount / multi-rider composition", {
        "start_sprite": object(), "mount_uploads": ["rider.png"],
    })


def test_every_engine_has_a_distinct_contract_and_visibility_map():
    assert len(ENGINE_SPECS) == 5
    for name in ENGINE_SPECS:
        state = get_engine_ui_state(name)
        assert state["engine"] == name
        assert isinstance(state["visible"], dict)
        assert state["required_inputs"]


def test_unknown_engine_is_rejected():
    with pytest.raises(ValueError, match="Unknown animation engine"):
        get_engine_ui_state("Something else")


def test_engine_specific_action_prompt_and_background_controls():
    ai = get_engine_ui_state("AI image-to-video")["visible"]
    layered = get_engine_ui_state("Layered skeletal animation")["visible"]
    foliage = get_engine_ui_state("Grass / foliage wind simulation")["visible"]
    mount = get_engine_ui_state("Mount / multi-rider composition")["visible"]
    assert ai["action"] and ai["subject_type"] and ai["prompt"]
    assert layered["action"] and layered["prompt"] and not layered["subject_type"]
    assert not foliage["action"] and not foliage["prompt"] and foliage["background_removal"]
    assert mount["action"] and mount["prompt"] and mount["background_removal"]


def test_manual_layered_and_pose_guided_expose_their_supported_controls():
    layered = get_engine_ui_state("Layered skeletal animation")["visible"]
    pose = get_engine_ui_state("Pose-guided 2D rig")["visible"]
    mount = get_engine_ui_state("Mount / multi-rider composition")["visible"]
    assert layered["loop_settings"] and layered["prop_settings"]
    assert pose["prop_settings"] and pose["rig_editor"]
    assert mount["anatomy"] and mount["rig_editor"] and mount["mount_settings"]
    assert not layered["start_sprite"] and not layered["background_removal"]


def test_reconstruction_is_available_only_in_compatible_single_sprite_modes():
    ai = get_engine_ui_state("AI image-to-video")["visible"]
    pose = get_engine_ui_state("Pose-guided 2D rig")["visible"]
    layered = get_engine_ui_state("Layered skeletal animation")["visible"]
    foliage = get_engine_ui_state("Grass / foliage wind simulation")["visible"]
    assert ai["reconstruction"] and pose["reconstruction"]
    assert not layered["reconstruction"] and not foliage["reconstruction"]
