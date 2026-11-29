import numpy as np
import pytest
from PIL import Image, ImageDraw

from sonar2d_generator.attachments import HANDLING_MODES, attach_prop_frames
from sonar2d_generator.prompts import ACTIONS, build_prompt
from sonar2d_generator.rigs import (
    apply_turn_transform,
    default_rig,
    generate_pose_sequence,
    generate_rigged_animation,
    is_one_shot_rig_action,
    turn_scale_for_action,
)


def _sample_character():
    image = Image.new("RGBA", (128, 160), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    d.ellipse((48, 8, 80, 40), fill=(220, 180, 150, 255))
    d.rectangle((44, 38, 84, 88), fill=(40, 60, 160, 255))
    d.line((48, 52, 25, 82), fill=(40, 60, 160, 255), width=10)
    d.line((80, 52, 104, 82), fill=(40, 60, 160, 255), width=10)
    d.line((54, 86, 44, 145), fill=(30, 30, 40, 255), width=12)
    d.line((74, 86, 85, 145), fill=(30, 30, 40, 255), width=12)
    return image


def _sample_sword():
    image = Image.new("RGBA", (160, 32), (0, 0, 0, 0))
    d = ImageDraw.Draw(image)
    d.rectangle((4, 12, 42, 20), fill=(100, 60, 30, 255))
    d.rectangle((40, 6, 47, 26), fill=(220, 190, 90, 255))
    d.polygon([(47, 10), (150, 15), (47, 22)], fill=(190, 210, 230, 255))
    return image


def test_extended_action_presets_exist_and_have_ai_descriptions():
    required = [
        "Turn: Left to Right (180)", "Turn: Front to Back (180)", "Duck / crouch",
        "Jump / hop", "Slide", "Roll / tumble", "Dodge left", "Run + vault over object (hand-assisted)",
        "Two-handed overhead strike", "Tool swing / chop", "Draw weapon", "Holster weapon",
        "Turn: Front to Left (90)", "Turn: Full 360 spin", "Reload ranged weapon", "Dodge roll",
    ]
    for action in required:
        assert action in ACTIONS
        assert build_prompt(action, subject_type="Humanoid", loop_mode="One-shot")


def test_transition_actions_are_marked_one_shot():
    for action in ["Turn: Left to Right (180)", "Duck / crouch", "Slide", "Roll / tumble",
                   "Dodge left", "Run + vault over object (hand-assisted)", "Jump / hop", "Draw weapon", "Turn: Full 360 spin", "Reload ranged weapon"]:
        assert is_one_shot_rig_action(action)
    assert not is_one_shot_rig_action("Walk / crawl")


def test_turn_transform_squashes_and_flips_between_directions():
    assert turn_scale_for_action("Turn: Left to Right (180)", 0.0) == pytest.approx(1.0)
    assert turn_scale_for_action("Turn: Left to Right (180)", 1.0) == pytest.approx(-1.0)
    assert turn_scale_for_action("Turn: Left to Front (90)", 1.0) == pytest.approx(.08)
    image = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((2, 2, 8, 18), fill=(255, 0, 0, 255))
    transformed = apply_turn_transform(image, -1.0)
    assert transformed.getpixel((31, 10))[3] > 0
    assert transformed.getpixel((4, 10))[3] == 0


def test_new_humanoid_action_presets_produce_valid_pose_sequences():
    rig = default_rig("Humanoid")
    actions = [
        "Duck / crouch", "Slide", "Roll / tumble", "Dodge left", "Dodge right", "Dodge backward",
        "Run + vault over object (hand-assisted)", "Run + hurdle jump", "Climb / mantle",
        "Turn: Right to Left (180)", "Turn: Front to Back (180)", "One-handed weapon slash",
        "Two-handed overhead strike", "Weapon thrust / stab", "Aim / fire recoil", "Block / shield bash",
        "Tool swing / chop", "Pick up / interact", "Throw / release", "Draw weapon", "Holster weapon",
    ]
    for action in actions:
        poses = generate_pose_sequence(rig, action, 12, loop=False)
        assert len(poses) == 12
        assert all(set(pose) == {node["name"] for node in rig["nodes"]} for pose in poses)


def test_vault_has_reaching_hands_and_jump_has_root_arc():
    rig = default_rig("Humanoid")
    vault = generate_pose_sequence(rig, "Run + vault over object (hand-assisted)", 9, loop=False)
    jump = generate_pose_sequence(rig, "Jump / hop", 9, loop=False)
    assert vault[4]["right_wrist"] != vault[0]["right_wrist"]
    assert vault[4]["left_wrist"] != vault[0]["left_wrist"]
    root = rig["root"]
    assert jump[4][root][1] < jump[0][root][1]


def test_handheld_prop_single_hand_attachment_and_export_layer():
    actor = _sample_character()
    prop = _sample_sword()
    rig = default_rig("Humanoid")
    poses = generate_pose_sequence(rig, "Run / fast locomotion", 8)
    actor_frames = [actor.copy() for _ in poses]
    composites, prop_layers, hand_layers, report = attach_prop_frames(
        actor_frames, prop, rig, poses, handling="Right hand", grip=(.12, .5),
        scale=.9, prop_over_character=False,
    )
    assert len(composites) == len(prop_layers) == len(hand_layers) == len(poses)
    assert prop_layers[0].getchannel("A").getbbox() is not None
    assert report["handling"] == "Right hand"
    assert composites[0].size == actor.size


def test_two_handed_and_shield_modes_attach_to_both_wrists():
    actor = _sample_character()
    prop = _sample_sword()
    rig = default_rig("Humanoid")
    poses = generate_pose_sequence(rig, "Two-handed overhead strike", 6, loop=False)
    for handling in ("Two-handed grip", "Offhand / shield"):
        frames, layers, hand_layers, report = attach_prop_frames(
            [actor.copy() for _ in poses], prop, rig, poses,
            handling=handling, grip=(.12, .5), secondary_grip=(.38, .5),
        )
        assert len(frames) == len(layers) == len(hand_layers) == 6
        assert report["handling"] == handling


def test_draw_holster_and_mount_modes_are_available():
    actor = _sample_character()
    prop = _sample_sword()
    rig = default_rig("Humanoid")
    poses = generate_pose_sequence(rig, "Draw weapon", 5, loop=False)
    for handling in ("Draw from holster", "Holster to back", "Back mount", "Hip mount", "Left hand"):
        _, layers, hand_layers, report = attach_prop_frames([actor.copy() for _ in poses], prop, rig, poses, handling=handling)
        assert report["handling"] == handling
        assert layers[0].getchannel("A").getbbox() is not None
    assert set(HANDLING_MODES) >= {"Right hand", "Two-handed grip", "Offhand / shield"}


def test_rigged_turn_frames_are_generated_for_full_transition():
    image = _sample_character()
    frames, guides, poses = generate_rigged_animation(
        image, default_rig("Humanoid"), "Turn: Left to Right (180)", 8, loop=False,
    )
    assert len(frames) == len(guides) == len(poses) == 8
    assert frames[0].size == image.size
    assert frames[-1].size == image.size
    assert poses[0]["right_wrist"] != poses[-1]["right_wrist"]


def test_custom_motion_text_maps_to_specific_turn_and_vault_presets():
    from sonar2d_generator.rigs import infer_rig_action
    assert infer_rig_action("Custom", "Turn the character from front to back") == "Turn: Front to Back (180)"
    assert infer_rig_action("Custom", "Jump over the box using both hands to lift the legs") == "Run + vault over object (hand-assisted)"
    assert infer_rig_action("Custom", "Dodge roll left") == "Dodge roll"
    assert infer_rig_action("Custom", "Carry a crate with both hands") == "Carry / hold object"


def test_custom_instruction_one_shot_timing_and_duck_anticipation():
    from sonar2d_generator.prompts import is_one_shot_action
    assert is_one_shot_action("Custom", "Turn the character from front to back")
    assert "do not force a loop" in build_prompt("Custom", "Jump over a stone and land", loop_mode="Loop")
    rig = default_rig("Humanoid")
    poses = generate_pose_sequence(rig, "Duck / crouch", 9, loop=True)
    root = rig["root"]
    assert poses[4][root][1] > poses[0][root][1]
    assert poses[8][root][1] == pytest.approx(poses[0][root][1])
