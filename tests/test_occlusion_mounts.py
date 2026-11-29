import numpy as np
import pytest
from PIL import Image, ImageDraw

from sonar2d_generator.attachments import attach_prop_frames
from sonar2d_generator.layers import extract_masked_overlay
from sonar2d_generator.mounts import (
    MAX_RIDERS, compose_mount_riders, default_mount_seat_layout,
    parse_mount_layout, transform_rider_to_seat,
)
from sonar2d_generator.rigs import default_rig, generate_pose_sequence


def _actor():
    image = Image.new("RGBA", (128, 160), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((48, 8, 80, 40), fill=(220, 180, 150, 255))
    draw.rectangle((44, 38, 84, 88), fill=(40, 60, 160, 255))
    draw.line((48, 52, 25, 82), fill=(40, 60, 160, 255), width=10)
    draw.line((80, 52, 104, 82), fill=(40, 60, 160, 255), width=10)
    draw.line((54, 86, 44, 145), fill=(30, 30, 40, 255), width=12)
    draw.line((74, 86, 85, 145), fill=(30, 30, 40, 255), width=12)
    return image


def _sword():
    image = Image.new("RGBA", (160, 32), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 12, 42, 20), fill=(100, 60, 30, 255))
    draw.rectangle((40, 6, 47, 26), fill=(220, 190, 90, 255))
    draw.polygon([(47, 10), (150, 15), (47, 22)], fill=(190, 210, 230, 255))
    return image


def _editor_for_region(source, box):
    layer = Image.new("RGBA", source.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rectangle(box, fill=(255, 0, 255, 255))
    composite = source.convert("RGBA").copy()
    composite.alpha_composite(layer)
    return {"background": source.convert("RGBA"), "layers": [layer], "composite": composite}


def test_extract_masked_overlay_preserves_only_painted_pixels():
    source = _actor()
    overlay, mask = extract_masked_overlay(source, _editor_for_region(source, (75, 80, 95, 98)), feather_px=0)
    overlay_bbox = overlay.getchannel("A").getbbox()
    mask_bbox = mask.getbbox()
    assert overlay_bbox is not None and mask_bbox is not None
    assert overlay_bbox[0] >= mask_bbox[0] and overlay_bbox[1] >= mask_bbox[1]
    assert overlay.getpixel((80, 88))[3] == 255
    assert overlay.getpixel((30, 30))[3] == 0


def test_weapon_hand_occlusion_restores_hand_above_handle():
    actor = _actor()
    rig = default_rig("Humanoid")
    poses = generate_pose_sequence(rig, "Run / fast locomotion", 6)
    right_hand, _ = extract_masked_overlay(actor, _editor_for_region(actor, (75, 80, 94, 100)), feather_px=0)
    composites, prop_layers, hand_layers, report = attach_prop_frames(
        [actor.copy() for _ in poses], _sword(), rig, poses,
        handling="Right hand", grip=(.12, .5), prop_over_character=True,
        right_hand_layer=right_hand,
    )
    assert len(composites) == len(prop_layers) == len(hand_layers) == len(poses)
    assert report["foreground_hand_layers"]["right"] is True
    assert hand_layers[0].getchannel("A").getbbox() is not None
    # The returned foreground overlay is a distinct PNG-ready layer.
    assert np.asarray(hand_layers[0].getchannel("A")).sum() > 0


def test_two_handed_weapon_uses_both_foreground_hand_cutouts():
    actor = _actor()
    rig = default_rig("Humanoid")
    poses = generate_pose_sequence(rig, "Two-handed overhead strike", 5, loop=False)
    right, _ = extract_masked_overlay(actor, _editor_for_region(actor, (76, 80, 94, 100)), feather_px=0)
    left, _ = extract_masked_overlay(actor, _editor_for_region(actor, (23, 74, 39, 92)), feather_px=0)
    _, _, hand_layers, report = attach_prop_frames(
        [actor.copy() for _ in poses], _sword(), rig, poses,
        handling="Two-handed grip", right_hand_layer=right, left_hand_layer=left,
    )
    assert report["foreground_hand_layers"] == {"right": True, "left": True}
    assert all(layer.getchannel("A").getbbox() is not None for layer in hand_layers)


def test_default_seat_layout_supports_one_to_four_riders():
    for count in range(1, MAX_RIDERS + 1):
        layout = default_mount_seat_layout(count)
        parsed = parse_mount_layout(layout, count)
        assert len(parsed["seats"]) == count


def test_mount_composes_multiple_independently_animated_riders_and_foreground_occluder():
    mount = Image.new("RGBA", (128, 96), (35, 75, 40, 255))
    mount_frames = [mount.copy() for _ in range(4)]
    riders = []
    for color in ((220, 40, 40, 255), (40, 70, 220, 255)):
        frames = []
        for _ in range(4):
            rider = Image.new("RGBA", (64, 96), (0, 0, 0, 0))
            ImageDraw.Draw(rider).ellipse((20, 5, 44, 29), fill=color)
            ImageDraw.Draw(rider).rectangle((17, 27, 47, 72), fill=color)
            frames.append(rider)
        riders.append(frames)
    foreground = Image.new("RGBA", (128, 96), (0, 0, 0, 0))
    ImageDraw.Draw(foreground).rectangle((0, 70, 127, 95), fill=(250, 220, 10, 255))
    layout = default_mount_seat_layout(2)
    combined, rider_layers = compose_mount_riders(
        mount_frames, riders, layout, rider_names=["driver", "passenger"],
        mount_foreground_frames=[foreground.copy() for _ in range(4)],
    )
    assert len(combined) == 4
    assert set(rider_layers) == {"driver", "passenger"}
    assert len(rider_layers["driver"]) == 4 and len(rider_layers["passenger"]) == 4
    assert combined[0].getpixel((5, 90))[:3] == (250, 220, 10)  # foreground occluder is topmost


def test_mount_seat_layout_validation_rejects_missing_and_invalid_seats():
    with pytest.raises(ValueError, match="seats"):
        parse_mount_layout({"version": 1}, 1)
    with pytest.raises(ValueError, match="but 2 rider images"):
        parse_mount_layout(default_mount_seat_layout(1), 2)
    layout = default_mount_seat_layout(1)
    layout["seats"][0]["scale"] = 8
    with pytest.raises(ValueError, match="scale"):
        parse_mount_layout(layout, 1)


def test_mount_rider_transform_aligns_custom_anchor_to_seat():
    rider = Image.new("RGBA", (100, 200), (0, 0, 0, 0))
    ImageDraw.Draw(rider).point((50, 112), fill=(255, 255, 255, 255))
    seat = {"x": .5, "y": .4, "rider_anchor": [.5, .56], "scale": .5, "rotation": 0, "z_order": 1}
    transformed = transform_rider_to_seat(rider, (100, 100), seat)
    # Center anchor maps to target x=50, y=40.
    assert transformed.getpixel((50, 40))[3] > 0
