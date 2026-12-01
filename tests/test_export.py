from pathlib import Path
from PIL import Image

from sonar2d_generator.export import sample_frames, make_sprite_sheet, package_sprite_outputs
from sonar2d_generator.prompts import build_prompt


def test_sample_frames_order_and_count():
    frames = [Image.new("RGB", (20, 30), (i, 0, 0)) for i in range(16)]
    selected = sample_frames(frames, 8)
    assert len(selected) == 8
    assert selected[0].getpixel((0, 0))[0] == 0
    assert selected[-1].getpixel((0, 0))[0] == 15


def test_sheet_transparency_and_grid():
    frames = [Image.new("RGBA", (10, 20), (255, 0, 0, 128)) for _ in range(5)]
    sheet = make_sprite_sheet(frames, columns=2, cell_width=16, cell_height=24)
    assert sheet.size == (32, 72)
    assert sheet.mode == "RGBA"
    assert sheet.getpixel((8, 12))[3] > 0


def test_package_outputs(tmp_path: Path):
    frames = [Image.new("RGBA", (32, 48), (i * 10, 20, 30, 255)) for i in range(8)]
    normals = [Image.new("RGBA", (32, 48), (128, 128, 255, 255)) for _ in frames]
    result = package_sprite_outputs(
        frames,
        tmp_path,
        output_frame_count=8,
        columns=4,
        cell_width=32,
        cell_height=48,
        normal_frames=normals,
        normal_map_convention="DirectX",
    )
    assert result["color_sheet"].exists()
    assert result["normal_sheet"].name == "sprite_sheet_normals_directx.png"
    assert result["normal_sheet"].exists()
    assert result["gif"].exists()
    assert result["mp4"].exists()
    assert result["zip"].exists()


def test_prompt_contains_motion_and_sprite_constraints():
    prompt = build_prompt("Running")
    assert "running cycle" in prompt
    assert "fixed camera" in prompt
    assert build_prompt("Idle", "the character waves") .startswith("the character waves")


def test_package_outputs_with_handheld_accessory_layers(tmp_path: Path):
    frames = [Image.new("RGBA", (24, 32), (20, 40, 80, 255)) for _ in range(4)]
    accessory = [Image.new("RGBA", (24, 32), (0, 0, 0, 0)) for _ in frames]
    for image in accessory:
        image.putpixel((12, 8), (220, 180, 40, 255))
    result = package_sprite_outputs(
        frames, tmp_path, output_frame_count=4, columns=2, cell_width=24, cell_height=32,
        accessory_frames=accessory, accessory_metadata={"handling": "Right hand", "scale": 1.0},
    )
    assert result["accessory_sheet"].exists()
    assert (tmp_path / "prop_attachment.json").exists()
    assert (tmp_path / "frames" / "accessory" / "prop_000.png").exists()
    import zipfile
    with zipfile.ZipFile(result["zip"]) as archive:
        assert "sprite_sheet_accessory.png" in archive.namelist()
        assert "prop_attachment.json" in archive.namelist()


def test_package_outputs_foreground_hand_and_multirider_layers(tmp_path: Path):
    frames = [Image.new("RGBA", (24, 32), (10, 30, 50, 255)) for _ in range(4)]
    hand = [Image.new("RGBA", (24, 32), (0, 0, 0, 0)) for _ in frames]
    mount = [Image.new("RGBA", (24, 32), (20, 80, 40, 255)) for _ in frames]
    rider = [Image.new("RGBA", (24, 32), (0, 0, 0, 0)) for _ in frames]
    for layer in hand + rider:
        layer.putpixel((12, 8), (220, 180, 40, 255))
    result = package_sprite_outputs(
        frames, tmp_path, output_frame_count=4, columns=2, cell_width=24, cell_height=32,
        hand_foreground_frames=hand, mount_base_frames=mount,
        rider_layer_frames={"rider_one": rider},
    )
    assert result["hand_foreground_sheet"].exists()
    assert result["mount_base_sheet"].exists()
    assert result["rider_layer_sheets"]["rider_one"].exists()
    import zipfile
    with zipfile.ZipFile(result["zip"]) as archive:
        names = archive.namelist()
    assert "sprite_sheet_hand_foreground.png" in names
    assert "sprite_sheet_mount_base.png" in names
    assert "sprite_sheet_rider_one.png" in names

def test_cpu_normal_map_provenance_is_not_mislabeled_as_marigold(tmp_path: Path):
    frames = [Image.new("RGBA", (24, 32), (20, 40, 60, 255)) for _ in range(2)]
    normals = [Image.new("RGBA", (24, 32), (128, 128, 255, 255)) for _ in frames]
    import json
    package_sprite_outputs(
        frames, tmp_path, output_frame_count=2, columns=2, cell_width=24, cell_height=32,
        normal_frames=normals, metadata={"normal_generation_method": "CPU height-gradient fallback"},
    )
    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["normal_map_space"].startswith("Approximate CPU height-gradient normals")
    assert "Marigold" not in metadata["normal_map_space"]

