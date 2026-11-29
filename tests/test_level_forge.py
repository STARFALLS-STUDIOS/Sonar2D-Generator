import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from sonar2d_generator.level_forge import (
    build_level_forge_export,
    parse_level_spec,
    _resolve_world_positions,
)


def _ref(color, size=(320, 180)):
    return Image.new("RGBA", size, color)


def _painted_editor(size=(320, 180), box=(0, 145, 319, 179)):
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    from PIL import ImageDraw
    ImageDraw.Draw(layer).rectangle(box, fill=(255, 0, 255, 255))
    bg = Image.new("RGBA", size, (20, 20, 20, 255))
    comp = bg.copy()
    comp.alpha_composite(layer)
    return {"background": bg, "layers": [layer], "composite": comp}


def test_default_spec_builds_chain():
    spec = parse_level_spec("", 3)
    positions, errors = _resolve_world_positions(spec)
    assert not errors
    assert positions == {"room_01": (0, 0), "room_02": (1, 0), "room_03": (2, 0)}


def test_room_spec_rejects_unknown_connection():
    spec = {
        "rooms": [{"id": "a"}],
        "connections": [{"from": "a", "to": "ghost", "direction": "right"}],
    }
    with pytest.raises(ValueError, match="unknown room"):
        parse_level_spec(json.dumps(spec), 1)


def test_room_spec_rejects_invalid_polygon():
    spec = {"rooms": [{"id": "a", "terrain_polygons": [[[0, 0], [1, 1]]]}], "connections": []}
    with pytest.raises(ValueError, match="at least three"):
        parse_level_spec(json.dumps(spec), 1)


def test_build_one_room_export(tmp_path):
    result = build_level_forge_export(
        [_ref((20, 40, 80, 255))], terrain_mask_editor=_painted_editor(),
        room_width=320, room_height=180, tile_size=16, output_root=tmp_path,
    )
    assert Path(result["archive"]).exists()
    assert Path(result["preview"]).exists()
    assert result["room_count"] == 1
    assert result["validation"]["valid"]
    assert result["validation"]["rooms"][0]["terrain_collision_polygon_count"] >= 1
    import zipfile
    with zipfile.ZipFile(result["archive"]) as zf:
        names = set(zf.namelist())
        assert "World.tscn" in names
        assert "rooms/room_01/Room.tscn" in names
        assert "rooms/room_01/tileset_reference_palette.png" in names
        assert "docs/GODOT3_IMPORT.md" in names


def test_build_two_connected_rooms(tmp_path):
    result = build_level_forge_export(
        [_ref((30, 50, 80, 255)), _ref((70, 50, 30, 255))],
        room_width=320, room_height=180, tile_size=16, output_root=tmp_path,
    )
    assert result["validation"]["valid"]
    assert result["room_count"] == 2
    world = (Path(result["job_dir"]) / "World.tscn").read_text()
    assert "position = Vector2( 320, 0 )" in world
    assert "Exit_right_room_02" in (Path(result["job_dir"]) / "rooms/room_01/Room.tscn").read_text()


def test_hazard_mask_creates_area_polygon(tmp_path):
    hazard = _painted_editor(box=(20, 130, 70, 170))
    result = build_level_forge_export(
        [_ref((80, 80, 80, 255))], hazard_mask_editor=hazard,
        room_width=320, room_height=180, tile_size=16, output_root=tmp_path,
    )
    room_scene = (Path(result["job_dir"]) / "rooms/room_01/Room.tscn").read_text()
    assert '[node name="Hazards" type="Area2D" parent="."]' in room_scene
    assert "Hazard_01" in room_scene


def test_room_graph_detects_disconnected_rooms(tmp_path):
    spec = {
        "rooms": [
            {"id": "a", "world": [0, 0]},
            {"id": "b", "world": [2, 0]},
        ],
        "connections": [],
    }
    result = build_level_forge_export(
        [_ref((1, 2, 3, 255)), _ref((4, 5, 6, 255))],
        room_graph_json=json.dumps(spec), room_width=320, room_height=180,
        tile_size=16, output_root=tmp_path,
    )
    assert not result["validation"]["valid"]
    assert any("disconnected" in error for error in result["validation"]["graph_errors"])


def test_spawn_inside_solid_is_moved(tmp_path):
    spec = {"rooms": [{"id": "a", "spawn": [0.2, 0.95]}], "connections": []}
    result = build_level_forge_export(
        [_ref((1, 2, 3, 255))], room_graph_json=json.dumps(spec),
        room_width=320, room_height=180, tile_size=16, output_root=tmp_path,
    )
    report = result["validation"]["rooms"][0]
    assert report["spawn_adjusted_out_of_solid"] is True
    assert report["spawn"][1] < 0.95


def test_scene_collision_polygons_are_exported(tmp_path):
    result = build_level_forge_export(
        [_ref((20, 40, 80, 255))], terrain_mask_editor=_painted_editor(),
        room_width=320, room_height=180, tile_size=16, output_root=tmp_path,
    )
    scene = (Path(result["job_dir"]) / "rooms/room_01/Room.tscn").read_text()
    assert "StaticBody2D" in scene
    assert "CollisionPolygon2D" in scene
    assert "PoolVector2Array" in scene


def test_explicit_room_position_must_match_connection():
    spec = {
        "rooms": [
            {"id": "a", "world": [0, 0]},
            {"id": "b", "world": [3, 0]},
        ],
        "connections": [{"from": "a", "to": "b", "direction": "right"}],
    }
    parsed = parse_level_spec(json.dumps(spec), 2)
    positions, errors = _resolve_world_positions(parsed)
    assert positions["b"] == (3, 0)
    assert any("declares world" in error for error in errors)


def test_world_scene_instances_demo_player_at_spawn(tmp_path):
    result = build_level_forge_export(
        [_ref((20, 40, 80, 255))], room_width=320, room_height=180,
        tile_size=16, output_root=tmp_path,
    )
    root = Path(result["job_dir"])
    world = (root / "World.tscn").read_text()
    assert 'DemoPlayer.tscn' in world
    assert '[node name="DemoPlayer" parent="." instance=ExtResource( 2 )]' in world
    assert 'res://scripts/DemoPlayer.gd' in (root / 'DemoPlayer.tscn').read_text()


def test_room_scene_declares_correct_resource_count_for_exit_shapes(tmp_path):
    result = build_level_forge_export(
        [_ref((20, 40, 80, 255)), _ref((80, 40, 20, 255))],
        room_width=320, room_height=180, tile_size=16, output_root=tmp_path,
    )
    scene = (Path(result["job_dir"]) / "rooms/room_01/Room.tscn").read_text()
    import re
    expected_steps = 1 + len(re.findall(r"\[ext_resource", scene)) + len(re.findall(r"\[sub_resource", scene))
    assert scene.startswith(f'[gd_scene load_steps={expected_steps} format=2]')
    assert scene.index('[ext_resource') < scene.index('[sub_resource') < scene.index('[node')
    assert 'LightOccluder2D' in scene


def test_sam2_mask_payload_creates_magenta_editor_layer():
    from sonar2d_generator.level_segmentation import mask_editor_payload
    image = _ref((20, 40, 80, 255))
    mask = np.zeros((180, 320), dtype=bool)
    mask[120:160, 40:100] = True
    editor = mask_editor_payload(image, [mask], 0)
    assert editor["background"].size == image.size
    assert editor["layers"][0].getchannel("A").getbbox() == (40, 120, 100, 160)
    assert editor["layers"][0].getpixel((50, 130))[:3] == (255, 0, 255)


def test_sam2_mask_payload_rejects_bad_index():
    from sonar2d_generator.level_segmentation import mask_editor_payload
    image = _ref((20, 40, 80, 255))
    with pytest.raises(ValueError, match="between 0 and 0"):
        mask_editor_payload(image, [np.zeros((180, 320), dtype=bool)], 2)
