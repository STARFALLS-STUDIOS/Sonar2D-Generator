import json
from pathlib import Path
import re
import zipfile

from PIL import Image

from sonar2d_generator.level_forge import build_level_forge_export


def _reference(color=(30, 55, 75, 255)):
    return Image.new("RGBA", (320, 180), color)


def _build(tmp_path, target):
    return build_level_forge_export(
        [_reference()], room_width=320, room_height=180, tile_size=16,
        output_root=tmp_path, target_engine=target, build_autotiles=True,
        include_gameplay_logic=True,
    )


def test_godot4_43_export_uses_modern_scene_and_project_api(tmp_path):
    result = _build(tmp_path, "Godot 4.x (4.3+)")
    root = Path(result["job_dir"])
    project = (root / "project.godot").read_text()
    player = (root / "scripts/DemoPlayer.gd").read_text()
    room = (root / "rooms/room_01/Room.tscn").read_text()
    builder = (root / "scripts/BuildAutotiles.gd").read_text()

    assert "config_version=5" in project
    assert 'features=PackedStringArray("4.3"' in project
    assert "extends CharacterBody2D" in player
    assert "@export var move_speed" in player
    assert "move_and_slide()" in player
    assert "await get_tree().create_timer" in (root / "scripts/World.gd").read_text()
    assert 'type="Sprite2D"' in room
    assert 'type="Marker2D"' in room
    assert "PackedVector2Array(" in room
    assert "TileMapLayer.new()" in builder
    assert "set_cells_terrain_connect(cells, 0, 0)" in builder
    assert json.loads((root / "level_manifest.json").read_text())["tilemap_api"] == "TileMapLayer"
    assert (root / "docs/GODOT4_IMPORT.md").exists()
    manifest = json.loads((root / "level_manifest.json").read_text())
    assert manifest["target"] == "Godot 4.x (4.3+)"
    assert manifest["tilemap_api"] == "TileMapLayer"


def test_godot4_02_export_uses_legacy_tilemap_api(tmp_path):
    result = _build(tmp_path, "Godot 4.x (4.0–4.2)")
    root = Path(result["job_dir"])
    project = (root / "project.godot").read_text()
    builder = (root / "scripts/BuildAutotiles.gd").read_text()
    assert 'features=PackedStringArray("4.0"' in project
    assert "var tile_map := TileMap.new()" in builder
    assert "tile_map.set_cells_terrain_connect(0, cells, 0, 0)" in builder
    assert "TileMapLayer.new()" not in builder
    assert json.loads((root / "level_manifest.json").read_text())["tilemap_api"] == "TileMap"


def test_godot3_export_remains_unchanged_by_default(tmp_path):
    result = build_level_forge_export(
        [_reference()], room_width=320, room_height=180, tile_size=16,
        output_root=tmp_path,
    )
    root = Path(result["job_dir"])
    project = (root / "project.godot").read_text()
    room = (root / "rooms/room_01/Room.tscn").read_text()
    player = (root / "scripts/DemoPlayer.gd").read_text()
    assert "config_version=4" in project
    assert 'type="Sprite"' in room
    assert 'type="Position2D"' in room
    assert "extends KinematicBody2D" in player
    assert json.loads((root / "level_manifest.json").read_text())["target"] == "Godot 3.x (3.5/3.6)"
    assert (root / "docs/GODOT3_IMPORT.md").exists()


def test_godot4_project_archive_contains_scripts_and_docs(tmp_path):
    result = _build(tmp_path, "Godot 4.x (4.3+)")
    with zipfile.ZipFile(result["archive"]) as archive:
        names = set(archive.namelist())
    assert "project.godot" in names
    assert "scripts/DemoPlayer.gd" in names
    assert "scripts/BuildAutotiles.gd" in names
    assert "docs/GODOT4_IMPORT.md" in names
    assert "rooms/room_01/Room.tscn" in names
