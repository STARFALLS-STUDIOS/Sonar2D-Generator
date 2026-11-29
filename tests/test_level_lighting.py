import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from sonar2d_generator.level_forge import build_level_forge_export, parse_level_spec
from sonar2d_generator.lighting import make_radial_torch_texture
from sonar2d_generator.normals import apply_selective_normal_mask, height_gradient_normal_map


def ref_image(size=(320, 180)):
    y, x = np.mgrid[0:size[1], 0:size[0]]
    arr = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    arr[..., 0] = (x * 180 / max(1, size[0] - 1)).astype(np.uint8)
    arr[..., 1] = (y * 140 / max(1, size[1] - 1)).astype(np.uint8)
    arr[..., 2] = 90
    arr[..., 3] = 255
    return Image.fromarray(arr, "RGBA")


def selected_floor_polygon():
    return [[[0.0, 0.80], [1.0, 0.80], [1.0, 1.0], [0.0, 1.0]]]


def test_selective_normal_mask_flattens_unselected_pixels():
    image = ref_image()
    generated = height_gradient_normal_map(image, strength=3.0)
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rectangle((40, 40, 150, 120), fill=255)
    result = np.asarray(apply_selective_normal_mask(generated, mask))
    assert tuple(result[10, 10, :3]) == (128, 128, 255)
    assert tuple(result[80, 80, :3]) != (128, 128, 255)


def test_torch_texture_has_soft_radial_alpha():
    texture = np.asarray(make_radial_torch_texture(128))
    assert texture.shape == (128, 128, 4)
    assert texture[64, 64, 3] > texture[64, 6, 3]
    assert texture[0, 0, 3] == 0


def test_room_graph_normal_and_occluder_fields_parse():
    spec = {
        "rooms": [{
            "id": "cave", "dark_room": True,
            "ambient_color": [0.02, 0.03, 0.05],
            "normal_map_polygons": selected_floor_polygon(),
            "light_occluder_polygons": [[[0.1, 0.2], [0.9, 0.2], [0.9, 0.3], [0.1, 0.3]]],
        }],
        "connections": [],
    }
    parsed = parse_level_spec(json.dumps(spec), 1)
    room = parsed["rooms"][0]
    assert room["dark_room"] is True
    assert room["ambient_color"] == (0.02, 0.03, 0.05, 1.0)
    assert room["normal_map_polygons"]
    assert room["light_occluder_polygons"]


@pytest.mark.parametrize("engine,light_type,scene_format", [
    ("Godot 3.x (3.5/3.6)", "Light2D", "format=2"),
    ("Godot 4.x (4.0–4.2)", "PointLight2D", "format=3"),
    ("Godot 4.x (4.3+)", "PointLight2D", "format=3"),
])
def test_dark_room_torch_and_canvas_texture_export(tmp_path, engine, light_type, scene_format):
    room_graph = {
        "rooms": [{
            "id": "dark_tunnel", "dark_room": True,
            "ambient_color": [0.025, 0.03, 0.055],
            "normal_map_polygons": selected_floor_polygon(),
            "light_occluder_polygons": [[[0.1, 0.2], [0.9, 0.2], [0.9, 0.3], [0.1, 0.3]]],
        }],
        "connections": [],
    }
    result = build_level_forge_export(
        [ref_image()], room_graph_json=json.dumps(room_graph),
        room_width=320, room_height=180, tile_size=16,
        target_engine=engine, generate_selective_normals=True,
        normal_map_method="Height-gradient (CPU)",
        enable_torch_light=True, enable_light_shadows=True,
        output_root=tmp_path,
    )
    root = Path(result["job_dir"])
    room_dir = root / "rooms" / "dark_tunnel"
    scene = (room_dir / "Room.tscn").read_text()
    world = (root / "World.tscn").read_text()
    torch_scene = (root / "TorchLight.tscn").read_text()
    assert (room_dir / "background_normal.png").exists()
    assert (room_dir / "normal_map_mask.png").exists()
    assert (room_dir / "terrain_autotile_normal_atlas.png").exists()
    if engine == "Godot 3.x (3.5/3.6)":
        assert "normal_map = ExtResource( 8 )" in scene
        assert "tile_set_normal_map(0, normal_atlas)" in (root / "scripts" / "BuildAutotiles.gd").read_text()
    else:
        assert "CanvasTexture" in scene
        assert "CanvasTexture.new()" in (root / "scripts" / "BuildAutotiles.gd").read_text()
    assert "CanvasModulate" in world
    assert light_type in torch_scene
    player_script = (root / "scripts" / "DemoPlayer.gd").read_text()
    assert "toggle_torch" in player_script
    assert "torch.position.x = abs" in player_script
    assert scene_format in scene
    assert "LightOccluder2D" in scene
    declared_subresources = set(re.findall(r'\[sub_resource [^]]+ id=(\d+)\]', scene))
    referenced_subresources = set(re.findall(r'SubResource\( (\d+) \)', scene))
    assert referenced_subresources <= declared_subresources
    # Normalized explicit light-occluder coordinates must be converted into pixels.
    assert "32.00, 36.00" in scene or "32, 36" in scene


def test_normal_maps_are_omitted_when_user_does_not_select_them(tmp_path):
    room_graph = {"rooms": [{"id": "plain", "dark_room": True}], "connections": []}
    result = build_level_forge_export(
        [ref_image()], room_graph_json=json.dumps(room_graph),
        room_width=320, room_height=180, tile_size=16,
        generate_selective_normals=False, output_root=tmp_path,
    )
    room_dir = Path(result["job_dir"]) / "rooms" / "plain"
    assert not (room_dir / "background_normal.png").exists()
    assert not (room_dir / "terrain_autotile_normal_atlas.png").exists()
    scene = (room_dir / "Room.tscn").read_text()
    assert "CanvasTexture" not in scene


def test_disabled_shadows_omit_occluder_nodes(tmp_path):
    result = build_level_forge_export(
        [ref_image()], room_width=320, room_height=180, tile_size=16,
        enable_light_shadows=False, output_root=tmp_path,
    )
    scene = (Path(result["job_dir"]) / "rooms" / "room_01" / "Room.tscn").read_text()
    assert "LightOccluder2D" not in scene


def test_explicit_occluders_are_scaled_from_normalized_coordinates(tmp_path):
    graph = {"rooms": [{
        "id": "wall", "light_occluder_polygons": [[[0.1, 0.2], [0.9, 0.2], [0.9, 0.3], [0.1, 0.3]]],
    }], "connections": []}
    result = build_level_forge_export(
        [ref_image()], room_graph_json=json.dumps(graph),
        room_width=320, room_height=180, tile_size=16,
        output_root=tmp_path,
    )
    scene = (Path(result["job_dir"]) / "rooms" / "wall" / "Room.tscn").read_text()
    assert "32.00, 36.00" in scene
    assert "288.00, 36.00" in scene
    exported = json.loads((Path(result["job_dir"]) / "rooms" / "wall" / "light_occluders.json").read_text())
    assert exported[0][0] == [32.0, 36.0]



def test_godot3_normal_green_channel_is_flipped_but_godot4_is_not(tmp_path):
    graph = {"rooms": [{"id": "normals", "normal_map_polygons": selected_floor_polygon()}], "connections": []}
    def fake_normal(image, steps=10):
        return Image.new("RGBA", image.size, (150, 200, 240, 255))
    outputs = {}
    for engine in ("Godot 3.x (3.5/3.6)", "Godot 4.x (4.3+)"):
        result = build_level_forge_export(
            [ref_image()], room_graph_json=json.dumps(graph), room_width=320, room_height=180,
            tile_size=16, target_engine=engine, generate_selective_normals=True,
            normal_estimator=fake_normal, output_root=tmp_path / engine.replace("/", "_").replace(" ", "_"),
        )
        normal = np.asarray(Image.open(Path(result["job_dir"]) / "rooms/normals/background_normal.png"))
        outputs[engine] = tuple(normal[150, 20, :3])
    legacy_green = int(outputs["Godot 3.x (3.5/3.6)"][1])
    modern_green = int(outputs["Godot 4.x (4.3+)"][1])
    # The exact value is renormalized after channel inversion; conventions must be complementary.
    assert abs(legacy_green + modern_green - 255) <= 1
