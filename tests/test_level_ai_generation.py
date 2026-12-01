import json
from pathlib import Path

import numpy as np
from PIL import Image

from sonar2d_generator.autotile import build_autotile_atlas, make_periodic_texture, minimal_3x3_patterns
from sonar2d_generator.level_art import analyze_biome_reference, build_room_art_prompt, room_seed
from sonar2d_generator.level_forge import build_level_forge_export, parse_level_spec, _resolve_world_positions


def reference(color=(25, 55, 90, 255), size=(320, 180)):
    return Image.new("RGBA", size, color)


def test_sixty_four_rooms_can_reuse_a_single_reference():
    spec = parse_level_spec("", 64, reference_count=1)
    positions, errors = _resolve_world_positions(spec)
    assert len(spec["rooms"]) == 64
    assert len(spec["connections"]) == 63
    assert not errors
    assert {r["ref_index"] for r in spec["rooms"]} == {0}
    assert len(set(positions.values())) == 64
    assert max(x for x, _ in positions.values()) < 8


def test_rejects_more_than_sixty_four_rooms():
    try:
        parse_level_spec("", 65, reference_count=1)
    except ValueError as exc:
        assert "1–64" in str(exc)
    else:
        raise AssertionError("Expected a room-cap validation error")


def test_47_variant_autotile_patterns():
    patterns = minimal_3x3_patterns()
    assert len(patterns) == 47
    assert len({p["godot_bitmask"] for p in patterns}) == 47
    assert all("center" in p["bindings"] for p in patterns)


def test_periodic_texture_has_exact_opposite_edges():
    rng = np.random.default_rng(42)
    src = Image.fromarray(rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8), "RGB")
    result = np.asarray(make_periodic_texture(src, 32))
    assert np.array_equal(result[:, 0, :], result[:, -1, :])
    assert np.array_equal(result[0, :, :], result[-1, :, :])


def test_autotile_atlas_has_manifest_and_47_regions(tmp_path):
    bg = reference().convert("RGB")
    mask = Image.new("L", bg.size, 255)
    atlas = tmp_path / "atlas.png"
    meta = build_autotile_atlas(bg, mask, 16, atlas)
    assert atlas.exists()
    assert meta["variant_count"] == 47
    assert meta["columns"] == 8 and meta["rows"] == 6
    assert Image.open(atlas).size == (128, 96)


def test_biome_profile_and_room_prompt_are_stable():
    refs = [reference((20, 70, 140, 255)), reference((24, 82, 150, 255))]
    profile = analyze_biome_reference(refs, "rainy blue bamboo forest")
    prompt = build_room_art_prompt(profile, {"id": "upper_grove", "name": "Upper Grove"}, 2)
    assert "rainy blue bamboo forest" in profile["shared_style_prompt"]
    assert "Upper Grove" in prompt
    assert room_seed(99, "upper_grove") == room_seed(99, "upper_grove")
    assert room_seed(99, "upper_grove") != room_seed(99, "lower_cave")


def test_ai_environment_generation_is_injected_and_exported(tmp_path):
    calls = []

    def fake_art(reference_image, prompt, **kwargs):
        calls.append((prompt, kwargs))
        return Image.new("RGB", reference_image.size, (80, 120, 170))

    result = build_level_forge_export(
        [reference()], target_room_count=2, generate_environment_art=True,
        art_generator=fake_art, room_width=320, room_height=180, tile_size=16,
        build_autotiles=False, output_root=tmp_path,
    )
    assert len(calls) == 2
    assert all("new distinct room" in call[0] for call in calls)
    assert result["validation"]["rooms"][0]["environment_art_source"] == "stable_diffusion_img2img"
    output = Image.open(Path(result["job_dir"]) / "rooms/room_01/background.png").convert("RGB")
    assert output.getpixel((100, 80)) == (80, 120, 170)


def test_semantic_platform_detector_creates_editable_candidate(tmp_path):
    def fake_detector(image, confidence_threshold=0.24):
        mask = Image.new("L", image.size, 0)
        arr = np.asarray(mask).copy()
        arr[140:175, 20:300] = 255
        return Image.fromarray(arr), {"model": "fake-semantic", "candidate_pixel_share": 0.3}

    result = build_level_forge_export(
        [reference()], target_room_count=2, auto_semantic_platforms=True,
        semantic_detector=fake_detector, room_width=320, room_height=180,
        tile_size=16, build_autotiles=False, output_root=tmp_path,
    )
    first = result["validation"]["rooms"][0]
    second = result["validation"]["rooms"][1]
    assert first["terrain_source"] == "dpt_semantic_candidate"
    assert second["terrain_source"] == "dpt_semantic_candidate"
    assert first["semantic_report"]["model"] == "fake-semantic"
    assert any("candidate mask" in warning for warning in result["validation"]["warnings"])


def test_full_level_export_contains_gameplay_and_autotile_builder(tmp_path):
    graph = {
        "layout_name": "Test Metroidvania",
        "rooms": [
            {"id": "start", "checkpoint": True,
             "ability_pickups": [{"ability": "dash", "position": [0.7, 0.7]}],
             "enemies": [{"type": "patrol", "position": [0.65, 0.7]}]},
            {"id": "cave"},
        ],
        "connections": [{"from": "start", "to": "cave", "direction": "right"}],
    }
    result = build_level_forge_export(
        [reference()], target_room_count=2, room_graph_json=json.dumps(graph),
        room_width=320, room_height=180, tile_size=16, output_root=tmp_path,
    )
    root = Path(result["job_dir"])
    assert (root / "scripts/DemoPlayer.gd").exists()
    assert (root / "scripts/World.gd").exists()
    assert (root / "scripts/HazardArea.gd").exists()
    assert (root / "scripts/BuildAutotiles.gd").exists()
    assert (root / "BasicEnemy.tscn").exists()
    assert (root / "rooms/start/terrain_autotile_atlas.png").exists()
    assert (root / "rooms/start/terrain_autotile_manifest.json").exists()
    start_scene = (root / "rooms/start/Room.tscn").read_text()
    assert 'instance=ExtResource( 5 )' in start_scene
    assert 'ability_name = "dash"' in start_scene
    assert 'patrol_range = ' in start_scene
    assert "BuildAutotiles.gd" in (root / "README_IMPORT.txt").read_text()


def test_sixty_four_room_godot_export_with_one_image(tmp_path):
    result = build_level_forge_export(
        [reference()], target_room_count=64, room_width=320, room_height=180,
        tile_size=16, build_autotiles=True, output_root=tmp_path,
    )
    assert result["room_count"] == 64
    assert result["validation"]["valid"]
    assert len(result["validation"]["rooms"]) == 64
    assert len(result["validation"]["checks"]) > 0
    root = Path(result["job_dir"])
    assert len(list((root / "rooms").glob("*/Room.tscn"))) == 64
    assert len(list((root / "rooms").glob("*/terrain_autotile_atlas.png"))) == 64
    level_graph = json.loads((root / "LevelGraph.json").read_text())
    assert len(level_graph["connections"]) == 63


def test_room_graph_can_define_checkpoints_and_ability_pickups():
    spec = {
        "rooms": [{"id": "one", "checkpoint": True,
                   "ability_pickups": [{"ability": "wall_jump", "position": [0.3, 0.6]}]}],
        "connections": [],
    }
    parsed = parse_level_spec(json.dumps(spec), 1, reference_count=1)
    assert parsed["rooms"][0]["checkpoint"] is True
    assert parsed["rooms"][0]["ability_pickups"][0]["ability"] == "wall_jump"


def test_painted_mask_only_applies_to_first_room_when_reference_reused(tmp_path):
    from PIL import ImageDraw
    base = Image.new("RGBA", (320, 180), (40, 50, 60, 255))
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rectangle((0, 150, 319, 179), fill=(255, 0, 255, 255))
    comp = base.copy(); comp.alpha_composite(layer)
    editor = {"background": base, "layers": [layer], "composite": comp}
    result = build_level_forge_export(
        [base], terrain_mask_editor=editor, target_room_count=2,
        room_width=320, room_height=180, tile_size=16,
        build_autotiles=False, output_root=tmp_path,
    )
    reports = result["validation"]["rooms"]
    assert reports[0]["terrain_source"] == "painted_mask_editor"
    assert reports[1]["terrain_source"] == "normalized_room_graph_polygons"


def test_gameplay_framework_can_omit_demo_player(tmp_path):
    result = build_level_forge_export(
        [reference()], target_room_count=1, room_width=320, room_height=180,
        tile_size=16, include_gameplay_logic=False, build_autotiles=False,
        output_root=tmp_path,
    )
    root = Path(result["job_dir"])
    world = (root / "World.tscn").read_text()
    assert "DemoPlayer.tscn" not in world
    assert not (root / "DemoPlayer.tscn").exists()
    assert "World.gd" in world


def test_autotile_variants_share_identical_rgb_for_cross_tile_seams(tmp_path):
    bg = reference().convert("RGB")
    mask = Image.new("L", bg.size, 255)
    atlas_path = tmp_path / "atlas.png"
    base_path = tmp_path / "base.png"
    meta = build_autotile_atlas(bg, mask, 16, atlas_path, base_path)
    atlas = np.asarray(Image.open(atlas_path).convert("RGBA"))
    base = np.asarray(Image.open(base_path).convert("RGB"))
    for tile in meta["tiles"]:
        x = tile["atlas_x"] * 16
        y = tile["atlas_y"] * 16
        rgba = atlas[y:y + 16, x:x + 16, :]
        opaque = rgba[..., 3] > 0
        assert np.array_equal(rgba[..., :3][opaque], base[opaque]), f"RGB mismatch in opaque pixels of autotile variant {tile['index']}"


def test_connected_room_plan_uses_graph_direction_and_reverse_direction():
    from sonar2d_generator.level_art import connected_room_art_plan
    plan = connected_room_art_plan(
        ["start", "east", "north", "island"],
        [
            {"from": "start", "to": "east", "direction": "right"},
            {"from": "north", "to": "east", "direction": "down"},
        ],
    )
    by_id = {item["room_id"]: item for item in plan}
    assert by_id["start"]["parent_room"] is None
    assert by_id["east"]["parent_room"] == "start"
    assert by_id["east"]["direction"] == "right"
    assert by_id["north"]["parent_room"] == "east"
    assert by_id["north"]["direction"] == "up"
    assert by_id["island"]["parent_room"] is None


def test_connected_room_extension_outpaints_single_shared_canvas(monkeypatch):
    import sys
    from types import SimpleNamespace
    from sonar2d_generator.level_art import generate_connected_room_extension

    # A supplied fake pipeline must not require the optional PyTorch runtime.
    monkeypatch.setitem(sys.modules, "torch", None)

    class FakePipeline:
        def __init__(self):
            self.call = None
        def __call__(self, **kwargs):
            self.call = kwargs
            arr = np.asarray(kwargs["image"], dtype=np.uint8).copy()
            mask = np.asarray(kwargs["mask_image"], dtype=np.uint8) > 0
            arr[mask] = (120, 180, 210)
            return SimpleNamespace(images=[Image.fromarray(arr, "RGB")])

    pipe = FakePipeline()
    source = Image.new("RGB", (320, 180), (20, 40, 60))
    parent, child = generate_connected_room_extension(
        source, "continue the cave", "right", seed=4, steps=8,
        max_side=256, pipeline=pipe,
    )
    assert parent.size == source.size and child.size == source.size
    assert pipe.call is not None
    assert pipe.call["generator"] is None
    assert pipe.call["image"].size == pipe.call["mask_image"].size
    assert pipe.call["image"].size == (512, 288) or pipe.call["image"].size == (512, 144)
    assert np.asarray(child).mean() > 50
    assert "negative_prompt" in pipe.call


def test_connected_room_art_uses_reference_root_then_neighbor_outpainting(tmp_path):
    root_calls = []
    extension_calls = []

    def fake_root(reference_image, prompt, **kwargs):
        root_calls.append((prompt, kwargs))
        return Image.new("RGB", reference_image.size, (80, 100, 120))

    def fake_extension(parent_image, prompt, direction, **kwargs):
        extension_calls.append((parent_image.copy(), prompt, direction, kwargs))
        parent = Image.new("RGB", parent_image.size, (90, 110, 130))
        child = Image.new("RGB", parent_image.size, (100 + len(extension_calls), 130, 150))
        return parent, child

    graph = {
        "rooms": [{"id": "start"}, {"id": "east"}, {"id": "upper"}],
        "connections": [
            {"from": "start", "to": "east", "direction": "right"},
            {"from": "east", "to": "upper", "direction": "up"},
        ],
    }
    result = build_level_forge_export(
        [reference()], room_graph_json=json.dumps(graph), target_room_count=3,
        generate_environment_art=True, art_strategy="Connected AI room extension",
        art_generator=fake_root, outpaint_generator=fake_extension,
        room_width=320, room_height=180, tile_size=16,
        build_autotiles=False, output_root=tmp_path,
    )
    assert len(root_calls) == 1
    assert len(extension_calls) == 2
    reports = {r["room_id"]: r for r in result["validation"]["rooms"]}
    assert reports["start"]["environment_art_source"] == "stable_diffusion_img2img_root"
    assert reports["east"]["environment_art_source"] == "stable_diffusion_inpaint_connected_extension"
    assert reports["east"]["environment_art_parent_room"] == "start"
    assert reports["east"]["environment_art_link_direction"] == "right"
    assert reports["upper"]["environment_art_parent_room"] == "east"
    assert reports["upper"]["environment_art_link_direction"] == "up"
    manifest = json.loads((Path(result["job_dir"]) / "level_manifest.json").read_text())
    assert manifest["environment_art_strategy"] == "Connected AI room extension"


def test_default_layout_has_curated_room_types_and_gameplay_seeds():
    spec = parse_level_spec("", 8, reference_count=1)
    rooms = spec["rooms"]
    assert len({room["name"] for room in rooms}) >= 6
    assert all(room.get("environment_prompt") for room in rooms)
    assert rooms[0]["checkpoint"] is True
    assert any(room["hazard_polygons"] for room in rooms)
    assert any(room["enemies"] for room in rooms)
    assert sum(len(room["ability_pickups"]) for room in rooms) >= 1
    assert any(len(room["terrain_polygons"]) > 1 for room in rooms)


def test_connected_extension_mask_has_feathered_parent_overlap():
    from sonar2d_generator.level_art import _make_extension_canvas

    source = Image.new("RGB", (320, 180), (30, 50, 70))
    canvas, mask, parent_box, child_box = _make_extension_canvas(source, "right", 256)
    mask_arr = np.asarray(mask)
    width = canvas.width // 2
    seam = mask_arr[canvas.height // 2, width - 32:width]
    assert seam[0] == 0 and seam[-1] > 240
    assert np.all(np.diff(seam.astype(np.int16)) >= 0)
    assert np.all(mask_arr[:, width:] == 255)
    assert np.all(mask_arr[:, :width - 32] == 0)
    assert parent_box == (0, 0, width, canvas.height)
    assert child_box == (width, 0, canvas.width, canvas.height)


def test_connected_extension_mask_feathers_all_four_directions():
    from sonar2d_generator.level_art import _make_extension_canvas

    source = Image.new("RGB", (320, 180), (30, 50, 70))
    for direction in ("left", "right", "up", "down"):
        canvas, mask, parent_box, child_box = _make_extension_canvas(source, direction, 256)
        mask_arr = np.asarray(mask)
        assert canvas.size == mask.size
        assert mask_arr.min() == 0 and mask_arr.max() == 255
        assert parent_box[2] - parent_box[0] > 0 and parent_box[3] - parent_box[1] > 0
        assert child_box[2] - child_box[0] > 0 and child_box[3] - child_box[1] > 0
