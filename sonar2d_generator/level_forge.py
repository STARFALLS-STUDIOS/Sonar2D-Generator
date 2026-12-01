"""Reference-assisted 2D room layout and Godot 3.x level export.

The module deliberately separates visual reference imagery from playable geometry.
A painted terrain mask (or editable normalized polygons) defines collision; the
reference image supplies the room's visual layer and a crop-based tile palette.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import json
import math
import re
import shutil
import tempfile
import uuid
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from sonar2d_generator.autotile import build_autotile_atlas
from sonar2d_generator.godot3_templates import write_runtime_templates as write_runtime_templates_v3
from sonar2d_generator.godot4_templates import (
    GODOT4_TARGETS, build_room_scene_text as build_room_scene_text_v4,
    build_world_scene_text as build_world_scene_text_v4,
    write_runtime_templates as write_runtime_templates_v4,
)
from sonar2d_generator.level_art import (
    analyze_biome_reference, build_room_art_prompt, connected_room_art_plan,
    generate_connected_room_extension, generate_environment_image, room_seed,
    unload_level_art_pipeline, ROOM_VARIATIONS,
)
from sonar2d_generator.level_semantics import semantic_platform_mask, unload_semantic_pipeline
from sonar2d_generator.lighting import make_radial_torch_texture, normalize_ambient_color
from sonar2d_generator.normals import (
    estimate_normal_map, apply_selective_normal_mask, height_gradient_normal_map,
    unload_normals_pipeline,
)

MAX_ROOMS = 64
MAX_CONNECTIONS = 256
DIRECTIONS = {
    "right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1),
}
DEFAULT_ROOM_W = 960
DEFAULT_ROOM_H = 540


@dataclass
class RoomBuild:
    room_id: str
    name: str
    world: tuple[int, int]
    background: Image.Image
    terrain_mask: Image.Image
    hazard_mask: Image.Image
    terrain_polygons: list[list[tuple[float, float]]]
    hazard_polygons: list[list[tuple[float, float]]]
    spawn: tuple[float, float]
    connections: list[dict[str, str]]
    enemies: list[dict[str, Any]]
    checkpoint: bool = False
    ability_pickups: list[dict[str, Any]] | None = None
    normal_mask: Image.Image | None = None
    normal_map: Image.Image | None = None
    dark_room: bool = False
    ambient_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    light_occluder_polygons: list[list[tuple[float, float]]] | None = None


def _safe_id(value: str, fallback: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value or "")).strip("_")
    return text[:48] or fallback


def _load_editor_layer(editor_value: Any, expected_size: tuple[int, int]) -> Image.Image | None:
    """Return a binary mask from transparent ImageEditor paint layers."""
    if editor_value is None:
        return None
    if isinstance(editor_value, Image.Image):
        arr = np.asarray(editor_value.convert("L"), dtype=np.uint8)
    elif isinstance(editor_value, dict):
        layers = editor_value.get("layers") or []
        masks = []
        for layer in layers:
            if layer is None:
                continue
            if isinstance(layer, Image.Image):
                layer_img = layer
            else:
                layer_img = Image.fromarray(np.asarray(layer))
            rgba = np.asarray(layer_img.convert("RGBA"), dtype=np.uint8)
            masks.append(rgba[..., 3])
        if masks:
            arr = np.maximum.reduce(masks)
        else:
            comp = editor_value.get("composite")
            base = editor_value.get("background")
            if comp is None or base is None:
                return None
            comp_arr = np.asarray((comp if isinstance(comp, Image.Image) else Image.fromarray(np.asarray(comp))).convert("RGB"), dtype=np.int16)
            base_arr = np.asarray((base if isinstance(base, Image.Image) else Image.fromarray(np.asarray(base))).convert("RGB"), dtype=np.int16)
            diff = np.max(np.abs(comp_arr - base_arr), axis=2)
            magenta = (comp_arr[..., 0] > comp_arr[..., 1] + 35) & (comp_arr[..., 2] > comp_arr[..., 1] + 35)
            arr = ((diff > 25) & magenta).astype(np.uint8) * 255
    else:
        raise ValueError("Unsupported mask editor value. Reopen the editor and paint the mask.")
    if arr.shape[:2] != (expected_size[1], expected_size[0]):
        mask = Image.fromarray(arr.astype(np.uint8), "L").resize(expected_size, Image.Resampling.NEAREST)
    else:
        mask = Image.fromarray(arr.astype(np.uint8), "L")
    binary = (np.asarray(mask, dtype=np.uint8) > 16).astype(np.uint8) * 255
    if np.count_nonzero(binary) < max(16, int(binary.size * 0.0005)):
        return None
    return Image.fromarray(binary, "L")


def _normalize_polygon(poly: Any, label: str) -> list[tuple[float, float]]:
    if not isinstance(poly, list) or len(poly) < 3:
        raise ValueError(f"{label} must contain at least three [x,y] points.")
    points: list[tuple[float, float]] = []
    for point in poly:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"{label} points must be [x,y] pairs.")
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y) and -0.25 <= x <= 1.25 and -0.25 <= y <= 1.25):
            raise ValueError(f"{label} coordinates must be finite and approximately within 0..1.")
        points.append((x, y))
    return points


def _default_spec(room_count: int, reference_count: int | None = None) -> dict[str, Any]:
    """Create a playable starter metroidvania graph with varied rooms and encounters."""
    reference_count = max(1, int(reference_count or room_count))
    columns = min(8, max(1, int(math.ceil(math.sqrt(room_count)))))
    # Keep a maximum of eight columns for manageable room-map previews.
    columns = min(8, max(columns, min(room_count, 4)))
    room_names = [
        "Entrance Hall", "Blue Bamboo Grove", "Crystal Passage", "Hazard Gallery",
        "Flooded Cavern", "Rootbound Hollow", "Broken Bridge", "Quiet Shrine",
        "Lava Shelf", "Ancient Machinery", "Windworn Cliffs", "Hidden Vault",
    ]
    floor = [[0.0, 0.84], [1.0, 0.84], [1.0, 1.0], [0.0, 1.0]]
    ledge_sets = [
        [],
        [[[0.18, 0.66], [0.43, 0.66], [0.43, 0.70], [0.18, 0.70]], [[0.62, 0.54], [0.84, 0.54], [0.84, 0.58], [0.62, 0.58]]],
        [[[0.12, 0.60], [0.34, 0.60], [0.34, 0.64], [0.12, 0.64]], [[0.52, 0.72], [0.76, 0.72], [0.76, 0.76], [0.52, 0.76]]],
        [[[0.08, 0.68], [0.30, 0.68], [0.30, 0.72], [0.08, 0.72]], [[0.68, 0.57], [0.90, 0.57], [0.90, 0.61], [0.68, 0.61]]],
        [[[0.20, 0.72], [0.45, 0.72], [0.45, 0.76], [0.20, 0.76]], [[0.60, 0.64], [0.82, 0.64], [0.82, 0.68], [0.60, 0.68]]],
        [[[0.10, 0.58], [0.35, 0.58], [0.35, 0.62], [0.10, 0.62]], [[0.52, 0.68], [0.80, 0.68], [0.80, 0.72], [0.52, 0.72]]],
    ]
    rooms = []
    for i in range(room_count):
        row, offset = divmod(i, columns)
        col = offset if row % 2 == 0 else columns - 1 - offset
        ledges = ledge_sets[i % len(ledge_sets)]
        terrain = [floor, *ledges]
        hazards = []
        if i > 1 and i % 4 == 3:
            hazards = [[[0.48, 0.80], [0.67, 0.80], [0.67, 0.84], [0.48, 0.84]]]
        enemies = []
        if i > 0 and i % 3 in (1, 2):
            enemies = [{"type": "patrol", "position": [0.70, 0.78], "patrol_range": 100 + (i % 3) * 24}]
        pickups = []
        if room_count >= 3 and i == max(1, room_count // 3):
            pickups.append({"ability": "dash", "position": [0.68, 0.50]})
        if room_count >= 5 and i == max(2, (room_count * 2) // 3):
            pickups.append({"ability": "double_jump", "position": [0.50, 0.45]})
        name = room_names[i % len(room_names)]
        rooms.append({
            "id": f"room_{i + 1:02d}", "name": name,
            "environment_prompt": ROOM_VARIATIONS[i % len(ROOM_VARIATIONS)],
            "ref_index": i % reference_count, "world": [col, row],
            "terrain_polygons": terrain,
            "hazard_polygons": hazards, "spawn": [0.12, 0.78], "enemies": enemies,
            "checkpoint": i == 0 or (i > 0 and i % 5 == 0),
            "ability_pickups": pickups,
        })
    connections = []
    for i in range(room_count - 1):
        row_a = i // columns
        row_b = (i + 1) // columns
        direction = "down" if row_a != row_b else ("right" if row_a % 2 == 0 else "left")
        connections.append({"from": f"room_{i + 1:02d}", "to": f"room_{i + 2:02d}", "direction": direction})
    return {"layout_name": "Generated Metroidvania Layout", "rooms": rooms, "connections": connections}


def parse_level_spec(
    text: str | None,
    room_count: int,
    reference_count: int | None = None,
    default_dark_rooms: bool = False,
) -> dict[str, Any]:
    """Validate a 1–64 room graph; rooms may reuse a smaller reference-image set."""
    reference_count = int(reference_count if reference_count is not None else room_count)
    if not 1 <= int(room_count) <= MAX_ROOMS:
        raise ValueError(f"A level can contain 1–{MAX_ROOMS} rooms.")
    if not 1 <= reference_count <= MAX_ROOMS:
        raise ValueError(f"Upload between 1 and {MAX_ROOMS} reference images.")
    if not text or not str(text).strip():
        spec = _default_spec(int(room_count), reference_count)
    else:
        try:
            spec = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Room graph JSON is invalid: {exc}") from exc
    if not isinstance(spec, dict) or not isinstance(spec.get("rooms"), list):
        raise ValueError("Room graph JSON must be an object with a 'rooms' array.")
    rooms = spec["rooms"]
    if len(rooms) != int(room_count):
        raise ValueError(f"Room graph has {len(rooms)} room entries but the requested level size is {room_count}.")
    if not 1 <= len(rooms) <= MAX_ROOMS:
        raise ValueError(f"A level must contain 1–{MAX_ROOMS} rooms.")
    seen: set[str] = set()
    for idx, room in enumerate(rooms):
        if not isinstance(room, dict):
            raise ValueError(f"rooms[{idx}] must be an object.")
        room_id = _safe_id(room.get("id", ""), f"room_{idx + 1:02d}")
        if room_id in seen:
            raise ValueError(f"Duplicate room id: {room_id}")
        seen.add(room_id)
        room["id"] = room_id
        room["name"] = str(room.get("name", f"Room {idx + 1}"))[:80]
        ref_index = int(room.get("ref_index", idx % reference_count))
        if ref_index < 0 or ref_index >= reference_count:
            raise ValueError(f"Room {room_id} ref_index must be between 0 and {reference_count - 1}.")
        room["ref_index"] = ref_index
        room["environment_prompt"] = str(room.get("environment_prompt", ""))[:500]
        world_explicit = "world" in room
        world = room.get("world", [idx, 0])
        if not isinstance(world, (list, tuple)) or len(world) != 2:
            raise ValueError(f"Room {room_id} world must be [grid_x, grid_y].")
        room["world"] = [int(world[0]), int(world[1])]
        room["_world_explicit"] = world_explicit
        terrain = room.get("terrain_polygons")
        if terrain is None:
            terrain = [[[0.0, 0.82], [1.0, 0.82], [1.0, 1.0], [0.0, 1.0]]]
        if not isinstance(terrain, list):
            raise ValueError(f"Room {room_id} terrain_polygons must be an array.")
        room["terrain_polygons"] = [_normalize_polygon(p, f"{room_id}.terrain_polygons") for p in terrain]
        hazards = room.get("hazard_polygons", [])
        if not isinstance(hazards, list):
            raise ValueError(f"Room {room_id} hazard_polygons must be an array.")
        room["hazard_polygons"] = [_normalize_polygon(p, f"{room_id}.hazard_polygons") for p in hazards]
        normal_regions = room.get("normal_map_polygons", [])
        if not isinstance(normal_regions, list):
            raise ValueError(f"Room {room_id} normal_map_polygons must be an array.")
        room["normal_map_polygons"] = [_normalize_polygon(p, f"{room_id}.normal_map_polygons") for p in normal_regions]
        occluders = room.get("light_occluder_polygons", [])
        if not isinstance(occluders, list):
            raise ValueError(f"Room {room_id} light_occluder_polygons must be an array.")
        room["light_occluder_polygons"] = [_normalize_polygon(p, f"{room_id}.light_occluder_polygons") for p in occluders]
        room["dark_room"] = bool(room.get("dark_room", default_dark_rooms))
        room["ambient_color"] = normalize_ambient_color(
            room.get("ambient_color"),
            dark_default=(0.045, 0.055, 0.085) if room["dark_room"] else (1.0, 1.0, 1.0),
        )
        spawn = room.get("spawn", [0.12, 0.72])
        if not isinstance(spawn, (list, tuple)) or len(spawn) != 2:
            raise ValueError(f"Room {room_id} spawn must be [x,y].")
        sx, sy = float(spawn[0]), float(spawn[1])
        if not (0 <= sx <= 1 and 0 <= sy <= 1):
            raise ValueError(f"Room {room_id} spawn coordinates must be normalized 0..1.")
        room["spawn"] = [sx, sy]
        enemies = room.get("enemies", [])
        if not isinstance(enemies, list) or len(enemies) > 32:
            raise ValueError(f"Room {room_id} enemies must be an array containing no more than 32 entries.")
        normalized_enemies = []
        for enemy_index, enemy in enumerate(enemies):
            if not isinstance(enemy, dict):
                raise ValueError(f"Room {room_id} enemies[{enemy_index}] must be an object.")
            pos = enemy.get("position", [0.7, 0.72])
            if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                raise ValueError(f"Room {room_id} enemies[{enemy_index}].position must be [x,y].")
            ex, ey = float(pos[0]), float(pos[1])
            if not (0 <= ex <= 1 and 0 <= ey <= 1):
                raise ValueError(f"Room {room_id} enemy positions must be normalized 0..1.")
            enemy_type = str(enemy.get("type", "patrol")).lower()
            if enemy_type not in {"patrol"}:
                raise ValueError("Current generated enemy type is 'patrol'. Add custom enemy scenes for other types.")
            normalized_enemies.append({"type": enemy_type, "position": [ex, ey], "patrol_range": max(24, min(400, float(enemy.get("patrol_range", 120))))})
        room["enemies"] = normalized_enemies
        room["checkpoint"] = bool(room.get("checkpoint", False))
        pickups = room.get("ability_pickups", [])
        if not isinstance(pickups, list) or len(pickups) > 8:
            raise ValueError(f"Room {room_id} ability_pickups must be an array of at most 8 entries.")
        normalized_pickups = []
        for pickup_index, pickup in enumerate(pickups):
            if not isinstance(pickup, dict):
                raise ValueError(f"Room {room_id} ability_pickups[{pickup_index}] must be an object.")
            pos = pickup.get("position", [0.5, 0.7])
            if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                raise ValueError(f"Room {room_id} ability pickup position must be [x,y].")
            px, py = float(pos[0]), float(pos[1])
            if not (0 <= px <= 1 and 0 <= py <= 1):
                raise ValueError(f"Room {room_id} ability pickup position must be normalized 0..1.")
            ability_name = str(pickup.get("ability", "dash")).lower()
            if ability_name not in {"dash", "double_jump", "wall_jump"}:
                raise ValueError("Ability pickups support dash, double_jump or wall_jump.")
            normalized_pickups.append({"ability": ability_name, "position": [px, py]})
        room["ability_pickups"] = normalized_pickups
    connections = spec.get("connections", [])
    if not isinstance(connections, list) or len(connections) > MAX_CONNECTIONS:
        raise ValueError(f"connections must be an array with no more than {MAX_CONNECTIONS} entries.")
    ids = {r["id"] for r in rooms}
    normalized_connections = []
    seen_edges = set()
    for idx, edge in enumerate(connections):
        if not isinstance(edge, dict):
            raise ValueError(f"connections[{idx}] must be an object.")
        src = _safe_id(edge.get("from", ""), "")
        dst = _safe_id(edge.get("to", ""), "")
        direction = str(edge.get("direction", "right")).lower()
        if src not in ids or dst not in ids or src == dst:
            raise ValueError(f"Connection {idx + 1} references an unknown room or itself.")
        if direction not in DIRECTIONS:
            raise ValueError(f"Connection direction must be one of {', '.join(DIRECTIONS)}.")
        edge_key = (src, dst, direction)
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)
        normalized_connections.append({"from": src, "to": dst, "direction": direction})
    spec["connections"] = normalized_connections
    spec["layout_name"] = str(spec.get("layout_name", "Soñar2D Generator Level"))[:100]
    return spec


def _mask_from_polygons(polygons: list[list[tuple[float, float]]], size: tuple[int, int]) -> Image.Image:
    width, height = size
    arr = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons:
        pts = np.asarray([[round(x * (width - 1)), round(y * (height - 1))] for x, y in polygon], dtype=np.int32)
        cv2.fillPoly(arr, [pts], 255)
    return Image.fromarray(arr, "L")


def _contours(mask: Image.Image, min_area: float = 12.0) -> list[list[tuple[float, float]]]:
    arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    contours, _ = cv2.findContours((arr > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result: list[list[tuple[float, float]]] = []
    height, width = arr.shape
    for contour in contours:
        area = abs(float(cv2.contourArea(contour)))
        if area < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, max(1.0, 0.0025 * perimeter), True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        result.append([(float(x), float(y)) for x, y in approx])
    result.sort(key=lambda p: abs(cv2.contourArea(np.asarray(p, dtype=np.float32))), reverse=True)
    return result


def _write_polygons(polygons: list[list[tuple[float, float]]], path: Path) -> list[list[list[float]]]:
    normalized = []
    for poly in polygons:
        normalized.append([[round(float(x), 2), round(float(y), 2)] for x, y in poly])
    path.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
    return normalized


def _serialize_pool_vector2(points: list[tuple[float, float]]) -> str:
    values = ", ".join(f"{x:.2f}, {y:.2f}" for x, y in points)
    return f"PoolVector2Array( {values} )"


def _flip_normal_green(normal_map: Image.Image) -> Image.Image:
    """Convert X+/Y+/Z+ normal data to Godot 3's X+/Y-/Z+ 2D convention."""
    array = np.asarray(normal_map.convert("RGBA"), dtype=np.uint8).copy()
    array[..., 1] = 255 - array[..., 1]
    return Image.fromarray(array, "RGBA")


def _scene_room_text(room: RoomBuild, room_dir: Path, width: int, height: int, *, enable_light_shadows: bool = True) -> str:
    """Serialize a Godot 3 room with Sprite.normal_map and light occluders."""
    bg_path = f"res://rooms/{room.room_id}/background.png"
    door_specs = []
    opposites = {"right": "left", "left": "right", "up": "down", "down": "up"}
    for edge in room.connections:
        direction = edge["direction"]
        if direction == "right": pos, ext = (width - 12, height / 2), (12, 48)
        elif direction == "left": pos, ext = (12, height / 2), (12, 48)
        elif direction == "up": pos, ext = (width / 2, 12), (48, 12)
        else: pos, ext = (width / 2, height - 12), (48, 12)
        door_specs.append((direction, edge["to"], opposites[direction], pos, ext))

    ext = [
        f'[ext_resource path="{bg_path}" type="Texture" id=1]',
        '[ext_resource path="res://scripts/RoomExit.gd" type="Script" id=2]',
        '[ext_resource path="res://scripts/HazardArea.gd" type="Script" id=3]',
        '[ext_resource path="res://BasicEnemy.tscn" type="PackedScene" id=4]',
        '[ext_resource path="res://Checkpoint.tscn" type="PackedScene" id=5]',
        '[ext_resource path="res://AbilityPickup.tscn" type="PackedScene" id=6]',
        '[ext_resource path="res://scripts/RoomLighting.gd" type="Script" id=7]',
    ]
    sub = []
    next_sub = 1
    for _, _, _, _, extents in door_specs:
        sub.append(
            f'[sub_resource type="RectangleShape2D" id={next_sub}]\n'
            f'extents = Vector2( {extents[0]:.2f}, {extents[1]:.2f} )'
        )
        next_sub += 1

    if room.normal_map is not None:
        # Godot 3 Sprite exposes a dedicated normal_map property; unlike Godot 4,
        # this exporter does not wrap the Sprite texture in a CanvasTexture.
        ext.append('[ext_resource path="res://rooms/%s/background_normal.png" type="Texture" id=8]' % room.room_id)
    background_texture = "ExtResource( 1 )"

    occluder_polygons = (room.light_occluder_polygons or []) if enable_light_shadows else []
    for polygon in occluder_polygons:
        sub.append(
            f'[sub_resource type="OccluderPolygon2D" id={next_sub}]\n'
            f'polygon = {_serialize_pool_vector2(polygon)}'
        )
        next_sub += 1

    lines = [f"[gd_scene load_steps={1 + len(ext) + len(sub)} format=2]", "", *ext]
    if sub:
        lines.extend(["", "\n\n".join(sub)])
    lines.extend([
        "", f'[node name="{room.room_id}" type="Node2D"]',
        'script = ExtResource( 7 )',
        f'dark_room = {str(bool(room.dark_room)).lower()}',
        f'ambient_color = Color( {room.ambient_color[0]:.4f}, {room.ambient_color[1]:.4f}, {room.ambient_color[2]:.4f}, {room.ambient_color[3]:.4f} )', "",
        '[node name="Background" type="Sprite" parent="."]',
        f"texture = {background_texture}",
        *( ["normal_map = ExtResource( 8 )"] if room.normal_map is not None else [] ),
        "centered = false", "z_index = -2", "",
    ])
    if room.terrain_polygons:
        lines.extend(['[node name="Terrain" type="StaticBody2D" parent="."]', ""])
        for i, polygon in enumerate(room.terrain_polygons, start=1):
            lines.extend([
                f'[node name="Solid_{i:02d}" type="CollisionPolygon2D" parent="Terrain"]',
                f"polygon = {_serialize_pool_vector2(polygon)}", "",
            ])
    for i, polygon in enumerate(occluder_polygons, start=1):
        # Normal maps are external resources, not sub-resources. Occluder IDs
        # follow the door collision-shape IDs without an extra offset.
        sub_id = len(door_specs) + i
        lines.extend([
            f'[node name="LightOccluder_{i:02d}" type="LightOccluder2D" parent="."]',
            f"occluder = SubResource( {sub_id} )", "",
        ])
    if room.hazard_polygons:
        lines.extend([
            '[node name="Hazards" type="Area2D" parent="."]',
            "script = ExtResource( 3 )", "",
        ])
        for i, polygon in enumerate(room.hazard_polygons, start=1):
            lines.extend([
                f'[node name="Hazard_{i:02d}" type="CollisionPolygon2D" parent="Hazards"]',
                f"polygon = {_serialize_pool_vector2(polygon)}", "",
            ])
    sx, sy = room.spawn
    lines.extend([
        '[node name="PlayerSpawn" type="Position2D" parent="."]',
        f"position = Vector2( {sx * width:.2f}, {sy * height:.2f} )", "",
    ])
    for sub_id, (direction, target, entry_direction, pos, _) in enumerate(door_specs, start=1):
        door_name = f"Exit_{direction}_{target}"
        lines.extend([
            f'[node name="{door_name}" type="Area2D" parent="."]',
            f"position = Vector2( {pos[0]:.2f}, {pos[1]:.2f} )",
            "script = ExtResource( 2 )",
            f'target_room = "{target}"',
            f'entry_direction = "{entry_direction}"', "",
            f'[node name="CollisionShape2D" type="CollisionShape2D" parent="{door_name}"]',
            f"shape = SubResource( {sub_id} )", "",
        ])
    if room.checkpoint:
        lines.extend([
            '[node name="Checkpoint" parent="." instance=ExtResource( 5 )]',
            f"position = Vector2( {sx * width:.2f}, {sy * height:.2f} )",
            f'room_id = "{room.room_id}"', "",
        ])
    for index, pickup in enumerate(room.ability_pickups or [], start=1):
        px, py = pickup["position"]
        lines.extend([
            f'[node name="AbilityPickup_{index:02d}" parent="." instance=ExtResource( 6 )]',
            f"position = Vector2( {px * width:.2f}, {py * height:.2f} )",
            f'ability_name = "{pickup["ability"]}"', "",
        ])
    for index, enemy in enumerate(room.enemies, start=1):
        ex, ey = enemy["position"]
        lines.extend([
            f'[node name="Enemy_{index:02d}" parent="." instance=ExtResource( 4 )]',
            f"position = Vector2( {ex * width:.2f}, {ey * height:.2f} )",
            f"patrol_range = {float(enemy['patrol_range']):.2f}", "",
        ])
    return "\n".join(lines).rstrip() + "\n"

def _scene_world_text(
    rooms: list[RoomBuild],
    room_positions: dict[str, tuple[int, int]],
    width: int,
    height: int,
    include_player: bool = True,
    include_ambient_modulate: bool = False,
) -> str:
    lines = ["[gd_scene load_steps=%d format=2]" % (len(rooms) + (4 if include_player else 3)), ""]
    for index, room in enumerate(rooms, 1):
        lines.append(f'[ext_resource path="res://rooms/{room.room_id}/Room.tscn" type="PackedScene" id={index}]')
    next_id = len(rooms) + 1
    player_id = next_id
    if include_player:
        lines.append(f'[ext_resource path="res://DemoPlayer.tscn" type="PackedScene" id={player_id}]')
        next_id += 1
    script_id = next_id
    lines.append(f'[ext_resource path="res://scripts/World.gd" type="Script" id={script_id}]')
    lines.extend(["", '[node name="World" type="Node2D"]', f"script = ExtResource( {script_id} )", f"room_width = {width}", f"room_height = {height}", ""])
    if include_ambient_modulate:
        first_color = rooms[0].ambient_color if rooms[0].dark_room else (1.0, 1.0, 1.0, 1.0)
        lines.extend([
            '[node name="AmbientModulate" type="CanvasModulate" parent="."]',
            f"color = Color( {first_color[0]:.4f}, {first_color[1]:.4f}, {first_color[2]:.4f}, {first_color[3]:.4f} )", "",
        ])
    for index, room in enumerate(rooms, 1):
        gx, gy = room_positions[room.room_id]
        lines.extend([
            f'[node name="{room.room_id}" parent="." instance=ExtResource( {index} )]',
            f"position = Vector2( {gx * width}, {gy * height} )", "",
        ])
    if include_player:
        first = rooms[0]
        gx, gy = room_positions[first.room_id]
        sx, sy = first.spawn
        lines.extend([
            f'[node name="DemoPlayer" parent="." instance=ExtResource( {player_id} )]',
            f"position = Vector2( {gx * width + sx * width:.2f}, {gy * height + sy * height:.2f} )", "",
        ])
    return "\n".join(lines).rstrip() + "\n"


def _resolve_world_positions(spec: dict[str, Any]) -> tuple[dict[str, tuple[int, int]], list[str]]:
    rooms = spec["rooms"]
    root = rooms[0]
    positions: dict[str, tuple[int, int]] = {root["id"]: tuple(root["world"])}
    explicit = {r["id"]: tuple(r["world"]) for r in rooms if r.get("_world_explicit")}
    adjacency: dict[str, list[tuple[str, tuple[int, int]]]] = {r["id"]: [] for r in rooms}
    for edge in spec["connections"]:
        dx, dy = DIRECTIONS[edge["direction"]]
        adjacency[edge["from"]].append((edge["to"], (dx, dy)))
        adjacency[edge["to"]].append((edge["from"], (-dx, -dy)))
    queue = [root["id"]]
    errors = []
    while queue:
        current = queue.pop(0)
        x, y = positions[current]
        for neighbour, offset in adjacency[current]:
            candidate = (x + offset[0], y + offset[1])
            if neighbour in positions:
                if positions[neighbour] != candidate:
                    errors.append(f"Conflicting world position for {neighbour}: {positions[neighbour]} vs {candidate}.")
            else:
                if neighbour in explicit and explicit[neighbour] != candidate:
                    errors.append(f"Room {neighbour} declares world {explicit[neighbour]} but its connection places it at {candidate}.")
                    positions[neighbour] = explicit[neighbour]
                else:
                    positions[neighbour] = candidate
                queue.append(neighbour)
    occupied: dict[tuple[int, int], str] = {}
    for room in rooms:
        rid = room["id"]
        if rid in positions:
            if positions[rid] in occupied:
                errors.append(f"Rooms {occupied[positions[rid]]} and {rid} overlap at grid cell {positions[rid]}.")
            occupied[positions[rid]] = rid
    for room in rooms:
        rid = room["id"]
        if rid not in positions:
            positions[rid] = tuple(room["world"])
            errors.append(f"Room {rid} is disconnected from the first room.")
    return positions, errors


def _tile_palette(image: Image.Image, terrain_mask: Image.Image, tile_size: int, output: Path) -> dict[str, Any]:
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb)
    mask = np.asarray(terrain_mask.convert("L")) > 127
    h, w = mask.shape
    candidates: list[tuple[float, int, int, Image.Image]] = []
    for y in range(0, max(1, h - tile_size + 1), max(4, tile_size // 2)):
        for x in range(0, max(1, w - tile_size + 1), max(4, tile_size // 2)):
            submask = mask[y:y + tile_size, x:x + tile_size]
            if submask.shape != (tile_size, tile_size):
                continue
            occupancy = float(submask.mean())
            if occupancy < 0.55:
                continue
            patch = rgb.crop((x, y, x + tile_size, y + tile_size))
            variance = float(np.asarray(patch).std())
            score = occupancy * 1.5 + min(variance / 70.0, 0.5)
            candidates.append((score, x, y, patch))
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[int, int, Image.Image]] = []
    signatures: list[np.ndarray] = []
    for _, x, y, patch in candidates:
        hist = cv2.calcHist([np.asarray(patch)], [0, 1, 2], None, [4, 4, 4], [0, 256, 0, 256, 0, 256]).flatten()
        norm = np.linalg.norm(hist) + 1e-6
        hist /= norm
        if any(float(np.linalg.norm(hist - old)) < 0.12 for old in signatures):
            continue
        signatures.append(hist)
        chosen.append((x, y, patch))
        if len(chosen) >= 16:
            break
    if not chosen:
        # Fallback crop from the lower center so an atlas always exists.
        x = max(0, min(w - tile_size, (w - tile_size) // 2))
        y = max(0, h - tile_size)
        chosen.append((x, y, rgb.crop((x, y, x + tile_size, y + tile_size))))
    cols = 4
    rows = int(math.ceil(len(chosen) / cols))
    atlas = Image.new("RGBA", (cols * tile_size, rows * tile_size), (0, 0, 0, 0))
    manifest_tiles = []
    draw = ImageDraw.Draw(atlas)
    for index, (x, y, patch) in enumerate(chosen):
        tx, ty = (index % cols) * tile_size, (index // cols) * tile_size
        atlas.alpha_composite(patch.convert("RGBA"), (tx, ty))
        manifest_tiles.append({"id": index, "atlas_x": tx, "atlas_y": ty, "source_x": x, "source_y": y, "tile_size": tile_size, "suggested_type": "terrain_reference_crop"})
    atlas.save(output)
    return {"tile_size": tile_size, "columns": cols, "rows": rows, "tiles": manifest_tiles, "note": "Reference-derived crop palette; inspect seams and configure autotile bitmasks/collisions in Godot before production use."}


def _find_safe_spawn(mask: Image.Image, spawn: tuple[float, float]) -> tuple[tuple[float, float], bool]:
    arr = np.asarray(mask.convert("L")) > 127
    h, w = arr.shape
    sx, sy = min(w - 1, max(0, int(spawn[0] * w))), min(h - 1, max(0, int(spawn[1] * h)))
    if not arr[sy, sx]:
        return spawn, False
    # Search upward first, then nearby columns, to avoid spawning inside terrain.
    for radius in range(0, max(w, h)):
        for dx in range(-radius, radius + 1, max(1, radius // 4 or 1)):
            x = min(w - 1, max(0, sx + dx))
            for y in range(sy, -1, -1):
                if not arr[y, x]:
                    return (x / max(1, w - 1), y / max(1, h - 1)), True
    return (0.1, 0.1), True


def _make_preview(rooms: list[RoomBuild], positions: dict[str, tuple[int, int]], width: int, height: int, output: Path) -> None:
    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    scale = min(320 / width, 180 / height)
    cell_w, cell_h = max(1, int(width * scale)), max(1, int(height * scale))
    pad, label_h = 28, 26
    canvas_w = (max_x - min_x + 1) * cell_w + pad * 2
    canvas_h = (max_y - min_y + 1) * cell_h + pad * 2 + label_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (22, 25, 32))
    draw = ImageDraw.Draw(canvas)
    for room in rooms:
        gx, gy = positions[room.room_id]
        x, y = pad + (gx - min_x) * cell_w, pad + (gy - min_y) * cell_h
        thumb = room.background.resize((cell_w, cell_h), Image.Resampling.LANCZOS).convert("RGBA")
        canvas.paste(thumb, (x, y), thumb)
        mask = room.terrain_mask.resize((cell_w, cell_h), Image.Resampling.NEAREST)
        overlay = Image.new("RGBA", (cell_w, cell_h), (30, 210, 110, 0))
        overlay.putalpha(mask.point(lambda v: int(v * 0.42)))
        canvas.paste(overlay, (x, y), overlay)
        draw.rectangle((x, y, x + cell_w - 1, y + cell_h - 1), outline=(230, 235, 245), width=2)
        draw.rectangle((x, y - label_h, x + cell_w, y), fill=(38, 44, 56))
        draw.text((x + 6, y - label_h + 6), f"{room.room_id} - {room.name[:24]}", fill=(245, 245, 250))
        sx, sy = room.spawn
        draw.ellipse((x + sx * cell_w - 5, y + sy * cell_h - 5, x + sx * cell_w + 5, y + sy * cell_h + 5), fill=(255, 215, 70), outline=(15, 15, 15))
    canvas.save(output)


def _write_godot_project(
    root: Path,
    rooms: list[RoomBuild],
    positions: dict[str, tuple[int, int]],
    spec: dict[str, Any],
    width: int,
    height: int,
    *,
    build_autotiles: bool = True,
    include_gameplay_logic: bool = True,
    target_engine: str = "Godot 3.x (3.5/3.6)",
    enable_torch_light: bool = True,
    torch_light_radius: float = 260.0,
    torch_light_energy: float = 1.35,
    torch_flicker: float = 0.10,
    enable_light_shadows: bool = True,
) -> None:
    """Write a Godot 3.x or Godot 4.x project and generated biome assets."""
    is_godot4 = target_engine in GODOT4_TARGETS
    if not is_godot4 and target_engine != "Godot 3.x (3.5/3.6)":
        raise ValueError(f"Unsupported Godot target: {target_engine}")
    project = f'''config_version=4

[application]
config/name="Soñar2D Generator Level Forge Export"
run/main_scene="res://World.tscn"

[display]
window/size/width={min(1920, width)}
window/size/height={min(1080, height)}

[physics]
common/enable_pause_aware_picking=true
2d/default_gravity=980

[rendering]
quality/2d/default_clear_color=Color( 0.04, 0.05, 0.08, 1 )
'''
    if not is_godot4:
        (root / "project.godot").write_text(project, encoding="utf-8")
    tile_size = int(spec.get("tile_size", 32))
    light_dir = root / "lights"
    light_dir.mkdir(parents=True, exist_ok=True)
    make_radial_torch_texture(256).save(light_dir / "torch_radial.png")
    for room in rooms:
        room_dir = root / "rooms" / room.room_id
        room_dir.mkdir(parents=True, exist_ok=True)
        room.background.save(room_dir / "background.png")
        engine_normal_map = (
            _flip_normal_green(room.normal_map)
            if room.normal_map is not None and not is_godot4 else room.normal_map
        )
        if engine_normal_map is not None:
            engine_normal_map.save(room_dir / "background_normal.png")
            if room.normal_mask is not None:
                room.normal_mask.save(room_dir / "normal_map_mask.png")
        room.terrain_mask.save(room_dir / "terrain_mask.png")
        room.hazard_mask.save(room_dir / "hazard_mask.png")
        terrain_layer = room.background.convert("RGBA")
        terrain_layer.putalpha(room.terrain_mask)
        terrain_layer.save(room_dir / "terrain_visual_layer.png")
        palette_meta = _tile_palette(room.background, room.terrain_mask, tile_size, room_dir / "tileset_reference_palette.png")
        (room_dir / "tileset_manifest.json").write_text(json.dumps(palette_meta, indent=2), encoding="utf-8")
        if build_autotiles:
            autotile_meta = build_autotile_atlas(
                room.background, room.terrain_mask, tile_size,
                room_dir / "terrain_autotile_atlas.png",
                room_dir / "terrain_base_periodic_tile.png",
                normal_map=engine_normal_map,
                normal_mask=room.normal_mask,
                normal_atlas_path=room_dir / "terrain_autotile_normal_atlas.png",
            )
            (room_dir / "terrain_autotile_manifest.json").write_text(json.dumps(autotile_meta, indent=2), encoding="utf-8")
        (room_dir / "terrain_collision.json").write_text(json.dumps(room.terrain_polygons, indent=2), encoding="utf-8")
        (room_dir / "hazard_areas.json").write_text(json.dumps(room.hazard_polygons, indent=2), encoding="utf-8")
        (room_dir / "light_occluders.json").write_text(json.dumps(room.light_occluder_polygons or [], indent=2), encoding="utf-8")
        (room_dir / "room_metadata.json").write_text(json.dumps({
            "id": room.room_id, "name": room.name, "world_grid": list(positions[room.room_id]),
            "checkpoint": room.checkpoint, "ability_pickups": room.ability_pickups or [],
            "enemies": room.enemies, "dark_room": room.dark_room,
            "ambient_color": list(room.ambient_color),
            "has_normal_map": room.normal_map is not None,
            "normal_map_convention": ("Godot 4 CanvasTexture: X+,Y+,Z+" if is_godot4 else "Godot 3 Sprite/TileSet: X+,Y-,Z+") if room.normal_map is not None else None,
        }, indent=2), encoding="utf-8")
        if is_godot4:
            room_scene_text = build_room_scene_text_v4(room, width, height, enable_light_shadows=enable_light_shadows)
        else:
            room_scene_text = _scene_room_text(room, room_dir, width, height, enable_light_shadows=enable_light_shadows)
        (room_dir / "Room.tscn").write_text(room_scene_text, encoding="utf-8")
    if is_godot4:
        world_scene_text = build_world_scene_text_v4(
            rooms, positions, width, height, include_player=include_gameplay_logic,
            include_ambient_modulate=any(room.dark_room for room in rooms),
        )
    else:
        world_scene_text = _scene_world_text(
            rooms, positions, width, height, include_player=include_gameplay_logic,
            include_ambient_modulate=any(room.dark_room for room in rooms),
        )
    (root / "World.tscn").write_text(world_scene_text, encoding="utf-8")
    (root / "LevelGraph.json").write_text(json.dumps({
        "layout_name": spec["layout_name"], "engine_target": target_engine,
        "room_size": [width, height], "tile_size": tile_size,
        "rooms": [{
            "id": r.room_id, "name": r.name, "world_grid": list(positions[r.room_id]),
            "pixel_position": [positions[r.room_id][0] * width, positions[r.room_id][1] * height],
            "spawn": list(r.spawn), "checkpoint": r.checkpoint,
            "ability_pickups": r.ability_pickups or [], "enemies": r.enemies,
        } for r in rooms],
        "connections": spec["connections"],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    if is_godot4:
        write_runtime_templates_v4(
            root, [room.room_id for room in rooms], width, height, tile_size,
            target_label=target_engine, enable_torch_light=enable_torch_light,
            torch_light_radius=torch_light_radius, torch_light_energy=torch_light_energy,
            torch_flicker=torch_flicker, enable_light_shadows=enable_light_shadows,
        )
    else:
        write_runtime_templates_v3(
            root, [room.room_id for room in rooms], width, height, tile_size,
            enable_torch_light=enable_torch_light, torch_light_radius=torch_light_radius,
            torch_light_energy=torch_light_energy, torch_flicker=torch_flicker,
            enable_light_shadows=enable_light_shadows,
        )
    if not include_gameplay_logic:
        (root / "DemoPlayer.tscn").unlink(missing_ok=True)
    if not build_autotiles:
        (root / "scripts" / "BuildAutotiles.gd").unlink(missing_ok=True)
    (root / "docs").mkdir(exist_ok=True)
    docs_name = "GODOT4_IMPORT.md" if is_godot4 else "GODOT3_IMPORT.md"
    docs_copy = Path(__file__).resolve().parents[1] / "docs" / docs_name
    if docs_copy.exists():
        shutil.copy2(docs_copy, root / "docs" / docs_name)


def build_level_forge_export(
    reference_images: Iterable[Image.Image],
    terrain_mask_editor: Any = None,
    hazard_mask_editor: Any = None,
    room_graph_json: str = "",
    room_width: int = DEFAULT_ROOM_W,
    room_height: int = DEFAULT_ROOM_H,
    tile_size: int = 32,
    biome_prompt: str = "",
    output_root: str | Path | None = None,
    *,
    target_room_count: int | None = None,
    generate_environment_art: bool = False,
    art_strength: float = 0.86,
    art_steps: int = 20,
    art_seed: int = 2026,
    art_strategy: str = "Connected AI room extension",
    outpaint_generator=None,
    auto_semantic_platforms: bool = False,
    semantic_confidence: float = 0.24,
    build_autotiles: bool = True,
    include_gameplay_logic: bool = True,
    art_generator=None,
    semantic_detector=None,
    target_engine: str = "Godot 3.x (3.5/3.6)",
    default_dark_rooms: bool = False,
    normal_map_mask_editor: Any = None,
    generate_selective_normals: bool = False,
    normal_map_method: str = "Height-gradient (CPU)",
    normal_steps: int = 10,
    normal_strength: float = 1.0,
    normal_estimator=None,
    enable_torch_light: bool = True,
    torch_light_radius: float = 260.0,
    torch_light_energy: float = 1.35,
    torch_flicker: float = 0.10,
    enable_light_shadows: bool = True,
) -> dict[str, Any]:
    """Build an AI-assisted 1–64 room Godot 3.x/4.x platformer project.

    Model inference is optional and injectable for tests. Every generated or
    semantic result remains editable before it becomes the exported collision.
    """
    refs = [im.convert("RGBA") for im in reference_images if im is not None]
    if not refs:
        raise ValueError("Upload at least one room/biome reference image.")
    if target_engine != "Godot 3.x (3.5/3.6)" and target_engine not in GODOT4_TARGETS:
        raise ValueError(f"Unsupported target_engine {target_engine!r}. Choose Godot 3.x (3.5/3.6), Godot 4.x (4.0–4.2), or Godot 4.x (4.3+).")
    if len(refs) > MAX_ROOMS:
        raise ValueError(f"Upload no more than {MAX_ROOMS} reference images. One reference can be reused across many rooms.")
    if not (320 <= int(room_width) <= 2048 and 180 <= int(room_height) <= 1152):
        raise ValueError("Room size must be between 320×180 and 2048×1152.")
    if int(tile_size) not in (16, 24, 32, 48, 64):
        raise ValueError("Tile size must be 16, 24, 32, 48 or 64.")
    if normal_map_method not in {"Height-gradient (CPU)", "Marigold AI"}:
        raise ValueError("normal_map_method must be 'Height-gradient (CPU)' or 'Marigold AI'.")
    if normal_map_method == "Marigold AI" and not 10 <= int(normal_steps) <= 50:
        raise ValueError("Marigold normal estimation requires 10–50 inference steps.")
    if not 64 <= float(torch_light_radius) <= 1200:
        raise ValueError("Torch light radius must be between 64 and 1200 pixels.")
    if not 0.1 <= float(torch_light_energy) <= 5.0:
        raise ValueError("Torch light energy must be between 0.1 and 5.0.")
    if target_room_count is None:
        if room_graph_json.strip():
            try:
                target_room_count = len(json.loads(room_graph_json).get("rooms", []))
            except Exception:
                target_room_count = len(refs)
        else:
            target_room_count = len(refs)
    target_room_count = int(target_room_count)
    spec = parse_level_spec(
        room_graph_json, target_room_count, reference_count=len(refs),
        default_dark_rooms=bool(default_dark_rooms),
    )
    spec["tile_size"] = int(tile_size)
    width, height = int(room_width), int(room_height)
    terrain_painted = _load_editor_layer(terrain_mask_editor, refs[0].size)
    hazard_painted = _load_editor_layer(hazard_mask_editor, refs[0].size)
    normal_painted = _load_editor_layer(normal_map_mask_editor, refs[0].size)
    positions, graph_errors = _resolve_world_positions(spec)

    # Build one shared biome bible from all reference images, then derive distinct
    # room descriptions/seed offsets from it so rooms retain one coherent art style.
    biome_profile = analyze_biome_reference(refs, biome_prompt)
    generated_backgrounds: dict[str, Image.Image] = {}
    room_art_meta: dict[str, dict[str, Any]] = {}
    if art_strategy not in {"Connected AI room extension", "Independent AI variations"}:
        raise ValueError("art_strategy must be 'Connected AI room extension' or 'Independent AI variations'.")
    # Older integrations supplied only an img2img callable. Preserve that API as
    # independent mode; the new default path uses a separate inpainting callable.
    effective_art_strategy = art_strategy
    if art_generator is not None and outpaint_generator is None and art_strategy == "Connected AI room extension":
        effective_art_strategy = "Independent AI variations"
    if generate_environment_art:
        by_id = {room["id"]: room for room in spec["rooms"]}
        try:
            if effective_art_strategy == "Independent AI variations":
                generator = art_generator or generate_environment_image
                for index, room_spec in enumerate(spec["rooms"]):
                    ref = refs[room_spec["ref_index"]]
                    prompt = build_room_art_prompt(biome_profile, room_spec, index, biome_prompt)
                    seed = room_seed(art_seed, room_spec["id"])
                    try:
                        generated = generator(
                            ref, prompt, seed=seed, strength=float(art_strength),
                            steps=int(art_steps), max_side=512,
                        )
                    except TypeError:
                        generated = generator(ref, prompt, seed=seed)
                    if not isinstance(generated, Image.Image):
                        generated = Image.fromarray(np.asarray(generated))
                    generated_backgrounds[room_spec["id"]] = ImageOps.fit(
                        generated.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS
                    ).convert("RGBA")
                    room_art_meta[room_spec["id"]] = {
                        "source": "stable_diffusion_img2img", "parent_room": None, "direction": None,
                    }
            else:
                plan = connected_room_art_plan(
                    [room["id"] for room in spec["rooms"]], spec["connections"]
                )
                roots = [item for item in plan if item["parent_room"] is None]
                root_generator = art_generator or generate_environment_image
                for item in roots:
                    room_spec = by_id[str(item["room_id"])]
                    index = spec["rooms"].index(room_spec)
                    root_prompt = build_room_art_prompt(biome_profile, room_spec, index, biome_prompt)
                    try:
                        root_image = root_generator(
                            refs[room_spec["ref_index"]], root_prompt,
                            seed=room_seed(art_seed, room_spec["id"]),
                            strength=float(art_strength), steps=int(art_steps), max_side=512,
                        )
                    except TypeError:
                        root_image = root_generator(refs[room_spec["ref_index"]], root_prompt, seed=room_seed(art_seed, room_spec["id"]))
                    if not isinstance(root_image, Image.Image):
                        root_image = Image.fromarray(np.asarray(root_image))
                    generated_backgrounds[room_spec["id"]] = ImageOps.fit(
                        root_image.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS
                    ).convert("RGBA")
                    room_art_meta[room_spec["id"]] = {
                        "source": "stable_diffusion_img2img_root", "parent_room": None, "direction": None,
                    }
                # Release img2img weights before loading the inpainting model. This
                # matters on 8–16 GB cards and prevents two SD1.5 UNets occupying VRAM.
                if art_generator is None:
                    unload_level_art_pipeline()
                extension_generator = outpaint_generator or generate_connected_room_extension
                for item in plan:
                    parent_id = item["parent_room"]
                    if parent_id is None:
                        continue
                    room_id = str(item["room_id"])
                    parent_id = str(parent_id)
                    room_spec = by_id[room_id]
                    parent_spec = by_id[parent_id]
                    index = spec["rooms"].index(room_spec)
                    direction = str(item["direction"])
                    room_prompt = build_room_art_prompt(biome_profile, room_spec, index, biome_prompt)
                    extension_prompt = (
                        f"{room_prompt}. Extend the exact neighboring environment of {parent_spec['name']} "
                        f"through the open {direction} boundary into this adjacent room. Preserve camera angle, "
                        "horizon, architecture language, floor height and material transitions across the shared "
                        "opening. The supplied neighbor is the spatial continuation source, not merely a loose style reference. "
                        "Create new explorable space with distinct landmarks and a traversable corridor."
                    )
                    seed = room_seed(art_seed, room_id)
                    try:
                        extended = extension_generator(
                            generated_backgrounds[parent_id], extension_prompt, direction,
                            seed=seed, strength=max(0.70, min(1.0, float(art_strength))),
                            steps=max(8, int(art_steps)), guidance_scale=7.0, max_side=512,
                        )
                    except TypeError:
                        extended = extension_generator(generated_backgrounds[parent_id], extension_prompt, direction, seed=seed)
                    if not isinstance(extended, (tuple, list)) or len(extended) != 2:
                        raise RuntimeError("Connected AI room extension must return (updated_parent_image, new_child_image).")
                    updated_parent, child = extended
                    if not isinstance(updated_parent, Image.Image):
                        updated_parent = Image.fromarray(np.asarray(updated_parent))
                    if not isinstance(child, Image.Image):
                        child = Image.fromarray(np.asarray(child))
                    generated_backgrounds[parent_id] = ImageOps.fit(
                        updated_parent.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS
                    ).convert("RGBA")
                    generated_backgrounds[room_id] = ImageOps.fit(
                        child.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS
                    ).convert("RGBA")
                    room_art_meta[parent_id]["seam_adjusted_by_child"] = room_id
                    room_art_meta[room_id] = {
                        "source": "stable_diffusion_inpaint_connected_extension",
                        "parent_room": parent_id, "direction": direction,
                    }
        finally:
            if art_generator is None or outpaint_generator is None:
                unload_level_art_pipeline()

    # AI semantic segmentation is run after diffusion generation so both large
    # models never occupy T4 VRAM simultaneously. Results are candidate masks.
    semantic_masks: dict[str, Image.Image] = {}
    semantic_reports: dict[str, dict[str, Any]] = {}
    if auto_semantic_platforms:
        detector = semantic_detector or semantic_platform_mask
        try:
            for room_spec in spec["rooms"]:
                image = generated_backgrounds.get(room_spec["id"])
                if image is None:
                    image = ImageOps.fit(refs[room_spec["ref_index"]].convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
                try:
                    candidate, report = detector(image, confidence_threshold=float(semantic_confidence))
                except TypeError:
                    candidate, report = detector(image)
                if not isinstance(candidate, Image.Image):
                    candidate = Image.fromarray(np.asarray(candidate).astype(np.uint8))
                semantic_masks[room_spec["id"]] = candidate.convert("L").resize((width, height), Image.Resampling.NEAREST)
                semantic_reports[room_spec["id"]] = dict(report or {})
        finally:
            if semantic_detector is None:
                unload_semantic_pipeline()
    biome_profile = analyze_biome_reference(refs, biome_prompt, list(semantic_reports.values()))

    if output_root is None:
        output_root = Path(tempfile.gettempdir()) / "sonar2d_generator_level_forge"
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    job_id = f"level_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    work = output_root / job_id
    work.mkdir(parents=True, exist_ok=False)
    rooms: list[RoomBuild] = []
    room_reports: list[dict[str, Any]] = []
    for idx, room_spec in enumerate(spec["rooms"]):
        reference = refs[room_spec["ref_index"]]
        if room_spec["id"] in generated_backgrounds:
            background = generated_backgrounds[room_spec["id"]]
            art_source = room_art_meta.get(room_spec["id"], {}).get("source", "stable_diffusion_img2img")
        else:
            background = ImageOps.fit(reference.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS).convert("RGBA")
            art_source = "reference_image_reuse"
        if idx == 0 and terrain_painted is not None:
            terrain_mask = terrain_painted.resize((width, height), Image.Resampling.NEAREST)
            terrain_source = "painted_mask_editor"
        elif room_spec["id"] in semantic_masks and np.asarray(semantic_masks[room_spec["id"]]).max() > 0:
            terrain_mask = semantic_masks[room_spec["id"]]
            terrain_source = "dpt_semantic_candidate"
        else:
            terrain_mask = _mask_from_polygons(room_spec["terrain_polygons"], (width, height))
            terrain_source = "normalized_room_graph_polygons"
        if idx == 0 and hazard_painted is not None:
            hazard_mask = hazard_painted.resize((width, height), Image.Resampling.NEAREST)
            hazard_source = "painted_mask_editor"
        else:
            hazard_mask = _mask_from_polygons(room_spec["hazard_polygons"], (width, height))
            hazard_source = "normalized_room_graph_polygons"
        terrain_polys = _contours(terrain_mask)
        hazard_polys = _contours(hazard_mask)
        safe_spawn, spawn_adjusted = _find_safe_spawn(terrain_mask, tuple(room_spec["spawn"]))
        room_connections = []
        for edge in spec["connections"]:
            if edge["from"] == room_spec["id"]:
                room_connections.append({"direction": edge["direction"], "to": edge["to"]})
            elif edge["to"] == room_spec["id"]:
                opposite = {"right": "left", "left": "right", "up": "down", "down": "up"}[edge["direction"]]
                room_connections.append({"direction": opposite, "to": edge["from"]})
        room = RoomBuild(
            room_id=room_spec["id"], name=room_spec["name"], world=positions[room_spec["id"]],
            background=background, terrain_mask=terrain_mask, hazard_mask=hazard_mask,
            terrain_polygons=terrain_polys, hazard_polygons=hazard_polys,
            spawn=safe_spawn, connections=room_connections,
            enemies=room_spec.get("enemies", []), checkpoint=room_spec.get("checkpoint", False),
            ability_pickups=room_spec.get("ability_pickups", []),
            normal_mask=(
                Image.fromarray(np.maximum(
                    np.asarray(_mask_from_polygons(room_spec.get("normal_map_polygons", []), (width, height)), dtype=np.uint8),
                    np.asarray(normal_painted.resize((width, height), Image.Resampling.NEAREST), dtype=np.uint8) if idx == 0 and normal_painted is not None else np.zeros((height, width), dtype=np.uint8),
                ), "L")
                if room_spec.get("normal_map_polygons") or (idx == 0 and normal_painted is not None) else None
            ),
            dark_room=bool(room_spec.get("dark_room", False)),
            ambient_color=tuple(room_spec.get("ambient_color", (1.0, 1.0, 1.0, 1.0))),
            light_occluder_polygons=(
                [[(float(x) * width, float(y) * height) for x, y in polygon]
                 for polygon in room_spec["light_occluder_polygons"]]
                if room_spec.get("light_occluder_polygons") else terrain_polys
            ),
        )
        rooms.append(room)
        room_reports.append({
            "room_id": room.room_id, "name": room.name, "reference_index": room_spec["ref_index"],
            "environment_art_source": art_source, "environment_prompt": room_spec.get("environment_prompt", ""),
            "environment_art_parent_room": room_art_meta.get(room.room_id, {}).get("parent_room"),
            "environment_art_link_direction": room_art_meta.get(room.room_id, {}).get("direction"),
            "terrain_source": terrain_source, "hazard_source": hazard_source,
            "semantic_report": semantic_reports.get(room.room_id),
            "terrain_collision_polygon_count": len(terrain_polys), "hazard_area_polygon_count": len(hazard_polys),
            "spawn": list(safe_spawn), "spawn_adjusted_out_of_solid": spawn_adjusted,
            "world_grid": list(positions[room.room_id]), "enemy_count": len(room.enemies),
            "checkpoint": room.checkpoint, "ability_pickup_count": len(room.ability_pickups or []),
            "dark_room": room.dark_room, "ambient_color": list(room.ambient_color),
            "normal_map_selected_pixel_share": (
                float(np.asarray(room.normal_mask, dtype=np.uint8).mean() / 255.0) if room.normal_mask is not None else 0.0
            ),
            "light_occluder_polygon_count": len(room.light_occluder_polygons or []),
        })

    # Generate normals only for user-selected areas. Every unselected pixel is
    # encoded as a flat +Z normal, avoiding an unnecessary full-scene detail pass.
    normal_rooms = [room for room in rooms if room.normal_mask is not None and np.asarray(room.normal_mask).max() > 0]
    if generate_selective_normals and normal_rooms:
        try:
            for room in normal_rooms:
                if normal_estimator is not None:
                    try:
                        predicted = normal_estimator(room.background, steps=int(normal_steps))
                    except TypeError:
                        predicted = normal_estimator(room.background)
                elif normal_map_method == "Marigold AI":
                    predicted = estimate_normal_map(room.background, steps=int(normal_steps), flip_green=False)
                else:
                    predicted = height_gradient_normal_map(room.background, strength=2.0)
                if not isinstance(predicted, Image.Image):
                    predicted = Image.fromarray(np.asarray(predicted).astype(np.uint8))
                room.normal_map = apply_selective_normal_mask(
                    predicted.convert("RGBA"), room.normal_mask, strength=float(normal_strength)
                )
        finally:
            if normal_estimator is None and normal_map_method == "Marigold AI":
                unload_normals_pipeline()

    connected = not any("disconnected" in item for item in graph_errors)
    validation = {
        "schema_version": "2.0", "valid": not graph_errors and all(r.terrain_polygons for r in rooms),
        "graph_errors": graph_errors, "warnings": [], "rooms": room_reports,
        "checks": {
            "all_rooms_connected": connected,
            "no_room_overlap": not any("overlap" in item for item in graph_errors),
            "all_rooms_have_terrain_collision": all(bool(r.terrain_polygons) for r in rooms),
            "spawn_points_adjusted": [r["room_id"] for r in room_reports if r["spawn_adjusted_out_of_solid"]],
            "room_count_within_limit": 1 <= len(rooms) <= MAX_ROOMS,
            "room_count": len(rooms), "connection_count": len(spec["connections"]),
            "all_rooms_have_background": all(r.background.size == (width, height) for r in rooms),
        },
    }
    if graph_errors:
        validation["warnings"].append("Review disconnected or conflicting room placements before exporting a production map.")
    if any(not room.terrain_polygons for room in rooms):
        validation["warnings"].append("At least one room has no terrain collision. Review the semantic candidate or paint terrain polygons/masks.")
    if auto_semantic_platforms:
        validation["warnings"].append("Semantic platform detection is a candidate mask; manually inspect collision contours for false positives and missed ledges.")
    if generate_selective_normals and not normal_rooms:
        validation["warnings"].append("Selective normal generation was enabled, but no normal_map_polygons or painted normal-map mask was supplied. No normal maps were generated.")
    if normal_rooms and not generate_selective_normals:
        validation["warnings"].append("Normal-map regions were specified but selective normal generation is disabled. Enable it or choose CPU height-gradient normals.")
    if any(room.dark_room for room in rooms) and not enable_torch_light:
        validation["warnings"].append("Dark rooms are enabled but the player torch is disabled. Add a custom light source or enable the torch.")
    if not generate_environment_art:
        validation["warnings"].append("AI environment artwork is disabled; room images reuse the supplied references. Enable generation for connected room extension.")
    elif effective_art_strategy == "Connected AI room extension":
        validation["warnings"].append("Connected AI room extension generates adjacent backgrounds from one shared inpaint canvas. Review every room boundary and collision opening; image continuity does not create gameplay collision automatically.")
    if len(rooms) >= MAX_ROOMS:
        validation["warnings"].append("64-room project generated. Larger worlds should be split into connected Godot scene packs for faster editor and runtime loading.")

    _write_godot_project(
        work, rooms, positions, spec, width, height,
        build_autotiles=bool(build_autotiles), include_gameplay_logic=bool(include_gameplay_logic),
        target_engine=target_engine,
        enable_torch_light=bool(enable_torch_light), torch_light_radius=float(torch_light_radius),
        torch_light_energy=float(torch_light_energy), torch_flicker=float(torch_flicker),
        enable_light_shadows=bool(enable_light_shadows),
    )
    (work / "LevelValidation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (work / "BiomeProfile.json").write_text(json.dumps(biome_profile, indent=2, ensure_ascii=False), encoding="utf-8")
    (work / "biome_notes.txt").write_text((biome_prompt or "").strip() + "\n", encoding="utf-8")
    preview_path = work / "LevelOverview.png"
    _make_preview(rooms, positions, width, height, preview_path)
    if target_engine == "Godot 3.x (3.5/3.6)":
        import_instructions = "Import project.godot with Godot 3.5/3.6. Open World.tscn.\n"
        autotile_api = "TileMap / Godot 3 AutoTile"
        import_doc = "docs/GODOT3_IMPORT.md"
    else:
        import_instructions = f"Import project.godot with {target_engine}. Open World.tscn.\n"
        autotile_api = GODOT4_TARGETS[target_engine]["tile_api"]
        import_doc = "docs/GODOT4_IMPORT.md"
    if build_autotiles:
        import_instructions += f"Run scripts/BuildAutotiles.gd in the Godot Script Editor to create and insert the 47-variant terrain map ({autotile_api}).\n"
    if not include_gameplay_logic:
        import_instructions += "No placeholder DemoPlayer is included; add your own player to World.tscn.\n"
    import_instructions += f"Read {import_doc} and review LevelValidation.json before production.\n"
    (work / "README_IMPORT.txt").write_text(import_instructions, encoding="utf-8")
    level_manifest = {
        "schema_version": "2.1", "layout_name": spec["layout_name"], "target": target_engine,
        "room_size": [width, height], "tile_size": int(tile_size),
        "biome_style_notes": biome_prompt, "biome_profile": "BiomeProfile.json",
        "environment_art_strategy": effective_art_strategy if generate_environment_art else "disabled",
        "room_count": len(rooms), "max_supported_rooms": MAX_ROOMS,
        "tilemap_api": (GODOT4_TARGETS[target_engine]["tile_api"] if target_engine in GODOT4_TARGETS else "TileMap AutoTile"),
        "features": {
            "environment_art_generated": bool(generate_environment_art),
            "semantic_platform_candidates": bool(auto_semantic_platforms),
            "seamless_47_variant_autotiles": bool(build_autotiles),
            "gameplay_framework": bool(include_gameplay_logic),
            "selective_normal_maps": bool(generate_selective_normals and normal_rooms),
            "dynamic_torch_lighting": bool(enable_torch_light),
            "light_shadows": bool(enable_light_shadows),
        },
        "lighting": {
            "torch_light_radius": float(torch_light_radius), "torch_light_energy": float(torch_light_energy),
            "torch_flicker": float(torch_flicker), "normal_map_method": normal_map_method,
            "normal_map_rooms": [room.room_id for room in normal_rooms if room.normal_map is not None],
        },
        "rooms": [{
            "id": r.room_id, "name": r.name, "world": list(positions[r.room_id]), "spawn": list(r.spawn),
            "checkpoint": r.checkpoint, "ability_pickups": r.ability_pickups or [], "enemies": r.enemies,
            "terrain_polygons": [[[round(x, 2), round(y, 2)] for x, y in poly] for poly in r.terrain_polygons],
            "hazard_polygons": [[[round(x, 2), round(y, 2)] for x, y in poly] for poly in r.hazard_polygons],
            "dark_room": r.dark_room, "ambient_color": list(r.ambient_color),
            "normal_map_polygons": [[[round(x, 2), round(y, 2)] for x, y in poly] for poly in (spec["rooms"][idx].get("normal_map_polygons", []) if idx < len(spec["rooms"]) else [])],
            "has_normal_map": r.normal_map is not None,
        } for r in rooms],
        "connections": spec["connections"],
    }
    (work / "level_manifest.json").write_text(json.dumps(level_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    docs = work / "docs"
    docs.mkdir(exist_ok=True)
    docs_copy = Path(__file__).resolve().parents[1] / "docs" / import_doc
    if docs_copy.exists():
        shutil.copy2(docs_copy, docs / import_doc)
    archive_path = output_root / f"{job_id}.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in work.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(work).as_posix())
    feature_names = []
    if generate_environment_art:
        feature_names.append(
            "connected AI room outpainting" if effective_art_strategy == "Connected AI room extension"
            else "independent AI room variations"
        )
    if auto_semantic_platforms: feature_names.append("semantic terrain proposals")
    if build_autotiles: feature_names.append("47-variant autotiles")
    if include_gameplay_logic: feature_names.append("starter gameplay framework")
    if generate_selective_normals and normal_rooms: feature_names.append(f"selective normal maps ({len([r for r in normal_rooms if r.normal_map is not None])} rooms)")
    if enable_torch_light: feature_names.append("equippable flickering torch with dynamic 2D lighting")
    if enable_light_shadows: feature_names.append("terrain light occluders")
    feature_text = ", ".join(feature_names) if feature_names else "reference-assisted room export"
    return {
        "job_dir": str(work), "archive": str(archive_path), "preview": str(preview_path),
        "status": f"Generated {len(rooms)} room(s) for {target_engine} from {len(refs)} reference image(s). {sum(len(r.terrain_polygons) for r in rooms)} terrain polygons, {sum(len(r.hazard_polygons) for r in rooms)} hazard regions. Features: {feature_text}. Graph valid: {validation['valid']}.",
        "validation": validation, "room_count": len(rooms), "biome_profile": biome_profile,
        "normal_map_room_count": len([room for room in rooms if room.normal_map is not None]),
        "dark_room_count": sum(1 for room in rooms if room.dark_room),
    }

