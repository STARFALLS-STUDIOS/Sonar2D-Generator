"""Godot 3.x starter gameplay scripts and an editor-side autotile builder."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def write_runtime_templates(
    root: Path, room_ids: list[str], width: int, height: int, tile_size: int,
    *, enable_torch_light: bool = True, torch_light_radius: float = 260.0,
    torch_light_energy: float = 1.35, torch_flicker: float = 0.10,
    enable_light_shadows: bool = True,
) -> None:
    scripts = root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "DemoPlayer.gd").write_text(r'''extends KinematicBody2D

# Starter Metroidvania controller for Godot 3.5/3.6.
# Controls are created at runtime: A/D or arrows, Space jump, Shift dash,
# J attack, E interact. This is a playable foundation, not a finished game.
export var move_speed := 235.0
export var acceleration := 1500.0
export var friction := 1800.0
export var gravity := 1250.0
export var jump_velocity := 430.0
export var wall_jump_velocity := Vector2(300.0, -410.0)
export var dash_speed := 520.0
export var dash_duration := 0.16
export var max_health := 5
export var max_air_jumps := 1
export var attack_damage := 1

var velocity := Vector2.ZERO
var health := 5
var air_jumps_left := 1
var coyote_timer := 0.0
var jump_buffer_timer := 0.0
var dash_timer := 0.0
var invulnerability_timer := 0.0
var attack_timer := 0.0
var facing := 1
var dash_unlocked := false
var wall_jump_unlocked := false
var double_jump_unlocked := false
var checkpoint_position := Vector2.ZERO
var checkpoint_room := ""
var current_room := ""
var abilities := {"dash": false, "double_jump": false, "wall_jump": false}

func _ready():
    add_to_group("player")
    health = max_health
    air_jumps_left = max_air_jumps
    checkpoint_position = global_position
    _ensure_input_actions()

func _ensure_input_actions():
    _bind_key("move_left", KEY_A)
    _bind_key("move_left", KEY_LEFT)
    _bind_key("move_right", KEY_D)
    _bind_key("move_right", KEY_RIGHT)
    _bind_key("move_up", KEY_W)
    _bind_key("move_up", KEY_UP)
    _bind_key("move_down", KEY_S)
    _bind_key("move_down", KEY_DOWN)
    _bind_key("jump", KEY_SPACE)
    _bind_key("dash", KEY_SHIFT)
    _bind_key("attack", KEY_J)
    _bind_key("interact", KEY_E)
    _bind_key("toggle_torch", KEY_T)

func _bind_key(action_name: String, key_code: int):
    if not InputMap.has_action(action_name):
        InputMap.add_action(action_name)
    for event in InputMap.get_action_list(action_name):
        if event is InputEventKey and event.scancode == key_code:
            return
    var key_event = InputEventKey.new()
    key_event.scancode = key_code
    InputMap.action_add_event(action_name, key_event)

func _physics_process(delta):
    if Input.is_action_just_pressed("toggle_torch"):
        toggle_torch()
    invulnerability_timer = max(0.0, invulnerability_timer - delta)
    attack_timer = max(0.0, attack_timer - delta)
    jump_buffer_timer = max(0.0, jump_buffer_timer - delta)
    coyote_timer = 0.11 if is_on_floor() else max(0.0, coyote_timer - delta)
    if is_on_floor():
        air_jumps_left = max_air_jumps
    if Input.is_action_just_pressed("jump"):
        jump_buffer_timer = 0.14
    var axis = Input.get_action_strength("move_right") - Input.get_action_strength("move_left")
    if abs(axis) > 0.01:
        facing = 1 if axis > 0 else -1
        velocity.x = _approach(velocity.x, axis * move_speed, acceleration * delta)
    else:
        velocity.x = _approach(velocity.x, 0.0, friction * delta)
    if dash_timer > 0.0:
        dash_timer -= delta
        velocity = Vector2(float(facing) * dash_speed, 0.0)
    else:
        velocity.y += gravity * delta
        if jump_buffer_timer > 0.0:
            if coyote_timer > 0.0:
                velocity.y = -jump_velocity
                jump_buffer_timer = 0.0
                coyote_timer = 0.0
            elif is_on_wall() and wall_jump_unlocked:
                velocity = Vector2(-get_wall_normal().x * wall_jump_velocity.x, wall_jump_velocity.y)
                facing = int(sign(velocity.x))
                jump_buffer_timer = 0.0
            elif air_jumps_left > 0 and double_jump_unlocked:
                velocity.y = -jump_velocity * 0.92
                air_jumps_left -= 1
                jump_buffer_timer = 0.0
        if Input.is_action_just_pressed("dash") and dash_unlocked:
            dash_timer = dash_duration
            velocity = Vector2(float(facing) * dash_speed, 0.0)
    var torch = get_node_or_null("Torch")
    if torch != null:
        torch.position.x = abs(torch.position.x) * facing
    velocity = move_and_slide(velocity, Vector2.UP)
    if Input.is_action_just_pressed("attack"):
        attack()
    if Input.is_action_just_pressed("interact"):
        interact()

func _approach(value: float, target: float, amount: float) -> float:
    if value < target:
        return min(value + amount, target)
    return max(value - amount, target)

func toggle_torch():
    var torch = get_node_or_null("Torch")
    if torch != null:
        torch.visible = not torch.visible

func attack():
    if attack_timer > 0.0:
        return
    attack_timer = 0.28
    var attack_area = get_node_or_null("AttackArea")
    if attack_area == null:
        return
    attack_area.position.x = abs(attack_area.position.x) * float(facing)
    for body in attack_area.get_overlapping_bodies():
        if body != self and body.has_method("take_damage"):
            body.take_damage(attack_damage, Vector2(facing, -0.25))

func take_damage(amount: int = 1, knockback := Vector2.ZERO):
    if invulnerability_timer > 0.0:
        return
    health -= amount
    invulnerability_timer = 0.75
    velocity += knockback * 180.0
    if health <= 0:
        respawn()

func heal(amount: int = 1):
    health = min(max_health, health + amount)

func unlock_ability(ability_name: String):
    abilities[ability_name] = true
    if ability_name == "dash": dash_unlocked = true
    elif ability_name == "double_jump": double_jump_unlocked = true
    elif ability_name == "wall_jump": wall_jump_unlocked = true

func set_checkpoint(position_in_world: Vector2, room_id: String = ""):
    checkpoint_position = position_in_world
    checkpoint_room = room_id

func respawn():
    health = max_health
    velocity = Vector2.ZERO
    global_position = checkpoint_position
    invulnerability_timer = 1.0

func interact():
    for area in get_tree().get_nodes_in_group("interactables"):
        if area.global_position.distance_to(global_position) < 72.0 and area.has_method("activate"):
            area.activate(self)
''', encoding="utf-8")

    (scripts / "World.gd").write_text(r'''extends Node2D

export var room_width := 960
export var room_height := 540
var transition_locked := false
onready var player = get_node_or_null("DemoPlayer")
onready var ambient_modulate = get_node_or_null("AmbientModulate")

func _ready():
    if player != null:
        for room in get_children():
            if room == player:
                continue
            if room.has_node("PlayerSpawn") and player.current_room == "":
                player.current_room = room.name
                player.set_checkpoint(player.global_position, room.name)
                _apply_room_ambient(room.name)
                break

func _apply_room_ambient(room_id):
    if ambient_modulate == null:
        return
    var room = get_node_or_null(room_id)
    if room == null or not bool(room.get("dark_room")):
        ambient_modulate.color = Color(1, 1, 1, 1)
    else:
        ambient_modulate.color = room.get("ambient_color")

func transition_player(body: Node, target_room: String, entry_direction: String):
    if transition_locked or body != player:
        return
    var target = get_node_or_null(target_room)
    if target == null:
        push_warning("Missing target room: " + target_room)
        return
    transition_locked = true
    var margin = 42.0
    var local_position = Vector2(room_width * 0.5, room_height * 0.5)
    if entry_direction == "left":
        local_position = Vector2(margin, room_height - 88.0)
    elif entry_direction == "right":
        local_position = Vector2(room_width - margin, room_height - 88.0)
    elif entry_direction == "up":
        local_position = Vector2(room_width * 0.5, margin)
    elif entry_direction == "down":
        local_position = Vector2(room_width * 0.5, room_height - margin)
    body.global_position = target.global_position + local_position
    body.velocity = Vector2.ZERO
    body.current_room = target_room
    _apply_room_ambient(target_room)
    yield(get_tree().create_timer(0.15), "timeout")
    transition_locked = false

func set_player_checkpoint(room_id: String, local_position: Vector2):
    if player == null:
        return
    var room = get_node_or_null(room_id)
    if room != null:
        player.set_checkpoint(room.global_position + local_position, room_id)
''', encoding="utf-8")


    (scripts / "RoomLighting.gd").write_text(r'''extends Node2D

export(bool) var dark_room = false
export(Color) var ambient_color = Color(1, 1, 1, 1)
''', encoding="utf-8")

    (scripts / "TorchFlicker.gd").write_text(r'''extends Light2D

export(float) var base_energy = 1.35
export(float) var base_texture_scale = 2.0
export(float, 0.0, 0.5) var flicker_amount = 0.10
var phase = 0.0

func _process(delta):
    phase += delta
    var wave = sin(phase * 8.7) * 0.55 + sin(phase * 17.3) * 0.30 + sin(phase * 3.1) * 0.15
    energy = base_energy * (1.0 + wave * flicker_amount)
    texture_scale = base_texture_scale * (1.0 + wave * flicker_amount * 0.45)
''', encoding="utf-8")

    (scripts / "RoomExit.gd").write_text(r'''extends Area2D

export(String) var target_room = ""
export(String, "left", "right", "up", "down") var entry_direction = "left"

func _ready():
    add_to_group("room_exits")
    connect("body_entered", self, "_on_body_entered")

func _on_body_entered(body):
    if not body.is_in_group("player") or target_room == "":
        return
    var world = get_tree().current_scene
    if world != null and world.has_method("transition_player"):
        world.transition_player(body, target_room, entry_direction)
''', encoding="utf-8")

    (scripts / "HazardArea.gd").write_text(r'''extends Area2D

export var damage := 1
export var instant_kill := false
export var knockback := Vector2(0, -180)

func _ready():
    connect("body_entered", self, "_on_body_entered")

func _on_body_entered(body):
    if body.is_in_group("player"):
        if instant_kill:
            body.take_damage(9999, knockback)
        elif body.has_method("take_damage"):
            body.take_damage(damage, knockback)
''', encoding="utf-8")

    (scripts / "BasicEnemy.gd").write_text(r'''extends KinematicBody2D

export var patrol_range := 120.0
export var speed := 72.0
export var max_health := 3
export var contact_damage := 1
var health := 3
var direction := -1.0
var start_x := 0.0
var velocity := Vector2.ZERO
var gravity := 1100.0

func _ready():
    health = max_health
    start_x = position.x
    add_to_group("enemies")

func _physics_process(delta):
    velocity.y += gravity * delta
    velocity.x = direction * speed
    if position.x < start_x - patrol_range:
        direction = 1.0
    elif position.x > start_x + patrol_range:
        direction = -1.0
    velocity = move_and_slide(velocity, Vector2.UP)
    for index in range(get_slide_count()):
        var collision = get_slide_collision(index)
        if collision.collider != null and collision.collider.is_in_group("player"):
            if collision.collider.has_method("take_damage"):
                collision.collider.take_damage(contact_damage, Vector2(direction, -0.5))

func take_damage(amount: int = 1, knockback := Vector2.ZERO):
    health -= amount
    direction = -sign(knockback.x) if abs(knockback.x) > 0.01 else direction
    if health <= 0:
        queue_free()
''', encoding="utf-8")

    (scripts / "Checkpoint.gd").write_text(r'''extends Area2D

export(String) var room_id = ""
var activated := false

func _ready():
    add_to_group("checkpoints")
    connect("body_entered", self, "_on_body_entered")

func _on_body_entered(body):
    if activated or not body.is_in_group("player"):
        return
    activated = true
    var world = get_tree().current_scene
    if world != null and world.has_method("set_player_checkpoint"):
        world.set_player_checkpoint(room_id, position)
''', encoding="utf-8")

    (scripts / "AbilityPickup.gd").write_text(r'''extends Area2D

export(String, "dash", "double_jump", "wall_jump") var ability_name = "dash"

func _ready():
    add_to_group("ability_pickups")
    connect("body_entered", self, "_on_body_entered")

func _on_body_entered(body):
    if body.is_in_group("player") and body.has_method("unlock_ability"):
        body.unlock_ability(ability_name)
        queue_free()
''', encoding="utf-8")

    # Project settings create a runnable starter input/render configuration.
    project = f'''config_version=4

[application]
config/name="Soñar2D Generator Level Forge Export"
run/main_scene="res://World.tscn"

[display]
window/size/width={min(1920, width)}
window/size/height={min(1080, height)}

[physics]
common/enable_pause_aware_picking=true

[rendering]
quality/2d/default_clear_color=Color( 0.04, 0.05, 0.08, 1 )
'''
    (root / "project.godot").write_text(project, encoding="utf-8")

    # Reusable simple scenes. Replace placeholder art with Soñar2D Generator-generated assets.
    (root / "DemoPlayer.tscn").write_text(f'''[gd_scene load_steps=6 format=2]

[ext_resource path="res://scripts/DemoPlayer.gd" type="Script" id=1]
[ext_resource path="res://TorchLight.tscn" type="PackedScene" id=2]

[sub_resource type="RectangleShape2D" id=1]
extents = Vector2( 10, 20 )

[sub_resource type="RectangleShape2D" id=2]
extents = Vector2( 28, 16 )

[node name="DemoPlayer" type="KinematicBody2D"]
collision_layer = 1
collision_mask = 3
script = ExtResource( 1 )

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource( 1 )

[node name="PlaceholderVisual" type="Polygon2D" parent="."]
polygon = PoolVector2Array( -8, -20, 8, -20, 10, 18, -10, 18 )
color = Color( 0.25, 0.85, 0.72, 1 )

[node name="AttackArea" type="Area2D" parent="."]
position = Vector2( 22, 0 )
collision_layer = 0
collision_mask = 2
monitoring = true

[node name="CollisionShape2D" type="CollisionShape2D" parent="AttackArea"]
shape = SubResource( 2 )

[node name="Camera2D" type="Camera2D" parent="."]
current = true

[node name="Torch" parent="." instance=ExtResource( 2 )]
position = Vector2( 18, -12 )
visible = {str(bool(enable_torch_light)).lower()}
''', encoding="utf-8")

    (root / "TorchLight.tscn").write_text(f'''[gd_scene load_steps=3 format=2]

[ext_resource path="res://lights/torch_radial.png" type="Texture" id=1]
[ext_resource path="res://scripts/TorchFlicker.gd" type="Script" id=2]

[node name="TorchLight" type="Node2D"]

[node name="Torch" type="Light2D" parent="."]
mode = 0
texture = ExtResource( 1 )
texture_scale = {float(torch_light_radius) / 128.0:.4f}
energy = {float(torch_light_energy):.4f}
color = Color( 1, 0.66, 0.36, 1 )
range_height = 92.0
shadow_enabled = {str(bool(enable_light_shadows)).lower()}
script = ExtResource( 2 )
base_energy = {float(torch_light_energy):.4f}
base_texture_scale = {float(torch_light_radius) / 128.0:.4f}
flicker_amount = {float(torch_flicker):.4f}
''', encoding="utf-8")
    (root / "BasicEnemy.tscn").write_text('''[gd_scene load_steps=3 format=2]

[ext_resource path="res://scripts/BasicEnemy.gd" type="Script" id=1]

[sub_resource type="RectangleShape2D" id=1]
extents = Vector2( 13, 15 )

[node name="BasicEnemy" type="KinematicBody2D"]
collision_layer = 2
collision_mask = 3
script = ExtResource( 1 )

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource( 1 )

[node name="Visual" type="Polygon2D" parent="."]
polygon = PoolVector2Array( -12, -14, 12, -14, 13, 14, -13, 14 )
color = Color( 0.85, 0.28, 0.3, 1 )
''', encoding="utf-8")
    (root / "Checkpoint.tscn").write_text('''[gd_scene load_steps=3 format=2]

[ext_resource path="res://scripts/Checkpoint.gd" type="Script" id=1]

[sub_resource type="CircleShape2D" id=1]
radius = 20.0

[node name="Checkpoint" type="Area2D"]
script = ExtResource( 1 )

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource( 1 )

[node name="Visual" type="Polygon2D" parent="."]
polygon = PoolVector2Array( -12, 12, 0, -18, 12, 12 )
color = Color( 0.9, 0.8, 0.25, 1 )
''', encoding="utf-8")
    (root / "AbilityPickup.tscn").write_text('''[gd_scene load_steps=3 format=2]

[ext_resource path="res://scripts/AbilityPickup.gd" type="Script" id=1]

[sub_resource type="CircleShape2D" id=1]
radius = 15.0

[node name="AbilityPickup" type="Area2D"]
script = ExtResource( 1 )

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource( 1 )

[node name="Visual" type="Polygon2D" parent="."]
polygon = PoolVector2Array( 0, -14, 12, 0, 0, 14, -12, 0 )
color = Color( 0.3, 0.9, 1, 1 )
''', encoding="utf-8")

    # A Godot EditorScript turns each room's 47-variant 3x3-minimal atlas and mask
    # into a real TileSet + TileMap, then inserts the map over the reference image.
    room_ids = ", ".join('"%s"' % room_id for room_id in room_ids)
    builder = '''tool
extends EditorScript

# Godot 3.x: open this script and press Run in the Script Editor.
# It creates true 47-variant 3x3-minimal TileSets and TileMaps from Level Forge outputs.
const ROOM_IDS = [ROOM_IDS_PLACEHOLDER]
const TILE_SIZE = TILE_SIZE_PLACEHOLDER

func _run():
    for room_id in ROOM_IDS:
        _build_room(room_id)
    print("Soñar2D Generator: generated autotile resources for ", ROOM_IDS.size(), " rooms.")

func _build_room(room_id: String):
    var base = "res://rooms/" + room_id + "/"
    var atlas = load(base + "terrain_autotile_atlas.png")
    var manifest_file = File.new()
    if atlas == null or manifest_file.open(base + "terrain_autotile_manifest.json", File.READ) != OK:
        push_error("Missing autotile atlas/manifest for " + room_id)
        return
    var parsed = JSON.parse(manifest_file.get_as_text())
    manifest_file.close()
    if parsed.error != OK:
        push_error("Invalid autotile manifest for " + room_id)
        return
    var manifest = parsed.result
    var tileset = TileSet.new()
    tileset.create_tile(0)
    tileset.tile_set_name(0, "Generated biome terrain")
    tileset.tile_set_texture(0, atlas)
    var normal_atlas = load(base + "terrain_autotile_normal_atlas.png")
    if normal_atlas != null:
        # Godot 3 TileSet normal maps use X+, Y-, Z+ coordinates.
        tileset.tile_set_normal_map(0, normal_atlas)
    tileset.tile_set_tile_mode(0, TileSet.AUTO_TILE)
    tileset.tile_set_region(0, Rect2(Vector2.ZERO, atlas.get_size()))
    tileset.autotile_set_size(0, Vector2(TILE_SIZE, TILE_SIZE))
    tileset.autotile_set_spacing(0, 0)
    tileset.autotile_set_bitmask_mode(0, TileSet.BITMASK_3X3_MINIMAL)
    var bit_to_coord = {}
    for tile in manifest.tiles:
        var coord = Vector2(int(tile.atlas_x), int(tile.atlas_y))
        var bitmask = int(tile.godot_bitmask)
        tileset.autotile_set_bitmask(0, coord, bitmask)
        bit_to_coord[str(bitmask)] = coord
    var icon = manifest.get("icon_coordinate", [0, 0])
    tileset.autotile_set_icon_coordinate(0, Vector2(int(icon[0]), int(icon[1])))
    var save_error = ResourceSaver.save(base + "TerrainTileset.tres", tileset)
    if save_error != OK:
        push_error("Could not save TileSet for " + room_id)
        return
    var mask = Image.new()
    if mask.load(base + "terrain_mask.png") != OK:
        push_error("Could not load terrain mask for " + room_id)
        return
    mask.lock()
    var tile_map = TileMap.new()
    tile_map.name = "TerrainAutotiles"
    tile_map.cell_size = Vector2(TILE_SIZE, TILE_SIZE)
    tile_map.tile_set = tileset
    tile_map.z_index = 1
    var cols = int(ceil(float(mask.get_width()) / TILE_SIZE))
    var rows = int(ceil(float(mask.get_height()) / TILE_SIZE))
    var occupied = {}
    for y in range(rows):
        for x in range(cols):
            var px = min(mask.get_width() - 1, x * TILE_SIZE + int(TILE_SIZE / 2))
            var py = min(mask.get_height() - 1, y * TILE_SIZE + int(TILE_SIZE / 2))
            if mask.get_pixel(px, py).r > 0.5:
                occupied[str(Vector2(x, y))] = true
    for y in range(rows):
        for x in range(cols):
            if not occupied.has(str(Vector2(x, y))):
                continue
            var edges = ["top", "right", "bottom", "left"]
            var edge_values = [occupied.has(str(Vector2(x, y - 1))), occupied.has(str(Vector2(x + 1, y))), occupied.has(str(Vector2(x, y + 1))), occupied.has(str(Vector2(x - 1, y)))]
            var corner_names = ["top_left", "top_right", "bottom_right", "bottom_left"]
            var corner_offsets = [Vector2(-1, -1), Vector2(1, -1), Vector2(1, 1), Vector2(-1, 1)]
            var adjacent_edges = [[0, 3], [0, 1], [2, 1], [2, 3]]
            var bitmask = 16
            var bit_values = {"top": 2, "right": 32, "bottom": 128, "left": 8, "top_left": 1, "top_right": 4, "bottom_right": 256, "bottom_left": 64}
            for i in range(4):
                if edge_values[i]:
                    bitmask += bit_values[edges[i]]
            for i in range(4):
                if edge_values[adjacent_edges[i][0]] and edge_values[adjacent_edges[i][1]] and occupied.has(str(Vector2(x, y) + corner_offsets[i])):
                    bitmask += bit_values[corner_names[i]]
            var atlas_coord = bit_to_coord.get(str(bitmask), Vector2(int(icon[0]), int(icon[1])))
            tile_map.set_cell(x, y, 0, false, false, false, atlas_coord)
    mask.unlock()
    tile_map.update_bitmask_region()
    var packed = PackedScene.new()
    if packed.pack(tile_map) != OK:
        push_error("Could not pack TileMap for " + room_id)
        return
    if ResourceSaver.save(base + "TerrainTileMap.tscn", packed) != OK:
        push_error("Could not save TileMap for " + room_id)
        return
    _insert_tilemap_into_room(room_id, base + "TerrainTileMap.tscn")

func _insert_tilemap_into_room(room_id: String, tilemap_path: String):
    var room_path = "res://rooms/" + room_id + "/Room.tscn"
    var packed_room = load(room_path)
    var room = packed_room.instance()
    if room.get_node_or_null("TerrainAutotiles") != null:
        var previous = room.get_node("TerrainAutotiles")
        room.remove_child(previous)
        previous.free()
    var tilemap_scene = load(tilemap_path)
    if tilemap_scene == null:
        push_error("Could not load generated TileMap " + tilemap_path)
        return
    var tilemap = tilemap_scene.instance()
    tilemap.name = "TerrainAutotiles"
    room.add_child(tilemap)
    tilemap.set_owner(room)
    var packed = PackedScene.new()
    if packed.pack(room) != OK:
        push_error("Could not pack updated room " + room_id)
        return
    var save_error = ResourceSaver.save(room_path, packed)
    if save_error != OK:
        push_error("Could not update room with autotiles: " + room_id)

'''
    builder = builder.replace("ROOM_IDS_PLACEHOLDER", room_ids).replace("TILE_SIZE_PLACEHOLDER", str(int(tile_size)))
    (scripts / "BuildAutotiles.gd").write_text(builder, encoding="utf-8")

    # Backward-compatible alias explains how to build the new autotile resources.
    (scripts / "BuildTileSet.gd").write_text('''tool
extends EditorScript

func _run():
    print("BuildTileSet.gd is retained for compatibility. Run scripts/BuildAutotiles.gd to build the 47-variant Godot 3.x autotiles.")
''', encoding="utf-8")
