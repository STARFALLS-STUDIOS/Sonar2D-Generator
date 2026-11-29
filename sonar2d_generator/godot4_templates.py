"""Godot 4.x project, scene, gameplay and autotile templates.

Godot 4.0–4.2 uses TileMap with one or more layers. Godot 4.3+ uses the
replacement TileMapLayer node. The two targets share Godot 4 GDScript and
scene serialization, but have separate autotile builder code paths.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


GODOT4_TARGETS = {
    "Godot 4.x (4.0–4.2)": {"feature": "4.0", "tile_api": "TileMap"},
    "Godot 4.x (4.3+)": {"feature": "4.3", "tile_api": "TileMapLayer"},
}


def _packed_vector2(points: list[tuple[float, float]]) -> str:
    values = ", ".join(f"{x:.2f}, {y:.2f}" for x, y in points)
    return f"PackedVector2Array({values})"


def build_room_scene_text(room: Any, width: int, height: int, *, enable_light_shadows: bool = True) -> str:
    """Serialize a Godot 4 room with selective CanvasTexture normals and occluders."""
    bg_path = f"res://rooms/{room.room_id}/background.png"
    opposites = {"right": "left", "left": "right", "up": "down", "down": "up"}
    door_specs = []
    for edge in room.connections:
        direction = edge["direction"]
        if direction == "right": pos, size = (width - 12, height / 2), (24, 96)
        elif direction == "left": pos, size = (12, height / 2), (24, 96)
        elif direction == "up": pos, size = (width / 2, 12), (96, 24)
        else: pos, size = (width / 2, height - 12), (96, 24)
        door_specs.append((direction, edge["to"], opposites[direction], pos, size))

    ext = [
        f'[ext_resource type="Texture2D" path="{bg_path}" id="1"]',
        '[ext_resource type="Script" path="res://scripts/RoomExit.gd" id="2"]',
        '[ext_resource type="Script" path="res://scripts/HazardArea.gd" id="3"]',
        '[ext_resource type="PackedScene" path="res://BasicEnemy.tscn" id="4"]',
        '[ext_resource type="PackedScene" path="res://Checkpoint.tscn" id="5"]',
        '[ext_resource type="PackedScene" path="res://AbilityPickup.tscn" id="6"]',
        '[ext_resource type="Script" path="res://scripts/RoomLighting.gd" id="7"]',
    ]
    sub = []
    next_sub = 1
    for _, _, _, _, size in door_specs:
        sub.append(
            f'[sub_resource type="RectangleShape2D" id="RectangleShape2D_{next_sub}"]\n'
            f'size = Vector2({size[0]:.2f}, {size[1]:.2f})'
        )
        next_sub += 1

    if room.normal_map is not None:
        ext.append(f'[ext_resource type="Texture2D" path="res://rooms/{room.room_id}/background_normal.png" id="8"]')
        sub.append(
            f'[sub_resource type="CanvasTexture" id="CanvasTexture_Background"]\n'
            'diffuse_texture = ExtResource("1")\n'
            'normal_texture = ExtResource("8")'
        )
        background_texture = 'SubResource("CanvasTexture_Background")'
        next_sub += 1
    else:
        background_texture = 'ExtResource("1")'

    occluder_polygons = (room.light_occluder_polygons or []) if enable_light_shadows else []
    occluder_resource_ids = []
    for polygon in occluder_polygons:
        resource_id = f"OccluderPolygon2D_{next_sub}"
        occluder_resource_ids.append(resource_id)
        sub.append(
            f'[sub_resource type="OccluderPolygon2D" id="{resource_id}"]\n'
            f'polygon = {_packed_vector2(polygon)}'
        )
        next_sub += 1

    lines = [f"[gd_scene load_steps={1 + len(ext) + len(sub)} format=3]", "", *ext]
    if sub:
        lines.extend(["", "\n\n".join(sub)])
    lines.extend([
        "", f'[node name="{room.room_id}" type="Node2D"]',
        'script = ExtResource("7")',
        f'dark_room = {str(bool(room.dark_room)).lower()}',
        f'ambient_color = Color({room.ambient_color[0]:.4f}, {room.ambient_color[1]:.4f}, {room.ambient_color[2]:.4f}, {room.ambient_color[3]:.4f})', "",
        '[node name="Background" type="Sprite2D" parent="."]',
        f'texture = {background_texture}', 'centered = false', 'z_index = -2', '',
    ])
    if room.terrain_polygons:
        lines.extend(['[node name="Terrain" type="StaticBody2D" parent="."]', ''])
        for index, polygon in enumerate(room.terrain_polygons, start=1):
            lines.extend([
                f'[node name="Solid_{index:02d}" type="CollisionPolygon2D" parent="Terrain"]',
                f'polygon = {_packed_vector2(polygon)}', '',
            ])
    for index, resource_id in enumerate(occluder_resource_ids, start=1):
        lines.extend([
            f'[node name="LightOccluder_{index:02d}" type="LightOccluder2D" parent="."]',
            f'occluder = SubResource("{resource_id}")', '',
        ])
    if room.hazard_polygons:
        lines.extend([
            '[node name="Hazards" type="Area2D" parent="."]',
            'script = ExtResource("3")', '',
        ])
        for index, polygon in enumerate(room.hazard_polygons, start=1):
            lines.extend([
                f'[node name="Hazard_{index:02d}" type="CollisionPolygon2D" parent="Hazards"]',
                f'polygon = {_packed_vector2(polygon)}', '',
            ])
    sx, sy = room.spawn
    lines.extend([
        '[node name="PlayerSpawn" type="Marker2D" parent="."]',
        f'position = Vector2({sx * width:.2f}, {sy * height:.2f})', '',
    ])
    for index, (direction, target, entry_direction, pos, _) in enumerate(door_specs, start=1):
        name = f"Exit_{direction}_{target}"
        lines.extend([
            f'[node name="{name}" type="Area2D" parent="."]',
            f'position = Vector2({pos[0]:.2f}, {pos[1]:.2f})',
            'script = ExtResource("2")',
            f'target_room = "{target}"',
            f'entry_direction = "{entry_direction}"', '',
            f'[node name="CollisionShape2D" type="CollisionShape2D" parent="{name}"]',
            f'shape = SubResource("RectangleShape2D_{index}")', '',
        ])
    if room.checkpoint:
        lines.extend([
            '[node name="Checkpoint" parent="." instance=ExtResource("5")]',
            f'position = Vector2({sx * width:.2f}, {sy * height:.2f})',
            f'room_id = "{room.room_id}"', '',
        ])
    for index, pickup in enumerate(room.ability_pickups or [], start=1):
        px, py = pickup["position"]
        lines.extend([
            f'[node name="AbilityPickup_{index:02d}" parent="." instance=ExtResource("6")]',
            f'position = Vector2({px * width:.2f}, {py * height:.2f})',
            f'ability_name = "{pickup["ability"]}"', '',
        ])
    for index, enemy in enumerate(room.enemies, start=1):
        ex, ey = enemy["position"]
        lines.extend([
            f'[node name="Enemy_{index:02d}" parent="." instance=ExtResource("4")]',
            f'position = Vector2({ex * width:.2f}, {ey * height:.2f})',
            f'patrol_range = {float(enemy["patrol_range"]):.2f}', '',
        ])
    return "\n".join(lines).rstrip() + "\n"

def build_world_scene_text(
    rooms: list[Any], positions: dict[str, tuple[int, int]], width: int, height: int,
    include_player: bool = True, include_ambient_modulate: bool = False,
) -> str:
    ext = []
    for index, room in enumerate(rooms, start=1):
        ext.append(f'[ext_resource type="PackedScene" path="res://rooms/{room.room_id}/Room.tscn" id="{index}"]')
    next_id = len(rooms) + 1
    player_id = next_id
    if include_player:
        ext.append(f'[ext_resource type="PackedScene" path="res://DemoPlayer.tscn" id="{player_id}"]')
        next_id += 1
    script_id = next_id
    ext.append(f'[ext_resource type="Script" path="res://scripts/World.gd" id="{script_id}"]')
    lines = [f"[gd_scene load_steps={1 + len(ext)} format=3]", "", *ext, ""]
    lines.extend([
        '[node name="World" type="Node2D"]',
        f'script = ExtResource("{script_id}")',
        f'room_width = {width}', f'room_height = {height}', '',
    ])
    if include_ambient_modulate:
        first_color = rooms[0].ambient_color if rooms[0].dark_room else (1.0, 1.0, 1.0, 1.0)
        lines.extend([
            '[node name="AmbientModulate" type="CanvasModulate" parent="."]',
            f'color = Color({first_color[0]:.4f}, {first_color[1]:.4f}, {first_color[2]:.4f}, {first_color[3]:.4f})', '',
        ])
    for index, room in enumerate(rooms, start=1):
        gx, gy = positions[room.room_id]
        lines.extend([
            f'[node name="{room.room_id}" parent="." instance=ExtResource("{index}")]',
            f'position = Vector2({gx * width}, {gy * height})', '',
        ])
    if include_player:
        first = rooms[0]
        gx, gy = positions[first.room_id]
        sx, sy = first.spawn
        lines.extend([
            f'[node name="DemoPlayer" parent="." instance=ExtResource("{player_id}")]',
            f'position = Vector2({gx * width + sx * width:.2f}, {gy * height + sy * height:.2f})', '',
        ])
    return "\n".join(lines).rstrip() + "\n"


def write_runtime_templates(root: Path, room_ids: list[str], width: int, height: int,
                            tile_size: int, target_label: str = "Godot 4.x (4.3+)",
                            enable_torch_light: bool = True, torch_light_radius: float = 260.0,
                            torch_light_energy: float = 1.35, torch_flicker: float = 0.10,
                            enable_light_shadows: bool = True) -> None:
    """Write Godot 4 gameplay scripts/scenes and appropriate autotile builder."""
    scripts = root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)

    (scripts / "DemoPlayer.gd").write_text(r'''extends CharacterBody2D

# Soñar2D Generator starter Metroidvania controller for Godot 4.x.
@export var move_speed: float = 235.0
@export var acceleration: float = 1500.0
@export var friction: float = 1800.0
@export var gravity: float = 1250.0
@export var jump_velocity: float = 430.0
@export var wall_jump_velocity: Vector2 = Vector2(300.0, -410.0)
@export var dash_speed: float = 520.0
@export var dash_duration: float = 0.16
@export var max_health: int = 5
@export var max_air_jumps: int = 1
@export var attack_damage: int = 1

var health: int = 5
var air_jumps_left: int = 1
var coyote_timer: float = 0.0
var jump_buffer_timer: float = 0.0
var dash_timer: float = 0.0
var invulnerability_timer: float = 0.0
var attack_timer: float = 0.0
var facing: int = 1
var dash_unlocked: bool = false
var wall_jump_unlocked: bool = false
var double_jump_unlocked: bool = false
var checkpoint_position: Vector2 = Vector2.ZERO
var checkpoint_room: String = ""
var current_room: String = ""
var abilities: Dictionary = {"dash": false, "double_jump": false, "wall_jump": false}

func _ready() -> void:
    add_to_group("player")
    health = max_health
    air_jumps_left = max_air_jumps
    checkpoint_position = global_position
    _ensure_input_actions()

func _ensure_input_actions() -> void:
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

func _bind_key(action_name: String, key_code: Key) -> void:
    if not InputMap.has_action(action_name):
        InputMap.add_action(action_name)
    for event in InputMap.action_get_events(action_name):
        if event is InputEventKey and event.keycode == key_code:
            return
    var key_event := InputEventKey.new()
    key_event.keycode = key_code
    InputMap.action_add_event(action_name, key_event)

func _physics_process(delta: float) -> void:
    if Input.is_action_just_pressed("toggle_torch"):
        toggle_torch()
    invulnerability_timer = maxf(0.0, invulnerability_timer - delta)
    attack_timer = maxf(0.0, attack_timer - delta)
    jump_buffer_timer = maxf(0.0, jump_buffer_timer - delta)
    coyote_timer = 0.11 if is_on_floor() else maxf(0.0, coyote_timer - delta)
    if is_on_floor():
        air_jumps_left = max_air_jumps
    if Input.is_action_just_pressed("jump"):
        jump_buffer_timer = 0.14
    var axis := Input.get_axis("move_left", "move_right")
    if absf(axis) > 0.01:
        facing = 1 if axis > 0.0 else -1
        velocity.x = move_toward(velocity.x, axis * move_speed, acceleration * delta)
    else:
        velocity.x = move_toward(velocity.x, 0.0, friction * delta)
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
                facing = int(signf(velocity.x))
                jump_buffer_timer = 0.0
            elif air_jumps_left > 0 and double_jump_unlocked:
                velocity.y = -jump_velocity * 0.92
                air_jumps_left -= 1
                jump_buffer_timer = 0.0
        if Input.is_action_just_pressed("dash") and dash_unlocked:
            dash_timer = dash_duration
            velocity = Vector2(float(facing) * dash_speed, 0.0)
    var torch := get_node_or_null("Torch") as Node2D
    if torch != null:
        torch.position.x = absf(torch.position.x) * float(facing)
    move_and_slide()
    if Input.is_action_just_pressed("attack"):
        attack()
    if Input.is_action_just_pressed("interact"):
        interact()

func toggle_torch() -> void:
    var torch := get_node_or_null("Torch") as Node2D
    if torch != null:
        torch.visible = not torch.visible

func attack() -> void:
    if attack_timer > 0.0:
        return
    attack_timer = 0.28
    var attack_area := get_node_or_null("AttackArea") as Area2D
    if attack_area == null:
        return
    attack_area.position.x = absf(attack_area.position.x) * float(facing)
    for body in attack_area.get_overlapping_bodies():
        if body != self and body.has_method("take_damage"):
            body.call("take_damage", attack_damage, Vector2(facing, -0.25))

func take_damage(amount: int = 1, knockback: Vector2 = Vector2.ZERO) -> void:
    if invulnerability_timer > 0.0:
        return
    health -= amount
    invulnerability_timer = 0.75
    velocity += knockback * 180.0
    if health <= 0:
        respawn()

func heal(amount: int = 1) -> void:
    health = mini(max_health, health + amount)

func unlock_ability(ability_name: String) -> void:
    abilities[ability_name] = true
    if ability_name == "dash":
        dash_unlocked = true
    elif ability_name == "double_jump":
        double_jump_unlocked = true
    elif ability_name == "wall_jump":
        wall_jump_unlocked = true

func set_checkpoint(position_in_world: Vector2, room_id: String = "") -> void:
    checkpoint_position = position_in_world
    checkpoint_room = room_id

func respawn() -> void:
    health = max_health
    velocity = Vector2.ZERO
    global_position = checkpoint_position
    invulnerability_timer = 1.0

func interact() -> void:
    for area in get_tree().get_nodes_in_group("interactables"):
        if area is Node2D and area.global_position.distance_to(global_position) < 72.0 and area.has_method("activate"):
            area.call("activate", self)
''', encoding="utf-8")

    (scripts / "World.gd").write_text(r'''extends Node2D

@export var room_width: int = 960
@export var room_height: int = 540
var transition_locked: bool = false
@onready var player: CharacterBody2D = get_node_or_null("DemoPlayer") as CharacterBody2D
@onready var ambient_modulate: CanvasModulate = get_node_or_null("AmbientModulate") as CanvasModulate

func _ready() -> void:
    if player != null:
        for room in get_children():
            if room == player:
                continue
            var marker := room.get_node_or_null("PlayerSpawn") as Marker2D
            if marker != null and str(player.get("current_room")).is_empty():
                player.set("current_room", room.name)
                player.call("set_checkpoint", marker.global_position, room.name)
                _apply_room_ambient(room.name)
                break

func _apply_room_ambient(room_id: String) -> void:
    if ambient_modulate == null:
        return
    var room := get_node_or_null(room_id) as Node
    if room == null:
        ambient_modulate.color = Color.WHITE
        return
    if bool(room.get("dark_room")):
        ambient_modulate.color = room.get("ambient_color")
    else:
        ambient_modulate.color = Color.WHITE

func transition_player(body: CharacterBody2D, target_room: String, entry_direction: String) -> void:
    if transition_locked or body != player:
        return
    var target := get_node_or_null(target_room) as Node2D
    if target == null:
        push_warning("Missing target room: " + target_room)
        return
    transition_locked = true
    var margin := 42.0
    var local_position := Vector2(room_width * 0.5, room_height * 0.5)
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
    body.set("current_room", target_room)
    _apply_room_ambient(target_room)
    await get_tree().create_timer(0.15).timeout
    transition_locked = false

func set_player_checkpoint(room_id: String, local_position: Vector2) -> void:
    if player == null:
        return
    var room := get_node_or_null(room_id) as Node2D
    if room != null:
        player.call("set_checkpoint", room.global_position + local_position, room_id)
''', encoding="utf-8")


    (scripts / "RoomLighting.gd").write_text(r'''extends Node2D

@export var dark_room: bool = false
@export var ambient_color: Color = Color(1.0, 1.0, 1.0, 1.0)
''', encoding="utf-8")

    (scripts / "TorchFlicker.gd").write_text(r'''extends PointLight2D

@export var base_energy: float = 1.35
@export var base_texture_scale: float = 2.0
@export_range(0.0, 0.5) var flicker_amount: float = 0.10
var phase: float = 0.0

func _process(delta: float) -> void:
    phase += delta
    var wave := sin(phase * 8.7) * 0.55 + sin(phase * 17.3) * 0.30 + sin(phase * 3.1) * 0.15
    energy = base_energy * (1.0 + wave * flicker_amount)
    texture_scale = base_texture_scale * (1.0 + wave * flicker_amount * 0.45)
''', encoding="utf-8")

    (scripts / "RoomExit.gd").write_text(r'''extends Area2D

@export var target_room: String = ""
@export_enum("left", "right", "up", "down") var entry_direction: String = "left"

func _ready() -> void:
    add_to_group("room_exits")
    body_entered.connect(_on_body_entered)

func _on_body_entered(body: Node2D) -> void:
    if not body.is_in_group("player") or target_room.is_empty():
        return
    var world := get_tree().current_scene
    if world != null and world.has_method("transition_player") and body is CharacterBody2D:
        world.call("transition_player", body, target_room, entry_direction)
''', encoding="utf-8")

    (scripts / "HazardArea.gd").write_text(r'''extends Area2D

@export var damage: int = 1
@export var instant_kill: bool = false
@export var knockback: Vector2 = Vector2(0, -180)

func _ready() -> void:
    body_entered.connect(_on_body_entered)

func _on_body_entered(body: Node2D) -> void:
    if body.is_in_group("player"):
        if instant_kill:
            body.call("take_damage", 9999, knockback)
        elif body.has_method("take_damage"):
            body.call("take_damage", damage, knockback)
''', encoding="utf-8")

    (scripts / "BasicEnemy.gd").write_text(r'''extends CharacterBody2D

@export var patrol_range: float = 120.0
@export var speed: float = 72.0
@export var max_health: int = 3
@export var contact_damage: int = 1
var health: int = 3
var direction: float = -1.0
var start_x: float = 0.0
@export var gravity: float = 1100.0

func _ready() -> void:
    health = max_health
    start_x = position.x
    add_to_group("enemies")

func _physics_process(delta: float) -> void:
    velocity.y += gravity * delta
    velocity.x = direction * speed
    if position.x < start_x - patrol_range:
        direction = 1.0
    elif position.x > start_x + patrol_range:
        direction = -1.0
    move_and_slide()
    for index in range(get_slide_collision_count()):
        var collision := get_slide_collision(index)
        var collider := collision.get_collider() as Node
        if collider != null and collider.is_in_group("player") and collider.has_method("take_damage"):
            collider.call("take_damage", contact_damage, Vector2(direction, -0.5))

func take_damage(amount: int = 1, knockback: Vector2 = Vector2.ZERO) -> void:
    health -= amount
    if absf(knockback.x) > 0.01:
        direction = -signf(knockback.x)
    if health <= 0:
        queue_free()
''', encoding="utf-8")

    (scripts / "Checkpoint.gd").write_text(r'''extends Area2D

@export var room_id: String = ""
var activated: bool = false

func _ready() -> void:
    add_to_group("checkpoints")
    body_entered.connect(_on_body_entered)

func _on_body_entered(body: Node2D) -> void:
    if activated or not body.is_in_group("player"):
        return
    activated = true
    var world := get_tree().current_scene
    if world != null and world.has_method("set_player_checkpoint"):
        world.call("set_player_checkpoint", room_id, position)
''', encoding="utf-8")

    (scripts / "AbilityPickup.gd").write_text(r'''extends Area2D

@export_enum("dash", "double_jump", "wall_jump") var ability_name: String = "dash"

func _ready() -> void:
    add_to_group("ability_pickups")
    body_entered.connect(_on_body_entered)

func _on_body_entered(body: Node2D) -> void:
    if body.is_in_group("player") and body.has_method("unlock_ability"):
        body.call("unlock_ability", ability_name)
        queue_free()
''', encoding="utf-8")

    # Godot 4 project configuration; feature tag is chosen for the requested minor range.
    feature = GODOT4_TARGETS.get(target_label, GODOT4_TARGETS["Godot 4.x (4.3+)"])["feature"]
    project = f'''config_version=5

[application]
config/name="Soñar2D Generator Level Forge Export (Godot 4)"
run/main_scene="res://World.tscn"
config/features=PackedStringArray("{feature}", "GL Compatibility")

[display]
window/size/viewport_width={min(1920, width)}
window/size/viewport_height={min(1080, height)}
window/size/window_width_override={min(1920, width)}
window/size/window_height_override={min(1080, height)}

[rendering]
renderer/rendering_method="gl_compatibility"
renderer/rendering_method.mobile="gl_compatibility"
textures/default_filters/use_nearest_mipmap_filter=false
environment/defaults/default_clear_color=Color(0.04, 0.05, 0.08, 1)

'''
    (root / "project.godot").write_text(project, encoding="utf-8")

    # Reusable starter scenes.
    (root / "DemoPlayer.tscn").write_text(f'''[gd_scene load_steps=6 format=3]

[ext_resource type="Script" path="res://scripts/DemoPlayer.gd" id="1"]
[ext_resource type="PackedScene" path="res://TorchLight.tscn" id="2"]

[sub_resource type="RectangleShape2D" id="RectangleShape2D_player"]
size = Vector2(20, 40)

[sub_resource type="RectangleShape2D" id="RectangleShape2D_attack"]
size = Vector2(56, 32)

[node name="DemoPlayer" type="CharacterBody2D"]
collision_layer = 1
collision_mask = 3
script = ExtResource("1")

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource("RectangleShape2D_player")

[node name="PlaceholderVisual" type="Polygon2D" parent="."]
polygon = PackedVector2Array(-8, -20, 8, -20, 10, 18, -10, 18)
color = Color(0.25, 0.85, 0.72, 1)

[node name="AttackArea" type="Area2D" parent="."]
position = Vector2(22, 0)
collision_layer = 0
collision_mask = 2
monitoring = true

[node name="CollisionShape2D" type="CollisionShape2D" parent="AttackArea"]
shape = SubResource("RectangleShape2D_attack")

[node name="Camera2D" type="Camera2D" parent="."]
enabled = true

[node name="Torch" parent="." instance=ExtResource("2")]
position = Vector2(18, -12)
visible = {str(bool(enable_torch_light)).lower()}
''', encoding="utf-8")

    (root / "TorchLight.tscn").write_text(f'''[gd_scene load_steps=3 format=3]

[ext_resource type="Texture2D" path="res://lights/torch_radial.png" id="1"]
[ext_resource type="Script" path="res://scripts/TorchFlicker.gd" id="2"]

[node name="TorchLight" type="Node2D"]

[node name="PointLight" type="PointLight2D" parent="."]
texture = ExtResource("1")
texture_scale = {float(torch_light_radius) / 128.0:.4f}
energy = {float(torch_light_energy):.4f}
color = Color(1.0, 0.66, 0.36, 1.0)
height = 92.0
shadow_enabled = {str(bool(enable_light_shadows)).lower()}
script = ExtResource("2")
base_energy = {float(torch_light_energy):.4f}
base_texture_scale = {float(torch_light_radius) / 128.0:.4f}
flicker_amount = {float(torch_flicker):.4f}
''', encoding="utf-8")

    (root / "BasicEnemy.tscn").write_text('''[gd_scene load_steps=3 format=3]

[ext_resource type="Script" path="res://scripts/BasicEnemy.gd" id="1"]

[sub_resource type="RectangleShape2D" id="RectangleShape2D_enemy"]
size = Vector2(26, 30)

[node name="BasicEnemy" type="CharacterBody2D"]
collision_layer = 2
collision_mask = 3
script = ExtResource("1")

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource("RectangleShape2D_enemy")

[node name="Visual" type="Polygon2D" parent="."]
polygon = PackedVector2Array(-12, -14, 12, -14, 13, 14, -13, 14)
color = Color(0.85, 0.28, 0.3, 1)
''', encoding="utf-8")

    (root / "Checkpoint.tscn").write_text('''[gd_scene load_steps=3 format=3]

[ext_resource type="Script" path="res://scripts/Checkpoint.gd" id="1"]

[sub_resource type="CircleShape2D" id="CircleShape2D_checkpoint"]
radius = 20.0

[node name="Checkpoint" type="Area2D"]
script = ExtResource("1")

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource("CircleShape2D_checkpoint")

[node name="Visual" type="Polygon2D" parent="."]
polygon = PackedVector2Array(-12, 12, 0, -18, 12, 12)
color = Color(0.9, 0.8, 0.25, 1)
''', encoding="utf-8")

    (root / "AbilityPickup.tscn").write_text('''[gd_scene load_steps=3 format=3]

[ext_resource type="Script" path="res://scripts/AbilityPickup.gd" id="1"]

[sub_resource type="CircleShape2D" id="CircleShape2D_pickup"]
radius = 15.0

[node name="AbilityPickup" type="Area2D"]
script = ExtResource("1")

[node name="CollisionShape2D" type="CollisionShape2D" parent="."]
shape = SubResource("CircleShape2D_pickup")

[node name="Visual" type="Polygon2D" parent="."]
polygon = PackedVector2Array(0, -14, 12, 0, 0, 14, -12, 0)
color = Color(0.3, 0.9, 1, 1)
''', encoding="utf-8")

    if target_label == "Godot 4.x (4.0–4.2)":
        builder = _autotile_builder_tilemap(room_ids, tile_size)
    else:
        builder = _autotile_builder_tilemaplayer(room_ids, tile_size)
    (scripts / "BuildAutotiles.gd").write_text(builder, encoding="utf-8")


def _autotile_builder_common(room_ids: list[str], tile_size: int) -> str:
    # The 3x3-minimal atlas is produced by the Python pipeline. Here we assign
    # Godot 4 terrain peering bits to the 47 atlas cells and fill the room mask.
    ids = ", ".join('"%s"' % rid for rid in room_ids)
    return f'''@tool
extends EditorScript

const ROOM_IDS: Array[String] = [{ids}]
const TILE_SIZE: int = {int(tile_size)}
const PEERING = {{
    "right": TileSet.CELL_NEIGHBOR_RIGHT_SIDE,
    "top_right": TileSet.CELL_NEIGHBOR_TOP_RIGHT_CORNER,
    "bottom_right": TileSet.CELL_NEIGHBOR_BOTTOM_RIGHT_CORNER,
    "bottom": TileSet.CELL_NEIGHBOR_BOTTOM_SIDE,
    "bottom_left": TileSet.CELL_NEIGHBOR_BOTTOM_LEFT_CORNER,
    "left": TileSet.CELL_NEIGHBOR_LEFT_SIDE,
    "top_left": TileSet.CELL_NEIGHBOR_TOP_LEFT_CORNER,
    "top": TileSet.CELL_NEIGHBOR_TOP_SIDE,
}}

func _run() -> void:
    for room_id in ROOM_IDS:
        _build_room(room_id)
    print("Soñar2D Generator: generated Godot 4 autotiles for ", ROOM_IDS.size(), " rooms.")

func _build_room(room_id: String) -> void:
    var base := "res://rooms/" + room_id + "/"
    var atlas := load(base + "terrain_autotile_atlas.png") as Texture2D
    var manifest_path := base + "terrain_autotile_manifest.json"
    if atlas == null or not FileAccess.file_exists(manifest_path):
        push_error("Missing autotile atlas/manifest for " + room_id)
        return
    var parsed = JSON.parse_string(FileAccess.get_file_as_string(manifest_path))
    if typeof(parsed) != TYPE_DICTIONARY:
        push_error("Invalid autotile manifest for " + room_id)
        return

    var tileset := TileSet.new()
    tileset.tile_size = Vector2i(TILE_SIZE, TILE_SIZE)
    tileset.add_terrain_set()
    tileset.set_terrain_set_mode(0, TileSet.TERRAIN_MODE_MATCH_CORNERS_AND_SIDES)
    tileset.add_terrain(0)
    tileset.set_terrain_name(0, 0, "Biome terrain")
    tileset.set_terrain_color(0, 0, Color(0.25, 0.85, 0.55, 1.0))

    var source := TileSetAtlasSource.new()
    var normal_atlas := load(base + "terrain_autotile_normal_atlas.png") as Texture2D
    if normal_atlas != null:
        var canvas_texture := CanvasTexture.new()
        canvas_texture.diffuse_texture = atlas
        canvas_texture.normal_texture = normal_atlas
        source.texture = canvas_texture
    else:
        source.texture = atlas
    source.texture_region_size = Vector2i(TILE_SIZE, TILE_SIZE)
    for tile in parsed.get("tiles", []):
        var coords := Vector2i(int(tile["atlas_x"]), int(tile["atlas_y"]))
        source.create_tile(coords)
        var data := source.get_tile_data(coords, 0)
        data.terrain_set = 0
        data.terrain = 0
        var bindings: Array = tile.get("bindings", [])
        for binding in PEERING.keys():
            data.set_terrain_peering_bit(PEERING[binding], 0 if binding in bindings else -1)
    var source_id := tileset.add_source(source)
    var tileset_error := ResourceSaver.save(tileset, base + "TerrainTileset.tres")
    if tileset_error != OK:
        push_error("Could not save TileSet for " + room_id)
        return

    var mask := Image.load_from_file(base + "terrain_mask.png")
    if mask == null or mask.is_empty():
        push_error("Could not load terrain mask for " + room_id)
        return
    var cells: Array[Vector2i] = []
    var columns := int(ceil(float(mask.get_width()) / float(TILE_SIZE)))
    var rows := int(ceil(float(mask.get_height()) / float(TILE_SIZE)))
    for y in range(rows):
        for x in range(columns):
            var px := mini(mask.get_width() - 1, x * TILE_SIZE + int(TILE_SIZE / 2))
            var py := mini(mask.get_height() - 1, y * TILE_SIZE + int(TILE_SIZE / 2))
            if mask.get_pixel(px, py).r > 0.5:
                cells.append(Vector2i(x, y))
    _create_and_insert_tilemap(room_id, base, tileset, source_id, cells)

func _create_and_insert_tilemap(room_id: String, base: String, tileset: TileSet, source_id: int, cells: Array[Vector2i]) -> void:
    pass # API-specific builder replaces this function.
'''


def _autotile_builder_tilemaplayer(room_ids: list[str], tile_size: int) -> str:
    script = _autotile_builder_common(room_ids, tile_size)
    script = script.replace(
        '    pass # API-specific builder replaces this function.',
        '''    var layer := TileMapLayer.new()
    layer.name = "TerrainAutotiles"
    layer.tile_set = tileset
    layer.z_index = 1
    if not cells.is_empty():
        layer.set_cells_terrain_connect(cells, 0, 0)
    _save_tilemap_scene_and_insert(room_id, base, layer)

func _save_tilemap_scene_and_insert(room_id: String, base: String, layer: TileMapLayer) -> void:
    var tile_pack := PackedScene.new()
    if tile_pack.pack(layer) != OK or ResourceSaver.save(tile_pack, base + "TerrainTileMap.tscn") != OK:
        push_error("Could not save TileMapLayer scene for " + room_id)
        return
    var room_path := base + "Room.tscn"
    var room_pack := load(room_path) as PackedScene
    if room_pack == null:
        push_error("Could not load room scene for " + room_id)
        return
    var room := room_pack.instantiate()
    var tile_instance := tile_pack.instantiate()
    room.add_child(tile_instance)
    tile_instance.owner = room
    var updated_room := PackedScene.new()
    if updated_room.pack(room) != OK or ResourceSaver.save(updated_room, room_path) != OK:
        push_error("Could not update room scene with TileMapLayer for " + room_id)
        return
    print("Built TileMapLayer for ", room_id)'''
    )
    return script


def _autotile_builder_tilemap(room_ids: list[str], tile_size: int) -> str:
    script = _autotile_builder_common(room_ids, tile_size)
    script = script.replace(
        '    pass # API-specific builder replaces this function.',
        '''    var tile_map := TileMap.new()
    tile_map.name = "TerrainAutotiles"
    tile_map.tile_set = tileset
    tile_map.z_index = 1
    if not cells.is_empty():
        tile_map.set_cells_terrain_connect(0, cells, 0, 0)
    _save_tilemap_scene_and_insert(room_id, base, tile_map)

func _save_tilemap_scene_and_insert(room_id: String, base: String, tile_map: TileMap) -> void:
    var tile_pack := PackedScene.new()
    if tile_pack.pack(tile_map) != OK or ResourceSaver.save(tile_pack, base + "TerrainTileMap.tscn") != OK:
        push_error("Could not save TileMap scene for " + room_id)
        return
    var room_path := base + "Room.tscn"
    var room_pack := load(room_path) as PackedScene
    if room_pack == null:
        push_error("Could not load room scene for " + room_id)
        return
    var room := room_pack.instantiate()
    var tile_instance := tile_pack.instantiate()
    room.add_child(tile_instance)
    tile_instance.owner = room
    var updated_room := PackedScene.new()
    if updated_room.pack(room) != OK or ResourceSaver.save(updated_room, room_path) != OK:
        push_error("Could not update room scene with TileMap for " + room_id)
        return
    print("Built TileMap for ", room_id)'''
    )
    return script
