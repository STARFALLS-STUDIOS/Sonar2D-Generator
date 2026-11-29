# Importing a Level Forge project into Godot 3.x

Level Forge targets Godot 3.5/3.6 and creates `.tscn`, `.gd`, `project.godot`, room backgrounds, collision polygons and per-room autotile assets.

## Import and run

1. Extract the generated Godot project ZIP.
2. In Godot 3.5/3.6 choose **Import** and select the extracted folder containing `project.godot`.
3. Open `World.tscn` and run the project. The generated placeholder player uses A/D or arrow keys to move, Space to jump, Shift to dash, J to attack and E to interact. Replace its placeholder art with your character sprite/animation.
4. The initial room has a `PlayerSpawn` marker. Room exits use `RoomExit.gd` and `World.gd` to transfer the player to connected rooms.
5. Hazards are `Area2D` nodes that call `take_damage` on bodies in the `player` group. Enemy patrols are instances of `BasicEnemy.tscn`.

## Build and insert the autotiles

The Python stage writes each room's `terrain_autotile_atlas.png`, `terrain_autotile_manifest.json` and `terrain_mask.png`. To create the real Godot TileSet/TileMap resources:

1. In the imported Godot project open `scripts/BuildAutotiles.gd` in the Script Editor.
2. Press **Run** in the Script Editor (or use the EditorScript run shortcut shown by your Godot build).
3. The script builds a 3x3-minimal 47-variant `TileSet` for each room, derives occupied tile cells from the mask, writes `TerrainTileset.tres` and `TerrainTileMap.tscn`, then instances the TileMap into the `Room.tscn`.
4. Save/reopen the room scene if the FileSystem dock has not refreshed. Review the generated atlas visually and adjust its tile texture, z-order and palette for your art direction.

The generated TileMap is primarily the terrain visual layer. The room's `StaticBody2D` / `CollisionPolygon2D` geometry remains the authoritative collision because rounded/transparent tile silhouettes do not describe every sloped or pixel-perfect platform edge.

## Collision and semantic masks

- The green overview represents candidate solid terrain.
- A painted first-room terrain mask becomes collision polygons.
- For other rooms, DPT semantic candidates are used when enabled and available. If disabled or empty, normalized `terrain_polygons` from the room graph JSON are used (default bottom floor).
- The DPT mask is not guaranteed to match game collision. Inspect narrow ledges, platform undersides, slopes, background murals and pits.
- Hazard masks or `hazard_polygons` become `Area2D` regions. The generated `HazardArea.gd` script damages the player group; edit `damage` and `instant_kill` per hazard as needed.

## Generated gameplay controls

| Input | Action |
|---|---|
| A / Left | Move left |
| D / Right | Move right |
| Space | Jump / double jump / wall jump |
| Shift | Dash |
| J | Melee attack area |
| E | Interact with nearby interactable nodes |

The starter player supports health, damage, invulnerability, dash, double jump, wall jump, coyote time, jump buffering and checkpoint respawn. The basic enemy patrols horizontally, contacts the player and accepts `take_damage`. Checkpoint and ability pickups are optional room graph entries. The framework is intentionally small and meant to be customized; it is not a complete game UI, inventory/quest/save/boss system.

## Room graph editing

Open `LevelGraph.json` for the normalized room list and directional edges. Open `level_manifest.json` for normalized terrain/hazard polygons and gameplay settings. The JSON input format and 64-room cap are documented in `LEVEL_FORGE.md`. If a room graph is disconnected or uses conflicting coordinates, inspect `LevelValidation.json` before shipping.

## 64-room performance

A 64-room world is generated as one `World.tscn` with all room scenes instanced. This is useful for layout prototyping and smaller rooms. For production levels with extensive particles, enemies or large backgrounds, implement room streaming or divide the level into several world scenes; the exporter does not yet implement streaming/visibility-based unload.


## Dark rooms, torch lighting and normal maps

The generated player has a warm `Light2D` torch at local offset `(18, -12)`. Press **T** to toggle it; the offset moves to the side the player faces. Rooms marked `dark_room: true` receive their `ambient_color` through a world `CanvasModulate`, and the ambient tint changes on room transitions. `Room.tscn` assigns selected normals directly through `Sprite.normal_map`, and optional `LightOccluder2D` nodes cast torch shadows. The autotile EditorScript uses `TileSet.tile_set_normal_map()` when `terrain_autotile_normal_atlas.png` exists. Godot 3 expects X+, Y-, Z+ normal directions, so the exporter flips the green channel from the internal X+, Y+, Z+ representation.

See [`LIGHTING_AND_NORMAL_MAPS.md`](LIGHTING_AND_NORMAL_MAPS.md) for the room JSON fields, normal-map painting workflow, torch settings and rendering limitations.
