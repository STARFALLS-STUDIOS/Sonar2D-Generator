# Importing a Level Forge project into Godot 4.x

Level Forge supports three export targets:

- **Godot 4.0–4.2:** the exporter builds the terrain painter with the Godot 4 `TileMap` terrain API. `TileMap` is still the supported multi-layer node in this range.
- **Godot 4.3 and newer:** the exporter uses `TileMapLayer`, the replacement for the deprecated `TileMap` node.
- **Godot 3.5/3.6:** use the separate `Godot 3.x (3.5/3.6)` export target and follow `GODOT3_IMPORT.md`.

Do not select a 4.3+ export for a 4.0–4.2 editor. Select the matching minor-version range in Level Forge before exporting.

## Import and run

1. Extract the generated Godot project ZIP.
2. Open the Godot Project Manager, choose **Import**, and select the extracted folder containing `project.godot`.
3. Open `World.tscn` and run the project. The placeholder player uses A/D or arrow keys to move, Space to jump, Shift to dash, J to attack and E to interact.
4. Replace the placeholder player/enemy Polygon2D visuals with your own Soñar2D Generator sprite sheets and animation controllers.
5. Room exits transfer the player to connected room instances. Hazards, enemies, checkpoints and ability pickups are editable scenes/scripts.

## Build and insert the autotiles

The Python exporter writes `terrain_autotile_atlas.png`, `terrain_autotile_manifest.json` and `terrain_mask.png` per room. Godot 4 stores terrain connectivity on atlas `TileData` using terrain peering bits.

1. Import the project and wait for the FileSystem scan to finish.
2. Open `scripts/BuildAutotiles.gd` in the Script Editor.
3. Run it as an `EditorScript` from the Script Editor.
4. It builds `TerrainTileset.tres` and `TerrainTileMap.tscn` for each room, then instances the generated terrain node into that room's `Room.tscn`.
5. Save the project and inspect several edge/corner transitions in the TileMap editor.

For **Godot 4.0–4.2**, the builder creates a `TileMap` node and places cells with `set_cells_terrain_connect(0, cells, 0, 0)`.

For **Godot 4.3+**, the builder creates a `TileMapLayer` node and places cells with `set_cells_terrain_connect(cells, 0, 0)`. Godot 4.3 moved TileMap layers to individual nodes; TileMap is deprecated in favor of multiple TileMapLayer nodes.

The generated TileMap/TileMapLayer is the terrain visual layer. The room's `StaticBody2D` and `CollisionPolygon2D` remain authoritative collision geometry, avoiding duplicate tile collisions.

## Collision and semantic masks

- A painted terrain mask becomes room collision polygons.
- DPT ADE20K semantic output is only a suggested terrain mask. Inspect ledges, slopes, thin platforms, pits and decorative surfaces.
- Hazard masks become `Area2D` regions that call `take_damage` on bodies in the `player` group.
- Spawn points are checked against terrain masks and adjusted when a spawn falls inside a solid pixel region.

## Starter gameplay controls

| Input | Action |
|---|---|
| A / Left | Move left |
| D / Right | Move right |
| Space | Jump / double jump / wall jump |
| Shift | Dash (after unlocking) |
| J | Melee attack area |
| E | Interact with nearby interactables |

The placeholder controller includes acceleration/friction, gravity, coyote time, jump buffering, double jump, wall jump, dash, health, invulnerability, checkpoint respawn and a melee hit area. Basic enemies patrol and accept `take_damage`. The template is a playable starting point, not a complete commercial game with bosses, inventory, quests, save slots, dialogue or production UI.

## Room graph and large levels

`LevelGraph.json` stores normalized room metadata and room connections. `level_manifest.json` stores terrain/hazard polygons, room placement, gameplay entries and the target engine. Up to 64 rooms and 256 connections are supported. The exporter places all room instances in one `World.tscn`; for a large production world, implement scene streaming or divide the map into multiple world scenes.

## Runtime verification

The exporter performs structural tests on the generated project files. Before shipping, open the generated ZIP in the exact Godot minor version selected in Level Forge, run `BuildAutotiles.gd`, and press Play. This package's automated tests do not replace an actual editor/runtime import test.


## Dark rooms, torch lighting and normal maps

The generated player has a warm `PointLight2D` torch at local offset `(18, -12)`. Press **T** to toggle it; the offset moves to the side the player faces. Rooms marked `dark_room: true` receive their `ambient_color` through a world `CanvasModulate`, and the ambient tint changes on room transitions. `Room.tscn` pairs the diffuse and normal maps in a Godot 4 `CanvasTexture`, and optional `LightOccluder2D` nodes cast torch shadows. The autotile EditorScript assigns the diffuse and normal atlas through a `CanvasTexture` when `terrain_autotile_normal_atlas.png` exists. Godot 4 uses the X+, Y+, Z+ normal-map convention.

See [`LIGHTING_AND_NORMAL_MAPS.md`](LIGHTING_AND_NORMAL_MAPS.md) for the room JSON fields, normal-map painting workflow, torch settings and rendering limitations.
