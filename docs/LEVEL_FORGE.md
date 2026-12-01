# Level Forge — AI-assisted 2D Metroidvania world generation (v0.24.1)

Level Forge converts one or more **biome/style references** into an editable multi-room Godot 3.x or Godot 4.x platformer project. v0.24 supports **1–64 rooms per project**, up to 64 style references and up to 256 directional room connections. References are style anchors—not a requirement to provide a finished image for every room. The default workflow designs a room graph, generates a seed chamber, and then extends connected neighbors from the generated rooms using masked AI inpainting.

The generator intentionally separates **art direction**, **semantic suggestions**, and **authoritative collision geometry**. AI may invent visual details and propose likely floor pixels, but the user remains able to inspect and edit collision masks and room connectivity.

## Feature overview

| Feature | What it does | Runtime / output |
|---|---|---|
| Biome/style profile | Analyzes reference palette, luminance and shared notes; creates a common biome prompt and stable style constraints | CPU profile; no manual room-by-room prompting required |
| Connected AI room extension | Generates a seed room from a style reference, then follows the room graph and outpaints each neighbor from the updated parent room through a feathered shared seam | Local Diffusers img2img + inpainting models; deterministic per-room seeds |
| Independent room variations | Optional alternate strategy that makes separate reference-conditioned img2img variations rather than spatially connected outpainting | Local Diffusers img2img |
| Semantic platform proposals | DPT ADE20K labels pixels and proposes floor/ground/grass/stone/road/bridge-like areas | Optional CUDA inference; editable magenta mask |
| Terrain editor | Paint the first room's collision mask; every other room can use semantic candidates or normalized polygons | Pillow / OpenCV |
| Seamless autotiles | Generates a periodic base texture and 47 alpha-shaped 3x3-minimal connectivity variants | Per-room atlas + Godot EditorScript creates TileSet / TileMap |
| Room graph | Validates unique IDs, directional connections, connected components and grid overlaps | Up to 64 rooms / 256 edges |
| Starter gameplay | Character movement, jump buffer, coyote time, double jump, wall jump, dash, attack, health, enemy patrol, hazards, checkpoints, ability pickups and room transition triggers | Engine-specific Godot 3.x / 4.x GDScript templates |
| Selective 2D lighting | Per-room dark ambient settings, player torch with flicker, light occluders, selective room-background normals and optional autotile normal atlases | Godot 3 Light2D / Godot 4 PointLight2D + CanvasTexture |
| Godot export | Room backgrounds, collision polygons, hazards, tile atlases, normal atlases, scene graph, gameplay scripts, preview and validation JSON | ZIP project folder |

## Colab workflow

1. Upload a primary image that establishes the **biome, art style, palette, lighting and material language**. Add up to 63 optional references for additional visual motifs. You do not need a separate finished room image for each output room.
2. Choose 1–64 rooms. Leave the room graph blank to use a curated connected Metroidvania layout with distinct entrances, passages, groves, vertical shafts, hazards, shrines and landmarks. Edit the graph only when you need custom topology, coordinates, special connections or gameplay placement.
3. Enter optional biome notes. Example: `rainy alien blue-bamboo forest, wet basalt platforms, cyan bioluminescent moss, distant fungal cliffs, layered mist, heavy rainfall`. Level Forge combines these notes with the reference palette to form a shared biome prompt.
4. Keep **AI-extend every connected room** enabled and choose **Connected AI room extension**. Level Forge generates a seed chamber from the biome reference, walks a spanning forest of the room graph, and uses masked inpainting on each neighbor's actual generated parent image. The shared canvas is split into two adjacent room crops, and a feathered boundary strip allows floor/architecture continuity to be repaired. Each room uses a deterministic seed and a room-specific prompt. Models download once and are cached locally; there is no hosted API, credit meter or app-side generation quota.
   **Graph note:** each connected component is extended along a deterministic spanning tree. Extra loop/cycle connections still control navigation and room exits, but they are not yet jointly optimized as a multi-room image panorama. When a room has two or more generated neighbors, the first parent path seeds its artwork; inspect the other connection seams in the exported overview.
5. Choose **Independent AI variations** only when you prefer rooms to be separately reference-conditioned rather than spatially extended.
6. Keep **Automatically propose platforms** enabled to run DPT ADE20K on each generated room. It suggests semantic ground/surface regions and creates editable terrain candidates. This is still not a physics oracle: inspect gaps, pits, ledges, jump arcs and room exits. The first-room terrain editor and optional per-room polygons remain available for corrections.
7. Enable the 47-variant autotile atlas and download the Godot ZIP. Run `scripts/BuildAutotiles.gd` once in the selected Godot editor to create and insert the terrain TileSet/TileMap or TileMapLayer. Review `LevelValidation.json` and test traversal in the engine.

## Room graph JSON schema

The following is a two-room example. Omit `world` when you want positions to be derived from the connection graph. `ref_index` is zero-based into the reference images; it can be reused by any number of rooms.

```json
{
  "layout_name": "Blue Bamboo Caverns",
  "rooms": [
    {
      "id": "entrance",
      "name": "Rain Entrance",
      "ref_index": 0,
      "environment_prompt": "wide entrance with blue bamboo silhouettes and a broken stone arch",
      "terrain_polygons": [[[0,0.82],[0.32,0.82],[0.38,0.72],[0.64,0.72],[0.7,0.82],[1,0.82],[1,1],[0,1]]],
      "hazard_polygons": [],
      "spawn": [0.08,0.72],
      "checkpoint": true,
      "enemies": [{"type":"patrol", "position":[0.70,0.72], "patrol_range":100}],
      "ability_pickups": [{"ability":"dash", "position":[0.88,0.65]}]
    },
    {
      "id": "upper_grove",
      "name": "Upper Grove",
      "ref_index": 0,
      "environment_prompt": "vertical grove chamber, layered luminous bamboo, suspended roots and small upper ledges",
      "terrain_polygons": [[[0,0.88],[0.22,0.88],[0.22,0.67],[0.44,0.67],[0.44,0.88],[0.75,0.88],[0.75,0.76],[1,0.76],[1,1],[0,1]]],
      "hazard_polygons": [],
      "spawn": [0.12,0.72]
    }
  ],
  "connections": [
    {"from":"entrance", "to":"upper_grove", "direction":"right"}
  ]
}
```

### Room fields

- `id`: unique alphanumeric/underscore/hyphen room identifier.
- `name`: human-readable chamber name.
- `ref_index`: reference image index (0-based). Refs can be reused.
- `world`: optional integer grid coordinates `[x,y]`; if omitted, connections determine placement.
- `environment_prompt`: optional per-room art details. If empty, Level Forge adds a chamber-type variation.
- `terrain_polygons`: arrays of polygons, each containing normalized `[x,y]` values from 0 to 1. Used if no AI candidate mask is selected for that room.
- `hazard_polygons`: normalized polygons becoming `Area2D` damage zones.
- `spawn`: normalized player spawn coordinate.
- `checkpoint`: optional boolean. Adds a checkpoint at the spawn marker.
- `enemies`: up to 32 patrol enemies per room, each with `position` and optional `patrol_range`.
- `ability_pickups`: up to 8 per room; `ability` is `dash`, `double_jump` or `wall_jump`, plus normalized `position`.
- `dark_room`: optional boolean to use a dark ambient tint.
- `ambient_color`: optional normalized RGB(A) tint for an unlit room.
- `normal_map_polygons`: optional normalized polygons selecting only surfaces that should receive detailed normal-map response.
- `light_occluder_polygons`: optional normalized silhouettes that cast torch shadows; terrain collision contours are used as a basic fallback.

Connections use `from`, `to`, and `direction` (`right`, `left`, `up`, `down`). The directed room graph must not imply conflicting grid positions. Up to 256 edges are accepted. The default layout is an 8-column snake for 64 rooms.

## Semantic platform detection

Optional checkpoint: `Intel/dpt-large-ade` semantic segmentation. The model's ADE20K label map is filtered for likely ground/surface classes, then morphology and connected-component filtering create a candidate binary mask. The candidate is resized to the room geometry and converted to collision polygons. It is intentionally a suggestion, not a final collision oracle. It may miss narrow ledges, classify decorative rock as ground, include a painted floor mural, or fail on stylized game art. Always inspect platform top edges, pits and hidden pathways manually.

The terrain ImageEditor mask applies to **room 1 only**. For every other room, Level Forge uses DPT candidates when enabled and available, otherwise the room's normalized JSON polygons (defaulting to a bottom floor). This prevents a single painted mask from being copied onto all 64 generated backgrounds. Automatic candidates reduce repetitive masking but remain editable; no AI model can infer intended platforming gameplay with guaranteed accuracy from decorative artwork alone.

## Biome reconstruction and art generation

A lightweight CPU profile samples up to the first 16 references and derives a dominant quantized palette, mean luminance, basic color-family descriptors and user biome notes. The biome profile is reused across the complete graph. A root room is generated from a reference and its room prompt; connected rooms are then produced by a masked inpainting pass using the actual generated neighbor as the context image. The inpaint canvas contains the parent and child side-by-side; its editable mask covers the new room and a narrow feathered boundary on the parent side. Both room crops are cut from that single generated canvas, and the updated parent image is reused when generating its next neighbor. This is spatially more coherent than independent img2img variations and reduces the amount of manual room-art setup.

The current implementation uses local Diffusers Stable Diffusion 1.5 img2img and inpainting pipelines for the default T4-oriented model profile. The configured inpainting checkpoint `stable-diffusion-v1-5/stable-diffusion-inpainting` is distributed under CreativeML OpenRAIL-M; review the [upstream model card and license](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) before using or redistributing weights. The weights are downloaded separately and are not included in Soñar2D packages. It can still produce discontinuities, repeated motifs, malformed architecture or non-traversable ledges. A generated image is an art suggestion, not a navigable level layout. The room graph supplies topology; DPT and masks suggest collision surfaces; the user must play-test the exported world. Model weights retain their upstream license and are not relicensed by Soñar2D. Model generation is local and uses the local cache; hardware, electricity, disk and network costs are borne by the user.

## Seamless 47-variant autotiles

For each room the generator:

1. Samples a texture patch from pixels under the terrain mask (or falls back to a lower-center patch).
2. Makes it periodic and forces opposing texture edges to match exactly.
3. Creates an 8-column atlas with 47 3x3-minimal edge/corner silhouettes. Every variant uses identical, unrotated RGB texels; only alpha silhouettes differ, so connected edges between different variants match pixel-for-pixel.
4. Writes the Godot bitmask for each atlas coordinate into `terrain_autotile_manifest.json`.
5. Writes `scripts/BuildAutotiles.gd`, an EditorScript that builds an AutoTile `TileSet`, samples the terrain mask at tile centers, creates a `TileMap`, and inserts it into the corresponding room scene.

This creates a repeatable edge-matched base texture and 47 cross-variant-compatible connectivity shapes for one surface material per room. All variants retain the same RGB orientation to avoid mismatched edge texels. It does not synthesize multiple independent materials (soil/grass/rock) or guarantee artistic texture continuity between different rooms. Collision remains a separate polygon layer so art tiles do not become inaccurate full-square collision. For filtered/non-pixel-art projects, review texture import filtering and mipmaps in Godot to avoid atlas bleeding.

## Gameplay framework

The optional starter runtime includes:

- A `KinematicBody2D` player with A/D or arrows, Space jump, Shift dash, J attack and E interact.
- Acceleration/friction, gravity, coyote time, jump buffering, double jump, wall jump, dash, attack area, health, damage/invulnerability and checkpoint respawn.
- `BasicEnemy.tscn` patrol enemies with health, player contact damage and knockback response.
- `HazardArea.gd` applies damage or instant-kill behavior to player-group bodies.
- `Checkpoint.tscn` updates the respawn point.
- `AbilityPickup.tscn` unlocks dash, double jump or wall jump.
- `RoomExit.gd` and `World.gd` transfer the player to connected rooms.

This is a functioning starter gameplay framework to customize, not a complete commercial game. It does not include a finished combat animation/state machine, bosses, inventory, dialogue, save-slot serialization, quest logic, multiplayer, enemy AI variety, controller remapping UI or a production UI/HUD. Add your own assets and game-specific systems.

## Output layout

```text
GodotLevelForgeExport/
├── project.godot
├── World.tscn
├── DemoPlayer.tscn
├── BasicEnemy.tscn
├── Checkpoint.tscn
├── AbilityPickup.tscn
├── LevelGraph.json
├── BiomeProfile.json
├── LevelValidation.json
├── LevelOverview.png
├── scripts/
│   ├── DemoPlayer.gd
│   ├── World.gd
│   ├── RoomExit.gd
│   ├── HazardArea.gd
│   ├── BasicEnemy.gd
│   ├── Checkpoint.gd
│   ├── AbilityPickup.gd
│   └── BuildAutotiles.gd
└── rooms/
    └── room_01/
        ├── Room.tscn
        ├── background.png
        ├── terrain_mask.png
        ├── hazard_mask.png
        ├── terrain_collision.json
        ├── terrain_autotile_atlas.png
        ├── terrain_autotile_manifest.json
        └── TerrainTileMap.tscn     # created by the Godot EditorScript
```

## Performance and room-count guidance

The graph limit is 64 rooms and 256 connections. Python can generate 64 rooms in one job, but AI environment generation means one diffusion inference per room and may be slow on a Colab T4. Generate geometry first, then enable AI art on smaller batches if the session times out. The current Godot export instantiates all room scenes in `World.tscn`; for very large worlds with many animated objects, split the graph into scene packs or add room streaming before production. The 64-room cap is a supported authoring size, not a guarantee that every 64-room scene will run smoothly on every device.


## Godot 3.x and Godot 4.x export targets

The Level Forge UI offers three engine targets: Godot 3.x (3.5/3.6), Godot 4.x (4.0–4.2), and Godot 4.x (4.3+). The latter two produce Godot 4 GDScript and scene files. Godot 4.0–4.2 uses the `TileMap` terrain API; Godot 4.3+ uses `TileMapLayer`, which replaced/deprecated the older `TileMap` multi-layer workflow. Read `GODOT4_IMPORT.md` for exact import and autotile-builder steps. Gameplay features and room graph behavior are equivalent at the starter-framework level, but the emitted scene/script formats are engine-specific and are not interchangeable.


## Dark rooms, carried torches and selective normals

Level Forge can make some rooms unlit while keeping others normally exposed. The starter player carries a warm, flickering torch that follows the player's facing direction and toggles with **T**. Room ambient tint is changed when entering a room. Paint the selective normal mask over rock, crystals, wet stone, roots or other materials that should catch directional light; unselected pixels use a flat +Z normal. `normal_map_polygons` can select regions for rooms other than the first. The generator exports `background_normal.png`, and when the selected normal region overlaps the sampled terrain material, a corresponding `terrain_autotile_normal_atlas.png` is attached to the TileSet through `CanvasTexture`.

Shadows use `LightOccluder2D`; explicit `light_occluder_polygons` are normalized 0–1 shapes. If omitted, terrain contours provide a simple fallback. For detailed instructions and limitations see [`LIGHTING_AND_NORMAL_MAPS.md`](LIGHTING_AND_NORMAL_MAPS.md).
