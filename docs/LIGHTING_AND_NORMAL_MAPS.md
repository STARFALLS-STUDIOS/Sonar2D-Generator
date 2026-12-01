# Dark rooms, torch lighting and selective 2D normal maps

# Sprite animation normal maps

Animation Studio can generate a matching normal frame for every exported color frame and packs those frames into the same cell layout as the color sprite sheet. The output page places an animated GIF player beside the exact color sheet; the normal sheet and its individual frames remain in the export archive. The GTK desktop shows the same playable animation and sheet together, including Motion Capture exports.

The normal pipeline uses a learned Marigold screen-space estimate for broad shape when available, then refines it with perceptual LAB lightness, edge-aware material gradients and an alpha-distance silhouette bevel. If the learned model cannot run, the generator records that it used CPU height-gradient approximation instead of claiming a learned result. The output preserves source dimensions and alpha. Transparent pixels use neutral +Z `(128, 128, 255)`.

- **Pixel art:** automatic grid detection chooses nearest-neighbor alignment; the force option is available when detection is uncertain. Tiny flat placeholders are not classified as pixel art solely because they are small.
- **Seamless textures:** periodic padding and wrapped derivatives make left/right and top/bottom gradients wrap. Use this for repeating surfaces, not for character sprites with visible outer silhouettes.
- **Channel convention:** OpenGL is the default (red +X/right, green +Y/up, blue +Z/toward viewer). Flip green for DirectX/Unreal.
- **Temporal consistency:** optical-flow reprojection reduces normal flicker while the color frames move. Keep smoothing modest; real surface changes should remain visible.

The reference feature checklist is aligned with production expectations for 2D sprite normal tools: frame-to-frame alignment, same dimensions/transparency, pixel-art grid awareness and seamless tile behavior. This is a deterministic hybrid estimate, not a physically exact normal pass from a 3D model, and it does not claim to reproduce Ludo.ai's proprietary model output. Inspect the map under moving 2D lights in the target engine.

Level Forge can export ordinary bright rooms and unlit tunnels in the same world. The lighting setup is deliberately selective: only areas you identify receive detailed normal-map data. Other pixels are encoded as a neutral +Z normal and remain visually flat under directional 2D light.

## What gets generated

- A reusable radial torch texture and a `TorchLight.tscn` light rig.
- A flickering warm `Light2D` for Godot 3.5/3.6 or `PointLight2D` for Godot 4.x.
- A player-mounted torch node that follows the player's facing direction and can be toggled with **T**.
- A global `CanvasModulate` ambient tint whenever the exported graph contains dark rooms. The starter world switches the tint when the player crosses a room exit.
- Optional `LightOccluder2D` nodes generated from each room's terrain contours or custom occluder polygons.
- Engine-specific room normal-map assignment: `Sprite.normal_map` and `TileSet.tile_set_normal_map()` in Godot 3.5/3.6; `CanvasTexture` diffuse/normal pairing for Godot 4.x.
- When a selected normal region overlaps the terrain material sample, a matching `terrain_autotile_normal_atlas.png` is produced and attached to the generated TileSet/TileMap or TileMapLayer using that engine's native normal-map API.

Godot's 2D lighting uses `CanvasModulate` to darken unlit areas, `Light2D`/`PointLight2D` for local light and `LightOccluder2D` for shadows. Normal textures only affect the result when a 2D light illuminates that CanvasItem. Godot 4 uses the X+, Y+, Z+ convention. Godot 3 expects X+, Y-, Z+, so the exporter flips the green channel for Godot 3 output.

## Quick setup

1. Upload a room reference image in Level Forge.
2. In **Dark rooms, torch lighting and selective normal maps**, enable the torch and choose whether unspecified rooms should default to dark.
3. Paint cyan over only the surfaces that need directional relief: for example, rough cave walls, carved stone, crystals, wet logs, roots, or selected floor tiles. Do not paint the whole room unless every surface needs normal variation.
4. Enable selective normal generation. **Height-gradient (CPU)** is the fast, model-free option. **Marigold AI** downloads a separate model and performs a more expensive screen-space normal estimate.
5. Enable shadows when you want terrain/obstacles to occlude the torch. For precise shadow boundaries, provide `light_occluder_polygons` per room instead of relying on the automatically derived terrain contours.
6. Export the desired Godot target and open `World.tscn`.

The starter player has a torch light at local offset `(18, -12)`. The node flips to the opposite horizontal offset when the player turns. When replacing the placeholder player, keep the `Torch` child or copy it into your own character scene and adjust its local position so the light originates at the hand/torch flame.

## Per-room JSON fields

Coordinates for the room graph's polygons are normalized from 0 to 1. Polygons are converted to pixel coordinates during export.

```json
{
  "id": "unlit_lower_tunnel",
  "dark_room": true,
  "ambient_color": [0.025, 0.035, 0.06],
  "normal_map_polygons": [
    [[0.05, 0.32], [0.48, 0.28], [0.62, 0.58], [0.08, 0.64]],
    [[0.72, 0.52], [0.96, 0.49], [0.98, 0.88], [0.76, 0.91]]
  ],
  "light_occluder_polygons": [
    [[0.0, 0.0], [0.22, 0.0], [0.24, 0.72], [0.0, 0.78]],
    [[0.68, 0.12], [1.0, 0.12], [1.0, 0.38], [0.7, 0.42]]
  ]
}
```

- `dark_room`: `true` switches the room to its ambient tint; `false` keeps it normally lit. If omitted, the UI's default-dark setting is used.
- `ambient_color`: normalized RGB or RGBA (0–1). If omitted in a dark room, a deep blue-gray ambient tint is used.
- `normal_map_polygons`: polygons selecting which room-background pixels should keep detailed generated normals. Unselected pixels become `(128, 128, 255)` (flat +Z).
- `light_occluder_polygons`: polygons describing silhouettes that block torch light. If omitted, terrain collision contours are used as a basic fallback.

The painted normal-map editor applies to room 1 only. Use `normal_map_polygons` in the room graph for other rooms. For autotile normal maps, the selected normal region must overlap a sufficiently large portion of the terrain texture crop; if it does not, Level Forge still exports the room background normal map but does not invent an unrelated normal atlas for the terrain tiles.

## Normal-map methods

### Height-gradient (CPU)

Approximates surface direction from luminance gradients. It is quick and runs without a GPU or extra model weights. It can confuse painted shading, highlights and albedo contrast with physical height, so inspect the result. Use low-to-moderate strength for stylized cave art.

### Marigold AI

Runs a separate depth/normal estimation model on the room art and then applies the selected mask. It can infer plausible relief from image structure but remains a screen-space estimate, not measured 3D geometry. Review model licensing before use and allow extra Colab VRAM/time for inference.

## Exported files

Per room, the project may contain:

- `background.png` and `background_normal.png`
- `normal_map_mask.png`
- `terrain_autotile_atlas.png` and, when selected terrain overlaps the normal mask, `terrain_autotile_normal_atlas.png`
- `terrain_mask.png`, `light_occluders.json`, `room_metadata.json`
- a `Room.tscn` using the engine-specific normal-map assignment, `LightOccluder2D` and the room's ambient settings

At the project root:

- `lights/torch_radial.png`
- `TorchLight.tscn`
- `scripts/TorchFlicker.gd`, `scripts/RoomLighting.gd` and runtime torch-toggle logic

## Important rendering notes

- A normal map does not create light. The room still needs a `Light2D`/`PointLight2D` source and a suitably dark ambient tint.
- A normal map is meaningful only on lit CanvasItems. Godot 3 assigns the room map through `Sprite.normal_map` and the terrain atlas through `TileSet.tile_set_normal_map()`. Godot 4 pairs diffuse and normal textures in `CanvasTexture` for the room and terrain atlas.
- The current ambient switch uses one `CanvasModulate` for the world canvas. It is designed for one full-screen room visible at a time, as in a room-transition Metroidvania. For a continuously scrolling world where differently lit rooms are visible together, use separate canvases or per-room CanvasItem shaders.
- Occluders are silhouettes, not physics colliders. Review their winding, placement and shape. They may need manual editing for thin objects, arches, transparent foliage and complicated cave geometry.
- CPU height-gradient normals are artistic bump approximations. AI normals are estimated 2.5D data. Neither is an exact surface normal from a 3D scan.
- Lighting and normals have a rendering cost. Start with normal maps on large, nearby surfaces (rock faces, floor relief and crystal clusters) rather than every decorative pixel.
