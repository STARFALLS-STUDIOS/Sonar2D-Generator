# Changelog

## v0.13.1 — packaging, repository metadata and documentation repair

- Aligned the Python distribution name and package version with Soñar2D Generator v0.13.1.
- Declared the core runtime dependencies and optional AI/background-removal extras in `pyproject.toml`.
- Corrected the source-distribution manifest and Colab notebook filename.
- Updated the Colab notebook to clone the STARFALLS STUDIOS repository directly and refresh an existing checkout.
- Removed broken references to the deleted model-license document; clarified that external models keep their own upstream terms.
- Replaced the abbreviated code-license notice with the complete GPLv3 text and clarified the separate code/assets license boundary.
- Updated citation metadata, application UI version labels, and automated release-integrity tests.
- Aligned the importable package version with the release; local Gradio launch no longer creates a public share link by default (Colab launch remains explicit).
- Removed generated Python bytecode and pytest/build caches from the release archive.


## v0.11.0 — dark rooms, carried torch lighting and selective normals

- Added per-room `dark_room` and normalized `ambient_color` settings to Level Forge room graphs.
- Added a warm flickering player torch (`Light2D` for Godot 3.5/3.6, `PointLight2D` for Godot 4.x), toggleable with T and mirrored toward the player's facing direction.
- Added a radial torch texture, configurable radius/energy/flicker, and optional `LightOccluder2D` room shadows.
- Added an optional painted normal-map mask plus per-room `normal_map_polygons`; unselected pixels are exported as neutral +Z normals.
- Added CPU luminance-gradient normals and optional Marigold normals for selected background surfaces.
- Added matching periodic normal textures and 47-variant autotile normal atlases when selected normal regions overlap the terrain material crop.
- Added engine-specific normal-map assignment: Godot 3 uses `Sprite.normal_map` and `TileSet.tile_set_normal_map()` with the Y channel flipped; Godot 4 uses diffuse/normal `CanvasTexture` resources for backgrounds and autotiles.
- Converted user-supplied normalized light occluder polygons to room-pixel coordinates and exported `light_occluders.json`.
- Added lighting/normal-map setup documentation and automated tests for all three Godot export targets.

## v0.10.0 — Godot 4.x export support

- Added Godot 4.0–4.2 and Godot 4.3+ Level Forge targets while preserving Godot 3.5/3.6 export.
- Added Godot 4-native gameplay scripts and scenes (`CharacterBody2D`, `Sprite2D`, `Marker2D`, modern signals and `await`).
- Added terrain/autotile builder using `TileMap` terrain sets for Godot 4.0–4.2 and `TileMapLayer` for Godot 4.3+.
- Added target selection in the Gradio Level Forge UI and Godot 4 import documentation.
- Added regression tests for generated project configuration, node types, GDScript API, terrain builder APIs and backward compatibility.


## v0.9.0 — AI-assisted 64-room Level Forge

- Expanded the room graph from 16 to 64 rooms and 256 directional connections; one reference can be reused by multiple rooms.
- Added a shared biome profile from reference palettes, user notes and optional semantic summaries, with per-room prompts and deterministic seed offsets.
- Added optional Stable Diffusion v1.5 img2img environment generation for distinct room backgrounds, with FP16, CPU offload and a 512px T4-oriented generation limit.
- Added optional Intel DPT ADE20K semantic platform proposals, reviewable per room and converted to editable collision masks.
- Added per-room periodic textures and complete 47-variant Godot 3.x 3x3-minimal autotile atlases with bitmask manifests.
- Added a Godot EditorScript that builds TileSet/TileMap resources and inserts them into Room scenes.
- Added starter Godot gameplay scripts/scenes for player movement, jump buffering, coyote time, double jump, wall jump, dash, melee attack, health/damage, patrol enemies, hazards, checkpoints, ability pickups and room transitions.
- Added JSON room settings for environment prompts, enemies, checkpoints and dash/double-jump/wall-jump pickups.
- Added Colab UI controls for target room count, image generation, semantic proposals, autotiles and gameplay framework export.
- Added tests for 64-room reference reuse, semantic/art injection, periodic textures, 47 autotile variants and Godot gameplay export.
- Documented that AI art, semantic masks, autotiles and gameplay scripts are editable foundations and require human review/production tuning.

## v0.8.0 — Level Forge

- Added reference-assisted multi-room Level Forge for 2D Metroidvania/platformer projects.
- Added terrain and hazard mask painting, normalized room polygons and spawn points.
- Added directional room graph placement and validation for disconnected/overlapping/conflicting rooms.
- Added Godot 3.x `World.tscn` and per-room scenes with collision polygons and hazard areas.
- Added per-room reference backgrounds, terrain overlays, collision/hazard masks, tile crop palettes and manifests.
- Added a Godot 3.x import guide, demo player script, TileSet creation EditorScript and sample blue-bamboo room graph.
- Kept all prior animation, reconstruction, rigging, prop, mount, normal and sound features.
- Added deterministic Level Forge tests.

## 0.7.0 — foreground hand occlusion and multi-rider mounts

- Replaced whole-prop-only z-order handling with optional painted right/left foreground hand cutouts.
- Added elbow/wrist similarity alignment to move hand cutouts with the rigged pose, clear duplicate hand pixels from the body, render the prop, and composite the hand in front of the handle.
- Added separate foreground-hand per-frame PNGs, sprite sheet and attachment metadata.
- Added a mount composition engine supporting one mount and one to four separate rider images.
- Added independent rigged mount and rider animation tracks, mounted idle/bounce/gallop/attack/steering presets, and normalized editable seat anchors.
- Added optional animated mount foreground occluder layers for saddle edges, neck/shoulder overlaps, straps and near-side parts.
- Added per-rider sprite sheet exports, mount base/foreground sheets, seat-layout metadata and starter JSON seat layouts for one to four riders.
- Added tests for weapon hand cutouts, two-hand foreground grip composition, multi-rider alignment, mount occlusion order, layout validation and layer export.
- Documented that mounts use frame-synchronized 2D composition and manual seat anchors, not a 3D contact/physics solver.

## 0.6.0 — expanded action library and handheld item system

- Expanded the preset library to 62 named actions plus Custom, including directional left/right/front/back 90°/180° turns and a 360° spin.
- Added duck/crouch, slide, roll/tumble, dodge directions, back/front flips, strafe, sneak, prone crawl, landing/recovery and climb/wall-run presets.
- Added hand-assisted running vault and hurdle-jump presets with raised arms, bent elbows and tucked legs.
- Added combat and interaction presets: weapon slash, two-handed overhead strike, thrust/stab, aim/fire recoil, shield block, tool chop, pickup, throw, draw and holster.
- Transition actions now enforce one-shot timing; gait and environmental presets remain loopable.
- Added a wrist-driven prop attachment module for one-handed, two-handed, shield/offhand, back/hip mount, draw and holster modes.
- Added editable normalized grip points, scale, angle offset, opacity and compositing order.
- Export now includes per-frame prop layers, accessory sprite sheet and attachment metadata.
- Added tests for transitions, vault poses, turn squash/flip and handheld prop attachment.
- Documented that pose-rig turn transitions are 2.5D cues and cannot generate true missing front/back view artwork from one flat sprite.

## 0.5.0 — AI hidden-part reconstruction

- Added a Gradio paint-mask editor with magenta reconstruction brush.
- Added optional Stable Diffusion v1.5 Inpainting backend, loaded lazily in FP16 with model CPU offload for Colab T4.
- Added prompt-guided completion for missing limbs, appendages and damaged surfaces.
- Added two compositing modes: generated part behind an original transparent foreground sprite, or generated pixels replacing the masked region.
- Export now includes `asset_reconstructed.png`, `reconstructed_parts_layer.png`, `reconstruction_mask.png` and `reconstruction_report.json` when enabled.
- Added reconstruction guide, model terms and deterministic fake-pipeline tests.
- Clarified that outputs are plausible generated interpretations, not ground-truth recovery of unseen geometry.

## 0.4.0 — pose, motion and temporal tools

- Added pose-guided 2D puppet rig mode with editable JSON skeletons and pose guide sheets.
- Added humanoid, quadruped, six-legged insect, serpent, fish, bird, plant and hinged-prop starter rigs.
- Added custom joint-angle keyframe JSON for user-authored choreography.
- Added anchored procedural grass/foliage wind simulation with gust, direction and blade-flutter controls.
- Added motion-aware event suggestions: rig-joint trajectory analysis for known rigs and optical-flow accents for generated video.
- Added automatic sound cue timing from detected motion events, with confidence/event metadata and manual cue overrides.
- Added optical-flow motion-compensated temporal normal smoothing.
- Added AI-video loop seam crossfade correction and endpoint error reporting.
- Export now includes rig JSON, pose sequences, pose-guide sheets and motion-analysis reports where applicable.
- Added advanced tests for rig profiles, puppet deformation, wind, loop correction, temporal normals and motion analysis.

## 0.3.0

- Added subject types, custom text prompts and optional timestamped sound-effect generation.
- Added paired normal-map sprite-sheet export.
