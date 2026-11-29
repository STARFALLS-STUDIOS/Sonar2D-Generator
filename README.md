# Soñar2D Generator v0.12.0 — GPLv3 (code); CC BY-SA 4.0 (original assets)

**Character, creature, prop and mount animation + AI-assisted 2D Metroidvania world generation → Godot 3.x / Godot 4.x project export.**

Soñar2D Generator is a Google Colab-oriented project for creating 2D game-animation assets from a single image. The application source is licensed under GNU GPL version 3.0 only. Third-party model weights and Python dependencies retain their own licenses; GPLv3 (code); CC BY-SA 4.0 (original assets) does not relicense those components.

> **Model licensing warning:** the default I2VGen-XL model card carries a research/non-commercial-use disclaimer and its Diffusers pipeline is deprecated. Do not assume the default weights are suitable for a commercial game. Check [`docs/MODEL_LICENSES.md`](docs/MODEL_LICENSES.md) and the upstream terms before downloading or using any checkpoint.

## Animation and reconstruction systems

### 0. Expanded animation actions and prop handling (v0.6)

The main preset list contains 62 named action presets plus Custom, including 13 turn transitions (eight 90°, four 180° and one 360°), crouch/duck, jumps, flips, slide, roll, dodge left/right/backward, hand-assisted parkour vault, hurdle jump, climb, sneak, strafe, prone crawl, landing, weapon attacks, shield block, aiming/recoil, tool chopping, pickup, throw, draw and holster. Transition actions are treated as one-shots; locomotion and environmental motions can loop. See `docs/RIGGING_AND_CONTROLS.md`.

The new weapon/tool system attaches one transparent prop sprite to a humanoid rig per generation. It supports right/left hand, two-handed grip, shield/offhand, back/hip mounts, draw and holster transitions. Grip points, scale, angle, opacity and render order are editable. Exports include a separate accessory sheet and per-frame prop layers. See `docs/WEAPONS_AND_HANDLING.md`.

### 0.7.0 weapon occlusion and multi-rider mount system

Weapon/tool attachment now supports **painted foreground hand cutouts**. Paint the right and/or left hand in dedicated ImageEditor masks. The app extracts the hand pixels, aligns the cutout to the animated elbow/wrist pair, clears the original hand from the body frame, places the prop at its grip transform, and restores the hand in front of the handle. Two-handed grips can use both hand layers. Exports include `sprite_sheet_hand_foreground.png` and per-frame foreground hand PNGs. If no mask is painted, legacy prop depth compositing remains available.

A new **Mount / multi-rider composition** engine takes the mount as the main image and accepts **1–4 additional rider images**. It animates the mount with a non-humanoid rig and each rider with an independent Humanoid rig, then aligns rider pelvis anchors to editable normalized seat/saddle coordinates. Rider actions include mounted idle, riding bounce, gallop brace, mounted melee/ranged attack and steering/turning. An optional painted mount foreground occluder is animated with the mount and composited over the riders, allowing foreground saddle edges, straps, neck or near-side parts to overlap the riders. The combined animation and separate mount/rider layer sheets are exported. See `docs/WEAPON_HAND_OCCLUSION_AND_MOUNTS.md` and `examples/mount_seats/`.

### 1. AI-assisted hidden-part reconstruction

Open **AI hidden-part reconstruction**, paint magenta over the region that needs to be created, and describe the missing part in the prompt. The inpainting backend uses the visible character/creature art and your description to generate a plausible completion. It can create missing arms, hands, feet, tails, fins, antennae, leaves, armor pieces or patch damaged surfaces.

Two compositing modes are available:

- **Behind original (transparent sprite):** creates the new region as a separate transparent part layer, then composites the original RGBA sprite over it. This is useful for a limb emerging from behind a torso because the original foreground remains on top.
- **Replace masked region:** composites the generated pixels over the painted area, useful for repairing visible surfaces on opaque images.

The corrected composite is passed into the selected animation engine. Exports include `asset_reconstructed.png`, `reconstructed_parts_layer.png`, `reconstruction_mask.png` and `reconstruction_report.json`. See [`docs/AI_PART_RECONSTRUCTION.md`](docs/AI_PART_RECONSTRUCTION.md). The model is lazily downloaded on first use. To test with a different Diffusers-compatible inpainting checkpoint, set `SONAR2D_GENERATOR_INPAINT_MODEL_ID` before importing `app` (review that checkpoint's license first).

**Important:** a single image cannot reveal the true unseen side or exact hidden geometry. The model invents a plausible visual completion, which should be reviewed and may need multiple masked passes. It does not automatically discover the mask or produce a complete semantic multi-layer character rig.

### 2. Pose-guided animation and consistent anatomy

Choose **Pose-guided 2D rig** to animate the reconstructed sprite with an editable joint hierarchy. It includes starter rigs for humanoids, quadrupeds, six-legged insects, serpents, fish, birds, plants/grass and hinged props. The rig produces procedural joint trajectories and a pose-guide sheet, then applies 2D inverse-distance mesh deformation to the source sprite. It includes the expanded one-shot traversal/combat presets and can attach a separate weapon/tool PNG to wrist joints. You can edit normalized joint coordinates and create custom local joint-angle choreography with `custom_pose_json`.

This mode preserves the corrected artwork more consistently than free-form video generation. For a limb that needs to swing independently, use a carefully constructed mask/compositing pass and tune the rig joints to the completed silhouette. Pose-rig turns use a 2.5D squash/flip cue; accurate front/back view changes require multi-view artwork or generative image-to-video. See [`docs/RIGGING_AND_CONTROLS.md`](docs/RIGGING_AND_CONTROLS.md). Weapon and tool attachment is documented in [`docs/WEAPONS_AND_HANDLING.md`](docs/WEAPONS_AND_HANDLING.md).

### 3. Motion-aware sound generation

When automatic sound cues are enabled, Soñar2D Generator analyzes the animation:

- Rig mode tracks foot, wing, fin, tail and foliage-tip joint trajectories.
- AI-video and foliage modes analyze dense optical-flow magnitude to propose movement accents.
- Suggested cue timestamps, event types and confidence estimates are saved to `motion_analysis.json`.
- Optional MOSS-SoundEffect v2 generates an SFX clip from each text description; the application places each clip at its suggested timeline timestamp and mixes the WAV soundtrack into the MP4.

The event detector is a heuristic, not semantic action recognition or a physics solver. A foot-joint peak is only a contact candidate, not proof of ground contact. Review or edit the cue list before using it in the game. Manual cues can be added alongside the automatically suggested events.

### 4. Temporal normal consistency

Marigold estimates one screen-space normal map per color frame. An optional temporal stabilizer uses optical-flow reprojection to align neighboring normal vectors, blends them in vector space and renormalizes. This reduces flicker from independent per-frame estimates; excessive strength can soften real changes. Normals are estimated 2.5D screen-space data, not exact mesh normals.

### 5. Automatic loop correction

For AI video, the loop tool crossfades the final frames toward the first frame, keeps the frame count unchanged and reports the before/after endpoint error. This corrects a visible seam but can introduce a short dissolve; it cannot guarantee physically periodic motion. Pose-rig and foliage engines use periodic procedural phases and skip this dissolve by default.

### 6. Grass and foliage wind simulation

Choose **Grass / foliage wind simulation** to animate an isolated plant using an image-space displacement field. The root anchor remains fixed while the upper stem, leaves and blade tips receive increasing motion, adjustable direction, gust frequency and flutter. This is a 2D warp, not a 3D vegetation/cloth solver.

### 7. Creature-specific motion controls

The pose-rig profiles support different joint layouts and motion rules:

| Rig | Main controls |
|---|---|
| Humanoid | Alternating hips/knees, opposing arm swing, torso bob |
| Quadruped | Four-leg gait phases, knee flex, tail sway |
| Six-legged insect | Alternating tripod gait, knee lift, antenna motion |
| Serpent | Traveling body wave |
| Fish | Spine/tail oscillation, fin strokes |
| Bird | Wing beat, wing-tip lag, tail and leg motion |
| Plant / grass | Pinned root, flexible stem and leaf motion |
| Hinged prop | Pivoted opening/closing motion |

Custom rigs can be added by editing JSON nodes and parent links. Custom motion can be authored with frame-indexed joint-angle keyframes.

## 8. Level Forge — AI-assisted 2D Metroidvania world generation (v0.11.0)

Level Forge now supports **1–64 interconnected rooms**, with up to 64 reference images and 256 connections. One reference can be reused across a 64-room world; each room receives its own name, optional environment prompt, reference index and deterministic seed.

New v0.9 capabilities:

- **AI environment artwork:** optional Stable Diffusion v1.5 img2img creates distinct room backgrounds from selected references and a shared biome style profile. Palette/luminance sampling and shared biome notes keep color/material direction consistent. AI art generation is optional, sequential and T4-oriented (FP16, CPU offload, 512px generation size).
- **Semantic platform proposals:** optional Intel DPT ADE20K segmentation proposes likely ground/floor/grass/stone/road/stairs/bridge pixels. Candidate masks can be used for terrain collision after review; they are not authoritative walkability classification.
- **47-variant seamless autotiles:** each room receives a periodic base texture with exact matching opposite edges and a complete 3x3-minimal atlas. Every variant shares the same RGB orientation and differs only by its alpha silhouette, so connected neighboring tile edges match pixel-for-pixel. Run `scripts/BuildAutotiles.gd` in the target Godot editor: Godot 3.x creates `TileSet`/`TileMap` resources, Godot 4.0–4.2 creates a terrain `TileMap`, and Godot 4.3+ creates `TileMapLayer` resources.
- **Biome reconstruction:** all references are analyzed into a shared visual palette/style profile; per-room prompts and stable seed offsets generate new chamber art within the same biome direction.
- **Selective dark-room lighting:** assign a dark ambient tint per room, give the player a warm flickering torch (T toggles; light follows facing), and export LightOccluder2D shadow shapes. Select only the rock, crystals, wet stone, roots or floor areas that should react to directional light.
- **Selective normal maps:** generate CPU height-gradient or Marigold-estimated normals only in painted/per-room selected regions. Unselected pixels use a neutral +Z normal. When selected material overlaps the sampled terrain texture, the autotile exporter writes a companion normal atlas. Godot 3 attaches it with `TileSet.tile_set_normal_map()`; Godot 4 uses a paired `CanvasTexture`. The exporter flips the green channel for Godot 3's X+, Y-, Z+ convention and retains X+, Y+, Z+ for Godot 4.
- **Gameplay foundation:** generated Godot scripts include player movement, jump buffering/coyote time, double jump, wall jump, dash, melee hit area, health/damage, patrol enemies, damage hazards, checkpoints, ability pickups and connected-room transitions.
- **Editable room graph:** rooms can specify environment prompts, terrain/hazard polygons, spawns, patrol enemies, checkpoints and dash/double-jump/wall-jump pickups. Default layout is an 8-column snake.

The Level Forge supports three output targets: Godot 3.5/3.6, Godot 4.0–4.2, and Godot 4.3+. The Godot 4 exporters emit native Godot 4 scenes and GDScript rather than attempting to convert Godot 3 code at import time. Godot 4.0–4.2 uses the `TileMap` terrain API; Godot 4.3+ uses `TileMapLayer`.

The export includes `World.tscn`, up to 64 `Room.tscn` scenes, a room graph, `BiomeProfile.json`, collision masks/polygons, hazard areas, per-room periodic autotile atlases/manifests, selective background and terrain normal maps, torch lights and occluders, `BuildAutotiles.gd`, starter gameplay scenes/scripts, overview and validation report. Choose Godot 3.5/3.6, Godot 4.0–4.2, or Godot 4.3+ in the Level Forge UI. See [`docs/LEVEL_FORGE.md`](docs/LEVEL_FORGE.md), [`docs/LIGHTING_AND_NORMAL_MAPS.md`](docs/LIGHTING_AND_NORMAL_MAPS.md), [`docs/GODOT3_IMPORT.md`](docs/GODOT3_IMPORT.md), and [`docs/GODOT4_IMPORT.md`](docs/GODOT4_IMPORT.md).

**Important boundaries:** image generation is one image-to-image pass per room and can hallucinate details; it does not guarantee seamless visual continuity across doorways. DPT masks are suggestions and may miss ledges or classify decorative surfaces as solid. The 47 autotile variants use one periodic texture sample per room; they do not synthesize a complete multi-material terrain library. The starter gameplay scripts are functional foundations, not a finished commercial game with bosses, inventory, quests, save slots, dialogue or production UI. All rooms are instantiated in one `World.tscn`; very large worlds may need scene streaming for runtime performance. Review every generated room and collision mask before shipping.

## Godot export targets

Level Forge exports both Godot 3.x and Godot 4.x projects. Godot 4.0–4.2 output uses the Godot 4 `TileMap` terrain workflow; Godot 4.3+ output uses `TileMapLayer`. Generated gameplay scripts use Godot 4 syntax and nodes (`CharacterBody2D`, `Sprite2D`, `Marker2D`, signals and `await`). Select the exact target in the Level Forge UI and follow `docs/GODOT4_IMPORT.md`.

## Animation engines

| Engine | Best for | GPU use |
|---|---|---|
| AI image-to-video | More expressive prompt-driven motion | Uses I2VGen-XL on GPU |
| Pose-guided 2D rig | Repeatable limb and appendage motion while keeping source art | CPU/OpenCV + NumPy; no video model required |
| Grass / foliage wind | Anchored periodic plant movement | CPU/OpenCV + NumPy; no video model required |
| Mount / multi-rider composition | One mount with 1–4 separately animated characters and adjustable seat anchors | CPU/OpenCV + NumPy; no video model required |

## Colab T4 setup

1. Upload the repository contents to a GitHub repository.
2. Open `Soñar2D_Generator_Colab.ipynb` in Google Colab.
3. Replace `YOUR_USERNAME` and `YOUR_REPO` in the clone URL.
4. Choose **Runtime → Change runtime type → T4 GPU**.
5. Run the notebook cells in order.
6. Open the Gradio share URL and upload a single asset image.
7. Download the output ZIP before disconnecting the Colab runtime.

For Level Forge, choose 1–64 target rooms and optionally enable environment-art generation, DPT semantic terrain suggestions, 47-variant autotiles and the starter gameplay framework. Generate geometry first if your Colab session has a limited time budget; a 64-room AI art pass runs one diffusion inference per room.

For a mount, choose **Mount / multi-rider composition**, upload the mount in the main image field, upload 1–4 rider images in the mount panel, select a non-humanoid mount rig (Quadruped for a horse), and adjust the seat-layout JSON. Paint the optional mount foreground occluder if saddle/near-side parts should cover the riders. For weapon depth, use the two hand-mask editors in the weapon panel and paint only the visible hands.

The pose-rig and foliage modes are T4-friendly because they do not load the video diffusion model. AI hidden-part reconstruction uses Stable Diffusion v1.5 Inpainting in FP16 with CPU offload and a 512-pixel long-edge limit; weights download on first use. Normal estimation and optional MOSS audio use separate model stages; the app unloads one pipeline before loading another to reduce peak VRAM use. Colab resource availability varies by session.

### Install manually in Colab

```python
!git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
%cd YOUR_REPO
!pip install -r requirements-colab.txt
!pip install -r requirements-background-removal.txt
```

```python
from app import demo
demo.queue(max_size=1).launch(share=True, debug=True)
```

### Optional MOSS audio model

The MOSS-SoundEffect v2 backend is optional and requires its own install cell in the notebook. Its upstream package currently specifies Python 3.12 and a PyTorch/CUDA stack; the project's FP16-on-T4 route is experimental and not guaranteed by upstream. The application can still analyze motion and export cue timing metadata without generating audio. See model setup and restrictions in [`docs/MODEL_LICENSES.md`](docs/MODEL_LICENSES.md).

## Output package

```text
Soñar2D Generator_Export.zip
├── asset_reconstructed.png                # when AI reconstruction is enabled
├── reconstructed_parts_layer.png          # when AI reconstruction is enabled
├── reconstruction_mask.png                # when AI reconstruction is enabled
├── reconstruction_report.json              # when AI reconstruction is enabled
├── frames/
│   ├── color/frame_000.png ...
│   ├── normal/frame_000.png ...
│   └── pose_guides/pose_000.png ...        # rig mode only
├── audio/
│   ├── events/cue_00.wav ...               # if MOSS audio enabled
│   ├── sound_cues.json
│   └── animation_soundtrack.wav
├── sprite_sheet_color.png
├── sprite_sheet_normals_<convention>.png
├── sprite_sheet_accessory.png                # when a weapon/tool is attached
├── sprite_sheet_hand_foreground.png          # when foreground hand masks are used
├── prop_attachment.json                      # when a weapon/tool is attached
├── sprite_sheet_mount_base.png               # mount mode only
├── sprite_sheet_mount_foreground.png         # when mount occluder is used
├── sprite_sheet_<rider_name>.png             # one sheet per rider
├── mount_layout.json                         # rider count, seat anchors, mount/rider actions
├── layers/riders/<rider_name>/...            # individual transparent rider frames
├── sprite_sheet_pose_guides.png             # rig mode only
├── rig.json                                 # rig mode only
├── pose_sequence.json                       # rig mode only
├── motion_analysis.json                     # when automatic analysis is enabled
├── animation_preview.gif
├── animation_source.mp4
└── metadata.json

Godot Level Forge export (separate ZIP):
├── project.godot / World.tscn / LevelGraph.json
├── BiomeProfile.json / LevelValidation.json / LevelOverview.png
├── DemoPlayer.tscn / BasicEnemy.tscn / Checkpoint.tscn / AbilityPickup.tscn
├── scripts/                                 # player, world, enemy, hazard, door, autotile builder
└── rooms/room_XX/                           # background, masks, collision, 47-variant atlas, Room.tscn
```

## Testing without downloading model weights

The deterministic rig, hand-over-handle occlusion, multi-rider mount composition, seat layout validation, wind, loop, normal-stabilization, motion-analysis, audio-mixing, 64-room graph, biome prompt, semantic-mask injection, periodic texture, 47-variant atlas and Godot export helpers have automated tests.

```bash
pip install -r requirements-test.txt
pytest -q
```

AI part reconstruction, AI video, Marigold normals and MOSS audio inference require external model weights and compatible runtime support. This repository does not bundle model checkpoints. The reconstruction checkpoint has a separate model license/research-use notice; see `docs/MODEL_LICENSES.md`.

## Project structure

```text
app.py                         Gradio UI, Animation Studio and Level Forge orchestration
sonar2d_generator/layers.py         Painted mask extraction for foreground hand/mount layers
sonar2d_generator/mounts.py         1–4 rider seat layout validation and mount/rider compositing
sonar2d_generator/reconstruction.py AI inpainting, mask parsing and under/over compositing
sonar2d_generator/rigs.py           Anatomy rigs, 62 named action presets plus Custom, pose generation and turn cues
sonar2d_generator/attachments.py    Wrist-driven weapons, tools and handheld prop attachment
sonar2d_generator/wind.py           Root-anchored foliage wind simulation
sonar2d_generator/looping.py        AI-video loop seam correction
sonar2d_generator/motion_analysis.py Optical-flow and rig-joint audio event proposals
sonar2d_generator/normals.py        Marigold normals + temporal stabilization
sonar2d_generator/audio.py          Sound cue parsing and mixing
sonar2d_generator/audio_backend.py  Optional MOSS-SoundEffect integration
sonar2d_generator/export.py         Sprite sheets, previews, video and ZIP export
sonar2d_generator/level_forge.py    1–64 room graph, terrain, gameplay and Godot 3.x/4.x export
sonar2d_generator/level_art.py      Biome profile and optional Stable Diffusion environment artwork
sonar2d_generator/level_semantics.py DPT ADE20K semantic terrain-mask proposals
sonar2d_generator/autotile.py       Periodic texture and 47-variant 3x3-minimal autotile atlas
sonar2d_generator/godot3_templates.py Godot 3.x player/world/enemy/hazard/door/autotile scripts and scenes
sonar2d_generator/godot4_templates.py Godot 4.x gameplay scenes and TileMap / TileMapLayer autotile builders
examples/rigs/                 Editable starter rigs
notebooks/                     Optional notebooks
```

## License

Application source code: **GNU General Public License v3.0 only** (`LICENSE`). Third-party models, dependencies and user-supplied assets are subject to their own licenses and terms.
