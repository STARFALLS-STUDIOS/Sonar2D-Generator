# Soñar2D Generator

**An open-source AI-assisted toolkit for 2D sprite animation and reference-guided platformer world creation.** Create character, creature, prop, and mount animations from images, then build editable 2D worlds for **Godot 3.x and Godot 4.x**.

[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/STARFALLS-STUDIOS/Sonar2D-Generator/blob/main/So%C3%B1ar2D%20Generator_AI_Colab.ipynb)

**Repository:** [STARFALLS-STUDIOS/Sonar2D-Generator](https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator)  
**Studio:** STARFALLS STUDIOS

---

## What it does

Soñar2D Generator is a Python/Gradio application designed to run in Google Colab. It brings several 2D game-art workflows together:

- Generate or guide sprite motion from a source image.
- Reconstruct selected missing or damaged image regions.
- Animate characters and creatures with editable 2D rigs.
- Attach weapons, tools, and riders with controllable layer ordering.
- Create reference-guided, multi-room platformer levels and export starter projects for Godot.

The project is a content-creation toolkit, not a finished game engine. Generated art, masks, animation, collisions, and gameplay scripts should be reviewed and edited before production use.

## Quick start: Google Colab

The included notebook is the recommended starting point.

1. Open the [Soñar2D Generator Colab notebook](https://colab.research.google.com/github/STARFALLS-STUDIOS/Sonar2D-Generator/blob/main/So%C3%B1ar2D%20Generator_AI_Colab.ipynb).
2. In Colab, choose **Runtime → Change runtime type** and select a GPU runtime such as **T4**, when available.
3. Run the notebook cells from top to bottom. Allow the required Python packages and optional model weights to install or download.
4. Open the Gradio share link produced by the notebook.
5. Upload your source image, choose an animation or Level Forge workflow, adjust its settings, and generate an export.
6. Download your output before the Colab session ends.

Colab hardware availability and session limits vary. The pose-rig and foliage workflows are primarily CPU/OpenCV-based; AI video, image reconstruction, environment-art generation, AI normal estimation, and optional sound generation can require additional model downloads and GPU memory.

## Animation and asset tools

### Image-to-video animation

Use the AI image-to-video workflow for prompt-guided motion. This mode is intended for more expressive movement, but generated frames may change details or anatomy between frames. Review the output for flicker and visual inconsistencies.

### Pose-guided 2D rigging

Use the editable 2D rig when you need more repeatable movement while retaining the source artwork. Starter rig profiles cover:

- Humanoids
- Quadrupeds
- Six-legged insects
- Serpents
- Fish
- Birds
- Plants and grass
- Hinged props

The action library includes 62 named presets plus a custom mode. Actions include turns, ducking, jumping, flips, sliding, rolling, dodging, climbing, crawling, vaulting, attacks, blocking, aiming, tool use, pickups, throwing, drawing, and holstering. You can edit joint positions and author custom joint-angle keyframes in JSON.

A single flat image cannot reveal the real geometry or appearance of unseen sides. Rig-based turns use 2.5D deformation cues; accurate new viewpoints need additional artwork or a generative workflow.

### AI-assisted hidden-part reconstruction

Paint a mask over the region to reconstruct and provide a text description. The inpainting workflow can propose missing or damaged areas such as limbs, hands, feet, tails, fins, antennae, leaves, or armor.

Two compositing approaches are available:

- **Behind original:** place reconstructed pixels behind the original transparent sprite.
- **Replace masked region:** replace the selected pixels on the source image.

Generated regions are plausible interpretations, not recovery of ground-truth unseen details. Inspect the result and correct the mask or prompt as needed.

### Weapons, tools, and hand layering

Attach transparent weapon or tool sprites to a rig. The attachment controls include grip points, scale, angle, hand selection, two-handed grips, and render order. Optional foreground hand masks let the hand/fingers be composited in front of the handle for more convincing overlap.

### Mounts and multiple riders

The mount workflow supports one mount with **1–4 separate rider images**. Mount and riders use independent 2D animation tracks; editable seat anchors position the riders. An optional foreground mount layer can overlap the riders (for example, a saddle edge or near-side body part).

This is a 2D composition system with editable anchors, not a 3D riding-physics or contact solver.

### Foliage, looping, normals, and sound

- **Foliage wind:** animate isolated plants with an anchored 2D displacement field.
- **Loop correction:** crossfade the end of an AI-video sequence toward its first frame and report endpoint error. A crossfade can soften a visible seam but does not guarantee physically periodic motion.
- **Normal maps:** estimate screen-space normals and optionally stabilize them between frames. These are 2.5D image-space effects, not exact mesh normals.
- **Motion-aware sound cues:** analyze rig motion or optical flow to suggest cue timestamps. Optional sound-generation support can create clips and mix them into an exported soundtrack. Treat automatically suggested events as candidates and review them manually.

## Level Forge: reference-guided 2D worlds

Level Forge creates an editable multi-room platformer layout from one or more environment references. It supports **1–64 rooms**, up to 64 reference images, and up to 256 room connections.

Available workflows include:

- **Biome profile:** analyze reference palettes and style notes, then use room-specific prompts to guide variations.
- **Environment artwork:** optionally generate room backgrounds with an image-to-image model. This can produce stylistically related rooms, but it does not guarantee seamless visual continuity across doorways.
- **Terrain proposals:** optional DPT ADE20K semantic segmentation can suggest likely ground and platform regions. Treat these as editable suggestions, not authoritative collision data.
- **Region proposals:** optional SAM 2.1 masks can help identify image regions. Review and refine all masks manually.
- **Autotiles:** generate a 47-variant 3×3-minimal atlas from a periodic texture sample. This is a starter autotile set, not a complete multi-material terrain library.
- **Dark rooms and torch lighting:** configure room darkness and include a flickering player torch that can be toggled with **T**. Optional light occluders provide shadows.
- **Selective normal maps:** generate normals only for chosen regions, such as rock, carved walls, crystals, wet stone, roots, or selected terrain. Unselected regions use a neutral normal.
- **Gameplay foundation:** optionally export starter movement, jump, dash, melee, health/damage, enemy, hazard, checkpoint, ability-pickup, and room-transition systems.

### Godot export targets

Choose the target in the Level Forge interface:

| Target | Tile workflow |
| --- | --- |
| Godot 3.5 / 3.6 | `TileSet` and `TileMap` |
| Godot 4.0–4.2 | `TileMap` terrain sets |
| Godot 4.3+ | `TileMapLayer` |

The export can include a world scene, room scenes, room graph, biome profile, terrain and hazard masks, collision polygons, autotile atlases, normal maps, torch lighting and occluders, and starter gameplay scenes/scripts.

**Review generated rooms and collision masks before using them in a game.** AI-generated art can hallucinate details, semantic segmentation can miss ledges or select decorative surfaces, and the gameplay scripts are foundations rather than a complete commercial game. Large worlds may also need scene streaming or other runtime optimization.

## Exported files

The sprite-animation export can include:

- Numbered color frames and sprite sheets
- Optional normal-map frames and sprite sheets
- Pose guides, rig data, and pose-sequence JSON for rig mode
- Optional reconstructed asset, mask, and reconstruction report
- Optional accessory, foreground-hand, mount, and rider layers
- Optional motion-analysis data, sound cues, and soundtrack
- Animation preview GIF, source video, and export metadata

Level Forge creates a separate Godot project archive with the generated world, room scenes, scripts, atlases, masks, and validation/overview data.

## Documentation

See the guides in [`docs/`](docs/):

- [Level Forge](docs/LEVEL_FORGE.md)
- [Lighting and normal maps](docs/LIGHTING_AND_NORMAL_MAPS.md)
- [Godot 3 import guide](docs/GODOT3_IMPORT.md)
- [Godot 4 import guide](docs/GODOT4_IMPORT.md)
- [Rigging and controls](docs/RIGGING_AND_CONTROLS.md)
- [Weapon and tool handling](docs/WEAPONS_AND_HANDLING.md)
- [Weapon occlusion and mounts](docs/WEAPON_HAND_OCCLUSION_AND_MOUNTS.md)
- [AI part reconstruction](docs/AI_PART_RECONSTRUCTION.md)

## Run the tests

The test suite is designed to exercise deterministic helpers without requiring model weights for AI inference.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q
```

AI video, inpainting, AI normal estimation, environment-art generation, and optional sound generation require their respective model weights and runtime dependencies. Model checkpoints are not bundled with this repository. Each downloaded checkpoint remains under its own upstream terms; the project licenses do not relicense model weights or datasets.

## Project layout

```text
.
├── app.py                       # Gradio application and workflow UI
├── sonar2d_generator/            # Animation, reconstruction, export, and Level Forge modules
├── docs/                         # User and engine-export guides
├── examples/                     # Example rigs and sample configurations
├── tests/                        # Automated tests
├── requirements-colab.txt        # Main Colab runtime dependencies
├── requirements-background-removal.txt
├── requirements-test.txt
├── Soñar2D Generator_AI_Colab.ipynb
├── LICENSE-CODE
├── LICENSE-ASSETS
├── README-LICENSING.md
└── NOTICE.md
```

## Licensing

This repository uses separate licenses for original code and original creative assets:

- **Application code:** GNU GPLv3 — see [`LICENSE-CODE`](LICENSE-CODE).
- **Original STARFALLS STUDIOS art, audio, writing, prompts, presets, and other creative assets:** CC BY-SA 4.0 — see [`LICENSE-ASSETS`](LICENSE-ASSETS).
- **Third-party software, model weights, and other external materials:** remain under their own upstream licenses and terms. They are not relicensed by the licenses above.

Read [`README-LICENSING.md`](README-LICENSING.md) and [`NOTICE.md`](NOTICE.md), and check the applicable upstream terms before downloading, redistributing, or commercially using third-party components.

## Contributing

Contributions, bug reports, and documentation improvements are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request.

---

**Soñar2D Generator** is developed by **STARFALLS STUDIOS**.
