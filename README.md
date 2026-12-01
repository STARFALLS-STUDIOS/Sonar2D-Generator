# Soñar2D Generator

**An open-source AI-assisted toolkit for 2D sprite animation and reference-guided platformer world creation.** Create character, creature, prop, and mount animations from images, then build editable 2D worlds for **Godot 3.x and Godot 4.x**.

[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/STARFALLS-STUDIOS/Sonar2D-Generator/blob/main/So%C3%B1ar2D%20Generator_AI_Colab.ipynb)

**Repository:** [STARFALLS-STUDIOS/Sonar2D-Generator](https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator)  
**Studio:** STARFALLS STUDIOS

---

## What it does

Soñar2D Generator provides three execution paths: a **native GTK4/libadwaita desktop application** for Linux, an optional Gradio browser interface, and a Google Colab notebook. The native desktop UI uses GTK widgets and calls the existing Python generation functions directly; it does not embed the browser UI. Its Motion Capture page and the Gradio/Colab Motion Capture panel both import pre-recorded video files, with optional second-angle upload. Image-mask editing, foreground hand cutouts, mount occlusion, and Level Forge terrain/hazard/normal masks are available as native GTK painting tools. It brings several 2D game-art workflows together:

- Generate or guide sprite motion from a source image.
- Import a pre-recorded phone video—or two synchronized angles—in GTK, Colab, or local Gradio, then retarget the tracked motion to the editable Humanoid rig. No live camera recording is required.
- Reconstruct selected missing or damaged image regions.
- Animate characters and creatures with editable 2D rigs.
- Fit humanoid starter rigs to the visible head/torso and separate leg silhouettes, reducing off-center placement on characters with long capes, tails, or oversized accessories. The visual rig canvas and mouse coordinates share one image-space transform, so the bones stay aligned with the loaded character.
- Attach weapons, tools, and riders with controllable layer ordering.
- Create reference-guided, multi-room platformer levels and export starter projects for Godot.

The project is a content-creation toolkit, not a finished game engine. Generated art, masks, animation, collisions, and gameplay scripts should be reviewed and edited before production use.

## Two explicit animation engines (v0.24.2 source)

- **AI image-to-video:** upload one start sprite and optionally add a middle and final keyframe. The local Wan2.1-Fun backend conditions on start/end images; a supplied middle keyframe is handled as two connected generation passes and restored at its exact frame index. AI inference requires a supported accelerator (NVIDIA CUDA, compatible AMD ROCm, or Apple Silicon MPS where the installed PyTorch/DiffSynth stack supports the selected model) and a first-run model download; it never silently falls back to CPU. No hosted AI API, credits or application generation quotas are used.
- **Layered skeletal animation:** upload every moving body part as its own transparent RGBA PNG (or one ZIP), using identical full-canvas dimensions and pixel registration. Edit the part manifest, validate the files and inspect the rest-pose composite before generating. The output ZIP includes the individual animated part frames and one sprite sheet per part. This is rigid pivot-based segment animation, not weighted mesh deformation; split every joint that needs to bend.

The previous one-image automatic layer extraction remains available as **Pose-guided 2D rig**. The engine selector dynamically changes the GTK and Gradio input forms. See [`docs/TWO_ENGINE_WORKFLOW.md`](docs/TWO_ENGINE_WORKFLOW.md).

**Release status:** v0.24.2 is the **Public Alpha**. The tag-triggered GitHub Actions workflow publishes it as a prerelease. Because prereleases do not replace the repository’s latest stable-release pointer, use the version-specific download link below.

## System requirements

Soñar2D has a lightweight CPU-capable core and optional model-heavy AI features. **A dedicated GPU is not required** for the native interface, browser interface, manual Layered animation, procedural rig animation, phone-video pose tracking/retargeting, deterministic image processing, or CPU height-gradient normal maps. AI video generation is a separate accelerator-dependent feature.

The figures below are practical planning guidance, not hard-coded installer checks. Actual memory and storage use depends on image dimensions, frame count, room count, enabled models, and the selected compute backend.

| Component | Minimum / baseline | Recommended for comfortable work |
| --- | --- | --- |
| Operating system | 64-bit Linux for the native desktop; official `.deb` targets Debian/Ubuntu `amd64` | Current supported Ubuntu LTS or Debian release with GTK 4 and libadwaita packages |
| Python (source install) | CPython 3.10–3.14 | CPython 3.11–3.13 where compatible wheels are available for your chosen AI stack |
| Desktop UI | GTK 4, libadwaita, PyGObject (`python3-gi` and `python3-gi-cairo`); X11 or Wayland display session | Latest distribution-supported GTK 4/libadwaita runtime |
| Browser UI | Modern desktop browser; GTK is not required for the Gradio interface | Current Chrome, Firefox, or Edge; run locally with `python launch_local.py` |
| System memory | 8 GB RAM for small projects and CPU-capable workflows | 16 GB RAM; 32 GB for large images, long sequences, or several optional models |
| CPU | 64-bit multi-core processor | 4 or more modern CPU cores for responsive image processing and exports |
| Free storage | 10 GB for the application runtime, Python packages, temporary files, and outputs | 50 GB or more when using multiple AI checkpoints; keep model cache and temporary download space on a fast SSD |
| GPU for core workflows | Not required | Any compatible GPU can accelerate selected optional operations |
| GPU for AI video / AI mocap | Supported accelerator and matching PyTorch/runtime build required; CPU inference is intentionally not used | 16 GB or more dedicated GPU memory is a sensible starting target for the T4-oriented Wan profile, but it is **not a guarantee or universal minimum**. Resolution, frame count, quantization and offload support affect the actual requirement |

### AI model storage and accelerator notes

- **Wan image-to-video and Wan Control:** each checkpoint is approximately 19 GB plus shared components and temporary download space. The weights are downloaded on first use and are not included in the installer. Keep at least 25–30 GB free for one Wan path; allow more when both image-to-video and Motion Capture Control are installed in the cache.
- **Level Forge AI room art/outpainting, AI reconstruction, and Marigold normals:** download separate Diffusers checkpoints. Their storage use is additional to the Wan weights. CPU execution may be possible for some of these optional pipelines, but it can be very slow; low-memory safeguards may select deterministic CPU normal generation instead of loading Marigold.
- **NVIDIA:** use a compatible NVIDIA driver and an NVIDIA CUDA-enabled PyTorch wheel selected from the [official PyTorch installer](https://pytorch.org/get-started/locally/). Soñar2D does not install or replace system GPU drivers.
- **AMD:** requires an exact supported GPU, Linux distribution, driver, ROCm release and ROCm-enabled PyTorch combination. Check [AMD ROCm compatibility](docs/AMD_ROCM.md) before installing.
- **Apple MPS:** available only when the operating system, PyTorch, DiffSynth and the selected checkpoint all support the required operators. It is not part of the official Linux `.deb` target.
- **OpenCL image processing:** optional acceleration on a compatible Intel device/runtime for selected image kernels only; it does not make Wan video diffusion run on an integrated GPU.
- **Internet:** required for first-time Python dependency and model downloads. Once dependencies and weights are cached, local workflows do not call a hosted generation API. You still need enough disk space for the cache.
- **Godot:** Godot 3.x or 4.x is not required to generate a project. Install the matching Godot version only when you want to open, inspect, edit, or run the exported project.

The `.deb` package resolves its Debian/Ubuntu system dependencies through `apt`, but it does not bundle PyTorch, GPU drivers, CUDA/ROCm runtimes, or model weights. See [Linux package setup](docs/LINUX_PACKAGE.md), [AMD ROCm notes](docs/AMD_ROCM.md), and [Level Forge](docs/LEVEL_FORGE.md) for backend-specific setup.

## Official Linux executable package (Debian/Ubuntu amd64)

The Public Alpha Linux build is distributed as an installable `.deb` package. Download `sonar2d-generator_0.24.1_amd64.deb` from the [Soñar2D Generator v0.24.2 GitHub prerelease](https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator/releases/tag/v0.24.2). It installs a launcher command (`sonar2d-generator`) and a GNOME application-menu entry. The package contains the Soñar2D application and native desktop metadata; the first launch prepares a Soñar2D-managed Python runtime in the application-data area and installs dependencies from a wheel bundled with the installer. **PyTorch and model weights are not bundled; graphics runtimes are not bundled either** because CPU, NVIDIA CUDA, AMD ROCm, and optional graphics compute runtimes differ by hardware and driver version, and model weights can be several gigabytes.

Download the [Debian/Ubuntu amd64 installer](https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator/releases/download/v0.24.1/sonar2d-generator_0.24.1_amd64.deb). The release also includes a source archive, SHA-256 checksums, and a release audit. Use the explicit v0.24.2 URL: prereleases are not selected by GitHub’s `/releases/latest/download/` endpoint.

Install it on Ubuntu/Debian amd64 with:

```bash
sudo apt install ./sonar2d-generator_0.24.1_amd64.deb
```

Launch **Soñar2D Generator** from the applications menu, or run:

```bash
sonar2d-generator
```

The first-launch setup opens a terminal wizard. It installs the app and AI client libraries **without installing PyTorch or Accelerate first**, then defaults to the official CPU-only PyTorch wheel. This CPU choice does not install NVIDIA CUDA, cuDNN, NCCL or AMD ROCm. NVIDIA CUDA and AMD ROCm are opt-in choices for computers with compatible GPUs. Display hardware detection is kept separate from compute-backend availability. Optional image-processing acceleration is shown only when a usable runtime is detected. Soñar2D does not install or replace system graphics drivers. Accelerate is added after the chosen Torch runtime with dependency resolution disabled, so it cannot silently pull a different GPU-enabled Torch build. NumPy and OpenCV are restricted to binary wheels. Model weights are cached separately under the XDG cache directory. To rerun setup after an interrupted install or update the runtime:

```bash
sonar2d-generator-setup
```

To force CPU-only PyTorch (including replacing a previous GPU-enabled Torch build inside the Soñar2D runtime), run:

```bash
sonar2d-generator-setup --cpu-only
```

To open the compute-backend chooser again, run `sonar2d-generator-setup --install-torch`. Optional image-processing acceleration is available only when a compatible system runtime is detected. To skip PyTorch entirely, use `sonar2d-generator-setup --skip-torch`.

This `.deb` targets **Debian/Ubuntu amd64**. It is not a self-contained offline bundle: apt installs GTK4/libadwaita system dependencies, first-run setup downloads Python packages, and AI checkpoints download when first used. Other Linux distributions can use the source-install path below. Windows packaging is planned separately; see [`packaging/WINDOWS_PACKAGING_ROADMAP.md`](packaging/WINDOWS_PACKAGING_ROADMAP.md).

To rebuild the Debian package from source:

```bash
scripts/build_linux_deb.sh
```

The package appears in `dist/`. Pushing a matching version tag (for this release, `v0.24.2`) triggers `.github/workflows/release-linux.yml`. It verifies that the tag matches `pyproject.toml`, runs the release test suite, builds the `.deb` and source archive, creates SHA-256 checksums, and publishes a GitHub **Public Alpha prerelease**. You do not need to create a second release manually.

## Current development build

**v0.24.2 is an untagged development build.** The current public GitHub release remains v0.24.1 until v0.24.2 is intentionally tagged and published. A locally built Debian package from this source is named `sonar2d-generator_0.24.2_amd64.deb`.

## Quick start: native GTK desktop application

The recommended local path is a **native GTK4/libadwaita application**. Navigation, source-image selection, Animation Studio forms, Level Forge forms, compute settings, model-cache inventory, and output status are native desktop widgets. Generation is run in-process through the shared Python backends; the app does not open a browser or start a Gradio server.

### 1. Install GTK4 and libadwaita (Ubuntu)

```bash
sudo apt update
sudo apt install python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1
```

### 2. Create a virtual environment that can access system GTK bindings

Run these commands from the project root:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Ubuntu's `python3-gi` bindings are installed through apt. Use `--system-site-packages` so the virtual environment can import them.

### 3. Install Soñar2D and AI client dependencies

This step intentionally does not install PyTorch or Accelerate:

```bash
python -m pip install -r requirements-local.txt
```

### 4. Install the CPU-only PyTorch runtime (recommended without a GPU)

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

This uses the official CPU wheel index and avoids NVIDIA CUDA/cuDNN/NCCL packages. For a compatible NVIDIA or AMD GPU, use the [official PyTorch selector](https://pytorch.org/get-started/locally/) instead. For AMD, check the [ROCm compatibility guide](docs/AMD_ROCM.md) first.

After the selected PyTorch build is installed, add Accelerate without dependency resolution:

```bash
python -m pip install --no-deps 'accelerate>=0.34.0'
```

Background removal is automatic and uses the built-in OpenCV CPU segmenter when `rembg` is not installed. No additional installation is required. For difficult or textured backgrounds, you may optionally install the higher-quality AI extractor:

```bash
python -m pip install -r requirements-background-removal.txt
```

If neither method can safely isolate a foreground, Soñar2D keeps the original image and continues the animation export; the result includes a background-removal report and a warning.

### 5. Launch the native application

```bash
python launch_gtk.py
```

The installed console command is also available:

```bash
sonar2d-gtk
```

To add Soñar2D Generator to the GNOME application menu:

```bash
./install_desktop.sh
```

Remove the shortcut with `./uninstall_desktop.sh`.

### Native desktop features

- **Animation Studio:** AI start/middle/final keyframe inputs; multi-file transparent-part uploads, part manifest editor, validation and rest-pose preview; dynamic engine-specific forms; editable rig controls, presets, loop timing, frame count, sprite-sheet columns, FPS, normal maps and optional sound.
- **Overview:** OS, CPU, RAM, GPU/VRAM, selected device, and cache summary.
- **Animation Studio:** source-image picker; editable AI reconstruction mask with paint/erase/undo/invert/clear; reconstruction prompt and compositing controls; weapon/tool image and grip controls; independent right- and left-hand foreground cutout painters; mount rider selection, seat-layout editor, and mount foreground occluder painter; animation presets, loop timing, frame count, sprite-sheet columns, FPS, normal maps and optional sound.
- **Level Forge:** primary and additional references, 1–64 rooms, Godot 3.x/4.x target, biome notes, optional environment art and semantic proposals, autotiles, gameplay scripts, dark rooms, torch lighting, and three native painted masks for terrain/platforms, hazards, and selective normal-map regions.
- **Model Cache:** downloaded model inventory, disk usage, and safe clearing of the dedicated Soñar2D Hugging Face cache.
- **Settings:** persistent compute selection, optional image-processing acceleration when available, and model-cache root selection.

All mask painting described above is available in the native GTK application; the optional Gradio browser interface remains as an alternative UI, not a requirement for advanced masking.

### CPU/GPU and persistent model storage

At launch or in Settings, choose:

- **Auto:** use a supported accelerator when the selected runtime is verified; otherwise use CPU. Display hardware and compute support are reported separately.
- **CPU:** force CPU inference using FP32 where appropriate. Large diffusion/video models can be very slow and memory-intensive on CPU.
- **GPU (NVIDIA CUDA):** requires a working NVIDIA driver and CUDA-enabled PyTorch build.
- **GPU (AMD ROCm):** requires a supported AMD GPU, supported Linux/driver/ROCm stack, and ROCm-enabled PyTorch build. The app rejects the mode if PyTorch does not identify an available HIP device.
- **OpenCL image operations:** an optional mode that appears only when a compatible OpenCL device and context are verified. It accelerates selected image kernels, not PyTorch diffusion inference.

The default persistent cache is `~/.cache/sonar2d-generator/huggingface/hub`. Preferences are saved under `~/.config/sonar2d-generator/settings.json` (respecting XDG environment variables). Changing device or cache settings unloads known model objects before the next generation job. Model files stay cached on disk until explicitly cleared.

Useful environment overrides:

```bash
SONAR2D_COMPUTE_MODE=CPU
SONAR2D_MODEL_CACHE_DIR=/mnt/fast-drive/sonar2d-models
SONAR2D_SETTINGS_FILE=/path/to/settings.json
```

### Local compute notes

- CPU mode uses FP32 for broader operator compatibility. NVIDIA CUDA and AMD ROCm use the PyTorch `cuda` device namespace and FP16 for Diffusers pipelines where supported; ROCm is identified through `torch.version.hip`.
- **AI image-to-video and AI pose-guided Motion Capture require an accelerator.** The local Wan2.1-Fun engines support NVIDIA CUDA, compatible AMD ROCm builds and Apple Silicon MPS where the installed DiffSynth/PyTorch stack supports the selected model. Soñar2D does not silently downgrade video diffusion to CPU. CPU-only systems retain the uploaded-part, deterministic rig-retarget, foliage and other CPU-capable workflows. See `docs/TWO_ENGINE_WORKFLOW.md` and `docs/MOTION_CAPTURE.md` for model downloads and hardware requirements.
- Optional MOSS audio, SAM 2, DPT, and diffusion features depend on their upstream packages and hardware support.
- The app caches model weights on disk. It loads pipelines lazily and unloads them when runtime settings change.

### Python 3.14 dependency note

Python 3.14 requires NumPy 2.5.5+ and OpenCV 5.1.0.95+ in the dependency markers. Soñar2D Generator asks pip to use binary wheels for NumPy and OpenCV. If your package index or mirror does not provide compatible wheels, setup stops with a clear wheel-resolution error rather than attempting a local NumPy compilation. You normally do **not** need to install Python development headers for the supported wheel-based install.

### Optional Gradio browser interface

The Gradio interface remains available as an alternative browser-based front end. Native GTK already includes the advanced painted-mask and foreground-hand workflows:

```bash
python launch_local.py
```

It binds to `127.0.0.1:7860` by default and opens a local browser tab. It does not create a public share link unless `--share` is explicitly passed. Use `--no-browser` to suppress automatic browser launch. The Colab notebook launches the same Gradio generation interface and includes the same pre-recorded-video Motion Capture upload workflow; it does not use a webcam or live camera.

## Quick start: Google Colab

The included notebook is the recommended starting point.

1. Open the [Soñar2D Generator Colab notebook](https://colab.research.google.com/github/STARFALLS-STUDIOS/Sonar2D-Generator/blob/main/So%C3%B1ar2D%20Generator_AI_Colab.ipynb).
2. In Colab, choose **Runtime → Change runtime type** and select a GPU runtime such as **T4**, when available.
3. Run the notebook cells from top to bottom. Allow the required Python packages and optional model weights to install or download.
4. Open the Gradio share link produced by the notebook.
5. Upload your source image, choose an animation or Level Forge workflow, adjust its settings, and generate an export.
6. For Motion Capture, expand **Motion Capture — import pre-recorded phone video(s)**, upload one existing phone video (optionally a second synchronized angle), and run tracking. Upload your character PNG to retarget and export. No webcam or live recording is used. Download your output before the Colab session ends.

Colab hardware availability and session limits vary. The pose-rig and foliage workflows are primarily CPU/OpenCV-based; AI video, image reconstruction, environment-art generation, AI normal estimation, and optional sound generation can require additional model downloads and GPU memory.

## Animation and asset tools

### Image-to-video animation

Use the AI image-to-video workflow for prompt-guided motion. This mode is intended for more expressive movement, but generated frames may change details or anatomy between frames. Review the output for flicker and visual inconsistencies.

### Phone-video motion capture

The native GTK application includes a Motion Capture page for one phone video or two time-aligned camera views. It uses MediaPipe Pose Landmarker to track 33 human body landmarks over time, stabilizes noisy tracks, fills only short confidence gaps, and converts the result into editable joint-angle keyframes for the Humanoid rig. The optional second angle provides confidence-weighted body-local recovery of occluded joints; it is not calibrated stereo triangulation. See [Motion Capture guide](docs/MOTION_CAPTURE.md) for filming, synchronization, setup, limitations, and export instructions.

### Pose-guided 2D rigging

Use the editable 2D rig when you need more repeatable movement while retaining the source artwork. Rigged exports now automatically create grouped cutout layers and use 2D linear-blend skeletal skinning; individual bone masks and weights are included for editing. Review the exported layers for overlaps and hidden regions before using the character in a game. Starter rig profiles cover:

- Humanoids
- Quadrupeds
- Six-legged insects
- Serpents
- Fish
- Birds
- Plants and grass
- Hinged props

The action library includes 62 named presets plus a custom mode. Actions include turns, ducking, jumping, flips, sliding, rolling, dodging, climbing, crawling, vaulting, attacks, blocking, aiming, tool use, pickups, throwing, drawing, and holstering. You can edit joint positions and author custom joint-angle keyframes in JSON.

In v0.21.0, source-image rig coordinates are transformed through the exact same contain-fit used for the output canvas. Humanoid idle presets pin both ankle/toe anchors and use a two-bone knee constraint so the feet do not slide during breathing motion. Walk/run presets add alternating stance-foot constraints. Custom authored keyframes remain authoritative and are not overridden by automatic foot locking.

Pose-guided 2D rigging now defaults to automatic rig-guided per-bone cutout layers and inverse-mapped linear-blend skeletal skinning. Each export includes grouped body-part layers (head, torso, arms, legs and residual silhouette/clothing), fine per-bone layers, masks, a layer manifest and compact skin weights. Short joint underlaps are extrapolated locally. Large hidden surfaces still require inpainting or source artwork because a single flat image cannot reveal unseen anatomy. See [Layered skeletal animation](docs/LAYERED_SKELETAL_ANIMATION.md) and the [production sprite workflow](docs/PRODUCTION_SPRITE_WORKFLOW.md).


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
- **Normal maps:** generate frame-aligned screen-space normals with pixel-grid detection, material/silhouette refinement, seamless tile support, OpenGL/DirectX channel options and temporal stabilization. These are 2.5D image-space estimates, not exact mesh normals.
- **Animated output preview:** after generation, the animated GIF plays at the bottom of the results beside the exact color sprite sheet; GTK and Motion Capture results expose the same playback experience.
- **Motion-aware sound cues:** analyze rig motion or optical flow to suggest cue timestamps. Optional sound-generation support can create clips and mix them into an exported soundtrack. Treat automatically suggested events as candidates and review them manually.

## Level Forge: reference-guided 2D worlds

Level Forge creates an editable multi-room platformer layout from one or more environment references. It supports **1–64 rooms**, up to 64 reference images, and up to 256 room connections.

Available workflows include:

- **Biome/style references:** references define shared visual style, palette, materials, lighting and motifs; they are not expected to be finished room images.
- **Connected AI room extension (default):** generate a seed room from the reference, then extend every neighbor from its actual generated parent using a shared inpainting canvas and feathered boundary. The room graph guides spatial continuation, with deterministic room-specific seeds.
- **Independent AI variations:** optional image-to-image room variations when spatial continuation is not required.
- **Automatic terrain proposals:** DPT ADE20K suggests likely floor/platform regions for each generated room. The masks are editable candidates, not authoritative collision data.
- **Autotiles:** generate a 47-variant 3×3-minimal atlas from a periodic texture sample. This is a starter autotile set, not a complete multi-material terrain library.
- **Dark rooms and torch lighting:** configure room darkness and include a flickering player torch that can be toggled with **T**. Optional light occluders provide shadows.
- **Selective normal maps:** generate normals only for chosen regions, such as rock, carved walls, crystals, wet stone, roots, or selected terrain. Unselected regions use a neutral normal.
- **Gameplay foundation:** optionally export starter movement, jump, dash, melee, health/damage, enemy, hazard, checkpoint, ability-pickup, and room-transition systems.

The default curated room graph reduces manual setup. You can leave its JSON editor blank and still get a connected 1–64-room world. Generated art, platform masks and collision must still be play-tested; AI does not know whether a specific jump is reachable or a doorway is correctly placed.

### Godot export targets

Choose the target in the Level Forge interface:

| Target | Tile workflow |
| --- | --- |
| Godot 3.5 / 3.6 | `TileSet` and `TileMap` |
| Godot 4.0–4.2 | `TileMap` terrain sets |
| Godot 4.3+ | `TileMapLayer` |

The export can include a world scene, room scenes, room graph, biome profile, terrain and hazard masks, collision polygons, autotile atlases, normal maps, torch lighting and occluders, and starter gameplay scenes/scripts.

**Review generated rooms and collision masks before using them in a game.** AI-generated art can hallucinate details, semantic segmentation can miss ledges or select decorative surfaces, and the gameplay scripts are foundations rather than a complete commercial game. Large worlds may also need scene streaming or other runtime optimization.


### Visual rigging and automatic coordinates

Animation Studio and Motion Capture open with a **visual rig editor** by default. After choosing a character image, Soñar2D fits the selected anatomy template to the visible image bounds. For humanoid images, **Auto-rig from character image** can use MediaPipe Pose Landmarker to detect shoulders, elbows, wrists, hips, knees, ankles, feet, and head landmarks. Detected coordinates are mapped to normalized source-image coordinates (0–1). If the model is unavailable or the image is not recognized as a human pose, the app falls back to an image-bounds-fitted starter rig and clearly labels it for manual review.

Drag joints directly on the image and fine-tune the selected joint's X/Y coordinates. The text-based JSON editor remains available through **Advanced: edit rig as JSON** and can be applied back to the visual editor. Non-humanoid profiles use a fitted anatomy template as the initial rig; review and adjust those joints for the specific creature.

Mount composition also opens with a visual seat editor: drag the numbered rider positions on the mount image and adjust X/Y/scale. The former JSON seat-layout editor is retained under an advanced toggle.


## Automatic background removal

Background removal is automatic and does not require the optional `rembg` package. Soñar2D first uses rembg when it is already installed; otherwise it uses the built-in OpenCV CPU segmenter for clean/solid backdrops. If a complex background cannot be separated confidently, the original image is retained and a warning is included in the export report rather than failing the animation. The optional `requirements-background-removal.txt` extra can improve difficult cutouts, but is not required for normal use.

## Automatic fallbacks on low-memory systems

The main animation export is prioritized over optional enhancements. Background removal uses OpenCV on the CPU when the optional rembg model is absent; if it cannot safely separate the subject, it retains the original image and records a warning. If less than 5 GiB of physical RAM is currently available and no accelerator is selected, normal-map generation uses the lightweight CPU height-gradient method rather than loading the larger Marigold model. In the same constrained CPU state, the sound model is not loaded; Soñar2D still saves the detected, timestamped sound-cue JSON and completes the sprite export. These fallbacks are recorded in the export metadata and status message. For full Marigold normals and generated audio, use a machine/runtime with more available memory or a supported GPU.

## Exported files

The sprite-animation export can include:

- Numbered color frames and sprite sheets
- Optional normal-map frames and sprite sheets
- Pose guides, rig data, and pose-sequence JSON for rig mode
- Grouped and per-bone character PNG layers, masks, skin weights, and layer manifest for rig mode
- Optional reconstructed asset, mask, and reconstruction report
- Optional accessory, foreground-hand, mount, and rider layers
- Optional motion-analysis data, sound cues, and soundtrack
- Animation preview GIF, source video, and export metadata

Level Forge creates a separate Godot project archive with the generated world, room scenes, scripts, atlases, masks, and validation/overview data.

## AI image-to-video expectations

The AI image-to-video mode is useful for motion exploration, but the current general-purpose model can alter character details across frames. Use the layered rig or motion capture for repeatable production moves. See [AI image-to-video assessment](docs/AI_VIDEO_ENGINE_ASSESSMENT.md).

## Documentation

- [Linux executable package](docs/LINUX_PACKAGE.md)

See the guides in [`docs/`](docs/):

- [Native GTK4 / libadwaita desktop application](docs/GTK_DESKTOP.md)
- [Phone-video motion capture and retargeting](docs/MOTION_CAPTURE.md)
- [Browser dashboard fallback and local runtime](docs/LOCAL_DASHBOARD.md)
- [AMD ROCm installation and troubleshooting](docs/AMD_ROCM.md)

- [Level Forge](docs/LEVEL_FORGE.md)
- [Lighting and normal maps](docs/LIGHTING_AND_NORMAL_MAPS.md)
- [Automatic optional processing and low-memory behavior](docs/AUTOMATIC_OPTIONAL_PROCESSING.md)
- [Godot 3 import guide](docs/GODOT3_IMPORT.md)
- [Godot 4 import guide](docs/GODOT4_IMPORT.md)
- [Rigging and controls](docs/RIGGING_AND_CONTROLS.md)
- [Weapon and tool handling](docs/WEAPONS_AND_HANDLING.md)
- [Weapon occlusion and mounts](docs/WEAPON_HAND_OCCLUSION_AND_MOUNTS.md)
- [AI part reconstruction](docs/AI_PART_RECONSTRUCTION.md)
- [Layered skeletal animation](docs/LAYERED_SKELETAL_ANIMATION.md)
- [AI image-to-video assessment](docs/AI_VIDEO_ENGINE_ASSESSMENT.md)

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
├── app.py                       # Shared Gradio application and workflow UI
├── launch_gtk.py                # Native GTK4/libadwaita desktop entrypoint
├── launch_local.py              # Optional Gradio browser fallback
├── local_dashboard.py           # Browser dashboard fallback panel
├── sonar2d_generator/
│   ├── gtk_app.py                # Native GTK UI and in-process workflow calls
│   ├── runtime.py                # Device preferences and model-cache management
│   └── ...                       # Animation, reconstruction, Level Forge, exporters
├── share/                        # Desktop menu entry and application icon
├── install_desktop.sh            # Install per-user GNOME app-menu shortcut
├── requirements-local.txt       # Local app + AI dependencies (PyTorch installed separately)
├── sonar2d_generator/            # Animation, reconstruction, export, runtime and Level Forge modules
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
- **Original STARFALLS STUDIOS art, audio, writing, standalone prompt packs, and original model weights/checkpoints:** CC BY-SA 4.0 — see [`LICENSE-ASSETS`](LICENSE-ASSETS).
- **Third-party software, model weights, and other external materials:** remain under their own upstream licenses and terms. They are not relicensed by the licenses above.

Read [`README-LICENSING.md`](README-LICENSING.md) and [`NOTICE.md`](NOTICE.md), and check the applicable upstream terms before downloading, redistributing, or commercially using third-party components.

## Contributing

Contributions, bug reports, and documentation improvements are welcome. Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request.

---

**Soñar2D Generator** is developed by **STARFALLS STUDIOS**.

