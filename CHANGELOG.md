# Changelog

## 0.24.1 — Public Alpha documentation and Linux release preparation

- Added a dedicated README system-requirements section for the native Linux desktop, source/browser install, Python/GTK dependencies, practical RAM and storage planning, and optional accelerator backends.
- Distinguished CPU-capable workflows from accelerator-required Wan video and AI Motion Capture, and documented the per-checkpoint model-cache budget without presenting VRAM estimates as hard guarantees.
- Clarified NVIDIA CUDA, AMD ROCm, conditional Apple MPS, Intel OpenCL scope, first-run downloads, and the optional Godot editor requirement.
- Aligned application, GTK, Python, Debian and source metadata to `0.24.1`; prepared version-specific Public Alpha download instructions and prerelease publishing.

## 0.24.0 — animated result playback, higher-quality normal maps and connected Level Forge

- Added an animated GIF playback panel at the bottom of the Gradio output page alongside the exact color sprite sheet; added the same frame-timed playback and side-by-side sheet view to native GTK animation and Motion Capture results.
- Normal-map generation now combines learned broad-form estimates with edge-aware perceptual material gradients and alpha-distance silhouette bevels; it preserves native dimensions/alpha, supports auto-detected or forced pixel-art grids, seamless periodic gradients, OpenGL/DirectX channel conventions and optical-flow temporal stabilization.
- Added matching normal quality controls to GTK and Gradio. Tiny flat placeholders are no longer falsely auto-classified as pixel art, preserving the Intel OpenCL fast path.
- Level Forge now defaults to a connected AI room-extension workflow: biome references establish style and palette, a seed room is generated, and each graph neighbor is outpainted from the actual updated parent room through a shared masked canvas. Independent img2img variations remain an explicit optional strategy.
- Expanded Level Forge documentation to distinguish style references from room outputs, explain connected graph traversal and identify generated terrain as an editable candidate rather than authoritative collision.
- Bumped application, GTK, Debian and Python package metadata to 0.24.0.

## 0.23.0 — loop closure and AI pose-guided motion capture

- Added motion-compensated optical-flow tail correction with premultiplied-alpha refinement and a deterministic blend fallback. The first frame is preserved and supplied final keyframes are protected and reported rather than silently altered.
- Added joint-angle and root-translation loop closure to phone-video retargeting, then feed the corrected curve into the AI pose-control guide.
- Added the local Wan2.1-Fun Control model path for mocap-to-sprite generation, with editable rig retarget as the CPU-capable alternative.
- Exposed prompt, negative prompt, inference steps, guidance, seed, one-shot/loop timing and correction-window controls in both GTK and Gradio Motion Capture exports.
- Added accelerator detection for NVIDIA CUDA, AMD ROCm and Apple MPS; AI diffusion refuses CPU fallback instead of degrading performance silently.
- Added archive inclusion of the pose-control MP4, source motion track and exact keyframes used.
- Updated runtime, model cache, hardware and loop-closure documentation.


## 0.22.0 — Two explicit animation workflows

- Added **Layered skeletal animation** using user-supplied transparent PNGs for every moving body part; full-canvas registration, shared dimensions, transparent alpha, manifest filenames, pivots and bone references are validated before generation.
- Added per-part source layers, per-frame animated part exports and an individual sprite sheet for every part. No missing anatomy is fabricated in this mode.
- Added **AI image-to-video** using the local Wan2.1-Fun 1.3B first/last-frame pipeline with optional start, middle and final images. Middle keyframes are implemented as two conditioned segments; supplied keyframes are restored at their exact output indices after post-processing.
- Added engine-specific dynamic controls in the native GTK and Gradio interfaces.
- Added advisory frame-quality analysis for near-static sequences, missing/empty frames, silhouette area changes and loop seams. Reports are exported in each job ZIP.
- Added an optional setup script that installs the local Wan runtime while preserving the existing torch/torchvision versions. Model inference remains local; no hosted API or app usage quota is introduced.
- Retained the one-image automatic skeletal decomposition workflow as a separate Pose-guided 2D rig mode.

## v0.21.0 — automatic layered reconstruction and skeletal skinning

- Added rig-guided automatic per-bone character layer extraction with overlap masks, short joint underlaps, editable PNG parts, mask PNGs, layer manifest and compact per-pixel skin weights.
- Added inverse-mapped 2D linear-blend skeletal skinning as the default rigged animation deformation path; the previous whole-sprite inverse-distance warp remains available as a compatibility fallback.
- Applied layered skinning to the primary character/creature rig and rider characters; mount and rider layer source assets are included in the export archive.
- Added explicit review flags for inferred part masks and underlap extrapolation. Fully occluded anatomy is not falsely claimed to be reconstructed from one image; substantial hidden regions still use the dedicated inpainting workflow.
- Updated animation UI, GTK messaging, README, rigging guide and AI image-to-video assessment.
- Generalized general-purpose UI copy so hardware-specific diagnostics are not repeated in product messaging.


## v0.20.0 — rig coordinate alignment, grounded idle and cutout edge cleanup

- Fixed the original-image to output-canvas coordinate mismatch: the rig now receives the same contain-fit scaling and letterbox offsets as the sprite before deformation.
- Added procedural humanoid idle foot locking with two-bone knee compensation; walk/run cycles now constrain the active stance foot, while custom keyframes remain user-authored.
- Added anti-aliased edge-colour decontamination to the OpenCV matte fallback to reduce white/bright halos on dark sprite edges.
- Corrected normal-map metadata so CPU height-gradient output is identified as an approximation, not mislabeled as Marigold.
- Added a production-sprite workflow guide explaining the limits of a flattened PNG and the recommended layered-art path for reliable limb/cloth occlusion.
- Retained the v0.19.4 Intel PCI/OpenCL capability reporting and setup safeguards.

## v0.19.4 — accurate Intel GPU capability reporting

- Added independent PCI/sysfs detection for Intel display controllers, including exact `8086:041e` identification as Intel HD Graphics 4400 (Haswell / Gen7).
- Reports the bound kernel driver and DRM render node independently from OpenCL and PyTorch GPU inference.
- Shows Intel HD 4400 as detected hardware with limited graphics capability, no validated PyTorch XPU backend, and CPU AI inference when no compute ICD exists.
- OpenCL status distinguishes a missing PyOpenCL binding, an unregistered system ICD, and `clinfo` reporting zero platforms.
- Hides the Intel OpenCL compute option unless an Intel GPU context is successfully created; stale saved Intel selections fall back to Auto.
- Intel OpenCL setup now checks for a system platform before installing PyOpenCL and does not install a graphics driver.
- Updated Overview, Settings, local dashboard, README and Intel compatibility guide to avoid conflating PCI detection with compute support.
- Added regression tests for PCI ID mapping, `i915`/render-node reporting, zero-platform OpenCL, PyTorch XPU status and dynamic compute-mode availability.


## v0.19.3 — Intel OpenCL image acceleration for older integrated graphics

- Added optional Intel OpenCL device detection independent of PyTorch.
- Added a PyOpenCL OpenCL 1.2 height-gradient normal-map kernel for compatible Intel GPU ICDs.
- Added a separate Intel OpenCL mode; PyTorch/Diffusers inference remains on CPU for Intel HD Graphics 4400.
- Added a setup option that installs CPU PyTorch plus the optional PyOpenCL wheel, probes the existing system driver, and never installs or replaces graphics drivers.
- Added Intel display-controller and OpenCL status reporting in the Overview page.
- Documented Haswell/Gen7.5 driver limitations and the distinction between Intel OpenCL and modern PyTorch XPU.
- Added CPU fallback on OpenCL detection, compilation, or kernel-execution failure.
- Added Intel OpenCL device/kernel/setup regression tests; 226 tests pass in the release audit.


## v0.19.2 — automated optional processing and failure-safe exports

- Replaced the hard rembg requirement with automatic CPU OpenCV foreground extraction; optional rembg is used only when already installed and falls back on failure.
- Background removal failure now retains the original image, records a report, and never blocks the animation export.
- Normal-map generation falls back to CPU height-gradient normals when Marigold is unavailable or fails; temporal stabilization failures retain unsmoothed normal maps.
- Optional sound-effect model failures now preserve timestamped sound-cue JSON and finish the animation export instead of aborting the job.
- Updated GTK/Gradio labels, README and setup documentation to describe automatic behavior and optional enhancements.
- Added regression tests for solid-background extraction and optional-feature fallback behavior.


## v0.19.1 — rig canvas transform and silhouette-aware auto-fit

- Fixed a leaked Cairo transform in the rig and mount canvases that applied image translation/scaling twice, shifting bones away from the artwork and pointer positions.
- Made joint/seat handles and labels render at consistent screen-space sizes so they remain visible when a tall character is fitted into a wide canvas.
- Added a silhouette-aware humanoid fallback that estimates the head/body axis, shoulder/arm contours, and separate left/right leg anchors instead of centering a rig on a cape- or tail-expanded bounding box.
- Preserved the silhouette-fit report when MediaPipe is unavailable, including its manual-review note.
- Prefer the silhouette-aware fit for clean game-art sprites; reserve MediaPipe still-image landmarks for artwork without a usable foreground silhouette.
- Added regression tests for transform restoration, canvas coordinate round-trips, cape-biased silhouette fitting, and the reference character proportions.


## v0.19.0 — Visual auto-rigging and guided editing

- Added a native image-backed visual rig editor as the default in Animation Studio and Motion Capture. Users can drag joints over the source image and fine-tune normalized X/Y coordinates.
- Added one-click humanoid auto-rigging from a still character image using MediaPipe Pose Landmarker. The result maps shoulders, elbows, wrists, hips, knees, ankles, toes, chest, spine, neck and head onto the Humanoid rig.
- Added fitted template-coordinate generation for non-humanoid profiles and a clearly labelled fallback when a human pose cannot be detected.
- Kept the JSON rig editor behind an explicit Advanced toggle, with an Apply JSON action to synchronize edits back to the visual canvas.
- Replaced the default mount seat-layout JSON area with a visual seat editor for dragging rider anchors and adjusting X/Y/scale; JSON remains available as an advanced option.
- Collapsed reconstruction, prop/hand-cutout, mount/occlusion and detailed motion-capture settings by default to reduce initial page length.
- Updated the sidebar wordmark to the full product name, Soñar2D Generator, and retained company attribution only in About/legal metadata.
- Restored conditional custom-motion instructions: the text field is visible only when the Custom animation preset is selected.
- Added regression tests for MediaPipe joint mapping, automatic template fitting, coordinate bounds, visual-editor defaults and advanced JSON toggles.

## v0.18.3 — pre-recorded video Motion Capture in Colab and local Gradio

- Added a Gradio Motion Capture panel that imports one pre-recorded primary phone video and an optional synchronized second angle. The video input is upload-only; no webcam/live recording permission is requested.
- Added a two-stage workflow in Colab and optional local Gradio: track the uploaded video(s), download raw landmark-track JSON and editable Humanoid keyframe JSON, then upload a character PNG and export sprite sheets/GIF/MP4/ZIP.
- Reused the same MediaPipe processing and retarget/export backend as the native GTK desktop application.
- Added MediaPipe Pose Landmarker to the Colab requirements; local GTK continues to use the same optional `mocap` extra.
- Updated README, Motion Capture documentation, notebook instructions, package version metadata, and release-integrity tests.


## v0.18.0 — phone-video motion capture and retargeting

- Added a native GTK Motion Capture workflow accepting one phone video or an optional second synchronized camera angle.
- Added optional MediaPipe Pose Landmarker Lite, Full, and Heavy model downloads into the Soñar2D model cache.
- Added timestamp-aligned, confidence-weighted body-local fusion for second-view fallback. This is not calibrated stereo reconstruction.
- Added per-joint confidence filtering, bounded short-gap interpolation, isolated landmark spike rejection, bidirectional temporal smoothing, and monotonic timestamp handling.
- Added editable Humanoid-rig retargeting to joint-angle and root-motion keyframes, then routed those keyframes through the existing sprite export pipeline.
- Added tracking preview, persisted track/keyframe JSON, configurable sampling rate, confidence threshold, smoothing, sync offset, and root travel.
- Improved phone-video stability: validate clips and timestamps, sanitize invalid confidence/coordinates, and write preview videos through temporary files before finalizing.
- Added motion capture documentation, optional `mocap` dependency, Colab separation notes, and synthetic tracking/retarget regression tests.


## v0.17.3 — CPU-only PyTorch install by default

- Removed `accelerate` from the default `ai` extra because it declares a PyTorch dependency; a generic PyPI resolution selected a CUDA-enabled Torch wheel and pulled in NVIDIA CUDA/cuDNN/NCCL libraries on CPU-only systems.
- The Linux first-run setup now installs the CPU-only PyTorch wheel from the official `download.pytorch.org/whl/cpu` index by default. NVIDIA CUDA and AMD ROCm remain opt-in choices.
- Installs Accelerate only after the user-selected Torch runtime, using `--no-deps` so pip cannot replace CPU Torch with a CUDA build.
- Verifies that CPU selection produced a PyTorch build without CUDA or HIP metadata.
- Removes orphaned `nvidia-*` and `cuda-*` distributions from the Soñar2D-managed virtual environment only when CPU-only mode is explicitly selected; system packages are never removed.
- Added `sonar2d-generator-setup --cpu-only` to repair/replace an existing GPU-enabled Torch build with CPU-only Torch.
- Updated README, Linux setup guide, dependency comments, package version metadata and regression tests.


## v0.17.2 — Python 3.14 dependency installation hotfix

- Removed the obsolete `numpy<2.0` cap that forced Python 3.14 to select NumPy 1.26.4 and attempt a source build.
- Added Python 3.14 dependency markers requiring NumPy 2.5.5+ and OpenCV 5.1.0.95+; Python 3.10–3.13 resolve the newest compatible wheels from the general minimums.
- First-run setup now requires binary wheels for NumPy and OpenCV, preventing slow source builds and missing-header failures.
- The Debian package build now creates and embeds the Soñar2D application wheel at `/usr/share/sonar2d-generator/wheels`; first-run setup installs that wheel instead of building metadata inside root-owned `/opt`.
- Added a writable staging fallback for source/developer installs and an early Python 3.10–3.14 version check.
- Updated README, Linux package guide, metadata, and CI matrix to include Python 3.14.

## v0.17.0 — official Linux desktop installer

- Added an installable Debian/Ubuntu amd64 `.deb` package with a launcher command and GNOME application-menu entry.
- Added a first-run user-space runtime bootstrapper: application dependencies are installed into a per-user virtual environment, never by running pip as root.
- Added CPU-only, NVIDIA CUDA and AMD ROCm PyTorch installation choices using the official PyTorch wheel index; PyTorch can also be skipped for non-torch workflows.
- Kept large model weights out of the installer; they download on demand into the persistent model cache.
- Added Linux package build scripts, Debian metadata, AppStream metainfo, runtime setup/uninstall instructions and a Windows packaging roadmap.
- Updated version metadata, release notes, README and package integrity tests.


## v0.16.0 — native painted-mask editing and AMD ROCm support

- Completed native GTK mask painting for AI hidden-part reconstruction, right/left foreground hand cutouts, mount foreground occlusion, Level Forge terrain/platforms, hazards, and selective normal-map regions.
- Connected all painted masks directly to the existing sprite and Level Forge generation pipelines; mask editing no longer requires the optional Gradio browser UI.
- Added brush sizing, paint/erase, undo, invert, clear, image-dimension masks, and visible selected-region overlays in the native editor.
- Added explicit GPU (AMD ROCm) detection alongside NVIDIA CUDA, with saved settings validation and PyTorch HIP backend reporting.
- Added AMD ROCm compatibility/install guidance and clarified that exact GPU, OS, ROCm, PyTorch, and optional-model support remain hardware/model dependent.
- Updated README, GTK documentation, browser-fallback documentation, and release-integrity tests.

## v0.15.0 — native GTK4/libadwaita desktop application

- Added a real GTK4/libadwaita desktop application built entirely from native GTK widgets; it does not embed or open the Gradio browser UI.
- Added native Overview, Animation Studio, Level Forge, Model Cache, Settings and About pages.
- Connected the desktop Animation Studio and Level Forge forms directly to the existing shared Python generation functions.
- Added native file selection for source sprites, primary biome references, and additional room references.
- Added persistent Auto / CPU / GPU (CUDA) settings, model cache directory selection, model inventory, and dedicated-cache clearing.
- Added a desktop launcher entry and app icon plus an installer for the current user session.
- Added a GTK-only entry point and console command that configure local mode/cache before importing generation callbacks, without constructing the Gradio UI; the Colab notebook and browser fallback remain available.
- Updated setup documentation, project metadata, console scripts, source manifest and regression tests for the native GTK path.


## v0.14.0 — local browser dashboard, device selection and model caching

- Added `launch_local.py` as a separate local launch path; the Colab notebook remains a separate workflow.
- Added a GNOME/Adwaita-inspired local dashboard panel with CPU/RAM/GPU status, compute selection, model-cache inventory, refresh, and safe cache clearing.
- Added persistent `Auto`, `CPU`, `GPU (CUDA)` preferences and validation for explicit CUDA mode.
- Added a dedicated Hugging Face cache under `~/.cache/sonar2d-generator` with a configurable cache root and persisted settings.
- Updated video, inpainting, normal estimation, environment-art, semantic segmentation, SAM2, and optional audio backends to resolve the shared runtime device.
- Added CPU FP32 inference paths and CUDA FP16/BF16 selection where the backend supports it.
- Added local installation requirements and setup documentation without forcing a PyTorch CPU/CUDA wheel choice.
- Added tests for local runtime preferences, device resolution, cache safety, and separate Colab/local launch paths.
- Kept optional Colab setup untouched; updated backend errors to describe both local and Colab installation routes.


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
