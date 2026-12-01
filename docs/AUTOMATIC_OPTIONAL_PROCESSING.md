# Automatic optional processing and low-memory behavior

Soñar2D prioritizes completing the primary color-animation export. Optional image/audio enhancements must not turn a valid animation into a failed job merely because an extra model is unavailable.

## Background removal

Background removal is on-demand and CPU-capable. The application first tries `rembg` only if it is already installed and usable. Otherwise, it uses the built-in OpenCV CPU segmenter. The built-in path works best with clean, solid, or edge-consistent backdrops such as white character-reference backgrounds.

If the built-in segmenter cannot confidently identify a background, it keeps the original image rather than risking removal of character pixels. The application continues the animation export and records the method/result in `background_removal_report.json` and the export metadata. The setup does not need to install `rembg` manually.

For complex textured backdrops, the optional `requirements-background-removal.txt` package set installs rembg/ONNX as a higher-quality enhancement. It is not a core dependency.

## Normal maps on constrained machines

When less than 5 GiB of physical RAM is available and no supported accelerator is active, the application uses the CPU height-gradient normal estimator instead of loading the larger Marigold diffusion model. It records `normal_generation_method: "CPU height-gradient fallback"` in the export metadata. This is a useful 2.5D bump approximation, not the same learned estimate as Marigold.

When enough resources are available, Soñar2D attempts Marigold. If the model cannot load or inference fails, it falls back to the CPU normal estimator. If temporal smoothing fails, the unsmoothed normal maps are kept.

## Sound effects on constrained machines

When less than 5 GiB of physical RAM is available and no supported accelerator is active, Soñar2D does not load the large sound-generation model. It saves detected/manual event timings to `audio/sound_cues.json`, records a warning, and completes the sprite export without a generated soundtrack.

When resources permit, it attempts the configured sound backend. If the model package, checkpoint, network, or inference is unavailable, Soñar2D still preserves the cue JSON and completes the animation. The status panel and export metadata report that sound was skipped.

## What remains required

The selected primary animation engine still needs its own runtime. Pose-guided rigging and foliage use lightweight CPU processing. AI image-to-video, AI inpainting, Marigold normals, and model-generated sound require their corresponding model dependencies/weights and can be resource-intensive. Optional fallbacks protect the primary export from optional enhancement failures; they cannot make a large diffusion model fit into insufficient RAM/VRAM.
