# Native GTK4 / libadwaita desktop application

Soñar2D Generator includes a **native GTK4/libadwaita desktop application**. Its navigation, forms, file pickers, mask editors, runtime settings, model inventory and status views are GTK widgets; it does not embed the Gradio web page in a WebKit view. The application calls the existing Python sprite-generation and Level Forge functions in-process.

The Colab notebook and optional Gradio browser interface remain available as separate execution paths. The native GTK app now includes the advanced painted-mask and foreground-hand editing workflows described below.

## Supported desktop stack

- GTK 4
- libadwaita 1.x
- PyGObject (`python3-gi`)
- Python 3.10+
- Linux desktop session with an available GTK display backend (GNOME recommended)

The GTK bindings are installed from the operating system packages, not from pip. Use the same system Python to create the virtual environment so it can see the apt-provided PyGObject bindings.

## Ubuntu installation

### 1. Install GTK and libadwaita system packages

```bash
sudo apt update
sudo apt install python3-gi python3-gi-cairo python3-cairo gir1.2-gtk-4.0 gir1.2-adw-1
```

### 2. Create a virtual environment that can see system GTK bindings

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Do **not** omit `--system-site-packages` when using Ubuntu's `python3-gi` package. A normal isolated venv will not see the apt-installed GTK bindings.

### 3. Install the project and AI client dependencies

This intentionally does **not** install PyTorch or Accelerate:

```bash
python -m pip install -r requirements-local.txt
```

### 4. Install a hardware-specific PyTorch runtime

For a computer without an NVIDIA or AMD GPU, use CPU-only PyTorch:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

This official CPU index avoids installing NVIDIA CUDA, cuDNN and NCCL packages. For NVIDIA CUDA or supported AMD ROCm, use the matching command from the [official PyTorch selector](https://pytorch.org/get-started/locally/). Check [AMD ROCm compatibility](AMD_ROCM.md) before selecting ROCm.

After installing the selected Torch build, add the optional offload helper without dependency resolution:

```bash
python -m pip install --no-deps 'accelerate>=0.34.0'
```

This order prevents Accelerate's Torch dependency from replacing a CPU build with a generic CUDA-enabled PyTorch package.

Background removal works automatically with the built-in OpenCV CPU segmenter. No manual installation is required. `requirements-background-removal.txt` installs the optional rembg/ONNX AI extractor for more difficult backgrounds; it is an enhancement, not a prerequisite.

### 5. Launch the GTK application

```bash
python launch_gtk.py
```

After installation, the console entry point is also available:

```bash
sonar2d-gtk
```

The native desktop app does not start a Gradio server, does not open a browser, and does not expose a public share URL. The GTK module imports lazily, so running tests and building the Python package does not require GTK installed.

## Add an application-menu shortcut

With the project virtual environment activated:

```bash
./install_desktop.sh
```

This creates a per-user desktop entry under `~/.local/share/applications` and copies the application icon under `~/.local/share/icons`. The entry points to the Python interpreter and project directory that were active when the installer ran. Remove it with `./uninstall_desktop.sh`.

## Native pages and editing tools

- **Overview:** detected OS, Python, CPU, RAM, GPU/VRAM, active compute setting and cache usage.
- **Animation Studio:** source image, asset category, rig/motion mode, action preset, frame count, sheet columns, FPS, normal-map and optional sound settings. The visual rig editor is the default; drag the joints on the source image and adjust normalized X/Y fields. Use the Auto-rig action to detect humanoid landmarks, or fit an anatomy template for non-humanoids. JSON editing is an opt-in advanced toggle.
- **Motion Capture:** one phone video or a second synchronized angle; MediaPipe pose tracking, confidence-based gap handling, smoothing, dual-view fallback fusion, editable Humanoid keyframes, and sprite retarget export. See [Motion Capture guide](MOTION_CAPTURE.md).
- **AI hidden-part reconstruction mask:** paint the region to regenerate; set brush size; erase; undo; invert; clear; describe the missing part; choose behind-original or replace-masked compositing; and set inference steps/seed.
- **Weapon/tool attachments:** choose the prop image, handling style, primary/secondary grip coordinates, scale, angle, opacity and compositing order.
- **Foreground hand cutouts:** separate native right-hand and left-hand mask editors let you paint the hand/finger pixels that should appear above a weapon/tool handle. Each editor supports paint, erase, brush sizing, undo, invert and clear.
- **Mounts and riders:** choose up to four rider images, select the riding action, and position riders in the visual seat editor by dragging numbered anchors over the mount image. The JSON seat-layout editor remains available under an advanced toggle. Paint the mount foreground occluder when near-side parts must cover riders.
- **Level Forge masks:** paint terrain/platform, hazard, and selective normal-map masks. The three masks are passed into the room-generation pipeline; white pixels indicate selected regions.
- **Model Cache:** cached Hugging Face repository inventory and total cache size. The clear action only removes the dedicated Soñar2D Hugging Face Hub cache.
- **Settings:** persistent compute selection and model-cache directory; optional image-processing backends appear only when a compatible runtime is verified.

### How the mask editor works

1. Load the source character image or primary Level Forge reference. The native editor uses that image as its canvas.
2. Paint over the desired region. White/painted pixels are the selected mask; the selection is shown as a translucent magenta overlay.
3. Use **Erase** to remove painted areas, **Undo** to revert the previous stroke, **Invert** to swap selected/unselected pixels, and **Clear** to reset the mask.
4. Start generation. The mask image is passed to the corresponding reconstruction, hand-cutout, mount occlusion, terrain, hazard, or selective-normal backend.

Masks are stored at the source image dimensions. Use separate right- and left-hand editors for two-handed grips. An untouched/empty mask is treated as not supplied. Review the output and correct the mask if the segmentation boundary needs refinement.

## Compute and cache behavior

Preferences are saved to `~/.config/sonar2d-generator/settings.json` (respecting `XDG_CONFIG_HOME`). Model weights use a dedicated cache under `~/.cache/sonar2d-generator/huggingface/hub` by default (respecting `XDG_CACHE_HOME`). The cache can be moved to another drive from Settings.

- **Auto:** selects a supported accelerator when the installed runtime verifies it; otherwise CPU. Optional OpenCL image processing is separate from PyTorch inference.
- **CPU:** forces CPU inference and FP32 where appropriate. Large diffusion/video models can be extremely slow and memory-intensive on CPU.
- **GPU (NVIDIA CUDA):** requires CUDA-enabled PyTorch and a working NVIDIA driver. The Wan AI video engines use this path on supported NVIDIA cards.
- **GPU (AMD ROCm):** requires an AMD GPU listed for the selected ROCm release, a supported OS/driver stack, and ROCm-enabled PyTorch. PyTorch's ROCm build uses the `torch.cuda` API and the `cuda` device string; `torch.version.hip` identifies the ROCm build. Wan model/operator support remains checkpoint- and release-specific.
- **Apple Silicon MPS:** AI video inference can use the PyTorch MPS backend when the installed DiffSynth/PyTorch build supports the selected Wan pipeline. MPS has separate memory and operator constraints.
- **OpenCL image processing:** requires the optional host binding and an already-working system OpenCL ICD/context. It accelerates selected image kernels only; it is not a PyTorch/Diffusers inference backend.

The AI video engines do not run heavyweight Wan diffusion on CPU. CPU mode remains available for procedural rig animation, manual PNG-part animation and deterministic motion-capture retargeting; switching to CPU never silently changes the AI model backend.

Changing the device or cache path unloads the model objects known to the application before the next generation job. Model weights stay on disk until the user clears the dedicated cache. Cache clearing checks the target path and refuses symlinked/out-of-scope directories.

See [AMD ROCm installation](AMD_ROCM.md) for supported configurations and verification, and the optional OpenCL image-processing notes for device-specific requirements.

Environment overrides:

```bash
SONAR2D_COMPUTE_MODE=CPU
SONAR2D_MODEL_CACHE_DIR=/mnt/fast-drive/sonar2d-models
SONAR2D_SETTINGS_FILE=/path/to/settings.json
```

## Browser and Colab alternatives

The optional Gradio browser interface remains available:

```bash
python launch_local.py
```

The Google Colab path remains `Soñar2D Generator_AI_Colab.ipynb`. Neither path is required for the native mask editors.

## Troubleshooting

**`No module named gi`** — install the apt packages above and recreate the venv with `--system-site-packages`.

**`Namespace Gtk not available`** — install `gir1.2-gtk-4.0`.

**`Namespace Adw not available`** — install `gir1.2-adw-1`.

**GPU mode cannot be selected** — run `python -c "import torch; print(torch.version.hip, torch.version.cuda, torch.cuda.is_available())"` and follow the [AMD ROCm guide](AMD_ROCM.md) or the NVIDIA PyTorch installation selector.

**A specialist AI model fails on AMD** — GPU detection only confirms that PyTorch can access the AMD device. Individual third-party model/operator stacks may still have separate ROCm compatibility requirements; see the upstream model documentation.


### Automatic rig setup

After importing a character image, the editor first fits a starter rig to the visible alpha/content bounds. Choose **Auto-rig from character image** to run the optional MediaPipe Pose Landmarker on a humanoid still image. It maps detected body landmarks into normalized image coordinates, then shows the result in the draggable canvas. Pose detection can fail on stylized, heavily occluded, non-human, or cropped artwork; in that case the app falls back to an image-bounds-fitted template and asks you to review it. The visual canvas remains editable at all times. Enable **Advanced: edit rig as JSON** only when you want direct text editing, then apply the JSON back to the canvas.


## Animation engine selection (v0.24.1)

The Animation Studio changes its input cards when you select an engine. **AI image-to-video** shows a required start sprite, optional middle/final images and local Wan settings. **Layered skeletal animation** hides the start-sprite picker and requires the full set of registered transparent PNG part layers (or a ZIP), a manifest, validation and a rest-pose preview. The AI keyframe card and model settings are hidden outside AI mode. Rig, reconstruction, props, mount and foliage cards are shown only for modes that use them.

For the PNG registration rules, manifest format, setup and export layout, see [`TWO_ENGINE_WORKFLOW.md`](TWO_ENGINE_WORKFLOW.md).


### Animated previews and normal-map output

After Animation Studio or Motion Capture completes, the native desktop result shows an automatically playing GIF beside the exported color sprite sheet. It uses the GIF frame durations and loops without blocking the GTK main thread. The preview is temporary; the original GIF, sheets, frames and archive remain in the output folder. Normal-map controls include pixel-art grid preservation, seamless tile gradients, DirectX green-channel flipping, material detail and silhouette bevel strengths.

### Level Forge AI room continuation

The default room-art strategy is **Connected AI room extension**. The uploaded images are used as biome/style references. Level Forge creates a seed room and then uses each room's generated image as the context for its connected neighbors. Independent AI variations remain available when a spatially connected room sequence is not desired. Automatic DPT platform masks are proposals; test the actual room transitions and player collision in Godot.
