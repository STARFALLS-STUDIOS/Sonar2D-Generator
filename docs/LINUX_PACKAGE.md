# Linux executable package (Debian/Ubuntu amd64)

Soñar2D Generator is distributed for Linux as an installable Debian package (`.deb`). The package installs a command-line launcher, GNOME application-menu entry, native GTK app sources, app icon, and AppStream metadata.

## Install

For the v0.24.1 Public Alpha, download [`sonar2d-generator_0.24.1_amd64.deb` from the versioned GitHub prerelease](https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator/releases/download/v0.24.1/sonar2d-generator_0.24.1_amd64.deb), then install it with apt so dependencies are resolved:

```bash
sudo apt install ./sonar2d-generator_0.24.1_amd64.deb
```

Use the version-specific URL for prereleases. GitHub’s `/releases/latest/download/` endpoint may continue to resolve to the latest stable release instead of this Alpha.

Launch **Soñar2D Generator** from the desktop application menu or run:

```bash
sonar2d-generator
```

## First launch

The first launch opens a terminal setup wizard. It prepares the Soñar2D-managed runtime under `${XDG_DATA_HOME:-~/.local/share}/sonar2d-generator/venv`, reuses system GTK bindings from apt, and installs application packages without running pip as root.

The wizard installs the app/model-client packages first **without installing PyTorch or Accelerate**. It then defaults to CPU-only PyTorch from the official CPU wheel index. This does not install NVIDIA CUDA, cuDNN, NCCL, or ROCm packages.

You can explicitly choose:

1. CPU-only PyTorch [default; no NVIDIA/AMD runtime packages].
2. NVIDIA CUDA PyTorch, using the official wheel index selected for the compatible NVIDIA driver/runtime.
3. AMD ROCm PyTorch, using the official wheel index for a supported Linux/ROCm combination.
4. Optional OpenCL image processing, which installs the host binding only when a compatible system OpenCL device/context is already available. It does not install or replace graphics drivers and does not enable PyTorch inference on an unsupported device.
5. Skip PyTorch for now. Rigging, foliage, masks, and non-torch workflows remain available; AI inference will require PyTorch later.

Accelerate is installed only after the selected PyTorch build, with dependency resolution disabled. This prevents pip from replacing a CPU-only Torch wheel with a generic PyPI CUDA build.

For CUDA/ROCm, use the exact wheel index URL displayed by the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The bootstrap only accepts HTTPS indexes hosted on `download.pytorch.org`. ROCm additionally requires a supported GPU, Linux distribution, driver and ROCm release; see [AMD ROCm notes](AMD_ROCM.md). Optional OpenCL image processing requires a working system ICD and context.

To install or replace the Soñar2D runtime with CPU-only PyTorch at any time:

```bash
sonar2d-generator-setup --cpu-only
```

To open the compute-backend installer chooser again:

```bash
sonar2d-generator-setup --install-torch
```

To install the optional OpenCL image-processing path after the system driver is configured:

```bash
sonar2d-generator-setup --opencl-image
```

To refresh the installed Python environment after a package update:

```bash
sonar2d-generator-setup
```

## What is and isn't bundled

The `.deb` includes the application source, a prebuilt application wheel, native desktop launcher, icon, and desktop metadata. It includes the optional MediaPipe Python dependency for native phone-video motion capture, but does not bundle the Pose Landmarker `.task` checkpoint. It does **not** bundle PyTorch, CUDA, ROCm, downloaded AI checkpoints, or other model weights. Those packages are hardware-specific and model weights can occupy multiple gigabytes. The first-run wizard installs PyTorch separately and model weights are downloaded on demand into the persistent cache (`~/.cache/sonar2d-generator` by default).

## Build the package from source

On a Debian/Ubuntu amd64 build machine with `dpkg-deb` installed:

```bash
scripts/build_linux_deb.sh
```

The package is created under `dist/`. The package builder excludes local virtual environments, model weights, generated output videos, Python caches, and test/build caches.

## Uninstall

```bash
sudo apt remove sonar2d-generator
```

Removing the Debian package does not delete your per-user model cache, settings, or runtime virtual environment. Remove those separately only if you no longer need them:

```bash
rm -rf "${XDG_DATA_HOME:-$HOME/.local/share}/sonar2d-generator"
rm -rf "${XDG_CONFIG_HOME:-$HOME/.config}/sonar2d-generator"
rm -rf "${XDG_CACHE_HOME:-$HOME/.cache}/sonar2d-generator"
```

## Current scope

This official package currently targets Debian/Ubuntu `amd64`. RPM-based distributions and Linux ARM builds are not covered by this `.deb`. Windows will use a separate installer and runtime; see [the Windows packaging roadmap](../packaging/WINDOWS_PACKAGING_ROADMAP.md).


### Python 3.14 and native package wheels

The package supports CPython 3.10–3.14. The dependency markers require NumPy 2.5.5+ and OpenCV 5.1.0.95+ on Python 3.14; Python 3.10–3.13 use the general NumPy/OpenCV minimums and let pip select the newest compatible wheels. First-run setup applies `--only-binary=numpy,opencv-contrib-python`, so NumPy/OpenCV are installed from wheels rather than compiled locally. If a configured package mirror lacks those wheels, setup fails quickly with a package-resolution error; it does not require users to install Python headers to compile NumPy.
