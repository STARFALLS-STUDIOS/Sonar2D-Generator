# Browser dashboard fallback, compute selector and model cache

> This document covers the optional Gradio browser interface (`launch_local.py`). For the **native GTK4/libadwaita desktop app**, see [GTK_DESKTOP.md](GTK_DESKTOP.md).

## Local path

The local launcher is `launch_local.py`. Run it from the repository root after installing a compatible PyTorch build and `requirements-local.txt`:

```bash
python launch_local.py
```

It starts the shared Gradio studio in local mode, with a GNOME/Adwaita-inspired overview and settings panel. By default it binds to `127.0.0.1`, uses port 7860, opens a browser, and keeps Gradio sharing disabled. `--share` is an explicit opt-in for a public share URL. The UI is a local browser dashboard; it is not a native GTK app.

## Compute selection

- `Auto`: a supported NVIDIA CUDA or AMD ROCm backend when PyTorch reports it available, otherwise CPU.
- `CPU`: all integrated PyTorch model backends use CPU and FP32.
- `GPU (NVIDIA CUDA)`: requires a working NVIDIA driver and CUDA-enabled PyTorch.
- `GPU (AMD ROCm)`: requires an AMD GPU and OS/driver/ROCm/PyTorch combination listed in AMD’s compatibility matrix. PyTorch reports ROCm through `torch.version.hip` but uses the `torch.cuda` API and `cuda` device string.
- `GPU (OpenCL image operations)`: optional image-kernel backend shown only when a compatible OpenCL GPU context is already available; it does not accelerate PyTorch/Diffusers inference.

Changing the setting unloads cached backend pipelines so subsequent jobs reload using the selected device. The selected device is resolved when a model is loaded and when a random generator is created. Pose rigs, foliage deformation, optical flow, media packaging, and height-gradient normal maps are CPU workflows independent of the diffusion device setting.

Some large diffusion models can run very slowly or require more RAM than a typical desktop provides in CPU mode. The selector ensures the backend attempts the requested device; it cannot guarantee that a machine has enough memory or that every optional third-party model package supports CPU inference. The optional MOSS audio and SAM 2 backends depend on upstream implementation/platform compatibility. AMD device discovery does not guarantee every third-party model/operator supports every ROCm stack.

## Persistent model cache

Default locations:

- Model cache root: `~/.cache/sonar2d-generator`
- Hugging Face model cache: `~/.cache/sonar2d-generator/huggingface/hub`
- Settings: `~/.config/sonar2d-generator/settings.json`

The dashboard can change the cache root. Hugging Face `from_pretrained` calls pass the configured cache directory explicitly; a previously downloaded model is reused across app restarts. `clear_model_cache()` only deletes the dedicated `huggingface/hub` directory inside the configured Soñar2D cache root. It does not delete generated outputs, local settings, SAM2 source/checkpoint files, or caches belonging to other applications.

Environment overrides:

- `SONAR2D_MODEL_CACHE_DIR`: cache root
- `SONAR2D_SETTINGS_FILE`: settings JSON location
- `HF_HOME` / `HF_HUB_CACHE`: respected in non-local/Colab workflows; local mode uses its selected app cache path for its explicit model loaders

## Model backends using shared runtime

The shared runtime is `sonar2d_generator/runtime.py`. Video generation, inpainting, Marigold normals, environment artwork, DPT semantic segmentation, SAM2 and the optional sound model resolve the selected device through it. Hugging Face pipelines pass the app cache path to `from_pretrained`. The Colab workflow does not enable local mode and retains Colab's standard cache behavior.

## PyTorch installation

`requirements-local.txt` installs app/AI client packages only; it does not install Torch or Accelerate. Without a GPU, install the official CPU-only wheel with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. For NVIDIA or AMD, select the matching build using the [official selector](https://pytorch.org/get-started/locally/). Then install Accelerate using `python -m pip install --no-deps 'accelerate>=0.34.0'`. The `--no-deps` option is important: it prevents pip from replacing the selected CPU Torch build with a generic CUDA-enabled PyTorch package. For AMD, verify the exact card and OS in [AMD’s ROCm compatibility matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html) and follow [docs/AMD_ROCM.md](AMD_ROCM.md).
