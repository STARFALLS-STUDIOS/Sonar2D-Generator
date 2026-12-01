# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

"""Install the optional local Wan video runtime without replacing PyTorch.

Run this from the active Soñar2D Python environment:
    python install_ai_video.py

The existing torch/torchvision pair is checked before and after installation.
The DiffSynth source package itself is installed with --no-deps so pip cannot
silently replace a working CUDA build. Its runtime libraries are installed
separately. The quantizer is optional; runtime hardware checks select a safe
route or use the supported accelerator-native offload route.
"""
from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import tempfile

DIFFSYNTH_URL = (
    "git+https://github.com/modelscope/DiffSynth-Studio.git@"
    "f1a21def4c78aebe8c83b8872f424d7eff029412"
)

RUNTIME_PACKAGES = [
    "transformers>=4.44,<5",
    "imageio[ffmpeg]>=2.34",
    "safetensors>=0.4.3",
    "einops>=0.8",
    "modelscope>=1.20",
    "ftfy>=6.2",
    "pandas>=2.0",
    "accelerate>=0.34",
    "peft>=0.13",
    "sentencepiece>=0.2",
    "huggingface_hub>=0.26",
]


def _torch_fingerprint() -> tuple[str, str | None]:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "PyTorch must already be installed in the Soñar2D environment. "
            "Install the correct CPU/CUDA PyTorch build first; this script will not choose or replace it."
        ) from exc
    try:
        torchvision = importlib.metadata.version("torchvision")
    except importlib.metadata.PackageNotFoundError:
        torchvision = None
    return str(torch.__version__), torchvision


def _pip(*args: str) -> None:
    command = [sys.executable, "-m", "pip", *args]
    print("\n$", " ".join(command), flush=True)
    subprocess.check_call(command)


def main() -> int:
    before = _torch_fingerprint()
    print(f"Preserving torch={before[0]}, torchvision={before[1] or 'not installed'}")

    # Install the pinned framework with no dependency resolver, then install
    # its non-PyTorch runtime libraries. bitsandbytes is optional and is also
    # installed without dependency resolution so it cannot replace torch.
    _pip("install", "--no-deps", DIFFSYNTH_URL)
    # Pin the exact installed pair for all transitive dependency resolution.
    # If a package requires a conflicting torch version, installation stops
    # rather than silently replacing the user's CUDA runtime.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".constraints.txt", encoding="utf-8") as constraints:
        constraints.write(f"torch=={before[0]}\n")
        if before[1]:
            constraints.write(f"torchvision=={before[1]}\n")
        constraints.flush()
        _pip("install", "-c", constraints.name, *RUNTIME_PACKAGES)

    try:
        _pip("install", "--no-deps", "bitsandbytes>=0.43")
    except subprocess.CalledProcessError as exc:
        print(
            "Optional bitsandbytes NF4 installation failed. The AI backend will "
            "use EntroPack only on compatible SM80+ / CUDA PyTorch 2.10+ hardware. "
            "Other supported accelerators use native offload without NVIDIA quantizers. "
            "This does not block the layered engine."
        )

    after = _torch_fingerprint()
    if before != after:
        raise RuntimeError(
            "The PyTorch fingerprint changed during dependency installation: "
            f"before={before}, after={after}. Stop here and restore the original "
            "torch/torchvision pair before launching Soñar2D."
        )

    print("\nLocal AI runtime installed. Existing PyTorch/torchvision versions were preserved.")
    print("Wan model weights download on first use and are cached locally (~19 GB plus shared components).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
