# Local AI Image-to-Video Engine

## Model and runtime

The AI mode uses **Wan2.1-Fun-V1.1-1.3B-InP** through **DiffSynth-Studio**. The model repository identifies its license as Apache-2.0 and lists approximately 19 GB of files. DiffSynth-Studio is also Apache-2.0. The model is downloaded on first use and stored in the selected Soñar2D model-cache root under `wan/` (or the `SONAR2D_MODEL_CACHE` override):

- InP model card: https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP
- Control model card: https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control
- DiffSynth-Studio: https://github.com/modelscope/DiffSynth-Studio
- Pinned runtime revision: `f1a21def4c78aebe8c83b8872f424d7eff029412`

Install the optional runtime with:

```bash
python install_ai_video.py
```

Do not install DiffSynth-Studio with ordinary dependency resolution in the existing application environment. The setup script installs the framework with `--no-deps`, installs its required non-PyTorch libraries separately, and compares the PyTorch/torchvision versions before and after installation. This avoids silently replacing the CUDA-enabled PyTorch build used by the rest of Soñar2D.

The default desktop/CPU requirements do not include the video model runtime. The layered skeletal engine remains available without downloading video weights. The first AI generation needs roughly 19 GB of model files plus shared tokenizer/runtime files and additional cache space.

## GPU selection and memory path

The backend detects CUDA availability, device name, total memory and compute capability before loading weights. It uses BF16 only when the GPU reports support; otherwise it uses FP16.

- **SM80+ with CUDA PyTorch 2.10+ and EntroPack installed:** use EntroPack INT8.
- **T4 (SM75) or another older CUDA card with bitsandbytes installed:** use bitsandbytes NF4. Its current installation guide supports NF4/FP4 on NVIDIA compute capability 6.0+; NVIDIA lists T4 as 7.5. See https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/installation.mdx and https://developer.nvidia.com/cuda/gpus.
- **No compatible NVIDIA quantizer:** use accelerator inference with CPU model offload and no quantization. The computation device remains the selected GPU; this is not CPU inference.

Important compatibility note: current DiffSynth documentation specifies that EntroPack INT8 requires SM80+ and CUDA PyTorch 2.10+. A T4 is SM75, so it must not be sent through that path. The backend checks this before choosing the quantizer. The NF4 and accelerator-plus-CPU-offload routes are best-effort low-memory paths, not a guarantee that every resolution/frame-count combination fits every GPU. GPU inference can still run out of memory or be slow; use smaller canvases, fewer frames, or a larger GPU when necessary. The quantization path is NVIDIA-specific; ROCm and MPS avoid NVIDIA-only quantizers and use their native accelerator route with CPU weight offload.

The runtime selects NVIDIA CUDA, compatible AMD ROCm or Apple MPS when the installed PyTorch and DiffSynth stack exposes that backend. Accelerator availability alone does not guarantee every operator/model combination works on every driver release. AI video generation does not fall back to CPU.

## Pose-guided Motion Capture checkpoint

The Motion Capture AI output engine uses the separate `alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control` checkpoint. Soñar2D renders editable Humanoid keyframes into a high-contrast pose-control MP4 and supplies it with the character reference image to the DiffSynth Wan Control pipeline. This download is approximately 19 GB as well. If a user selects both AI image-to-video and AI pose-guided Motion Capture, plan for roughly 38 GB of model checkpoints plus shared components, temporary files and model cache overhead.

## Keyframe behavior

- **Start only:** image-to-video, conditioned on the supplied first sprite.
- **Start + final:** first/last-frame-conditioned generation.
- **Start + middle:** generate start→middle, then continue from middle toward the loop start (when Loop is selected) or an unconstrained end (when One-shot is selected).
- **Start + middle + final:** generate start→middle and middle→final as two first/last-conditioned segments.

The output is sampled to the requested sprite-frame count. Supplied start, middle and final keyframes are reinserted exactly after generation. For a loop without a supplied final image, the start image is also reinserted as the closing endpoint. If a distinct final frame is supplied for a loop, the QA report can flag a visible seam.

## Free-use policy and external limits

There is no Soñar2D generation counter or per-generation API fee. When run locally, use is limited by the user's electricity, hardware, disk space, network bandwidth for the initial model download and time. Google Colab's free tier remains subject to Google's own session, availability and resource limits; the application cannot remove those platform restrictions.

## Quality expectations

The model is a general video generator with start/end conditioning, not a deterministic sprite renderer. The start/middle/final frames are exact, but intermediate frames may still change costume details, silhouette, hands or equipment. `frame_quality_report.json` checks frame presence, large jumps, static sequences, silhouette-area changes, canvas changes and loop seams. It is a technical warning report, not a guarantee of character identity or aesthetic quality.
