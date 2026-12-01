# AI image-to-video: capability and production guidance

## Current backend in v0.24.1

The experimental local backend uses `alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP` through a pinned DiffSynth-Studio runtime. It supports an uploaded start image and optional final image. Soñar2D also accepts an optional middle keyframe by generating two conditioned segments and joining them at the exact middle frame. This is not native three-keyframe conditioning in one model pass.

The user-provided first, middle and final images are restored at their exact frame indices after all post-processing. If a supplied final image conflicts with a loop start, it is protected and the report warns that the loop seam may remain open. That preserves anchor images, but it does not guarantee that the generated in-between frames preserve every costume detail, outline, palette, limb count, silhouette or identity. Review the output at full resolution. The frame-quality report can identify technical issues such as a nearly static sequence or a loop mismatch, but it cannot certify visual consistency.

This backend is local and uses open model weights; there is no hosted inference API, user credit system or application generation quota. The InP checkpoint is approximately 19 GB plus shared components and cache overhead. Supported accelerator routes are NVIDIA CUDA, compatible AMD ROCm builds and Apple Silicon MPS when the installed DiffSynth/PyTorch stack supports the checkpoint. The backend does not silently downgrade to CPU inference. CPU-only systems should use deterministic layered animation or local rig retargeting instead. The separate Wan Control checkpoint is also approximately 19 GB and is used by AI pose-guided Motion Capture.

The model card lists Apache-2.0 and describes first/last-image prediction. Third-party model weights and runtime packages retain their upstream terms; they are not relicensed by this repository. The optional setup script preserves the existing PyTorch/torchvision build and installs the inference runtime separately. See [`TWO_ENGINE_WORKFLOW.md`](TWO_ENGINE_WORKFLOW.md) for installation steps and details.

## Why dedicated sprite workflows can be more consistent

A general image-to-video model is not a guarantee of game-ready sprite consistency. Dedicated sprite tools can add sprite-specific identity, palette, contour and frame-layout constraints. Soñar2D does not claim parity with any proprietary product or private model. The current Wan implementation is intended for exploratory motion and keyframe-guided generation; inspect the result and repair rejected frames before production use.

## Legacy I2VGen-XL backend

The v0.21.0 release used `ali-vilab/i2vgen-xl` through Diffusers. That path remains in the source for compatibility but is no longer selected by the v0.24.1 AI image-to-video UI. Its upstream model card contains restrictive research/non-commercial wording and known weak cases; it should not be mistaken for the current backend.

## Loop correction

For generated image-to-video frames, the default loop repair uses dense optical-flow warping from each tail frame toward the first frame, with a small premultiplied-alpha color refinement. If flow is unavailable or degenerate, it uses the alpha-safe blend fallback. A user-authored final keyframe is never silently changed to force a seam. Motion-capture loops additionally correct joint-angle and root-motion curves before creating the Wan Control pose guide. Reports record the correction method and seam error before/after.

## Recommended workflows

- **Repeatable character actions:** use uploaded-part Layered skeletal animation or phone-video Motion Capture, then correct pivots, overlap and occlusion.
- **Expressive motion exploration:** use AI image-to-video with first/middle/final anchors, then inspect and repair identity or silhouette drift.
- **Automatic one-image rigging:** use the separate Pose-guided 2D rig workflow when you do not have individual transparent parts, and review the inferred layers.

## References

- Wan2.1-Fun model card: https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP
- DiffSynth-Studio: https://github.com/modelscope/DiffSynth-Studio
- Previous I2VGen-XL model card: https://huggingface.co/ali-vilab/i2vgen-xl
