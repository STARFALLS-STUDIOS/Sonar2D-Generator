# Soñar2D Generator v0.24.1 — two animation engines

Soñar2D now exposes two explicit animation workflows. Both run from the same generation/export pipeline and are available in the GTK desktop app and Gradio UI.

## 1. AI image-to-video

**Inputs**

- Required: one start sprite.
- Optional: one middle keyframe and one final keyframe.
- Prompt, negative prompt, output frame count, seed, frame size and loop choice.

**How keyframes are used**

The local backend is `alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP`, run with the pinned DiffSynth-Studio pipeline. With only a start image, it runs image-to-video. With a final image, the backend conditions generation on the start and end images. When a middle image is supplied, Soñar2D runs two conditioned segments (start → middle, then middle → final, or middle → start for a loop) and joins them at the exact middle frame. This is a two-pass approximation of a three-keyframe workflow, not native simultaneous three-image conditioning.

The user-supplied keyframes are reinserted at their requested indices after all post-processing. A supplied final frame remains protected even when its appearance conflicts with the loop start; in that case the report explains that the seam may remain open rather than silently changing the keyframe. For even frame counts, the middle keyframe is placed at `frame_count // 2`. The prepared keyframes and their indices are recorded in the export metadata. A generated transition can still drift in the frames between anchors; inspect the exported contact sheet and frame-quality report.

**Local setup**

1. Use the active Soñar2D Python environment and install a CUDA-enabled PyTorch build compatible with the NVIDIA driver/GPU. The application does not replace your torch/torchvision packages automatically.
2. From the source root, run:

   ```bash
   python install_ai_video.py
   ```

3. Restart Soñar2D and choose **AI image-to-video**. Model weights download to the selected Soñar2D model-cache directory (in its `wan/` subfolder) on first use; allow roughly 19 GB for the model files plus additional shared components and cache space.

This workflow is local: it does not call a hosted generation API, use account credits, or impose application-side generation quotas. The user still pays the ordinary hardware, electricity, network and storage costs. A supported CUDA, ROCm or MPS accelerator is required where the chosen runtime/checkpoint supports it; CPU-only computers can use the layered and procedural engines but cannot run the Wan video backend. Actual inference speed and whether a given GPU has enough VRAM depend on the device and selected quantization route.

The Wan2.1-Fun model card identifies the checkpoint as Apache-2.0 and documents first/last-image prediction. DiffSynth-Studio is installed from a fixed source revision. Both remain third-party components; their upstream notices and terms are not changed by Soñar2D. The setup helper pins the installed torch/torchvision versions during dependency installation and verifies that they did not change.

## 2. Motion Capture with Wan Control

The Motion Capture feature now offers a **Rig retarget (local)** path and an **AI pose-guided (Wan Control)** path. In AI mode, the editable capture keyframes are rendered into a pose-control MP4; the model receives both this control video and the reference character image. It exposes positive/negative prompts, inference steps, guidance and seed, plus the same loop/one-shot and correction controls. Wan Control is a separate approximately 19 GB checkpoint from the InP image-to-video model. The implementation uses local accelerator inference only; no CPU downgrade or hosted service is used. See [`MOTION_CAPTURE.md`](MOTION_CAPTURE.md).

## 3. Layered skeletal animation

This path does **not** accept a flattened source sprite and attempt to cut it into parts. The artist uploads every independently moving body part as a separate transparent PNG.

**Input contract**

- One PNG per articulated part, or a ZIP containing those PNG files.
- PNGs must be RGBA, non-empty, and contain fully transparent pixels outside the artwork.
- Every part must use the same full-canvas width and height and preserve the same pixel registration. Do not crop each part to its own bounding box.
- Filenames must match the manifest. The manifest maps each part to a start/end rig node, pivot node, z-order and required/optional status.
- Split every joint that must bend: for example upper arm, forearm and hand; thigh, shin and foot. Add a small overlap beneath adjacent pieces so joints do not expose gaps during rotation.

The app validates all files before animation and shows the assembled rest-pose preview. Missing required files, duplicate names, mismatched image dimensions, missing transparency, fully transparent parts, unknown files and invalid manifest mappings are reported before a job starts.

**Animation and exports**

The engine applies rigid pivot-based 2D transforms to each part using the selected rig and animation preset. This is segmented skeletal animation, not a deformable weighted mesh: each part rotates/translates as a rigid image. For smooth elbow, knee or wing bends, split the art at every joint. The output ZIP contains:

- `character_parts/source/` — uploaded source PNGs;
- `character_parts/animated/frame_NNN/` — one transformed PNG per part per frame;
- `character_parts/sprite_sheets/` — one sprite sheet per part;
- `character_parts/parts_manifest.json` — the normalized mapping and output layout;
- the combined color animation, sprite sheet, GIF/MP4, optional normals/audio, rig, pose sequence, metadata and frame-quality report.

No hidden anatomy is invented in this workflow. Every animated part comes from the artist's uploads. If a character needs a hidden backside or occluded limb, create that layer in an art editor or use the separate reconstruction/automatic-rig workflow before exporting.

## Loop closure

Loop-enabled AI sequences use first-image end conditioning when no explicit final keyframe is supplied. Post-processing then uses dense optical-flow tail warping with premultiplied-alpha color refinement and a deterministic alpha-safe fallback. The first frame and every supplied keyframe stay exact. When a user-supplied final keyframe conflicts with the start, the final image is kept and the export report warns that the seam may remain visible. Motion Capture closes joint-angle and root-motion trajectories before generating the AI pose-control guide.

## Engine-specific UI

The engine selector controls which inputs are shown. AI mode shows the source sprite, asset category, action/prompt controls, optional middle/final keyframes, reconstruction and local model settings. Layered mode hides the flattened source field and shows the multi-file part uploader, manifest editor, validation status and rest-pose preview; it hides AI-only and source-background controls. Rig settings appear for Layered, Pose-guided and mount modes. Prop, reconstruction, foliage and mount controls are shown only where those features are supported. GTK and Gradio consume the same engine-visibility contract.

## Frame quality report

Each export includes `frame_quality_report.json`. Its heuristics flag near-static sequences, empty or very small subjects, large frame-to-frame changes, silhouette-area variation and suspicious loop seams. It does not modify, remove or repair frames. Review its warnings alongside the actual animation; a high score is not an aesthetic or identity guarantee.
