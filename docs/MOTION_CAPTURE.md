# Phone-video Motion Capture and AI pose-guided animation

Soñar2D Motion Capture is available in the **native GTK desktop application**, optional local Gradio browser UI and **Google Colab**. It imports **pre-recorded phone video** and turns it into editable Humanoid-rig motion. It supports two independent output paths:

1. **Rig retarget (local):** deterministic, CPU-capable 2D rig deformation and sprite export.
2. **AI pose-guided (Wan Control):** uses the captured pose sequence as a video control condition and the uploaded character as a visual reference for local Wan Control generation.

Both paths use the same tracking, editable keyframes, loop controls, export packaging and quality reports. No live camera or webcam capture is used.

## What you need

- One phone video showing one performer from head to feet.
- Optionally, a second phone video recorded from another angle at the same time.
- The character PNG to animate, with a Humanoid rig. The visual rig editor can fit and edit the skeleton before export.
- The optional `mocap` dependency, installed by the official Linux runtime setup. A MediaPipe Pose Landmarker model is downloaded on first use and kept in the Soñar2D model cache.
- For **AI pose-guided (Wan Control)**, the optional local AI runtime and a supported accelerator. Its Control checkpoint is a separate download of approximately 19 GB; it is not bundled with the application.

The tracker uses MediaPipe Pose Landmarker, which returns 33 body landmarks per detected pose. Its Python package requires the OpenCV contrib distribution, which is also used by Soñar2D for video decoding; the installer deliberately keeps only this one `cv2` wheel variant to avoid conflicting OpenCV packages. On Colab, the notebook removes preinstalled base/headless OpenCV wheel distributions before installing the contrib wheel. See the [MediaPipe Pose Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) and [Python setup](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python).

## Film a useful reference clip

1. Place the phone on a steady support or use a tripod. Avoid fast camera pans, digital zoom, and frequent cuts.
2. Record in landscape when practical. Keep the full body, hands, and feet inside the frame throughout the action.
3. Use bright, even lighting and a background with clear contrast from the performer and clothing.
4. Avoid loose clothing or props that hide elbows, knees, or the waist. Keep other people out of the shot where possible.
5. Start with a short, clear action (for example, a walk, run, jump, or sword swing). The tracker samples the video; it does not understand scene cuts or decide where one action ends and another begins.
6. Use the primary camera angle as the view whose framing you want to preserve in the final sprite animation.

A full-body front or three-quarter view is a good starting point. Heavy model quality is not a substitute for clear footage; start with **Full** and raise the model to **Heavy** only when you need more detail and have sufficient compute memory.

## Track the phone video

1. Open **Motion Capture** in GTK, or expand **Motion Capture — import pre-recorded phone video(s)** in Gradio/Colab.
2. Upload the primary pre-recorded video and optionally a second synchronized angle.
3. Set the pose model (Lite, Full, or Heavy), sample FPS, maximum sampled frames, confidence threshold, temporal smoothing, and short-gap interpolation limit.
4. Set the capture timing to **Loop** or **One-shot**. For loops, enable **Correct loop closure** and choose the tail blend window. These settings affect the editable keyframes as well as later output.
5. Press **Track phone video**. The first run downloads the selected `.task` model into the Soñar2D model cache.
6. Inspect the overlay preview and tracking summary. Track JSON and editable Humanoid keyframes are saved under `outputs/motion_capture/`.

## Export engine 1: Rig retarget (local)

Choose **Rig retarget (local)** to animate the character with the existing 2D skeletal deformation backend. This is the reliable, repeatable path for CPU-only machines and does not download a video diffusion model. It preserves the uploaded character artwork and applies the captured joint angles/root motion through the editable target rig. Generate normal maps optionally, then export the usual color sheet, GIF/MP4 preview and ZIP archive.

## Export engine 2: AI pose-guided (Wan Control)

Choose **AI pose-guided (Wan Control)** to use the same family of local Wan AI video technology as the AI image-to-video engine, with an additional pose-control input:

- **Character PNG:** visual appearance reference for the Control model.
- **Motion-capture keyframes:** editable retargeted Humanoid joint angles and root offsets.
- **Pose-control video:** Soñar2D renders the keyframes as a high-contrast skeleton guide and encodes it as an MP4 control clip.
- **Prompt and negative prompt:** describe the intended action and suppress unwanted anatomy, identity drift, camera motion or extra characters.
- **Inference steps, guidance and seed:** control generation effort, prompt strength and reproducibility.
- **Loop/One-shot and correction window:** choose cyclic or transition timing and close the captured pose trajectory before rendering.

Wan Control is a distinct checkpoint from the InP image-to-video checkpoint. It is downloaded on demand into the configured Wan model cache. Its reference-image and pose-video conditioning API is provided by DiffSynth-Studio. The generated sprite frames still need review: pose control guides movement but cannot guarantee pixel-identical costume details, limb anatomy, character identity or silhouette on every intermediate frame.

AI video inference does **not** fall back to CPU. It uses NVIDIA CUDA, compatible AMD ROCm, or Apple MPS only where the installed PyTorch/DiffSynth stack supports the checkpoint. If no supported accelerator is available, the AI export fails with an explicit hardware message; use Rig retarget (local) instead. The Control checkpoint is approximately 19 GB plus runtime/cache overhead. Using both InP and Control can require roughly 38 GB of model files before temporary files and other cached components are counted.

## Loop correction

Loop mode is supported from tracking through the final sprite export:

- Joint angles are unwrapped across ±180 degrees and the final captured pose is eased toward the nearest equivalent starting pose.
- Root translation is eased back toward its starting offset so the character does not drift away across the loop seam.
- AI Control pose-guide frames are rendered from the corrected keyframe curve.
- Final generated sprite frames receive motion-compensated optical-flow closure with premultiplied-alpha color refinement. If dense flow is unavailable or degenerate, Soñar2D uses a deterministic premultiplied-alpha blend fallback.
- The first frame is preserved. The final visible frame is not blindly copied from frame zero, avoiding a duplicate-frame pause.
- User-supplied AI start/middle/final images remain exact. A supplied final keyframe that conflicts with the start image is never overwritten to fake loop closure; the export report warns that the seam may remain open. Use a final keyframe matching the starting pose or omit it for a cyclic loop.

The ZIP records loop-correction settings, per-frame quality warnings and capture/retarget metadata. Loop closure reduces a boundary discontinuity; it does not transform a one-shot action into a physically cyclic movement. Choose a cyclic reference clip for walk/run/idle loops and choose One-shot for jumps, attacks, falls or other transitions.

## Two-video / second-angle workflow

1. Record the same action on two phones at the same time, ideally with both cameras fixed in place.
2. In the GTK page, choose the first clip as **Primary phone video** and the second as **Second angle (optional)**.
3. Start both clips with a visible synchronization event if possible (for example, a clap that is visible in both views). If the recordings start at different times, adjust **Second-view sync offset (ms)**.
4. Track the videos. The second view is aligned by timestamps and used as a confidence-weighted body-local fallback for joints that are poorly visible in the primary video.

A positive sync offset moves the second clip's timestamps forward relative to the primary clip. Use the preview and recovery count to decide whether the offset is sensible.

**Important 3D limitation:** this is confidence-weighted body-local two-view fusion, not calibrated stereo triangulation. It does not recover metric world coordinates or a true camera-space 3D skeleton. Camera intrinsics/extrinsics and calibration are required for a genuine stereo reconstruction workflow, which is not part of this release. Two clips that are not synchronized or do not show the same performer/action may make the result worse; use one view when the second clip is not a reliable match.

## Stability controls

- **Minimum landmark confidence:** landmarks below this threshold are treated as unreliable.
- **Temporal smoothing:** bidirectional exponential smoothing reduces jitter while avoiding the directional lag of a one-way filter. Set it lower to preserve very fast changes.
- **Short-gap interpolation:** only bounded gaps up to the selected number of samples are interpolated. Long occlusions remain missing rather than being invented.
- **Spike rejection:** isolated one-sample jumps that immediately return near the previous position are rejected.
- **Pose continuity:** when more than one person is detected, selection favors the most visible torso and then the previous tracked person's pelvis location to reduce identity switching. This remains a single-performer workflow, not multi-actor capture.
- **Angle unwrapping:** captured joint-angle curves are unwrapped across ±180 degrees before retargeting, avoiding sudden reversals during turns.
- **Transactional output:** preview/control videos are written to temporary files and renamed only after the writer closes successfully. A still overlay is kept as a fallback if the system cannot encode an MP4 preview.

## Output files

The tracking stage writes `motion_capture_track.json`, `motion_capture_keyframes.json`, and primary/secondary preview files. The final sprite ZIP includes:

- The generated color animation, sheet, GIF/MP4, optional normal maps and metadata.
- `pose_sequence.json` and the generated frame-quality/loop-correction reports.
- For AI pose-guided output, `mocap_pose_control.mp4`, the source motion track and the exact retargeted keyframe JSON used for generation.
- The generation manifest, model identity, seed, guidance and optional-feature warnings.

In GTK and the optional local Gradio browser UI, uploaded files are processed on the local PC. In Google Colab, files are uploaded to the temporary Colab runtime; copy outputs to Google Drive only when you explicitly want persistent Drive storage. Google Colab's free tier remains subject to Google's availability, session, compute and storage limits. Soñar2D adds no paid AI API, account credits or application-side generation quota.

## Current limitations

- Human full-body pose capture only; the generated keyframes target the Humanoid rig profile. For quadrupeds, insects, fish, birds, plants or props, use the other rig/animation tools instead.
- One performer is tracked per clip. The tracker does not create independent tracks for crowds or multiple characters.
- The second angle improves fallback visibility but does not provide calibrated stereo depth.
- Hands are represented by pose landmarks, not detailed finger motion or facial expression capture.
- Phone audio is ignored. This workflow captures pose, not synchronized motion-capture audio.
- A video does not reveal a character's exact hidden anatomy or artwork. The retargeted sprite still depends on the source character image and rig.
- Results need visual review. Severe occlusion, motion blur, cuts, loose clothing and camera movement can still cause tracking errors; AI-generated frames can also drift from the supplied art.

## Installation and troubleshooting

The official Soñar2D Linux setup includes the optional MediaPipe package. The Colab requirements install it together with the app. For a source/developer environment, install it with:

```bash
python -m pip install -r requirements-mocap.txt
```

For either local Wan AI mode, use the active Soñar2D Python environment and run:

```bash
python install_ai_video.py
```

This installs the DiffSynth runtime while preserving the already-selected PyTorch/torchvision build. It does not install or replace a graphics driver, and it does not download model weights until a model is first used. Check accelerator support with:

```bash
python -c "from sonar2d_generator.wan_backend import runtime_capabilities; print(runtime_capabilities())"
```

If `ai_video_supported` is false, use local Rig retarget or CPU-capable animation. If tracking reports that MediaPipe is unavailable, activate the Soñar2D-managed Python runtime and install the optional `mocap` extra, or rerun the official setup. If a phone MOV/HEVC file cannot be opened, export or transcode a copy to MP4/H.264 and use that copy. Keep the original video unchanged if you need it for later synchronization.
