"""Soñar2D Generator: 2D animation, rigging, foliage wind, normals and motion audio."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import uuid

import gradio as gr
from PIL import Image

from sonar2d_generator.audio import parse_sound_cues
from sonar2d_generator.attachments import HANDLING_MODES, attach_prop_frames
from sonar2d_generator.layers import extract_masked_overlay
from sonar2d_generator.mounts import MAX_RIDERS, compose_mount_riders, parse_mount_layout
from sonar2d_generator.audio_backend import MODEL_ID as AUDIO_MODEL_ID, generate_soundtrack, unload_audio_pipeline
from sonar2d_generator.export import fit_canvas, package_sprite_outputs, sample_frames
from sonar2d_generator.looping import correct_loop_seam, seam_error
from sonar2d_generator.motion_analysis import analyze_motion_events, analyze_rig_events
from sonar2d_generator.normals import NORMALS_MODEL_ID, estimate_sequence, temporal_smooth_normals, unload_normals_pipeline
from sonar2d_generator.prompts import ACTIONS, CAMERA_VIEWS, NEGATIVE_PROMPT, SUBJECT_TYPES, build_prompt, is_one_shot_action
from sonar2d_generator.reconstruction import (
    MODEL_ID as RECONSTRUCTION_MODEL_ID, editor_value_from_image, mask_from_editor,
    reconstruct_hidden_parts, unload_reconstruction_pipeline,
)
from sonar2d_generator.rigs import RIG_PROFILES, default_rig, generate_rigged_animation, infer_rig_action, parse_rig_json, is_one_shot_rig_action
from sonar2d_generator.transparency import remove_background
from sonar2d_generator.video_backend import MODEL_ID as VIDEO_MODEL_ID, generate_video_frames, unload_pipeline
from sonar2d_generator.wind import generate_wind_frames
from sonar2d_generator.level_forge import build_level_forge_export
from sonar2d_generator.level_segmentation import propose_image_masks, mask_editor_payload, unload_segmentation_pipeline
from sonar2d_generator.level_semantics import semantic_platform_mask, semantic_mask_editor_payload, unload_semantic_pipeline

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)
GENERATION_MODES = [
    "AI image-to-video",
    "Pose-guided 2D rig",
    "Grass / foliage wind simulation",
    "Mount / multi-rider composition",
]
MOUNT_RIDER_ACTIONS = [
    "Mounted idle / seat", "Mounted riding / bounce", "Mounted gallop / brace",
    "Mounted melee attack", "Mounted ranged attack", "Mounted steer / turn",
]


def _prepare_asset(image: Image.Image, width: int, height: int, bg: str) -> Image.Image:
    """Flatten alpha for the video model while preserving aspect ratio."""
    rgba = image.convert("RGBA")
    colors = {
        "White": (245, 245, 245, 255),
        "Magenta": (255, 0, 255, 255),
        "Neutral gray": (128, 128, 128, 255),
    }
    canvas = Image.new("RGBA", rgba.size, colors.get(bg, (128, 128, 128, 255)))
    canvas.alpha_composite(rgba)
    return fit_canvas(canvas.convert("RGB"), width, height).convert("RGB")


def _frame_selection(frames, guide_frames, count):
    selected = sample_frames(frames, count)
    selected_guides = sample_frames(guide_frames, count) if guide_frames else None
    return selected, selected_guides


def _cues_as_text(cues) -> str:
    return "\n".join(
        f"{cue.start_seconds:.2f} | {cue.duration_seconds:.2f} | {cue.prompt}"
        + (f"  [confidence {cue.confidence:.2f}]" if cue.confidence is not None else "")
        for cue in cues
    )


def _optional_painted_overlay(source: Image.Image, editor_value, label: str):
    """Extract an optional painted cutout; an untouched editor means no overlay."""
    if editor_value is None:
        return None
    try:
        overlay, _ = extract_masked_overlay(source, editor_value, label=label)
        return overlay
    except ValueError as exc:
        if "empty or too small" in str(exc):
            return None
        raise


def run_generation(
    image: Image.Image | None,
    subject_type: str,
    action: str,
    custom_prompt: str,
    camera_view: str,
    loop_mode: str,
    negative_prompt: str,
    remove_bg: bool,
    create_normals: bool,
    normal_steps: int,
    flip_green: bool,
    num_frames: int,
    columns: int,
    width: int,
    height: int,
    fps: int,
    inference_steps: int,
    seed: int,
    input_bg: str,
    make_sound: bool,
    sound_cues_text: str,
    sound_steps: int,
    sound_cfg: float,
    animation_mode: str,
    rig_profile: str,
    rig_json_text: str,
    custom_pose_json: str,
    rig_amplitude: float,
    secondary_motion: float,
    wind_anchor_x: float,
    wind_anchor_y: float,
    wind_strength: float,
    wind_direction: float,
    wind_gusts: float,
    wind_flutter: float,
    correct_loop: bool,
    loop_blend_frames: int,
    temporal_normals: bool,
    temporal_strength: float,
    auto_sound_cues: bool,
    reconstruct_missing_parts: bool = False,
    reconstruction_editor_value=None,
    reconstruction_prompt: str = "",
    reconstruction_composite_mode: str = "Behind original (transparent sprite)",
    reconstruction_steps: int = 25,
    reconstruction_seed: int = 4321,
    prop_image: Image.Image | None = None,
    prop_handling: str = "Right hand",
    prop_grip_x: float = 0.12,
    prop_grip_y: float = 0.50,
    prop_secondary_grip_x: float = 0.38,
    prop_secondary_grip_y: float = 0.50,
    prop_scale: float = 1.0,
    prop_angle: float = 0.0,
    prop_opacity: float = 1.0,
    prop_over_character: bool = False,
    prop_remove_background: bool = True,
    right_hand_mask_editor=None,
    left_hand_mask_editor=None,
    mount_rider_files=None,
    mount_seat_layout_json: str = "",
    mount_rider_action: str = "Mounted riding / bounce",
    mount_foreground_editor=None,
    progress=gr.Progress(),
):
    if image is None:
        raise gr.Error("Upload one image of the character, creature, plant or prop first.")
    if width % 8 or height % 8:
        raise gr.Error("Width and height must be multiples of 8.")
    if not (4 <= int(num_frames) <= 32):
        raise gr.Error("Frame count must be between 4 and 32.")
    if not (1 <= int(fps) <= 60):
        raise gr.Error("FPS must be between 1 and 60.")
    if animation_mode not in GENERATION_MODES:
        raise gr.Error("Select a valid animation mode.")
    if prop_image is not None and animation_mode != "Pose-guided 2D rig":
        raise gr.Error("Weapon/tool attachment currently requires Pose-guided 2D rig mode. Attach props to mounted riders after exporting their rider layer in this release.")

    animation_duration = int(num_frames) / float(fps)
    safe_action = action.lower().replace("/", "_").replace(" ", "_")
    job_id = f"{safe_action}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = OUTPUTS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source_rgba = image.convert("RGBA")
    source_rgba.save(job_dir / "asset_uploaded.png")
    input_has_transparency = source_rgba.getchannel("A").getextrema()[0] < 255
    if remove_bg and not input_has_transparency:
        progress(0.02, desc="Preparing isolated foreground asset")
        source_rgba = remove_background(source_rgba)

    reconstruction_report = None
    reconstructed_preview_path = None
    try:
        if reconstruct_missing_parts:
            progress(0.04, desc="Reconstructing missing / occluded sprite parts with AI inpainting")
            # Release other diffusion stages before loading the inpainting model on a T4.
            unload_pipeline(); unload_normals_pipeline(); unload_audio_pipeline()
            mask = mask_from_editor(reconstruction_editor_value, expected_size=source_rgba.size)
            completed, generated_parts_layer, reconstruction_report = reconstruct_hidden_parts(
                source_rgba, mask, reconstruction_prompt, seed=int(reconstruction_seed),
                steps=int(reconstruction_steps), composite_mode=reconstruction_composite_mode,
                background_remover=remove_background if reconstruction_composite_mode.startswith("Behind") else None,
            )
            source_rgba = completed
            source_rgba.save(job_dir / "asset_reconstructed.png")
            generated_parts_layer.save(job_dir / "reconstructed_parts_layer.png")
            mask.save(job_dir / "reconstruction_mask.png")
            (job_dir / "reconstruction_report.json").write_text(
                json.dumps(reconstruction_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            reconstructed_preview_path = job_dir / "asset_reconstructed.png"
            unload_reconstruction_pipeline()

    except Exception as exc:
        unload_reconstruction_pipeline()
        raise gr.Error(f"AI hidden-part reconstruction failed: {exc}") from exc

    right_hand_layer_source = None
    left_hand_layer_source = None
    mount_foreground_source = None
    if prop_image is not None:
        right_hand_layer_source = _optional_painted_overlay(
            source_rgba, right_hand_mask_editor, "right foreground hand mask"
        )
        left_hand_layer_source = _optional_painted_overlay(
            source_rgba, left_hand_mask_editor, "left foreground hand mask"
        )
    if animation_mode == "Mount / multi-rider composition":
        mount_foreground_source = _optional_painted_overlay(
            source_rgba, mount_foreground_editor, "mount foreground occluder mask"
        )

    source_rgba = fit_canvas(source_rgba, int(width), int(height))
    if right_hand_layer_source is not None:
        right_hand_layer_source = fit_canvas(right_hand_layer_source, int(width), int(height))
    if left_hand_layer_source is not None:
        left_hand_layer_source = fit_canvas(left_hand_layer_source, int(width), int(height))
    if mount_foreground_source is not None:
        mount_foreground_source = fit_canvas(mount_foreground_source, int(width), int(height))
    source_rgba.save(job_dir / "asset_prepared.png")

    generated_frames = []
    pose_guides = None
    rig_data = None
    poses = None
    accessory_frames = None
    hand_foreground_frames = None
    accessory_metadata = None
    mount_base_frames = None
    mount_foreground_frames = None
    rider_layer_frames = None
    mount_metadata = None
    prompt = ""
    used_video_model = None
    loop_correction_applied = False

    try:
        if animation_mode == "AI image-to-video":
            effective_prompt_timing = "One-shot" if is_one_shot_action(action, custom_prompt) else loop_mode
            prompt = build_prompt(action, custom_prompt, subject_type, camera_view, effective_prompt_timing)
            video_input = _prepare_asset(source_rgba, int(width), int(height), input_bg)
            progress(0.06, desc="Generating AI motion video")
            generated_frames = generate_video_frames(
                video_input,
                prompt,
                (negative_prompt or NEGATIVE_PROMPT).strip(),
                width=int(width), height=int(height), num_frames=int(num_frames),
                num_inference_steps=int(inference_steps), guidance_scale=9.0, seed=int(seed),
            )
            used_video_model = VIDEO_MODEL_ID
            unload_pipeline()
            if remove_bg:
                extracted = []
                for idx, frame in enumerate(generated_frames):
                    extracted.append(remove_background(frame))
                    progress(0.50 + 0.10 * ((idx + 1) / len(generated_frames)), desc=f"Removing background {idx+1}/{len(generated_frames)}")
                generated_frames = extracted
            else:
                generated_frames = [frame.convert("RGBA") for frame in generated_frames]
        elif animation_mode == "Pose-guided 2D rig":
            progress(0.06, desc="Building editable anatomy rig")
            rig_data = parse_rig_json(rig_json_text, rig_profile)
            if prop_image is not None and rig_data.get("profile") != "Humanoid":
                raise ValueError("Weapon/tool attachment currently requires a Humanoid rig with wrist joints.")
            motion_name = infer_rig_action(action, custom_prompt)
            effective_loop = (loop_mode == "Loop") and not is_one_shot_rig_action(motion_name)
            generated_frames, pose_guides, poses = generate_rigged_animation(
                source_rgba, rig_data, motion_name, int(num_frames), amplitude=float(rig_amplitude),
                secondary_motion=float(secondary_motion), loop=effective_loop,
                custom_pose_json=custom_pose_json,
            )
            # The deterministic rig sequence already has a periodic phase for loops.
            prompt = f"Pose-guided 2D puppet deformation: {rig_data.get('profile')} / {motion_name}"
        elif animation_mode == "Grass / foliage wind simulation":
            progress(0.06, desc="Simulating anchored grass and foliage wind")
            generated_frames = generate_wind_frames(
                source_rgba, int(num_frames), fps=int(fps), anchor_x=float(wind_anchor_x),
                anchor_y=float(wind_anchor_y), strength=float(wind_strength), direction=float(wind_direction),
                gusts_per_loop=float(wind_gusts), blade_flutter=float(wind_flutter),
            )
            prompt = "Procedural anchored foliage wind field; roots pinned, leaf tips receive secondary motion."
        else:
            # Mount and every rider are animated independently, then aligned on
            # editable seat anchors. One mount may carry up to four characters.
            rider_paths = mount_rider_files or []
            if not isinstance(rider_paths, (list, tuple)):
                rider_paths = [rider_paths]
            rider_paths = [item for item in rider_paths if item]
            if not 1 <= len(rider_paths) <= MAX_RIDERS:
                raise ValueError(f"Upload between 1 and {MAX_RIDERS} rider character images.")
            progress(0.06, desc="Animating mount creature")
            rig_data = parse_rig_json(rig_json_text, rig_profile)
            if rig_data.get("profile") == "Humanoid":
                raise ValueError("Choose a non-humanoid mount rig, such as Quadruped, Bird, Fish or Serpent.")
            motion_name = infer_rig_action(action, custom_prompt)
            mount_loop = (loop_mode == "Loop") and not is_one_shot_rig_action(motion_name)
            mount_base_frames, pose_guides, poses = generate_rigged_animation(
                source_rgba, rig_data, motion_name, int(num_frames), amplitude=float(rig_amplitude),
                secondary_motion=float(secondary_motion), loop=mount_loop,
                custom_pose_json=custom_pose_json,
            )
            generated_frames = mount_base_frames
            if mount_foreground_source is not None:
                progress(0.18, desc="Animating mount foreground occluder layer")
                mount_foreground_frames, _, _ = generate_rigged_animation(
                    mount_foreground_source, rig_data, motion_name, int(num_frames),
                    amplitude=float(rig_amplitude), secondary_motion=float(secondary_motion),
                    loop=mount_loop, custom_pose_json=custom_pose_json,
                )
            seat_layout = parse_mount_layout(mount_seat_layout_json, len(rider_paths))
            rider_sequences = []
            rider_names = []
            for rider_index, rider_path in enumerate(rider_paths):
                progress(0.20 + 0.24 * (rider_index / max(1, len(rider_paths))), desc=f"Animating rider {rider_index + 1}/{len(rider_paths)}")
                with Image.open(rider_path) as opened:
                    rider_source = opened.convert("RGBA")
                if remove_bg and rider_source.getchannel("A").getextrema()[0] == 255:
                    rider_source = remove_background(rider_source)
                rider_source = fit_canvas(rider_source, int(width), int(height))
                rider_rig = default_rig("Humanoid")
                rider_frames, _, _ = generate_rigged_animation(
                    rider_source, rider_rig, mount_rider_action, int(num_frames),
                    amplitude=float(rig_amplitude), secondary_motion=float(secondary_motion),
                    loop=(loop_mode == "Loop"),
                )
                rider_sequences.append(rider_frames)
                rider_name = Path(rider_path).stem or f"rider_{rider_index + 1}"
                if rider_name in rider_names:
                    rider_name = f"{rider_name}_{rider_index + 1}"
                rider_names.append(rider_name)
                rider_source.save(job_dir / f"rider_{rider_index + 1:02d}_uploaded.png")
            progress(0.46, desc=f"Compositing {len(rider_sequences)} rider(s) onto mount seats")
            generated_frames, rider_layer_frames = compose_mount_riders(
                mount_base_frames, rider_sequences, seat_layout, rider_names=rider_names,
                mount_foreground_frames=mount_foreground_frames,
            )
            mount_metadata = {
                "rider_count": len(rider_sequences), "rider_names": rider_names,
                "mount_rig_profile": rig_data.get("profile"), "mount_action": motion_name,
                "rider_action": mount_rider_action, "seat_layout": seat_layout,
                "mount_foreground_occluder": bool(mount_foreground_frames),
                "composition": "independent rider rigs aligned to normalized mount seat anchors; mount foreground layer is composited last",
            }
            (job_dir / "mount_layout.json").write_text(json.dumps(mount_metadata, indent=2), encoding="utf-8")
            prompt = f"Multi-rider mount composition: {len(rider_sequences)} rider(s) on {rig_data.get('profile')} mount / {motion_name}"

        if prop_image is not None:
            if animation_mode != "Pose-guided 2D rig" or rig_data is None or poses is None:
                raise ValueError("Weapon/tool attachment currently requires Pose-guided 2D rig mode. Select that engine and a Humanoid rig.")
            prop_rgba = prop_image.convert("RGBA")
            alpha_min, alpha_max = prop_rgba.getchannel("A").getextrema()
            if alpha_min == alpha_max == 255 and prop_remove_background:
                progress(0.50, desc="Isolating uploaded weapon/tool sprite")
                prop_rgba = remove_background(prop_rgba)
            progress(0.52, desc="Attaching weapon/tool to animated hand joints")
            generated_frames, accessory_frames, hand_foreground_frames, accessory_metadata = attach_prop_frames(
                generated_frames, prop_rgba, rig_data, poses,
                handling=prop_handling,
                grip=(float(prop_grip_x), float(prop_grip_y)),
                secondary_grip=(float(prop_secondary_grip_x), float(prop_secondary_grip_y)),
                scale=float(prop_scale), angle_offset=float(prop_angle), opacity=float(prop_opacity),
                prop_over_character=bool(prop_over_character),
                right_hand_layer=right_hand_layer_source,
                left_hand_layer=left_hand_layer_source,
            )
            prop_rgba.save(job_dir / "weapon_tool_uploaded.png")
            (job_dir / "prop_attachment.json").write_text(
                json.dumps(accessory_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        if not generated_frames:
            raise RuntimeError("The selected animation backend returned no frames.")
        progress(0.54, desc="Sampling animation frames")
        selected, selected_guides = _frame_selection(generated_frames, pose_guides, int(num_frames))
        animation_duration = len(selected) / float(fps)

        if loop_mode == "Loop" and correct_loop and animation_mode == "AI image-to-video":
            before = seam_error(selected)
            selected = correct_loop_seam(selected, int(loop_blend_frames))
            loop_correction_applied = True
            after = seam_error(selected)
        else:
            before = seam_error(selected)
            after = before

        # Normals are generated only after releasing the image-to-video model.
        normal_frames = None
        if create_normals:
            progress(0.60, desc="Estimating per-frame screen-space normals")
            normal_frames = estimate_sequence(selected, steps=int(normal_steps), flip_green=bool(flip_green))
            unload_normals_pipeline()
            if temporal_normals:
                progress(0.68, desc="Stabilizing normal maps with motion-compensated temporal smoothing")
                normal_frames = temporal_smooth_normals(
                    selected, normal_frames, strength=float(temporal_strength), loop=(loop_mode == "Loop"), bidirectional=True,
                )

        # Motion-aware audio proposes events from the generated frames, then the
        # MOSS text-to-audio model generates a clip for each proposal.
        motion_report = None
        all_cues = []
        if auto_sound_cues:
            progress(0.76, desc="Analyzing motion to suggest sound-event timestamps")
            if poses is not None and rig_data is not None:
                selected_poses = poses[:len(selected)]
                detected, motion_report = analyze_rig_events(
                    selected_poses, rig_data, fps=int(fps), loop=(loop_mode == "Loop"),
                )
                if not detected:
                    detected, motion_report = analyze_motion_events(
                        selected, fps=int(fps), subject_type=subject_type, action=action,
                    )
            else:
                detected, motion_report = analyze_motion_events(
                    selected, fps=int(fps), subject_type=subject_type, action=action,
                )
            all_cues.extend(detected)
        if (sound_cues_text or "").strip():
            all_cues.extend(parse_sound_cues(sound_cues_text, animation_duration))
        # Ensure auto-generated cue times match actual selected clip duration.
        all_cues = [c for c in all_cues if c.start_seconds < animation_duration and c.start_seconds + c.duration_seconds <= animation_duration + 1e-6]

        soundtrack_path = None
        sound_manifest = None
        if make_sound:
            if not all_cues:
                raise ValueError("No sound cues were supplied or detected. Enable automatic event suggestions or enter manual cues.")
            progress(0.80, desc=f"Generating {len(all_cues)} motion-timed sound effects")
            soundtrack_path, sound_manifest = generate_soundtrack(
                all_cues, job_dir, animation_duration=animation_duration,
                inference_steps=int(sound_steps), cfg_scale=float(sound_cfg),
            )
            unload_audio_pipeline()

        # Save rig pose positions as JSON for later editing/replay.
        if poses is not None:
            pose_manifest = [
                {joint: [round(float(x), 6), round(float(y), 6)] for joint, (x, y) in pose.items()}
                for pose in poses
            ]
            (job_dir / "pose_sequence.json").write_text(json.dumps(pose_manifest, indent=2), encoding="utf-8")

        progress(0.90, desc="Packing color, normals, pose guides and audio")
        metadata = {
            "application": "Soñar2D Generator", "application_version": "0.7.0",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "animation_mode": animation_mode, "subject_type": subject_type, "action": action,
            "camera_view": camera_view,
            "loop_mode": ("One-shot (preset enforced)" if is_one_shot_action(action, custom_prompt) else loop_mode),
            "prompt": prompt,
            "negative_prompt": (negative_prompt or NEGATIVE_PROMPT).strip() if animation_mode == "AI image-to-video" else None,
            "seed": int(seed) if animation_mode == "AI image-to-video" else None,
            "video_model": used_video_model,
            "rig_profile": rig_data.get("profile") if rig_data else None,
            "rig_action_is_one_shot": bool(rig_data and is_one_shot_rig_action(motion_name)),
            "weapon_tool_attached": bool(accessory_frames),
            "prop_handling": accessory_metadata,
            "weapon_hand_occlusion": bool(accessory_metadata and any(accessory_metadata.get("foreground_hand_layers", {}).values())),
            "mount_composition": mount_metadata,
            "rig_pose_sequence": "pose_sequence.json" if poses is not None else None,
            "normal_model": NORMALS_MODEL_ID if create_normals else None,
            "normal_maps_generated": bool(create_normals),
            "temporal_normal_smoothing": bool(create_normals and temporal_normals),
            "temporal_normal_strength": float(temporal_strength) if create_normals and temporal_normals else 0,
            "normal_estimation_steps": int(normal_steps) if create_normals else None,
            "background_removed": bool(remove_bg),
            "input_had_alpha_transparency": bool(input_has_transparency),
            "ai_part_reconstruction": bool(reconstruction_report),
            "reconstruction_model": RECONSTRUCTION_MODEL_ID if reconstruction_report else None,
            "reconstruction_report": "reconstruction_report.json" if reconstruction_report else None,
            "reconstructed_asset": "asset_reconstructed.png" if reconstruction_report else None,
            "reconstructed_parts_layer": "reconstructed_parts_layer.png" if reconstruction_report else None,
            "loop_correction_applied": loop_correction_applied,
            "loop_seam_error_before": before, "loop_seam_error_after": after,
            "motion_analysis": "motion_analysis.json" if motion_report else None,
            "sound_effects_generated": bool(make_sound), "sound_model": AUDIO_MODEL_ID if make_sound else None,
            "sound_cue_manifest": str(sound_manifest.relative_to(job_dir)) if sound_manifest else None,
            "sound_synchronization": "Optical-flow event proposals plus user-editable timestamp placement; not semantic contact detection.",
            "animation_duration_seconds": animation_duration,
            "application_license": "GPLv3 (code); CC BY-SA 4.0 (original assets)",
        }
        result = package_sprite_outputs(
            selected, job_dir, output_frame_count=len(selected), columns=int(columns),
            cell_width=int(width), cell_height=int(height), fps=int(fps),
            normal_frames=normal_frames, metadata=metadata, audio_path=soundtrack_path,
            pose_guide_frames=selected_guides, rig_data=rig_data, motion_report=motion_report,
            normal_map_convention="DirectX" if flip_green else "OpenGL",
            accessory_frames=accessory_frames,
            accessory_metadata=accessory_metadata,
            hand_foreground_frames=hand_foreground_frames,
            mount_base_frames=mount_base_frames,
            mount_foreground_frames=mount_foreground_frames,
            rider_layer_frames=rider_layer_frames,
        )
        progress(1.0, desc="Export complete")
        mode_note = {
            "AI image-to-video": "AI video generation",
            "Pose-guided 2D rig": f"rigged {rig_data.get('profile') if rig_data else 'sprite'} deformation",
            "Grass / foliage wind simulation": "procedural wind simulation",
            "Mount / multi-rider composition": f"mount composition with {len(rider_layer_frames or {})} rider(s)",
        }[animation_mode]
        status = (
            f"Done — {len(selected)} frames exported using {mode_note}.\n"
            f"Color sheet: {result['color_sheet']}\n"
            f"Normal sheet: {result.get('normal_sheet', 'not generated')}\n"
            f"Pose-guide sheet: {result.get('pose_guide_sheet', 'not applicable')}\n"
            f"Weapon/tool sheet: {result.get('accessory_sheet', 'not attached')}\n"
            f"Foreground hand sheet: {result.get('hand_foreground_sheet', 'not used')}\n"
            f"Mount/rider layer sheets: {len(rider_layer_frames or {}) + (1 if mount_base_frames else 0) + (1 if mount_foreground_frames else 0)}\n"
            f"Motion-derived sound suggestions: {len(motion_report.get('events', [])) if motion_report else 0}\n"
            f"AI hidden-part reconstruction: {'applied' if reconstruction_report else 'not used'}\n"
            f"Soundtrack: {soundtrack_path if soundtrack_path else 'not generated'}\n"
            f"Loop seam error: {before:.4f} → {after:.4f}\n"
            f"MP4: {result['mp4']}\nZIP: {result['zip']}"
        )
        return (
            status, str(result["gif"]), str(result["color_sheet"]),
            str(result["normal_sheet"]) if result.get("normal_sheet") else None,
            str(result["mp4"]), str(soundtrack_path) if soundtrack_path else None,
            str(result["pose_guide_sheet"]) if result.get("pose_guide_sheet") else None,
            _cues_as_text(all_cues), str(result["zip"]),
            str(reconstructed_preview_path) if reconstructed_preview_path else None,
            str(result["accessory_sheet"]) if result.get("accessory_sheet") else None,
            str(result["hand_foreground_sheet"]) if result.get("hand_foreground_sheet") else None,
            [str(path) for path in [*( [result["mount_base_sheet"]] if result.get("mount_base_sheet") else [] ), *( [result["mount_foreground_sheet"]] if result.get("mount_foreground_sheet") else [] ), *(list(result.get("rider_layer_sheets", {}).values()))]],
        )
    except Exception as exc:
        unload_pipeline(); unload_normals_pipeline(); unload_audio_pipeline(); unload_reconstruction_pipeline()
        raise gr.Error(f"Generation failed: {exc}") from exc


def run_level_forge(
    primary_reference: Image.Image | None,
    additional_reference_files,
    target_room_count: int,
    terrain_mask_editor,
    hazard_mask_editor,
    room_graph_json: str,
    room_width: int,
    room_height: int,
    tile_size: int,
    biome_notes: str,
    generate_environment_art: bool,
    art_strength: float,
    art_steps: int,
    art_seed: int,
    auto_semantic_platforms: bool,
    semantic_confidence: float,
    build_autotiles: bool,
    include_gameplay_logic: bool,
    target_engine: str,
    default_dark_rooms: bool,
    normal_map_mask_editor,
    generate_selective_normals: bool,
    normal_map_method: str,
    normal_steps: int,
    normal_strength: float,
    enable_torch_light: bool,
    torch_light_radius: float,
    torch_light_energy: float,
    torch_flicker: float,
    enable_light_shadows: bool,
):
    """Create an AI-assisted 1–64-room Godot 3.x/4.x project."""
    if primary_reference is None:
        raise gr.Error("Upload at least one biome or room reference image.")
    refs = [primary_reference.convert("RGBA")]
    paths = additional_reference_files or []
    if not isinstance(paths, (list, tuple)):
        paths = [paths]
    for path in paths[:63]:
        if not path:
            continue
        try:
            with Image.open(path) as opened:
                refs.append(opened.convert("RGBA"))
        except Exception as exc:
            raise gr.Error(f"Could not read additional reference image {path}: {exc}") from exc
    if len(paths) > 63:
        raise gr.Error("A maximum of 64 reference images is supported.")
    if room_graph_json.strip():
        try:
            graph_count = len(json.loads(room_graph_json).get("rooms", []))
            if graph_count:
                target_room_count = graph_count
        except Exception:
            pass  # The builder emits the precise JSON parse error.
    try:
        result = build_level_forge_export(
            refs, terrain_mask_editor=terrain_mask_editor,
            hazard_mask_editor=hazard_mask_editor, room_graph_json=room_graph_json,
            room_width=int(room_width), room_height=int(room_height),
            tile_size=int(tile_size), biome_prompt=biome_notes,
            output_root=OUTPUTS / "level_forge", target_room_count=int(target_room_count),
            generate_environment_art=bool(generate_environment_art),
            art_strength=float(art_strength), art_steps=int(art_steps), art_seed=int(art_seed),
            auto_semantic_platforms=bool(auto_semantic_platforms),
            semantic_confidence=float(semantic_confidence),
            build_autotiles=bool(build_autotiles), include_gameplay_logic=bool(include_gameplay_logic),
            target_engine=str(target_engine),
            default_dark_rooms=bool(default_dark_rooms),
            normal_map_mask_editor=normal_map_mask_editor,
            generate_selective_normals=bool(generate_selective_normals),
            normal_map_method=str(normal_map_method), normal_steps=int(normal_steps),
            normal_strength=float(normal_strength),
            enable_torch_light=bool(enable_torch_light),
            torch_light_radius=float(torch_light_radius), torch_light_energy=float(torch_light_energy),
            torch_flicker=float(torch_flicker), enable_light_shadows=bool(enable_light_shadows),
        )
        validation_text = json.dumps(result["validation"], indent=2, ensure_ascii=False)
        return result["status"], result["preview"], result["archive"], validation_text
    except Exception as exc:
        unload_semantic_pipeline()
        unload_normals_pipeline()
        raise gr.Error(f"Level Forge failed: {exc}") from exc


def run_dpt_platform_proposal(reference_image: Image.Image | None, threshold: float):
    if reference_image is None:
        raise gr.Error("Upload the primary biome/room reference first.")
    try:
        mask, report = semantic_platform_mask(reference_image, confidence_threshold=float(threshold))
        payload = semantic_mask_editor_payload(reference_image, mask)
        return payload, json.dumps(report, indent=2)
    except Exception as exc:
        raise gr.Error(f"Semantic platform detection failed: {exc}") from exc
    finally:
        unload_semantic_pipeline()


def _rig_template_text(profile: str) -> str:
    return json.dumps(default_rig(profile), indent=2)


def run_sam2_mask_proposals(reference_image: Image.Image | None):
    if reference_image is None:
        raise gr.Error("Upload the primary room reference first.")
    try:
        masks, gallery = propose_image_masks(reference_image, max_proposals=24)
        return gallery, masks, f"SAM2 proposed {len(masks)} region masks. Choose a mask index and apply it, then refine the terrain editor manually."
    except Exception as exc:
        raise gr.Error(f"SAM2 mask proposals failed: {exc}") from exc
    finally:
        # Preserve masks in Gradio State but free T4 VRAM before other model stages.
        unload_segmentation_pipeline()


def apply_sam2_mask(reference_image: Image.Image | None, masks, selected_index: float):
    try:
        return mask_editor_payload(reference_image, masks, int(selected_index))
    except Exception as exc:
        raise gr.Error(f"Could not apply SAM2 mask: {exc}") from exc


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Soñar2D Generator v0.13.1") as demo:
        gr.Markdown(
            "# Soñar2D Generator v0.13.1\n"
            "### One image → rigged or AI-generated motion → color + stable normals → motion-aware sound"
        )
        gr.Markdown(
            "> **Choose the right mode:** AI image-to-video creates generative motion but may drift. "
            "Pose-guided 2D rig deforms an editable sprite; use the AI hidden-part reconstruction panel first "
            "to generate plausible missing limbs or surfaces inside a painted mask. Foliage mode pins the root and simulates periodic wind. "
            "Weapon handling supports painted foreground hand cutouts; mount mode supports one mount and up to four separately uploaded riders.\n\n"
            "> **Licensing:** software code is GPLv3; original non-code creative assets are CC BY-SA 4.0. "
            "Downloaded checkpoints are third-party materials with separate upstream terms. Review each model card "
            "and usage restrictions before downloading or using a checkpoint."
        )
        with gr.Row():
            with gr.Column(scale=1):
                source = gr.Image(label="One image of the asset", type="pil", image_mode="RGBA", height=330)
                mode = gr.Dropdown(GENERATION_MODES, value="AI image-to-video", label="Animation engine")
                subject_type = gr.Dropdown(list(SUBJECT_TYPES), value="Humanoid", label="Asset category")
                action = gr.Dropdown(list(ACTIONS), value="Run / fast locomotion", label="Animation preset (62 named actions + Custom)")
                gr.Markdown("Turn transitions, dodges, vaults, rolls, combat and interaction presets are one-shots. For true front/back view changes use AI image-to-video; the pose rig uses a 2.5D turn cue. The hand-assisted vault reaches to an implied obstacle; it is not a collision simulation.")
                prompt = gr.Textbox(
                    label="Custom animation instructions (AI mode) / motion description",
                    placeholder="A six-legged insect scuttles sideways... / grass blades bend in gusts...",
                    lines=3,
                )
                with gr.Row():
                    camera_view = gr.Dropdown(list(CAMERA_VIEWS), value="Keep input view", label="Camera view (AI mode)")
                    loop_mode = gr.Dropdown(["Loop", "One-shot"], value="Loop", label="Timing")
                negative = gr.Textbox(label="Negative prompt (AI mode)", value=NEGATIVE_PROMPT, lines=2)
                background = gr.Dropdown(["Neutral gray", "White", "Magenta"], value="Neutral gray", label="AI video background color")
                remove_bg = gr.Checkbox(value=True, label="Remove background / isolate subject (rembg required)")
            with gr.Column(scale=1):
                gr.Markdown("### Output settings")
                with gr.Row():
                    width = gr.Dropdown([384, 448, 512, 576], value=512, label="Frame width")
                    height = gr.Dropdown([512, 576, 640, 704, 768], value=768, label="Frame height")
                with gr.Row():
                    frame_count = gr.Slider(4, 32, value=16, step=1, label="Frames")
                    columns = gr.Slider(2, 8, value=4, step=1, label="Sprite-sheet columns")
                with gr.Row():
                    fps = gr.Slider(4, 24, value=8, step=1, label="FPS")
                    seed = gr.Number(value=1234, precision=0, label="Seed (AI mode)")
                gr.Markdown("### Normal maps")
                create_normals = gr.Checkbox(value=True, label="Generate per-frame normal maps")
                normal_steps = gr.Slider(10, 50, value=10, step=5, label="Marigold steps")
                flip_green = gr.Checkbox(value=False, label="Flip green channel (DirectX convention)")
                temporal_normals = gr.Checkbox(value=True, label="Temporal normal consistency (optical-flow reprojection)")
                temporal_strength = gr.Slider(0, .85, value=.35, step=.05, label="Temporal smoothing strength")

        with gr.Accordion("AI hidden-part reconstruction (new)", open=False):
            gr.Markdown(
                "Paint **magenta** over the missing/occluded area. Describe the part you want the model to complete, "
                "including its material, colors and style. The inpainting model generates a plausible completion from "
                "the visible context. In **Behind original** mode, the generated part is layered under your original "
                "transparent sprite so the torso/foreground remains on top. Use **Replace masked region** for direct repairs.\n\n"
                "> One image cannot reveal the true unseen geometry. The model makes a best-effort visual reconstruction; "
                "review it before rigging. This optional checkpoint is third-party material and is not covered by the "
                "project licenses. Review its current upstream model card and terms before use."
            )
            reconstruction_editor = gr.ImageEditor(
                label="Mask editor — paint over the missing part in magenta",
                type="pil", image_mode="RGBA", height=360,
                brush=gr.Brush(default_size=28, colors=["#ff00ff"], default_color="#ff00ff", color_mode="fixed"),
                layers=gr.LayerOptions(allow_additional_layers=False),
            )
            source.change(fn=editor_value_from_image, inputs=source, outputs=reconstruction_editor)
            reconstruct_missing = gr.Checkbox(value=False, label="Enable AI part reconstruction before animation")
            reconstruction_prompt_box = gr.Textbox(
                label="Describe the missing part",
                placeholder="The character's left forearm and gloved hand, matching the existing dark armor, burgundy cloth, silver trim and cel-shaded game-art style",
                lines=3,
            )
            with gr.Row():
                reconstruction_composite = gr.Dropdown(
                    ["Behind original (transparent sprite)", "Replace masked region"],
                    value="Behind original (transparent sprite)", label="How to composite the generated part",
                )
                reconstruction_steps = gr.Slider(10, 40, value=25, step=5, label="Inpainting steps (T4 preset)")
                reconstruction_seed = gr.Number(value=4321, precision=0, label="Reconstruction seed")
            gr.Markdown(
                "**Mask tips:** mark the entire intended silhouette of the missing limb/appendage, including the empty space it should occupy. "
                "For a limb hidden behind the torso, let the mask extend behind the torso edge; choose Behind original and use a transparent PNG. "
                "For surface repair on an opaque image, choose Replace masked region."
            )

        with gr.Accordion("Pose-guided animation and creature-specific rigs", open=True):
            gr.Markdown(
                "Use the 2D rig engine when you want repeatable limb/appendage placement. The built-in skeleton is a "
                "starter template: adjust normalized joint positions in Rig JSON to match your uploaded sprite. "
                "For best results, use a transparent isolated subject with visible joints."
            )
            with gr.Row():
                rig_profile = gr.Dropdown(RIG_PROFILES, value="Humanoid", label="Rig anatomy")
                rig_amplitude = gr.Slider(.1, 1.5, value=1.0, step=.05, label="Main pose amplitude")
                secondary_motion = gr.Slider(0, 1.5, value=.65, step=.05, label="Secondary motion")
            rig_json = gr.Code(
                label="Editable rig JSON (template auto-loads when anatomy changes)",
                language="json", lines=18, value=_rig_template_text("Humanoid"),
            )
            rig_profile.change(fn=_rig_template_text, inputs=rig_profile, outputs=rig_json)
            custom_pose_json = gr.Code(
                label="Optional custom keyframe angles JSON (overrides selected joint angles)",
                language="json", lines=6,
                value="",
            )
            gr.Markdown("**Custom pose JSON example:** `keyframes` contains frame numbers and joint angles in degrees. The rig JSON defines each joint's normalized `x`, `y`, `parent` and optional `role`. See `docs/RIGGING_AND_CONTROLS.md`. ")

        with gr.Accordion("Weapon, tool and handheld prop attachment", open=False):
            gr.Markdown(
                "Upload a transparent PNG of a sword, gun, shield, staff, axe, pickaxe, torch or other item. "
                "The prop is transformed from editable grip points to the character's animated wrist joints. "
                "Use a Humanoid rig in Pose-guided 2D rig mode. Two-handed mode maps two prop grip points to both hands. "
                "For proper hand-over-handle depth, paint each hand in the foreground masks below. Soñar2D Generator cuts the hand out of the warped body, puts the prop behind it, then restores the hand as the topmost layer."
            )
            prop_image = gr.Image(label="Weapon / tool / prop sprite (transparent PNG recommended)", type="pil", image_mode="RGBA", height=210)
            with gr.Row():
                prop_handling = gr.Dropdown(HANDLING_MODES, value="Right hand", label="Attachment / handling style")
                prop_scale = gr.Slider(.1, 2.5, value=1.0, step=.05, label="Prop scale")
                prop_angle = gr.Slider(-180, 180, value=0, step=1, label="Grip angle offset (degrees)")
            gr.Markdown("**Primary grip point** is the point on the prop that sits in the selected hand. For Two-handed grip, the secondary point maps to the opposite hand.")
            with gr.Row():
                prop_grip_x = gr.Slider(0, 1, value=.12, step=.01, label="Primary grip X")
                prop_grip_y = gr.Slider(0, 1, value=.50, step=.01, label="Primary grip Y")
            with gr.Row():
                prop_secondary_grip_x = gr.Slider(0, 1, value=.38, step=.01, label="Secondary grip X")
                prop_secondary_grip_y = gr.Slider(0, 1, value=.50, step=.01, label="Secondary grip Y")
            with gr.Row():
                prop_opacity = gr.Slider(0, 1, value=1.0, step=.05, label="Prop opacity")
                prop_over_character = gr.Checkbox(value=True, label="Render prop above torso / body")
                prop_remove_background = gr.Checkbox(value=True, label="Remove prop background if opaque (rembg)")
            gr.Markdown(
                "**Foreground hand masks (recommended):** paint only the visible right-hand pixels on the first editor and the left-hand pixels on the second. "
                "The app extracts those pixels, aligns them to each animated elbow/wrist pair, clears their old pixels from the character frame, "
                "draws the weapon/tool, then composites the hand cutouts over the handle. For two-handed grip, paint both hands."
            )
            right_hand_mask_editor = gr.ImageEditor(
                label="Right hand foreground mask — paint the hand only",
                type="pil", image_mode="RGBA", height=250,
                brush=gr.Brush(default_size=14, colors=["#ff00ff"], default_color="#ff00ff", color_mode="fixed"),
                layers=gr.LayerOptions(allow_additional_layers=False),
            )
            left_hand_mask_editor = gr.ImageEditor(
                label="Left hand foreground mask — paint the hand only",
                type="pil", image_mode="RGBA", height=250,
                brush=gr.Brush(default_size=14, colors=["#ff00ff"], default_color="#ff00ff", color_mode="fixed"),
                layers=gr.LayerOptions(allow_additional_layers=False),
            )
            source.change(fn=editor_value_from_image, inputs=source, outputs=right_hand_mask_editor)
            source.change(fn=editor_value_from_image, inputs=source, outputs=left_hand_mask_editor)

        with gr.Accordion("Mount / multi-rider composition", open=False):
            gr.Markdown(
                "Select **Mount / multi-rider composition** in Animation engine. Upload the mount image in the main image input, "
                "then upload one to four separate rider character images here. The mount and each rider animate on their own skeleton; "
                "seat anchors align each rider's pelvis to a normalized point on the mount. Edit the seat JSON for your creature's saddle layout. "
                "A painted mount foreground layer can cover rider legs or saddle straps after the riders are composited."
            )
            rider_files = gr.File(
                label="Rider character images (1–4 separate PNG/JPG files)",
                file_count="multiple", file_types=["image"], type="filepath",
            )
            mount_rider_action = gr.Dropdown(
                MOUNT_RIDER_ACTIONS, value="Mounted riding / bounce", label="Rider animation"
            )
            from sonar2d_generator.mounts import default_mount_seat_layout
            mount_seat_layout = gr.Code(
                label="Editable multi-rider seat layout JSON (normalized mount coordinates)",
                language="json", lines=16,
                value=json.dumps(default_mount_seat_layout(2), indent=2),
            )
            mount_foreground_editor = gr.ImageEditor(
                label="Optional mount foreground occluder — paint mount parts that should appear in front of riders",
                type="pil", image_mode="RGBA", height=280,
                brush=gr.Brush(default_size=24, colors=["#ff00ff"], default_color="#ff00ff", color_mode="fixed"),
                layers=gr.LayerOptions(allow_additional_layers=False),
            )
            source.change(fn=editor_value_from_image, inputs=source, outputs=mount_foreground_editor)

        with gr.Accordion("Grass and foliage wind simulation", open=False):
            with gr.Row():
                wind_anchor_x = gr.Slider(0, 1, value=.5, step=.01, label="Root anchor X (normalized)")
                wind_anchor_y = gr.Slider(0, 1, value=.94, step=.01, label="Root anchor Y (normalized)")
            with gr.Row():
                wind_strength = gr.Slider(0, .15, value=.055, step=.005, label="Wind strength")
                wind_direction = gr.Slider(-1, 1, value=1, step=.1, label="Wind direction")
            with gr.Row():
                wind_gusts = gr.Slider(.5, 3, value=1, step=.25, label="Gust cycles per loop")
                wind_flutter = gr.Slider(0, 1, value=.25, step=.05, label="Blade flutter")
            gr.Markdown("The selected root anchor remains pinned. This is image-space deformation; use transparent cutouts for best results.")

        with gr.Accordion("Automatic loop correction", open=False):
            correct_loop = gr.Checkbox(value=True, label="Correct AI-video loop seam")
            loop_blend_frames = gr.Slider(1, 8, value=4, step=1, label="Tail-to-start blend frames")
            gr.Markdown("The AI-video path crossfades the end toward the first frame and verifies endpoint error. Procedural rig/wind cycles are generated periodically and normally do not need this dissolve.")

        with gr.Accordion("Motion-aware synchronized sound effects", open=False):
            make_sound = gr.Checkbox(value=False, label="Generate sound effects with optional MOSS-SoundEffect v2")
            auto_sound = gr.Checkbox(value=True, label="Analyze animation motion and suggest SFX timestamps automatically")
            sound_cues = gr.Textbox(
                label="Additional manual cue timeline (optional)",
                value="",
                placeholder="0.00 | 0.25 | a heavy boot stepping on wet soil\n0.75 | 0.4 | armor and cloth rustling",
                lines=5,
            )
            with gr.Row():
                sound_steps = gr.Slider(10, 60, value=30, step=5, label="Sound generation steps")
                sound_cfg = gr.Slider(1, 8, value=4, step=.5, label="Sound guidance")
            gr.Markdown(
                "Optical flow proposes motion accents and timestamps. It does not reliably identify semantic foot contacts; "
                "review the suggested cues before using them in a final game build. Install optional MOSS in the Colab notebook first."
            )

        with gr.Accordion("Level Forge — AI-assisted Metroidvania world builder (up to 64 rooms)", open=False):
            gr.Markdown(
                "Build a connected Godot 3.x or 4.x platformer from one or more biome references. One reference can be reused across many rooms. "
                "Optional Diffusers image-to-image creates new environment artwork; DPT ADE20K proposes walkable terrain candidates; "
                "a 47-variant 3x3-minimal autotile atlas is generated for each room; the Godot export includes a starter gameplay framework. "
                "Review all generated art and terrain masks before shipping."
            )
            level_primary_reference = gr.Image(
                label="Primary biome / room reference image", type="pil", image_mode="RGBA", height=300
            )
            level_additional_references = gr.File(
                label="Additional style / room references (up to 63 more; optional)",
                file_count="multiple", file_types=["image"], type="filepath",
            )
            with gr.Row():
                level_target_engine = gr.Dropdown(
                    ["Godot 3.x (3.5/3.6)", "Godot 4.x (4.0–4.2)", "Godot 4.x (4.3+)"],
                    value="Godot 3.x (3.5/3.6)", label="Godot export target",
                )
                level_room_count = gr.Slider(1, 64, value=8, step=1, label="Target number of rooms (maximum 64)")
                level_room_width = gr.Dropdown([640, 800, 960, 1280, 1600], value=960, label="Room width (px)")
                level_room_height = gr.Dropdown([360, 450, 540, 720, 900], value=540, label="Room height (px)")
                level_tile_size = gr.Dropdown([16, 24, 32, 48, 64], value=32, label="Tile size")
            terrain_mask_editor = gr.ImageEditor(
                label="Terrain collision mask — paint solid ground, walls and platforms in magenta",
                type="pil", image_mode="RGBA", height=300,
                brush=gr.Brush(default_size=24, colors=["#ff00ff"], default_color="#ff00ff", color_mode="fixed"),
                layers=gr.LayerOptions(allow_additional_layers=False),
            )
            with gr.Row():
                dpt_threshold = gr.Slider(0.05, 0.9, value=0.24, step=0.01, label="Semantic platform confidence")
                dpt_button = gr.Button("Suggest platforms with DPT AI")
            semantic_report = gr.Code(label="Semantic candidate report", language="json", lines=6)
            dpt_button.click(
                fn=run_dpt_platform_proposal, inputs=[level_primary_reference, dpt_threshold],
                outputs=[terrain_mask_editor, semantic_report],
            )
            with gr.Accordion("Optional SAM 2.1 mask proposals", open=False):
                gr.Markdown("SAM 2.1 proposes unlabeled object regions. DPT ADE is the semantic floor/ground proposal. Always refine collision masks manually.")
                sam2_propose_button = gr.Button("Generate SAM2 region proposals")
                sam2_gallery = gr.Gallery(label="SAM2 region candidates", columns=4, height=280, object_fit="contain")
                sam2_masks_state = gr.State(value=None)
                with gr.Row():
                    sam2_mask_index = gr.Number(value=0, precision=0, label="Mask index")
                    sam2_apply_button = gr.Button("Apply SAM2 candidate")
                sam2_status = gr.Textbox(label="SAM2 status", interactive=False)
                sam2_propose_button.click(
                    fn=run_sam2_mask_proposals, inputs=level_primary_reference,
                    outputs=[sam2_gallery, sam2_masks_state, sam2_status],
                )
                sam2_apply_button.click(
                    fn=apply_sam2_mask, inputs=[level_primary_reference, sam2_masks_state, sam2_mask_index],
                    outputs=terrain_mask_editor,
                )
            hazard_mask_editor = gr.ImageEditor(
                label="Optional hazard mask — paint spikes, acid, lava or damage zones in magenta",
                type="pil", image_mode="RGBA", height=240,
                brush=gr.Brush(default_size=18, colors=["#ff00ff"], default_color="#ff00ff", color_mode="fixed"),
                layers=gr.LayerOptions(allow_additional_layers=False),
            )
            normal_map_mask_editor = gr.ImageEditor(
                label="Selective normal-map mask — paint only rock faces, carved walls, crystals, logs or props that should react with directional relief",
                type="pil", image_mode="RGBA", height=260,
                brush=gr.Brush(default_size=20, colors=["#00ffff"], default_color="#00ffff", color_mode="fixed"),
                layers=gr.LayerOptions(allow_additional_layers=False),
            )
            level_primary_reference.change(
                fn=editor_value_from_image, inputs=level_primary_reference, outputs=normal_map_mask_editor
            )
            level_primary_reference.change(
                fn=editor_value_from_image, inputs=level_primary_reference, outputs=terrain_mask_editor
            )
            level_primary_reference.change(
                fn=editor_value_from_image, inputs=level_primary_reference, outputs=hazard_mask_editor
            )
            with gr.Accordion("AI biome reconstruction and level generation", open=True):
                level_biome_notes = gr.Textbox(
                    label="Biome bible / environment prompt",
                    placeholder="e.g. alien blue bamboo forest, heavy rain, glowing cyan plants, ancient ruins, wet stone, layered parallax...",
                    lines=3,
                )
                with gr.Row():
                    level_generate_art = gr.Checkbox(value=False, label="Generate new environment artwork for every room (Diffusers; downloads model weights)")
                    level_auto_semantics = gr.Checkbox(value=False, label="Automatically propose platforms for every room (DPT ADE20K)")
                with gr.Row():
                    level_art_strength = gr.Slider(0.25, 0.9, value=0.58, step=0.01, label="Reference style / variation strength")
                    level_art_steps = gr.Slider(8, 40, value=20, step=1, label="Environment art steps (T4 preset)")
                    level_art_seed = gr.Number(value=2026, precision=0, label="Biome generation seed")
                gr.Markdown(
                    "AI artwork uses a Stable Diffusion 1.5 img2img checkpoint with CreativeML OpenRAIL-M terms. "
                    "It produces distinct room variations in the shared biome style, not guaranteed pixel-perfect continuation between rooms. "
                    "DPT masks are walkable-surface candidates, not authoritative collision. AI options are off by default to keep the first build fast."
                )
            with gr.Accordion("Dark rooms, torch lighting and selective normal maps", open=True):
                gr.Markdown(
                    "Darkness is configured per room in the room graph (`dark_room: true`). The starter player carries a toggleable torch (T). "
                    "Paint only the surfaces that need directional relief in the selective normal mask; all other pixels use a flat neutral normal. "
                    "For other rooms, use `normal_map_polygons` and `light_occluder_polygons` in the room graph JSON."
                )
                with gr.Row():
                    default_dark_rooms = gr.Checkbox(value=False, label="Default unspecified rooms to dark (room JSON can override)")
                    enable_torch_light = gr.Checkbox(value=True, label="Include equipped flickering player torch (T to toggle)")
                    enable_light_shadows = gr.Checkbox(value=True, label="Generate terrain light occluders / torch shadows")
                with gr.Row():
                    torch_light_radius = gr.Slider(96, 720, value=260, step=8, label="Torch radius (pixels)")
                    torch_light_energy = gr.Slider(0.2, 3.5, value=1.35, step=0.05, label="Torch intensity")
                    torch_flicker = gr.Slider(0.0, 0.35, value=0.10, step=0.01, label="Flame flicker")
                with gr.Row():
                    generate_selective_normals = gr.Checkbox(value=False, label="Generate normals only inside painted / per-room selected regions")
                    normal_map_method = gr.Dropdown(
                        ["Height-gradient (CPU)", "Marigold AI"], value="Height-gradient (CPU)",
                        label="Normal-map generator (CPU is fast; Marigold downloads AI weights)",
                    )
                with gr.Row():
                    normal_steps = gr.Slider(10, 40, value=10, step=2, label="Marigold steps (only for AI mode)")
                    normal_strength = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="Selective normal strength")
            with gr.Row():
                level_autotiles = gr.Checkbox(value=True, label="Generate seamless 47-variant Godot autotiles")
                level_gameplay = gr.Checkbox(value=True, label="Include starter Metroidvania gameplay (movement, dash, jumps, combat, enemies, hazards, checkpoints, pickups, doors)")
            gr.Markdown(
                "**Room graph JSON (optional).** Leave blank to create a connected 8-column snake layout. Set the target room count above; "
                "references are reused round-robin unless `ref_index` is specified. Up to 64 rooms and 256 connections are supported. "
                "Use per-room `environment_prompt`, `terrain_polygons`, `hazard_polygons`, `dark_room`, `ambient_color`, `normal_map_polygons`, `light_occluder_polygons`, `enemies`, `checkpoint`, and `ability_pickups` fields. "
                "See `docs/LEVEL_FORGE.md` for the complete schema."
            )
            level_room_graph = gr.Code(label="Editable room graph JSON", language="json", lines=18, value="")
            build_level = gr.Button("Generate 1–64 room Godot world", variant="primary")
            level_status = gr.Textbox(label="Level Forge status", interactive=False)
            level_preview = gr.Image(label="Room graph overview (green = candidate solid terrain)", type="filepath")
            level_validation = gr.Code(label="Level validation report", language="json", lines=12)
            level_archive = gr.File(label="Download complete Godot project ZIP")
            build_level.click(
                fn=run_level_forge,
                inputs=[
                    level_primary_reference, level_additional_references, level_room_count,
                    terrain_mask_editor, hazard_mask_editor, level_room_graph,
                    level_room_width, level_room_height, level_tile_size, level_biome_notes,
                    level_generate_art, level_art_strength, level_art_steps, level_art_seed,
                    level_auto_semantics, dpt_threshold, level_autotiles, level_gameplay,
                    level_target_engine, default_dark_rooms, normal_map_mask_editor,
                    generate_selective_normals, normal_map_method, normal_steps, normal_strength,
                    enable_torch_light, torch_light_radius, torch_light_energy, torch_flicker,
                    enable_light_shadows,
                ],
                outputs=[level_status, level_preview, level_archive, level_validation],
            )

        with gr.Accordion("AI video model settings", open=False):
            steps = gr.Slider(50, 70, value=50, step=5, label="I2VGen-XL inference steps")

        run = gr.Button("Generate animation, normals and sound", variant="primary", size="lg")
        status = gr.Textbox(label="Generation status", lines=9, interactive=False)
        gr.Markdown("## Animation and asset previews")
        reconstruction_preview = gr.Image(label="AI-reconstructed source asset (before animation)", type="filepath")
        with gr.Row():
            gif = gr.Image(label="Animation preview", type="filepath")
            video = gr.Video(label="MP4 (soundtrack included when generated)")
        with gr.Row():
            color_sheet = gr.Image(label="Color sprite sheet", type="filepath")
            normal_sheet = gr.Image(label="Temporally stabilized normal-map sheet", type="filepath")
        with gr.Row():
            pose_sheet = gr.Image(label="Pose-guide sheet (rig mode)", type="filepath")
            accessory_sheet = gr.Image(label="Weapon / tool attachment sheet", type="filepath")
            hand_foreground_sheet = gr.Image(label="Foreground hand overlay sheet", type="filepath")
            audio_preview = gr.Audio(label="Generated soundtrack", type="filepath")
        mount_layer_gallery = gr.Gallery(label="Mount base, foreground and individual rider layer sheets", columns=3, height=220, object_fit="contain")
        cue_preview = gr.Textbox(label="Detected / supplied sound-event suggestions", lines=7, interactive=False)
        archive = gr.File(label="Download complete sprite export ZIP")

        run.click(
            fn=run_generation,
            inputs=[
                source, subject_type, action, prompt, camera_view, loop_mode, negative,
                remove_bg, create_normals, normal_steps, flip_green, frame_count, columns,
                width, height, fps, steps, seed, background, make_sound, sound_cues,
                sound_steps, sound_cfg, mode, rig_profile, rig_json, custom_pose_json,
                rig_amplitude, secondary_motion, wind_anchor_x, wind_anchor_y, wind_strength,
                wind_direction, wind_gusts, wind_flutter, correct_loop, loop_blend_frames,
                temporal_normals, temporal_strength, auto_sound,
                reconstruct_missing, reconstruction_editor, reconstruction_prompt_box,
                reconstruction_composite, reconstruction_steps, reconstruction_seed,
                prop_image, prop_handling, prop_grip_x, prop_grip_y,
                prop_secondary_grip_x, prop_secondary_grip_y, prop_scale, prop_angle,
                prop_opacity, prop_over_character, prop_remove_background,
                right_hand_mask_editor, left_hand_mask_editor,
                rider_files, mount_seat_layout, mount_rider_action, mount_foreground_editor,
            ],
            outputs=[status, gif, color_sheet, normal_sheet, video, audio_preview, pose_sheet, cue_preview, archive, reconstruction_preview, accessory_sheet, hand_foreground_sheet, mount_layer_gallery],
        )
        gr.Markdown(
            "---\n"
            "**Export package:** individual color PNGs, color sheet, individual normal PNGs, normal sheet, GIF, MP4, "
            "optional pose guides and rig JSON, weapon/tool prop sheet plus separate foreground-hand cutouts, optional mount base/foreground and one sprite sheet per rider, optional AI-reconstructed asset/part layer/mask/report, motion-event report, optional WAV cues and mixed soundtrack, metadata and ZIP. "
            "Normals are estimated 2.5D screen-space normals, not physically exact mesh normals."
        )
    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.queue(max_size=1).launch()
