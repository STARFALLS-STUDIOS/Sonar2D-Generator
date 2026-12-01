"""Soñar2D Generator: 2D animation, rigging, foliage wind, normals and motion audio.

Background removal includes an automatic CPU fallback when an optional AI remover is unavailable.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import base64
import json
import os
import secrets
import uuid

from sonar2d_generator.runtime import configure_model_cache

LOCAL_MODE = os.environ.get("SONAR2D_LOCAL_MODE") == "1"
if LOCAL_MODE:
    configure_model_cache()

import gradio as gr
from PIL import Image

from sonar2d_generator.audio import parse_sound_cues, write_cue_manifest
from sonar2d_generator.attachments import HANDLING_MODES, attach_prop_frames
from sonar2d_generator.layers import extract_masked_overlay
from sonar2d_generator.mounts import MAX_RIDERS, compose_mount_riders, parse_mount_layout
from sonar2d_generator.audio_backend import MODEL_ID as AUDIO_MODEL_ID, generate_soundtrack, unload_audio_pipeline
from sonar2d_generator.export import fit_canvas, make_sprite_sheet, package_sprite_outputs, sample_frames
from sonar2d_generator.looping import LoopCorrectionReport, correct_loop_seam_with_report, seam_error
from sonar2d_generator.motion_analysis import analyze_motion_events, analyze_rig_events
from sonar2d_generator.normals import NORMALS_MODEL_ID, temporal_smooth_normals, unload_normals_pipeline
from sonar2d_generator.optional_processing import estimate_normals_safely, is_low_memory_cpu_runtime
from sonar2d_generator.prompts import ACTIONS, CAMERA_VIEWS, NEGATIVE_PROMPT, SUBJECT_TYPES, build_prompt, is_one_shot_action
from sonar2d_generator.reconstruction import (
    MODEL_ID as RECONSTRUCTION_MODEL_ID, editor_value_from_image, mask_from_editor,
    reconstruct_hidden_parts, unload_reconstruction_pipeline,
)
from sonar2d_generator.rigs import RIG_PROFILES, default_rig, generate_rigged_animation, infer_rig_action, parse_rig_json, is_one_shot_rig_action, fit_rig_coordinates_to_canvas
from sonar2d_generator.skeletal_skinning import generate_layered_rigged_animation
from sonar2d_generator.part_animation import (
    PartBundle, PartLayer, default_part_manifest, fit_part_bundle,
    generate_part_animation, inspect_part_uploads, load_part_bundle, composite_part_frames,
)
from sonar2d_generator.engine_contracts import get_engine_ui_state, validate_engine_inputs
from sonar2d_generator.frame_qa import analyze_animation_frames
from sonar2d_generator.transparency import remove_background, remove_background_with_report
from sonar2d_generator.video_backend import unload_pipeline as unload_legacy_video_pipeline
from sonar2d_generator.wan_backend import (
    MODEL_ID as WAN_VIDEO_MODEL_ID, CONTROL_MODEL_ID as WAN_CONTROL_MODEL_ID,
    generate_video_frames as generate_wan_video_frames, unload_pipeline as unload_wan_video_pipeline,
)
from sonar2d_generator.wan_control_backend import generate_control_video_frames as generate_wan_control_video_frames
from sonar2d_generator.wind import generate_wind_frames
from sonar2d_generator.level_forge import build_level_forge_export
from sonar2d_generator.level_segmentation import propose_image_masks, mask_editor_payload, unload_segmentation_pipeline
from sonar2d_generator.level_semantics import semantic_platform_mask, semantic_mask_editor_payload, unload_semantic_pipeline

ROOT = Path(__file__).resolve().parent
if LOCAL_MODE:
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")).expanduser()
    default_outputs = data_home / "sonar2d-generator" / "outputs"
    OUTPUTS = Path(os.environ.get("SONAR2D_OUTPUT_DIR", default_outputs)).expanduser()
else:
    # Keep the Colab/source-checkout output layout unchanged.
    OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)
GENERATION_MODES = [
    "AI image-to-video",
    "Layered skeletal animation",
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


def _save_manual_part_artifacts(
    bundle: PartBundle, part_frames: list[dict[str, Image.Image]], output_dir: Path,
    *, columns: int, width: int, height: int,
) -> dict[str, Any]:
    """Write every uploaded part and every animated per-part frame to the job."""
    source_dir = output_dir / "character_parts" / "source"
    animated_root = output_dir / "character_parts" / "animated"
    sheets_dir = output_dir / "character_parts" / "sprite_sheets"
    source_dir.mkdir(parents=True, exist_ok=True)
    animated_root.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)
    for part in bundle.parts:
        part.image.save(source_dir / f"{part.name}.png")
    per_part: dict[str, list[Image.Image]] = {part.name: [] for part in bundle.parts}
    for frame_index, frame_parts in enumerate(part_frames):
        frame_dir = animated_root / f"frame_{frame_index:03d}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for part in bundle.parts:
            image = frame_parts[part.name].convert("RGBA")
            image.save(frame_dir / f"{part.name}.png")
            per_part[part.name].append(image)
    sheet_paths = {}
    for part in bundle.parts:
        sheet = make_sprite_sheet(
            per_part[part.name], columns=int(columns), cell_width=int(width), cell_height=int(height)
        )
        path = sheets_dir / f"{part.name}.png"
        sheet.save(path)
        sheet_paths[part.name] = str(path.relative_to(output_dir))
    report = dict(bundle.manifest)
    report.update({
        "output_frame_count": len(part_frames),
        "source_directory": "character_parts/source/",
        "animated_frame_directory": "character_parts/animated/frame_NNN/",
        "part_sprite_sheets": sheet_paths,
        "layer_engine": "user-supplied transparent PNG parts; rigid pivot-based 2D skeletal transformation",
    })
    (output_dir / "character_parts" / "parts_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def _apply_keyframe_anchors(
    frames: list[Image.Image], start: Image.Image, middle: Image.Image | None,
    final: Image.Image | None, *, loop: bool,
) -> list[Image.Image]:
    """Restore user-supplied keyframes exactly after all frame post-processing."""
    if not frames:
        return frames
    anchored = [frame.copy() for frame in frames]
    anchored[0] = start.convert("RGBA").copy()
    if middle is not None and len(anchored) > 2:
        anchored[len(anchored) // 2] = middle.convert("RGBA").copy()
    if final is not None:
        anchored[-1] = final.convert("RGBA").copy()
    # For a loop without an explicit final anchor, the video backend samples
    # the end-conditioned closure frame outside the [0, 1) output interval.
    # Do not copy frame zero into the last visible slot: that creates a pause.
    return anchored


def _gif_preview_bytes(gif_path: str | Path, *, max_bytes: int = 32 * 1024 * 1024) -> bytes:
    """Return original GIF bytes or a resized preview when the source is very large.

    The downloadable GIF is never modified. A browser preview is independently
    downscaled in memory so large frame exports still play in the result panel.
    """
    path = Path(gif_path)
    payload = path.read_bytes()
    if len(payload) <= int(max_bytes):
        return payload
    from io import BytesIO
    from PIL import Image, ImageSequence

    with Image.open(path) as opened:
        durations = []
        frames = []
        for frame in ImageSequence.Iterator(opened):
            durations.append(int(frame.info.get("duration", opened.info.get("duration", 100)) or 100))
            frames.append(frame.convert("RGBA"))
        if not frames:
            raise ValueError("The GIF contains no frames.")
        loop = int(opened.info.get("loop", 0) or 0)
    for max_dimension in (768, 512, 384, 256):
        resized = []
        for frame in frames:
            scale = min(1.0, float(max_dimension) / max(frame.size))
            size = (max(1, int(round(frame.width * scale))), max(1, int(round(frame.height * scale))))
            resized.append(frame.resize(size, Image.Resampling.LANCZOS) if size != frame.size else frame.copy())
        buffer = BytesIO()
        resized[0].save(
            buffer, format="GIF", save_all=True, append_images=resized[1:],
            duration=durations, loop=loop, disposal=2, optimize=True,
        )
        preview = buffer.getvalue()
        if len(preview) <= int(max_bytes):
            return preview
    raise ValueError("A compact browser preview could not be created; use the downloadable original GIF.")


def gif_preview_html(gif_path: str | Path | None) -> str:
    """Return a browser-native animated GIF preview for the Gradio result panel."""
    if not gif_path or not Path(gif_path).is_file():
        return '<div class="s2d-gif-empty">The animated preview will appear here after generation.</div>'
    path = Path(gif_path)
    try:
        encoded = base64.b64encode(_gif_preview_bytes(path)).decode("ascii")
    except Exception as exc:
        return (
            '<div class="s2d-gif-empty">The GIF could not be embedded in this preview '
            f'({type(exc).__name__}). The original remains available from the Download GIF file control.</div>'
        )
    return (
        '<div style="display:flex;align-items:center;justify-content:center;min-height:260px;'
        'padding:12px;background:repeating-conic-gradient(#25252d 0% 25%,#303039 0% 50%) '
        '0 0/24px 24px;border-radius:12px;overflow:hidden">'
        f'<img src="data:image/gif;base64,{encoded}" alt="Generated animated sprite preview" '
        'style="display:block;max-width:100%;max-height:520px;width:auto;height:auto;object-fit:contain;'
        'image-rendering:pixelated" />'
        '</div>'
    )


def resolve_generation_seed(value, label: str = "Seed") -> int:
    """Resolve an optional user seed; blank means a fresh random seed for this run."""
    text = "" if value is None else str(value).strip()
    if not text:
        return secrets.randbelow(2_147_483_648)
    try:
        seed = int(text)
    except (TypeError, ValueError) as exc:
        raise gr.Error(f"{label} must be blank or an integer between 0 and 2147483647.") from exc
    if not 0 <= seed <= 2_147_483_647:
        raise gr.Error(f"{label} must be between 0 and 2147483647.")
    return seed


def run_generation_with_preview(*args, **kwargs):
    """Generation callback that returns the playable GIF markup as a final UI output."""
    result = run_generation(*args, **kwargs)
    return (*result, gif_preview_html(result[1] if len(result) > 1 else None))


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
    seed: int | str | None,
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
    reconstruction_seed: int | str | None = "",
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
    layered_skinning: bool = True,
    middle_image: Image.Image | None = None,
    final_image: Image.Image | None = None,
    part_files=None,
    part_manifest_text: str = "",
    pixel_art_normals: bool = False,
    seamless_normal_maps: bool = False,
    normal_detail_strength: float = 0.42,
    normal_silhouette_strength: float = 0.72,
    pose_control_video_path: str | Path | None = None,
    motion_capture_track_path: str | Path | None = None,
    guidance_scale: float = 5.0,
    progress=gr.Progress(),
):
    seed = resolve_generation_seed(seed, "Seed")
    reconstruction_seed = resolve_generation_seed(reconstruction_seed, "Reconstruction seed")
    manual_part_bundle = None
    if animation_mode == "Layered skeletal animation":
        try:
            validate_engine_inputs(animation_mode, {"part_uploads": part_files})
            manual_part_bundle = load_part_bundle(part_files, rig_profile, part_manifest_text)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        image = manual_part_bundle.rest_composite
        # Hidden Gradio keyframe controls may retain a previous AI-mode value.
        middle_image = None
        final_image = None
    elif image is None:
        raise gr.Error("Upload a start sprite first.")
    if animation_mode == "AI image-to-video":
        try:
            validate_engine_inputs(animation_mode, {"start_sprite": image})
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
    if animation_mode == "Layered skeletal animation" and reconstruct_missing_parts:
        raise gr.Error("Manual layered animation uses the PNG parts you upload; disable automatic hidden-part reconstruction.")
    if width % 8 or height % 8:
        raise gr.Error("Width and height must be multiples of 8.")
    if not (4 <= int(num_frames) <= 32):
        raise gr.Error("Frame count must be between 4 and 32.")
    if not (1 <= int(fps) <= 60):
        raise gr.Error("FPS must be between 1 and 60.")
    if animation_mode not in GENERATION_MODES:
        raise gr.Error("Select a valid animation mode.")
    if prop_image is not None and animation_mode not in ("Pose-guided 2D rig", "Layered skeletal animation"):
        raise gr.Error("Weapon/tool attachment currently requires Pose-guided 2D rig mode. Attach props to mounted riders after exporting their rider layer in this release.")

    animation_duration = int(num_frames) / float(fps)
    safe_action = action.lower().replace("/", "_").replace(" ", "_")
    job_id = f"{safe_action}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    job_dir = OUTPUTS / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source_rgba = image.convert("RGBA")
    source_rgba.save(job_dir / "asset_uploaded.png")
    input_has_transparency = source_rgba.getchannel("A").getextrema()[0] < 255
    optional_warnings: list[str] = []
    background_report = {
        "applied": bool(input_has_transparency),
        "method": "existing-alpha" if input_has_transparency else "not-requested",
        "message": "Existing transparency preserved." if input_has_transparency else "Background removal was not requested.",
    }
    if remove_bg and animation_mode != "Layered skeletal animation" and not input_has_transparency:
        progress(0.02, desc="Automatically isolating the foreground (AI if available, CPU fallback otherwise)")
        source_rgba, background_report_obj = remove_background_with_report(source_rgba)
        background_report = background_report_obj.to_dict()
        if not background_report.get("applied"):
            optional_warnings.append(background_report.get("message", "Background removal could not be applied; original image was retained."))
        (job_dir / "background_removal_report.json").write_text(
            json.dumps(background_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    reconstruction_report = None
    reconstructed_preview_path = None
    try:
        if reconstruct_missing_parts:
            progress(0.04, desc="Reconstructing missing / occluded sprite parts with AI inpainting")
            # Release other diffusion stages before loading the inpainting model on a T4.
            unload_wan_video_pipeline(); unload_legacy_video_pipeline(); unload_normals_pipeline(); unload_audio_pipeline()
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

    source_size_before_canvas_fit = source_rgba.size
    source_rgba = fit_canvas(source_rgba, int(width), int(height))
    if manual_part_bundle is not None:
        manual_part_bundle = fit_part_bundle(manual_part_bundle, int(width), int(height))
        # The uploaded full-canvas layers are the source of truth. Keep the
        # composite and each part on exactly the same letterboxed canvas.
        source_rgba = manual_part_bundle.rest_composite.copy()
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
    layered_skinning_report = None
    manual_part_frames = None
    manual_part_output_manifest = None
    frame_qa_report = None
    prompt = ""
    used_video_model = None
    loop_correction_applied = False
    loop_correction_report = None
    loop_enabled = loop_mode == "Loop"
    used_video_model = None

    try:
        if animation_mode == "AI image-to-video":
            effective_prompt_timing = "One-shot" if is_one_shot_action(action, custom_prompt) else loop_mode
            loop_enabled = effective_prompt_timing == "Loop"
            prompt = build_prompt(action, custom_prompt, subject_type, camera_view, effective_prompt_timing)
            video_input = _prepare_asset(source_rgba, int(width), int(height), input_bg)
            video_input.save(job_dir / "asset_ai_start_keyframe.png")
            middle_anchor = _prepare_asset(fit_canvas(middle_image, int(width), int(height)), int(width), int(height), input_bg) if middle_image is not None else None
            final_anchor = _prepare_asset(fit_canvas(final_image, int(width), int(height)), int(width), int(height), input_bg) if final_image is not None else None
            if middle_anchor is not None:
                middle_anchor.save(job_dir / "asset_ai_middle_keyframe.png")
            if final_anchor is not None:
                final_anchor.save(job_dir / "asset_ai_final_keyframe.png")
            progress(0.06, desc="Generating locally with the open-weight Wan video engine")
            if pose_control_video_path:
                control_source = Path(pose_control_video_path).expanduser()
                if not control_source.is_file():
                    raise FileNotFoundError(f"Pose-control video not found: {control_source}")
                control_archive_path = job_dir / "mocap_pose_control.mp4"
                import shutil
                shutil.copy2(control_source, control_archive_path)
                if motion_capture_track_path:
                    track_source = Path(motion_capture_track_path).expanduser()
                    if track_source.is_file():
                        motion_capture_dir = job_dir / "motion_capture"
                        motion_capture_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(track_source, motion_capture_dir / "motion_capture_track.json")
                if (custom_pose_json or "").strip():
                    motion_capture_dir = job_dir / "motion_capture"
                    motion_capture_dir.mkdir(parents=True, exist_ok=True)
                    (motion_capture_dir / "motion_capture_keyframes.json").write_text(
                        custom_pose_json, encoding="utf-8"
                    )
                generated_frames = generate_wan_control_video_frames(
                    video_input, control_archive_path, prompt, (negative_prompt or NEGATIVE_PROMPT).strip(),
                    width=int(width), height=int(height), num_frames=int(num_frames),
                    num_inference_steps=int(inference_steps), guidance_scale=float(guidance_scale), seed=int(seed),
                )
                used_video_model = WAN_CONTROL_MODEL_ID
            else:
                generated_frames = generate_wan_video_frames(
                    video_input, prompt, (negative_prompt or NEGATIVE_PROMPT).strip(),
                    width=int(width), height=int(height), num_frames=int(num_frames),
                    num_inference_steps=int(inference_steps), guidance_scale=float(guidance_scale), seed=int(seed),
                    middle_image=middle_anchor, last_image=final_anchor, loop=loop_enabled,
                )
                used_video_model = WAN_VIDEO_MODEL_ID
            unload_wan_video_pipeline()
            if remove_bg:
                extracted = []
                for idx, frame in enumerate(generated_frames):
                    extracted.append(remove_background(frame))
                    progress(0.50 + 0.10 * ((idx + 1) / len(generated_frames)), desc=f"Removing background {idx+1}/{len(generated_frames)}")
                generated_frames = extracted
                # Apply the identical matte to keyframe anchors, then restore
                # their exact locations after any later loop correction.
                video_input = remove_background(video_input.convert("RGBA"))
                if middle_anchor is not None:
                    middle_anchor = remove_background(middle_anchor.convert("RGBA"))
                if final_anchor is not None:
                    final_anchor = remove_background(final_anchor.convert("RGBA"))
            else:
                generated_frames = [frame.convert("RGBA") for frame in generated_frames]
                video_input = video_input.convert("RGBA")
                middle_anchor = middle_anchor.convert("RGBA") if middle_anchor is not None else None
                final_anchor = final_anchor.convert("RGBA") if final_anchor is not None else None
        elif animation_mode == "Layered skeletal animation":
            progress(0.06, desc="Validating and assembling artist-supplied transparent PNG parts")
            rig_data = fit_rig_coordinates_to_canvas(
                parse_rig_json(rig_json_text, rig_profile), source_size_before_canvas_fit, (int(width), int(height))
            )
            motion_name = infer_rig_action(action, custom_prompt)
            effective_loop = (loop_mode == "Loop") and not is_one_shot_rig_action(motion_name)
            loop_enabled = effective_loop
            generated_frames, manual_part_frames, poses, layered_skinning_report = generate_part_animation(
                manual_part_bundle, rig_data, motion_name, int(num_frames),
                amplitude=float(rig_amplitude), secondary_motion=float(secondary_motion),
                loop=effective_loop, custom_pose_json=custom_pose_json,
            )
            rig_data["skinning_method"] = "user-supplied rigid part layers with pivot-based skeletal transforms"
            rig_data["layer_manifest"] = "character_parts/parts_manifest.json"
            rig_data["part_layer_count"] = len(manual_part_bundle.parts)
            prompt = f"User-supplied transparent part layers / {rig_data.get('profile')} / {motion_name}"
        elif animation_mode == "Pose-guided 2D rig":
            progress(0.06, desc="Building editable anatomy rig")
            rig_data = fit_rig_coordinates_to_canvas(
                parse_rig_json(rig_json_text, rig_profile), source_size_before_canvas_fit, (int(width), int(height))
            )
            if prop_image is not None and rig_data.get("profile") != "Humanoid":
                raise ValueError("Weapon/tool attachment currently requires a Humanoid rig with wrist joints.")
            motion_name = infer_rig_action(action, custom_prompt)
            effective_loop = (loop_mode == "Loop") and not is_one_shot_rig_action(motion_name)
            loop_enabled = effective_loop
            if layered_skinning:
                progress(0.08, desc="Reconstructing articulated part layers and bone weights")
                generated_frames, pose_guides, poses, layered_skinning_report = generate_layered_rigged_animation(
                    source_rgba, rig_data, motion_name, int(num_frames),
                    amplitude=float(rig_amplitude), secondary_motion=float(secondary_motion),
                    loop=effective_loop, custom_pose_json=custom_pose_json,
                    output_dir=job_dir / "character_layers",
                )
                rig_data["skinning_method"] = "2D inverse-mapped linear blend skinning"
                rig_data["layer_manifest"] = "character_layers/layer_manifest.json"
                rig_data["part_layer_count"] = int(layered_skinning_report.get("part_layer_count", 0))
            else:
                generated_frames, pose_guides, poses = generate_rigged_animation(
                    source_rgba, rig_data, motion_name, int(num_frames), amplitude=float(rig_amplitude),
                    secondary_motion=float(secondary_motion), loop=effective_loop,
                    custom_pose_json=custom_pose_json,
                )
            # The deterministic rig sequence already has a periodic phase for loops.
            prompt = f"Layered 2D skeletal skinning with foot-contact constraints: {rig_data.get('profile')} / {motion_name}" if layered_skinning else f"Legacy whole-sprite 2D deformation: {rig_data.get('profile')} / {motion_name}"
        elif animation_mode == "Grass / foliage wind simulation":
            progress(0.06, desc="Simulating anchored grass and foliage wind")
            loop_enabled = loop_mode == "Loop"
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
            rig_data = fit_rig_coordinates_to_canvas(
                parse_rig_json(rig_json_text, rig_profile), source_size_before_canvas_fit, (int(width), int(height))
            )
            if rig_data.get("profile") == "Humanoid":
                raise ValueError("Choose a non-humanoid mount rig, such as Quadruped, Bird, Fish or Serpent.")
            motion_name = infer_rig_action(action, custom_prompt)
            mount_loop = (loop_mode == "Loop") and not is_one_shot_rig_action(motion_name)
            loop_enabled = mount_loop
            if layered_skinning:
                mount_base_frames, pose_guides, poses, layered_skinning_report = generate_layered_rigged_animation(
                    source_rgba, rig_data, motion_name, int(num_frames),
                    amplitude=float(rig_amplitude), secondary_motion=float(secondary_motion),
                    loop=mount_loop, custom_pose_json=custom_pose_json,
                    output_dir=job_dir / "character_layers" / "mount",
                )
                rig_data["skinning_method"] = "2D inverse-mapped linear blend skinning"
                rig_data["layer_manifest"] = "character_layers/mount/layer_manifest.json"
                rig_data["part_layer_count"] = int(layered_skinning_report.get("part_layer_count", 0))
            else:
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
                if layered_skinning:
                    rider_frames, _, _, rider_layer_report = generate_layered_rigged_animation(
                        rider_source, rider_rig, mount_rider_action, int(num_frames),
                        amplitude=float(rig_amplitude), secondary_motion=float(secondary_motion),
                        loop=mount_loop,
                        output_dir=job_dir / "character_layers" / f"rider_{rider_index + 1:02d}",
                    )
                    rider_layer_report["rider_name"] = Path(rider_path).stem
                else:
                    rider_frames, _, _ = generate_rigged_animation(
                        rider_source, rider_rig, mount_rider_action, int(num_frames),
                        amplitude=float(rig_amplitude), secondary_motion=float(secondary_motion),
                        loop=mount_loop,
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
            if animation_mode not in ("Pose-guided 2D rig", "Layered skeletal animation") or rig_data is None or poses is None:
                raise ValueError("Weapon/tool attachment requires a rigged engine and a Humanoid rig.")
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
        if manual_part_bundle is not None and manual_part_frames is not None:
            if len(manual_part_frames) != len(selected):
                raise RuntimeError("Per-part frame count does not match the assembled animation sequence.")
        animation_duration = len(selected) / float(fps)

        if animation_mode == "AI image-to-video":
            selected = _apply_keyframe_anchors(
                selected, video_input, middle_anchor, final_anchor, loop=loop_enabled
            )

        before = seam_error(selected)
        manual_part_loop_reports = []
        if loop_enabled and correct_loop:
            protected_indices = []
            if animation_mode == "AI image-to-video" and middle_anchor is not None:
                protected_indices.append(len(selected) // 2)
            if animation_mode == "AI image-to-video" and final_anchor is not None:
                protected_indices.append(len(selected) - 1)
            protected = tuple(protected_indices)
            if manual_part_bundle is not None and manual_part_frames is not None:
                # Correct every independent part in the same phase window, then
                # rebuild the composite from those exact exported layers. This
                # keeps per-part PNGs and the combined sheet frame-identical.
                part_names = [part.name for part in manual_part_bundle.parts]
                corrected_sequences = {}
                for part_name in part_names:
                    sequence = [frame_parts[part_name] for frame_parts in manual_part_frames]
                    corrected_sequences[part_name], part_report = correct_loop_seam_with_report(
                        sequence, int(loop_blend_frames),
                    )
                    manual_part_loop_reports.append({"part": part_name, **part_report.to_dict()})
                manual_part_frames = [
                    {name: corrected_sequences[name][index] for name in part_names}
                    for index in range(len(selected))
                ]
                selected = [
                    composite_part_frames(frame_parts, manual_part_bundle.parts, manual_part_bundle.canvas_size)
                    for frame_parts in manual_part_frames
                ]
                after_parts = seam_error(selected)
                applied = any(report["applied"] for report in manual_part_loop_reports)
                loop_correction_applied = bool(applied)
                blend_used = min(max(1, int(loop_blend_frames)), max(1, len(selected) - 1))
                improvement = (before - after_parts) / before if before > 1e-9 else 0.0
                loop_correction_report = LoopCorrectionReport(
                    enabled=True, applied=applied, frame_count=len(selected), blend_frames=blend_used,
                    seam_error_before=before, seam_error_after=after_parts,
                    improvement_fraction=max(0.0, float(improvement)), protected_indices=(),
                    method="per-part premultiplied-alpha eased closure followed by exact re-composition",
                )
            else:
                selected, loop_correction_report = correct_loop_seam_with_report(
                    selected, int(loop_blend_frames), protected_indices=protected,
                )
                loop_correction_applied = bool(loop_correction_report.applied)
            if (animation_mode == "AI image-to-video" and final_anchor is not None
                    and loop_correction_report is not None
                    and loop_correction_report.reason == "final_keyframe_protected_loop_endpoint_may_remain_open"):
                optional_warnings.append(
                    "Loop closure was not allowed to alter your supplied final keyframe. "
                    "The loop seam may remain visible; use a final keyframe matching the start pose or remove the final keyframe."
                )
        # Reapply all supplied anchors after correction as a final invariant. A
        # loop endpoint that conflicts with a supplied final image is reported,
        # never silently rewritten to make the seam look better.
        if animation_mode == "AI image-to-video":
            selected = _apply_keyframe_anchors(
                selected, video_input, middle_anchor, final_anchor, loop=loop_enabled
            )
        after = seam_error(selected)
        if manual_part_bundle is not None and manual_part_frames is not None:
            manual_part_output_manifest = _save_manual_part_artifacts(
                manual_part_bundle, manual_part_frames, job_dir,
                columns=int(columns), width=int(width), height=int(height),
            )

        frame_qa_report = analyze_animation_frames(selected, loop=loop_enabled)
        (job_dir / "frame_quality_report.json").write_text(
            json.dumps(frame_qa_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        for warning in frame_qa_report.get("warnings", []):
            optional_warnings.append(f"Frame QA: {warning}")

        # Normals are generated only after releasing the image-to-video model.
        normal_frames = None
        normal_generation_method = None
        normal_smoothing_applied = False
        if create_normals:
            progress(0.60, desc="Estimating per-frame screen-space normals")
            normal_frames, normal_generation_method, normal_warning = estimate_normals_safely(
                selected, steps=int(normal_steps), flip_green=bool(flip_green),
                pixel_art=bool(pixel_art_normals), seamless=bool(seamless_normal_maps),
                detail_strength=float(normal_detail_strength), silhouette_strength=float(normal_silhouette_strength),
            )
            if normal_warning:
                optional_warnings.append(normal_warning)
            if temporal_normals:
                progress(0.68, desc="Stabilizing normal maps with motion-compensated temporal smoothing")
                try:
                    normal_frames = temporal_smooth_normals(
                        selected, normal_frames, strength=float(temporal_strength), loop=loop_enabled, bidirectional=True,
                    )
                    normal_smoothing_applied = True
                except Exception as exc:
                    optional_warnings.append(
                        f"Temporal normal stabilization was unavailable ({type(exc).__name__}); unsmoothed normal maps were retained."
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
                    selected_poses, rig_data, fps=int(fps), loop=loop_enabled,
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
        sound_generation_warning = None
        if make_sound:
            if not all_cues:
                sound_generation_warning = "No sound cues were detected or supplied; the animation was exported without a soundtrack."
            else:
                low_memory_audio, available_ram = is_low_memory_cpu_runtime(minimum_available_gib=5.0)
                if low_memory_audio:
                    available_text = f"{available_ram:.1f} GiB" if available_ram is not None else "limited RAM"
                    sound_generation_warning = (
                        f"Sound model loading was skipped because only {available_text} RAM is available and no GPU is active. "
                        "The animation was exported and its timed cue list was saved."
                    )
                    sound_manifest = write_cue_manifest(all_cues, job_dir / "audio" / "sound_cues.json")
                else:
                    progress(0.80, desc=f"Generating {len(all_cues)} motion-timed sound effects")
                    try:
                        soundtrack_path, sound_manifest = generate_soundtrack(
                            all_cues, job_dir, animation_duration=animation_duration,
                            inference_steps=int(sound_steps), cfg_scale=float(sound_cfg),
                        )
                    except Exception as exc:
                        # Optional audio models may not be installed or may be too
                        # large for the selected device. Preserve timing suggestions
                        # and finish the sprite export instead of aborting the job.
                        sound_generation_warning = (
                            f"Sound effects were not rendered ({type(exc).__name__}). "
                            "The animation was exported and its timed cue list was saved."
                        )
                        sound_manifest = write_cue_manifest(all_cues, job_dir / "audio" / "sound_cues.json")
                    finally:
                        unload_audio_pipeline()
        if sound_generation_warning:
            optional_warnings.append(sound_generation_warning)

        # Save rig pose positions as JSON for later editing/replay.
        if poses is not None:
            pose_manifest = [
                {joint: [round(float(x), 6), round(float(y), 6)] for joint, (x, y) in pose.items()}
                for pose in poses
            ]
            (job_dir / "pose_sequence.json").write_text(json.dumps(pose_manifest, indent=2), encoding="utf-8")

        progress(0.90, desc="Packing color, normals, pose guides and audio")
        metadata = {
            "application": "Soñar2D Generator", "application_version": "0.24.2",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "animation_mode": animation_mode, "subject_type": subject_type, "action": action,
            "camera_view": camera_view,
            "loop_mode": ("One-shot (preset enforced)" if is_one_shot_action(action, custom_prompt) else loop_mode),
            "prompt": prompt,
            "negative_prompt": (negative_prompt or NEGATIVE_PROMPT).strip() if animation_mode == "AI image-to-video" else None,
            "seed": int(seed) if animation_mode == "AI image-to-video" else None,
            "guidance_scale": float(guidance_scale) if animation_mode == "AI image-to-video" else None,
            "video_model": used_video_model,
            "ai_keyframes": {
                "start": "asset_prepared.png" if animation_mode == "AI image-to-video" else None,
                "middle_supplied": bool(middle_image) if animation_mode == "AI image-to-video" else False,
                "final_supplied": bool(final_image) if animation_mode == "AI image-to-video" else False,
                "middle_frame_index": (len(selected) // 2) if animation_mode == "AI image-to-video" and middle_image is not None else None,
                "final_frame_index": (len(selected) - 1) if animation_mode == "AI image-to-video" and final_image is not None else None,
                "exact_user_keyframes_restored_after_postprocessing": animation_mode == "AI image-to-video",
            },
            "frame_quality_report": "frame_quality_report.json" if frame_qa_report else None,
            "frame_quality_score": frame_qa_report.get("score") if frame_qa_report else None,
            "manual_part_manifest": "character_parts/parts_manifest.json" if manual_part_output_manifest else None,
            "rig_profile": rig_data.get("profile") if rig_data else None,
            "rig_coordinate_space": rig_data.get("coordinate_space") if rig_data else None,
            "rig_canvas_fit_transform": rig_data.get("canvas_fit_transform") if rig_data else None,
            "foot_contact_mode": (
                "fixed-both-feet-idle" if rig_data and rig_data.get("profile") == "Humanoid" and "idle" in motion_name.lower() and not (custom_pose_json or "").strip()
                else "alternating-stance-walk-run" if rig_data and rig_data.get("profile") == "Humanoid" and any(t in motion_name.lower() for t in ("walk", "run", "sprint", "sneak", "strafe")) and not (custom_pose_json or "").strip()
                else "user-authored-custom-poses" if (custom_pose_json or "").strip()
                else "not-applied"
            ),
            "rig_engine": (
                "artist-supplied transparent PNG parts with rigid pivot-based skeletal transforms" if manual_part_output_manifest
                else "2D inverse-mapped linear blend skinning with automatically extracted per-bone cutout layers" if rig_data and layered_skinning
                else "legacy whole-sprite inverse-distance deformation" if rig_data else None
            ),
            "layered_skinning_enabled": bool(rig_data and layered_skinning),
            "layer_manifest": rig_data.get("layer_manifest") if rig_data and layered_skinning else None,
            "layered_skinning_report": layered_skinning_report if (layered_skinning or manual_part_output_manifest) else None,
            "manual_part_report": manual_part_output_manifest,
            "rig_action_is_one_shot": bool(rig_data and is_one_shot_rig_action(motion_name)),
            "weapon_tool_attached": bool(accessory_frames),
            "prop_handling": accessory_metadata,
            "weapon_hand_occlusion": bool(accessory_metadata and any(accessory_metadata.get("foreground_hand_layers", {}).values())),
            "mount_composition": mount_metadata,
            "rig_pose_sequence": "pose_sequence.json" if poses is not None else None,
            "normal_model": NORMALS_MODEL_ID if create_normals and normal_generation_method == "Marigold Normals" else None,
            "normal_generation_method": normal_generation_method,
            "normal_maps_generated": bool(normal_frames),
            "temporal_normal_smoothing": bool(normal_smoothing_applied),
            "temporal_normal_strength": float(temporal_strength) if normal_smoothing_applied else 0,
            "normal_estimation_steps": int(normal_steps) if normal_generation_method == "Marigold Normals" else None,
            "normal_pixel_art_profile": bool(pixel_art_normals),
            "normal_alignment": "one RGBA normal frame per color frame; identical canvas and sheet grid",
            "background_removed": bool(background_report.get("applied")),
            "background_removal": background_report,
            "input_had_alpha_transparency": bool(input_has_transparency),
            "ai_part_reconstruction": bool(reconstruction_report),
            "reconstruction_model": RECONSTRUCTION_MODEL_ID if reconstruction_report else None,
            "reconstruction_report": "reconstruction_report.json" if reconstruction_report else None,
            "reconstructed_asset": "asset_reconstructed.png" if reconstruction_report else None,
            "reconstructed_parts_layer": "reconstructed_parts_layer.png" if reconstruction_report else None,
            "loop_enabled": bool(loop_enabled),
            "loop_correction_applied": loop_correction_applied,
            "loop_correction_report": loop_correction_report.to_dict() if loop_correction_report else None,
            "manual_part_loop_reports": manual_part_loop_reports or None,
            "loop_seam_error_before": before, "loop_seam_error_after": after,
            "video_model": used_video_model,
            "pose_control_video": "mocap_pose_control.mp4" if pose_control_video_path else None,
            "motion_capture_track": "motion_capture/motion_capture_track.json" if pose_control_video_path and motion_capture_track_path else None,
            "motion_capture_keyframes": "motion_capture/motion_capture_keyframes.json" if pose_control_video_path and (custom_pose_json or "").strip() else None,
            "motion_analysis": "motion_analysis.json" if motion_report else None,
            "sound_effects_generated": bool(soundtrack_path), "sound_model": AUDIO_MODEL_ID if soundtrack_path else None,
            "sound_cue_manifest": str(sound_manifest.relative_to(job_dir)) if sound_manifest else None,
            "sound_generation_warning": sound_generation_warning,
            "optional_feature_warnings": optional_warnings,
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
            "AI image-to-video": "local Wan AI video generation",
            "Layered skeletal animation": f"artist-supplied {len(manual_part_bundle.parts) if manual_part_bundle else 0}-part skeletal animation",
            "Pose-guided 2D rig": f"automatic layered skeletal {rig_data.get('profile') if rig_data else 'sprite'} skinning" if layered_skinning else f"legacy {rig_data.get('profile') if rig_data else 'sprite'} deformation",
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
            f"Skeletal part layers: {layered_skinning_report.get('part_layer_count', 0) if layered_skinning_report else 0}\n"
            f"Soundtrack: {soundtrack_path if soundtrack_path else 'not generated'}\n"
            f"Loop seam error: {before:.4f} → {after:.4f}\n"
            f"MP4: {result['mp4']}\nZIP: {result['zip']}"
            + ("\n\nOptional feature notes:\n- " + "\n- ".join(optional_warnings) if optional_warnings else "")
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
        unload_wan_video_pipeline(); unload_legacy_video_pipeline(); unload_normals_pipeline(); unload_audio_pipeline(); unload_reconstruction_pipeline()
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
    art_strategy: str,
    art_strength: float,
    art_steps: int,
    art_seed: int | str | None,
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
    art_seed = resolve_generation_seed(art_seed, "Biome generation seed")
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
            art_strategy=str(art_strategy),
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



def _uploaded_video_path(value, label: str, *, required: bool = False) -> str | None:
    """Normalize Gradio Video uploads to a local file path."""
    if value is None or value == "":
        if required:
            raise gr.Error(f"Upload the {label} video first. Use a pre-recorded video file; live camera capture is not used.")
        return None
    if isinstance(value, dict):
        value = value.get("path") or value.get("name")
    elif hasattr(value, "path"):
        value = value.path
    path = Path(str(value)).expanduser()
    if not path.is_file():
        raise gr.Error(f"The uploaded {label} video is no longer available. Upload it again.")
    return str(path)


def run_motion_capture_upload(
    primary_video,
    secondary_video,
    model_variant: str,
    sample_fps: int,
    max_frames: int,
    min_confidence: float,
    smoothing: float,
    max_gap_frames: int,
    secondary_offset_ms: int,
    export_frames: int,
    root_motion: float,
    rig_json_text: str,
    loop_mode: str = "Loop",
    correct_loop: bool = True,
    loop_blend_frames: int = 4,
    progress=gr.Progress(),
):
    """Process uploaded (pre-recorded) phone video(s) into track/keyframe JSON."""
    primary_path = _uploaded_video_path(primary_video, "primary", required=True)
    secondary_path = _uploaded_video_path(secondary_video, "second-angle")
    try:
        from sonar2d_generator.motion_capture import MotionCaptureConfig, analyze_motion_capture, retarget_track_to_keyframes
        from sonar2d_generator.rigs import default_rig, parse_rig_json

        config = MotionCaptureConfig(
            sample_fps=int(sample_fps), max_frames=int(max_frames), model_variant=str(model_variant),
            min_confidence=float(min_confidence), smoothing=float(smoothing),
            max_gap_frames=int(max_gap_frames), secondary_offset_ms=int(secondary_offset_ms),
        ).validate()
        job_dir = OUTPUTS / "motion_capture" / f"capture_{uuid.uuid4().hex[:10]}"
        job_dir.mkdir(parents=True, exist_ok=True)

        def update(message: str, fraction: float):
            progress(float(fraction), desc=str(message))

        track = analyze_motion_capture(
            primary_path, secondary_video=secondary_path, config=config,
            output_dir=job_dir, progress=update,
        )
        rig_text = str(rig_json_text or "").strip()
        rig = parse_rig_json(rig_text or json.dumps(default_rig("Humanoid")), "Humanoid")
        keyframes = retarget_track_to_keyframes(
            track, rig, frame_count=int(export_frames), min_confidence=config.min_confidence,
            root_motion=float(root_motion),
            loop=str(loop_mode) == "Loop" and bool(correct_loop),
            loop_blend_frames=int(loop_blend_frames),
        )
        key_path = job_dir / "motion_capture_keyframes.json"
        temporary = key_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(keyframes, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(key_path)
        preview_video = track.get("primary_preview")
        preview_still = track.get("primary_preview_still")
        report = (
            f"Tracked {len(track.get('samples', []))} sampled frames from {track.get('view_count', 1)} uploaded video(s).\n"
            f"Fusion: {track.get('fusion_method', 'single-view')}\n"
            f"Second-view joint recoveries: {track.get('secondary_recovered_joint_samples', 0)}\n"
            f"Stability: {json.dumps(track.get('stability', {}), ensure_ascii=False)}\n"
            f"Loop correction: {json.dumps(keyframes.get('loop_correction', {}), ensure_ascii=False)}\n"
            f"Track: {track.get('track_path')}\nKeyframes: {key_path}"
        )
        return (
            report,
            preview_video if preview_video and Path(preview_video).is_file() else None,
            preview_still if preview_still and Path(preview_still).is_file() else None,
            str(track["track_path"]), str(key_path), str(key_path), str(track["track_path"]),
        )
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Motion capture failed: {exc}") from exc


def run_motion_capture_sprite_export(
    character_image_path,
    keyframes_path: str,
    rig_json_text: str,
    frame_count: int,
    fps: int,
    create_normals: bool,
    track_path: str | None = None,
    output_engine: str = "Rig retarget (local)",
    loop_mode: str = "Loop",
    correct_loop: bool = True,
    loop_blend_frames: int = 4,
    ai_prompt: str = "Follow the motion guide and preserve the reference character's design.",
    inference_steps: int = 30,
    seed: int | str | None = "",
    ai_negative_prompt: str = "extra limbs, missing limbs, duplicate joints, identity drift, outfit changes, flicker, warped anatomy, camera movement, additional characters, text, watermark",
    ai_guidance_scale: float = 5.0,
    progress=gr.Progress(),
):
    """Retarget uploaded-video keyframes to an uploaded character PNG."""
    seed = resolve_generation_seed(seed, "AI seed")
    if not character_image_path:
        raise gr.Error("Upload the character PNG that should receive the captured motion.")
    image_path = character_image_path.get("path") if isinstance(character_image_path, dict) else character_image_path
    key_path = keyframes_path.get("path") if isinstance(keyframes_path, dict) else keyframes_path
    if not key_path or not Path(str(key_path)).is_file():
        raise gr.Error("Track the uploaded video first so the Humanoid keyframe JSON is available.")
    if not image_path or not Path(str(image_path)).is_file():
        raise gr.Error("The character image upload is no longer available. Upload it again.")
    try:
        from sonar2d_generator.gtk_app import _run_motion_capture_sprite_job
        result = _run_motion_capture_sprite_job(
            str(image_path), str(key_path), str(rig_json_text or ""),
            int(frame_count), int(fps), bool(create_normals),
            track_path=str(track_path or "") or None,
            output_engine=str(output_engine), loop_mode=str(loop_mode),
            correct_loop=bool(correct_loop), loop_blend_frames=int(loop_blend_frames),
            ai_prompt=str(ai_prompt), ai_negative_prompt=str(ai_negative_prompt),
            inference_steps=int(inference_steps), seed=int(seed), guidance_scale=float(ai_guidance_scale),
            progress=progress,
        )
        return result[0], result[1], result[4], result[2], result[3], result[8]
    except Exception as exc:
        raise gr.Error(f"Motion-to-sprite export failed: {exc}") from exc

def run_motion_capture_sprite_export_with_preview(*args, **kwargs):
    result = run_motion_capture_sprite_export(*args, **kwargs)
    return (*result, gif_preview_html(result[1] if len(result) > 1 else None))


def _animation_mode_visibility(engine: str):
    """Update every engine-specific control group from the shared UI contract."""
    state = get_engine_ui_state(str(engine))
    visible = state["visible"]
    mode = state["engine"]
    is_ai = mode == "AI image-to-video"
    return (
        gr.update(visible=visible.get("start_sprite", False)),
        gr.update(visible=visible.get("middle_keyframe", False) or visible.get("final_keyframe", False)),
        gr.update(visible=visible.get("part_uploads", False)),
        gr.update(visible=visible.get("anatomy", False) or visible.get("rig_editor", False)),
        gr.update(visible=is_ai),  # camera / negative prompt / AI input background
        gr.update(visible=visible.get("background_removal", False)),
        gr.update(visible=visible.get("reconstruction", False)),
        gr.update(visible=visible.get("prop_settings", False)),
        gr.update(visible=visible.get("mount_settings", False)),
        gr.update(visible=visible.get("foliage_settings", False)),
        gr.update(visible=is_ai),  # AI-only loop seam correction
        gr.update(visible=visible.get("audio_settings", False)),
        gr.update(visible=visible.get("ai_settings", False)),
        gr.update(visible=mode in ("Pose-guided 2D rig", "Mount / multi-rider composition")),
        gr.update(visible=visible.get("subject_type", False)),
        gr.update(visible=visible.get("action", False)),
        gr.update(visible=visible.get("prompt", False)),
    )


def _part_manifest_text(profile: str) -> str:
    return default_part_manifest(str(profile))


def validate_part_uploads_ui(files, profile: str, manifest_text: str):
    status, preview = inspect_part_uploads(files, str(profile), str(manifest_text or ""))
    return status, preview


def build_ui() -> gr.Blocks:
    blocks_kwargs = {"title": "Soñar2D Generator v0.24.2"}
    if LOCAL_MODE:
        from local_dashboard import LOCAL_CSS
        # Gradio 5 accepts CSS on Blocks; Gradio 6 moved it to launch().
        try:
            major_version = int(str(gr.__version__).split(".", 1)[0])
        except Exception:
            major_version = 5
        if major_version < 6:
            blocks_kwargs["css"] = LOCAL_CSS
    with gr.Blocks(**blocks_kwargs) as demo:
        if LOCAL_MODE:
            from local_dashboard import build_local_dashboard_panel
            build_local_dashboard_panel()
        gr.HTML(
            """<div id="s2d-local-shell"><div id="s2d-local-header">
              <div id="s2d-local-icon">S</div>
              <div><div id="s2d-local-title">Soñar2D Generator</div>
              <div id="s2d-local-subtitle">STARFALLS STUDIOS · 2D asset generation workspace</div></div>
              <div id="s2d-local-pill">PUBLIC ALPHA</div>
            </div><div id="s2d-local-links" style="margin-top:12px">
              <a href="#animation-studio">Animation Studio</a>
              <a href="#motion-capture">Motion Capture</a>
              <a href="#level-forge">Level Forge</a>
            </div></div>"""
        )
        gr.Markdown(
            "# Animation Studio\n"
            "### Choose an animation engine, configure motion, and export game-ready assets.",
            elem_id="animation-studio",
        )
        gr.Markdown(
            "AI image-to-video uses a local Wan model and optional middle/final keyframes. Layered animation uses supplied transparent body-part PNGs. Pose-guided, foliage, mount, Motion Capture, and Level Forge workflows remain available as specialized tools. AI inference requires a supported accelerator and never silently falls back to CPU. No paid API or generation quota is used.\n\n"
            "**Licensing:** software code is GPLv3; original non-code creative assets are CC BY-SA 4.0. Downloaded checkpoints retain their separate upstream terms."
            , elem_classes=["s2d-card"]
        )
        with gr.Row():
            with gr.Column(scale=1):
                source = gr.Image(label="Start sprite / source artwork", type="pil", image_mode="RGBA", height=330)
                mode = gr.Dropdown(GENERATION_MODES, value="AI image-to-video", label="Animation engine")
                with gr.Group() as ai_keyframes_group:
                    gr.Markdown("**Optional AI keyframes** — keep the subject, scale and camera framing consistent with the start sprite.")
                    with gr.Row():
                        middle_keyframe = gr.Image(label="Optional middle keyframe", type="pil", image_mode="RGBA", height=190)
                        final_keyframe = gr.Image(label="Optional final keyframe", type="pil", image_mode="RGBA", height=190)
                with gr.Group(visible=False) as manual_parts_group:
                    gr.Markdown(
                        "### Layered animation — transparent body-part PNGs\n"
                        "Upload every moving body part. Each PNG must be RGBA, use the same full-canvas width/height, "
                        "and preserve the original pixel registration (do not crop individual layers). Names must match the manifest. "
                        "Split every joint that bends, and let neighboring pieces overlap slightly to avoid gaps."
                    )
                    part_files = gr.File(
                        label="Body-part PNGs or one ZIP containing the PNGs", file_count="multiple",
                        file_types=[".png", ".zip"], type="filepath",
                    )
                    with gr.Accordion("Advanced · custom part-to-bone mapping", open=False):
                        part_manifest = gr.Code(
                            label="Part manifest — filenames, bones, pivots and draw order",
                            language="json", lines=18, value=default_part_manifest("Humanoid"),
                        )
                        gr.Markdown("Standard anatomy templates supply the default mapping. Edit this JSON only when the supplied body-part names, bones, pivots, or draw order need customization.")
                    with gr.Row():
                        validate_parts_button = gr.Button("Validate uploads and preview assembly")
                        part_status = gr.Textbox(label="Part validation", interactive=False, lines=2)
                    part_preview = gr.Image(label="Rest-pose assembly preview", type="pil", height=260)
                with gr.Group() as subject_group:
                    subject_type = gr.Dropdown(list(SUBJECT_TYPES), value="Humanoid", label="Asset category")
                with gr.Group() as action_group:
                    action = gr.Dropdown(list(ACTIONS), value="Run / fast locomotion", label="Animation preset (62 named actions + Custom)")
                with gr.Group() as prompt_group:
                    gr.Markdown("Turn transitions, dodges, vaults, rolls, combat and interaction presets are one-shots. For true front/back view changes use AI image-to-video; the pose rig uses a 2.5D turn cue. The hand-assisted vault reaches to an implied obstacle; it is not a collision simulation.")
                    prompt = gr.Textbox(
                        label="Custom animation instructions / motion description",
                        placeholder="A six-legged insect scuttles sideways... / grass blades bend in gusts...",
                        lines=3,
                    )
                loop_mode = gr.Dropdown(["Loop", "One-shot"], value="Loop", label="Timing", info="Loop repeats the exported sequence; One-shot preserves a single playback pass.")
                with gr.Group() as ai_controls_group:
                    with gr.Row():
                        camera_view = gr.Dropdown(list(CAMERA_VIEWS), value="Keep input view", label="Camera view (AI mode)")
                        background = gr.Dropdown(["Neutral gray", "White", "Magenta"], value="Neutral gray", label="AI video background color")
                    negative = gr.Textbox(label="Negative prompt (AI mode)", value=NEGATIVE_PROMPT, lines=2)
                with gr.Group() as source_processing_group:
                    remove_bg = gr.Checkbox(value=True, label="Remove source background before animation (not used by uploaded-part mode)")
            with gr.Column(scale=1):
                gr.Markdown("### Output settings")
                with gr.Row():
                    width = gr.Dropdown([384, 448, 512, 576], value=512, label="Frame width")
                    height = gr.Dropdown([512, 576, 640, 704, 768], value=768, label="Frame height")
                with gr.Row():
                    frame_count = gr.Slider(4, 32, value=16, step=1, label="Frames", info="Number of animation frames exported to the sprite sheet.")
                    columns = gr.Slider(2, 8, value=4, step=1, label="Sprite-sheet columns")
                with gr.Row():
                    fps = gr.Slider(4, 24, value=8, step=1, label="FPS", info="Playback speed of the exported animation.")
                    seed = gr.Textbox(value="", label="Seed (AI mode)", placeholder="Blank = random; enter an integer for a reproducible run")
                gr.Markdown("### Automatic resource handling")
                gr.Markdown("Normal maps are generated frame-by-frame at the source pixel dimensions and alpha, then refined with perceptual material gradients, silhouette bevels and temporal alignment. Pixel-art grids are auto-detected; you can force the pixel profile. Seamless texture mode uses wrapped edge derivatives. The CPU path remains available for normal maps when a learned model cannot run.")
                gr.Markdown("### Normal maps")
                create_normals = gr.Checkbox(value=True, label="Generate per-frame normal maps")
                normal_steps = gr.Slider(10, 50, value=10, step=5, label="Marigold steps", info="AI normal-map refinement passes. Used only when the Marigold normal generator is selected.")
                flip_green = gr.Checkbox(value=False, label="Flip green channel (DirectX convention)")
                pixel_art_normals = gr.Checkbox(value=False, label="Force pixel-art profile (automatic pixel-art detection is also enabled)")
                seamless_normal_maps = gr.Checkbox(value=False, label="Seamless texture mode (wrap normal gradients at all four edges)")
                with gr.Row():
                    normal_detail_strength = gr.Slider(0.0, 1.5, value=0.42, step=0.02, label="Material detail strength")
                    normal_silhouette_strength = gr.Slider(0.0, 1.5, value=0.72, step=0.02, label="Silhouette bevel strength")
                temporal_normals = gr.Checkbox(value=True, label="Temporal normal consistency (optical-flow reprojection)")
                temporal_strength = gr.Slider(0, .85, value=.35, step=.05, label="Temporal smoothing strength")

        with gr.Accordion("AI hidden-part reconstruction (new)", open=False, visible=True) as reconstruction_group:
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
                reconstruction_steps = gr.Slider(10, 40, value=25, step=5, label="Inpainting steps (T4 preset)", info="Diffusion refinement passes used to reconstruct the masked region.")
                reconstruction_seed = gr.Textbox(value="", label="Reconstruction seed", placeholder="Blank = random; enter an integer for a reproducible run")
            gr.Markdown(
                "**Mask tips:** mark the entire intended silhouette of the missing limb/appendage, including the empty space it should occupy. "
                "For a limb hidden behind the torso, let the mask extend behind the torso edge; choose Behind original and use a transparent PNG. "
                "For surface repair on an opaque image, choose Replace masked region."
            )

        with gr.Accordion("Rig settings · automatic or artist-supplied layers", open=True, visible=False) as rig_settings_group:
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
            with gr.Group(visible=False) as automatic_skinning_group:
                layered_skinning = gr.Checkbox(
                    value=True,
                    label="Automatic layer extraction + skeletal skinning",
                    info="For the one-image Pose-guided / Mount modes. Manual Layered mode uses only your uploaded part PNGs.",
                )

        rig_profile.change(
            fn=_part_manifest_text, inputs=rig_profile, outputs=part_manifest,
        )
        validate_parts_button.click(
            fn=validate_part_uploads_ui, inputs=[part_files, rig_profile, part_manifest],
            outputs=[part_status, part_preview],
        )

        with gr.Accordion("Weapon, tool and handheld prop attachment", open=False, visible=False) as props_group:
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
                prop_remove_background = gr.Checkbox(value=True, label="Remove prop background if opaque (automatic)")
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

        with gr.Accordion("Mount / multi-rider composition", open=False, visible=False) as mount_group:
            gr.Markdown(
                "Select **Mount / multi-rider composition** in Animation engine. Upload the mount image in the main image input, "
                "then upload one to four separate rider character images here. The mount and each rider animate on their own skeleton; "
                "seat anchors align each rider's pelvis to a normalized point on the mount. Edit the seat JSON for your creature's saddle layout. "
                "A painted mount foreground layer can cover rider legs or saddle straps after the riders are composited."
            )
            rider_files = gr.File(
                label="Rider character images (1–4 separate PNG/JPG files)",
                file_count="multiple", file_types=["image"],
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

        with gr.Accordion("Grass and foliage wind simulation", open=False, visible=False) as foliage_group:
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

        with gr.Accordion("Automatic loop correction", open=False, visible=True) as loop_correction_group:
            correct_loop = gr.Checkbox(value=True, label="Correct AI-video loop seam")
            loop_blend_frames = gr.Slider(1, 8, value=4, step=1, label="Tail-to-start blend frames")
            gr.Markdown("The AI-video path crossfades the end toward the first frame and verifies endpoint error. Procedural rig/wind cycles are generated periodically and normally do not need this dissolve.")

        with gr.Accordion("Motion-aware synchronized sound effects", open=False, visible=True) as sound_group:
            make_sound = gr.Checkbox(value=False, label="Generate sound effects when resources permit (timed cues are saved if skipped)")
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

        with gr.Accordion("Level Forge — AI-assisted Metroidvania world builder (up to 64 rooms)", open=False, elem_id="level-forge"):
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
                file_count="multiple", file_types=["image"],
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
                    level_generate_art = gr.Checkbox(value=True, label="AI-extend every connected room (downloads/caches model weights)")
                    level_auto_semantics = gr.Checkbox(value=True, label="Automatically propose terrain / platforms (DPT ADE20K)")
                with gr.Row():
                    level_art_strategy = gr.Dropdown(
                        ["Connected AI room extension", "Independent AI variations"],
                        value="Connected AI room extension", label="Room artwork strategy",
                    )
                    level_art_strength = gr.Slider(0.25, 0.9, value=0.86, step=0.01, label="Reference influence · lower values preserve more layout")
                    level_art_steps = gr.Slider(8, 40, value=20, step=1, label="Environment art steps (T4 preset)")
                    level_art_seed = gr.Textbox(value="", label="Biome generation seed", placeholder="Blank = random; enter an integer for a reproducible world")
                gr.Markdown(
                    "Connected AI room extension starts from your reference as a biome/style anchor, then grows neighboring rooms from the actual previous room using a masked inpainting canvas. "
                    "It creates new connected spaces instead of repeating the reference; inspect each passage and collision opening before shipping. "
                    "Weights are downloaded once and cached locally; no paid API or generation credits are used. DPT masks are editable terrain candidates, not authoritative collision. "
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
                "**Room graph JSON (optional).** Leave blank to create a curated, connected metroidvania layout with varied room themes, platforms, checkpoints, enemies, hazards and ability pickups. "
                "Your images are biome/style references; connected AI outpainting extends each room from its neighbor instead of requiring a separate room image. "
                "Up to 64 rooms and 256 connections are supported. "
                "Use per-room `environment_prompt`, `terrain_polygons`, `hazard_polygons`, `dark_room`, `ambient_color`, `normal_map_polygons`, `light_occluder_polygons`, `enemies`, `checkpoint`, and `ability_pickups` fields. "
                "See `docs/LEVEL_FORGE.md` for the complete schema."
            )
            level_room_graph = gr.Code(label="Editable room graph JSON", language="json", lines=18, value="")
            build_level = gr.Button("Generate 1–64 room Godot world", variant="primary")
            level_status = gr.Textbox(label="Level Forge status", interactive=False)
            level_preview = gr.Image(label="Room graph overview (green = candidate solid terrain)")
            level_validation = gr.Code(label="Level validation report", language="json", lines=12)
            level_archive = gr.File(label="Download complete Godot project ZIP")
            build_level.click(
                fn=run_level_forge,
                inputs=[
                    level_primary_reference, level_additional_references, level_room_count,
                    terrain_mask_editor, hazard_mask_editor, level_room_graph,
                    level_room_width, level_room_height, level_tile_size, level_biome_notes,
                    level_generate_art, level_art_strategy, level_art_strength, level_art_steps, level_art_seed,
                    level_auto_semantics, dpt_threshold, level_autotiles, level_gameplay,
                    level_target_engine, default_dark_rooms, normal_map_mask_editor,
                    generate_selective_normals, normal_map_method, normal_steps, normal_strength,
                    enable_torch_light, torch_light_radius, torch_light_energy, torch_flicker,
                    enable_light_shadows,
                ],
                outputs=[level_status, level_preview, level_archive, level_validation],
            )

        with gr.Accordion("Motion Capture — import pre-recorded phone video(s)", open=False, elem_id="motion-capture"):
            gr.Markdown(
                "Upload an already-recorded phone clip. **No webcam, live camera, or recording permission is used.** "
                "Upload one primary angle, or add a second synchronized recording to help recover joints hidden in the primary view. "
                "This same upload workflow is available in Google Colab and the local Gradio browser interface; the native GTK app has its own file pickers."
            )
            with gr.Row():
                mocap_primary_video = gr.Video(label="Primary pre-recorded video (required)", sources=["upload"])
                mocap_secondary_video = gr.Video(label="Second synchronized angle (optional)", sources=["upload"])
            with gr.Row():
                mocap_model_variant = gr.Dropdown(["Lite", "Full", "Heavy"], value="Full", label="Pose model")
                mocap_sample_fps = gr.Slider(1, 30, value=12, step=1, label="Sampling FPS")
                mocap_max_frames = gr.Slider(4, 1800, value=360, step=4, label="Maximum sampled frames")
            with gr.Row():
                mocap_min_confidence = gr.Slider(0.05, 0.95, value=0.35, step=0.05, label="Minimum landmark confidence")
                mocap_smoothing = gr.Slider(0, 0.95, value=0.35, step=0.05, label="Temporal smoothing")
                mocap_gap_frames = gr.Slider(0, 30, value=5, step=1, label="Short-gap interpolation (frames)")
            with gr.Row():
                mocap_sync_offset = gr.Slider(-60000, 60000, value=0, step=10, label="Second-video sync offset (ms)")
                mocap_export_frames = gr.Slider(4, 32, value=32, step=1, label="Retarget keyframe count")
                mocap_root_motion = gr.Slider(0, 1, value=0.25, step=0.05, label="Root travel amount")
            with gr.Row():
                mocap_loop_mode = gr.Dropdown(["Loop", "One-shot"], value="Loop", label="Captured motion output")
                mocap_correct_loop = gr.Checkbox(value=True, label="Correct loop closure")
                mocap_loop_blend = gr.Slider(1, 12, value=4, step=1, label="Loop blend window (frames)")
            mocap_rig_json = gr.Code(label="Editable Humanoid rig JSON (optional; blank uses default rig)", language="json", lines=10, value="")
            mocap_track_button = gr.Button("Track uploaded video(s)", variant="primary")
            mocap_track_status = gr.Textbox(label="Motion-capture report", lines=7, interactive=False)
            with gr.Row():
                mocap_preview_video = gr.Video(label="Pose-tracking preview")
                mocap_preview_still = gr.Image(label="Fallback pose preview still")
            with gr.Row():
                mocap_track_file = gr.File(label="Download raw motion track JSON")
                mocap_keyframes_file = gr.File(label="Download editable Humanoid keyframes JSON")
            mocap_keyframes_state = gr.State(value=None)
            mocap_track_state = gr.State(value=None)
            mocap_track_button.click(
                fn=run_motion_capture_upload,
                inputs=[
                    mocap_primary_video, mocap_secondary_video, mocap_model_variant,
                    mocap_sample_fps, mocap_max_frames, mocap_min_confidence,
                    mocap_smoothing, mocap_gap_frames, mocap_sync_offset,
                    mocap_export_frames, mocap_root_motion, mocap_rig_json,
                    mocap_loop_mode, mocap_correct_loop, mocap_loop_blend,
                ],
                outputs=[
                    mocap_track_status, mocap_preview_video, mocap_preview_still,
                    mocap_track_file, mocap_keyframes_file, mocap_keyframes_state, mocap_track_state,
                ],
            )
            gr.Markdown("### Retarget the captured motion to your character")
            mocap_character_image = gr.Image(label="Character PNG (Humanoid rig)", image_mode="RGBA")
            with gr.Row():
                mocap_output_engine = gr.Dropdown(
                    ["Rig retarget (local)", "AI pose-guided (Wan Control)"],
                    value="Rig retarget (local)", label="Motion-to-sprite engine",
                )
                mocap_output_loop = gr.Dropdown(["Loop", "One-shot"], value="Loop", label="Output timing")
            with gr.Row():
                mocap_sprite_frames = gr.Slider(4, 32, value=32, step=1, label="Sprite frame count")
                mocap_sprite_fps = gr.Slider(1, 30, value=12, step=1, label="Sprite animation FPS")
                mocap_create_normals = gr.Checkbox(value=False, label="Generate normal maps (optional; extra model cost)")
            with gr.Group(visible=False) as mocap_ai_settings_group:
                mocap_ai_prompt = gr.Textbox(
                    label="AI pose-guided prompt",
                    value="Follow the supplied motion-control skeleton closely. Preserve the reference character's identity, outfit, proportions, colors and silhouette. Keep camera framing fixed and avoid adding props or extra characters.",
                    lines=3,
                )
                mocap_ai_negative_prompt = gr.Textbox(
                    label="AI negative prompt",
                    value="extra limbs, missing limbs, duplicate joints, identity drift, outfit changes, flicker, warped anatomy, camera movement, additional characters, text, watermark",
                    lines=2,
                )
                with gr.Row():
                    mocap_ai_steps = gr.Slider(10, 50, value=30, step=5, label="Wan Control inference steps", info="Motion-conditioned model refinement passes. This controls generation work, not the number of sprite frames.")
                    mocap_ai_guidance = gr.Slider(1, 10, value=5.0, step=0.5, label="Wan Control guidance", info="How strongly the model follows the motion-control signal versus its learned prior.")
                    mocap_ai_seed = gr.Textbox(value="", label="AI seed", placeholder="Blank = random; enter an integer for a reproducible run")
            mocap_output_engine.change(
                fn=lambda value: gr.update(visible=value == "AI pose-guided (Wan Control)"),
                inputs=[mocap_output_engine], outputs=[mocap_ai_settings_group],
            )
            mocap_export_button = gr.Button("Generate sprite animation from captured motion", variant="primary")
            mocap_export_status = gr.Textbox(label="Sprite export status", lines=8, interactive=False)
            with gr.Row():
                mocap_export_gif = gr.Image(label="Retargeted animation GIF")
                mocap_export_video = gr.Video(label="Retargeted animation MP4")
            with gr.Row():
                mocap_export_color = gr.Image(label="Retargeted color sprite sheet")
                mocap_export_normal = gr.Image(label="Retargeted normal-map sheet")
            mocap_export_archive = gr.File(label="Download motion-capture sprite package ZIP")
            gr.Markdown("### Captured animation playback and sprite sheet")
            mocap_export_player = gr.HTML(value='<div style="min-height:220px;display:grid;place-items:center">Retarget a motion track to preview the generated GIF.</div>', label="Motion-capture GIF playback")
            mocap_export_button.click(
                fn=run_motion_capture_sprite_export_with_preview,
                inputs=[
                    mocap_character_image, mocap_keyframes_state, mocap_rig_json,
                    mocap_sprite_frames, mocap_sprite_fps, mocap_create_normals, mocap_track_state,
                    mocap_output_engine, mocap_output_loop, mocap_correct_loop, mocap_loop_blend,
                    mocap_ai_prompt, mocap_ai_steps, mocap_ai_seed, mocap_ai_negative_prompt, mocap_ai_guidance,
                ],
                outputs=[mocap_export_status, mocap_export_gif, mocap_export_video, mocap_export_color, mocap_export_normal, mocap_export_archive, mocap_export_player],
            )

        with gr.Accordion("AI video model settings", open=False, visible=True) as ai_video_settings_group:
            steps = gr.Slider(20, 50, value=30, step=5, label="Wan2.1-Fun inference steps", info="Model refinement passes. Higher values can improve detail but increase generation time; this is not the output frame count.")

        mode.change(
            fn=_animation_mode_visibility,
            inputs=mode,
            outputs=[
                source, ai_keyframes_group, manual_parts_group, rig_settings_group,
                ai_controls_group, source_processing_group, reconstruction_group,
                props_group, mount_group, foliage_group, loop_correction_group,
                sound_group, ai_video_settings_group, automatic_skinning_group,
                subject_group, action_group, prompt_group,
            ],
        )

        run = gr.Button("Generate animation, normals and sound", variant="primary", size="lg")
        status = gr.Textbox(label="Generation status", lines=9, interactive=False)
        gr.Markdown("## Exported assets")
        reconstruction_preview = gr.Image(label="AI-reconstructed source asset (before animation)")
        with gr.Row():
            video = gr.Video(label="MP4 (soundtrack included when generated)")
            normal_sheet = gr.Image(label="Normal-map sprite sheet")
        with gr.Row():
            pose_sheet = gr.Image(label="Pose-guide sheet (rig mode)")
            accessory_sheet = gr.Image(label="Weapon / tool attachment sheet")
            hand_foreground_sheet = gr.Image(label="Foreground hand overlay sheet")
        audio_preview = gr.Audio(label="Generated soundtrack")
        mount_layer_gallery = gr.Gallery(label="Mount base, foreground and individual rider layer sheets", columns=3, height=220, object_fit="contain")
        cue_preview = gr.Textbox(label="Detected / supplied sound-event suggestions", lines=7, interactive=False)
        archive = gr.File(label="Download complete sprite export ZIP")
        gr.Markdown("## Animation playback and sprite sheet")
        gr.Markdown("The GIF below starts playing automatically after generation. The adjacent sprite sheet is the exact frame sequence used for export.")
        with gr.Row(equal_height=True):
            gif_player = gr.HTML(value='<div style="min-height:260px;display:grid;place-items:center">Generate an animation to preview it here.</div>', label="Animated GIF playback")
            color_sheet = gr.Image(label="Color sprite sheet", height=420, interactive=False)
        gif_file = gr.File(label="Download generated GIF")

        run.click(
            fn=run_generation_with_preview,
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
                layered_skinning, middle_keyframe, final_keyframe, part_files, part_manifest, pixel_art_normals, seamless_normal_maps,
                normal_detail_strength, normal_silhouette_strength,
            ],
            outputs=[status, gif_file, color_sheet, normal_sheet, video, audio_preview, pose_sheet, cue_preview, archive, reconstruction_preview, accessory_sheet, hand_foreground_sheet, mount_layer_gallery, gif_player],
        )
        gr.Markdown(
            "---\n"
            "**Export package:** individual color PNGs, color sheet, individual normal PNGs, normal sheet, GIF, MP4, "
            "optional pose guides and rig JSON, weapon/tool prop sheet plus separate foreground-hand cutouts, optional mount base/foreground and one sprite sheet per rider, optional AI-reconstructed asset/part layer/mask/report, motion-event report, optional WAV cues and mixed soundtrack, metadata and ZIP. "
            "Normals are estimated 2.5D screen-space normals, not physically exact mesh normals."
        )
    return demo


# The native GTK app imports this module only for its generation functions.
# Avoid constructing the Gradio UI in that process; Colab and browser workflows
# retain the normal Gradio UI unless the explicit skip flag is set.
demo = None if os.environ.get("SONAR2D_SKIP_GRADIO_UI") == "1" else build_ui()

if __name__ == "__main__":
    if demo is None:
        demo = build_ui()
    demo.queue(max_size=1).launch(share=False)
