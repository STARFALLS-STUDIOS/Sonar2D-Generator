"""Native GTK4/libadwaita desktop application for Soñar2D Generator.

The UI is built from GTK widgets and calls the existing Python generation functions
in-process. It does not embed or launch the Gradio web application.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable

from .prompts import ACTIONS, CAMERA_VIEWS, NEGATIVE_PROMPT, SUBJECT_TYPES
from .rigs import RIG_PROFILES, default_rig, parse_rig_json
from .part_animation import default_part_manifest, inspect_part_uploads, load_part_bundle
from .gtk_engine_bridge import apply_engine_visibility
from .rig_autofit import auto_rig_from_image, fit_template_to_image
from .gtk_rig_editor import GTKRigEditor, GTKSeatEditor
from .attachments import HANDLING_MODES
from .mounts import default_mount_seat_layout
from .gtk_mask_editor import GTKMaskEditor
from .runtime import (
    clear_model_cache,
    get_cache_root,
    get_cache_summary,
    get_compute_mode,
    get_available_compute_modes,
    get_system_info,
    list_cached_models,
    set_runtime_preferences,
)

APP_ID = "com.starfallsstudios.Sonar2DGenerator"
APP_NAME = "Soñar2D Generator"
APP_VERSION = "0.24.2"

MOUNT_RIDER_ACTIONS = [
    "Mounted idle / seat", "Mounted riding / bounce", "Mounted gallop / brace",
    "Mounted melee attack", "Mounted ranged attack", "Mounted steer / turn",
]

GENERATION_MODES = [
    "AI image-to-video",
    "Layered skeletal animation",
    "Pose-guided 2D rig",
    "Grass / foliage wind simulation",
    "Mount / multi-rider composition",
]
LEVEL_ENGINES = [
    "Godot 3.x (3.5/3.6)",
    "Godot 4.x (4.0–4.2)",
    "Godot 4.x (4.3+)",
]

OVERVIEW_METRIC_COLUMNS = 2


def overview_metric_grid_position(index: int, columns: int = OVERVIEW_METRIC_COLUMNS) -> tuple[int, int]:
    """Return a bounded, row-major position for the Overview metric cards."""
    if index < 0:
        raise ValueError("Metric index must not be negative.")
    if columns < 1:
        raise ValueError("Metric grid must have at least one column.")
    return index % columns, index // columns


def build_motion_capture_config(options: dict[str, Any]):
    """Build a validated motion-capture configuration from native GTK values."""
    from .motion_capture import MotionCaptureConfig

    return MotionCaptureConfig(
        sample_fps=int(options.get("sample_fps", 12)),
        max_frames=int(options.get("max_frames", 360)),
        model_variant=str(options.get("model_variant", "Full")),
        max_side=int(options.get("max_side", 960)),
        min_confidence=float(options.get("min_confidence", 0.35)),
        smoothing=float(options.get("smoothing", 0.35)),
        max_gap_frames=int(options.get("max_gap_frames", 5)),
        secondary_offset_ms=int(options.get("secondary_offset_ms", 0)),
    ).validate()


def _run_motion_capture_job(primary_path: str, secondary_path: str | None, options: dict[str, Any], progress):
    from app import OUTPUTS
    from .motion_capture import analyze_motion_capture, retarget_track_to_keyframes
    from .rigs import parse_rig_json

    job_dir = OUTPUTS / "motion_capture" / f"capture_{uuid.uuid4().hex[:10]}"
    job_dir.mkdir(parents=True, exist_ok=True)
    config = build_motion_capture_config(options)
    track = analyze_motion_capture(
        primary_path, secondary_video=secondary_path, config=config,
        output_dir=job_dir, progress=progress,
    )
    rig = parse_rig_json(str(options.get("rig_json", "")), "Humanoid")
    keyframes = retarget_track_to_keyframes(
        track, rig, frame_count=int(options.get("export_frames", 32)),
        min_confidence=config.min_confidence,
        root_motion=float(options.get("root_motion", 0.25)),
        loop=(str(options.get("loop_mode", "Loop")) == "Loop" and bool(options.get("correct_loop", True))),
        loop_blend_frames=int(options.get("loop_blend_frames", 4)),
    )
    key_path = job_dir / "motion_capture_keyframes.json"
    temporary = key_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(keyframes, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(key_path)
    return track, str(key_path), str(job_dir)


def _run_motion_capture_sprite_job(
    image_path: str,
    keyframes_path: str,
    rig_json: str,
    frame_count: int,
    fps: int,
    create_normals: bool,
    progress,
    *,
    track_path: str | None = None,
    output_engine: str = "Rig retarget (local)",
    loop_mode: str = "Loop",
    correct_loop: bool = True,
    loop_blend_frames: int = 4,
    ai_prompt: str = "Follow the supplied human motion guide. Preserve the reference character's identity, outfit, proportions, colors and silhouette.",
    inference_steps: int = 30,
    seed: int = 2026,
    ai_negative_prompt: str = "extra limbs, missing limbs, duplicate joints, identity drift, outfit changes, flicker, warped anatomy, camera movement, additional characters, text, watermark",
    guidance_scale: float = 5.0,
):
    """Export a mocap retarget through either the local rig or Wan Control engine."""
    from PIL import Image
    from app import run_generation, OUTPUTS
    from .rigs import parse_rig_json

    with Image.open(image_path) as opened:
        image = opened.convert("RGBA")
    rig = parse_rig_json(str(rig_json or ""), "Humanoid")
    loop_enabled = str(loop_mode) == "Loop"
    keyframe_source = Path(keyframes_path).expanduser()
    if not keyframe_source.is_file():
        raise FileNotFoundError("Motion-capture keyframe JSON is missing. Track the reference video again.")

    # Regenerate keyframes from the raw track when available so changing loop
    # settings or editing the target rig does not leave stale retarget curves.
    if track_path and Path(track_path).expanduser().is_file():
        from .motion_capture import retarget_track_to_keyframes
        track_data = json.loads(Path(track_path).expanduser().read_text(encoding="utf-8"))
        keyframe_data = retarget_track_to_keyframes(
            track_data, rig, frame_count=int(frame_count), min_confidence=0.35,
            root_motion=0.25, loop=loop_enabled, loop_blend_frames=int(loop_blend_frames),
        )
    else:
        keyframe_data = json.loads(keyframe_source.read_text(encoding="utf-8"))
        keyframe_data["frame_count"] = int(frame_count)

    export_dir = OUTPUTS / "motion_capture_exports" / f"mocap_{uuid.uuid4().hex[:10]}"
    export_dir.mkdir(parents=True, exist_ok=True)
    target_keyframes = export_dir / "motion_capture_keyframes_export.json"
    target_keyframes.write_text(json.dumps(keyframe_data, indent=2, ensure_ascii=False), encoding="utf-8")

    engine = str(output_engine)
    if engine not in ("Rig retarget (local)", "AI pose-guided (Wan Control)"):
        raise ValueError("Choose either Rig retarget (local) or AI pose-guided (Wan Control).")
    mode = "AI image-to-video" if engine == "AI pose-guided (Wan Control)" else "Pose-guided 2D rig"
    options = {
        "subject_type": "Humanoid",
        "action": "Custom",
        "animation_mode": mode,
        "rig_profile": "Humanoid",
        "loop_mode": "Loop" if loop_enabled else "One-shot",
        "frame_count": int(frame_count),
        "columns": 8,
        "fps": int(fps),
        "prompt": str(ai_prompt),
        "negative_prompt": str(ai_negative_prompt),
        "guidance_scale": float(guidance_scale),
        "create_normals": bool(create_normals),
        "temporal_normals": True,
        "make_sound": False,
        "remove_bg": False,
        "correct_loop": bool(correct_loop),
        "loop_blend_frames": int(loop_blend_frames),
        "inference_steps": int(inference_steps),
        "seed": int(seed),
    }
    kwargs = build_sprite_generation_kwargs(image, options, progress)
    kwargs["rig_json_text"] = json.dumps(rig, ensure_ascii=False)
    kwargs["custom_pose_json"] = json.dumps(keyframe_data, ensure_ascii=False)
    if mode == "AI image-to-video":
        from .mocap_control import write_pose_control_video
        control_path = write_pose_control_video(
            rig, keyframe_data, export_dir / "mocap_pose_control.mp4",
            width=512, height=768, frame_count=49, fps=16, loop=loop_enabled,
        )
        kwargs["pose_control_video_path"] = str(control_path)
    if track_path:
        kwargs["motion_capture_track_path"] = str(track_path)
    result = run_generation(**kwargs)
    return result


def build_sprite_generation_kwargs(
    image: Any,
    options: dict[str, Any],
    progress: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Build the complete, validated argument map for the shared sprite pipeline.

    Kept separate from GTK so the mapping can be tested without a display server.
    """
    mode = str(options.get("animation_mode", GENERATION_MODES[0]))
    if image is None and mode != "Layered skeletal animation":
        raise ValueError("Choose a start sprite before generating this animation mode.")
    if mode == "Layered skeletal animation":
        part_files = options.get("part_files") or []
        if not part_files:
            raise ValueError("Upload every required transparent body-part PNG (or one ZIP of PNGs).")
    subject_type = str(options.get("subject_type", "Humanoid"))
    if subject_type not in SUBJECT_TYPES:
        raise ValueError(f"Unknown asset category: {subject_type}")
    action = str(options.get("action", "Idle / subtle motion"))
    if action not in ACTIONS:
        raise ValueError(f"Unknown animation preset: {action}")
    if mode not in GENERATION_MODES:
        raise ValueError(f"Unknown animation engine: {mode}")

    rig_profile = str(options.get("rig_profile") or {
        "Humanoid": "Humanoid",
        "Non-humanoid creature": "Quadruped",
        "Plant / grass / foliage": "Plant / grass",
        "Prop / object": "Hinged prop",
        "Particle / visual effect": "Hinged prop",
    }[subject_type])
    if rig_profile not in RIG_PROFILES:
        raise ValueError(f"Unknown rig profile: {rig_profile}")

    frame_count = int(options.get("frame_count", 16))
    columns = int(options.get("columns", 4))
    fps = int(options.get("fps", 8))
    if not 4 <= frame_count <= 32:
        raise ValueError("Frame count must be between 4 and 32.")
    if not 2 <= columns <= 8:
        raise ValueError("Sprite-sheet columns must be between 2 and 8.")
    if not 1 <= fps <= 60:
        raise ValueError("FPS must be between 1 and 60.")

    make_sound = bool(options.get("make_sound", False))
    kwargs: dict[str, Any] = {
        "image": image,
        "subject_type": subject_type,
        "action": action,
        "custom_prompt": str(options.get("prompt", "")),
        "camera_view": str(options.get("camera_view", "Keep input view")),
        "loop_mode": str(options.get("loop_mode", "Loop")),
        "negative_prompt": str(options.get("negative_prompt", NEGATIVE_PROMPT)),
        "remove_bg": bool(options.get("remove_bg", False)),
        "create_normals": bool(options.get("create_normals", False)),
        "normal_steps": 10,
        "flip_green": bool(options.get("flip_green", False)),
        "num_frames": frame_count,
        "columns": columns,
        "width": 512,
        "height": 768,
        "fps": fps,
        "inference_steps": int(options.get("inference_steps", 30)),
        "seed": int(options.get("seed", 2026)),
        "guidance_scale": float(options.get("guidance_scale", 5.0)),
        "input_bg": "Neutral gray",
        "make_sound": make_sound,
        "sound_cues_text": "",
        "sound_steps": 30,
        "sound_cfg": 4.0,
        "animation_mode": mode,
        "rig_profile": rig_profile,
        "rig_json_text": str(options.get("rig_json", "")),
        "custom_pose_json": "",
        "rig_amplitude": 1.0,
        "secondary_motion": 0.65,
        "wind_anchor_x": 0.5,
        "wind_anchor_y": 0.94,
        "wind_strength": 0.055,
        "wind_direction": 1.0,
        "wind_gusts": 1.0,
        "wind_flutter": 0.25,
        "correct_loop": bool(options.get("correct_loop", True)),
        "loop_blend_frames": int(options.get("loop_blend_frames", 4)),
        "temporal_normals": bool(options.get("temporal_normals", True)),
        "temporal_strength": 0.35,
        "auto_sound_cues": make_sound,
        "reconstruct_missing_parts": bool(options.get("reconstruct_missing_parts", False)),
        "reconstruction_editor_value": options.get("reconstruction_mask"),
        "reconstruction_prompt": str(options.get("reconstruction_prompt", "")),
        "reconstruction_composite_mode": str(options.get("reconstruction_composite_mode", "Behind original (transparent sprite)")),
        "reconstruction_steps": int(options.get("reconstruction_steps", 25)),
        "reconstruction_seed": int(options.get("reconstruction_seed", 4321)),
        "prop_handling": str(options.get("prop_handling", HANDLING_MODES[0])),
        "prop_grip_x": float(options.get("prop_grip_x", .12)),
        "prop_grip_y": float(options.get("prop_grip_y", .50)),
        "prop_secondary_grip_x": float(options.get("prop_secondary_grip_x", .38)),
        "prop_secondary_grip_y": float(options.get("prop_secondary_grip_y", .50)),
        "prop_scale": float(options.get("prop_scale", 1.0)),
        "prop_angle": float(options.get("prop_angle", 0.0)),
        "prop_opacity": float(options.get("prop_opacity", 1.0)),
        "prop_over_character": bool(options.get("prop_over_character", True)),
        "prop_remove_background": bool(options.get("prop_remove_background", True)),
        "right_hand_mask_editor": options.get("right_hand_mask"),
        "left_hand_mask_editor": options.get("left_hand_mask"),
        "mount_rider_files": list(options.get("mount_rider_files") or []),
        "mount_seat_layout_json": str(options.get("mount_seat_layout_json", "")),
        "mount_rider_action": str(options.get("mount_rider_action", "Mounted riding / bounce")),
        "mount_foreground_editor": options.get("mount_foreground_mask"),
        "layered_skinning": bool(options.get("layered_skinning", True)),
        "middle_image": options.get("middle_image"),
        "final_image": options.get("final_image"),
        "part_files": list(options.get("part_files") or []),
        "part_manifest_text": str(options.get("part_manifest_text", "")),
        "pixel_art_normals": bool(options.get("pixel_art_normals", False)),
        "seamless_normal_maps": bool(options.get("seamless_normal_maps", False)),
        "normal_detail_strength": float(options.get("normal_detail_strength", 0.42)),
        "normal_silhouette_strength": float(options.get("normal_silhouette_strength", 0.72)),
    }
    if options.get("prop_image") is not None:
        kwargs["prop_image"] = options["prop_image"]
    if progress is not None:
        kwargs["progress"] = progress
    return kwargs


def build_level_forge_kwargs(
    primary_reference: Any,
    additional_references: list[str] | None,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Build the complete Level Forge call arguments for the native UI."""
    if primary_reference is None:
        raise ValueError("Choose a primary biome or room reference image first.")
    room_count = int(options.get("room_count", 8))
    if not 1 <= room_count <= 64:
        raise ValueError("Room count must be between 1 and 64.")
    engine = str(options.get("target_engine", LEVEL_ENGINES[-1]))
    if engine not in LEVEL_ENGINES:
        raise ValueError(f"Unsupported Godot export target: {engine}")
    references = [str(path) for path in (additional_references or []) if path]
    if len(references) > 63:
        raise ValueError("A maximum of 63 additional references is supported (64 total).")
    return {
        "primary_reference": primary_reference,
        "additional_reference_files": references,
        "target_room_count": room_count,
        "terrain_mask_editor": options.get("terrain_mask"),
        "hazard_mask_editor": options.get("hazard_mask"),
        "room_graph_json": "",
        "room_width": 960,
        "room_height": 540,
        "tile_size": 32,
        "biome_notes": str(options.get("biome_notes", "")),
        "generate_environment_art": bool(options.get("generate_environment_art", True)),
        "art_strategy": str(options.get("art_strategy", "Connected AI room extension")),
        "art_strength": 0.86,
        "art_steps": 20,
        "art_seed": int(options.get("seed", 2026)),
        "auto_semantic_platforms": bool(options.get("auto_semantic_platforms", True)),
        "semantic_confidence": 0.24,
        "build_autotiles": bool(options.get("build_autotiles", True)),
        "include_gameplay_logic": bool(options.get("include_gameplay_logic", True)),
        "target_engine": engine,
        "default_dark_rooms": bool(options.get("default_dark_rooms", False)),
        "normal_map_mask_editor": options.get("normal_map_mask"),
        "generate_selective_normals": bool(options.get("generate_selective_normals", False)),
        "normal_map_method": "Height-gradient (CPU)",
        "normal_steps": 10,
        "normal_strength": 1.0,
        "enable_torch_light": bool(options.get("enable_torch_light", True)),
        "torch_light_radius": 260.0,
        "torch_light_energy": 1.35,
        "torch_flicker": 0.10,
        "enable_light_shadows": True,
    }


def _run_sprite_job(image_path: str | None, options: dict[str, Any], progress: Callable[..., None]):
    from PIL import Image
    from app import run_generation

    image = None
    if image_path:
        with Image.open(image_path) as opened:
            image = opened.convert("RGBA")
    kwargs = build_sprite_generation_kwargs(image, options, progress)
    keyframe_options = (("middle_image_path", "middle_image"), ("final_image_path", "final_image")) if options.get("animation_mode") == "AI image-to-video" else ()
    for option_name, argument_name in keyframe_options:
        key_path = options.get(option_name)
        if key_path:
            with Image.open(key_path) as key_file:
                kwargs[argument_name] = key_file.convert("RGBA")
    prop_path = options.get("prop_image_path")
    if prop_path:
        with Image.open(prop_path) as prop_file:
            kwargs["prop_image"] = prop_file.convert("RGBA")
    return run_generation(**kwargs)


def _run_level_job(primary_path: str, additional_paths: list[str], options: dict[str, Any]):
    from PIL import Image
    from app import run_level_forge

    with Image.open(primary_path) as opened:
        primary = opened.convert("RGBA")
    kwargs = build_level_forge_kwargs(primary, additional_paths, options)
    return run_level_forge(**kwargs)


def _unload_loaded_models() -> None:
    unloaders = (
        ("sonar2d_generator.wan_backend", "unload_pipeline"),
        ("sonar2d_generator.video_backend", "unload_pipeline"),
        ("sonar2d_generator.reconstruction", "unload_reconstruction_pipeline"),
        ("sonar2d_generator.normals", "unload_normals_pipeline"),
        ("sonar2d_generator.level_art", "unload_level_art_pipeline"),
        ("sonar2d_generator.level_segmentation", "unload_segmentation_pipeline"),
        ("sonar2d_generator.level_semantics", "unload_semantic_pipeline"),
        ("sonar2d_generator.audio_backend", "unload_audio_pipeline"),
    )
    for module_name, function_name in unloaders:
        try:
            module = __import__(module_name, fromlist=[function_name])
            getattr(module, function_name)()
        except Exception:
            continue


def _load_gtk():
    """Load GTK lazily so CLI tooling and tests work without a desktop session."""
    try:
        # Register PyGObject's cairo foreign-struct converter before GTK DrawingArea
        # callbacks receive their cairo.Context argument.
        import cairo  # noqa: F401
        import gi
        gi.require_version("Gtk", "4.0")
        gi.require_version("Adw", "1")
        from gi.repository import Adw, Gio, GLib, Gdk, Gtk, Pango
        return Adw, Gio, GLib, Gdk, Gtk, Pango
    except Exception as exc:  # pragma: no cover - depends on desktop packages
        raise RuntimeError(
            "The native desktop app requires GTK 4, libadwaita, PyGObject and pycairo. On Ubuntu, install "
            "them with: sudo apt install python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1. "
            "Then create your virtual environment with --system-site-packages and reinstall the "
            "Python requirements. See docs/GTK_DESKTOP.md."
        ) from exc


def main() -> int:
    Adw, Gio, GLib, Gdk, Gtk, Pango = _load_gtk()

    class NativeWindow(Adw.ApplicationWindow):
        def __init__(self, application):
            super().__init__(application=application)
            self.set_title(APP_NAME)
            self.set_default_size(1360, 900)
            self.set_size_request(980, 680)
            self.busy = False
            self.source_image_path: str | None = None
            self.ai_middle_keyframe_path: str | None = None
            self.ai_final_keyframe_path: str | None = None
            self.manual_part_paths: list[str] = []
            self.primary_reference_path: str | None = None
            self.additional_reference_paths: list[str] = []
            self.prop_image_path: str | None = None
            self.mount_rider_paths: list[str] = []
            self.mocap_primary_path: str | None = None
            self.mocap_secondary_path: str | None = None
            self.mocap_sprite_path: str | None = None
            self.mocap_track: dict[str, Any] | None = None
            self.mocap_keyframes_path: str | None = None
            self.last_output_path: str | None = None
            self._dialogs = []
            self._gif_preview_states: dict[str, dict[str, Any]] = {}

            self._install_css()
            self._build_window()
            self.refresh_overview()
            self.refresh_models()

        def _install_css(self):
            css = b"""
            window { background: @window_bg_color; }
            .s2d-sidebar { background: @sidebar_bg_color; border-right: 1px solid alpha(@borders, .7); }
            .s2d-brand { font-size: 19px; font-weight: 800; }
            .s2d-sidebar-brand { padding: 18px 16px 14px; }
            .s2d-brand-mark { min-width: 36px; min-height: 36px; border-radius: 12px; background: alpha(@accent_bg_color, .18); }
            .s2d-brand-mark image { color: @accent_color; }
            .s2d-brand-name { font-size: 15px; font-weight: 750; }
            .s2d-muted { color: @dim_label_color; }
            .s2d-page-title { font-size: 27px; font-weight: 800; }
            .s2d-card { background: @card_bg_color; border: 1px solid alpha(@borders, .7); border-radius: 15px; padding: 16px; }
            .s2d-card-title { font-size: 16px; font-weight: 700; }
            .s2d-stat { font-size: 22px; font-weight: 800; }
            .s2d-primary { min-height: 42px; }
            .s2d-status { color: @dim_label_color; font-size: 12px; }
            .s2d-section { font-size: 18px; font-weight: 700; margin-top: 6px; }
            .s2d-nav row { border-radius: 9px; margin: 2px 8px; }
            .s2d-nav row:selected { background: alpha(@accent_bg_color, .75); }
            textview, entry { border-radius: 8px; }
            """
            provider = Gtk.CssProvider()
            provider.load_from_data(css)
            display = Gdk.Display.get_default()
            if display:
                Gtk.StyleContext.add_provider_for_display(
                    display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
                )

        def _build_window(self):
            root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            header = Gtk.HeaderBar()
            title = Gtk.Label(label=APP_NAME)
            title.add_css_class("s2d-brand")
            header.set_title_widget(title)
            about_button = Gtk.Button.new_from_icon_name("help-about-symbolic")
            about_button.set_tooltip_text("About Soñar2D Generator")
            about_button.connect("clicked", self._show_about)
            header.pack_end(about_button)
            root.append(header)

            body = Gtk.Paned.new(Gtk.Orientation.HORIZONTAL)
            body.set_vexpand(True)
            body.set_wide_handle(True)
            body.set_position(238)

            side = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            side.add_css_class("s2d-sidebar")
            side.set_size_request(220, -1)

            # Keep the sidebar's brand area, but identify the product rather than
            # displaying the studio/company name or an unnecessary tagline.
            brand = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            brand.add_css_class("s2d-sidebar-brand")
            brand.set_valign(Gtk.Align.CENTER)
            brand_mark = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            brand_mark.add_css_class("s2d-brand-mark")
            brand_mark.set_halign(Gtk.Align.CENTER)
            brand_mark.set_valign(Gtk.Align.CENTER)
            brand_icon = Gtk.Image.new_from_icon_name("applications-graphics-symbolic")
            brand_icon.set_pixel_size(25)
            brand_mark.append(brand_icon)
            brand.append(brand_mark)
            brand_name = Gtk.Label(label=APP_NAME, xalign=0)
            brand_name.add_css_class("s2d-brand-name")
            brand_name.set_hexpand(True)
            brand.append(brand_name)
            side.append(brand)
            side.append(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL))

            self.stack = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE, transition_duration=150)
            self.stack.set_vexpand(True)
            self.stack.set_hexpand(True)
            self.nav = Gtk.ListBox()
            self._nav_rows = {}
            self.nav.add_css_class("s2d-nav")
            self.nav.set_selection_mode(Gtk.SelectionMode.SINGLE)
            self.nav.connect("row-selected", self._on_nav_selected)
            nav_scroll = Gtk.ScrolledWindow()
            nav_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            nav_scroll.set_child(self.nav)
            nav_scroll.set_vexpand(True)
            side.append(nav_scroll)

            self._add_page("overview", "Overview", "view-dashboard-symbolic", self._overview_page())
            self._add_page("animation", "Animation Studio", "applications-graphics-symbolic", self._animation_page())
            self._add_page("mocap", "Motion Capture", "camera-video-symbolic", self._motion_capture_page())
            self._add_page("level", "Level Forge", "map-symbolic", self._level_page())
            self._add_page("models", "Model Cache", "folder-symbolic", self._models_page())
            self._add_page("settings", "Settings", "preferences-system-symbolic", self._settings_page())
            self._add_page("about", "About", "help-about-symbolic", self._about_page())
            # Explicitly select and show Overview after all pages exist. This avoids
            # a blank initial stack on GTK builds that do not auto-select a child.
            self.nav.select_row(self._nav_rows["overview"])
            self.stack.set_visible_child_name("overview")

            body.set_start_child(side)
            content_scroll = Gtk.ScrolledWindow()
            content_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            content_scroll.set_child(self.stack)
            body.set_end_child(content_scroll)
            root.append(body)

            footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            footer.set_margin_start(14)
            footer.set_margin_end(14)
            footer.set_margin_top(6)
            footer.set_margin_bottom(8)
            self.global_status = Gtk.Label(label="Ready", xalign=0)
            self.global_status.add_css_class("s2d-status")
            self.global_status.set_hexpand(True)
            self.global_progress = Gtk.ProgressBar()
            self.global_progress.set_size_request(190, -1)
            self.global_progress.set_visible(False)
            footer.append(self.global_status)
            footer.append(self.global_progress)
            root.append(footer)
            self.set_content(root)
            self.nav.select_row(self.nav.get_row_at_index(0))

        def _add_page(self, name, title, icon_name, page):
            row = Gtk.ListBoxRow()
            row.set_name(name)
            line = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=11)
            line.set_margin_top(10)
            line.set_margin_bottom(10)
            line.set_margin_start(12)
            line.set_margin_end(12)
            line.append(Gtk.Image.new_from_icon_name(icon_name))
            line.append(Gtk.Label(label=title, xalign=0))
            row.set_child(line)
            row.set_name(name)
            self.nav.append(row)
            self._nav_rows[name] = row
            self.stack.add_named(page, name)

        def _on_nav_selected(self, _listbox, row):
            if row is not None:
                self.stack.set_visible_child_name(row.get_name())

        def _page(self, title: str, subtitle: str | None = None):
            outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=18)
            outer.set_margin_top(28)
            outer.set_margin_bottom(30)
            outer.set_margin_start(32)
            outer.set_margin_end(32)
            outer.set_hexpand(True)
            heading = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5)
            label = Gtk.Label(label=title, xalign=0)
            label.add_css_class("s2d-page-title")
            heading.append(label)
            if subtitle:
                desc = Gtk.Label(label=subtitle, xalign=0, wrap=True)
                desc.add_css_class("s2d-muted")
                heading.append(desc)
            outer.append(heading)
            return outer

        def _card(self, title: str | None = None):
            frame = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
            frame.add_css_class("s2d-card")
            if title:
                heading = Gtk.Label(label=title, xalign=0)
                heading.add_css_class("s2d-card-title")
                frame.append(heading)
            return frame

        FIELD_HELP = {
            "Wan inference steps": "Model refinement passes. Higher values can improve detail but increase processing time; this is not the number of output frames.",
            "Generation seed": "Blank generates a fresh random seed for this run. Enter an integer to reproduce a run later.",
            "Animation engine": "Select the workflow that matches the available source artwork: AI keyframe video, supplied body-part layers, automatic rigging, foliage, or mounted riders.",
            "Animation preset": "A named motion preset supplies a deterministic pose/motion recipe. Custom exposes a free-form motion description.",
            "Timing": "Loop repeats the animation. One-shot exports a single playback pass.",
            "Frames": "Number of animation frames exported to the sprite sheet.",
            "Sheet columns": "Number of columns used when packing the exported frames into the sprite sheet.",
            "FPS": "Playback speed of the exported animation in frames per second.",
            "Material detail strength": "Controls the strength of fine material-derived relief in generated normal maps.",
            "Silhouette bevel strength": "Controls the relief added around the character silhouette boundary.",
            "Reconstruction prompt": "Describe the missing visual content, including anatomy, materials, colors, and style.",
            "Inference steps": "Diffusion refinement passes used by hidden-part reconstruction.",
            "Seed": "Blank generates a fresh random reconstruction seed. Enter an integer for reproducible reconstruction.",
            "Attachment style": "Determines which character hand or hands receive the prop and how grip points are interpreted.",
            "Primary grip X": "Normalized horizontal position of the primary prop grip point.",
            "Primary grip Y": "Normalized vertical position of the primary prop grip point.",
            "Secondary grip X": "Normalized horizontal position of the secondary grip point for two-handed props.",
            "Secondary grip Y": "Normalized vertical position of the secondary grip point for two-handed props.",
            "Scale": "Multiplier applied to the prop before it is attached to the animated hand.",
            "Angle offset": "Additional rotation applied to the prop around its grip point.",
            "Opacity": "Transparency applied to the attached prop.",
            "Pose model": "Pose-estimation model size. Larger models can improve landmark quality but require more processing.",
            "Sampling FPS": "Rate at which source video frames are sampled for pose tracking.",
            "Maximum sampled frames": "Upper limit on frames analyzed from the uploaded video.",
            "Minimum landmark confidence": "Landmarks below this confidence are treated as unreliable.",
            "Temporal smoothing": "Reduces frame-to-frame pose jitter while preserving intentional movement.",
            "Short-gap interpolation (frames)": "Fills short missing landmark runs instead of dropping those frames.",
            "Second-view sync offset (ms)": "Time offset applied to the optional second camera angle before fusion.",
            "Sprite export frames": "Number of keyframes generated when retargeting captured motion to the sprite.",
            "Sprite export FPS": "Playback speed of the exported retargeted animation.",
            "Root travel amount": "Amount of tracked body translation retained in the sprite animation.",
            "Motion timing": "Loop or one-shot timing for the retargeted motion.",
            "Loop correction window": "Number of frames blended around the loop seam.",
            "Sprite animation engine": "Choose deterministic rig retargeting or AI pose-guided generation.",
            "Wan Control steps": "Motion-conditioned model refinement passes; this is not the sprite frame count.",
            "Wan Control guidance": "How strongly the AI follows the motion-control signal.",
            "AI seed": "Blank generates a fresh random seed. Enter an integer for reproducible AI retargeting.",
            "Room count (max 64)": "Number of connected rooms to generate in the Godot project.",
            "Godot export target": "Select the Godot project format and engine version targeted by the generated project.",
            "Biome seed": "Blank generates a fresh random world seed. Enter an integer for reproducible room artwork and layout variation.",
            "Inference device": "Select the compute backend used for local model inference and image processing.",
            "Model cache root": "Persistent directory used for downloaded model weights and cached runtime assets.",
        }

        def _info_button(self, help_text: str):
            button = Gtk.Button(label="ⓘ")
            button.add_css_class("flat")
            button.set_tooltip_text("More information")
            button.set_valign(Gtk.Align.CENTER)
            popover = Gtk.Popover()
            popover.set_child(Gtk.Label(label=help_text, wrap=True, max_width_chars=58, margin_top=12, margin_bottom=12, margin_start=14, margin_end=14))
            popover.set_parent(button)
            button.connect("clicked", lambda *_: popover.popup())
            return button

        def _field(self, label: str, widget, hint: str | None = None):
            wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5)
            heading = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            name = Gtk.Label(label=label, xalign=0)
            name.add_css_class("s2d-muted")
            name.set_hexpand(True)
            heading.append(name)
            help_text = FIELD_HELP.get(label)
            if help_text:
                heading.append(self._info_button(help_text))
            wrap.append(heading)
            wrap.append(widget)
            if hint:
                note = Gtk.Label(label=hint, xalign=0, wrap=True)
                note.add_css_class("s2d-status")
                wrap.append(note)
            return wrap

        def _dropdown(self, choices, selected=None):
            widget = Gtk.DropDown.new_from_strings(list(choices))
            if selected in choices:
                widget.set_selected(list(choices).index(selected))
            return widget

        def _dropdown_value(self, widget):
            item = widget.get_selected_item()
            return item.get_string() if item else ""

        def _spin(self, lower, upper, value, step=1):
            widget = Gtk.SpinButton.new_with_range(lower, upper, step)
            widget.set_value(value)
            widget.set_numeric(True)
            return widget

        def _seed_entry(self, placeholder="Blank = random; enter an integer for a reproducible run"):
            widget = Gtk.Entry()
            widget.set_placeholder_text(placeholder)
            widget.set_hexpand(True)
            return widget

        @staticmethod
        def _seed_value(widget) -> int:
            text = widget.get_text().strip()
            if not text:
                return secrets.randbelow(2_147_483_648)
            try:
                value = int(text)
            except ValueError as exc:
                raise ValueError("Seed must be blank or an integer between 0 and 2147483647.") from exc
            if not 0 <= value <= 2_147_483_647:
                raise ValueError("Seed must be between 0 and 2147483647.")
            return value

        def _text_view(self, placeholder="", height=90):
            view = Gtk.TextView()
            view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
            view.set_size_request(-1, height)
            view.get_buffer().set_text(placeholder)
            return view

        def _text(self, view):
            buf = view.get_buffer()
            return buf.get_text(buf.get_start_iter(), buf.get_end_iter(), True)

        def _choose_file(self, title: str, callback, multiple=False, folder=False):
            action = Gtk.FileChooserAction.SELECT_FOLDER if folder else Gtk.FileChooserAction.OPEN
            dialog = Gtk.FileChooserNative.new(title, self, action, "_Select", "_Cancel")
            dialog.set_select_multiple(bool(multiple))
            if not folder:
                image_filter = Gtk.FileFilter()
                image_filter.set_name("Image files")
                for mime in ("image/png", "image/jpeg", "image/webp", "image/bmp", "application/zip"):
                    image_filter.add_mime_type(mime)
                image_filter.add_pattern("*.zip")
                dialog.add_filter(image_filter)
                all_filter = Gtk.FileFilter()
                all_filter.set_name("All files")
                all_filter.add_pattern("*")
                dialog.add_filter(all_filter)
            dialog.connect("response", self._on_file_response, callback, multiple)
            self._dialogs.append(dialog)
            dialog.show()

        def _choose_video(self, title: str, callback):
            dialog = Gtk.FileChooserNative.new(
                title, self, Gtk.FileChooserAction.OPEN, "_Select", "_Cancel"
            )
            video_filter = Gtk.FileFilter()
            video_filter.set_name("Phone videos (MP4, MOV, M4V, MKV, AVI, WebM)")
            for pattern in ("*.mp4", "*.MP4", "*.mov", "*.MOV", "*.m4v", "*.M4V", "*.mkv", "*.MKV", "*.avi", "*.AVI", "*.webm", "*.WEBM"):
                video_filter.add_pattern(pattern)
            dialog.add_filter(video_filter)
            all_filter = Gtk.FileFilter()
            all_filter.set_name("All files")
            all_filter.add_pattern("*")
            dialog.add_filter(all_filter)
            dialog.connect("response", self._on_file_response, callback, False)
            self._dialogs.append(dialog)
            dialog.show()

        def _on_file_response(self, dialog, response, callback, multiple):
            try:
                if response == Gtk.ResponseType.ACCEPT:
                    if multiple:
                        model = dialog.get_files()
                        paths = [model.get_item(i).get_path() for i in range(model.get_n_items())]
                        callback(paths)
                    else:
                        file = dialog.get_file()
                        callback(file.get_path() if file else None)
            finally:
                dialog.hide()
                if dialog in self._dialogs:
                    self._dialogs.remove(dialog)

        def _open_folder(self, _button, path=None):
            target = path or self.last_output_path
            if not target:
                return
            p = Path(target)
            uri_path = p.parent if p.is_file() else p
            try:
                Gio.AppInfo.launch_default_for_uri(uri_path.resolve().as_uri(), None)
            except Exception as exc:
                self._set_status(f"Could not open folder: {exc}")

        def _overview_page(self):
            page = self._page("Welcome to Soñar2D Generator", "A native desktop workspace for 2D sprite animation, reference-guided worlds, and Godot exports.")
            # The overview is a compact status landing page; keep it within the
            # normal desktop viewport so it does not scroll at standard sizes.
            page.set_spacing(12)
            page.set_margin_top(18)
            page.set_margin_bottom(18)
            page.set_margin_start(20)
            page.set_margin_end(20)
            hero = self._card()
            hero.append(Gtk.Label(label="Create game-ready 2D assets.", xalign=0))
            text = Gtk.Label(label="Run your generation workflows directly from this GTK application. Model files are cached locally between sessions.", xalign=0, wrap=True)
            text.add_css_class("s2d-muted")
            hero.append(text)
            quick = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            anim = Gtk.Button(label="New sprite animation")
            anim.add_css_class("suggested-action")
            anim.connect("clicked", lambda *_: self.stack.set_visible_child_name("animation"))
            level = Gtk.Button(label="Build a Godot level")
            level.connect("clicked", lambda *_: self.stack.set_visible_child_name("level"))
            quick.append(anim)
            quick.append(level)
            hero.append(quick)
            page.append(hero)

            cards = Gtk.Grid(column_spacing=14, row_spacing=12)
            cards.set_column_homogeneous(True)
            cards.set_hexpand(True)
            for idx, (title, icon) in enumerate((("Compute", "processor-symbolic"), ("Memory", "drive-harddisk-symbolic"), ("Swap", "drive-harddisk-symbolic"), ("Model cache", "folder-symbolic"))):
                card = self._card(title)
                card.set_hexpand(True)
                value = Gtk.Label(label="Loading…", xalign=0, wrap=True)
                value.add_css_class("s2d-stat")
                value.set_hexpand(True)
                value.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
                value.set_max_width_chars(24)
                card.append(value)
                column, row = overview_metric_grid_position(idx)
                cards.attach(card, column, row, 1, 1)
                if idx == 0:
                    self.overview_compute = value
                elif idx == 1:
                    self.overview_memory = value
                elif idx == 2:
                    self.overview_swap = value
                else:
                    self.overview_cache = value
            page.append(cards)

            system = self._card("System details")
            self.overview_details = Gtk.Label(label="Checking hardware…", xalign=0, wrap=True)
            self.overview_details.set_hexpand(True)
            self.overview_details.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
            self.overview_details.set_max_width_chars(72)
            system.append(self.overview_details)
            refresh = Gtk.Button(label="Refresh system information")
            refresh.set_halign(Gtk.Align.START)
            refresh.connect("clicked", lambda *_: self.refresh_overview())
            system.append(refresh)
            page.append(system)
            return page

        def _animation_page(self):
            page = self._page("Animation Studio", "Choose a source sprite, configure motion, and export PNG frames, sprite sheets, normals, previews, and metadata.")
            source = self._card("Start sprite / source artwork")
            self.anim_source_card = source
            file_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            self.anim_file_label = Gtk.Label(label="No image selected", xalign=0)
            self.anim_file_label.set_hexpand(True)
            choose = Gtk.Button(label="Choose start sprite…")
            choose.connect("clicked", lambda *_: self._choose_file("Choose start sprite image", self._set_animation_image))
            file_row.append(self.anim_file_label)
            file_row.append(choose)
            source.append(file_row)
            page.append(source)

            keyframes = self._card("AI image-to-video · optional keyframes")
            self.anim_keyframe_card = keyframes
            self.anim_middle_label = Gtk.Label(label="No middle keyframe selected", xalign=0, wrap=True)
            self.anim_middle_label.set_hexpand(True)
            middle_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            middle_row.append(self.anim_middle_label)
            middle_choose = Gtk.Button(label="Choose middle…")
            middle_choose.connect("clicked", lambda *_: self._choose_file("Choose middle keyframe", self._set_ai_middle_keyframe))
            middle_row.append(middle_choose)
            middle_clear = Gtk.Button(label="Clear")
            middle_clear.connect("clicked", lambda *_: self._set_ai_middle_keyframe(None))
            middle_row.append(middle_clear)
            keyframes.append(middle_row)
            self.anim_final_label = Gtk.Label(label="No final keyframe selected", xalign=0, wrap=True)
            self.anim_final_label.set_hexpand(True)
            final_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            final_row.append(self.anim_final_label)
            final_choose = Gtk.Button(label="Choose final…")
            final_choose.connect("clicked", lambda *_: self._choose_file("Choose final keyframe", self._set_ai_final_keyframe))
            final_row.append(final_choose)
            final_clear = Gtk.Button(label="Clear")
            final_clear.connect("clicked", lambda *_: self._set_ai_final_keyframe(None))
            final_row.append(final_clear)
            keyframes.append(final_row)
            keyframes.append(Gtk.Label(
                label="Keyframes are inserted at their exact frame positions. Keep character scale, camera view and canvas composition consistent.",
                xalign=0, wrap=True,
            ))
            page.append(keyframes)

            ai_settings = self._card("AI video engine settings")
            self.anim_ai_settings_card = ai_settings
            ai_grid = Gtk.Grid(column_spacing=14, row_spacing=8)
            self.anim_ai_steps = self._spin(20, 50, 30, 5)
            self.anim_ai_seed = self._seed_entry()
            ai_grid.attach(self._field("Wan inference steps", self.anim_ai_steps), 0, 0, 1, 1)
            ai_grid.attach(self._field("Generation seed", self.anim_ai_seed), 1, 0, 1, 1)
            ai_settings.append(ai_grid)
            ai_settings.append(Gtk.Label(
                label="The first AI run downloads local model weights. AI inference requires a supported CUDA, ROCm or MPS accelerator/runtime; CPU is not used as a silent fallback. No hosted API or generation credits are used.",
                xalign=0, wrap=True,
            ))
            page.append(ai_settings)

            settings = self._card("Animation settings")
            grid = Gtk.Grid(column_spacing=16, row_spacing=12)
            grid.set_column_homogeneous(True)
            self.anim_mode = self._dropdown(GENERATION_MODES, "Pose-guided 2D rig")
            self.anim_subject = self._dropdown(list(SUBJECT_TYPES), "Humanoid")
            self.anim_action = self._dropdown(list(ACTIONS), "Idle / subtle motion")
            self.anim_rig = self._dropdown(RIG_PROFILES, "Humanoid")
            self.anim_loop = self._dropdown(["Loop", "One-shot"], "Loop")
            self.anim_frames = self._spin(4, 32, 16)
            self.anim_columns = self._spin(2, 8, 4)
            self.anim_fps = self._spin(1, 60, 8)
            grid.attach(self._field("Animation engine", self.anim_mode), 0, 0, 1, 1)
            self.anim_subject_field = self._field("Asset category", self.anim_subject)
            grid.attach(self.anim_subject_field, 1, 0, 1, 1)
            self.anim_action_field = self._field("Animation preset", self.anim_action)
            grid.attach(self.anim_action_field, 0, 1, 1, 1)
            self.anim_rig_field = self._field("Rig anatomy", self.anim_rig)
            grid.attach(self.anim_rig_field, 1, 1, 1, 1)
            self.anim_loop_field = self._field("Timing", self.anim_loop)
            grid.attach(self.anim_loop_field, 0, 2, 1, 1)
            grid.attach(self._field("Frames", self.anim_frames), 1, 2, 1, 1)
            grid.attach(self._field("Sheet columns", self.anim_columns), 0, 3, 1, 1)
            grid.attach(self._field("FPS", self.anim_fps), 1, 3, 1, 1)
            settings.append(grid)
            self.anim_prompt_wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5)
            self.anim_prompt_label = Gtk.Label(label="Custom animation instructions", xalign=0)
            self.anim_prompt_wrap.append(self.anim_prompt_label)
            self.anim_prompt = self._text_view("Describe the movement you want…", 76)
            self.anim_prompt_wrap.append(self.anim_prompt)
            settings.append(self.anim_prompt_wrap)
            self.anim_prompt_wrap.set_visible(self._dropdown_value(self.anim_action) == "Custom")
            self.anim_action.connect("notify::selected", self._on_animation_action_changed)
            self.anim_mode.connect("notify::selected", self._on_animation_mode_changed)
            toggles = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
            self.anim_normals = Gtk.CheckButton(label="Generate normal maps")
            self.anim_normals.set_active(False)
            self.anim_pixel_art = Gtk.CheckButton(label="Preserve pixel-art normal grid (auto-detect enabled)")
            self.anim_seamless_normals = Gtk.CheckButton(label="Seamless tile normal maps")
            self.anim_flip_green = Gtk.CheckButton(label="Flip green channel (DirectX)")
            self.anim_temporal = Gtk.CheckButton(label="Stabilize normals over time")
            self.anim_temporal.set_active(True)
            self.anim_remove_bg = Gtk.CheckButton(label="Remove background (automatic CPU fallback)")
            self.anim_sound = Gtk.CheckButton(label="Generate sound effects (when resources permit; cue timings are retained)")
            for item in (self.anim_normals, self.anim_pixel_art, self.anim_seamless_normals, self.anim_flip_green, self.anim_temporal, self.anim_remove_bg, self.anim_sound):
                toggles.append(item)
            settings.append(toggles)
            normal_quality = Gtk.Grid(column_spacing=14, row_spacing=8)
            self.anim_normal_detail = self._spin(0, 1.5, 0.42, 0.02)
            self.anim_normal_silhouette = self._spin(0, 1.5, 0.72, 0.02)
            normal_quality.attach(self._field("Material detail strength", self.anim_normal_detail), 0, 0, 1, 1)
            normal_quality.attach(self._field("Silhouette bevel strength", self.anim_normal_silhouette), 1, 0, 1, 1)
            self.anim_normal_quality_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            self.anim_normal_quality_box.append(normal_quality)
            self.anim_normal_quality_box.set_visible(False)
            self.anim_normals.connect("toggled", lambda *_: self.anim_normal_quality_box.set_visible(self.anim_normals.get_active()))
            settings.append(self.anim_normal_quality_box)
            page.append(settings)

            rig_card = self._card("Character rig · visual editor")
            self.anim_rig_card = rig_card
            rig_help = Gtk.Label(
                label="Adjust the named bone joints for this anatomy. Manual Layered mode animates the transparent PNG parts you upload; Pose-guided mode can automatically extract editable layers and apply skeletal skinning. JSON is available in Advanced.",
                xalign=0, wrap=True,
            )
            rig_help.add_css_class("s2d-status")
            rig_card.append(rig_help)
            self.anim_rig_editor = GTKRigEditor(Gtk, "Humanoid", height=330)
            rig_card.append(self.anim_rig_editor.widget)
            rig_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self.anim_auto_rig_button = Gtk.Button(label="Auto-rig from character image")
            self.anim_auto_rig_button.add_css_class("suggested-action")
            self.anim_auto_rig_button.connect("clicked", self._start_animation_auto_rig)
            self.anim_auto_rig_button.set_sensitive(False)
            rig_actions.append(self.anim_auto_rig_button)
            self.anim_rig_status = Gtk.Label(label="Choose a character image to fit the starter joints.", xalign=0, wrap=True)
            self.anim_rig_status.add_css_class("s2d-status")
            self.anim_rig_status.set_hexpand(True)
            rig_actions.append(self.anim_rig_status)
            rig_card.append(rig_actions)
            self.anim_rig_text_toggle = Gtk.CheckButton(label="Advanced: edit rig as JSON")
            self.anim_rig_text_toggle.connect("toggled", self._toggle_animation_rig_text)
            rig_card.append(self.anim_rig_text_toggle)
            self.anim_rig_json = self._text_view(json.dumps(default_rig("Humanoid"), indent=2), 180)
            self.anim_rig_json.set_visible(False)
            rig_card.append(self.anim_rig_json)
            self.anim_apply_rig_json = Gtk.Button(label="Apply JSON to visual rig")
            self.anim_apply_rig_json.set_halign(Gtk.Align.START)
            self.anim_apply_rig_json.set_visible(False)
            self.anim_apply_rig_json.connect("clicked", self._apply_animation_rig_json)
            rig_card.append(self.anim_apply_rig_json)
            page.append(rig_card)
            self.anim_rig.connect("notify::selected", self._on_animation_rig_profile_changed)

            parts_card = self._card("Layered animation · uploaded transparent body parts")
            self.anim_parts_card = parts_card
            parts_help = Gtk.Label(
                label="Upload all parts as separate RGBA PNGs. Every file must use the same full-canvas dimensions and original registration; do not crop parts. Split each joint that bends and overlap neighboring segments slightly to prevent gaps.",
                xalign=0, wrap=True,
            )
            parts_help.add_css_class("s2d-status")
            parts_card.append(parts_help)
            parts_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self.anim_parts_file_label = Gtk.Label(label="No body parts selected", xalign=0, wrap=True)
            self.anim_parts_file_label.set_hexpand(True)
            parts_row.append(self.anim_parts_file_label)
            parts_choose = Gtk.Button(label="Choose PNG parts…")
            parts_choose.connect("clicked", lambda *_: self._choose_file(
                "Choose body-part PNG files (or ZIP)", self._set_animation_part_files, multiple=True
            ))
            parts_row.append(parts_choose)
            parts_card.append(parts_row)
            manifest_expander = Gtk.Expander(label="Advanced · custom part-to-bone mapping")
            manifest_expander.set_expanded(False)
            manifest_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            self.anim_part_manifest = self._text_view(default_part_manifest("Humanoid"), 170)
            manifest_box.append(self._field("Part manifest · filenames, bones, pivots and draw order", self.anim_part_manifest))
            manifest_box.append(Gtk.Label(label="Standard anatomy templates supply the default mapping. Edit this JSON only when the supplied body-part names, bones, pivots, or draw order need customization.", xalign=0, wrap=True))
            manifest_expander.set_child(manifest_box)
            parts_card.append(manifest_expander)
            validate_parts = Gtk.Button(label="Validate parts and preview rest pose")
            validate_parts.set_halign(Gtk.Align.START)
            validate_parts.connect("clicked", self._validate_animation_parts)
            parts_card.append(validate_parts)
            self.anim_parts_status = Gtk.Label(label="Upload the required body-part PNGs to begin.", xalign=0, wrap=True)
            self.anim_parts_status.add_css_class("s2d-status")
            parts_card.append(self.anim_parts_status)
            self.anim_parts_preview = Gtk.Picture()
            self.anim_parts_preview.set_size_request(-1, 220)
            self.anim_parts_preview.set_can_shrink(True)
            self.anim_parts_preview.set_visible(False)
            parts_card.append(self.anim_parts_preview)
            page.append(parts_card)

            reconstruction = self._card("AI hidden-part reconstruction mask")
            self.reconstruct_enabled = Gtk.CheckButton(label="Reconstruct the painted region before animation")
            self.reconstruct_enabled.set_active(False)
            reconstruction.append(self.reconstruct_enabled)
            self.reconstruction_mask_editor = GTKMaskEditor(
                Gtk, "Missing-part mask", "Paint white/magenta over the missing limb, tail, wing, hand or surface. Undo, erase, invert and clear are available.",
            )
            reconstruction.append(self.reconstruction_mask_editor.widget)
            self.reconstruction_prompt = self._text_view("Describe the missing part, its shape, material and how it joins the visible artwork…", 70)
            reconstruction.append(self._field("Reconstruction prompt", self.reconstruction_prompt))
            recon_grid = Gtk.Grid(column_spacing=12, row_spacing=8)
            self.reconstruction_composite = self._dropdown(
                ["Behind original (transparent sprite)", "Replace masked region"],
                "Behind original (transparent sprite)",
            )
            self.reconstruction_steps = self._spin(10, 50, 25)
            self.reconstruction_seed = self._seed_entry()
            recon_grid.attach(self._field("Compositing", self.reconstruction_composite), 0, 0, 1, 1)
            recon_grid.attach(self._field("Inference steps", self.reconstruction_steps), 1, 0, 1, 1)
            recon_grid.attach(self._field("Seed", self.reconstruction_seed), 0, 1, 1, 1)
            reconstruction.append(recon_grid)
            self.reconstruction_expander = Gtk.Expander(label="Advanced · AI hidden-part reconstruction")
            self.reconstruction_expander.set_child(reconstruction)
            self.reconstruction_expander.set_expanded(False)
            page.append(self.reconstruction_expander)

            props = self._card("Weapons, tools and foreground hand cutouts")
            self.anim_props_card = props
            prop_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            self.prop_file_label = Gtk.Label(label="No weapon/tool selected", xalign=0)
            self.prop_file_label.set_hexpand(True)
            prop_choose = Gtk.Button(label="Choose prop image…")
            prop_choose.connect("clicked", lambda *_: self._choose_file("Choose weapon/tool PNG", self._set_prop_image))
            prop_row.append(self.prop_file_label)
            prop_row.append(prop_choose)
            props.append(prop_row)
            self.prop_handling = self._dropdown(HANDLING_MODES, "Right hand")
            props.append(self._field("Attachment style", self.prop_handling))
            grip_grid = Gtk.Grid(column_spacing=12, row_spacing=8)
            self.prop_grip_x = self._spin(0, 1, .12, .01)
            self.prop_grip_y = self._spin(0, 1, .50, .01)
            self.prop_grip2_x = self._spin(0, 1, .38, .01)
            self.prop_grip2_y = self._spin(0, 1, .50, .01)
            self.prop_scale = self._spin(.1, 2.5, 1.0, .05)
            self.prop_angle = self._spin(-180, 180, 0, 1)
            self.prop_opacity = self._spin(0, 1, 1, .05)
            grip_grid.attach(self._field("Primary grip X", self.prop_grip_x), 0, 0, 1, 1)
            grip_grid.attach(self._field("Primary grip Y", self.prop_grip_y), 1, 0, 1, 1)
            grip_grid.attach(self._field("Secondary grip X", self.prop_grip2_x), 0, 1, 1, 1)
            grip_grid.attach(self._field("Secondary grip Y", self.prop_grip2_y), 1, 1, 1, 1)
            grip_grid.attach(self._field("Scale", self.prop_scale), 0, 2, 1, 1)
            grip_grid.attach(self._field("Angle offset", self.prop_angle), 1, 2, 1, 1)
            grip_grid.attach(self._field("Opacity", self.prop_opacity), 0, 3, 1, 1)
            props.append(grip_grid)
            prop_flags = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
            self.prop_over_character = Gtk.CheckButton(label="Render prop over body")
            self.prop_over_character.set_active(True)
            self.prop_remove_background = Gtk.CheckButton(label="Remove opaque prop background (automatic)")
            self.prop_remove_background.set_active(True)
            prop_flags.append(self.prop_over_character)
            prop_flags.append(self.prop_remove_background)
            props.append(prop_flags)
            props.append(Gtk.Label(label="Paint only the visible hand/finger pixels. The native editor extracts these as separate foreground layers so they can be composited over the prop handle.", xalign=0, wrap=True))
            self.right_hand_editor = GTKMaskEditor(Gtk, "Right-hand foreground cutout", "Paint only the hand and fingers that should appear in front of the weapon/tool handle.", 14)
            self.left_hand_editor = GTKMaskEditor(Gtk, "Left-hand foreground cutout", "For two-handed grips, paint the other hand separately. Leave empty when unused.", 14)
            props.append(self.right_hand_editor.widget)
            props.append(self.left_hand_editor.widget)
            self.props_expander = Gtk.Expander(label="Advanced · weapons, tools and hand cutouts")
            self.props_expander.set_child(props)
            self.props_expander.set_expanded(False)
            page.append(self.props_expander)

            mount = self._card("Mount and multi-rider composition")
            mount_hint = Gtk.Label(
                label="Choose the mount illustration as the Source artwork above. Add one to four rider images, then drag the numbered seat anchors onto the saddle or riding positions.",
                xalign=0, wrap=True,
            )
            mount_hint.add_css_class("s2d-status")
            mount.append(mount_hint)
            rider_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            self.rider_file_label = Gtk.Label(label="No riders selected (upload 1–4)", xalign=0)
            self.rider_file_label.set_hexpand(True)
            rider_choose = Gtk.Button(label="Choose rider images…")
            rider_choose.connect("clicked", lambda *_: self._choose_file("Choose 1–4 rider images", self._set_rider_images, multiple=True))
            rider_row.append(self.rider_file_label)
            rider_row.append(rider_choose)
            mount.append(rider_row)
            self.mount_rider_action = self._dropdown(MOUNT_RIDER_ACTIONS, "Mounted riding / bounce")
            mount.append(self._field("Rider action", self.mount_rider_action))
            self.mount_seat_editor = GTKSeatEditor(Gtk, rider_count=2, height=250)
            mount.append(self.mount_seat_editor.widget)
            self.mount_seat_text_toggle = Gtk.CheckButton(label="Advanced: edit seat layout as JSON")
            self.mount_seat_text_toggle.connect("toggled", self._toggle_mount_seat_json)
            mount.append(self.mount_seat_text_toggle)
            default_layout = __import__("json").dumps(default_mount_seat_layout(2), indent=2)
            self.mount_seat_layout = self._text_view(default_layout, 140)
            self.mount_seat_layout.set_visible(False)
            mount.append(self.mount_seat_layout)
            self.mount_apply_seats_json = Gtk.Button(label="Apply JSON to visual seat editor")
            self.mount_apply_seats_json.set_halign(Gtk.Align.START)
            self.mount_apply_seats_json.set_visible(False)
            self.mount_apply_seats_json.connect("clicked", self._apply_mount_seat_json)
            mount.append(self.mount_apply_seats_json)
            self.mount_foreground_editor = GTKMaskEditor(Gtk, "Mount foreground occluder", "Paint mount parts (near-side body, saddle, reins) that should appear in front of the riders.", 20)
            mount.append(self.mount_foreground_editor.widget)
            self.mount_expander = Gtk.Expander(label="Advanced · mount, multi-rider and foreground layers")
            self.mount_expander.set_child(mount)
            self.mount_expander.set_expanded(False)
            page.append(self.mount_expander)

            run = Gtk.Button(label="Generate animation")
            run.add_css_class("suggested-action")
            run.add_css_class("s2d-primary")
            run.set_halign(Gtk.Align.START)
            run.connect("clicked", self._start_animation)
            page.append(run)
            self.anim_generate_button = run
            self._on_animation_mode_changed()

            result = self._card("Generation result")
            self.anim_result = Gtk.Label(label="Your generated sprite package will appear here.", xalign=0, wrap=True)
            result.append(self.anim_result)
            self.anim_preview_path = Gtk.Label(label="", xalign=0, wrap=True)
            result.append(self.anim_preview_path)
            preview_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
            gif_column = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            gif_label = Gtk.Label(label="Animated GIF · looping preview", xalign=0)
            self.anim_preview = Gtk.Picture()
            self.anim_preview.set_size_request(320, 280)
            self.anim_preview.set_can_shrink(True)
            self.anim_preview.set_visible(False)
            gif_column.append(gif_label); gif_column.append(self.anim_preview)
            sheet_column = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            sheet_label = Gtk.Label(label="Sprite sheet", xalign=0)
            self.anim_sheet_preview = Gtk.Picture()
            self.anim_sheet_preview.set_size_request(320, 280)
            self.anim_sheet_preview.set_can_shrink(True)
            self.anim_sheet_preview.set_visible(False)
            sheet_column.append(sheet_label); sheet_column.append(self.anim_sheet_preview)
            preview_row.append(gif_column); preview_row.append(sheet_column)
            result.append(preview_row)
            self.anim_open_button = Gtk.Button(label="Open output folder")
            self.anim_open_button.set_halign(Gtk.Align.START)
            self.anim_open_button.set_sensitive(False)
            self.anim_open_button.connect("clicked", self._open_folder)
            result.append(self.anim_open_button)
            page.append(result)
            return page

        def _motion_capture_page(self):
            page = self._page(
                "Motion Capture",
                "Turn one or two synchronized phone videos into editable humanoid motion, then retarget it to your character sprite. "
                "Use a fixed camera, full-body framing, bright even lighting, and keep hands/feet visible where possible.",
            )
            inputs = self._card("Capture videos and character")
            self.mocap_primary_label = Gtk.Label(label="No primary video selected", xalign=0, wrap=True)
            self.mocap_primary_label.set_hexpand(True)
            primary_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            primary_row.append(self.mocap_primary_label)
            primary_button = Gtk.Button(label="Choose primary video…")
            primary_button.connect("clicked", lambda *_: self._choose_video("Choose primary phone video", self._set_mocap_primary))
            primary_row.append(primary_button)
            inputs.append(primary_row)

            self.mocap_secondary_label = Gtk.Label(label="Optional: no second angle selected", xalign=0, wrap=True)
            self.mocap_secondary_label.set_hexpand(True)
            secondary_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            secondary_row.append(self.mocap_secondary_label)
            secondary_button = Gtk.Button(label="Choose second angle…")
            secondary_button.connect("clicked", lambda *_: self._choose_video("Choose synchronized second phone video", self._set_mocap_secondary))
            secondary_row.append(secondary_button)
            clear_secondary = Gtk.Button(label="Clear")
            clear_secondary.connect("clicked", lambda *_: self._set_mocap_secondary(None))
            secondary_row.append(clear_secondary)
            inputs.append(secondary_row)

            self.mocap_sprite_label = Gtk.Label(label="No character sprite selected", xalign=0, wrap=True)
            self.mocap_sprite_label.set_hexpand(True)
            sprite_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            sprite_row.append(self.mocap_sprite_label)
            sprite_button = Gtk.Button(label="Choose character PNG…")
            sprite_button.connect("clicked", lambda *_: self._choose_file("Choose character sprite for retargeting", self._set_mocap_sprite))
            sprite_row.append(sprite_button)
            inputs.append(sprite_row)
            page.append(inputs)

            settings = self._card("Tracking and stability")
            grid = Gtk.Grid(column_spacing=14, row_spacing=10)
            self.mocap_model = self._dropdown(["Lite", "Full", "Heavy"], "Full")
            self.mocap_sample_fps = self._spin(1, 30, 12)
            self.mocap_max_frames = self._spin(4, 1800, 360)
            self.mocap_confidence = self._spin(.05, .95, .35, .05)
            self.mocap_smoothing = self._spin(0, .95, .35, .05)
            self.mocap_gap = self._spin(0, 30, 5)
            self.mocap_sync_offset = self._spin(-60000, 60000, 0, 10)
            self.mocap_export_frames = self._spin(4, 32, 32)
            self.mocap_output_fps = self._spin(1, 30, 12)
            self.mocap_root_motion = self._spin(0, 1, .25, .05)
            grid.attach(self._field("Pose model", self.mocap_model), 0, 0, 1, 1)
            grid.attach(self._field("Sampling FPS", self.mocap_sample_fps), 1, 0, 1, 1)
            grid.attach(self._field("Maximum sampled frames", self.mocap_max_frames), 0, 1, 1, 1)
            grid.attach(self._field("Minimum landmark confidence", self.mocap_confidence), 1, 1, 1, 1)
            grid.attach(self._field("Temporal smoothing", self.mocap_smoothing), 0, 2, 1, 1)
            grid.attach(self._field("Short-gap interpolation (frames)", self.mocap_gap), 1, 2, 1, 1)
            grid.attach(self._field("Second-view sync offset (ms)", self.mocap_sync_offset), 0, 3, 1, 1)
            grid.attach(self._field("Sprite export frames", self.mocap_export_frames), 1, 3, 1, 1)
            grid.attach(self._field("Sprite export FPS", self.mocap_output_fps), 0, 4, 1, 1)
            grid.attach(self._field("Root travel amount", self.mocap_root_motion), 1, 4, 1, 1)
            self.mocap_loop_mode = self._dropdown(["Loop", "One-shot"], "Loop")
            self.mocap_loop_correct = Gtk.CheckButton(label="Correct loop closure")
            self.mocap_loop_correct.set_active(True)
            self.mocap_loop_blend = self._spin(1, 12, 4)
            self.mocap_ai_prompt = self._text_view(
                "Follow the supplied motion-control skeleton closely. Preserve the reference character's identity, outfit, proportions, colors and silhouette. Keep camera framing fixed; do not add props or extra characters.",
                72,
            )
            self.mocap_ai_negative_prompt = self._text_view(
                "extra limbs, missing limbs, duplicate joints, identity drift, outfit changes, flicker, warped anatomy, camera movement, additional characters, text, watermark",
                58,
            )
            self.mocap_output_engine = self._dropdown(["Rig retarget (local)", "AI pose-guided (Wan Control)"], "Rig retarget (local)")
            self.mocap_ai_steps = self._spin(10, 50, 30, 5)
            self.mocap_ai_guidance = self._spin(1, 10, 5.0, .5)
            self.mocap_ai_seed = self._seed_entry()
            grid.attach(self._field("Motion timing", self.mocap_loop_mode), 0, 5, 1, 1)
            grid.attach(self._field("Loop correction window", self.mocap_loop_blend), 1, 5, 1, 1)
            grid.attach(self._field("Sprite animation engine", self.mocap_output_engine), 0, 6, 2, 1)
            settings.append(grid)
            settings.append(self.mocap_loop_correct)
            self.mocap_ai_options_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            self.mocap_ai_options_grid = Gtk.Grid(column_spacing=14, row_spacing=10)
            self.mocap_ai_options_grid.attach(self._field("Wan Control steps", self.mocap_ai_steps), 0, 0, 1, 1)
            self.mocap_ai_options_grid.attach(self._field("Wan Control guidance", self.mocap_ai_guidance), 1, 0, 1, 1)
            self.mocap_ai_options_grid.attach(self._field("AI seed", self.mocap_ai_seed), 0, 1, 1, 1)
            self.mocap_ai_options_box.append(self.mocap_ai_options_grid)
            self.mocap_ai_options_box.append(Gtk.Label(label="AI pose-guided prompt", xalign=0))
            self.mocap_ai_options_box.append(self.mocap_ai_prompt)
            self.mocap_ai_options_box.append(Gtk.Label(label="AI negative prompt", xalign=0))
            self.mocap_ai_options_box.append(self.mocap_ai_negative_prompt)
            self.mocap_ai_options_box.set_visible(False)
            settings.append(self.mocap_ai_options_box)
            self.mocap_output_engine.connect("notify::selected", self._on_mocap_output_engine_changed)
            settings.append(Gtk.Label(
                label="Rig retarget runs locally without the video diffusion model. AI pose-guided uses the same local Wan Control engine as AI animation and downloads its separate model weights on first use.",
                xalign=0, wrap=True,
            ))
            settings.append(Gtk.Label(
                label="Two-view mode uses timestamp alignment and confidence-weighted body-local fallback for occluded joints. "
                      "It is not calibrated stereo triangulation. To sync two clips, start both cameras together or use a visible clap/flash, "
                      "then adjust the offset in milliseconds.", xalign=0, wrap=True,
            ))
            self.mocap_normals = Gtk.CheckButton(label="Generate normal maps for the retargeted sprite (optional model/compute cost)")
            self.mocap_normals.set_active(False)
            settings.append(self.mocap_normals)
            tracking_expander = Gtk.Expander(label="Advanced · tracking quality and timing")
            tracking_expander.set_child(settings)
            tracking_expander.set_expanded(False)
            page.append(tracking_expander)

            mocap_rig_card = self._card("Target character rig · visual editor")
            mocap_rig_help = Gtk.Label(
                label="Choose a character PNG, then Auto-rig to detect humanoid joints and image coordinates. Drag joints to fine-tune the skeleton. The visual editor is the default; JSON editing is optional.",
                xalign=0, wrap=True,
            )
            mocap_rig_help.add_css_class("s2d-status")
            mocap_rig_card.append(mocap_rig_help)
            self.mocap_rig_editor = GTKRigEditor(Gtk, "Humanoid", height=330)
            mocap_rig_card.append(self.mocap_rig_editor.widget)
            mocap_rig_actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self.mocap_auto_rig_button = Gtk.Button(label="Auto-rig from character image")
            self.mocap_auto_rig_button.add_css_class("suggested-action")
            self.mocap_auto_rig_button.connect("clicked", self._start_mocap_auto_rig)
            self.mocap_auto_rig_button.set_sensitive(False)
            mocap_rig_actions.append(self.mocap_auto_rig_button)
            self.mocap_rig_status = Gtk.Label(label="Choose a character image to fit the starter rig.", xalign=0, wrap=True)
            self.mocap_rig_status.add_css_class("s2d-status")
            self.mocap_rig_status.set_hexpand(True)
            mocap_rig_actions.append(self.mocap_rig_status)
            mocap_rig_card.append(mocap_rig_actions)
            self.mocap_rig_text_toggle = Gtk.CheckButton(label="Advanced: edit rig as JSON")
            self.mocap_rig_text_toggle.connect("toggled", self._toggle_mocap_rig_text)
            mocap_rig_card.append(self.mocap_rig_text_toggle)
            self.mocap_rig_json = self._text_view(json.dumps(default_rig("Humanoid"), indent=2), 180)
            self.mocap_rig_json.set_visible(False)
            mocap_rig_card.append(self.mocap_rig_json)
            self.mocap_apply_rig_json = Gtk.Button(label="Apply JSON to visual rig")
            self.mocap_apply_rig_json.set_halign(Gtk.Align.START)
            self.mocap_apply_rig_json.set_visible(False)
            self.mocap_apply_rig_json.connect("clicked", self._apply_mocap_rig_json)
            mocap_rig_card.append(self.mocap_apply_rig_json)
            page.append(mocap_rig_card)

            actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            self.mocap_analyze_button = Gtk.Button(label="Track phone video")
            self.mocap_analyze_button.add_css_class("suggested-action")
            self.mocap_analyze_button.add_css_class("s2d-primary")
            self.mocap_analyze_button.connect("clicked", self._start_mocap_analysis)
            actions.append(self.mocap_analyze_button)
            self.mocap_export_button = Gtk.Button(label="Generate sprite animation from capture")
            self.mocap_export_button.add_css_class("s2d-primary")
            self.mocap_export_button.set_sensitive(False)
            self.mocap_export_button.connect("clicked", self._start_mocap_export)
            actions.append(self.mocap_export_button)
            page.append(actions)

            result = self._card("Tracking result")
            self.mocap_result = Gtk.Label(label="Select a video and start tracking. The first run downloads a small pose model into the Soñar2D model cache.", xalign=0, wrap=True)
            result.append(self.mocap_result)
            self.mocap_preview = Gtk.Picture()
            self.mocap_preview.set_can_shrink(True)
            self.mocap_preview.set_size_request(-1, 300)
            self.mocap_preview.set_visible(False)
            result.append(self.mocap_preview)
            mocap_export_preview = self._card("Generated animation · playback and sprite sheet")
            mocap_preview_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
            mocap_preview_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5)
            mocap_preview_col.append(Gtk.Label(label="Animated GIF", xalign=0))
            self.mocap_export_gif_picture = Gtk.Picture()
            self.mocap_export_gif_picture.set_can_shrink(True)
            self.mocap_export_gif_picture.set_size_request(360, 260)
            self.mocap_export_gif_picture.set_visible(False)
            mocap_preview_col.append(self.mocap_export_gif_picture)
            mocap_sheet_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5)
            mocap_sheet_col.append(Gtk.Label(label="Color sprite sheet", xalign=0))
            self.mocap_export_sheet_picture = Gtk.Picture()
            self.mocap_export_sheet_picture.set_can_shrink(True)
            self.mocap_export_sheet_picture.set_size_request(360, 260)
            self.mocap_export_sheet_picture.set_visible(False)
            mocap_sheet_col.append(self.mocap_export_sheet_picture)
            mocap_preview_row.append(mocap_preview_col)
            mocap_preview_row.append(mocap_sheet_col)
            mocap_export_preview.append(mocap_preview_row)
            result.append(mocap_export_preview)
            self.mocap_paths_label = Gtk.Label(label="", xalign=0, wrap=True)
            result.append(self.mocap_paths_label)
            self.mocap_open_button = Gtk.Button(label="Open motion-capture output folder")
            self.mocap_open_button.set_sensitive(False)
            self.mocap_open_button.set_halign(Gtk.Align.START)
            self.mocap_open_button.connect("clicked", self._open_mocap_folder)
            result.append(self.mocap_open_button)
            page.append(result)
            return page

        def _on_mocap_output_engine_changed(self, *_args):
            if not hasattr(self, "mocap_ai_options_box"):
                return
            is_ai = self._dropdown_value(self.mocap_output_engine) == "AI pose-guided (Wan Control)"
            self.mocap_ai_options_box.set_visible(is_ai)

        def _set_mocap_primary(self, path):
            self.mocap_primary_path = path
            self.mocap_primary_label.set_text(path or "No primary video selected")

        def _set_mocap_secondary(self, path):
            self.mocap_secondary_path = path
            self.mocap_secondary_label.set_text(path or "Optional: no second angle selected")

        def _set_mocap_sprite(self, path):
            self.mocap_sprite_path = path
            self.mocap_sprite_label.set_text(path or "No character sprite selected")
            self.mocap_export_button.set_sensitive(bool(path and self.mocap_keyframes_path))
            if hasattr(self, "mocap_rig_editor"):
                self.mocap_rig_editor.set_image(path)
                self.mocap_auto_rig_button.set_sensitive(bool(path))
                if path:
                    try:
                        self.mocap_rig_editor.set_rig(fit_template_to_image(path, "Humanoid"))
                        self.mocap_rig_status.set_text("Starter rig fitted to the image. Select Auto-rig for landmark detection.")
                        self._sync_mocap_rig_json()
                    except Exception as exc:
                        self.mocap_rig_status.set_text(f"Could not fit starter rig: {exc}")

        def _start_mocap_analysis(self, _button):
            if not self.mocap_primary_path:
                self._set_status("Choose a primary phone video first.")
                return
            options = {
                "model_variant": self._dropdown_value(self.mocap_model),
                "sample_fps": self.mocap_sample_fps.get_value_as_int(),
                "max_frames": self.mocap_max_frames.get_value_as_int(),
                "min_confidence": self.mocap_confidence.get_value(),
                "smoothing": self.mocap_smoothing.get_value(),
                "max_gap_frames": self.mocap_gap.get_value_as_int(),
                "secondary_offset_ms": self.mocap_sync_offset.get_value_as_int(),
                "export_frames": self.mocap_export_frames.get_value_as_int(),
                "root_motion": self.mocap_root_motion.get_value(),
                "loop_mode": self._dropdown_value(self.mocap_loop_mode),
                "correct_loop": self.mocap_loop_correct.get_active(),
                "loop_blend_frames": self.mocap_loop_blend.get_value_as_int(),
                "rig_json": self._text(self.mocap_rig_json) if self.mocap_rig_text_toggle.get_active() else self.mocap_rig_editor.get_rig_json(),
            }

            def task(progress):
                return _run_motion_capture_job(
                    self.mocap_primary_path, self.mocap_secondary_path, options, progress
                )

            def success(result):
                self.mocap_track, self.mocap_keyframes_path, output_dir = result
                sample_count = len(self.mocap_track.get("samples", []))
                recovered = self.mocap_track.get("secondary_recovered_joint_samples", 0)
                self.mocap_result.set_text(
                    f"Tracked {sample_count} sampled frames from {self.mocap_track.get('view_count', 1)} view(s). "
                    f"Fusion: {self.mocap_track.get('fusion_method')}.\n"
                    f"Second-view joint recoveries: {recovered}. "
                    f"Stability: {self.mocap_track.get('stability', {})}"
                )
                still = self.mocap_track.get("primary_preview_still")
                if still and Path(still).is_file():
                    self.mocap_preview.set_filename(still)
                    self.mocap_preview.set_visible(True)
                else:
                    self.mocap_preview.set_visible(False)
                self.mocap_paths_label.set_text(
                    f"Track: {self.mocap_track.get('track_path')}\n"
                    f"Keyframes: {self.mocap_keyframes_path}\nOutput: {output_dir}"
                )
                self.mocap_open_button.set_sensitive(True)
                self.mocap_export_button.set_sensitive(bool(self.mocap_sprite_path))
                self.last_output_path = output_dir
                self._set_status("Phone-video tracking and retarget keyframes are ready.")

            self._start_background(task, success, "Tracking phone-video motion…")

        def _start_mocap_export(self, _button):
            if not self.mocap_sprite_path or not self.mocap_keyframes_path:
                self._set_status("Choose a character sprite and track a phone video first.")
                return
            rig_json = self._text(self.mocap_rig_json) if self.mocap_rig_text_toggle.get_active() else self.mocap_rig_editor.get_rig_json()
            frame_count = self.mocap_export_frames.get_value_as_int()
            fps = self.mocap_output_fps.get_value_as_int()
            create_normals = self.mocap_normals.get_active()
            loop_mode = self._dropdown_value(self.mocap_loop_mode)
            output_engine = self._dropdown_value(self.mocap_output_engine)
            correct_loop = self.mocap_loop_correct.get_active()
            loop_blend_frames = self.mocap_loop_blend.get_value_as_int()
            inference_steps = self.mocap_ai_steps.get_value_as_int()
            seed = self._seed_value(self.mocap_ai_seed)
            guidance_scale = self.mocap_ai_guidance.get_value()
            negative_prompt = self._text(self.mocap_ai_negative_prompt)

            def task(progress):
                return _run_motion_capture_sprite_job(
                    self.mocap_sprite_path, self.mocap_keyframes_path, rig_json,
                    frame_count, fps, create_normals, progress,
                    track_path=(self.mocap_track or {}).get("track_path"),
                    output_engine=output_engine, loop_mode=loop_mode,
                    correct_loop=correct_loop, loop_blend_frames=loop_blend_frames,
                    inference_steps=inference_steps, seed=seed, guidance_scale=guidance_scale,
                    ai_prompt=self._text(self.mocap_ai_prompt), ai_negative_prompt=negative_prompt,
                )

            def success(result):
                status, _gif, color_sheet, normal_sheet, mp4, audio, _pose, _cues, archive, *_rest = result
                self.mocap_result.set_text(status)
                preview = _gif or color_sheet or mp4
                self._set_mocap_export_previews(_gif, color_sheet)
                self.mocap_paths_label.set_text(
                    f"Animated GIF: {_gif or 'not generated'}\nSprite sheet: {color_sheet or 'not generated'}\n"
                    f"Normal map sheet: {normal_sheet or 'not generated'}\nVideo: {mp4 or 'not generated'}\nArchive: {archive}"
                )
                self.last_output_path = archive
                self.mocap_open_button.set_sensitive(bool(archive))
                self._set_status("Motion-capture sprite animation export complete.")

            self._start_background(task, success, "Retargeting motion capture to sprite…")

        def _open_mocap_folder(self, _button):
            self._open_folder(_button, self.last_output_path)

        def _level_page(self):
            page = self._page("Level Forge", "Use one or more environment references to create an editable multi-room Godot project.")
            refs = self._card("Environment references")
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            self.level_primary_label = Gtk.Label(label="No primary reference selected", xalign=0)
            self.level_primary_label.set_hexpand(True)
            primary = Gtk.Button(label="Primary image…")
            primary.connect("clicked", lambda *_: self._choose_file("Choose primary biome reference", self._set_primary_reference))
            more = Gtk.Button(label="Additional images…")
            more.connect("clicked", lambda *_: self._choose_file("Choose additional room references", self._set_additional_references, multiple=True))
            row.append(self.level_primary_label)
            row.append(primary)
            row.append(more)
            refs.append(row)
            self.level_more_label = Gtk.Label(label="No additional references", xalign=0, wrap=True)
            refs.append(self.level_more_label)
            page.append(refs)

            masks = self._card("Native painted masks")
            masks.append(Gtk.Label(label="Paint walkable terrain, hazards and only the surfaces that should receive generated normal maps. These masks feed directly into Level Forge collision and material passes.", xalign=0, wrap=True))
            self.terrain_mask_editor = GTKMaskEditor(Gtk, "Terrain / platform mask", "Paint the walkable ground, ledges, floors and platforms. White = selected terrain.", 18)
            self.hazard_mask_editor = GTKMaskEditor(Gtk, "Hazard mask", "Paint harmful areas such as spikes, acid, lava or damage zones. White = hazard.", 18)
            self.level_normal_mask_editor = GTKMaskEditor(Gtk, "Selective normal-map mask", "Paint only nearby surfaces that should respond to dynamic torch/light shading. White = generate normals here.", 18)
            masks.append(self.terrain_mask_editor.widget)
            masks.append(self.hazard_mask_editor.widget)
            masks.append(self.level_normal_mask_editor.widget)
            page.append(masks)

            config = self._card("World settings")
            grid = Gtk.Grid(column_spacing=16, row_spacing=12)
            grid.set_column_homogeneous(True)
            self.level_rooms = self._spin(1, 64, 8)
            self.level_engine = self._dropdown(LEVEL_ENGINES, LEVEL_ENGINES[-1])
            self.level_seed = self._seed_entry()
            grid.attach(self._field("Room count (max 64)", self.level_rooms), 0, 0, 1, 1)
            grid.attach(self._field("Godot export target", self.level_engine), 1, 0, 1, 1)
            grid.attach(self._field("Biome seed", self.level_seed), 0, 1, 1, 1)
            config.append(grid)
            config.append(Gtk.Label(label="Biome bible / art direction", xalign=0))
            self.level_notes = self._text_view("Describe the biome, lighting, materials, and recurring environmental motifs…", 100)
            config.append(self.level_notes)
            toggles = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            self.level_art = Gtk.CheckButton(label="AI-extend connected rooms from the biome reference (downloads/caches model weights)")
            self.level_art.set_active(True)
            self.level_art_strategy = self._dropdown(["Connected AI room extension", "Independent AI variations"], "Connected AI room extension")
            self.level_semantics = Gtk.CheckButton(label="Automatically propose terrain / platforms (DPT ADE20K)")
            self.level_semantics.set_active(True)
            self.level_autotiles = Gtk.CheckButton(label="Generate 47-variant autotile atlases")
            self.level_autotiles.set_active(True)
            self.level_gameplay = Gtk.CheckButton(label="Include starter Metroidvania gameplay")
            self.level_gameplay.set_active(True)
            self.level_dark = Gtk.CheckButton(label="Default unspecified rooms to dark")
            self.level_torch = Gtk.CheckButton(label="Include player torch and lighting")
            self.level_torch.set_active(True)
            self.level_normals = Gtk.CheckButton(label="Generate selective CPU normal maps")
            for item in (self.level_art, self.level_art_strategy, self.level_semantics, self.level_autotiles, self.level_gameplay, self.level_dark, self.level_torch, self.level_normals):
                toggles.append(item)
            config.append(toggles)
            page.append(config)

            build = Gtk.Button(label="Generate Godot project")
            build.add_css_class("suggested-action")
            build.add_css_class("s2d-primary")
            build.set_halign(Gtk.Align.START)
            build.connect("clicked", self._start_level)
            page.append(build)
            self.level_generate_button = build
            result = self._card("Level export")
            self.level_result = Gtk.Label(label="The room map, validation report, and Godot project archive will appear here.", xalign=0, wrap=True)
            result.append(self.level_result)
            self.level_preview = Gtk.Label(label="", xalign=0, wrap=True)
            result.append(self.level_preview)
            self.level_preview_picture = Gtk.Picture()
            self.level_preview_picture.set_size_request(-1, 300)
            self.level_preview_picture.set_can_shrink(True)
            self.level_preview_picture.set_visible(False)
            result.append(self.level_preview_picture)
            self.level_open_button = Gtk.Button(label="Open exported project folder")
            self.level_open_button.set_halign(Gtk.Align.START)
            self.level_open_button.set_sensitive(False)
            self.level_open_button.connect("clicked", self._open_level_folder)
            result.append(self.level_open_button)
            page.append(result)
            return page

        def _models_page(self):
            page = self._page("Model Cache", "Inspect models stored by Soñar2D Generator. Clearing this cache removes only this application's dedicated Hugging Face cache.")
            summary = self._card("Cache summary")
            self.model_cache_summary = Gtk.Label(label="Loading cache information…", xalign=0, wrap=True)
            summary.append(self.model_cache_summary)
            controls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            refresh = Gtk.Button(label="Refresh inventory")
            refresh.connect("clicked", lambda *_: self.refresh_models())
            self.cache_confirm = Gtk.CheckButton(label="I understand that cached model files will be deleted")
            clear = Gtk.Button(label="Clear Soñar2D model cache")
            clear.add_css_class("destructive-action")
            clear.connect("clicked", self._clear_cache)
            controls.append(refresh)
            controls.append(self.cache_confirm)
            controls.append(clear)
            summary.append(controls)
            page.append(summary)
            self.model_list = Gtk.ListBox()
            self.model_list.set_selection_mode(Gtk.SelectionMode.NONE)
            list_card = self._card("Cached model repositories")
            list_card.append(self.model_list)
            page.append(list_card)
            return page

        def _settings_page(self):
            page = self._page("Settings", "Preferences are stored in your user configuration directory and persist between launches.")
            prefs = self._card("Compute and model storage")
            self.settings_mode = self._dropdown(get_available_compute_modes(refresh=True), get_compute_mode())
            prefs.append(self._field("Inference device", self.settings_mode, "Auto uses a verified acceleration backend when available and otherwise selects CPU. Optional image-processing backends are shown only when their runtime is usable."))
            self.settings_cache = Gtk.Entry()
            self.settings_cache.set_text(str(get_cache_root()))
            cache_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            cache_row.append(self.settings_cache)
            browse = Gtk.Button(label="Browse…")
            browse.connect("clicked", lambda *_: self._choose_file("Choose model cache folder", self._set_cache_folder, folder=True))
            cache_row.append(browse)
            prefs.append(self._field("Model cache root", cache_row, "Weights are stored under huggingface/hub within this directory."))
            save = Gtk.Button(label="Save settings and unload loaded models")
            save.add_css_class("suggested-action")
            save.set_halign(Gtk.Align.START)
            save.connect("clicked", self._save_settings)
            prefs.append(save)
            self.settings_status = Gtk.Label(label="Settings are loaded.", xalign=0, wrap=True)
            prefs.append(self.settings_status)
            page.append(prefs)
            return page

        def _about_page(self):
            page = self._page("About Soñar2D Generator", "STARFALLS STUDIOS")
            card = self._card(APP_NAME)
            card.append(Gtk.Label(label=f"Version {APP_VERSION}", xalign=0))
            card.append(Gtk.Label(label="Native GTK4 / libadwaita desktop application. The interface is built from GTK widgets and invokes the same Python sprite and Level Forge pipelines as the Colab application.", xalign=0, wrap=True))
            card.append(Gtk.Label(label="Code: GPLv3 · Original creative assets: CC BY-SA 4.0 · Third-party model weights retain upstream terms.", xalign=0, wrap=True))
            link = Gtk.LinkButton(uri="https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator", label="Open GitHub repository")
            card.append(link)
            page.append(card)
            return page

        def _on_animation_action_changed(self, *_):
            mode = self._dropdown_value(self.anim_mode) if hasattr(self, "anim_mode") else "Pose-guided 2D rig"
            state = apply_engine_visibility(mode, {})
            is_custom = self._dropdown_value(self.anim_action) == "Custom" and bool(state["visible"].get("prompt", False))
            self.anim_prompt_wrap.set_visible(is_custom)

        def _on_animation_mode_changed(self, *_):
            if not hasattr(self, "anim_mode"):
                return
            mode = self._dropdown_value(self.anim_mode)
            state = apply_engine_visibility(mode, {
                "start_sprite": self.anim_source_card,
                "subject_type": self.anim_subject_field,
                "action": self.anim_action_field,
                "prompt": self.anim_prompt_wrap,
                "middle_keyframe": self.anim_keyframe_card,
                "final_keyframe": self.anim_keyframe_card,
                "part_uploads": self.anim_parts_card,
                "part_manifest": self.anim_parts_card,
                "part_status": self.anim_parts_card,
                "part_preview": self.anim_parts_card,
                "anatomy": self.anim_rig_card,
                "background_removal": self.anim_remove_bg,
                "reconstruction": self.reconstruction_expander,
                "ai_settings": self.anim_ai_settings_card,
                "loop_settings": self.anim_loop_field,
                "normal_maps": self.anim_normals,
                "audio_settings": self.anim_sound,
                "prop_settings": self.props_expander,
                "mount_settings": self.mount_expander,
            })
            visible = state["visible"]
            self.anim_rig_field.set_visible(visible.get("anatomy", False) or visible.get("rig_editor", False))
            self.anim_prompt_wrap.set_visible(visible.get("prompt", False) and self._dropdown_value(self.anim_action) == "Custom")
            self.anim_auto_rig_button.set_visible(mode == "Pose-guided 2D rig")

        def _set_ai_middle_keyframe(self, path):
            self.ai_middle_keyframe_path = path
            self.anim_middle_label.set_text(path or "No middle keyframe selected")

        def _set_ai_final_keyframe(self, path):
            self.ai_final_keyframe_path = path
            self.anim_final_label.set_text(path or "No final keyframe selected")

        def _set_animation_part_files(self, paths):
            self.manual_part_paths = [str(path) for path in (paths or []) if path]
            names = ", ".join(Path(path).name for path in self.manual_part_paths)
            self.anim_parts_file_label.set_text(
                f"{len(self.manual_part_paths)} file(s): {names}" if names else "No body parts selected"
            )
            self._validate_animation_parts()

        def _validate_animation_parts(self, *_):
            if not self.manual_part_paths:
                self.anim_parts_status.set_text("Upload the transparent PNG body parts first.")
                self.anim_parts_preview.set_visible(False)
                return
            try:
                bundle = load_part_bundle(
                    self.manual_part_paths, self._dropdown_value(self.anim_rig), self._text(self.anim_part_manifest)
                )
                from app import OUTPUTS
                preview_dir = OUTPUTS / "ui_previews"
                preview_dir.mkdir(parents=True, exist_ok=True)
                preview_path = preview_dir / f"manual-parts-{uuid.uuid4().hex[:8]}.png"
                bundle.rest_composite.save(preview_path)
                self.anim_parts_preview.set_filename(str(preview_path))
                self.anim_parts_preview.set_visible(True)
                self.anim_parts_status.set_text(
                    f"Ready · {len(bundle.parts)} parts · {bundle.canvas_size[0]} × {bundle.canvas_size[1]} canvas. "
                    "All required filenames, alpha channels and registrations validated."
                )
            except Exception as exc:
                self.anim_parts_preview.set_visible(False)
                self.anim_parts_status.set_text(f"Not ready · {exc}")

        def _on_animation_rig_profile_changed(self, *_):
            if not hasattr(self, "anim_rig_editor"):
                return
            profile = self._dropdown_value(self.anim_rig)
            self.anim_rig_editor.set_profile(profile)
            if hasattr(self, "anim_part_manifest"):
                self.anim_part_manifest.get_buffer().set_text(default_part_manifest(profile))
            if self.source_image_path:
                self.anim_rig_editor.set_rig(fit_template_to_image(self.source_image_path, profile))
            self._sync_animation_rig_json()

        def _sync_animation_rig_json(self):
            if hasattr(self, "anim_rig_editor") and hasattr(self, "anim_rig_json"):
                self.anim_rig_json.get_buffer().set_text(self.anim_rig_editor.get_rig_json())

        def _sync_mocap_rig_json(self):
            if hasattr(self, "mocap_rig_editor") and hasattr(self, "mocap_rig_json"):
                self.mocap_rig_json.get_buffer().set_text(self.mocap_rig_editor.get_rig_json())

        def _toggle_animation_rig_text(self, toggle):
            text_mode = toggle.get_active()
            self.anim_rig_editor.widget.set_visible(not text_mode)
            self.anim_rig_json.set_visible(text_mode)
            self.anim_apply_rig_json.set_visible(text_mode)
            if text_mode:
                self._sync_animation_rig_json()

        def _apply_animation_rig_json(self, _button):
            try:
                rig = parse_rig_json(self._text(self.anim_rig_json), self._dropdown_value(self.anim_rig))
                self.anim_rig_editor.set_rig(rig)
                self._sync_animation_rig_json()
                self.anim_rig_status.set_text("Advanced JSON applied to the visual rig.")
            except Exception as exc:
                self.anim_rig_status.set_text(f"Invalid rig JSON: {exc}")

        def _start_animation_auto_rig(self, _button):
            if not self.source_image_path:
                self._set_status("Choose a character image before auto-rigging.")
                return
            profile = self._dropdown_value(self.anim_rig)
            path = self.source_image_path
            def task(progress):
                from PIL import Image
                with Image.open(path) as opened:
                    image = opened.convert("RGBA")
                return auto_rig_from_image(image, profile, progress=lambda msg: progress(msg))
            def done(result):
                rig, report = result
                self.anim_rig_editor.set_rig(rig)
                self._sync_animation_rig_json()
                method = report.get("method", "auto-rig")
                warning = report.get("warning")
                self.anim_rig_status.set_text(
                    f"Auto-rig complete · {method} · {len(rig['nodes'])} joints" + (f" · {warning}" if warning else "")
                )
            self._start_background(task, done, "Auto-rigging source image…")

        def _toggle_mocap_rig_text(self, toggle):
            text_mode = toggle.get_active()
            self.mocap_rig_editor.widget.set_visible(not text_mode)
            self.mocap_rig_json.set_visible(text_mode)
            self.mocap_apply_rig_json.set_visible(text_mode)
            if text_mode:
                self._sync_mocap_rig_json()

        def _apply_mocap_rig_json(self, _button):
            try:
                rig = parse_rig_json(self._text(self.mocap_rig_json), "Humanoid")
                self.mocap_rig_editor.set_rig(rig)
                self._sync_mocap_rig_json()
                self.mocap_rig_status.set_text("Advanced JSON applied to the visual rig.")
            except Exception as exc:
                self.mocap_rig_status.set_text(f"Invalid rig JSON: {exc}")

        def _start_mocap_auto_rig(self, _button):
            if not self.mocap_sprite_path:
                self._set_status("Choose a character PNG before auto-rigging.")
                return
            path = self.mocap_sprite_path
            def task(progress):
                from PIL import Image
                with Image.open(path) as opened:
                    image = opened.convert("RGBA")
                return auto_rig_from_image(image, "Humanoid", progress=lambda msg: progress(msg))
            def done(result):
                rig, report = result
                self.mocap_rig_editor.set_rig(rig)
                self._sync_mocap_rig_json()
                warning = report.get("warning")
                self.mocap_rig_status.set_text(
                    f"Auto-rig complete · {report.get('method')} · {report.get('landmarks_used', len(rig['nodes']))} joints" + (f" · {warning}" if warning else "")
                )
            self._start_background(task, done, "Auto-rigging target character…")

        def _toggle_mount_seat_json(self, toggle):
            text_mode = toggle.get_active()
            self.mount_seat_editor.widget.set_visible(not text_mode)
            self.mount_seat_layout.set_visible(text_mode)
            self.mount_apply_seats_json.set_visible(text_mode)
            if text_mode:
                self.mount_seat_layout.get_buffer().set_text(self.mount_seat_editor.get_layout_json())

        def _apply_mount_seat_json(self, _button):
            try:
                layout = json.loads(self._text(self.mount_seat_layout))
                self.mount_seat_editor.set_layout(layout)
                self.mount_seat_layout.get_buffer().set_text(self.mount_seat_editor.get_layout_json())
                self._set_status("Seat layout applied to the visual editor.")
            except Exception as exc:
                self._set_status(f"Invalid seat layout JSON: {exc}")

        def _set_animation_image(self, path):
            self.source_image_path = path
            self.anim_file_label.set_text(path or "No image selected")
            for editor in (
                self.reconstruction_mask_editor, self.right_hand_editor,
                self.left_hand_editor, self.mount_foreground_editor,
            ):
                editor.set_image(path)
            if hasattr(self, "anim_rig_editor"):
                self.anim_rig_editor.set_image(path)
                self.anim_auto_rig_button.set_sensitive(bool(path))
                if path:
                    try:
                        self.anim_rig_editor.set_rig(fit_template_to_image(path, self._dropdown_value(self.anim_rig)))
                        self.anim_rig_status.set_text("Starter joints fitted to the visible image bounds. Select Auto-rig for landmark detection.")
                        self._sync_animation_rig_json()
                    except Exception as exc:
                        self.anim_rig_status.set_text(f"Could not fit starter rig: {exc}")
            if hasattr(self, "mount_seat_editor"):
                self.mount_seat_editor.set_image(path)

        def _set_primary_reference(self, path):
            self.primary_reference_path = path
            self.level_primary_label.set_text(path or "No primary reference selected")
            for editor in (self.terrain_mask_editor, self.hazard_mask_editor, self.level_normal_mask_editor):
                editor.set_image(path)

        def _set_prop_image(self, path):
            self.prop_image_path = path
            self.prop_file_label.set_text(path or "No weapon/tool selected")

        def _set_rider_images(self, paths):
            paths = [str(path) for path in (paths or []) if path]
            if len(paths) > 4:
                self._set_status("Mount mode supports up to four riders. Select four or fewer images.")
                return
            self.mount_rider_paths = paths
            names = ", ".join(Path(path).name for path in paths)
            self.rider_file_label.set_text(f"{len(paths)} rider(s): {names}" if paths else "No riders selected (upload 1–4)")
            if paths:
                self.mount_seat_editor.set_layout(default_mount_seat_layout(len(paths)))
            else:
                self.mount_seat_editor.set_layout(default_mount_seat_layout(1))
            self.mount_seat_layout.get_buffer().set_text(self.mount_seat_editor.get_layout_json())

        def _set_additional_references(self, paths):
            self.additional_reference_paths = paths or []
            self.level_more_label.set_text(f"{len(self.additional_reference_paths)} additional reference(s) selected")

        def _set_cache_folder(self, path):
            if path:
                self.settings_cache.set_text(path)

        def _set_status(self, text: str):
            self.global_status.set_text(text)

        def _set_progress(self, text: str, fraction: float | None = None):
            if text:
                self.global_status.set_text(text)
            if fraction is not None and 0 <= fraction <= 1:
                self.global_progress.set_fraction(fraction)
                self.global_progress.set_visible(True)

        def _start_background(self, task: Callable[[], Any], on_success: Callable[[Any], None], label: str):
            if self.busy:
                self._set_status("Another generation task is already running.")
                return
            self.busy = True
            self.global_progress.set_visible(True)
            self.global_progress.set_fraction(0.0)
            self.global_status.set_text(label)
            for name in ("anim_generate_button", "level_generate_button", "mocap_analyze_button", "mocap_export_button", "anim_auto_rig_button", "mocap_auto_rig_button"):
                widget = getattr(self, name, None)
                if widget is not None:
                    widget.set_sensitive(False)

            def progress(*args, **kwargs):
                number = next((float(x) for x in args if isinstance(x, (int, float))), None)
                desc = kwargs.get("desc")
                if not desc:
                    desc = next((x for x in args if isinstance(x, str)), label)
                GLib.idle_add(self._set_progress, str(desc), number)

            def worker():
                try:
                    result = task(progress)
                    GLib.idle_add(self._job_finished, True, result, on_success, None)
                except Exception as exc:
                    detail = f"{type(exc).__name__}: {exc}"
                    GLib.idle_add(self._job_finished, False, None, on_success, detail)

            threading.Thread(target=worker, name="sonar2d-generation", daemon=True).start()

        def _job_finished(self, ok, result, on_success, error):
            self.busy = False
            for name in ("anim_generate_button", "level_generate_button"):
                widget = getattr(self, name, None)
                if widget is not None:
                    widget.set_sensitive(True)
            self.mocap_analyze_button.set_sensitive(True)
            self.mocap_export_button.set_sensitive(bool(self.mocap_sprite_path and self.mocap_keyframes_path))
            if getattr(self, "anim_auto_rig_button", None) is not None:
                self.anim_auto_rig_button.set_sensitive(bool(self.source_image_path))
            if getattr(self, "mocap_auto_rig_button", None) is not None:
                self.mocap_auto_rig_button.set_sensitive(bool(self.mocap_sprite_path))
            self.global_progress.set_visible(False)
            self.global_progress.set_fraction(0.0)
            if ok:
                try:
                    on_success(result)
                except Exception as exc:
                    self._set_status(f"Task completed, but the result view failed: {exc}")
            else:
                self._set_status(f"Generation failed: {error}")
            self.refresh_overview()
            return GLib.SOURCE_REMOVE

        def _stop_gif_preview(self, key: str):
            state = self._gif_preview_states.pop(key, None)
            if not state:
                return
            timer_id = int(state.get("timer_id", 0) or 0)
            if timer_id:
                try:
                    GLib.source_remove(timer_id)
                except Exception:
                    pass
            preview_dir = state.get("preview_dir")
            if preview_dir:
                try:
                    shutil.rmtree(preview_dir, ignore_errors=True)
                except Exception:
                    pass

        def _advance_gif_preview(self, key: str):
            state = self._gif_preview_states.get(key)
            if not state or not state.get("frames"):
                return GLib.SOURCE_REMOVE
            frames = state["frames"]
            state["index"] = (int(state.get("index", 0)) + 1) % len(frames)
            path, duration = frames[state["index"]]
            try:
                state["picture"].set_filename(path)
            except Exception:
                self._stop_gif_preview(key)
                return GLib.SOURCE_REMOVE
            state["timer_id"] = GLib.timeout_add(
                max(20, min(2000, int(duration))), self._advance_gif_preview, key
            )
            return GLib.SOURCE_REMOVE

        def _set_gif_preview(self, key: str, gif_path, sheet_path, gif_picture, sheet_picture):
            """Play GIF frames in GTK and show the corresponding sheet beside it."""
            self._stop_gif_preview(key)
            if sheet_path and Path(sheet_path).is_file():
                sheet_picture.set_filename(str(sheet_path))
                sheet_picture.set_visible(True)
            else:
                sheet_picture.set_visible(False)
            if not gif_path or not Path(gif_path).is_file():
                gif_picture.set_visible(False)
                return
            try:
                from PIL import Image, ImageSequence
                preview_root = Path(os.environ.get("SONAR2D_GENERATOR_OUTPUT_DIR", str(Path.home() / ".local/share/sonar2d-generator/outputs"))) / "ui_previews" / f"gif_{key}_{uuid.uuid4().hex[:10]}"
                preview_root.mkdir(parents=True, exist_ok=True)
                frames = []
                with Image.open(gif_path) as opened:
                    for index, frame in enumerate(ImageSequence.Iterator(opened)):
                        rgba = frame.convert("RGBA")
                        frame_path = preview_root / f"frame_{index:04d}.png"
                        rgba.save(frame_path)
                        duration = int(frame.info.get("duration", opened.info.get("duration", 100)) or 100)
                        frames.append((str(frame_path), duration))
                if not frames:
                    raise ValueError("The exported GIF contained no frames.")
                self._gif_preview_states[key] = {
                    "frames": frames, "index": 0, "timer_id": 0,
                    "preview_dir": str(preview_root), "picture": gif_picture,
                }
                first_path, duration = frames[0]
                gif_picture.set_filename(first_path)
                gif_picture.set_visible(True)
                if len(frames) > 1:
                    self._gif_preview_states[key]["timer_id"] = GLib.timeout_add(
                        max(20, min(2000, int(duration))), self._advance_gif_preview, key
                    )
            except Exception as exc:
                gif_picture.set_visible(False)
                self._set_status(f"GIF preview could not be played in GTK ({type(exc).__name__}: {exc}); the GIF file remains exported.")

        def _set_animation_previews(self, gif_path, sheet_path):
            self._set_gif_preview("animation", gif_path, sheet_path, self.anim_preview, self.anim_sheet_preview)

        def _set_mocap_export_previews(self, gif_path, sheet_path):
            self._set_gif_preview(
                "mocap_export", gif_path, sheet_path,
                self.mocap_export_gif_picture, self.mocap_export_sheet_picture,
            )

        def _start_animation(self, _button):
            selected_mode = self._dropdown_value(self.anim_mode)
            if selected_mode == "Layered skeletal animation":
                if not self.manual_part_paths:
                    self._set_status("Upload the required transparent body-part PNGs first.")
                    return
                self._validate_animation_parts()
                if not self.anim_parts_preview.get_visible():
                    self._set_status("Fix the body-part validation errors before generating.")
                    return
            elif not self.source_image_path:
                self._set_status("Choose a start sprite first.")
                return
            options = {
                "subject_type": self._dropdown_value(self.anim_subject),
                "action": self._dropdown_value(self.anim_action),
                "animation_mode": selected_mode,
                "middle_image_path": self.ai_middle_keyframe_path if selected_mode == "AI image-to-video" else None,
                "final_image_path": self.ai_final_keyframe_path if selected_mode == "AI image-to-video" else None,
                "inference_steps": self.anim_ai_steps.get_value_as_int() if selected_mode == "AI image-to-video" else 30,
                "seed": self._seed_value(self.anim_ai_seed) if selected_mode == "AI image-to-video" else secrets.randbelow(2_147_483_648),
                "part_files": list(self.manual_part_paths),
                "part_manifest_text": self._text(self.anim_part_manifest),
                "rig_profile": self._dropdown_value(self.anim_rig),
                "loop_mode": self._dropdown_value(self.anim_loop),
                "frame_count": self.anim_frames.get_value_as_int(),
                "columns": self.anim_columns.get_value_as_int(),
                "fps": self.anim_fps.get_value_as_int(),
                "prompt": self._text(self.anim_prompt) if self._dropdown_value(self.anim_action) == "Custom" else "",
                "rig_json": self._text(self.anim_rig_json) if self.anim_rig_text_toggle.get_active() else self.anim_rig_editor.get_rig_json(),
                "create_normals": self.anim_normals.get_active(),
                "pixel_art_normals": self.anim_pixel_art.get_active(),
                "seamless_normal_maps": self.anim_seamless_normals.get_active(),
                "flip_green": self.anim_flip_green.get_active(),
                "normal_detail_strength": self.anim_normal_detail.get_value(),
                "normal_silhouette_strength": self.anim_normal_silhouette.get_value(),
                "temporal_normals": self.anim_temporal.get_active(),
                "remove_bg": self.anim_remove_bg.get_active(),
                "make_sound": self.anim_sound.get_active(),
                "reconstruct_missing_parts": self.reconstruct_enabled.get_active(),
                "reconstruction_mask": self.reconstruction_mask_editor.get_mask(),
                "reconstruction_prompt": self._text(self.reconstruction_prompt),
                "reconstruction_composite_mode": self._dropdown_value(self.reconstruction_composite),
                "reconstruction_steps": self.reconstruction_steps.get_value_as_int(),
                "reconstruction_seed": self._seed_value(self.reconstruction_seed),
                "prop_image_path": self.prop_image_path,
                "prop_handling": self._dropdown_value(self.prop_handling),
                "prop_grip_x": self.prop_grip_x.get_value(),
                "prop_grip_y": self.prop_grip_y.get_value(),
                "prop_secondary_grip_x": self.prop_grip2_x.get_value(),
                "prop_secondary_grip_y": self.prop_grip2_y.get_value(),
                "prop_scale": self.prop_scale.get_value(),
                "prop_angle": self.prop_angle.get_value(),
                "prop_opacity": self.prop_opacity.get_value(),
                "prop_over_character": self.prop_over_character.get_active(),
                "prop_remove_background": self.prop_remove_background.get_active(),
                "right_hand_mask": self.right_hand_editor.get_mask(),
                "left_hand_mask": self.left_hand_editor.get_mask(),
                "mount_rider_files": list(self.mount_rider_paths),
                "mount_seat_layout_json": self._text(self.mount_seat_layout) if self.mount_seat_text_toggle.get_active() else self.mount_seat_editor.get_layout_json(),
                "mount_rider_action": self._dropdown_value(self.mount_rider_action),
                "mount_foreground_mask": self.mount_foreground_editor.get_mask(),
            }

            def task(progress):
                source_path = None if selected_mode == "Layered skeletal animation" else self.source_image_path
                return _run_sprite_job(source_path, options, progress)

            def success(result):
                status, _gif, color_sheet, normal_sheet, mp4, audio, _pose, _cues, archive, *_rest = result
                self.anim_result.set_text(status)
                preview = _gif or color_sheet or mp4
                self.anim_preview_path.set_text(f"GIF: {_gif or 'not generated'}\nSprite sheet: {color_sheet or 'not generated'}\nArchive: {archive or 'not generated'}")
                self._set_animation_previews(_gif, color_sheet)
                self.last_output_path = archive
                self.anim_open_button.set_sensitive(bool(archive))
                self._set_status("Sprite animation export complete.")

            self._start_background(task, success, "Preparing sprite animation…")

        def _start_level(self, _button):
            if not self.primary_reference_path:
                self._set_status("Choose a primary biome/room reference first.")
                return
            options = {
                "room_count": self.level_rooms.get_value_as_int(),
                "target_engine": self._dropdown_value(self.level_engine),
                "seed": self._seed_value(self.level_seed),
                "biome_notes": self._text(self.level_notes),
                "generate_environment_art": self.level_art.get_active(),
                "art_strategy": self._dropdown_value(self.level_art_strategy),
                "auto_semantic_platforms": self.level_semantics.get_active(),
                "build_autotiles": self.level_autotiles.get_active(),
                "include_gameplay_logic": self.level_gameplay.get_active(),
                "default_dark_rooms": self.level_dark.get_active(),
                "enable_torch_light": self.level_torch.get_active(),
                "generate_selective_normals": self.level_normals.get_active(),
                "terrain_mask": self.terrain_mask_editor.get_mask(),
                "hazard_mask": self.hazard_mask_editor.get_mask(),
                "normal_map_mask": self.level_normal_mask_editor.get_mask(),
            }

            def task(_progress):
                return _run_level_job(self.primary_reference_path, list(self.additional_reference_paths), options)

            def success(result):
                status, preview, archive, validation = result
                self.level_result.set_text(status + "\n\nValidation:\n" + validation)
                self.level_preview.set_text(f"Preview: {preview}\nArchive: {archive}")
                if preview and Path(preview).is_file():
                    self.level_preview_picture.set_filename(str(preview))
                    self.level_preview_picture.set_visible(True)
                else:
                    self.level_preview_picture.set_visible(False)
                self.last_output_path = archive
                self.level_open_button.set_sensitive(bool(archive))
                self._set_status("Godot project export complete.")

            self._start_background(task, success, "Building the Godot world…")

        def _open_level_folder(self, _button):
            self._open_folder(_button, self.last_output_path)

        def refresh_overview(self):
            def worker():
                try:
                    info = get_system_info()
                    cache = get_cache_summary()
                    GLib.idle_add(self._show_overview, info, cache, None)
                except Exception as exc:
                    GLib.idle_add(self._show_overview, {}, {}, str(exc))
            threading.Thread(target=worker, name="sonar2d-system-scan", daemon=True).start()

        def _show_overview(self, info, cache, error):
            if error:
                self.overview_details.set_text(error)
                return GLib.SOURCE_REMOVE
            self.overview_compute.set_text(f"{info.get('active_device', 'Unknown')} · {info.get('device_mode', 'Auto')}")
            self.overview_memory.set_text(info.get("ram", "Unavailable"))
            self.overview_swap.set_text(info.get("swap", "Unavailable"))
            self.overview_cache.set_text(f"{cache.get('size_human', '0 B')} · {cache.get('model_count', 0)} models")
            self.overview_details.set_text(
                f"OS: {info.get('system')}\nPython: {info.get('python')}\nCPU: {info.get('cpu')} ({info.get('cpu_cores')} logical cores)\n"
                f"RAM: {info.get('ram')}\nSwap: {info.get('swap')}\nGPU: {info.get('gpu_name')}\nVRAM: {info.get('gpu_memory')}\n"
                f"GPU compute: {info.get('gpu_compute_status')}\nDisplay adapter: {info.get('intel_hardware')}\n"
                f"OpenCL image processing: {info.get('intel_opencl')}\nPyTorch XPU: {info.get('intel_pytorch_xpu')}\n"
                f"Model cache: {cache.get('hub_cache')}"
            )
            return GLib.SOURCE_REMOVE

        def refresh_models(self):
            def worker():
                try:
                    cache = get_cache_summary()
                    rows = list_cached_models()
                    GLib.idle_add(self._show_models, cache, rows, None)
                except Exception as exc:
                    GLib.idle_add(self._show_models, {}, [], str(exc))
            threading.Thread(target=worker, name="sonar2d-model-scan", daemon=True).start()

        def _show_models(self, cache, rows, error):
            child = self.model_list.get_first_child()
            while child:
                next_child = child.get_next_sibling()
                self.model_list.remove(child)
                child = next_child
            if error:
                self.model_cache_summary.set_text(f"Could not read model cache: {error}")
                return GLib.SOURCE_REMOVE
            self.model_cache_summary.set_text(
                f"Cache root: {cache.get('root')}\nHub cache: {cache.get('hub_cache')}\n"
                f"Total: {cache.get('size_human')} · Models: {cache.get('model_count')}"
            )
            if not rows:
                self.model_list.append(Gtk.Label(label="No downloaded models yet. Model weights download on first use.", xalign=0))
            else:
                for item in rows:
                    row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
                    name = Gtk.Label(label=item.get("model", "Unknown model"), xalign=0)
                    name.set_hexpand(True)
                    size = Gtk.Label(label=item.get("size", ""), xalign=1)
                    row.append(name)
                    row.append(size)
                    self.model_list.append(row)
            return GLib.SOURCE_REMOVE

        def _save_settings(self, _button):
            if self.busy:
                self.settings_status.set_text("Wait for the current generation to finish before changing runtime settings.")
                return
            try:
                values = set_runtime_preferences(
                    self._dropdown_value(self.settings_mode), self.settings_cache.get_text().strip()
                )
                _unload_loaded_models()
                self.settings_status.set_text(
                    f"Saved. New inference will use {values['compute_mode']} and cache at {values['cache_root']}. Loaded model objects were released."
                )
                self.refresh_overview()
                self.refresh_models()
            except Exception as exc:
                self.settings_status.set_text(f"Could not save settings: {exc}")

        def _clear_cache(self, _button):
            if self.busy:
                self._set_status("Wait for generation to finish before clearing the model cache.")
                return
            if not self.cache_confirm.get_active():
                self._set_status("Confirm cache deletion using the checkbox first.")
                return
            self.cache_confirm.set_active(False)

            def task(_progress):
                _unload_loaded_models()
                return clear_model_cache()

            def done(result):
                self._set_status(f"Cleared the dedicated Soñar2D cache: {result['hub_cache']}")
                self.refresh_models()

            self._start_background(task, done, "Clearing the dedicated model cache…")

        def _show_about(self, _button):
            if hasattr(Adw, "AboutWindow"):
                about = Adw.AboutWindow(
                    transient_for=self,
                    application_name=APP_NAME,
                    application_icon=APP_ID,
                    developer_name="STARFALLS STUDIOS",
                    version=APP_VERSION,
                    comments="Native GTK4/libadwaita desktop application for 2D game asset creation.",
                    website="https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator",
                )
                about.present()
            else:
                about = Gtk.AboutDialog(transient_for=self, modal=True)
                about.set_program_name(APP_NAME)
                about.set_version(APP_VERSION)
                about.set_comments("Native GTK4/libadwaita desktop application for 2D game asset creation.")
                about.set_website("https://github.com/STARFALLS-STUDIOS/Sonar2D-Generator")
                about.set_authors(["STARFALLS STUDIOS"])
                about.present()

    class Application(Adw.Application):
        def __init__(self):
            super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
            self.window = None

        def do_activate(self):
            if self.window is None:
                self.window = NativeWindow(self)
            self.window.present()

    app = Application()
    return int(app.run(None))


if __name__ == "__main__":  # pragma: no cover - desktop entry point
    raise SystemExit(main())
