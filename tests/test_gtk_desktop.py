from __future__ import annotations

from pathlib import Path

import pytest

from sonar2d_generator.gtk_app import (
    APP_VERSION,
    GENERATION_MODES,
    LEVEL_ENGINES,
    build_level_forge_kwargs,
    build_sprite_generation_kwargs,
)
from sonar2d_generator.prompts import ACTIONS, SUBJECT_TYPES

ROOT = Path(__file__).resolve().parents[1]


class FakeImage:
    def convert(self, mode):
        assert mode == "RGBA"
        return self


def test_native_gtk_release_version_is_current():
    assert APP_VERSION == "0.24.2"
    assert 'version = "0.24.2"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '__version__ = "0.24.2"' in (ROOT / "sonar2d_generator" / "__init__.py").read_text(encoding="utf-8")


def test_native_sprite_form_maps_to_existing_generation_pipeline():
    options = {
        "subject_type": "Non-humanoid creature",
        "action": "Run / fast locomotion",
        "animation_mode": "Pose-guided 2D rig",
        "rig_profile": "Quadruped",
        "frame_count": 20,
        "columns": 5,
        "fps": 12,
        "prompt": "A six-legged alien creature runs through blue bamboo.",
        "rig_json": '{"profile":"Quadruped","root":"torso","nodes":[{"name":"torso","parent":null,"x":0.5,"y":0.5,"role":"root"}]}',
        "create_normals": True,
        "temporal_normals": True,
        "flip_green": True,
        "pixel_art_normals": True,
        "seamless_normal_maps": True,
        "normal_detail_strength": 0.7,
        "normal_silhouette_strength": 0.9,
        "make_sound": False,
    }
    kwargs = build_sprite_generation_kwargs(FakeImage(), options, progress=lambda *_a, **_k: None)
    assert kwargs["image"] is not None
    assert kwargs["subject_type"] == "Non-humanoid creature"
    assert kwargs["action"] == "Run / fast locomotion"
    assert kwargs["animation_mode"] in GENERATION_MODES
    assert kwargs["rig_profile"] == "Quadruped"
    assert kwargs["num_frames"] == 20
    assert kwargs["columns"] == 5
    assert kwargs["width"] % 8 == kwargs["height"] % 8 == 0
    assert kwargs["create_normals"] is True
    assert kwargs["flip_green"] is True
    assert kwargs["pixel_art_normals"] is True
    assert kwargs["seamless_normal_maps"] is True
    assert kwargs["normal_detail_strength"] == 0.7
    assert kwargs["normal_silhouette_strength"] == 0.9
    assert kwargs["rig_json_text"].startswith('{"profile":"Quadruped"')
    assert "progress" in kwargs


def test_native_sprite_form_rejects_invalid_values():
    with pytest.raises(ValueError):
        build_sprite_generation_kwargs(None, {})
    with pytest.raises(ValueError):
        build_sprite_generation_kwargs(FakeImage(), {"action": "not an action"})
    with pytest.raises(ValueError):
        build_sprite_generation_kwargs(FakeImage(), {"frame_count": 99})


def test_native_level_form_maps_multi_reference_project_settings():
    kwargs = build_level_forge_kwargs(
        FakeImage(), ["room-2.png", "room-3.png"],
        {
            "room_count": 24,
            "target_engine": "Godot 4.x (4.3+)",
            "biome_notes": "A dark underground blue-bamboo ecosystem.",
            "generate_environment_art": True,
            "art_strategy": "Connected AI room extension",
            "auto_semantic_platforms": False,
            "build_autotiles": True,
            "include_gameplay_logic": True,
            "default_dark_rooms": True,
            "enable_torch_light": True,
            "generate_selective_normals": True,
        },
    )
    assert kwargs["additional_reference_files"] == ["room-2.png", "room-3.png"]
    assert kwargs["target_room_count"] == 24
    assert kwargs["target_engine"] == LEVEL_ENGINES[-1]
    assert kwargs["generate_environment_art"] is True
    assert kwargs["art_strategy"] == "Connected AI room extension"
    assert kwargs["art_strength"] == 0.86
    assert kwargs["auto_semantic_platforms"] is False
    assert kwargs["build_autotiles"] is True
    assert kwargs["default_dark_rooms"] is True
    assert kwargs["generate_selective_normals"] is True


def test_native_level_form_enforces_64_reference_and_room_limits():
    with pytest.raises(ValueError):
        build_level_forge_kwargs(FakeImage(), [], {"room_count": 65})
    with pytest.raises(ValueError):
        build_level_forge_kwargs(FakeImage(), [f"{i}.png" for i in range(64)], {})


def test_gtk_app_does_not_import_gi_until_launch():
    # Importing helper functions should work on CI/headless systems without GTK installed.
    import sys
    assert callable(build_sprite_generation_kwargs)
    assert "gi" not in sys.modules


def test_desktop_launcher_is_native_and_gradio_is_not_embedded():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'gi.require_version("Gtk", "4.0")' in source
    assert 'gi.require_version("Adw", "1")' in source
    assert "from app import run_generation" in source
    assert "from app import run_level_forge" in source
    assert "WebView" not in source and "webview" not in source.lower()
    launcher = (ROOT / "launch_gtk.py").read_text(encoding="utf-8")
    assert 'SONAR2D_SKIP_GRADIO_UI"] = "1"' in launcher


def test_desktop_entry_and_installer_are_included():
    desktop = ROOT / "share" / "applications" / "com.starfallsstudios.Sonar2DGenerator.desktop"
    icon = ROOT / "share" / "icons" / "hicolor" / "scalable" / "apps" / "com.starfallsstudios.Sonar2DGenerator.svg"
    assert desktop.is_file() and icon.is_file()
    assert "sonar2d-generator" in desktop.read_text(encoding="utf-8")
    assert (ROOT / "install_desktop.sh").is_file()

def test_native_local_mode_skips_building_the_gradio_interface(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env["SONAR2D_LOCAL_MODE"] = "1"
    env["SONAR2D_SKIP_GRADIO_UI"] = "1"
    env["SONAR2D_MODEL_CACHE_DIR"] = str(tmp_path / "cache")
    env["SONAR2D_SETTINGS_FILE"] = str(tmp_path / "settings.json")
    result = subprocess.run(
        [sys.executable, "-c", "import app; assert app.demo is None; assert callable(app.run_generation); import sonar2d_generator.gtk_app"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_desktop_installer_uses_the_active_python_and_creates_user_entry(tmp_path):
    import os
    import subprocess
    import sys

    home = tmp_path / "home"
    env = os.environ.copy()
    env["HOME"] = str(home)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "install_desktop_entry.py")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    desktop = home / ".local/share/applications/com.starfallsstudios.Sonar2DGenerator.desktop"
    icon = home / ".local/share/icons/hicolor/scalable/apps/com.starfallsstudios.Sonar2DGenerator.svg"
    text = desktop.read_text(encoding="utf-8")
    assert f'"{sys.executable}"' in text
    assert 'Exec=' in text and 'launch_gtk.py' in text
    assert icon.is_file()

def test_installed_gtk_console_command_uses_local_bootstrap():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'sonar2d-gtk = "launch_gtk:main"' in pyproject
    launcher = (ROOT / "launch_gtk.py").read_text(encoding="utf-8")
    assert 'SONAR2D_LOCAL_MODE"] = "1"' in launcher
    assert 'SONAR2D_SKIP_GRADIO_UI"] = "1"' in launcher
    assert "configure_model_cache()" in launcher



def test_native_sprite_form_passes_reconstruction_and_hand_cutout_masks():
    from PIL import Image
    painted = Image.new("L", (48, 64), 255)
    options = {
        "reconstruct_missing_parts": True,
        "reconstruction_mask": painted,
        "reconstruction_prompt": "A missing forearm with a leather glove",
        "reconstruction_composite_mode": "Replace masked region",
        "reconstruction_steps": 30,
        "reconstruction_seed": 99,
        "prop_handling": "Two-handed grip",
        "prop_grip_x": .2,
        "prop_grip_y": .4,
        "prop_secondary_grip_x": .8,
        "prop_secondary_grip_y": .6,
        "prop_scale": 1.2,
        "prop_angle": 15,
        "prop_opacity": .85,
        "prop_over_character": True,
        "prop_remove_background": False,
        "right_hand_mask": painted,
        "left_hand_mask": Image.new("L", (48, 64), 128),
        "mount_rider_files": ["rider-a.png", "rider-b.png"],
        "mount_seat_layout_json": '{"seats": []}',
        "mount_rider_action": "Mounted melee attack",
        "mount_foreground_mask": painted,
    }
    kwargs = build_sprite_generation_kwargs(FakeImage(), options)
    assert kwargs["reconstruct_missing_parts"] is True
    assert kwargs["reconstruction_editor_value"] is painted
    assert kwargs["reconstruction_prompt"].startswith("A missing")
    assert kwargs["reconstruction_steps"] == 30
    assert kwargs["prop_handling"] == "Two-handed grip"
    assert kwargs["right_hand_mask_editor"] is painted
    assert kwargs["left_hand_mask_editor"] is options["left_hand_mask"]
    assert kwargs["mount_rider_files"] == ["rider-a.png", "rider-b.png"]
    assert kwargs["mount_foreground_editor"] is painted


def test_native_level_form_passes_all_three_painted_masks():
    from PIL import Image
    terrain = Image.new("L", (96, 54), 255)
    hazards = Image.new("L", (96, 54), 96)
    normals = Image.new("L", (96, 54), 32)
    kwargs = build_level_forge_kwargs(FakeImage(), [], {
        "terrain_mask": terrain,
        "hazard_mask": hazards,
        "normal_map_mask": normals,
    })
    assert kwargs["terrain_mask_editor"] is terrain
    assert kwargs["hazard_mask_editor"] is hazards
    assert kwargs["normal_map_mask_editor"] is normals


def test_gtk_ui_contains_native_reconstruction_weapon_mount_and_level_mask_editors():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'Gtk, "Missing-part mask"' in source
    assert 'Gtk, "Right-hand foreground cutout"' in source
    assert 'Gtk, "Left-hand foreground cutout"' in source
    assert 'Gtk, "Mount foreground occluder"' in source
    assert 'Gtk, "Terrain / platform mask"' in source
    assert 'Gtk, "Hazard mask"' in source
    assert 'Gtk, "Selective normal-map mask"' in source
    assert '"right_hand_mask_editor": options.get("right_hand_mask")' in source
    assert '"normal_map_mask_editor": options.get("normal_map_mask")' in source


def test_readme_and_gtk_guide_document_native_mask_editors():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    guide = (ROOT / "docs" / "GTK_DESKTOP.md").read_text(encoding="utf-8")
    for phrase in (
        "editable AI reconstruction mask",
        "right- and left-hand foreground cutout painters",
        "mount foreground occluder painter",
        "terrain/platforms, hazards, and selective normal-map regions",
    ):
        assert phrase in readme
    for phrase in (
        "AI hidden-part reconstruction mask",
        "Foreground hand cutouts",
        "Mounts and riders",
        "Level Forge masks",
    ):
        assert phrase in guide
    assert "remain in the full Gradio browser workflow" not in guide
    assert "not yet ported" not in readme


def test_overview_reports_swap_memory():
    from sonar2d_generator.runtime import get_system_info
    info = get_system_info()
    assert "swap" in info
    assert isinstance(info["swap"], str)


def test_gtk_requires_pycairo_converter_support():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert "import cairo" in source
    control = (ROOT / "packaging/linux/DEBIAN/control").read_text(encoding="utf-8")
    assert "python3-gi-cairo" in control


def test_sidebar_does_not_show_studio_branding():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'brand.append(Gtk.Label(label="STARFALLS STUDIOS"' not in source


def test_overview_metrics_wrap_in_two_columns():
    from sonar2d_generator.gtk_app import OVERVIEW_METRIC_COLUMNS, overview_metric_grid_position

    assert OVERVIEW_METRIC_COLUMNS == 2
    assert [overview_metric_grid_position(i) for i in range(4)] == [
        (0, 0), (1, 0), (0, 1), (1, 1)
    ]
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert "value.set_wrap_mode(Pango.WrapMode.WORD_CHAR)" in source
    assert "value.set_max_width_chars(24)" in source
    assert "self.overview_details.set_wrap_mode(Pango.WrapMode.WORD_CHAR)" in source
    assert "self.overview_details.set_max_width_chars(72)" in source
    assert "cards.attach(card, column, row, 1, 1)" in source
    assert "cards.attach(card, idx, 0, 1, 1)" not in source


def test_sidebar_restores_product_wordmark_without_company_copy():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'brand_name = Gtk.Label(label=APP_NAME, xalign=0)' in source
    assert 'brand.append(Gtk.Label(label="STARFALLS STUDIOS"' not in source
    assert 'Gtk.Label(label="2D game asset studio"' not in source


def test_animation_prompt_only_appears_for_custom_preset():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'self.anim_prompt_wrap.set_visible(self._dropdown_value(self.anim_action) == "Custom")' in source
    assert 'self.anim_prompt_wrap.set_visible(is_custom)' in source
    assert 'self._dropdown_value(self.anim_action) == "Custom" else ""' in source


def test_default_gtk_layout_hides_raw_json_and_collapses_specialist_panels():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'self.anim_rig_json.set_visible(False)' in source
    assert 'self.mocap_rig_json.set_visible(False)' in source
    assert 'self.mount_seat_layout.set_visible(False)' in source
    assert 'self.reconstruction_expander.set_expanded(False)' in source
    assert 'self.props_expander.set_expanded(False)' in source
    assert 'self.mount_expander.set_expanded(False)' in source
    assert 'tracking_expander.set_expanded(False)' in source


def test_visual_rig_coordinates_are_used_by_animation_and_motion_capture():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'self.anim_rig_editor.get_rig_json()' in source
    assert 'self.mocap_rig_editor.get_rig_json()' in source
    assert 'self.mount_seat_editor.get_layout_json()' in source


def test_overview_is_explicitly_selected_on_application_startup():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert 'self.nav.select_row(self._nav_rows["overview"])' in source
    assert 'self.stack.set_visible_child_name("overview")' in source
    assert 'self._nav_rows[name] = row' in source


def test_mount_workflow_explains_source_image_and_uses_visual_seat_positions():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    assert "Choose the mount illustration as the Source artwork above" in source
    assert 'self.mount_seat_editor = GTKSeatEditor' in source


def test_mocap_ai_controls_are_forwarded_into_wan_control_generation(tmp_path, monkeypatch):
    import json
    from PIL import Image
    import app
    import sonar2d_generator.gtk_app as gtk_app
    import sonar2d_generator.mocap_control as mocap_control
    from sonar2d_generator.rigs import default_rig

    character = tmp_path / "character.png"
    Image.new("RGBA", (64, 96), (20, 80, 160, 255)).save(character)
    keyframes = tmp_path / "capture.json"
    keyframes.write_text(json.dumps({
        "schema": "sonar2d.motion-capture.keyframes.v1",
        "frame_count": 4,
        "keyframes": [
            {"frame": 0, "angles": {"left_hip": 0}, "root_offset": [0, 0]},
            {"frame": 3, "angles": {"left_hip": 15}, "root_offset": [0.01, 0]},
        ],
    }), encoding="utf-8")
    monkeypatch.setattr(app, "OUTPUTS", tmp_path / "outputs")
    captured = {}

    def fake_pose_video(rig, pose_data, output_path, **kwargs):
        output_path.write_bytes(b"test pose guide")
        captured["pose_data"] = pose_data
        captured["pose_video_options"] = kwargs
        return output_path

    def fake_generation(**kwargs):
        captured["generation"] = kwargs
        return ("ok",)

    monkeypatch.setattr(mocap_control, "write_pose_control_video", fake_pose_video)
    monkeypatch.setattr(app, "run_generation", fake_generation)
    result = gtk_app._run_motion_capture_sprite_job(
        str(character), str(keyframes), json.dumps(default_rig("Humanoid")),
        4, 12, False, lambda *_a, **_k: None,
        output_engine="AI pose-guided (Wan Control)", loop_mode="Loop",
        correct_loop=True, loop_blend_frames=5, ai_prompt="keep the cape",
        ai_negative_prompt="no extra limbs", inference_steps=35, seed=77,
        guidance_scale=6.5,
    )
    assert result == ("ok",)
    generation = captured["generation"]
    assert generation["animation_mode"] == "AI image-to-video"
    assert generation["guidance_scale"] == 6.5
    assert generation["negative_prompt"] == "no extra limbs"
    assert generation["inference_steps"] == 35
    assert generation["seed"] == 77
    assert Path(generation["pose_control_video_path"]).is_file()


def test_mocap_ai_specific_controls_are_dynamic_in_both_frontends():
    gtk_source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'notify::selected", self._on_mocap_output_engine_changed' in gtk_source
    assert 'self.mocap_ai_options_box.set_visible(is_ai)' in gtk_source
    assert 'with gr.Group(visible=False) as mocap_ai_settings_group' in app_source
    assert 'mocap_output_engine.change(' in app_source

def test_v0242_seed_fields_are_blank_and_random_when_omitted():
    gtk = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def _seed_entry(" in gtk
    assert "return secrets.randbelow(2_147_483_648)" in gtk
    assert "self.anim_ai_seed = self._seed_entry()" in gtk
    assert "self.reconstruction_seed = self._seed_entry()" in gtk
    assert "self.mocap_ai_seed = self._seed_entry()" in gtk
    assert "self.level_seed = self._seed_entry()" in gtk
    assert "def resolve_generation_seed(value, label: str = \"Seed\")" in app
    assert "value=\"\", label=\"Seed (AI mode)\"" in app
    assert "value=\"\", label=\"Reconstruction seed\"" in app
    assert "value=\"\", label=\"Biome generation seed\"" in app
    assert "value=\"\", label=\"AI seed\"" in app


def test_v0242_overview_has_no_contextual_info_buttons():
    source = (ROOT / "sonar2d_generator" / "gtk_app.py").read_text(encoding="utf-8")
    overview = source[source.index("def _overview_page"):source.index("def _animation_page")] if "def _animation_page" in source else source[source.index("def _overview_page"):source.index("def _animation") if "def _animation" in source else source.index("def _level_page")]
    assert "_info_button" not in overview

