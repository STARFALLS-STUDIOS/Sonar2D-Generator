# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

"""Shared, front-end-neutral contracts for Soñar2D animation engines.

GTK and Gradio should consume this table rather than maintaining separate,
hand-written show/hide rules and upload validation. UI state is returned as
plain data so it can be rendered by any desktop or web frontend.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class AnimationEngineSpec:
    name: str
    description: str
    required_inputs: tuple[str, ...]
    optional_inputs: tuple[str, ...]
    visible_controls: tuple[str, ...]
    model_backed: bool = False

    def ui_state(self) -> dict[str, Any]:
        visible = set(self.visible_controls)
        controls = sorted({
            "start_sprite", "middle_keyframe", "final_keyframe", "part_uploads",
            "part_manifest", "part_status", "part_preview", "anatomy", "rig_editor", "custom_pose",
            "action", "subject_type", "prompt", "reconstruction",
            "camera_view", "negative_prompt", "background_key", "background_removal",
            "ai_settings", "loop_settings", "foliage_settings", "mount_uploads",
            "mount_settings", "prop_settings", "normal_maps", "audio_settings",
            "export_settings",
        })
        return {
            "engine": self.name,
            "description": self.description,
            "required_inputs": list(self.required_inputs),
            "optional_inputs": list(self.optional_inputs),
            "visible": {name: name in visible for name in controls},
            "model_backed": self.model_backed,
        }


ENGINE_SPECS: dict[str, AnimationEngineSpec] = {
    "AI image-to-video": AnimationEngineSpec(
        name="AI image-to-video",
        description="One start sprite with optional middle and final keyframes; local open-weight video inference.",
        required_inputs=("start_sprite",),
        optional_inputs=("middle_keyframe", "final_keyframe"),
        visible_controls=("start_sprite", "middle_keyframe", "final_keyframe", "action", "subject_type", "prompt", "camera_view",
                          "negative_prompt", "background_key", "background_removal", "reconstruction", "ai_settings",
                          "loop_settings", "normal_maps", "audio_settings", "export_settings"),
        model_backed=True,
    ),
    "Layered skeletal animation": AnimationEngineSpec(
        name="Layered skeletal animation",
        description="Artist-supplied transparent PNGs for every independently moving body part.",
        required_inputs=("part_uploads",),
        optional_inputs=("part_manifest", "prop_settings"),
        visible_controls=("part_uploads", "part_manifest", "part_status", "part_preview", "anatomy", "rig_editor", "custom_pose",
                          "action", "prompt", "prop_settings", "loop_settings", "normal_maps", "audio_settings", "export_settings"),
    ),
    "Pose-guided 2D rig": AnimationEngineSpec(
        name="Pose-guided 2D rig",
        description="One source sprite; Soñar2D reconstructs layers and applies automatic skeletal skinning.",
        required_inputs=("start_sprite",),
        optional_inputs=("rig_editor", "custom_pose"),
        visible_controls=("start_sprite", "anatomy", "rig_editor", "custom_pose", "action", "prompt",
                          "background_removal", "reconstruction", "loop_settings", "prop_settings", "normal_maps", "audio_settings", "export_settings"),
    ),
    "Grass / foliage wind simulation": AnimationEngineSpec(
        name="Grass / foliage wind simulation",
        description="One isolated plant sprite with a pinned root and procedural wind motion.",
        required_inputs=("start_sprite",),
        optional_inputs=(),
        visible_controls=("start_sprite", "background_removal", "foliage_settings", "loop_settings", "normal_maps", "audio_settings", "export_settings"),
    ),
    "Mount / multi-rider composition": AnimationEngineSpec(
        name="Mount / multi-rider composition",
        description="One mount sprite plus one to four rider assets and seat anchors.",
        required_inputs=("start_sprite", "mount_uploads"),
        optional_inputs=("mount_settings", "rig_editor"),
        visible_controls=("start_sprite", "background_removal", "action", "prompt", "anatomy", "rig_editor", "mount_uploads", "mount_settings",
                          "loop_settings", "normal_maps", "audio_settings", "export_settings"),
    ),
}


def get_engine_spec(engine: str) -> AnimationEngineSpec:
    try:
        return ENGINE_SPECS[engine]
    except KeyError as exc:
        raise ValueError(f"Unknown animation engine: {engine!r}. Available: {', '.join(ENGINE_SPECS)}") from exc


def get_engine_ui_state(engine: str) -> dict[str, Any]:
    return get_engine_spec(engine).ui_state()


def validate_engine_inputs(engine: str, inputs: Mapping[str, Any]) -> None:
    """Validate inputs shared by all UI frontends before creating a job folder."""
    spec = get_engine_spec(engine)
    missing = [name for name in spec.required_inputs if not inputs.get(name)]
    if missing:
        friendly = {
            "start_sprite": "a start sprite",
            "part_uploads": "all required transparent PNG body parts (or one ZIP)",
            "mount_uploads": "between one and four rider image files",
        }
        labels = [friendly.get(name, name.replace("_", " ")) for name in missing]
        raise ValueError(f"{spec.name} requires {', '.join(labels)}.")
    if engine == "Mount / multi-rider composition":
        riders = inputs.get("mount_uploads")
        if not isinstance(riders, (list, tuple)) or not 1 <= len([item for item in riders if item]) <= 4:
            raise ValueError("Mount / multi-rider composition requires between one and four rider images.")
