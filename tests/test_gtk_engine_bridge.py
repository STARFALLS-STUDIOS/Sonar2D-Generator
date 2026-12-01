# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

import pytest

from sonar2d_generator.gtk_engine_bridge import apply_engine_visibility, validate_gtk_engine_form


class FakeWidget:
    def __init__(self):
        self.visible = None

    def set_visible(self, value):
        self.visible = bool(value)


def test_gtk_bridge_uses_shared_layered_visibility_contract():
    widgets = {name: FakeWidget() for name in ("start_sprite", "part_uploads", "part_manifest", "part_preview", "ai_settings")}
    state = apply_engine_visibility("Layered skeletal animation", widgets)
    assert widgets["start_sprite"].visible is False
    assert widgets["part_uploads"].visible is True
    assert widgets["part_manifest"].visible is True
    assert widgets["part_preview"].visible is True
    assert widgets["ai_settings"].visible is False
    assert state["engine"] == "Layered skeletal animation"


def test_gtk_form_validation_matches_shared_contract():
    with pytest.raises(ValueError, match="transparent PNG body parts"):
        validate_gtk_engine_form("Layered skeletal animation", {})
    validate_gtk_engine_form("AI image-to-video", {"start_sprite": "hero.png"})


def test_gtk_bridge_rejects_widget_without_set_visible():
    with pytest.raises(TypeError, match="set_visible"):
        apply_engine_visibility("AI image-to-video", {"start_sprite": object()})


def test_gtk_visibility_contract_hides_irrelevant_form_fields():
    keys = (
        "start_sprite", "subject_type", "action", "prompt", "part_uploads",
        "background_removal", "reconstruction", "ai_settings", "anatomy",
        "rig_editor", "prop_settings", "mount_settings",
    )
    widgets = {name: FakeWidget() for name in keys}
    apply_engine_visibility("Layered skeletal animation", widgets)
    assert widgets["start_sprite"].visible is False
    assert widgets["subject_type"].visible is False
    assert widgets["action"].visible is True
    assert widgets["prompt"].visible is True
    assert widgets["part_uploads"].visible is True
    assert widgets["background_removal"].visible is False
    assert widgets["reconstruction"].visible is False
    assert widgets["ai_settings"].visible is False
    assert widgets["prop_settings"].visible is True

    apply_engine_visibility("Mount / multi-rider composition", widgets)
    assert widgets["start_sprite"].visible is True
    assert widgets["anatomy"].visible is True
    assert widgets["rig_editor"].visible is True
    assert widgets["mount_settings"].visible is True
    assert widgets["part_uploads"].visible is False
    assert widgets["prop_settings"].visible is False
