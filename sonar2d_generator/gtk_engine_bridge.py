# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS

"""Small GTK-friendly adapter for the shared engine visibility contract.

This module intentionally does not import GI/GTK. It can be unit-tested on
headless Linux and reused by the Gradio and native frontends.
"""
from __future__ import annotations

from typing import Any, Mapping

from .engine_contracts import get_engine_ui_state, validate_engine_inputs


def apply_engine_visibility(engine: str, widgets: Mapping[str, Any]) -> dict[str, Any]:
    """Apply engine visibility to widgets exposing ``set_visible(bool)``.

    Unknown widget keys are ignored so a frontend can implement only a subset
    of controls while sharing the same engine contract.
    """
    state = get_engine_ui_state(engine)
    for key, widget in widgets.items():
        if key not in state["visible"] or widget is None:
            continue
        setter = getattr(widget, "set_visible", None)
        if not callable(setter):
            raise TypeError(f"Widget '{key}' does not provide set_visible(bool).")
        setter(bool(state["visible"][key]))
    return state


def validate_gtk_engine_form(engine: str, values: Mapping[str, Any]) -> None:
    """Validate a native frontend form using the same rules as Gradio."""
    validate_engine_inputs(engine, values)
