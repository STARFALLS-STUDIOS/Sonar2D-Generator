"""GNOME-inspired local dashboard panel for the Gradio studio."""
from __future__ import annotations

import json
import os
from typing import Any

import gradio as gr

from sonar2d_generator.runtime import (
    clear_model_cache,
    get_cache_summary,
    get_compute_mode,
    get_available_compute_modes,
    get_system_info,
    get_cache_root,
    set_runtime_preferences,
)


def _unload_all_models() -> None:
    """Release loaded model objects before applying new runtime preferences."""
    unloaders = (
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
            # One unavailable optional backend should not prevent other models unloading.
            continue


def _system_markdown() -> str:
    info = get_system_info()
    return "\n".join([
        f"**System:** {info['system']}  ·  **Python:** {info['python']}",
        f"**CPU:** {info['cpu']} ({info['cpu_cores']} logical cores)",
        f"**RAM:** {info['ram']}",
        f"**Selected mode:** {info['device_mode']}  ·  **Active device:** {info['active_device']}",
        f"**GPU:** {info['gpu_name']}  ·  **VRAM:** {info['gpu_memory']}",
    ])


def _cache_markdown() -> str:
    data = get_cache_summary()
    if not data["models"]:
        inventory = "No model weights cached yet. Models are downloaded on first use."
    else:
        inventory = "\n".join(f"- `{row['model']}` · {row['size']}" for row in data["models"])
    return (
        f"**Cache size:** {data['size_human']}  ·  **Cached model repositories:** {data['model_count']}\n\n"
        f"**Cache folder:** `{data['hub_cache']}`\n\n{inventory}"
    )


def refresh_dashboard() -> tuple[str, str, str]:
    return _system_markdown(), _cache_markdown(), f"Cache folder: {get_cache_root()}"


def apply_dashboard_settings(mode: str, cache_root: str) -> tuple[str, str, str]:
    try:
        selected = set_runtime_preferences(mode, cache_root)
        _unload_all_models()
        return (
            _system_markdown(),
            _cache_markdown(),
            f"Saved. Compute mode: {selected['compute_mode']}. New model loads will use {selected['cache_root']}. "
            "Any loaded models were released so the next run uses these settings.",
        )
    except Exception as exc:
        return _system_markdown(), _cache_markdown(), f"Settings were not applied: {exc}"


def clear_dashboard_cache(confirmed: bool) -> tuple[str, str]:
    if not confirmed:
        return _cache_markdown(), "Select the confirmation checkbox before clearing cached weights."
    try:
        _unload_all_models()
        data = clear_model_cache()
        return _cache_markdown(), f"Cleared the dedicated Hugging Face cache ({data['hub_cache']})."
    except Exception as exc:
        return _cache_markdown(), f"Could not clear cache: {exc}"


LOCAL_CSS = """
:root { --s2d-bg: #f6f5f4; --s2d-surface: #ffffff; --s2d-border: #deddda; --s2d-text: #241f31; --s2d-accent: #3584e4; }
body, .gradio-container { background: var(--s2d-bg) !important; }
.gradio-container { max-width: 1500px !important; }
#s2d-local-shell { border: 1px solid var(--s2d-border); border-radius: 18px; background: var(--s2d-surface); padding: 18px 22px; box-shadow: 0 2px 12px rgba(0,0,0,.045); }
#s2d-local-header { display:flex; align-items:center; gap:14px; }
#s2d-local-icon { width:48px; height:48px; border-radius:14px; display:grid; place-items:center; color:white; background:linear-gradient(145deg,#3584e4,#1c71d8); font-size:26px; font-weight:700; }
#s2d-local-title { font-size:22px; font-weight:700; color:var(--s2d-text); margin:0; }
#s2d-local-subtitle { color:#77767b; margin-top:2px; font-size:13px; }
#s2d-local-pill { margin-left:auto; border:1px solid #8ff0a4; background:#e4fbe8; color:#176b2c; border-radius:999px; padding:6px 12px; font-size:12px; font-weight:650; }
.s2d-card { border:1px solid var(--s2d-border); border-radius:14px; padding:14px 16px; background:var(--s2d-surface); }
.s2d-card h3 { margin-top:0 !important; }
#s2d-local-links a { color:var(--s2d-accent); text-decoration:none; margin-right:18px; font-size:13px; font-weight:600; }
#s2d-local-links a:hover { text-decoration:underline; }
button.primary { background:#3584e4 !important; }
@media (prefers-color-scheme: dark) {
 :root { --s2d-bg:#242424; --s2d-surface:#303030; --s2d-border:#4a4a4a; --s2d-text:#f6f5f4; }
 #s2d-local-subtitle { color:#c0bfbc; }
 #s2d-local-pill { background:#173d23; color:#8ff0a4; border-color:#28623a; }
}
"""


def build_local_dashboard_panel() -> None:
    """Insert dashboard widgets above the existing animation and Level Forge UI."""
    gr.HTML(
        """<div id="s2d-local-shell">
          <div id="s2d-local-header">
            <div id="s2d-local-icon">S</div>
            <div><div id="s2d-local-title">Soñar2D Generator</div>
              <div id="s2d-local-subtitle">STARFALLS STUDIOS · Local workspace</div></div>
            <div id="s2d-local-pill">LOCAL SESSION</div>
          </div>
          <div id="s2d-local-links" style="margin-top:18px">
            <a href="#local-runtime">Overview & runtime</a>
            <a href="#local-model-cache">Model cache</a>
            <a href="#animation-studio">Animation Studio</a>
            <a href="#level-forge">Level Forge</a>
          </div>
        </div>"""
    )
    gr.Markdown("## Overview", elem_id="local-runtime")
    with gr.Row():
        with gr.Column(scale=3):
            system_info = gr.Markdown(_system_markdown(), elem_classes=["s2d-card"])
        with gr.Column(scale=2):
            gr.Markdown(
                "### Local mode\n"
                "The studio runs on this computer. Model weights are kept in a persistent cache. "
                "CPU is supported as a fallback, but diffusion/video models can be very slow and may need substantial RAM."
            , elem_classes=["s2d-card"])
    with gr.Row():
        compute_mode = gr.Dropdown(
            choices=list(get_available_compute_modes(refresh=True)), value=get_compute_mode(),
            label="Inference device", info="Intel OpenCL appears only when a working Intel GPU context is detected; Intel HD 4400 remains CPU for PyTorch inference.",
        )
        cache_root = gr.Textbox(
            value=str(get_cache_root()), label="Model cache folder",
            info="Persistent Hugging Face weights. Changing this affects the next model load.", scale=2,
        )
    with gr.Row():
        apply_button = gr.Button("Apply settings", variant="primary")
        refresh_button = gr.Button("Refresh status")
        settings_status = gr.Textbox(value="Local settings are loaded. Choose a device and cache folder, then apply.", label="Settings", interactive=False, scale=3)

    gr.Markdown("## Model cache", elem_id="local-model-cache")
    with gr.Row():
        with gr.Column(scale=3):
            cache_info = gr.Markdown(_cache_markdown(), elem_classes=["s2d-card"])
        with gr.Column(scale=2):
            gr.Markdown(
                "### Cache management\n"
                "Weights are reused across sessions. Clearing removes only the Soñar2D Hugging Face Hub cache; "
                "it does not delete generated outputs, settings, or files outside the configured cache.",
                elem_classes=["s2d-card"],
            )
            clear_confirm = gr.Checkbox(value=False, label="I understand this deletes downloaded model weights")
            clear_button = gr.Button("Clear model cache", variant="stop")
            cache_status = gr.Textbox(label="Cache operation", interactive=False)

    apply_button.click(
        fn=apply_dashboard_settings,
        inputs=[compute_mode, cache_root],
        outputs=[system_info, cache_info, settings_status],
    )
    refresh_button.click(
        fn=refresh_dashboard,
        inputs=[],
        outputs=[system_info, cache_info, settings_status],
    )
    clear_button.click(
        fn=clear_dashboard_cache,
        inputs=[clear_confirm],
        outputs=[cache_info, cache_status],
    )
