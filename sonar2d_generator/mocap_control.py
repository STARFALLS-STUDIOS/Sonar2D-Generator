# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 STARFALLS STUDIOS
"""Build pose-control videos from editable Soñar2D motion-capture keyframes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def _rescale_keyframe_timeline(keyframes_data: dict[str, Any], target_count: int) -> dict[str, Any]:
    """Map source keyframe frame indices onto a model-sized control clip."""
    data = json.loads(json.dumps(keyframes_data))
    keys = data.get("keyframes")
    if not isinstance(keys, list) or not keys:
        raise ValueError("Motion-capture keyframes JSON has no keyframes to render.")
    source_count = max(2, int(data.get("frame_count") or (max(int(k.get("frame", 0)) for k in keys) + 1)))
    source_last = max(1, source_count - 1)
    target_last = max(1, int(target_count) - 1)
    for key in keys:
        key["frame"] = int(round(max(0, min(source_last, int(key.get("frame", 0)))) * target_last / source_last))
    data["frame_count"] = int(target_count)
    return data


def render_pose_control_frames(
    rig: dict[str, Any],
    keyframes_data: dict[str, Any],
    *,
    width: int = 576,
    height: int = 832,
    frame_count: int = 49,
    loop: bool = True,
) -> list[Image.Image]:
    """Render a high-contrast, colored skeleton guide for the Wan Control model."""
    from .rigs import generate_pose_sequence, validate_rig

    width, height, frame_count = int(width), int(height), int(frame_count)
    if width < 64 or height < 64 or width % 16 or height % 16:
        raise ValueError("Pose-control canvas dimensions must be at least 64 and divisible by 16.")
    if not 2 <= frame_count <= 241:
        raise ValueError("Pose-control frame count must be between 2 and 241.")
    valid_rig = validate_rig(rig)
    data = _rescale_keyframe_timeline(keyframes_data, frame_count)
    custom_json = json.dumps(data, ensure_ascii=False)
    poses = generate_pose_sequence(
        valid_rig, "Custom", frame_count, amplitude=0.0, secondary_motion=0.0,
        loop=bool(loop), custom_pose_json=custom_json,
    )
    node_map = {node["name"]: node for node in valid_rig["nodes"]}
    bones = [(node["parent"], node["name"]) for node in valid_rig["nodes"] if node.get("parent")]
    palette = [
        (255, 72, 72), (255, 174, 52), (245, 220, 66), (90, 220, 120),
        (60, 205, 230), (85, 135, 255), (180, 110, 255), (245, 105, 190),
    ]
    line_width = max(3, round(min(width, height) * 0.012))
    joint_radius = max(4, round(min(width, height) * 0.011))
    margin = max(12, round(min(width, height) * 0.035))

    frames: list[Image.Image] = []
    for pose in poses:
        canvas = Image.new("RGB", (width, height), (12, 14, 22))
        draw = ImageDraw.Draw(canvas)
        points: dict[str, tuple[float, float]] = {}
        for name, point in pose.items():
            x = margin + float(point[0]) * (width - margin * 2)
            y = margin + float(point[1]) * (height - margin * 2)
            points[name] = (x, y)
        # Draw the skeleton behind its joints. Repeated palette colors are
        # deterministic across clips and do not depend on runtime/theme state.
        for index, (parent, child) in enumerate(bones):
            if parent not in points or child not in points:
                continue
            color = palette[index % len(palette)]
            draw.line((points[parent], points[child]), fill=color, width=line_width)
        for index, name in enumerate(node_map):
            if name not in points:
                continue
            x, y = points[name]
            color = palette[index % len(palette)]
            r = joint_radius
            draw.ellipse((x-r, y-r, x+r, y+r), fill=(250, 250, 250), outline=color, width=max(2, line_width // 2))
        frames.append(canvas)
    return frames


def write_pose_control_video(
    rig: dict[str, Any],
    keyframes_data: dict[str, Any] | str | Path,
    output_path: str | Path,
    *,
    width: int = 576,
    height: int = 832,
    frame_count: int = 49,
    fps: int = 16,
    loop: bool = True,
) -> Path:
    """Render and transactionally write a Wan Control-compatible MP4 guide."""
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(keyframes_data, (str, Path)):
        source = Path(keyframes_data).expanduser()
        data = json.loads(source.read_text(encoding="utf-8"))
    else:
        data = keyframes_data
    frames = render_pose_control_frames(
        rig, data, width=width, height=height, frame_count=frame_count, loop=loop,
    )
    try:
        import imageio.v2 as imageio
    except Exception as exc:
        raise RuntimeError("Pose-guided AI export requires imageio and imageio-ffmpeg. Install the optional AI video runtime.") from exc
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    try:
        with imageio.get_writer(
            str(temporary), fps=int(fps), codec="libx264", macro_block_size=1,
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        ) as writer:
            for frame in frames:
                writer.append_data(__import__("numpy").asarray(frame, dtype="uint8"))
        if not temporary.is_file() or temporary.stat().st_size < 1024:
            raise RuntimeError("The pose-control video encoder produced an incomplete MP4.")
        temporary.replace(destination)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Could not encode the mocap pose-control MP4: {exc}") from exc
    return destination
