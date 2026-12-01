"""Sprite frame sampling, sprite-sheet packing, previews and ZIP packaging."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import json
import subprocess
import zipfile

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


def fit_canvas(image: Image.Image, width: int, height: int, *, resample=Image.Resampling.LANCZOS) -> Image.Image:
    """Contain an image in a fixed transparent canvas without cropping its silhouette."""
    rgba = image.convert("RGBA")
    rgba.thumbnail((width, height), resample)
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    x = (width - rgba.width) // 2
    y = (height - rgba.height) // 2
    canvas.alpha_composite(rgba, (x, y))
    return canvas


def sample_frames(frames: Sequence[Image.Image], count: int) -> list[Image.Image]:
    if not frames:
        raise ValueError("No frames were returned by the video model.")
    if count < 1:
        raise ValueError("Frame count must be at least 1.")
    if count >= len(frames):
        return [frame.copy() for frame in frames]
    indices = np.linspace(0, len(frames) - 1, count).round().astype(int).tolist()
    # Preserve chronological order while avoiding duplicate indices.
    indices = list(dict.fromkeys(indices))
    return [frames[i].copy() for i in indices]


def make_sprite_sheet(
    frames: Sequence[Image.Image],
    *,
    columns: int = 4,
    cell_width: int = 512,
    cell_height: int = 768,
    normal_map: bool = False,
) -> Image.Image:
    if not frames:
        raise ValueError("Cannot make a sprite sheet with zero frames.")
    if columns < 1:
        raise ValueError("Columns must be positive.")
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGBA", (columns * cell_width, rows * cell_height), (0, 0, 0, 0))
    resampling = Image.Resampling.NEAREST if normal_map else Image.Resampling.LANCZOS
    for index, frame in enumerate(frames):
        cell = fit_canvas(frame, cell_width, cell_height, resample=resampling)
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        sheet.alpha_composite(cell, (x, y))
    return sheet


def save_gif(frames: Sequence[Image.Image], path: Path, fps: int = 8) -> None:
    if not frames:
        raise ValueError("No frames to preview.")
    duration = max(20, int(1000 / max(1, fps)))
    preview_frames = []
    for frame in frames:
        rgba = frame.convert("RGBA")
        # GIF has no full alpha support. Composite on a dark checkerboard for preview only.
        bg = Image.new("RGBA", rgba.size, (35, 35, 42, 255))
        bg.alpha_composite(rgba)
        preview_frames.append(bg.convert("P", palette=Image.Palette.ADAPTIVE))
    preview_frames[0].save(
        path,
        save_all=True,
        append_images=preview_frames[1:],
        duration=duration,
        loop=0,
        optimize=False,
    )


def save_mp4(frames: Sequence[Image.Image], path: Path, fps: int = 8) -> None:
    writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=1)
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame.convert("RGB")))
    finally:
        writer.close()



def mux_audio_into_video(video_path: Path, audio_path: Path) -> Path:
    """Mux a WAV soundtrack into an MP4 while keeping the generated video stream."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("Audio/video muxing requires imageio-ffmpeg.") from exc

    temp_path = video_path.with_name(video_path.stem + "_with_audio.mp4")
    command = [
        ffmpeg, "-y", "-i", str(video_path), "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-shortest", str(temp_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0 or not temp_path.exists():
        message = (completed.stderr or completed.stdout or "unknown ffmpeg error")[-1800:]
        raise RuntimeError(f"Could not mux generated audio into MP4: {message}")
    temp_path.replace(video_path)
    return video_path


def package_sprite_outputs(
    frames: Sequence[Image.Image],
    output_dir: Path,
    *,
    output_frame_count: int = 16,
    columns: int = 4,
    cell_width: int = 512,
    cell_height: int = 768,
    fps: int = 8,
    normal_frames: Sequence[Image.Image] | None = None,
    metadata: dict | None = None,
    audio_path: Path | None = None,
    pose_guide_frames: Sequence[Image.Image] | None = None,
    rig_data: dict | None = None,
    motion_report: dict | None = None,
    normal_map_convention: str = "OpenGL",
    accessory_frames: Sequence[Image.Image] | None = None,
    accessory_metadata: dict | None = None,
    hand_foreground_frames: Sequence[Image.Image] | None = None,
    mount_base_frames: Sequence[Image.Image] | None = None,
    mount_foreground_frames: Sequence[Image.Image] | None = None,
    rider_layer_frames: dict[str, Sequence[Image.Image]] | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = sample_frames(frames, output_frame_count)
    color_dir = output_dir / "frames" / "color"
    color_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(selected):
        fit_canvas(frame, cell_width, cell_height).save(color_dir / f"frame_{index:03d}.png")

    color_sheet = make_sprite_sheet(
        selected, columns=columns, cell_width=cell_width, cell_height=cell_height
    )
    color_sheet_path = output_dir / "sprite_sheet_color.png"
    color_sheet.save(color_sheet_path)

    normal_sheet_path = None
    normal_frame_paths = []
    if normal_frames is not None:
        if len(normal_frames) != len(selected):
            raise ValueError("Number of normal-map frames must equal the selected color-frame count.")
        normal_dir = output_dir / "frames" / "normal"
        normal_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(normal_frames):
            fitted = fit_canvas(frame, cell_width, cell_height, resample=Image.Resampling.NEAREST)
            frame_path = normal_dir / f"frame_{index:03d}.png"
            fitted.save(frame_path)
            normal_frame_paths.append(frame_path)
        normal_sheet = make_sprite_sheet(
            normal_frames, columns=columns, cell_width=cell_width,
            cell_height=cell_height, normal_map=True
        )
        convention_slug = "directx" if str(normal_map_convention).lower() == "directx" else "opengl"
        normal_sheet_path = output_dir / f"sprite_sheet_normals_{convention_slug}.png"
        normal_sheet.save(normal_sheet_path)

    accessory_sheet_path = None
    if accessory_frames is not None:
        if len(accessory_frames) != len(selected):
            raise ValueError("Accessory and color frame counts must match.")
        accessory_dir = output_dir / "frames" / "accessory"
        accessory_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(accessory_frames):
            fitted = fit_canvas(frame, cell_width, cell_height)
            fitted.save(accessory_dir / f"prop_{index:03d}.png")
        accessory_sheet = make_sprite_sheet(
            accessory_frames, columns=columns, cell_width=cell_width, cell_height=cell_height
        )
        accessory_sheet_path = output_dir / "sprite_sheet_accessory.png"
        accessory_sheet.save(accessory_sheet_path)
        (output_dir / "prop_attachment.json").write_text(
            json.dumps(accessory_metadata or {}, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    hand_foreground_sheet_path = None
    if hand_foreground_frames is not None:
        if len(hand_foreground_frames) != len(selected):
            raise ValueError("Foreground-hand and color frame counts must match.")
        hand_dir = output_dir / "frames" / "hand_foreground"
        hand_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(hand_foreground_frames):
            fit_canvas(frame, cell_width, cell_height).save(hand_dir / f"hand_{index:03d}.png")
        hand_sheet = make_sprite_sheet(hand_foreground_frames, columns=columns, cell_width=cell_width, cell_height=cell_height)
        hand_foreground_sheet_path = output_dir / "sprite_sheet_hand_foreground.png"
        hand_sheet.save(hand_foreground_sheet_path)

    mount_base_sheet_path = None
    if mount_base_frames is not None:
        if len(mount_base_frames) != len(selected):
            raise ValueError("Mount-base and combined frame counts must match.")
        mount_dir = output_dir / "layers" / "mount_base"
        mount_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(mount_base_frames):
            fit_canvas(frame, cell_width, cell_height).save(mount_dir / f"mount_{index:03d}.png")
        mount_sheet = make_sprite_sheet(mount_base_frames, columns=columns, cell_width=cell_width, cell_height=cell_height)
        mount_base_sheet_path = output_dir / "sprite_sheet_mount_base.png"
        mount_sheet.save(mount_base_sheet_path)

    mount_foreground_sheet_path = None
    if mount_foreground_frames is not None:
        if len(mount_foreground_frames) != len(selected):
            raise ValueError("Mount-foreground and combined frame counts must match.")
        mount_fg_dir = output_dir / "layers" / "mount_foreground"
        mount_fg_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(mount_foreground_frames):
            fit_canvas(frame, cell_width, cell_height).save(mount_fg_dir / f"mount_foreground_{index:03d}.png")
        mount_fg_sheet = make_sprite_sheet(mount_foreground_frames, columns=columns, cell_width=cell_width, cell_height=cell_height)
        mount_foreground_sheet_path = output_dir / "sprite_sheet_mount_foreground.png"
        mount_fg_sheet.save(mount_foreground_sheet_path)

    rider_layer_sheet_paths: dict[str, Path] = {}
    if rider_layer_frames:
        rider_root = output_dir / "layers" / "riders"
        rider_root.mkdir(parents=True, exist_ok=True)
        for rider_name, rider_frames in rider_layer_frames.items():
            if len(rider_frames) != len(selected):
                raise ValueError(f"Rider layer '{rider_name}' and combined frame counts must match.")
            safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in rider_name).strip("_") or "rider"
            rider_dir = rider_root / safe_name
            rider_dir.mkdir(parents=True, exist_ok=True)
            for index, frame in enumerate(rider_frames):
                fit_canvas(frame, cell_width, cell_height).save(rider_dir / f"{safe_name}_{index:03d}.png")
            rider_sheet = make_sprite_sheet(rider_frames, columns=columns, cell_width=cell_width, cell_height=cell_height)
            rider_sheet_path = output_dir / f"sprite_sheet_{safe_name}.png"
            rider_sheet.save(rider_sheet_path)
            rider_layer_sheet_paths[safe_name] = rider_sheet_path

    pose_guide_sheet_path = None
    if pose_guide_frames is not None:
        if len(pose_guide_frames) != len(selected):
            raise ValueError("Pose-guide and color frame counts must match.")
        guide_dir = output_dir / "frames" / "pose_guides"
        guide_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(pose_guide_frames):
            frame.save(guide_dir / f"pose_{index:03d}.png")
        guide_sheet = make_sprite_sheet(
            pose_guide_frames, columns=columns, cell_width=cell_width, cell_height=cell_height
        )
        pose_guide_sheet_path = output_dir / "sprite_sheet_pose_guides.png"
        guide_sheet.save(pose_guide_sheet_path)

    if rig_data is not None:
        (output_dir / "rig.json").write_text(json.dumps(rig_data, indent=2), encoding="utf-8")
    if motion_report is not None:
        (output_dir / "motion_analysis.json").write_text(json.dumps(motion_report, indent=2), encoding="utf-8")

    gif_path = output_dir / "animation_preview.gif"
    save_gif(selected, gif_path, fps=fps)
    mp4_path = output_dir / "animation_source.mp4"
    save_mp4(selected, mp4_path, fps=fps)
    if audio_path is not None:
        if not Path(audio_path).exists():
            raise FileNotFoundError(f"Audio soundtrack does not exist: {audio_path}")
        mux_audio_into_video(mp4_path, Path(audio_path))

    meta = dict(metadata or {})
    normal_method = str(meta.get("normal_generation_method") or "").lower()
    if normal_sheet_path is None:
        normal_space_description = None
    elif "marigold" in normal_method:
        normal_space_description = f"Marigold-estimated screen-space normals; {normal_map_convention} convention"
    elif "cpu" in normal_method or "height-gradient" in normal_method:
        normal_space_description = f"Approximate CPU height-gradient normals; {normal_map_convention} convention"
    else:
        normal_space_description = f"Screen-space normal map; generation method not identified; {normal_map_convention} convention"
    meta.update({
        "frame_count": len(selected),
        "columns": columns,
        "rows": (len(selected) + columns - 1) // columns,
        "cell_width": cell_width,
        "cell_height": cell_height,
        "fps": fps,
        "color_sheet": color_sheet_path.name,
        "normal_sheet": normal_sheet_path.name if normal_sheet_path else None,
        "pose_guide_sheet": pose_guide_sheet_path.name if pose_guide_sheet_path else None,
        "accessory_sheet": accessory_sheet_path.name if accessory_sheet_path else None,
        "prop_attachment": "prop_attachment.json" if accessory_sheet_path else None,
        "hand_foreground_sheet": hand_foreground_sheet_path.name if hand_foreground_sheet_path else None,
        "mount_base_sheet": mount_base_sheet_path.name if mount_base_sheet_path else None,
        "mount_foreground_sheet": mount_foreground_sheet_path.name if mount_foreground_sheet_path else None,
        "rider_layer_sheets": {name: path.name for name, path in rider_layer_sheet_paths.items()},
        "normal_map_space": normal_space_description,
        "soundtrack": Path(audio_path).name if audio_path is not None else None,
        "mp4_has_audio": bool(audio_path is not None),
    })
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    zip_path = output_dir / "Soñar2D Generator_Export.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in output_dir.rglob("*"):
            if path.is_file() and path != zip_path:
                archive.write(path, path.relative_to(output_dir))

    result = {
        "gif": gif_path,
        "mp4": mp4_path,
        "color_sheet": color_sheet_path,
        "zip": zip_path,
        "metadata": metadata_path,
    }
    if normal_sheet_path:
        result["normal_sheet"] = normal_sheet_path
    if pose_guide_sheet_path:
        result["pose_guide_sheet"] = pose_guide_sheet_path
    if accessory_sheet_path:
        result["accessory_sheet"] = accessory_sheet_path
    if hand_foreground_sheet_path:
        result["hand_foreground_sheet"] = hand_foreground_sheet_path
    if mount_base_sheet_path:
        result["mount_base_sheet"] = mount_base_sheet_path
    if mount_foreground_sheet_path:
        result["mount_foreground_sheet"] = mount_foreground_sheet_path
    if rider_layer_sheet_paths:
        result["rider_layer_sheets"] = rider_layer_sheet_paths
    return result
