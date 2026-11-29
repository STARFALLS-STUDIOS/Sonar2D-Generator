"""Multi-rider mount composition for sprite-based game animation.

The mount and every rider are animated independently, then aligned with editable
seat anchors. This keeps the workflow scalable to horses, large creatures,
vehicles and mounts carrying several characters.
"""
from __future__ import annotations

from typing import Any, Sequence
import json

import cv2
import numpy as np
from PIL import Image

MAX_RIDERS = 4


def default_mount_seat_layout(rider_count: int) -> dict[str, Any]:
    """Return starter saddle anchors for one to four side-view riders.

    Anchors are normalized to the mount canvas. The rider anchor defaults to
    the humanoid pelvis so the character's hips sit on the saddle point.
    Artists should adjust these values for each mount illustration.
    """
    count = int(rider_count)
    if not 1 <= count <= MAX_RIDERS:
        raise ValueError(f"Mount composition supports 1 to {MAX_RIDERS} riders.")
    presets = {
        1: [("rider_1", .56, .34, .52, 10)],
        2: [("rider_1", .60, .33, .50, 10), ("rider_2", .39, .35, .47, 20)],
        3: [("rider_1", .66, .32, .45, 10), ("rider_2", .47, .34, .44, 20), ("rider_3", .29, .36, .42, 30)],
        4: [("rider_1", .70, .31, .41, 10), ("rider_2", .53, .33, .40, 20),
            ("rider_3", .36, .35, .39, 30), ("rider_4", .19, .37, .38, 40)],
    }
    seats = []
    for name, x, y, scale, z_order in presets[count]:
        seats.append({
            "name": name,
            "x": x,
            "y": y,
            "rider_anchor": [0.50, 0.56],
            "scale": scale,
            "rotation": 0.0,
            "z_order": z_order,
        })
    return {"version": 1, "coordinate_space": "normalized mount canvas", "seats": seats}


def parse_mount_layout(text: str | dict[str, Any] | None, rider_count: int) -> dict[str, Any]:
    if text is None or (isinstance(text, str) and not text.strip()):
        layout = default_mount_seat_layout(rider_count)
    elif isinstance(text, str):
        try:
            layout = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Mount seat layout JSON error at line {exc.lineno}: {exc.msg}") from exc
    else:
        layout = text
    if not isinstance(layout, dict) or not isinstance(layout.get("seats"), list):
        raise ValueError("Mount layout must be a JSON object with a 'seats' array.")
    seats = layout["seats"]
    if len(seats) < rider_count:
        raise ValueError(f"The seat layout has {len(seats)} seats but {rider_count} rider images were uploaded.")
    if len(seats) > MAX_RIDERS:
        raise ValueError(f"Mount layout supports at most {MAX_RIDERS} riders.")
    clean_seats = []
    for index, seat in enumerate(seats[:rider_count]):
        if not isinstance(seat, dict):
            raise ValueError(f"Seat {index + 1} must be a JSON object.")
        x = float(seat.get("x", .5)); y = float(seat.get("y", .35))
        scale = float(seat.get("scale", .5)); rotation = float(seat.get("rotation", 0.0))
        anchor = seat.get("rider_anchor", [0.5, 0.56])
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"Seat {index + 1}: x and y must be normalized between 0 and 1.")
        if not (.08 <= scale <= 1.5):
            raise ValueError(f"Seat {index + 1}: scale must be between 0.08 and 1.5.")
        if not isinstance(anchor, (tuple, list)) or len(anchor) != 2:
            raise ValueError(f"Seat {index + 1}: rider_anchor must be [x, y].")
        ax, ay = float(anchor[0]), float(anchor[1])
        if not (0 <= ax <= 1 and 0 <= ay <= 1):
            raise ValueError(f"Seat {index + 1}: rider_anchor values must be normalized between 0 and 1.")
        clean_seats.append({
            "name": str(seat.get("name", f"rider_{index + 1}")),
            "x": x, "y": y, "rider_anchor": [ax, ay], "scale": scale,
            "rotation": rotation, "z_order": int(seat.get("z_order", index + 1)),
        })
    return {"version": int(layout.get("version", 1)), "coordinate_space": "normalized mount canvas", "seats": clean_seats}


def transform_rider_to_seat(
    rider_frame: Image.Image,
    mount_size: tuple[int, int],
    seat: dict[str, Any],
) -> Image.Image:
    """Scale/rotate a rider around its chosen body anchor and place it on a seat."""
    mount_w, mount_h = mount_size
    rider = rider_frame.convert("RGBA")
    rider_w, rider_h = rider.size
    target_height = max(1.0, mount_h * float(seat["scale"]))
    scale = target_height / max(1, rider_h)
    angle = np.deg2rad(float(seat.get("rotation", 0.0)))
    c, s = float(np.cos(angle)) * scale, float(np.sin(angle)) * scale
    a, b, d, e = c, -s, s, c
    anchor_x = float(seat["rider_anchor"][0]) * rider_w
    anchor_y = float(seat["rider_anchor"][1]) * rider_h
    target_x = float(seat["x"]) * mount_w
    target_y = float(seat["y"]) * mount_h
    tx = target_x - a * anchor_x - b * anchor_y
    ty = target_y - d * anchor_x - e * anchor_y
    matrix = np.array([[a, b, tx], [d, e, ty]], dtype=np.float32)
    transformed = cv2.warpAffine(
        np.asarray(rider), matrix, (mount_w, mount_h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    return Image.fromarray(transformed, "RGBA")


def compose_mount_riders(
    mount_frames: Sequence[Image.Image],
    rider_frame_sequences: Sequence[Sequence[Image.Image]],
    layout: dict[str, Any],
    *,
    rider_names: Sequence[str] | None = None,
    mount_foreground_frames: Sequence[Image.Image] | None = None,
) -> tuple[list[Image.Image], dict[str, list[Image.Image]]]:
    """Compose one to four independently animated riders on each mount frame.

    The mount is the base layer; riders are ordered by each seat's ``z_order``;
    an optional animated mount foreground/occluder layer is composited last.
    Rider images and mount frames must have the same frame count, but their source
    image dimensions can differ because rider layers are transformed to mount size.
    """
    if not mount_frames:
        raise ValueError("No mount animation frames were provided.")
    rider_count = len(rider_frame_sequences)
    clean_layout = parse_mount_layout(layout, rider_count)
    if not 1 <= rider_count <= MAX_RIDERS:
        raise ValueError(f"Mount composition supports 1 to {MAX_RIDERS} riders.")
    frame_count = len(mount_frames)
    if any(len(sequence) != frame_count for sequence in rider_frame_sequences):
        raise ValueError("Every rider animation must have exactly the same frame count as the mount.")
    if mount_foreground_frames is not None and len(mount_foreground_frames) != frame_count:
        raise ValueError("Mount foreground layer and mount frame counts must match.")
    names = list(rider_names or [f"rider_{i + 1}" for i in range(rider_count)])
    if len(names) != rider_count:
        raise ValueError("rider_names count must match rider animation count.")

    ordered_indices = sorted(range(rider_count), key=lambda idx: clean_layout["seats"][idx]["z_order"])
    rendered_layers: dict[str, list[Image.Image]] = {names[i]: [] for i in range(rider_count)}
    composites: list[Image.Image] = []
    for frame_index, mount_frame in enumerate(mount_frames):
        base = mount_frame.convert("RGBA")
        canvas_size = base.size
        current_rider_layers: dict[int, Image.Image] = {}
        for rider_index, seat in enumerate(clean_layout["seats"]):
            current_rider_layers[rider_index] = transform_rider_to_seat(
                rider_frame_sequences[rider_index][frame_index], canvas_size, seat
            )
            rendered_layers[names[rider_index]].append(current_rider_layers[rider_index])
        composite = base
        for rider_index in ordered_indices:
            composite = Image.alpha_composite(composite, current_rider_layers[rider_index])
        if mount_foreground_frames is not None:
            foreground = mount_foreground_frames[frame_index].convert("RGBA")
            if foreground.size != canvas_size:
                foreground = foreground.resize(canvas_size, Image.Resampling.LANCZOS)
            composite = Image.alpha_composite(composite, foreground)
        composites.append(composite)
    return composites, rendered_layers
