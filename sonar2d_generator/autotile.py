"""Build a Godot 3.x 3x3-minimal (47-variant) autotile atlas from biome art."""
from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any
import json
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

# Godot 3.x TileSet.AutotileBindings bit values.
BINDINGS = {
    "top_left": 1, "top": 2, "top_right": 4,
    "left": 8, "center": 16, "right": 32,
    "bottom_left": 64, "bottom": 128, "bottom_right": 256,
}


def minimal_3x3_patterns() -> list[dict[str, Any]]:
    """Enumerate the 47 valid 3x3-minimal autotile connectivity patterns."""
    edges = ["top", "right", "bottom", "left"]
    corners = [
        ("top_left", "top", "left"),
        ("top_right", "top", "right"),
        ("bottom_right", "bottom", "right"),
        ("bottom_left", "bottom", "left"),
    ]
    patterns = []
    for edge_bits in product((False, True), repeat=4):
        active_edges = {name for name, active in zip(edges, edge_bits) if active}
        eligible = [corner for corner, edge_a, edge_b in corners if edge_a in active_edges and edge_b in active_edges]
        for corner_bits in product((False, True), repeat=len(eligible)):
            active = set(active_edges)
            active.add("center")
            active.update(corner for corner, enabled in zip(eligible, corner_bits) if enabled)
            mask_value = sum(BINDINGS[name] for name in active)
            patterns.append({"bindings": sorted(active), "godot_bitmask": mask_value})
    patterns.sort(key=lambda item: item["godot_bitmask"])
    if len(patterns) != 47:
        raise RuntimeError(f"Expected 47 minimal autotile patterns, got {len(patterns)}")
    return patterns


def make_periodic_texture(source: Image.Image, tile_size: int, blend_width: int | None = None) -> Image.Image:
    """Convert a crop into a wraparound texture with matched opposing edges."""
    base = source.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
    arr = np.asarray(base, dtype=np.float32).copy()
    h, w = arr.shape[:2]
    band = max(2, min(int(blend_width or max(4, tile_size // 5)), tile_size // 3))
    shifted = np.roll(arr, shift=(h // 2, w // 2), axis=(0, 1))

    def blend_seam(data: np.ndarray, axis: int) -> None:
        midpoint = data.shape[axis] // 2
        for step in range(band):
            left_index = midpoint - band + step
            right_index = midpoint + step
            t = (step + 1) / float(band + 1)
            if axis == 1:
                left = data[:, left_index, :].copy()
                right = data[:, right_index, :].copy()
                mean = (left + right) * 0.5
                data[:, left_index, :] = left * (1.0 - t) + mean * t
                data[:, right_index, :] = right * (1.0 - t) + mean * t
            else:
                top = data[left_index, :, :].copy()
                bottom = data[right_index, :, :].copy()
                mean = (top + bottom) * 0.5
                data[left_index, :, :] = top * (1.0 - t) + mean * t
                data[right_index, :, :] = bottom * (1.0 - t) + mean * t
    blend_seam(shifted, 1)
    blend_seam(shifted, 0)
    arr = np.roll(shifted, shift=(-h // 2, -w // 2), axis=(0, 1))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    # Exact periodic boundary constraints remove single-pixel seams in tiled use.
    vertical_mean = ((arr[:, 0, :].astype(np.uint16) + arr[:, -1, :].astype(np.uint16)) // 2).astype(np.uint8)
    arr[:, 0, :] = vertical_mean
    arr[:, -1, :] = vertical_mean
    horizontal_mean = ((arr[0, :, :].astype(np.uint16) + arr[-1, :, :].astype(np.uint16)) // 2).astype(np.uint8)
    arr[0, :, :] = horizontal_mean
    arr[-1, :, :] = horizontal_mean
    return Image.fromarray(arr, "RGB")


def _tile_alpha_mask(tile_size: int, bindings: set[str]) -> Image.Image:
    scale = 4
    size = tile_size * scale
    alpha = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(alpha)
    depth = max(scale * 2, int(size * 0.105))
    wave = max(scale, int(size * 0.025))
    # Exposed edges get a slightly irregular silhouette; connected edges remain full.
    if "top" not in bindings:
        points = [(x, depth + int(math.sin(x / max(1, size) * math.pi * 2) * wave)) for x in range(size)]
        draw.polygon([(0, 0), (size, 0)] + list(reversed(points)), fill=0)
    if "bottom" not in bindings:
        points = [(x, size - depth + int(math.sin(x / max(1, size) * math.pi * 2 + 1.3) * wave)) for x in range(size)]
        draw.polygon([(0, size), (size, size)] + list(reversed(points)), fill=0)
    if "left" not in bindings:
        points = [(depth + int(math.sin(y / max(1, size) * math.pi * 2) * wave), y) for y in range(size)]
        draw.polygon([(0, 0)] + points + [(0, size)], fill=0)
    if "right" not in bindings:
        points = [(size - depth + int(math.sin(y / max(1, size) * math.pi * 2 + 1.3) * wave), y) for y in range(size)]
        draw.polygon([(size, 0)] + points + [(size, size)], fill=0)
    radius = max(scale * 4, int(size * 0.14))
    corner_specs = [
        ("top_left", (0, 0, radius * 2, radius * 2), (0, 0, radius, radius)),
        ("top_right", (size - radius * 2, 0, size, radius * 2), (size - radius, 0, size, radius)),
        ("bottom_right", (size - radius * 2, size - radius * 2, size, size), (size - radius, size - radius, size, size)),
        ("bottom_left", (0, size - radius * 2, radius * 2, size), (0, size - radius, radius, size)),
    ]
    for name, outer, rect in corner_specs:
        if name not in bindings and (("top" in bindings and "left" in bindings) if name == "top_left" else
                                     ("top" in bindings and "right" in bindings) if name == "top_right" else
                                     ("bottom" in bindings and "right" in bindings) if name == "bottom_right" else
                                     ("bottom" in bindings and "left" in bindings)):
            # A quarter-circle cut creates an inner diagonal/corner transition.
            cut = Image.new("L", (size, size), 0)
            cut_draw = ImageDraw.Draw(cut)
            cut_draw.ellipse(outer, fill=255)
            alpha = Image.fromarray(np.minimum(np.asarray(alpha), 255 - np.asarray(cut)), "L")
    alpha = alpha.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
    return alpha


def _choose_texture_patch(
    image: Image.Image,
    terrain_mask: Image.Image,
    tile_size: int,
    selection_mask: Image.Image | None = None,
) -> tuple[Image.Image, tuple[int, int, int, int], bool]:
    """Choose a terrain crop and report whether it overlaps selected normal regions.

    When a normal-selection mask is supplied, prefer terrain pixels that are also
    marked for normal mapping. This keeps the autotile diffuse and normal crops
    aligned instead of pairing unrelated parts of the room image.
    """
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    terrain = np.asarray(terrain_mask.convert("L")) > 127
    h, w = terrain.shape
    tile = min(tile_size, h, w)
    selected = None
    if selection_mask is not None:
        selected = np.asarray(selection_mask.convert("L").resize(rgb.size, Image.Resampling.NEAREST)) > 127
        selected &= terrain
        # A full tile crop needs substantial selected terrain to be meaningful.
        if int(selected.sum()) < max(16, int(tile * tile * 0.30)):
            selected = None
    candidate_mask = selected if selected is not None else terrain
    best_box = None
    best_score = -1.0
    stride = max(1, tile // 4)
    for y in range(0, max(1, h - tile + 1), stride):
        for x in range(0, max(1, w - tile + 1), stride):
            submask = candidate_mask[y:y + tile, x:x + tile]
            if submask.shape != (tile, tile):
                continue
            occupancy = float(submask.mean())
            if occupancy < 0.5:
                continue
            patch = arr[y:y + tile, x:x + tile]
            texture = float(patch.std())
            score = occupancy * 2.0 + min(texture / 80.0, 0.5)
            if selected is not None:
                score += 0.25
            if score > best_score:
                best_score = score
                best_box = (x, y, x + tile, y + tile)
    if best_box is None:
        x = max(0, (w - tile) // 2)
        y = max(0, h - tile)
        best_box = (x, y, x + tile, y + tile)
    patch = rgb.crop(best_box).resize((tile_size, tile_size), Image.Resampling.LANCZOS)
    x0, y0, x1, y1 = best_box
    selected_coverage = float(selected[y0:y1, x0:x1].mean()) if selected is not None else 0.0
    has_selected_normals = selected is not None and selected_coverage >= 0.5
    return patch, best_box, has_selected_normals


def _make_periodic_normal_texture(normal_image: Image.Image, tile_size: int) -> Image.Image:
    """Resize a normal patch, normalize vectors, and match opposite edge texels."""
    arr = np.asarray(normal_image.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS), dtype=np.float32)
    vectors = arr / 127.5 - 1.0
    # Enforce matching opposite border vectors for seamless tile repetition.
    for axis in (1, 0):
        left = np.take(vectors, 0, axis=axis)
        right = np.take(vectors, -1, axis=axis)
        mean = (left + right) * 0.5
        if axis == 1:
            vectors[:, 0, :] = mean
            vectors[:, -1, :] = mean
        else:
            vectors[0, :, :] = mean
            vectors[-1, :, :] = mean
    vectors /= np.maximum(np.linalg.norm(vectors, axis=2, keepdims=True), 1e-6)
    encoded = np.clip((vectors * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(encoded, "RGB")


def build_autotile_atlas(
    image: Image.Image,
    terrain_mask: Image.Image,
    tile_size: int,
    atlas_path: str | Path,
    base_tile_path: str | Path | None = None,
    *,
    normal_map: Image.Image | None = None,
    normal_mask: Image.Image | None = None,
    normal_atlas_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write a 47-variant color atlas and, when selected material overlaps,
    a matching 47-variant normal atlas.

    The diffuse and normal crops use the same source rectangle. Every atlas
    variant shares the same RGB pixels; only alpha silhouettes differ. Normal
    tiles are emitted only when the user's selected normal region overlaps a
    sufficiently large terrain patch, avoiding invented normals on unrelated
    materials.
    """
    if int(tile_size) not in (16, 24, 32, 48, 64):
        raise ValueError("Autotile size must be 16, 24, 32, 48 or 64.")
    base_patch, crop_box, selected_overlap = _choose_texture_patch(
        image, terrain_mask, int(tile_size), selection_mask=normal_mask if normal_map is not None else None,
    )
    base = make_periodic_texture(base_patch, int(tile_size))
    if base_tile_path:
        base.save(base_tile_path)

    normal_base = None
    if normal_map is not None and normal_mask is not None and selected_overlap and normal_atlas_path is not None:
        normal_crop = normal_map.convert("RGBA").crop(crop_box)
        # A selected region may only cover part of the chosen crop. That is
        # intentional: the editor's mask remains authoritative for the room
        # background, while the tile atlas uses the same selected material crop.
        normal_base = _make_periodic_normal_texture(normal_crop, int(tile_size))

    patterns = minimal_3x3_patterns()
    columns = 8
    rows = int(math.ceil(len(patterns) / columns))
    atlas = Image.new("RGBA", (columns * tile_size, rows * tile_size), (0, 0, 0, 0))
    normal_atlas = Image.new("RGBA", (columns * tile_size, rows * tile_size), (128, 128, 255, 0)) if normal_base is not None else None
    manifest_tiles = []
    for index, pattern in enumerate(patterns):
        x, y = (index % columns) * tile_size, (index // columns) * tile_size
        alpha = _tile_alpha_mask(tile_size, set(pattern["bindings"]))
        # All variants reuse the same periodic diffuse/normal texels.
        variant = base.copy()
        variant.putalpha(alpha)
        atlas.alpha_composite(variant, (x, y))
        if normal_atlas is not None and normal_base is not None:
            normal_variant = normal_base.copy().convert("RGBA")
            normal_variant.putalpha(alpha)
            normal_atlas.alpha_composite(normal_variant, (x, y))
        manifest_tiles.append({
            "index": index, "atlas_x": x // tile_size, "atlas_y": y // tile_size,
            "godot_bitmask": int(pattern["godot_bitmask"]), "bindings": pattern["bindings"],
        })
    atlas.save(atlas_path)
    if normal_atlas is not None and normal_atlas_path is not None:
        normal_atlas.save(normal_atlas_path)
    return {
        "schema_version": "1.1", "tile_size": int(tile_size), "columns": columns,
        "rows": rows, "bitmask_mode": "BITMASK_3X3_MINIMAL", "tile_mode": "AUTO_TILE",
        "variant_count": len(manifest_tiles), "icon_coordinate": [1, 2],
        "tiles": manifest_tiles,
        "normal_atlas_generated": normal_atlas is not None,
        "normal_atlas": Path(normal_atlas_path).name if normal_atlas is not None and normal_atlas_path else None,
        "normal_source_crop": list(crop_box) if normal_atlas is not None else None,
        "seam_method": "all variants share identical periodic RGB normals and diffuse texels; only alpha silhouettes differ",
        "rgb_consistency": "identical RGB texture and normal vectors in all 47 variants so connected neighboring tile edges match pixel-for-pixel",
        "note": "47 Godot 3.x/4.x 3x3-minimal connectivity variants for one material per room. Review texture scale and tune collisions for your project.",
    }

