"""Native GTK4 image-mask painter used by animation and Level Forge tools.

The core MaskBuffer is deliberately GTK-free so coordinate mapping and mask
operations can be tested headlessly. GTKMaskEditor wraps it with a native
DrawingArea, GestureDrag, brush-size control, eraser, undo and clear actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class ViewTransform:
    scale: float
    offset_x: float
    offset_y: float
    image_width: int
    image_height: int

    @classmethod
    def contain(cls, image_size: tuple[int, int], view_size: tuple[float, float]) -> "ViewTransform":
        iw, ih = image_size
        vw, vh = max(1.0, float(view_size[0])), max(1.0, float(view_size[1]))
        scale = min(vw / max(1, iw), vh / max(1, ih))
        return cls(scale, (vw - iw * scale) / 2.0, (vh - ih * scale) / 2.0, iw, ih)

    def to_image(self, x: float, y: float) -> tuple[float, float] | None:
        ix = (float(x) - self.offset_x) / self.scale
        iy = (float(y) - self.offset_y) / self.scale
        if ix < 0 or iy < 0 or ix >= self.image_width or iy >= self.image_height:
            return None
        return ix, iy


class MaskBuffer:
    """Editable single-channel mask; white means selected/painted."""

    def __init__(self, size: tuple[int, int] | None = None):
        self.size = size
        self.mask = Image.new("L", size, 0) if size else None
        self._undo: list[Image.Image] = []
        self._stroke_active = False

    def set_size(self, size: tuple[int, int]) -> None:
        size = (int(size[0]), int(size[1]))
        if min(size) <= 0:
            raise ValueError("Mask dimensions must be positive.")
        self.size = size
        self.mask = Image.new("L", size, 0)
        self._undo.clear()

    def set_mask(self, mask: Image.Image) -> None:
        if self.size is None:
            self.set_size(mask.size)
        self._push_undo()
        self.mask = mask.convert("L").resize(self.size, Image.Resampling.NEAREST)

    def _push_undo(self) -> None:
        if self.mask is not None:
            self._undo.append(self.mask.copy())
            if len(self._undo) > 30:
                self._undo.pop(0)

    def begin_stroke(self) -> None:
        """Start a grouped paint stroke so pointer-motion events form one undo step."""
        if not self._stroke_active:
            self._push_undo()
            self._stroke_active = True

    def end_stroke(self) -> None:
        self._stroke_active = False

    def undo(self) -> bool:
        self.end_stroke()
        if not self._undo:
            return False
        self.mask = self._undo.pop()
        return True

    def clear(self) -> None:
        if self.mask is None:
            return
        self._push_undo()
        self.mask = Image.new("L", self.size, 0)

    def invert(self) -> None:
        if self.mask is None:
            return
        self._push_undo()
        arr = 255 - np.asarray(self.mask, dtype=np.uint8)
        self.mask = Image.fromarray(arr, "L")

    def paint_widget_segment(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        view_size: tuple[float, float],
        brush_size: int,
        *,
        erase: bool = False,
    ) -> bool:
        if self.mask is None or self.size is None:
            return False
        if not self._stroke_active:
            self._push_undo()
        transform = ViewTransform.contain(self.size, view_size)
        a = transform.to_image(*start)
        b = transform.to_image(*end)
        if a is None and b is None:
            return False
        # Clamp a segment endpoint to the image bounds so dragging across an edge
        # continues painting naturally until the pointer leaves the canvas.
        max_x, max_y = self.size[0] - 1, self.size[1] - 1
        if a is None:
            a = (min(max((start[0] - transform.offset_x) / transform.scale, 0), max_x),
                 min(max((start[1] - transform.offset_y) / transform.scale, 0), max_y))
        if b is None:
            b = (min(max((end[0] - transform.offset_x) / transform.scale, 0), max_x),
                 min(max((end[1] - transform.offset_y) / transform.scale, 0), max_y))
        radius = max(1, int(round(brush_size)))
        value = 0 if erase else 255
        draw = ImageDraw.Draw(self.mask)
        draw.line((a, b), fill=value, width=radius)
        for x, y in (a, b):
            draw.ellipse((x - radius / 2, y - radius / 2, x + radius / 2, y + radius / 2), fill=value)
        return True

    def get_mask(self, *, only_nonempty: bool = True) -> Image.Image | None:
        if self.mask is None:
            return None
        if only_nonempty and not np.any(np.asarray(self.mask, dtype=np.uint8) > 8):
            return None
        return self.mask.copy()


class GTKMaskEditor:
    """Thin native GTK wrapper around MaskBuffer; pass GTK modules after lazy load."""

    def __init__(self, Gtk: Any, title: str, description: str, brush_size: int = 18):
        self.Gtk = Gtk
        self.buffer = MaskBuffer()
        self._drag_origin = (0.0, 0.0)
        self._last_point: tuple[float, float] | None = None
        self._contours: list[np.ndarray] = []
        self._contours_dirty = True
        self._source_path: str | None = None

        self.widget = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.title_label = Gtk.Label(label=title, xalign=0)
        self.title_label.add_css_class("s2d-card-title")
        self.widget.append(self.title_label)
        hint = Gtk.Label(label=description, xalign=0, wrap=True)
        hint.add_css_class("s2d-status")
        self.widget.append(hint)

        self.picture = Gtk.Picture()
        self.picture.set_can_shrink(True)
        if hasattr(self.picture, "set_content_fit") and hasattr(Gtk, "ContentFit"):
            self.picture.set_content_fit(Gtk.ContentFit.CONTAIN)
        elif hasattr(self.picture, "set_keep_aspect_ratio"):
            self.picture.set_keep_aspect_ratio(True)
        self.picture.set_size_request(560, 280)

        self.area = Gtk.DrawingArea()
        self.area.set_content_width(560)
        self.area.set_content_height(280)
        self.area.set_hexpand(True)
        self.area.set_vexpand(True)
        self.area.set_draw_func(self._draw)

        self.overlay = Gtk.Overlay()
        self.overlay.set_child(self.picture)
        self.overlay.add_overlay(self.area)
        self.overlay.set_size_request(560, 280)
        frame = Gtk.Frame()
        frame.set_child(self.overlay)
        self.widget.append(frame)

        toolbar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        toolbar.append(Gtk.Label(label="Brush size", xalign=0))
        self.brush = Gtk.SpinButton.new_with_range(2, 128, 2)
        self.brush.set_value(brush_size)
        self.brush.set_numeric(True)
        toolbar.append(self.brush)
        self.erase = Gtk.ToggleButton(label="Erase")
        toolbar.append(self.erase)
        undo = Gtk.Button(label="Undo")
        undo.connect("clicked", lambda *_: self.undo())
        toolbar.append(undo)
        invert = Gtk.Button(label="Invert")
        invert.connect("clicked", lambda *_: self.invert())
        toolbar.append(invert)
        clear = Gtk.Button(label="Clear")
        clear.connect("clicked", lambda *_: self.clear())
        clear.add_css_class("destructive-action")
        toolbar.append(clear)
        self.count_label = Gtk.Label(label="No mask strokes", xalign=1)
        self.count_label.add_css_class("s2d-status")
        self.count_label.set_hexpand(True)
        toolbar.append(self.count_label)
        self.widget.append(toolbar)

        self.gesture = Gtk.GestureDrag.new()
        self.gesture.connect("drag-begin", self._drag_begin)
        self.gesture.connect("drag-update", self._drag_update)
        self.gesture.connect("drag-end", self._drag_end)
        self.area.add_controller(self.gesture)

    def set_image(self, path: str | None) -> None:
        from PIL import Image
        self._source_path = path
        if path:
            with Image.open(path) as image:
                self.buffer.set_size(image.size)
            self.picture.set_filename(path)
            self.picture.set_visible(True)
            self.area.set_sensitive(True)
        else:
            self.buffer = MaskBuffer()
            self.picture.set_visible(False)
            self.area.set_sensitive(False)
        self._mask_changed()

    def _transform(self, width: float, height: float) -> ViewTransform | None:
        if not self.buffer.size:
            return None
        return ViewTransform.contain(self.buffer.size, (width, height))

    def _draw(self, _area, ctx, width, height):
        if self.buffer.mask is None:
            return
        if self._contours_dirty:
            import cv2
            arr = np.asarray(self.buffer.mask, dtype=np.uint8)
            found, _ = cv2.findContours((arr > 8).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            self._contours = [c.reshape(-1, 2) for c in found if len(c) >= 3]
            self._contours_dirty = False
        transform = self._transform(width, height)
        if transform is None:
            return
        ctx.save()
        ctx.translate(transform.offset_x, transform.offset_y)
        ctx.scale(transform.scale, transform.scale)
        ctx.set_source_rgba(1.0, 0.05, 0.68, 0.30)
        for contour in self._contours:
            ctx.move_to(float(contour[0][0]), float(contour[0][1]))
            for point in contour[1:]:
                ctx.line_to(float(point[0]), float(point[1]))
            ctx.close_path()
        ctx.fill_preserve()
        ctx.set_source_rgba(1.0, 0.05, 0.68, 0.95)
        ctx.set_line_width(max(1.0, 1.2 / max(transform.scale, 0.01)))
        ctx.stroke()
        ctx.restore()

    def _widget_to_image(self, x, y):
        transform = self._transform(self.area.get_width(), self.area.get_height())
        if transform is None:
            return None
        return transform.to_image(x, y)

    def _paint_to(self, x, y):
        point = (float(x), float(y))
        if self._last_point is None:
            self._last_point = point
        changed = self.buffer.paint_widget_segment(
            self._last_point, point,
            (self.area.get_width(), self.area.get_height()),
            self.brush.get_value_as_int(), erase=self.erase.get_active(),
        )
        self._last_point = point
        if changed:
            self._mask_changed()

    def _drag_begin(self, _gesture, x, y):
        self.buffer.begin_stroke()
        self._drag_origin = (float(x), float(y))
        self._last_point = (float(x), float(y))
        self._paint_to(x, y)

    def _drag_update(self, _gesture, offset_x, offset_y):
        self._paint_to(self._drag_origin[0] + float(offset_x), self._drag_origin[1] + float(offset_y))

    def _drag_end(self, _gesture, offset_x, offset_y):
        self._paint_to(self._drag_origin[0] + float(offset_x), self._drag_origin[1] + float(offset_y))
        self._last_point = None
        self.buffer.end_stroke()

    def _mask_changed(self):
        self._contours_dirty = True
        if self.buffer.mask is None:
            self.count_label.set_text("No image loaded")
        else:
            area = int(np.count_nonzero(np.asarray(self.buffer.mask, dtype=np.uint8) > 8))
            total = self.buffer.mask.width * self.buffer.mask.height
            self.count_label.set_text(f"Selected: {100.0 * area / max(1, total):.1f}%")
        self.area.queue_draw()

    def get_mask(self) -> Image.Image | None:
        return self.buffer.get_mask()

    def set_mask(self, mask: Image.Image | np.ndarray) -> None:
        if isinstance(mask, np.ndarray):
            arr = np.asarray(mask)
            if arr.dtype == bool:
                arr = arr.astype(np.uint8) * 255
            else:
                arr = (arr > 0).astype(np.uint8) * 255
            mask = Image.fromarray(arr, "L")
        if self.buffer.size is None:
            raise RuntimeError("Load a base image before applying a mask proposal.")
        self.buffer.set_mask(mask)
        self._mask_changed()

    def clear(self):
        self.buffer.clear()
        self._mask_changed()

    def undo(self):
        self.buffer.undo()
        self._mask_changed()

    def invert(self):
        self.buffer.invert()
        self._mask_changed()
