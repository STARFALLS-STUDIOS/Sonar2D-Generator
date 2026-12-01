"""Native image-space rig and mount-seat editors for GTK4.

Both editors use normalized source-image coordinates and permit direct dragging.
The widget code is intentionally small enough to keep editing responsive on CPU-only
systems and can be exercised through its GTK-free geometry helpers in tests.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .gtk_mask_editor import ViewTransform
from .rigs import default_rig, validate_rig
from .mounts import default_mount_seat_layout, parse_mount_layout


def normalized_to_view(
    point: tuple[float, float], image_size: tuple[int, int], view_size: tuple[float, float]
) -> tuple[float, float]:
    """Map normalized image coordinates to DrawingArea widget coordinates."""
    transform = ViewTransform.contain(image_size, view_size)
    x = transform.offset_x + float(point[0]) * transform.image_width * transform.scale
    y = transform.offset_y + float(point[1]) * transform.image_height * transform.scale
    return x, y


def view_to_normalized(
    point: tuple[float, float], image_size: tuple[int, int], view_size: tuple[float, float]
) -> tuple[float, float] | None:
    """Map DrawingArea widget coordinates back into normalized image space."""
    transform = ViewTransform.contain(image_size, view_size)
    image_point = transform.to_image(float(point[0]), float(point[1]))
    if image_point is None:
        return None
    return (image_point[0] / max(1, transform.image_width), image_point[1] / max(1, transform.image_height))


class _ImageCanvasBase:
    def _init_image_canvas(self, Gtk, height: int):
        self._Gtk = Gtk
        self._image_path: str | None = None
        self._surface = None
        self._image_size = (1000, 760)
        self._temp_png: str | None = None
        self.area = Gtk.DrawingArea()
        self.area.set_content_width(760)
        self.area.set_content_height(height)
        self.area.set_hexpand(True)
        self.area.set_vexpand(False)
        self.area.set_size_request(-1, height)
        self.area.set_draw_func(self._draw)
        self.gesture = Gtk.GestureDrag.new()
        self.gesture.connect("drag-begin", self._drag_begin)
        self.gesture.connect("drag-update", self._drag_update)
        self.gesture.connect("drag-end", self._drag_end)
        self.area.add_controller(self.gesture)
        self._drag_origin = (0.0, 0.0)
        self._dragged_name: str | None = None

    def set_image(self, path: str | None):
        from PIL import Image
        import cairo

        self._image_path = str(path) if path else None
        if self._temp_png:
            try:
                Path(self._temp_png).unlink(missing_ok=True)
            except OSError:
                pass
            self._temp_png = None
        self._surface = None
        if path:
            with Image.open(path) as opened:
                rgba = opened.convert("RGBA")
                self._image_size = rgba.size
                fd, target = tempfile.mkstemp(prefix="sonar2d-rig-preview-", suffix=".png")
                os.close(fd)
                rgba.save(target, format="PNG")
                self._temp_png = target
            self._surface = cairo.ImageSurface.create_from_png(self._temp_png)
        self.area.queue_draw()

    def _transform(self, width: float | None = None, height: float | None = None):
        width = width or self.area.get_width() or 760
        height = height or self.area.get_height() or 360
        return ViewTransform.contain(self._image_size, (width, height))

    def _draw_background(self, ctx, width: int, height: int):
        ctx.set_source_rgb(0.105, 0.105, 0.115)
        ctx.paint()
        transform = self._transform(width, height)
        # Draw the artwork/grid in image space, then restore the Cairo context.
        # The rig overlay and pointer mapping apply this transform exactly once.
        # Previously this save() leaked out of the helper, so _draw() applied the
        # same offset and scale a second time: bones drifted away from the artwork.
        ctx.save()
        try:
            ctx.translate(transform.offset_x, transform.offset_y)
            ctx.scale(transform.scale, transform.scale)
            if self._surface is not None:
                ctx.set_source_surface(self._surface, 0, 0)
                ctx.paint()
            else:
                # A subtle image-space grid makes normalized joint coordinates legible
                # before an image is chosen, without pretending a source image exists.
                ctx.set_source_rgba(0.7, 0.7, 0.72, 0.08)
                ctx.set_line_width(1.0 / max(transform.scale, 0.01))
                for frac in (0.25, 0.5, 0.75):
                    ctx.move_to(frac * self._image_size[0], 0)
                    ctx.line_to(frac * self._image_size[0], self._image_size[1])
                    ctx.move_to(0, frac * self._image_size[1])
                    ctx.line_to(self._image_size[0], frac * self._image_size[1])
                ctx.stroke()
        finally:
            ctx.restore()
        return transform

    def _view_to_normalized(self, x: float, y: float):
        return view_to_normalized(
            (x, y), self._image_size, (self.area.get_width() or 760, self.area.get_height() or 360)
        )

    def dispose(self):
        if self._temp_png:
            try:
                Path(self._temp_png).unlink(missing_ok=True)
            except OSError:
                pass
            self._temp_png = None


class GTKRigEditor(_ImageCanvasBase):
    """Visual skeleton editor with draggable joints and normalized X/Y fields."""

    def __init__(self, Gtk: Any, profile: str = "Humanoid", height: int = 390):
        self.Gtk = Gtk
        self.profile = profile
        self.rig = deepcopy(default_rig(profile))
        self.selected_name = self.rig["nodes"][0]["name"]
        self._syncing = False
        self.widget = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        heading = Gtk.Label(label="Visual rig editor", xalign=0)
        heading.add_css_class("s2d-card-title")
        self.widget.append(heading)
        hint = Gtk.Label(
            label="Drag the joints on the character. Coordinates are normalized to the source image (0–1); connected bones update automatically.",
            xalign=0, wrap=True,
        )
        hint.add_css_class("s2d-status")
        self.widget.append(hint)
        self._init_image_canvas(Gtk, height)
        frame = Gtk.Frame()
        frame.set_child(self.area)
        self.widget.append(frame)

        controls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self.joint_list = Gtk.DropDown.new_from_strings([n["name"] for n in self.rig["nodes"]])
        self.joint_list.set_hexpand(True)
        self.joint_list.connect("notify::selected", self._on_joint_selected)
        controls.append(self._field("Joint", self.joint_list))
        self.x_spin = Gtk.SpinButton.new_with_range(0.0, 1.0, 0.005)
        self.x_spin.set_digits(3)
        self.y_spin = Gtk.SpinButton.new_with_range(0.0, 1.0, 0.005)
        self.y_spin.set_digits(3)
        self.x_spin.connect("value-changed", self._on_coordinate_changed)
        self.y_spin.connect("value-changed", self._on_coordinate_changed)
        controls.append(self._field("X", self.x_spin))
        controls.append(self._field("Y", self.y_spin))
        reset = Gtk.Button(label="Reset template")
        reset.connect("clicked", lambda *_: self.set_rig(default_rig(self.profile)))
        controls.append(reset)
        self.widget.append(controls)
        self.status = Gtk.Label(label="Starter rig · drag joints or edit X/Y.", xalign=0, wrap=True)
        self.status.add_css_class("s2d-status")
        self.widget.append(self.status)
        self._refresh_coordinates()

    def _field(self, label, widget):
        box = self.Gtk.Box(orientation=self.Gtk.Orientation.VERTICAL, spacing=3)
        title = self.Gtk.Label(label=label, xalign=0)
        title.add_css_class("s2d-status")
        box.append(title)
        box.append(widget)
        return box

    def _on_joint_selected(self, *_):
        item = self.joint_list.get_selected_item()
        if item:
            self.selected_name = item.get_string()
            self._refresh_coordinates()
            self.area.queue_draw()

    def _selected_node(self):
        return next((n for n in self.rig["nodes"] if n["name"] == self.selected_name), None)

    def _refresh_coordinates(self):
        node = self._selected_node()
        if not node:
            return
        self._syncing = True
        self.x_spin.set_value(float(node["x"]))
        self.y_spin.set_value(float(node["y"]))
        self._syncing = False

    def _on_coordinate_changed(self, *_):
        if self._syncing:
            return
        node = self._selected_node()
        if node:
            node["x"] = self.x_spin.get_value()
            node["y"] = self.y_spin.get_value()
            self.status.set_text(f"{self.selected_name}: X {node['x']:.3f}, Y {node['y']:.3f}")
            self.area.queue_draw()

    def set_profile(self, profile: str):
        self.profile = profile
        self.set_rig(default_rig(profile))

    def set_rig(self, rig: dict[str, Any]):
        self.rig = validate_rig(deepcopy(rig))
        names = [str(n["name"]) for n in self.rig["nodes"]]
        self.joint_list.set_model(self.Gtk.StringList.new(names))
        self.selected_name = names[0]
        self.joint_list.set_selected(0)
        self._refresh_coordinates()
        auto = self.rig.get("auto_rig", {})
        method = auto.get("method", "edited rig") if isinstance(auto, dict) else "edited rig"
        self.status.set_text(f"{len(names)} joints · {method} · normalized source-image coordinates")
        self.area.queue_draw()

    def get_rig(self) -> dict[str, Any]:
        return validate_rig(deepcopy(self.rig))

    def get_rig_json(self) -> str:
        return json.dumps(self.get_rig(), ensure_ascii=False, indent=2)

    def _draw(self, _area, ctx, width, height):
        transform = self._draw_background(ctx, width, height)
        ctx.save()
        ctx.translate(transform.offset_x, transform.offset_y)
        ctx.scale(transform.scale, transform.scale)
        iw, ih = self._image_size
        nodes = {n["name"]: n for n in self.rig["nodes"]}
        ctx.set_line_width(max(1.5, 2.2 / max(transform.scale, 0.01)))
        ctx.set_line_cap(1)
        ctx.set_source_rgba(0.15, 0.78, 0.95, 0.95)
        for node in self.rig["nodes"]:
            parent = node.get("parent")
            if parent in nodes:
                p = nodes[parent]
                ctx.move_to(float(p["x"]) * iw, float(p["y"]) * ih)
                ctx.line_to(float(node["x"]) * iw, float(node["y"]) * ih)
                ctx.stroke()
        for node in self.rig["nodes"]:
            x, y = float(node["x"]) * iw, float(node["y"]) * ih
            selected = node["name"] == self.selected_name
            # Keep interaction targets a stable screen-space size when the full
            # character image is fitted into a short, wide GTK canvas.
            radius = (8.0 if selected else 6.0) / max(transform.scale, 0.01)
            ctx.set_source_rgba(1.0, 0.55, 0.16, 1.0) if selected else ctx.set_source_rgba(0.96, 0.92, 0.80, 0.95)
            ctx.arc(x, y, radius, 0, 6.283185307179586)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.05, 0.05, 0.06, 0.9)
            ctx.set_line_width(1.5 / max(transform.scale, 0.01))
            ctx.stroke()
            if selected:
                ctx.set_source_rgba(1.0, 1.0, 1.0, 0.96)
                ctx.set_font_size(12.0 / max(transform.scale, 0.01))
                ctx.move_to(x + 10, y - 8)
                ctx.show_text(str(node["name"]))
        ctx.restore()

    def _nearest_node(self, x: float, y: float):
        best_name, best_dist = None, 1e9
        view_size = (self.area.get_width() or 760, self.area.get_height() or 360)
        for node in self.rig["nodes"]:
            px, py = normalized_to_view((float(node["x"]), float(node["y"])), self._image_size, view_size)
            dist = ((px - x) ** 2 + (py - y) ** 2) ** 0.5
            if dist < best_dist:
                best_name, best_dist = node["name"], dist
        return best_name if best_dist <= 24 else None

    def _drag_begin(self, _gesture, x, y):
        self._drag_origin = (float(x), float(y))
        self._dragged_name = self._nearest_node(x, y)
        if self._dragged_name:
            self.selected_name = self._dragged_name
            names = [n["name"] for n in self.rig["nodes"]]
            self._syncing = True
            self.joint_list.set_selected(names.index(self.selected_name))
            self._syncing = False
            self._refresh_coordinates()

    def _drag_update(self, _gesture, offset_x, offset_y):
        if not self._dragged_name:
            return
        point = self._view_to_normalized(self._drag_origin[0] + float(offset_x), self._drag_origin[1] + float(offset_y))
        if point is None:
            return
        node = next(n for n in self.rig["nodes"] if n["name"] == self._dragged_name)
        node["x"], node["y"] = point
        self._refresh_coordinates()
        self.status.set_text(f"{self._dragged_name}: X {point[0]:.3f}, Y {point[1]:.3f}")
        self.area.queue_draw()

    def _drag_end(self, *_):
        self._dragged_name = None


class GTKSeatEditor(_ImageCanvasBase):
    """Visual mount-seat placement canvas with editable normalized coordinates."""

    def __init__(self, Gtk: Any, rider_count: int = 2, height: int = 300):
        self.Gtk = Gtk
        self.layout = default_mount_seat_layout(rider_count)
        self.selected_index = 0
        self._syncing = False
        self.widget = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        heading = Gtk.Label(label="Visual rider-seat editor", xalign=0)
        heading.add_css_class("s2d-card-title")
        self.widget.append(heading)
        hint = Gtk.Label(label="Choose rider images, then drag each numbered seat onto the saddle or mount position. Coordinates are normalized to the mount image.", xalign=0, wrap=True)
        hint.add_css_class("s2d-status")
        self.widget.append(hint)
        self._init_image_canvas(Gtk, height)
        frame = Gtk.Frame()
        frame.set_child(self.area)
        self.widget.append(frame)
        controls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self.seat_list = Gtk.DropDown.new_from_strings([s["name"] for s in self.layout["seats"]])
        self.seat_list.set_hexpand(True)
        self.seat_list.connect("notify::selected", self._on_seat_selected)
        controls.append(self._field("Rider seat", self.seat_list))
        self.x_spin = Gtk.SpinButton.new_with_range(0, 1, .005)
        self.x_spin.set_digits(3)
        self.y_spin = Gtk.SpinButton.new_with_range(0, 1, .005)
        self.y_spin.set_digits(3)
        self.scale_spin = Gtk.SpinButton.new_with_range(.08, 1.5, .01)
        self.scale_spin.set_digits(2)
        self.x_spin.connect("value-changed", self._on_coordinate_changed)
        self.y_spin.connect("value-changed", self._on_coordinate_changed)
        self.scale_spin.connect("value-changed", self._on_coordinate_changed)
        controls.append(self._field("X", self.x_spin))
        controls.append(self._field("Y", self.y_spin))
        controls.append(self._field("Scale", self.scale_spin))
        reset = Gtk.Button(label="Reset seats")
        reset.connect("clicked", lambda *_: self.set_layout(default_mount_seat_layout(len(self.layout["seats"]))))
        controls.append(reset)
        self.widget.append(controls)
        self.status = Gtk.Label(label="Drag a numbered seat to position a rider.", xalign=0, wrap=True)
        self.status.add_css_class("s2d-status")
        self.widget.append(self.status)
        self._refresh_controls()

    def _field(self, label, widget):
        box = self.Gtk.Box(orientation=self.Gtk.Orientation.VERTICAL, spacing=3)
        title = self.Gtk.Label(label=label, xalign=0)
        title.add_css_class("s2d-status")
        box.append(title)
        box.append(widget)
        return box

    def set_layout(self, layout: dict[str, Any]):
        count = len(layout.get("seats", []))
        self.layout = parse_mount_layout(layout, max(1, count))
        names = [s["name"] for s in self.layout["seats"]]
        self.seat_list.set_model(self.Gtk.StringList.new(names))
        self.selected_index = 0
        self.seat_list.set_selected(0)
        self._refresh_controls()
        self.area.queue_draw()

    def get_layout(self) -> dict[str, Any]:
        return deepcopy(self.layout)

    def get_layout_json(self) -> str:
        return json.dumps(self.get_layout(), ensure_ascii=False, indent=2)

    def _on_seat_selected(self, *_):
        self.selected_index = int(self.seat_list.get_selected())
        self._refresh_controls()
        self.area.queue_draw()

    def _selected_seat(self):
        seats = self.layout.get("seats", [])
        return seats[self.selected_index] if 0 <= self.selected_index < len(seats) else None

    def _refresh_controls(self):
        seat = self._selected_seat()
        if not seat:
            return
        self._syncing = True
        self.x_spin.set_value(float(seat["x"]))
        self.y_spin.set_value(float(seat["y"]))
        self.scale_spin.set_value(float(seat["scale"]))
        self._syncing = False

    def _on_coordinate_changed(self, *_):
        if self._syncing:
            return
        seat = self._selected_seat()
        if seat:
            seat["x"] = self.x_spin.get_value()
            seat["y"] = self.y_spin.get_value()
            seat["scale"] = self.scale_spin.get_value()
            self.status.set_text(f"{seat['name']}: X {seat['x']:.3f}, Y {seat['y']:.3f}, scale {seat['scale']:.2f}")
            self.area.queue_draw()

    def _draw(self, _area, ctx, width, height):
        transform = self._draw_background(ctx, width, height)
        ctx.save()
        ctx.translate(transform.offset_x, transform.offset_y)
        ctx.scale(transform.scale, transform.scale)
        iw, ih = self._image_size
        for index, seat in enumerate(self.layout["seats"]):
            x, y = float(seat["x"]) * iw, float(seat["y"]) * ih
            ctx.set_source_rgba(1.0, .52, .12, .96) if index == self.selected_index else ctx.set_source_rgba(.15, .78, .95, .95)
            ctx.arc(x, y, 12.0 / max(transform.scale, 0.01), 0, 6.283185307179586)
            ctx.fill()
            ctx.set_source_rgb(.06, .06, .07)
            ctx.set_font_size(13.0 / max(transform.scale, 0.01))
            ctx.move_to(x - 4, y + 4)
            ctx.show_text(str(index + 1))
            ctx.set_source_rgba(1, 1, 1, .95)
            ctx.set_font_size(14.0 / max(transform.scale, 0.01))
            ctx.move_to(x + 18, y - 8)
            ctx.show_text(str(seat.get("name", f"rider_{index+1}")))
        ctx.restore()

    def _nearest_seat(self, x, y):
        best_index, best_dist = None, 1e9
        view_size = (self.area.get_width() or 760, self.area.get_height() or 360)
        for index, seat in enumerate(self.layout["seats"]):
            px, py = normalized_to_view((float(seat["x"]), float(seat["y"])), self._image_size, view_size)
            dist = ((px - x) ** 2 + (py - y) ** 2) ** .5
            if dist < best_dist:
                best_index, best_dist = index, dist
        return best_index if best_dist <= 28 else None

    def _drag_begin(self, _gesture, x, y):
        self._drag_origin = (float(x), float(y))
        self._dragged_name = self._nearest_seat(x, y)
        if self._dragged_name is not None:
            self.selected_index = self._dragged_name
            self.seat_list.set_selected(self.selected_index)

    def _drag_update(self, _gesture, offset_x, offset_y):
        if self._dragged_name is None:
            return
        point = self._view_to_normalized(self._drag_origin[0] + float(offset_x), self._drag_origin[1] + float(offset_y))
        if point is None:
            return
        seat = self.layout["seats"][self._dragged_name]
        seat["x"], seat["y"] = point
        self._refresh_controls()
        self.status.set_text(f"{seat['name']}: X {point[0]:.3f}, Y {point[1]:.3f}")
        self.area.queue_draw()

    def _drag_end(self, *_):
        self._dragged_name = None
