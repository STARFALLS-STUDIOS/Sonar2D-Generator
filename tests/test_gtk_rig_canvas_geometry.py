from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from sonar2d_generator.gtk_mask_editor import ViewTransform
from sonar2d_generator.gtk_rig_editor import (
    _ImageCanvasBase,
    normalized_to_view,
    view_to_normalized,
)
from sonar2d_generator.rig_autofit import fit_template_to_image


class _FakeCairoContext:
    def __init__(self):
        self.depth = 0
        self.tx = 0.0
        self.ty = 0.0
        self.sx = 1.0
        self.sy = 1.0
        self._stack = []

    def save(self):
        self.depth += 1
        self._stack.append((self.tx, self.ty, self.sx, self.sy))

    def restore(self):
        self.tx, self.ty, self.sx, self.sy = self._stack.pop()
        self.depth -= 1

    def translate(self, x, y):
        self.tx += float(x) * self.sx
        self.ty += float(y) * self.sy

    def scale(self, x, y):
        self.sx *= float(x)
        self.sy *= float(y)

    def set_source_rgb(self, *_): pass
    def set_source_rgba(self, *_): pass
    def paint(self): pass
    def set_line_width(self, *_): pass
    def move_to(self, *_): pass
    def line_to(self, *_): pass
    def stroke(self): pass


def test_portrait_canvas_mapping_round_trips_and_is_centered():
    image_size = (1236, 1273)
    view_size = (1264, 360)
    point = (0.447, 0.107)
    view = normalized_to_view(point, image_size, view_size)
    returned = view_to_normalized(view, image_size, view_size)
    assert returned == pytest.approx(point, abs=1e-6)
    transform = ViewTransform.contain(image_size, view_size)
    assert transform.offset_x > 0
    assert transform.offset_y == 0
    assert transform.offset_x + image_size[0] * transform.scale <= view_size[0]


def test_draw_background_restores_cairo_transform_before_overlay():
    editor = _ImageCanvasBase.__new__(_ImageCanvasBase)
    editor._image_size = (1236, 1273)
    editor._surface = None
    editor.area = SimpleNamespace(get_width=lambda: 1264, get_height=lambda: 360)
    context = _FakeCairoContext()
    transform = editor._draw_background(context, 1264, 360)
    assert transform.scale > 0
    assert context.depth == 0
    assert context.tx == 0
    assert context.ty == 0
    assert context.sx == 1
    assert context.sy == 1


def _gold_standard_cape_humanoid():
    """Simple art-style fixture with a long right-side cape/tail silhouette."""
    image = Image.new("RGBA", (240, 400), (255, 255, 255, 255))
    draw = ImageDraw.Draw(image)
    # Tall stylized head/helmet and torso sit left of the full silhouette centre.
    draw.polygon([(104, 4), (144, 7), (137, 48), (120, 68), (94, 49)], fill=(25, 22, 30, 255))
    draw.polygon([(94, 62), (143, 60), (165, 138), (153, 222), (87, 220), (75, 140)], fill=(35, 30, 42, 255))
    # Shoulders and forearms.
    draw.polygon([(91, 83), (72, 91), (48, 165), (66, 176), (105, 119)], fill=(35, 30, 42, 255))
    draw.polygon([(143, 82), (168, 94), (180, 160), (163, 175), (137, 119)], fill=(35, 30, 42, 255))
    draw.ellipse((44, 160, 70, 188), fill=(25, 22, 30, 255))
    draw.ellipse((160, 159, 184, 188), fill=(25, 22, 30, 255))
    # Separate legs and boots.
    draw.polygon([(91, 208), (119, 210), (111, 325), (91, 326)], fill=(28, 26, 34, 255))
    draw.polygon([(124, 210), (151, 208), (157, 326), (137, 326)], fill=(28, 26, 34, 255))
    draw.polygon([(82, 315), (112, 315), (116, 358), (69, 358)], fill=(20, 20, 25, 255))
    draw.polygon([(136, 315), (162, 315), (180, 358), (132, 358)], fill=(20, 20, 25, 255))
    # Dramatic cape extending far to the right; it must not pull the pelvis there.
    draw.polygon([(143, 84), (175, 105), (239, 260), (235, 340), (180, 305), (153, 223)], fill=(45, 25, 42, 255))
    return image


def test_stylized_humanoid_fit_uses_body_axis_and_separate_legs_not_cape_bbox():
    rig = fit_template_to_image(_gold_standard_cape_humanoid(), "Humanoid")
    report = rig["auto_rig"]
    assert report["method"] == "stylized-humanoid-silhouette-fit"
    assert 0.38 < report["body_axis_x"] < 0.58
    left_x, right_x = report["leg_anchors_x"]
    assert 0.08 < right_x - left_x < 0.25
    nodes = {node["name"]: node for node in rig["nodes"]}
    assert abs(nodes["pelvis"]["x"] - report["body_axis_x"]) < 0.03
    assert nodes["left_knee"]["x"] < nodes["right_knee"]["x"]
    # The cape extends beyond x=.95, but the skeleton root remains near the torso.
    assert nodes["pelvis"]["x"] < 0.60
