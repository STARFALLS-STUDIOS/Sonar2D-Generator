from __future__ import annotations

import numpy as np
from PIL import Image

from sonar2d_generator.gtk_mask_editor import MaskBuffer, ViewTransform


def test_view_transform_letterboxes_and_maps_points():
    transform = ViewTransform.contain((200, 100), (300, 300))
    assert transform.scale == 1.5
    assert transform.offset_x == 0
    assert transform.offset_y == 75
    assert transform.to_image(150, 150) == (100.0, 50.0)
    assert transform.to_image(150, 40) is None


def test_mask_buffer_paints_in_image_coordinates_and_can_undo():
    buffer = MaskBuffer((100, 50))
    changed = buffer.paint_widget_segment((75, 75), (225, 225), (300, 300), 8)
    assert changed is True
    mask = buffer.get_mask()
    assert mask is not None
    arr = np.asarray(mask)
    assert arr.shape == (50, 100)
    assert np.count_nonzero(arr) > 0
    assert buffer.undo() is True
    assert buffer.get_mask() is None


def test_mask_buffer_supports_erase_clear_invert_and_set_mask():
    buffer = MaskBuffer((64, 64))
    buffer.paint_widget_segment((100, 100), (150, 150), (200, 200), 14)
    before = np.asarray(buffer.get_mask()).copy()
    buffer.paint_widget_segment((100, 100), (150, 150), (200, 200), 14, erase=True)
    after = np.asarray(buffer.get_mask())
    assert np.count_nonzero(after) < np.count_nonzero(before)
    buffer.set_mask(Image.new("L", (64, 64), 255))
    assert np.asarray(buffer.get_mask()).min() == 255
    buffer.invert()
    assert np.asarray(buffer.get_mask(only_nonempty=False)).max() == 0
    buffer.clear()
    assert buffer.get_mask() is None
