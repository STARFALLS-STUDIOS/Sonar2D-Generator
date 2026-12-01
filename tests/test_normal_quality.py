import numpy as np
from PIL import Image, ImageDraw

from sonar2d_generator.normals import (
    detect_pixel_art_profile,
    height_gradient_normal_map,
    refine_normal_map,
)


def test_pixel_art_detection_recognizes_nearest_neighbor_grid():
    base = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    draw = ImageDraw.Draw(base)
    draw.rectangle((2, 2, 5, 13), fill=(220, 40, 40, 255))
    draw.rectangle((6, 10, 13, 13), fill=(40, 160, 220, 255))
    pixel_art = base.resize((128, 128), Image.Resampling.NEAREST)
    assert detect_pixel_art_profile(pixel_art)


def test_pixel_art_detection_does_not_classify_smooth_gradient():
    yy, xx = np.mgrid[:128, :128]
    rgb = np.stack([xx * 2, yy * 2, (xx + yy)], axis=-1).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(rgb, "RGB").convert("RGBA")
    assert not detect_pixel_art_profile(image)


def test_normal_refinement_preserves_exact_canvas_and_alpha():
    source = Image.new("RGBA", (64, 48), (0, 0, 0, 0))
    draw = ImageDraw.Draw(source)
    draw.rounded_rectangle((8, 5, 56, 42), radius=8, fill=(180, 90, 40, 180))
    base = Image.new("RGBA", source.size, (128, 128, 255, 255))
    result = refine_normal_map(source, base)
    assert result.size == source.size
    assert np.array_equal(np.asarray(result.getchannel("A")), np.asarray(source.getchannel("A")))
    result_arr = np.asarray(result)
    transparent = np.asarray(source.getchannel("A")) == 0
    assert np.all(result_arr[transparent, :3] == np.array([128, 128, 255]))


def test_cpu_normal_map_supports_pixel_art_seamless_and_directx_channels():
    yy, xx = np.mgrid[:64, :64]
    height = (128 + 50 * np.sin(xx * 2 * np.pi / 64) + 40 * np.cos(yy * 2 * np.pi / 64)).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(np.dstack([height, height, height]), "RGB").convert("RGBA")
    opengl = np.asarray(height_gradient_normal_map(image, strength=2.0, seamless=True))
    directx = np.asarray(height_gradient_normal_map(image, strength=2.0, seamless=True, flip_green=True))
    assert opengl.shape == (64, 64, 4)
    assert np.array_equal(opengl[..., 0], directx[..., 0])
    assert np.all(np.abs(opengl[..., 1].astype(int) + directx[..., 1].astype(int) - 255) <= 1)


def test_normal_generation_for_opaque_image_uses_neutral_flat_z_where_no_relief():
    image = Image.new("RGBA", (32, 32), (128, 128, 128, 255))
    result = np.asarray(height_gradient_normal_map(image, strength=0.0, silhouette_strength=0.0))
    assert result.shape == (32, 32, 4)
    assert np.all(result[..., 2] >= 254)
    assert np.all(result[..., 3] == 255)


def test_pixel_profile_does_not_classify_tiny_flat_placeholders():
    flat = Image.new("RGBA", (4, 4), (40, 50, 60, 255))
    assert not detect_pixel_art_profile(flat)


def test_cpu_normal_detail_strength_can_disable_material_gradients():
    yy, xx = np.mgrid[:48, :48]
    value = (120 + 70 * np.sin(xx / 5.0) + 30 * np.cos(yy / 4.0)).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(np.dstack([value, value, value]), "RGB").convert("RGBA")
    normal = np.asarray(height_gradient_normal_map(
        image, strength=2.0, detail_strength=0.0, silhouette_strength=0.0
    ))
    assert np.all(np.abs(normal[..., 0].astype(int) - 128) <= 1)
    assert np.all(np.abs(normal[..., 1].astype(int) - 128) <= 1)
    assert np.all(normal[..., 2] >= 254)
