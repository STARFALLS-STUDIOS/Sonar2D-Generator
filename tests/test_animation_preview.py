from pathlib import Path

from PIL import Image

from app import _gif_preview_bytes, gif_preview_html


def test_gif_preview_embeds_real_animated_gif(tmp_path):
    first = Image.new("RGBA", (12, 12), (255, 0, 0, 255))
    second = Image.new("RGBA", (12, 12), (0, 0, 255, 255))
    gif = tmp_path / "preview.gif"
    first.save(gif, save_all=True, append_images=[second], duration=[90, 110], loop=0, disposal=2)
    html = gif_preview_html(gif)
    assert "data:image/gif;base64," in html
    assert "Generated animated sprite preview" in html


def test_gif_preview_handles_missing_and_oversized_results(tmp_path):
    assert "will appear here" in gif_preview_html(None)
    path = tmp_path / "large.gif"
    path.write_bytes(b"x" * (32 * 1024 * 1024 + 1))
    html = gif_preview_html(path)
    assert "could not be embedded in this preview" in html


def test_large_gif_gets_a_smaller_animated_preview_without_touching_original(tmp_path):
    import numpy as np
    from io import BytesIO

    rng = np.random.default_rng(23)
    frames = [Image.fromarray(rng.integers(0, 256, (768, 768, 3), dtype=np.uint8), "RGB") for _ in range(4)]
    path = tmp_path / "large-animation.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[70] * len(frames), loop=0, disposal=2)
    original = path.read_bytes()
    budget = min(300_000, max(32_000, len(original) // 3))
    assert len(original) > budget
    preview = _gif_preview_bytes(path, max_bytes=budget)
    assert len(preview) <= budget
    assert path.read_bytes() == original
    with Image.open(BytesIO(preview)) as compact:
        assert compact.n_frames == len(frames)
        assert max(compact.size) < 768
