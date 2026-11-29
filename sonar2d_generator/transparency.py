"""Optional foreground extraction for sprite frames."""
from __future__ import annotations

from io import BytesIO
from PIL import Image

_SESSION = None


def remove_background(image: Image.Image, model_name: str = "u2net") -> Image.Image:
    """Return an RGBA foreground cutout using rembg's CPU ONNX session."""
    global _SESSION
    try:
        from rembg import new_session, remove
    except ImportError as exc:
        raise RuntimeError(
            "Background removal is optional. Install requirements-background-removal.txt first."
        ) from exc

    if _SESSION is None:
        _SESSION = new_session(model_name, providers=["CPUExecutionProvider"])

    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    result = remove(buffer.getvalue(), session=_SESSION, only_mask=False, alpha_matting=False)
    return Image.open(BytesIO(result)).convert("RGBA")
