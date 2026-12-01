"""Optional OpenCL kernels for older Intel integrated graphics.

This module does not route PyTorch/Diffusers through Intel graphics. It only
accelerates lightweight, embarrassingly-parallel image operations through an
already-installed Intel OpenCL ICD (for example, a legacy Haswell driver).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from .runtime import get_intel_opencl_device


_HEIGHT_NORMAL_KERNEL = r"""
__kernel void height_to_normal(
    __global const uchar *gray,
    __global const uchar *alpha,
    __global const uchar *selection,
    __global uchar *rgba,
    const int width,
    const int height,
    const float strength,
    const int use_selection
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) return;
    const int i = y * width + x;
    const int xl = x > 0 ? x - 1 : x;
    const int xr = x + 1 < width ? x + 1 : x;
    const int yu = y > 0 ? y - 1 : y;
    const int yd = y + 1 < height ? y + 1 : y;
    const float gx = ((float)gray[y * width + xr] - (float)gray[y * width + xl]) / 510.0f;
    const float gy = ((float)gray[yd * width + x] - (float)gray[yu * width + x]) / 510.0f;
    const int selected = (!use_selection || selection[i] > 127) && alpha[i] > 0;
    if (!selected) {
        rgba[4 * i + 0] = 128;
        rgba[4 * i + 1] = 128;
        rgba[4 * i + 2] = 255;
        rgba[4 * i + 3] = alpha[i];
        return;
    }
    float nx = -gx * strength * 8.0f;
    float ny = -gy * strength * 8.0f;
    float nz = 1.0f;
    const float inv_len = rsqrt(nx * nx + ny * ny + nz * nz);
    nx *= inv_len;
    ny *= inv_len;
    nz *= inv_len;
    rgba[4 * i + 0] = convert_uchar_sat_rte((nx * 0.5f + 0.5f) * 255.0f);
    rgba[4 * i + 1] = convert_uchar_sat_rte((ny * 0.5f + 0.5f) * 255.0f);
    rgba[4 * i + 2] = convert_uchar_sat_rte((nz * 0.5f + 0.5f) * 255.0f);
    rgba[4 * i + 3] = alpha[i];
}
"""


@lru_cache(maxsize=8)
def _compiled_program(device_key: tuple[str, str, str]):
    """Compile the OpenCL 1.2 kernel once per detected Intel device/driver."""
    cl, device = get_intel_opencl_device(refresh=True)
    context = cl.Context(devices=[device])
    program = cl.Program(context, _HEIGHT_NORMAL_KERNEL).build(options=["-cl-std=CL1.2"])
    return cl, context, device, program


def height_gradient_normal_map(
    image: Image.Image,
    mask: Image.Image | None = None,
    *,
    strength: float = 2.0,
    blur_radius: float = 1.2,
) -> Image.Image:
    """Create an approximate normal map with an Intel OpenCL GPU kernel.

    Gaussian prefiltering and image conversion remain on CPU; per-pixel gradient,
    normalization and normal encoding run on the Intel GPU. This is intended for
    Haswell-era OpenCL 1.2 devices and makes no claim of accelerating diffusion AI.
    """
    cl, device = get_intel_opencl_device()
    device_key = (
        str(getattr(device, "name", "Intel GPU")),
        str(getattr(device, "driver_version", "unknown")),
        str(getattr(device, "version", "unknown")),
    )
    cl, context, device, program = _compiled_program(device_key)
    queue = cl.CommandQueue(context, device=device)

    rgba = image.convert("RGBA")
    rgb = image.convert("RGB")
    gray = np.ascontiguousarray(
        np.asarray(rgb.convert("L").filter(ImageFilter.GaussianBlur(max(0.0, float(blur_radius)))),
                   dtype=np.uint8)
    )
    alpha = np.ascontiguousarray(np.asarray(rgba.getchannel("A"), dtype=np.uint8))
    if mask is None:
        selection = np.full(gray.shape, 255, dtype=np.uint8)
        use_selection = np.int32(0)
    else:
        selection = np.ascontiguousarray(
            np.asarray(mask.convert("L").resize(rgb.size, Image.Resampling.NEAREST), dtype=np.uint8)
        )
        use_selection = np.int32(1)

    height, width = gray.shape
    output = np.empty((height, width, 4), dtype=np.uint8)
    mf = cl.mem_flags
    gray_buf = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=gray)
    alpha_buf = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=alpha)
    selection_buf = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=selection)
    output_buf = cl.Buffer(context, mf.WRITE_ONLY, output.nbytes)
    program.height_to_normal(
        queue, (width, height), None,
        gray_buf, alpha_buf, selection_buf, output_buf,
        np.int32(width), np.int32(height), np.float32(strength), use_selection,
    )
    cl.enqueue_copy(queue, output, output_buf)
    queue.finish()
    # Neutral +Z RGB under transparent pixels prevents colored atlas fringes.
    transparent = output[..., 3] == 0
    output[transparent, 0] = 128
    output[transparent, 1] = 128
    output[transparent, 2] = 255
    return Image.fromarray(output, mode="RGBA")


def opencl_diagnostics() -> dict[str, Any]:
    """Return detected Intel OpenCL details for the UI/support report."""
    from .runtime import get_intel_opencl_info
    return get_intel_opencl_info(refresh=True)
