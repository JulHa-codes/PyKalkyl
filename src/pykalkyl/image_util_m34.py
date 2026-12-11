"""Shared helpers for the M34 image, vision, point-cloud and medical-imaging commands."""

import numpy as np
from scipy import ndimage as ndi

from .image_util_m32 import (binary, choice, coerce, cube, gray, outputs, points, real, rgb, scalar, to_class,  # noqa: F401
                             vector, xyz_points)


def image_any(image, label="A"):
    """Return (float image in the class range, dtype) for a 2-D or M-by-N-by-3 image."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return rgb(image, label)
    return gray(image, label)


def luminance(img):
    if img.ndim == 2:
        return img
    return img @ np.array([0.2126, 0.7152, 0.0722])


def rng_for(seed):
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is not None:
        seed = int(scalar(seed, "seed", integer=True))
    return np.random.default_rng(seed)


def box_mean(a, radius):
    return ndi.uniform_filter(a, size=2 * int(radius) + 1, mode="nearest")


def guided_filter(guide, src, radius, eps):
    """Gray-guide guided filter (box-window linear model) applied to a single channel."""
    mean_g = box_mean(guide, radius)
    mean_s = box_mean(src, radius)
    var_g = box_mean(guide * guide, radius) - mean_g ** 2
    cov = box_mean(guide * src, radius) - mean_g * mean_s
    a = cov / (var_g + eps)
    b = mean_s - a * mean_g
    return box_mean(a, radius) * guide + box_mean(b, radius)


def gauss_down(a):
    """Low-pass and decimate a 2-D (or channel-last) array by two."""
    sig = (1, 1, 0)[: a.ndim]
    return ndi.gaussian_filter(a, sig, mode="nearest")[::2, ::2]


def resize_to(a, shape):
    """Bilinear resize of a 2-D or channel-last array to the given spatial shape."""
    factors = [shape[0] / a.shape[0], shape[1] / a.shape[1]] + [1.0] * (a.ndim - 2)
    out = ndi.zoom(a, factors, order=1, mode="nearest")
    if out.shape[:2] != tuple(shape):
        pad = [(0, max(0, shape[0] - out.shape[0])), (0, max(0, shape[1] - out.shape[1]))] + [(0, 0)] * (a.ndim - 2)
        out = np.pad(out, pad, mode="edge")[: shape[0], : shape[1]]
    return out


def mesh_xy(shape):
    """One-based pixel-center coordinate grids (x = column, y = row)."""
    y, x = np.mgrid[1:shape[0] + 1, 1:shape[1] + 1].astype(float)
    return x, y


def sample_xy(image, x, y, order=1, cval=np.nan):
    """Sample an image at one-based (x, y) positions with linear interpolation."""
    return ndi.map_coordinates(image, [y - 1.0, x - 1.0], order=order, mode="constant", cval=cval)


def sample_rows_cols(image, rows, cols, order=1):
    return ndi.map_coordinates(image, [rows, cols], order=order, mode="nearest")


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)
