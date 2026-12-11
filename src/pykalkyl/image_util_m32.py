"""Shared validation helpers for the M32 image, vision and point-cloud commands."""

import numpy as np

from .catalog import _integer
from .image import _FLOAT_TYPES, _INTENSITY_TYPES, _image_array, _intensity_limits, _normalized_intensities

_ALL_NUMERIC = _INTENSITY_TYPES


def real(value, label="Input"):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must contain finite real numbers")
    return a.astype(float)


def scalar(value, label="Input", minimum=None, maximum=None, integer=False, exclusive_min=False):
    a = real(value, label)
    if a.size != 1:
        raise ValueError(f"{label} must be a real scalar")
    v = float(a.reshape(-1)[0])
    if integer and v != int(v):
        raise ValueError(f"{label} must be an integer")
    if minimum is not None and (v <= minimum if exclusive_min else v < minimum):
        raise ValueError(f"{label} is below its valid range")
    if maximum is not None and v > maximum:
        raise ValueError(f"{label} is above its valid range")
    return int(v) if integer else v


def vector(value, size, label="Input"):
    a = real(value, label).reshape(-1)
    if a.size != size:
        raise ValueError(f"{label} must have {size} elements")
    return a


def points(value, width, label="Points", minimum=1):
    a = np.atleast_2d(real(value, label))
    if a.ndim != 2 or a.shape[1] != width or len(a) < minimum:
        raise ValueError(f"{label} must be an N-by-{width} array with at least {minimum} rows")
    return a


def choice(value, options, label):
    if not isinstance(value, str) or value.lower() not in options:
        raise ValueError(f"{label} must be one of: " + ", ".join(options))
    return value.lower()


def coerce(image):
    """Treat integer arrays outside the supported image classes (and logicals) as doubles."""
    a = np.asarray(image) if isinstance(image, (np.ndarray, np.generic)) else image
    if isinstance(a, np.ndarray) and (a.dtype.kind == "b" or (a.dtype.kind in "iu" and a.dtype.type not in _ALL_NUMERIC)):
        return a.astype(np.float64)
    return image


def gray(image, label="I"):
    """Return (float image normalized to the class range, original dtype) for a 2-D intensity image."""
    data = np.atleast_2d(_image_array(coerce(image), _INTENSITY_TYPES))
    if data.ndim != 2 or not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must be a finite 2-D grayscale image")
    return _normalized_intensities(data), data.dtype


def rgb(image, label="A"):
    """Return (M-by-N-by-3 float image normalized to the class range, dtype)."""
    data = _image_array(coerce(image), _INTENSITY_TYPES)
    if data.ndim == 2 and data.shape[1] == 3:
        data = data[None]
    if data.ndim != 3 or data.shape[2] != 3 or not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must be a finite M-by-N-by-3 RGB image")
    return _normalized_intensities(data), data.dtype


def cube(image, label="inputData"):
    a = np.asarray(image)
    if a.ndim != 3 or a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or a.size == 0:
        raise ValueError(f"{label} must be a finite M-by-N-by-C numeric array")
    return a.astype(np.float64)


def to_class(values, dtype):
    """Convert float values in the normalized class range back to a numpy dtype."""
    if dtype.kind in "iu":
        low, high = _intensity_limits(dtype)
        return np.clip(np.round(values * (high - low) + low), low, high).astype(dtype)
    return values.astype(dtype)


def binary(value, label="BW", ndim=2):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must be a finite numeric or logical array")
    a = a != 0
    if ndim == 2:
        a = np.atleast_2d(a)
    if a.ndim != ndim:
        raise ValueError(f"{label} must be a {ndim}-D binary array")
    return a


def outputs(nargout, *values):
    n = _integer(nargout, 1, "nargout")
    if n > len(values):
        raise ValueError(f"nargout must be between 1 and {len(values)}")
    return values[0] if n == 1 else values[:n]


def intrinsic_matrix(value):
    """Accept a cameraIntrinsics dictionary or a premultiplying 3-by-3 K."""
    if isinstance(value, dict):
        if "K" not in value:
            raise ValueError("Supply a cameraIntrinsics dictionary or a 3-by-3 intrinsic matrix")
        value = value["K"]
    k = real(value, "Intrinsic matrix")
    if k.shape != (3, 3) or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]) or k[1, 0] != 0:
        raise ValueError("Intrinsic matrix must be 3-by-3, upper triangular with positive focal lengths")
    return k


def xyz_points(value, label="ptCloud"):
    """Accept a pointCloud dictionary or an N-by-3 / M-by-N-by-3 array; return finite rows and their indices."""
    raw = value["Location"] if isinstance(value, dict) and "Location" in value else value
    a = np.asarray(raw, dtype=float) if np.asarray(raw).dtype.kind in "biuf" else None
    if a is None or a.ndim not in (2, 3) or a.shape[-1] != 3:
        raise ValueError(f"{label} must be a pointCloud dictionary or an N-by-3 array")
    flat = a.reshape(-1, 3, order="F") if a.ndim == 3 else a
    ok = np.isfinite(flat).all(axis=1)
    return flat, ok
