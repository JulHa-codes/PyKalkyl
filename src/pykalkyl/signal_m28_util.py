"""Shared validation helpers for the M28 signal modules."""

import numpy as np


def _outputs(nargout, *values):
    count = _whole(nargout, 1, "nargout")
    if count > len(values):
        raise ValueError(f"nargout must be between 1 and {len(values)}")
    return values[0] if count == 1 else values[:count]


def _whole(value, minimum, name):
    raw = np.asarray(value)
    if raw.size != 1 or raw.dtype.kind not in "biuf" or float(raw) != int(float(raw)) or int(float(raw)) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(float(raw))


def _scalar(value, name):
    raw = np.asarray(value)
    if raw.size != 1 or raw.dtype.kind not in "biuf" or not np.isfinite(float(raw)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(raw)


def _real_vector(x, name, allow_nan=False):
    raw = np.asarray(x)
    if raw.dtype.kind not in "biuf" or raw.size == 0 or (raw.ndim == 2 and 1 not in raw.shape) or raw.ndim > 2:
        raise ValueError(f"{name} must be a nonempty real vector")
    values = raw.astype(float).ravel()
    bad = np.isinf(values) if allow_nan else ~np.isfinite(values)
    if bad.any():
        raise ValueError(f"{name} must contain finite values")
    return values
