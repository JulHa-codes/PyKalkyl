"""Shared argument checks for the M34 optimization, fuzzy, curve and mesh commands."""

import numpy as np


def real_array(value, label, *, allow_inf=False):
    """Return value as a float array and reject non-numeric or invalid entries."""
    try:
        values = np.asarray(value)
    except Exception:
        raise ValueError(f"{label} must be numeric") from None
    if values.dtype.kind not in "biuf":
        raise ValueError(f"{label} must contain real numbers")
    values = values.astype(float)
    bad = np.isnan(values) if allow_inf else ~np.isfinite(values)
    if bad.any():
        raise ValueError(f"{label} contains an invalid numeric value")
    return values


def vector(value, label, *, size=None, allow_inf=False, nonempty=True):
    """Return a flat float vector; optionally demand an exact length."""
    values = real_array(value, label, allow_inf=allow_inf)
    if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape):
        raise ValueError(f"{label} must be a scalar or vector")
    values = values.reshape(-1)
    if nonempty and not values.size:
        raise ValueError(f"{label} must not be empty")
    if size is not None and values.size != size:
        raise ValueError(f"{label} must have {size} elements")
    return values


def integer(value, minimum, label):
    """Return value as an int not below minimum."""
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be an integer of at least {minimum}") from None
    if not np.isfinite(number) or number != int(number) or number < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    return int(number)


def positive(value, label):
    number = real_array(value, label)
    if number.size != 1 or number.item() <= 0:
        raise ValueError(f"{label} must be a positive scalar")
    return float(number.item())


def choice(value, options, label):
    """Match a text value case-insensitively against options and return the canonical entry."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be text")
    for option in options:
        if option.lower() == value.lower():
            return option
    raise ValueError(f"{label} must be one of: " + ", ".join(options))


def merge_options(defaults, supplied, label):
    """Update a copy of the defaults with case-insensitively matched names."""
    result = dict(defaults)
    names = {key.lower(): key for key in defaults}
    for key, value in supplied.items():
        if not isinstance(key, str) or key.lower() not in names:
            raise ValueError(f"'{key}' is not an option of {label}")
        result[names[key.lower()]] = value
    return result


def outputs(nargout, *values):
    nargout = integer(nargout, 1, "nargout")
    if nargout > len(values):
        raise ValueError(f"nargout must be between 1 and {len(values)}")
    return values[0] if nargout == 1 else values[:nargout]
