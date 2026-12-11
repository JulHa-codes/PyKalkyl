"""Machine precision and range for built-in numeric types."""

import numpy as np

from .bitwise_m25 import INTEGER_TYPES
from .cast_m24 import _numeric_array


_FLOATS = {"single": np.dtype(np.float32), "double": np.dtype(np.float64)}


def _floating_type(typename, like):
    if like is not None:
        if typename is not None:
            raise TypeError("Specify typename or like")
        dtype = np.asarray(like).real.dtype
        if dtype not in _FLOATS.values():
            raise ValueError("Use a single- or double-precision prototype")
        return dtype
    if typename is None:
        typename = "double"
    if typename not in _FLOATS:
        raise ValueError("Floating-point type must be 'single' or 'double'")
    return _FLOATS[typename]


def _integer_type(typename, like):
    if like is not None:
        if typename is not None:
            raise TypeError("Specify typename or like")
        typename = np.asarray(like).dtype.name
    if typename is None:
        typename = "int32"
    if typename not in INTEGER_TYPES:
        raise ValueError("Choose a built-in signed or unsigned integer type")
    return np.dtype(typename)


def eps(x=None, *, like=None):
    """Return floating-point epsilon or the positive spacing at abs(x).

    Specify 'single', 'double' or like to choose precision, or give numeric values.

    Example: eps([0, 0.5, 1, 2])
    """
    if like is not None or x is None or isinstance(x, str):
        dtype = _floating_type(x, like)
        return dtype.type(np.finfo(dtype).eps)
    value = _numeric_array(x)
    size = np.abs(value) if value.dtype.kind in "fc" else np.abs(value.astype(np.float64))
    info = np.finfo(size.dtype)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        spacing = np.spacing(size)
        # The ULP at realmax has no representable neighbor above it.
        return np.where(size == info.max, size - np.nextafter(size, size.dtype.type(0)), spacing)[()]


def realmin(typename=None, *, like=None):
    """Return the smallest positive normal number in single or double precision.

    Example: realmin('single')
    """
    return np.finfo(_floating_type(typename, like)).tiny


def realmax(typename=None, *, like=None):
    """Return the largest finite number in single or double precision.

    Example: realmax('single')
    """
    return np.finfo(_floating_type(typename, like)).max


def flintmax(typename=None, *, like=None):
    """Return the greatest floating-point integer with consecutive smaller integers.

    Example: flintmax('single')
    """
    dtype = _floating_type(typename, like)
    return dtype.type(1 << (np.finfo(dtype).nmant + 1))


def intmin(typename=None, *, like=None):
    """Return the minimum of a fixed-width integer type, defaulting to int32.

    Example: intmin('int64')
    """
    dtype = _integer_type(typename, like)
    return dtype.type(np.iinfo(dtype).min)


def intmax(typename=None, *, like=None):
    """Return the maximum of a fixed-width integer type, defaulting to int32.

    Example: intmax('uint64')
    """
    dtype = _integer_type(typename, like)
    return dtype.type(np.iinfo(dtype).max)
