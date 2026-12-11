"""Dense numeric and logical conversions to the built-in numeric classes."""

import numpy as np


def _numeric_array(value):
    array = np.asarray(value)
    if array.dtype.kind not in "buifc":
        raise TypeError("Dense numeric or logical array is required")
    return array


def _real_array(value):
    array = _numeric_array(value)
    if np.iscomplexobj(array):
        raise ValueError("Real array is required")
    return array


def _combine_complex(real, imaginary, dtype):
    real, imaginary = np.broadcast_arrays(real, imaginary)
    result = np.empty(real.shape, dtype=dtype)
    result.real = real
    result.imag = imaginary
    return result[()]


def complex(a, b=None):
    """Construct a dense complex floating-point array, including zero imaginary parts.

    Two real components must have matching shapes or one must be scalar.
    A single complex input retains its dtype. Real integral inputs use
    complex double storage.

    Example: complex([1, 2, 3], -2)
    """
    real = _numeric_array(a)
    if b is None:
        if np.iscomplexobj(real):
            return real[()]
        dtype = np.complex64 if real.dtype == np.float32 else np.complex128
        return real.astype(dtype, copy=False)[()]
    imaginary = _real_array(b)
    if np.iscomplexobj(real):
        raise ValueError("Both complex components must be real")
    if real.shape != imaginary.shape:
        if real.size == 1:
            real = real.reshape(())
        elif imaginary.size == 1:
            imaginary = imaginary.reshape(())
        else:
            raise ValueError("Complex components must match in shape unless one is scalar")
    dtype = np.complex64 if np.dtype(np.float32) in (real.dtype, imaginary.dtype) else np.complex128
    return _combine_complex(real, imaginary, dtype)


def double(x):
    """Convert a dense numeric or logical input to double precision, retaining complex storage.

    Example: double([True, False])
    """
    array = _numeric_array(x)
    dtype = np.complex128 if np.iscomplexobj(array) else np.float64
    return array.astype(dtype, copy=False)[()]


def single(x):
    """Convert a dense numeric or logical input to single precision, retaining complex storage.

    Example: single([1.5, 3.25])
    """
    array = _numeric_array(x)
    dtype = np.complex64 if np.iscomplexobj(array) else np.float32
    with np.errstate(over="ignore", under="ignore"):
        return array.astype(dtype, copy=False)[()]


def logical(x):
    """Convert nonzero real values to true and zeros to false. Reject NaNs and complex values.

    Example: logical([0, -2, 1])
    """
    array = _real_array(x)
    if np.isnan(array).any():
        raise ValueError("Cannot convert NaN to logical")
    return (array != 0)[()]


def _cast_integer(x, dtype):
    array = _real_array(x)
    limits = np.iinfo(dtype)
    if array.dtype.kind == "f":
        # Compare the stored fraction with 0.5 before adding one, to avoid
        # turning the float immediately below a tie into a tie by addition.
        magnitude = np.abs(np.clip(array.astype(np.float64), limits.min, limits.max))
        whole = np.floor(magnitude)
        magnitude = whole + (magnitude - whole >= 0.5)
        array = np.copysign(np.nan_to_num(magnitude, nan=0.0), array)
        if limits.bits == 64:
            # The floating upper bound rounds to 2^63 or 2^64. Saturate
            # before casting those values, which lie outside integer storage.
            saturated = array >= float(limits.max)
            result = np.where(saturated, 0.0, array).astype(dtype)
            return np.where(saturated, np.asarray(limits.max, dtype=dtype), result)[()]
    elif array.dtype.kind in "iu":
        source = np.iinfo(array.dtype)
        lower = max(limits.min, source.min)
        upper = min(limits.max, source.max)
        array = np.clip(array, lower, upper)
    return array.astype(dtype, copy=False)[()]


def int8(x):
    """Convert real values to signed 8-bit integers with rounding and saturation.

    Example: int8([-200, -1.5, 1.5, 200])
    """
    return _cast_integer(x, np.int8)


def int16(x):
    """Convert real values to signed 16-bit integers with rounding and saturation.

    Example: int16([-40000, 1.5, 40000])
    """
    return _cast_integer(x, np.int16)


def int32(x):
    """Convert real values to signed 32-bit integers with rounding and saturation.

    Example: int32([-3000000000, 1.5, 3000000000])
    """
    return _cast_integer(x, np.int32)


def uint8(x):
    """Convert real values to unsigned 8-bit integers with rounding and saturation.

    Example: uint8([-5, 1.5, 300])
    """
    return _cast_integer(x, np.uint8)


def uint16(x):
    """Convert real values to unsigned 16-bit integers with rounding and saturation.

    Example: uint16([-5, 1.5, 70000])
    """
    return _cast_integer(x, np.uint16)


def uint32(x):
    """Convert real values to unsigned 32-bit integers with rounding and saturation.

    Example: uint32([-5, 1.5, 5000000000])
    """
    return _cast_integer(x, np.uint32)
