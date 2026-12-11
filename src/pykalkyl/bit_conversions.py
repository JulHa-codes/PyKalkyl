"""Column-wise conversions between bits and integer values."""

from numbers import Integral

import numpy as np

from .catalog import _integer


def _width(n):
    width = _integer(np.asarray(n)[()], 1, "n")
    if width > 64:
        raise ValueError("n must be at most 64")
    return width


def _flag(value, name):
    flag = np.asarray(value)
    if flag.ndim != 0 or flag.dtype.kind not in "buif" or flag[()] not in (0, 1):
        raise ValueError(f"{name} must be a logical scalar or 0 or 1")
    return bool(flag)


def _input_array(x, *, logical=False):
    values = np.asarray(x)
    if values.ndim > 3:
        raise ValueError("x must be a scalar, vector, matrix, or 3-D array")
    kind = values.dtype.kind
    if kind in "iu" or (logical and kind == "b"):
        return values
    if kind == "f" and values.dtype.itemsize in (4, 8):
        return values
    raise ValueError("x must contain supported real numeric values")


def _bit_positions(width, ndim, msbfirst):
    positions = np.arange(width, dtype=np.uint64)
    if msbfirst:
        positions = positions[::-1]
    return positions.reshape((width,) + (1,) * (ndim - 1))


def _decoded_dtype(dtype, decoded, width, signed):
    if dtype.kind == "b":
        return np.float64
    if dtype.kind == "f":
        return dtype

    candidates = (np.int8, np.int16, np.int32, np.int64) if signed else (
        np.uint8, np.uint16, np.uint32, np.uint64
    )
    if signed and dtype.kind == "u":
        return next(candidate for candidate in candidates if np.iinfo(candidate).bits >= width)

    lowest = int(decoded.min(initial=0))
    highest = int(decoded.max(initial=0))
    for candidate in (dtype, *candidates[:-1]):
        limits = np.iinfo(candidate)
        if limits.min <= lowest and highest <= limits.max:
            return candidate
    return candidates[-1]


def bit2int(x, n, msbfirst=True, *, IsSigned=False):
    """Decode groups of n bits along the first axis, up to 64 bits per group.

    Group a flat input as one bit stream. Explicit matrix columns and 3-D
    batches are decoded independently. Set msbfirst=False for LSB-first
    groups and IsSigned=True to interpret each group in two's complement.

    Example: bit2int([1, 0, 1, 0, 1, 1], 3)
    """
    width = _width(n)
    msbfirst = _flag(msbfirst, "msbfirst")
    signed = _flag(IsSigned, "IsSigned")
    bits = _input_array(x, logical=True)
    values = np.atleast_1d(bits)
    rows, remainder = divmod(values.shape[0], width)
    if remainder:
        raise ValueError("The number of rows in x must be a multiple of n")
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("x must contain only 0 and 1")

    groups = values.reshape(rows, width, *values.shape[1:])
    positions = _bit_positions(width, values.ndim, msbfirst)
    shifted = np.left_shift(groups, positions, dtype=np.uint64, casting="unsafe")
    decoded = shifted.sum(axis=1, dtype=np.uint64)
    if signed:
        sign_bit = np.uint64(1 << (width - 1))
        # Subtract in unsigned arithmetic, then interpret the 64 bits as signed.
        decoded = ((decoded ^ sign_bit) - sign_bit).view(np.int64)

    result = decoded.astype(_decoded_dtype(bits.dtype, decoded, width, signed), copy=False)
    return result[0] if bits.ndim == 0 else result


def _integer_patterns(x, values, width):
    dtype = values.dtype
    if dtype.kind in "iu":
        bit_dtype = np.int8 if dtype.kind == "i" else np.uint8
        return values.astype(np.uint64, copy=False), bit_dtype

    if not np.isfinite(values).all() or np.any(values != np.trunc(values)):
        raise ValueError("x must contain finite integer values")
    precision = np.finfo(dtype).nmant + 1
    modulus = 1 << width
    if not isinstance(x, np.ndarray) and np.any(np.abs(values) >= 2**precision):
        # Mixed signed and unsigned integers can be inferred as float64.
        # Read the original sequence before extracting its low bits.
        exact = np.asarray(x, dtype=object)
        if all(isinstance(value, Integral) for value in exact.flat):
            integers = [int(value) for value in exact.flat]
            lowest = min(integers)
            if lowest < -(1 << 63) or max(integers) >= 1 << 64:
                raise ValueError("x integers must fit in signed or unsigned 64 bits")
            dtype = np.int8 if lowest < 0 else np.uint8
        elif width > precision:
            raise ValueError(f"n must be at most {precision} for {dtype} input")
        patterns = np.fromiter((int(value) % modulus for value in exact.flat),
                               dtype=np.uint64, count=values.size)
        return patterns.reshape(values.shape), dtype

    if width > precision:
        raise ValueError(f"n must be at most {precision} for {dtype} input")
    patterns = np.remainder(values, float(modulus)).astype(np.uint64)
    return patterns, dtype


def int2bit(x, n, msbfirst=True):
    """Expand each integer to its n low bits along the first axis.

    Treat a flat input as one row. Negative integers use two's complement.
    Set msbfirst=False to put the least significant bit first in each group.
    Floating-point inputs accept widths up to 24 (single) or 53 (double).

    Example: int2bit([12, 5], 4)
    """
    width = _width(n)
    msbfirst = _flag(msbfirst, "msbfirst")
    values = np.atleast_2d(_input_array(x))
    patterns, dtype = _integer_patterns(x, values, width)
    positions = _bit_positions(width, patterns.ndim, msbfirst)
    bits = np.right_shift(patterns[:, None, ...], positions)
    bits &= np.uint64(1)
    return bits.reshape(values.shape[0] * width, *values.shape[1:]).astype(dtype, copy=False)
