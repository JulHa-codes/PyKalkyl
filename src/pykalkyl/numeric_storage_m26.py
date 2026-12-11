"""Integer rounding, numeric byte formats and clipping for dense arrays."""

from math import isfinite

import numpy as np

from .array_tools import _entries
from .bitwise_m25 import INTEGER_TYPES, _integer_storage
from .cast_m24 import _cast_integer, _numeric_array, _real_array
from .elementary_m24 import _compatible_shapes


_CLASSES = {"double": np.float64, "single": np.float32, **{name: name for name in INTEGER_TYPES}}


def _format(values, typename):
    array = _numeric_array(values)
    if typename is None:
        return array.astype(float) if array.dtype.kind in "iu" and not _integer_storage(values) else array
    if typename not in _CLASSES:
        raise ValueError("Select a built-in integer, single or double type")
    dtype = np.dtype(_CLASSES[typename])
    if dtype.kind in "iu":
        return np.asarray(_cast_integer(array, dtype))
    if np.iscomplexobj(array):
        dtype = np.result_type(dtype, np.complex64)
    return array.astype(dtype, copy=False)


def _quotient(x, y, option, bounds):
    if y == 0 or not (isfinite(x) and isfinite(y)):
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.divide(float(x), float(y))
        return 0 if np.isnan(result) or result == 0 else (bounds.max if result > 0 else bounds.min)
    xn, xd = x.as_integer_ratio()
    yn, yd = y.as_integer_ratio()
    signed = (xn < 0) != (yn < 0)
    bottom = xd * abs(yn)
    q, r = divmod(abs(xn) * yd, bottom)
    if option == "round":
        q += 2*r >= bottom
    elif option == "ceil":
        q += not signed and bool(r)
    elif option == "floor":
        q += signed and bool(r)
    return min(bounds.max, max(bounds.min, -q if signed else q))


def idivide(a, b, opt="fix", *, typename=None):
    """Divide integer data exactly, with fix, floor, ceil or nearest ties-away rounding.

    At least one input uses integer storage. Over MCP, pass typename to
    specify the integer output class explicitly. Quotients saturate at its limits.

    Example: idivide([-7, 7], 2, 'round', typename='int16')
    """
    if opt not in ("fix", "floor", "ceil", "round"):
        raise ValueError("Rounding must be 'fix', 'floor', 'ceil' or 'round'")
    first, second = _real_array(a), _real_array(b)
    native = {x.dtype for x in (a, b) if _integer_storage(x)}
    if len(native) > 1:
        raise ValueError("Typed integer inputs must have the same class")
    dtype = next(iter(native), None)
    if typename is not None:
        if typename not in INTEGER_TYPES or (dtype is not None and dtype.name != typename):
            raise ValueError("Choose a matching integer class")
        dtype = np.dtype(typename)
    if dtype is None:
        raise ValueError("Use an integer input or specify typename")
    if native and typename is None and any(not _integer_storage(x) and np.size(x) > 1 for x in (a, b)):
        raise ValueError("Only scalar doubles can mix with typed integer inputs")
    first, second = np.broadcast_arrays(*_compatible_shapes(first, second))
    bounds = np.iinfo(dtype)
    values = (_quotient(x.item(), y.item(), opt, bounds) for x, y in zip(first.flat, second.flat))
    return np.fromiter(values, dtype=dtype, count=first.size).reshape(first.shape)[()]


def swapbytes(x, *, typename=None):
    """Swap byte order of each numeric value, retaining its class and shape.

    Over MCP, specify typename to preserve the intended width of integer inputs.

    Example: swapbytes([1, 256], typename='uint16')
    """
    value = _format(x, typename)
    if value.dtype.kind not in "iufc":
        raise TypeError("Byte swapping requires numeric storage")
    return value.byteswap()[()]


def typecast(x, newtype=None, *, like=None, sourcetype=None):
    """Reinterpret a dense numeric vector's bytes as a new numeric class.

    Uses native byte order. Select newtype or a numeric prototype with like.
    Use sourcetype to transmit an explicit numeric source class over MCP.

    Example: typecast([258, 1028], 'uint8', sourcetype='uint16')
    """
    source = _format(x, sourcetype)
    if source.dtype.kind not in "iufc":
        raise TypeError("Bit reinterpretation requires numeric storage")
    values = _entries(source, "Input")
    if like is not None:
        if newtype is not None:
            raise TypeError("Specify newtype or like")
        output = _format(like, None).dtype
    elif newtype in _CLASSES:
        output = np.dtype(_CLASSES[newtype])
    else:
        raise ValueError("Select a built-in numeric class")
    if output.kind not in "iufc" or values.nbytes % output.itemsize:
        raise ValueError("Total input bytes must be divisible by the output class width")
    result = np.frombuffer(values.tobytes(), dtype=output).copy()
    if source.ndim == 2 and source.shape[1] == 1 and source.shape[0] != 1:
        return result[:, None]
    return result[0] if source.ndim == 0 and result.size == 1 else result


def clip(x, lower, upper):
    """Clip dense real arrays to compatible lower and upper bounds.

    Infinite bounds are supported. Preserve the input numeric class and shape.

    Example: clip([-4, -1, 1, 9], -2, 3)
    """
    value = _real_array(x)
    if value.dtype.kind == "b":
        raise TypeError("Clipping requires numeric storage")
    if value.dtype.kind in "iu" and not _integer_storage(x):
        value = value.astype(float)
    limits = []
    for bound in (lower, upper):
        bound = _real_array(bound)
        if value.dtype.kind in "iu":
            if np.isnan(bound).any():
                raise ValueError("Integer clipping bounds cannot be NaN")
            bound = np.asarray(_cast_integer(bound, value.dtype))
        else:
            bound = bound.astype(value.dtype, copy=False)
        value, bound = _compatible_shapes(value, bound)
        if np.broadcast_shapes(value.shape, bound.shape) != value.shape:
            raise ValueError("Bounds must expand to the input shape")
        limits.append(bound)
    low, high = limits
    if np.any(low > high):
        raise ValueError("Lower bounds must not exceed upper bounds")
    return np.clip(value, low, high)[()]
