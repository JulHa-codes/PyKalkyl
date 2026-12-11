"""Fixed-width bit operations and signed and unsigned 64-bit casts."""

import numpy as np

from .cast_m24 import _cast_integer, _real_array
from .elementary_m24 import _compatible_shapes


INTEGER_TYPES = frozenset(f"{sign}int{width}" for sign in ("", "u") for width in (8, 16, 32, 64))


def _integer_storage(value):
    return isinstance(value, (np.generic, np.ndarray)) and value.dtype.kind in "iu"


def _storage(inputs, assumedtype):
    values = [_real_array(a) for a in inputs]
    types = {a.dtype for original, a in zip(inputs, values) if _integer_storage(original)}
    if len(types) > 1:
        raise ValueError("Typed integer inputs must have the same type")
    native = next(iter(types), None)
    if assumedtype is None:
        kind = native or np.dtype("uint64")
    elif assumedtype in INTEGER_TYPES:
        kind = np.dtype(assumedtype)
        if native is not None and native != kind:
            raise ValueError("The assumed type must agree with typed integer inputs")
    else:
        raise ValueError("The assumed type must name a built-in signed or unsigned integer")
    if native is not None and any(a.size != 1 and not _integer_storage(original)
                                  for original, a in zip(inputs, values)):
        raise ValueError("Only scalar untyped inputs can mix with typed integers")
    limits = np.iinfo(kind)
    result = []
    for array in values:
        if array.dtype.kind == "f":
            stop = float(1 << (limits.bits - (kind.kind == "i")))
            if (not np.isfinite(array).all() or np.any(array != np.trunc(array))
                    or np.any(array < limits.min) or np.any(array >= stop)):
                raise ValueError("Values must be integers within the selected type")
        elif array.dtype.kind in "iu":
            source = np.iinfo(array.dtype)
            if np.any(array < max(source.min, limits.min)) or np.any(array > min(source.max, limits.max)):
                raise ValueError("Values must fit the selected integer type")
        result.append(array.astype(kind, copy=False))
    return result, kind, native or np.dtype(float)


def _binary(operation, a, b, assumedtype):
    if assumedtype is None and all(np.asarray(value).dtype.kind == "b" for value in (a, b)):
        return operation(*_compatible_shapes(np.asarray(a), np.asarray(b)))[()]
    (first, second), _, output = _storage((a, b), assumedtype)
    return operation(*_compatible_shapes(first, second)).astype(output, copy=False)[()]


def bitand(a, b, assumedtype=None):
    """Compute elementwise bitwise AND with singleton expansion.

    Floating operands denote integer values of assumedtype, defaulting to uint64.

    Example: bitand([6, 12], [3, 10])
    """
    return _binary(np.bitwise_and, a, b, assumedtype)


def bitor(a, b, assumedtype=None):
    """Compute elementwise bitwise OR on integer values.

    Example: bitor([6, 12], [3, 10])
    """
    return _binary(np.bitwise_or, a, b, assumedtype)


def bitxor(a, b, assumedtype=None):
    """Compute elementwise exclusive OR on integer values.

    Example: bitxor([6, 12], [3, 10])
    """
    return _binary(np.bitwise_xor, a, b, assumedtype)


def bitcmp(a, assumedtype=None):
    """Complement the bits of each element in its fixed-width integer type.

    Example: bitcmp([0, 64, 255], 'uint8')
    """
    (value,), _, output = _storage((a,), assumedtype)
    return np.bitwise_not(value).astype(output, copy=False)[()]


def _positions(bit, dtype):
    bit = _real_array(bit)
    width = np.iinfo(dtype).bits
    if not np.isfinite(bit).all() or np.any(bit != np.trunc(bit)) or np.any((bit < 1) | (bit > width)):
        raise ValueError(f"Bit positions must be integers between 1 and {width}")
    return bit.astype(dtype) - np.asarray(1, dtype=dtype)


def bitget(a, bit, assumedtype=None):
    """Get the value of a 1-based bit position, counting from the low bit.

    Example: bitget([4, 5, 6, 7], 1)
    """
    (value,), dtype, output = _storage((a,), assumedtype)
    value, positions = _compatible_shapes(value, _positions(bit, dtype))
    return (np.right_shift(value, positions) & np.asarray(1, dtype=dtype)).astype(output, copy=False)[()]


def bitset(a, bit, v=1, assumedtype=None):
    """Set or clear 1-based bit positions using binary values v, defaulting to one.

    Example: bitset([0, 7], [3, 2], [1, 0], 'uint8')
    """
    if isinstance(v, str):
        if assumedtype is not None:
            raise TypeError("Specify the assumed type once")
        assumedtype, v = v, 1
    (value,), dtype, output = _storage((a,), assumedtype)
    value, positions = _compatible_shapes(value, _positions(bit, dtype))
    mask = np.left_shift(np.asarray(1, dtype=dtype), positions)
    on = value | mask
    off = value & ~mask
    state = _real_array(v)
    if np.any((state != 0) & (state != 1)):
        raise ValueError("Bit values must be zero or one")
    if max(on.ndim, state.ndim) > 2:
        _, off = _compatible_shapes(state, off)
    on, state = _compatible_shapes(on, state)
    return np.where(state != 0, on, off).astype(output, copy=False)[()]


def bitshift(a, k, assumedtype=None):
    """Shift by k bits with truncation on the left and arithmetic signed right shifts.

    Example: bitshift([-8, 3], [-2, 4], 'int8')
    """
    (value,), dtype, output = _storage((a,), assumedtype)
    shift = _real_array(k)
    if not np.isfinite(shift).all() or np.any(shift != np.trunc(shift)):
        raise ValueError("Shifts must be finite integers")
    width = np.iinfo(dtype).bits
    if shift.dtype.kind == "u":
        shift = np.minimum(shift, width).astype(np.int64)
    else:
        shift = np.clip(shift, -width, width).astype(np.int64)
    value, shift = _compatible_shapes(value, shift)
    distance = np.abs(shift).astype(dtype)
    return np.where(shift >= 0, np.left_shift(value, distance), np.right_shift(value, distance)).astype(
        output, copy=False)[()]


def int64(x):
    """Convert to signed 64-bit integers with nearest rounding and saturation.

    Example: int64([-1.5, 0, 1.5, 1e30])
    """
    return _cast_integer(x, np.int64)


def uint64(x):
    """Convert to unsigned 64-bit integers with nearest rounding and saturation.

    Example: uint64([-10, 8.5, 1e30])
    """
    return _cast_integer(x, np.uint64)
