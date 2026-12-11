"""Bit and symbol error counts and rates."""

from numbers import Real

import numpy as np

from .catalog import _integer


_AXES = {"overall": None, "row-wise": 1, "column-wise": 0}
_EXACT_FLOAT64_INTEGER_LIMIT = np.float64(2**53)
_UINT64_LIMIT = np.float64(2**64)


def _has_large_integer_values(values):
    return np.any(values >= _EXACT_FLOAT64_INTEGER_LIMIT) or np.any(
        values <= -_EXACT_FLOAT64_INTEGER_LIMIT
    )


def _symbol_array(values, label):
    array = np.asarray(values)
    if not array.size or array.ndim > 2:
        raise ValueError(f"{label} must be a nonempty scalar, vector, or matrix")
    if not isinstance(values, np.ndarray) and (
        array.dtype.kind == "O" or (array.dtype.kind == "f" and _has_large_integer_values(array))
    ):
        # Inferred floating types can round large Python or NumPy integers
        # in a sequence before any bit or equality comparison sees them.
        array = np.asarray(values, dtype=object)
        if all(isinstance(value, (Real, np.bool_)) for value in array.flat):
            return array
    if array.dtype.kind not in "buif":
        raise ValueError(f"{label} must contain real numeric or logical values")
    return array


def _default_option(value):
    return value is None or np.size(value) == 0


def _comparison(x, y, flag):
    left = _symbol_array(x, "x")
    right = _symbol_array(y, "y")
    if (left.size, left.ndim) < (right.size, right.ndim):
        left, right = right, left
    individual_shape = left.shape
    left, right = np.atleast_2d(left, right)

    default = "overall"
    if left.shape != right.shape:
        rows, columns = left.shape
        if rows > 1 and columns > 1 and right.shape == (1, columns):
            default = "row-wise"
        elif rows > 1 and columns > 1 and right.shape == (rows, 1):
            default = "column-wise"
        else:
            raise ValueError("Inputs must have matching dimensions or a matrix and matching row or column")

    if _default_option(flag):
        flag = default
    if not isinstance(flag, str) or flag not in _AXES:
        raise ValueError("Comparison flag must be 'overall', 'row-wise', or 'column-wise'")
    if flag != "overall" and default != "overall" and flag != default:
        raise ValueError(f"A comparison with this vector must be 'overall' or {default!r}")

    axis = _AXES[flag]
    # Overall includes every comparison, including repeated vector elements.
    divisor = left.size if axis is None else right.size
    return left, right, axis, individual_shape, divisor


def _bit_labels(values):
    message = "Bit labels must be nonnegative integers below 2**64"
    kind = values.dtype.kind
    if kind == "O":
        try:
            integers = (
                int(value) if isinstance(value, (bool, np.bool_)) else _integer(value, 0, "Bit label")
                for value in values.flat
            )
            return np.fromiter(integers, dtype=np.uint64, count=values.size).reshape(values.shape)
        except (OverflowError, ValueError):
            raise ValueError(message) from None
    if kind == "i" and np.any(values < 0):
        raise ValueError(message)
    if kind == "f" and (
        not np.isfinite(values).all() or np.any(values < 0) or np.any(values >= _UINT64_LIMIT)
        or np.any(values != np.trunc(values))
    ):
        raise ValueError(message)
    return values.astype(np.uint64, copy=False)


def _symbol_differences(left, right):
    promoted = np.result_type(left.dtype, right.dtype)
    if promoted.kind in "fO" and any(
        values.dtype.kind in "iu" and values.dtype.itemsize == 8
        and _has_large_integer_values(values)
        for values in (left, right)
    ):
        # NumPy can promote a mixed integer/float or uint64/int64 comparison
        # to float64, which cannot distinguish all adjacent 64-bit integers.
        left, right = left.astype(object), right.astype(object)
    return np.not_equal(left, right)


def _outputs(nargout):
    outputs = _integer(nargout, 1, "nargout")
    if outputs > 3:
        raise ValueError("nargout must be 1, 2, or 3")
    return outputs


def _error_results(individual, axis, shape, divisor, width, outputs):
    number = individual.sum(axis=axis, keepdims=axis is not None, dtype=np.float64)
    if outputs == 1:
        return number
    ratio = (number / divisor) / width
    if outputs == 2:
        return number, ratio
    return number, ratio, individual.reshape(shape)


def biterr(x, y, k=None, flag=None, *, nargout=1):
    """Count differing bits in unsigned integer labels and compute the BER.

    Compare equal shapes elementwise or repeat a matching vector across the
    rows or columns of a matrix. A flat vector is a row. Labels may contain
    integers from 0 to 2**64 - 1, including logical and integral real values.
    Omit k or pass [] to infer the width from the largest label, with a
    minimum of one bit. A supplied k must accommodate every label.

    Select 'overall', 'row-wise', or 'column-wise' with flag. The default
    totals an equal-shape comparison and follows the vector orientation
    for a matrix/vector comparison. Returns the count by default. Set
    nargout=2 for (number, ratio) or 3 to also get the per-element counts.

    Example: biterr([0, 1, 3], [0, 3, 0], 2, nargout=3)
    """
    outputs = _outputs(nargout)
    left, right, axis, shape, divisor = _comparison(x, y, flag)
    left, right = _bit_labels(left), _bit_labels(right)
    minimum_width = max(1, int(max(left.max(), right.max())).bit_length())
    width = minimum_width if _default_option(k) else _integer(np.asarray(k)[()], 1, "k")
    if width < minimum_width:
        raise ValueError("k is too small to represent all input labels")
    if width > np.finfo(np.float64).max:
        raise ValueError("k must be representable in double precision")
    individual = np.bitwise_count(left ^ right)
    if outputs == 3:
        individual = individual.astype(np.float64)
    return _error_results(individual, axis, shape, divisor, float(width), outputs)


def symerr(x, y, flg=None, *, nargout=1):
    """Count differing symbols and compute the symbol error rate (SER).

    Compare real numeric or logical values for exact equality. Compare equal
    shapes elementwise or repeat a matching row or column across a matrix.
    A flat vector is a row. Set flg to 'overall', 'row-wise', or 'column-wise'.
    The default totals an equal-shape comparison and follows the vector
    orientation for a matrix/vector comparison.

    Returns the count by default. Set nargout=2 for (number, ratio) or 3 to
    also get the per-element logical mismatch mask.

    Example: symerr([[1, 2], [3, 4]], [1, 3], 'overall', nargout=3)
    """
    outputs = _outputs(nargout)
    left, right, axis, shape, divisor = _comparison(x, y, flg)
    individual = _symbol_differences(left, right)
    return _error_results(individual, axis, shape, divisor, 1.0, outputs)
