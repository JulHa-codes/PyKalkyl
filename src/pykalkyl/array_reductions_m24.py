"""Dense array reductions and stable ordering along 1-based dimensions."""

import builtins
from collections.abc import Iterator
from math import prod as shape_product

import numpy as np

from .array_binning_m23 import _empty, _numeric
from .array_ordering_m23 import _matrix, _row_directions, _row_keys, _row_parameters, _sort_keys, _sort_options
from .catalog import _integer, _working_array
from .statistical_learning import _outputs
from .statistics import _MISSING_FLAGS


def _dimensions(a, dim):
    original, working, default = _working_array(a, None)
    if isinstance(dim, str):
        if dim != "all":
            raise ValueError("Use a 1-based dimension, a dimension vector or 'all'")
        return original, working, None
    if dim is None:
        axes = None if working.shape == (0, 0) else (default,)
    else:
        entries = np.asarray(dim)
        if entries.ndim > 2 or (entries.ndim == 2 and 1 not in entries.shape):
            raise ValueError("Dimensions must be a scalar or vector")
        indices = sorted(_integer(entry, 1, "Dimension") - 1 for entry in entries.flat)
        if len(set(indices)) != len(indices):
            raise ValueError("Dimensions must be distinct")
        axes = tuple(index for index in indices if index < working.ndim)
    return original, working, axes


def _restore(result, original, axis=None):
    if original.ndim == 0 and result.size == 1:
        return result.reshape(())[()]
    if original.ndim == 1 and result.ndim == 2 and result.shape[0] == 1:
        return result[0, 0] if axis == 1 and result.shape[1] == 1 else result[0]
    return result[()]


def _reduce(operation, a, dim):
    original, working, axes = _dimensions(a, dim)
    result = operation(working, axis=axes, keepdims=axes is not None)
    axis = 1 if axes is not None and 1 in axes else None
    return _restore(result, original, axis)


def all(a, dim=None):
    """Test whether all dense numeric or logical values are nonzero.

    Reduce the first non-singleton dimension, one or more 1-based dimensions,
    or 'all' elements.

    Example: all([[1, 2], [3, 0]], 1)
    """
    if dim is None and isinstance(a, Iterator):
        return builtins.all(a)
    return _reduce(np.all, _numeric(a, "Input"), dim)


def any(a, dim=None):
    """Test for a nonzero and non-NaN value in each reduction slice.

    Reduce the first non-singleton dimension, one or more 1-based dimensions,
    or 'all' elements.

    Example: any([[0, 0], [0, 2]], 'all')
    """
    if dim is None and isinstance(a, Iterator):
        return builtins.any(a)
    values = _numeric(a, "Input")
    return _reduce(np.any, (values != 0) & ~np.isnan(values), dim)


def allunique(a, occurrence=None):
    """Test if all numeric elements or matrix 'rows' are distinct.

    Every NaN occurrence counts as a distinct value.

    Example: allunique([[1, 2], [1, 3]], 'rows')
    """
    if occurrence is None:
        values = _numeric(a, "Input")
        return np.unique(values, equal_nan=False).size == values.size
    if occurrence != "rows":
        raise ValueError("The only occurrence option is 'rows'")
    values = _matrix(a)
    if not values.shape[1]:
        return values.shape[0] < 2
    return np.unique(values, axis=0).shape[0] == values.shape[0]


def _missing_flag(flag):
    if flag not in _MISSING_FLAGS:
        raise ValueError("Use 'omitnan', 'includenan' or their missing aliases")
    return flag.startswith("omit")


def prod(a, dim=None, *options, outtype="default", missing="includenan"):
    """Multiply values across 1-based dimensions or across 'all' elements.

    Accepts 'default', 'double', or 'native' output and 'omitnan' or
    'includenan'. Native integer products use NumPy wraparound arithmetic.

    Example: prod([[2, 3], [4, 5]], [1, 2])
    """
    if isinstance(dim, str) and dim != "all":
        options, dim = (dim, *options), None
    for option in options:
        if option in _MISSING_FLAGS:
            missing = option
        elif option in ("native", "double", "default"):
            outtype = option
        else:
            raise ValueError("Unknown product option")
    values = _numeric(a, "Input")
    if outtype == "native":
        dtype = values.dtype
    elif outtype == "default" and values.dtype in (np.dtype("float32"), np.dtype("complex64")):
        dtype = values.dtype
    elif outtype in ("default", "double"):
        dtype = np.complex128 if np.iscomplexobj(values) else np.float64
    else:
        raise ValueError("Unknown output type")
    operation = np.nanprod if _missing_flag(missing) else np.prod
    return _reduce(lambda x, **kwargs: operation(x, dtype=dtype, **kwargs), values, dim)


def _order(values, axis, descending, placement, comparison):
    keys = _sort_keys(values, descending, placement, comparison)
    return np.lexsort(keys[::-1], axis=axis)


def _sort(a, dim, descending, placement, comparison, count, nargout):
    _sort_options(placement, comparison)
    original, values, axis = _working_array(_numeric(a, "Input"), dim)
    if axis >= values.ndim and count != 0:
        return _outputs(nargout, original[()], np.ones_like(original, dtype=np.int64)[()])
    if axis >= 64:
        raise ValueError("The result exceeds NumPy's 64-dimensional array limit")
    values = values.reshape(values.shape + (1,) * (axis + 1 - values.ndim))
    order = _order(values, axis, descending, placement, comparison)
    if count is not None:
        order = order.take(np.arange(builtins.min(count, values.shape[axis])), axis=axis)
    sorted_values = np.take_along_axis(values, order, axis=axis)
    return _outputs(nargout, _restore(sorted_values, original), _restore(order + 1, original))


def sort(a, dim=None, direction="ascend", *, missing_placement="auto", comparison_method="auto", nargout=1):
    """Stably sort each numeric slice along a 1-based dimension.

    Select ascending or descending order, NaN placement, and real or
    magnitude comparison. Use nargout=2 for 1-based permutation indices.

    Example: sort([3, 1, 3, 2], 'descend', nargout=2)
    """
    if isinstance(dim, str):
        direction, dim = dim, None
    if direction not in ("ascend", "descend"):
        raise ValueError("Direction must be 'ascend' or 'descend'")
    return _sort(a, dim, direction == "descend", missing_placement, comparison_method, None, nargout)


def maxk(a, k, dim=None, *, comparison_method="auto", nargout=1):
    """Return up to k largest values per slice in stable descending order.

    Use a 1-based dimension and nargout=2 for 1-based indices. NaNs sort last.

    Example: maxk([[2, 8], [4, 7], [5, 0]], 2, nargout=2)
    """
    return _sort(a, dim, True, "last", comparison_method, _integer(k, 0, "Count"), nargout)


def mink(a, k, dim=None, *, comparison_method="auto", nargout=1):
    """Return up to k smallest values per slice in stable ascending order.

    Use a 1-based dimension and nargout=2 for 1-based indices. NaNs sort last.

    Example: mink([8, 2, 3, 1], 2, nargout=2)
    """
    return _sort(a, dim, False, "last", comparison_method, _integer(k, 0, "Count"), nargout)


def topkrows(a, k, columns=None, direction=None, *, comparison_method="auto", nargout=1):
    """Return up to k matrix rows by the selected 1-based column sort keys.

    Each key defaults to descending. Specify one direction for all keys or
    a direction list. Use nargout=2 for the 1-based row indices.

    Example: topkrows([[1, 8], [3, 2], [3, 5]], 2, nargout=2)
    """
    values = _matrix(a)
    count = _integer(k, 0, "Count")
    keys, numbers, direction = _row_parameters(values, columns, direction)
    if np.any(np.asarray(numbers) < 0):
        raise ValueError("Column indices must be positive")
    _sort_options("last", comparison_method)
    orders = (True,) * len(keys) if direction is None else _row_directions(direction, numbers)
    order_keys = _row_keys(values, keys, orders, "last", comparison_method)
    indices = (np.lexsort(order_keys[::-1]) if order_keys else np.arange(len(values)))[:count]
    return _outputs(nargout, values[indices], (indices + 1)[:, None])


def _extreme_indices(values, greatest, omit, comparison):
    missing = np.isnan(values)
    if comparison == "auto" and not np.iscomplexobj(values):
        operation = np.fmax if greatest else np.fmin
        extreme = operation.reduce(values, axis=-1, keepdims=True)
        indices = np.argmax((values == extreme) & ~missing, axis=-1)
    else:
        indices = _order(values, -1, greatest, "last", comparison)[..., 0]
    if not omit:
        indices = np.where(missing.any(axis=-1), missing.argmax(axis=-1), indices)
    return indices


def _extreme_reduce(a, dim, greatest, omit, comparison, linear, nargout):
    original, values, axes = _dimensions(a, dim)
    if axes is None:
        axes = tuple(range(values.ndim))
        output_shape = ()
    else:
        output_shape = tuple(1 if index in axes else length for index, length in enumerate(values.shape))
    if len(axes) > 1 and nargout == 2 and not linear and output_shape != ():
        raise ValueError("Multiple reduction dimensions require linear=True for indices")
    outer = tuple(index for index in range(values.ndim) if index not in axes)
    axis_length = shape_product(values.shape[index] for index in axes)
    if axis_length == 0:
        return _outputs(nargout, original.copy(), np.empty(original.shape, dtype=np.int64))
    permutation = (*outer, *reversed(axes))
    outer_shape = tuple(values.shape[index] for index in outer)
    samples = values.transpose(permutation).reshape(*outer_shape, axis_length)
    positions = _extreme_indices(samples, greatest, omit, comparison)
    result = np.take_along_axis(samples, positions[..., None], axis=-1).reshape(output_shape)
    if linear and outer:
        index_grid = np.arange(values.size, dtype=np.int64).reshape(values.shape, order="F")
        index_grid = index_grid.transpose(permutation).reshape(samples.shape)
        positions = np.take_along_axis(index_grid, positions[..., None], axis=-1)[..., 0]
    axis = 1 if 1 in axes else None
    return _outputs(nargout, _restore(result, original, axis),
                    _restore((positions + 1).reshape(output_shape), original, axis))


def _elementwise_extreme(a, b, greatest, omit, comparison):
    left, right = _numeric(a, "Input"), _numeric(b, "Input")
    rank = np.maximum(np.maximum(left.ndim, right.ndim), 2)
    _, left, _ = _working_array(left, None)
    _, right, _ = _working_array(right, None)
    left = left.reshape(left.shape + (1,) * (rank - left.ndim))
    right = right.reshape(right.shape + (1,) * (rank - right.ndim))
    stacked = np.stack(np.broadcast_arrays(left, right), axis=-1)
    positions = _extreme_indices(stacked, greatest, omit, comparison)
    result = np.take_along_axis(stacked, positions[..., None], axis=-1)[..., 0]
    original = np.asarray(a if np.ndim(a) >= np.ndim(b) else b)
    return _restore(result, original)


def _extreme(a, b, dim, missing, comparison, linear, nargout, greatest, python_options):
    if python_options.keys() - {"key", "default"}:
        unknown = ", ".join(sorted(python_options.keys() - {"key", "default"}))
        raise TypeError(f"Unsupported extrema options: {unknown}")
    if (comparison == "auto" and not linear and nargout == 1 and missing == "omitmissing" and
            (python_options or isinstance(a, Iterator) or (not _empty(b) and not isinstance(b, str) and
                                                           dim is not None and np.isscalar(dim)
                                                           and not isinstance(dim, str)))):
        operation = builtins.max if greatest else builtins.min
        arguments = (a,) if b is None else ((a, b) if dim is None else (a, b, dim))
        return operation(*arguments, **python_options)
    if isinstance(b, str):
        if b in _MISSING_FLAGS:
            missing = b
        else:
            dim = b
        b = None
    if isinstance(dim, str) and dim in _MISSING_FLAGS:
        missing, dim = dim, None
    _sort_options("last", comparison)
    omit = _missing_flag(missing)
    if not _empty(b):
        if dim is not None or linear or nargout != 1:
            raise ValueError("Pairwise extrema return one value and do not accept a reduction dimension")
        return _elementwise_extreme(a, b, greatest, omit, comparison)
    return _extreme_reduce(_numeric(a, "Input"), dim, greatest, omit, comparison, linear, nargout)


def max(a, b=None, dim=None, missing="omitmissing", *, comparison_method="auto", linear=False, nargout=1, **python_options):
    """Find maxima along a 1-based dimension, multiple dimensions, or 'all'.

    Supply a second nonempty operand for pairwise comparison. Use nargout=2
    for first 1-based indices and linear=True for column-major indices.
    NaNs are omitted by default.

    Example: max([[1, 8], [3, 4]], [], 'all', nargout=2)
    """
    return _extreme(a, b, dim, missing, comparison_method, linear, nargout, True, python_options)


def min(a, b=None, dim=None, missing="omitmissing", *, comparison_method="auto", linear=False, nargout=1, **python_options):
    """Find minima along a 1-based dimension, multiple dimensions, or 'all'.

    Supply a second nonempty operand for pairwise comparison. Use nargout=2
    for first 1-based indices and linear=True for column-major indices.
    NaNs are omitted by default.

    Example: min([[1, 8], [3, 4]], [], 2, nargout=2)
    """
    return _extreme(a, b, dim, missing, comparison_method, linear, nargout, False, python_options)


def bounds(a, dim=None, missing="omitmissing", *, nargout=1):
    """Return minima and, with nargout=2, maxima over matching slices.

    Supports 1-based dimensions, dimension vectors, 'all', and NaN flags.

    Example: bounds([1, 7, 3], nargout=2)
    """
    minimum = min(a, [], dim, missing)
    return _outputs(nargout, minimum, max(a, [], dim, missing))
