"""Matrix layout, lexicographic ordering and exact or approximate set operations."""

import numpy as np

from .array_binning_m23 import _numeric
from .array_tools import _array, _entries, _signed_integer, isrow, ndims
from .catalog import _integer, _working_array
from .statistical_learning import _outputs


def _matrix(a):
    value = _array(_numeric(a, "Input"))
    if ndims(value) != 2:
        raise ValueError("Dense matrix or vector is required")
    return value.reshape(value.shape[:2])


def transpose(a):
    """Transpose a dense matrix without conjugating it. A native vector is a row.

    Example: transpose([[1, 2, 3], [4, 5, 6]])
    """
    return _matrix(a).T


def ctranspose(a):
    """Compute the complex conjugate transpose of a dense matrix or vector.

    Example: ctranspose([1 + 2j, 3 - 4j])
    """
    return _matrix(a).conj().T


def cat(dim, *arrays):
    """Concatenate dense arrays along a 1-based dimension.

    Native vectors are rows. Mixed numeric dtypes follow NumPy promotion.

    Example: cat(3, [[1, 2]], [[3, 4]])
    """
    axis = _integer(dim, 1, "Dimension") - 1
    if axis >= 64:
        raise ValueError("The result exceeds NumPy's 64-dimensional array limit")
    if not arrays:
        raise ValueError("Supply at least one array")
    values = [_array(_numeric(value, "Input")) for value in arrays]
    if any(value.size for value in values):
        values = [value for value in values if value.size]
    rank = max(axis + 1, *(value.ndim for value in values))
    return np.concatenate([value.reshape(value.shape + (1,) * (rank - value.ndim))
                           for value in values], axis=axis)


def horzcat(*arrays):
    """Concatenate dense arrays across columns.

    Example: horzcat([[1], [2]], [[3], [4]])
    """
    return cat(2, *arrays)


def vertcat(*arrays):
    """Concatenate dense arrays down rows.

    Example: vertcat([1, 2], [3, 4])
    """
    return cat(1, *arrays)


def _sort_options(missing_placement, comparison_method):
    if missing_placement not in ("auto", "first", "last"):
        raise ValueError("Missing placement must be 'auto', 'first' or 'last'")
    if comparison_method not in ("auto", "real", "abs"):
        raise ValueError("Comparison method must be 'auto', 'real' or 'abs'")


def _sort_keys(values, descending, missing_placement, comparison_method):
    missing = np.isnan(values)
    missing_last = not descending if missing_placement == "auto" else missing_placement == "last"
    if comparison_method == "abs" or (comparison_method == "auto" and np.iscomplexobj(values)):
        angles = np.angle(values)
        angles = np.where(angles == -np.pi, np.pi, angles)
        magnitude = np.abs(values.astype(np.uint64)) if values.dtype.kind == "u" else np.abs(values)
        if values.dtype.kind == "i":
            # Unsigned magnitude handles the most negative signed integer.
            unsigned = values.astype(np.uint64)
            magnitude = np.where(values < 0, -unsigned, unsigned)
        numeric = (magnitude, angles)
    elif np.iscomplexobj(values):
        numeric = (values.real, values.imag)
    else:
        numeric = (values,)

    keys = []
    for key in numeric:
        if descending:
            key = ~key if key.dtype.kind in "bui" else -key
        keys.append(np.where(missing, 0, key))
    return (missing if missing_last else ~missing, *keys)


def _sort_directions(direction):
    if direction not in ("ascend", "descend", "monotonic", "strictascend", "strictdescend", "strictmonotonic"):
        raise ValueError("Unknown sorting direction")
    strict = direction.startswith("strict")
    order = direction.removeprefix("strict")
    return strict, (False, True) if order == "monotonic" else (order == "descend",)


def _ordered(keys, *, axis=0, strict=False):
    left = [np.moveaxis(key, axis, 0)[:-1] for key in keys]
    right = [np.moveaxis(key, axis, 0)[1:] for key in keys]
    equal = np.ones(left[0].shape, dtype=bool)
    for a, b in zip(left, right):
        if np.any(equal & (a > b)):
            return False
        equal &= a == b
    return not strict or not equal.any()


def issorted(a, dim=None, direction="ascend", *, missing_placement="auto", comparison_method="auto"):
    """Check if all slices are sorted along a 1-based dimension, or check 'rows'.

    Supports ascending, descending, monotonic and strict variants. Missing
    placement and real-part or magnitude comparison may be selected.

    Example: issorted([[1, 2], [3, 1]], 1)
    """
    if isinstance(dim, str):
        if dim == "rows":
            return issortedrows(a, direction=direction, missing_placement=missing_placement,
                                comparison_method=comparison_method)
        if direction != "ascend":
            raise ValueError("Supply a 1-based dimension or one direction")
        dim, direction = None, dim
    _sort_options(missing_placement, comparison_method)
    strict, orders = _sort_directions(direction)
    _, value, axis = _working_array(_numeric(a, "Input"), dim)
    if strict and np.isnan(value).any():
        return False
    if axis >= value.ndim:
        return True
    return any(_ordered(_sort_keys(value, descending, missing_placement, comparison_method),
                        axis=axis, strict=strict) for descending in orders)


def _row_parameters(value, columns, direction):
    if isinstance(columns, str):
        if direction is not None:
            raise ValueError("Supply columns before directions")
        columns, direction = None, columns
    numbers = (range(1, value.shape[1] + 1) if columns is None else
               (_signed_integer(col, "Column") for col in _entries(columns, "Columns")))
    numbers = tuple(numbers)
    if any(not 1 <= abs(col) <= value.shape[1] for col in numbers):
        raise ValueError("Column indices must be nonzero and in range")
    columns = tuple(abs(col) - 1 for col in numbers)
    return columns, numbers, direction


def _row_keys(value, columns, descending, missing_placement, comparison_method):
    return tuple(key for col, order in zip(columns, descending)
                 for key in _sort_keys(value[:, col], order, missing_placement, comparison_method))


def _row_directions(direction, numbers):
    if direction is None:
        return tuple(col < 0 for col in numbers)
    options = (direction,) * len(numbers) if isinstance(direction, str) else tuple(direction)
    if len(options) != len(numbers) or any(option not in ("ascend", "descend") for option in options):
        raise ValueError("Supply an ascending or descending direction for each selected column")
    return tuple(option == "descend" for option in options)


def issortedrows(a, columns=None, direction=None, *, missing_placement="auto", comparison_method="auto"):
    """Check dense matrix rows for lexicographic ordering.

    Select ordered keys using signed 1-based columns, a common direction or
    one ascending/descending direction for each column.

    Example: issortedrows([[1, 2], [1, 1], [2, 1]], [1, -2])
    """
    value = _matrix(a)
    columns, numbers, direction = _row_parameters(value, columns, direction)
    _sort_options(missing_placement, comparison_method)
    if isinstance(direction, str):
        strict, orders = _sort_directions(direction)
        descending = [(order,) * len(columns) for order in orders]
    else:
        strict = False
        descending = [_row_directions(direction, numbers)]
    if strict and np.isnan(value[:, columns]).any():
        return False
    if not columns:
        return not strict or len(value) < 2
    return any(_ordered(_row_keys(value, columns, order, missing_placement, comparison_method),
                        strict=strict) for order in descending)


def sortrows(a, columns=None, direction=None, *, missing_placement="auto", comparison_method="auto", nargout=1):
    """Stably sort dense matrix rows by signed 1-based columns or named directions.

    Use nargout=2 for the 1-based row permutation. The default compares
    columns from left to right.

    Example: sortrows([[1, 5], [3, 2], [1, 7]], [1, -2], nargout=2)
    """
    value = _matrix(a)
    columns, numbers, direction = _row_parameters(value, columns, direction)
    _sort_options(missing_placement, comparison_method)
    descending = _row_directions(direction, numbers)
    keys = _row_keys(value, columns, descending, missing_placement, comparison_method)
    indices = np.lexsort(keys[::-1]) if keys else np.arange(len(value))
    return _outputs(nargout, value[indices], (indices + 1)[:, None])


def _flags(options, *, occurrence=False, membership=False):
    groups = [("rows",)]
    if not membership:
        groups.append(("stable", "sorted"))
    if occurrence:
        groups.append(("first", "last"))
    if (any(not isinstance(option, str) or not any(option in group for group in groups) for option in options)
            or any(sum(option in group for option in options) > 1 for group in groups)):
        raise ValueError("Invalid or conflicting set options")
    return "rows" in options, "stable" in options, "last" in options


def _set_data(a, rows):
    return _matrix(a) if rows else _numeric(a, "Input").ravel(order="F")


def _paired_data(a, b, rows):
    first, second = _set_data(a, rows), _set_data(b, rows)
    if rows and first.shape[1] != second.shape[1]:
        raise ValueError("Both matrices must have the same number of columns")
    return first, second


def _set_keys(values, rows, *, distinct=True):
    entries = values.tolist()
    if values.dtype.kind in "fc":
        sentinel = object()

        def key(value):
            return (object() if distinct else sentinel) if value != value else value

        if rows:
            return [tuple(key(value) for value in row) for row in entries]
        return [key(value) for value in entries]
    return [tuple(row) for row in entries] if rows else entries


def _first_indices(keys):
    indices = {}
    for index, key in enumerate(keys):
        indices.setdefault(key, index)
    return indices


def _value_shape(value, a, b=None):
    if isrow(a) and (b is None or isrow(b)):
        if np.ndim(a) < 2 and (b is None or np.ndim(b) < 2):
            return value
        return value[None, :]
    return value[:, None]


def _set_order(value, rows, stable):
    if stable or not len(value):
        return np.arange(len(value))
    if rows:
        keys = _row_keys(value, range(value.shape[1]), (False,) * value.shape[1], "last", "auto")
    else:
        keys = _sort_keys(value, False, "last", "auto")
    return np.lexsort(keys[::-1]) if keys else np.arange(len(value))


def unique(a, *options, treat_missing_as_distinct=True, nargout=1):
    """Return distinct dense values or rows with optional 1-based index mappings.

    Options are 'rows', 'stable' or 'sorted', and 'first' or 'last'. NaNs are
    distinct by default. Set treat_missing_as_distinct=False to group them.

    Example: unique([3, 2, 3, 1], 'stable', nargout=3)
    """
    rows, stable, last = _flags(options, occurrence=True)
    if not isinstance(treat_missing_as_distinct, (bool, np.bool_, int)) or treat_missing_as_distinct not in (0, 1):
        raise ValueError("Treat missing as distinct must be a logical scalar")
    values = _set_data(a, rows)
    keys = _set_keys(values, rows, distinct=bool(treat_missing_as_distinct))
    groups = _first_indices(keys)
    if last:
        groups.update({key: index for index, key in enumerate(keys)})
    indices = np.fromiter(groups.values(), dtype=np.intp)
    indices = indices[_set_order(values[indices], rows, stable)]
    result = values[indices]
    if not rows:
        result = _value_shape(result, a)
    if nargout == 3:
        labels = {keys[index]: label for label, index in enumerate(indices, 1)}
        inverse = np.fromiter((labels[key] for key in keys), dtype=np.intp)[:, None]
    else:
        inverse = None
    return _outputs(nargout, result, (indices + 1)[:, None], inverse)


def _binary_set(a, b, options, nargout, operation):
    rows, stable, _ = _flags(options)
    first, second = _paired_data(a, b, rows)
    akeys = _first_indices(_set_keys(first, rows))
    bkeys = _first_indices(_set_keys(second, rows))
    if operation == "intersect":
        pairs = [(index, bkeys[key]) for key, index in akeys.items() if key in bkeys]
    else:
        pairs = [(index, -1) for key, index in akeys.items() if operation == "union" or key not in bkeys]
        if operation != "setdiff":
            pairs.extend((-1, index) for key, index in bkeys.items() if key not in akeys)
    ia, ib = np.asarray(pairs, dtype=np.intp).reshape(-1, 2).T
    use_first = ia >= 0
    dtype = np.result_type(first, second) if operation in ("union", "setxor") else first.dtype
    values = np.empty((len(pairs), *first.shape[1:]), dtype=dtype)
    values[use_first] = first[ia[use_first]]
    values[~use_first] = second[ib[~use_first]]
    order = _set_order(values, rows, stable)
    result = values[order]
    if not rows:
        result = _value_shape(result, a, None if operation == "setdiff" else b)
    ia, ib = ia[order], ib[order]
    outputs = (result, (ia[ia >= 0] + 1)[:, None])
    if operation != "setdiff":
        outputs += ((ib[ib >= 0] + 1)[:, None],)
    return _outputs(nargout, *outputs)


def union(a, b, *options, nargout=1):
    """Return the union of dense sets with optional 1-based source indices.

    Options are 'rows' and 'stable' or 'sorted'. Shared values use A's index.

    Example: union([3, 1], [3, 2], 'stable', nargout=3)
    """
    return _binary_set(a, b, options, nargout, "union")


def intersect(a, b, *options, nargout=1):
    """Return the shared values or rows, with optional 1-based source indices.

    Options are 'rows' and 'stable' or 'sorted'.

    Example: intersect([3, 1, 3], [2, 3], nargout=3)
    """
    return _binary_set(a, b, options, nargout, "intersect")


def setdiff(a, b, *options, nargout=1):
    """Return the values or rows in A that are absent from B.

    Options are 'rows' and 'stable' or 'sorted'. Use nargout=2 for A indices.

    Example: setdiff([4, 1, 2, 1], [2, 3], 'stable', nargout=2)
    """
    return _binary_set(a, b, options, nargout, "setdiff")


def setxor(a, b, *options, nargout=1):
    """Return values or rows exclusive to either set, with optional source indices.

    Options are 'rows' and 'stable' or 'sorted'. Indices start at one.

    Example: setxor([3, 1], [3, 2], nargout=3)
    """
    return _binary_set(a, b, options, nargout, "setxor")


def ismember(a, b, *options, nargout=1):
    """Test exact set membership elementwise or with the 'rows' option.

    Use nargout=2 for the first 1-based match in B, or zero when absent.

    Example: ismember([[3, 1], [2, 3]], [3, 2, 3], nargout=2)
    """
    rows, _, _ = _flags(options, membership=True)
    first, second = _paired_data(a, b, rows)
    lookup = _first_indices(_set_keys(second, rows))
    locations = np.fromiter((lookup.get(key, -1) + 1 for key in _set_keys(first, rows)),
                            dtype=np.intp)
    locations = locations.reshape((len(first), 1) if rows else np.shape(a), order="F")
    return _outputs(nargout, (locations > 0)[()], locations[()])


def ismembertol(a, b, tol=None, *, by_rows=False, data_scale=None, output_all_indices=False, nargout=1):
    """Test real-valued set membership within a relative or absolute tolerance.

    The default scale is the maximum absolute finite value in A or B,
    separately per column with by_rows=True. Set data_scale=1 for absolute
    tolerance or use infinity to ignore a column. nargout=2 returns the
    first 1-based matching index (zero if absent), or all matching indices
    if output_all_indices=True.

    Example: ismembertol([10, 20.01], [10, 20], 0.02, data_scale=1, nargout=2)
    """
    for option in (by_rows, output_all_indices):
        if not isinstance(option, (bool, np.bool_, int, np.integer)) or option not in (0, 1):
            raise ValueError("By rows and output all indices must be logical scalars")
    first, second = _paired_data(a, b, by_rows)
    if np.iscomplexobj(first) or np.iscomplexobj(second):
        raise ValueError("Real inputs is required")
    if tol is None:
        tol = 1e-6 if first.dtype == second.dtype == np.float32 else 1e-12
    tolerance = _numeric(tol, "Tolerance", real=True)
    if tolerance.ndim or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be a positive finite scalar")
    if not by_rows:
        first, second = first[:, None], second[:, None]
    first, second = first.astype(float), second.astype(float)
    if data_scale is None:
        present = np.concatenate((first, second))
        scale = np.max(np.abs(np.where(np.isfinite(present), present, 0)), axis=0, initial=0)
    else:
        scale = _entries(_numeric(data_scale, "Data scale", real=True), "Data scale")
        if scale.size not in (1, first.shape[1]) or np.any(np.isnan(scale) | (scale < 0)):
            raise ValueError("Data scale must be nonnegative, with one value or a value per column")
    tolerance = tolerance * scale
    shape = (len(first), 1) if by_rows else np.shape(a)
    found = np.zeros(len(first), dtype=bool)
    locations = np.zeros(len(first), dtype=object if output_all_indices else np.intp)
    for index, row in enumerate(first):
        with np.errstate(invalid="ignore", over="ignore"):
            near = np.isfinite(second) & np.isfinite(row) & (np.abs(second - row) <= tolerance)
            match = (second == row) | near | np.isinf(scale)
        matches = np.flatnonzero(np.all(match, axis=1)) + 1
        found[index] = matches.size > 0
        if output_all_indices:
            locations[index] = matches[:, None]
        elif matches.size:
            locations[index] = matches[0]
    return _outputs(nargout, found.reshape(shape, order="F")[()],
                    locations.reshape(shape, order="F")[()])
