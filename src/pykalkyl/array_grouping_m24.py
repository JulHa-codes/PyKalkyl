"""Group dense numeric or text vectors and apply one operation per group."""

import numpy as np

from .array_missing_m24 import _missing
from .catalog import _integer, _working_array, size
from .statistical_learning import _outputs


def _group_vector(a):
    value = np.asarray(a)
    if sum(length > 1 for length in value.shape) > 1 or value.ndim > 2:
        raise ValueError("Grouping vector is required")
    if value.dtype.kind not in "buifcUSmM":
        raise ValueError("Grouping values must be numeric, text or datetime vectors")
    return value, value.ravel()


def _groups(variables):
    shapes, data = zip(*(_group_vector(variable) for variable in variables))
    if any(size(value) != size(shapes[0]) for value in shapes[1:]):
        raise ValueError("Grouping variables must have matching sizes")
    keep = ~np.logical_or.reduce([_missing(column) for column in data])
    present = [column[keep] for column in data]
    if len(data) == 1:
        ids, inverse = np.unique(present[0], return_inverse=True)
        labels = (ids,)
    else:
        unique, inverse = np.unique(np.rec.fromarrays(present), return_inverse=True)
        labels = tuple(unique[field] for field in unique.dtype.names)
    if np.all(keep):
        groups = inverse + 1
    else:
        groups = np.full(keep.size, np.nan)
        groups[keep] = inverse + 1
    return groups.reshape(shapes[0].shape)[()], labels


def findgroups(a, *others, nargout=1):
    """Number sorted groups from one or more same-shaped numeric or text vectors.

    Rows with a missing grouping value get NaN. Request additional outputs
    for the corresponding sorted group labels.

    Example: findgroups(['b', 'a', 'a', 'c'], nargout=2)
    """
    groups, labels = _groups((a, *others))
    outputs = tuple(_group_shape(label, a) for label in labels)
    return _outputs(nargout, groups, *outputs)


def _group_shape(values, original):
    if np.ndim(original) == 2:
        return values[:, None] if np.shape(original)[1] == 1 else values[None, :]
    return values


_GROUP_OPERATIONS = {
    "sum": np.sum, "mean": np.mean, "median": np.median, "min": np.min,
    "max": np.max, "prod": np.prod, "numel": np.size, "any": np.any, "all": np.all,
}


def splitapply(function, *values_and_groups, nargout=1):
    """Apply a Python callback to groups or use a named single-array reduction.

    Pass one or more arrays, then a vector of consecutive 1-based group
    numbers. NaN group numbers are skipped. Named reductions available
    through MCP include sum, mean, median, min, max, prod, numel, any, and all.

    Example: splitapply('sum', [20, 5, 3, 10], [2, 1, 1, 2])
    """
    if len(values_and_groups) < 2:
        raise ValueError("Supply data and a grouping vector")
    *arrays, groups = values_and_groups
    original, numbers = _group_vector(groups)
    if numbers.dtype.kind not in "uif":
        raise ValueError("Groups must be positive integers or NaN")
    keep = ~np.isnan(numbers)
    ordered = np.unique(numbers[keep])
    expected = np.arange(1, ordered.size + 1)
    if not np.array_equal(ordered, expected):
        raise ValueError("Group numbers must be consecutive positive integers")
    if isinstance(function, str):
        if function not in _GROUP_OPERATIONS or len(arrays) != 1:
            raise ValueError("Supported named reduction with one data input is required")
        function = _GROUP_OPERATIONS[function]
    if not callable(function):
        raise ValueError("Callable or a named reduction is required")
    dimension = 1 if original.ndim == 2 and original.shape[1] == 1 else 2
    prepared = []
    for entry in arrays:
        value = np.asarray(entry)
        if value.size == numbers.size and sum(length > 1 for length in value.shape) <= 1:
            prepared.append((value.ravel(), 0))
        else:
            _, work, axis = _working_array(value, dimension)
            if work.shape[axis] != numbers.size:
                raise ValueError("Each data array must match the grouping vector length")
            prepared.append((work, axis))
    output_count = _integer(nargout, 1, "Output count")
    results = []
    for group in expected:
        indexes = np.flatnonzero(numbers == group)
        output = function(*(np.take(values, indexes, axis=axis) for values, axis in prepared))
        if output_count > 1 and (not isinstance(output, tuple) or len(output) < output_count):
            raise ValueError("Callback did not return enough outputs")
        results.append((output,) if output_count == 1 else output[:output_count])
    if not results:
        outputs = [np.empty(0) for _ in range(output_count)]
    else:
        outputs = [np.asarray(column) for column in zip(*results)]
    for i, output in enumerate(outputs):
        if output.ndim == 1:
            outputs[i] = _group_shape(output, original)
    return _outputs(nargout, *outputs)


def groupcounts(a, *, include_missing_groups=True, nargout=1):
    """Count occurrences of sorted numeric or text values in a dense vector.

    Missing values form a final group by default. Use nargout=2 for group
    labels or nargout=3 for labels and percentages.

    Example: groupcounts([2, 1, 2, 8, 1, 2], nargout=3)
    """
    _, values = _group_vector(a)
    missing = _missing(values)
    labels, counts = np.unique(values[~missing], return_counts=True)
    if include_missing_groups and np.any(missing):
        labels = np.append(labels, values[np.flatnonzero(missing)[0]])
        counts = np.append(counts, np.count_nonzero(missing))
    percentages = counts * (100.0 / counts.sum()) if counts.size else counts.astype(float)
    return _outputs(nargout, counts[:, None], labels[:, None], percentages[:, None])
