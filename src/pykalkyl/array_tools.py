"""Shape, rearrangement and linear indexing for dense arrays."""

from math import prod

import numpy as np

from .catalog import _integer, _working_array, size


def _array(a):
    value = np.asarray(a)
    return value.reshape(size(value))


def _signed_integer(value, label):
    if np.ndim(value) != 0:
        raise ValueError(f"{label} must be a scalar integer")
    value = np.asarray(value).item()
    if not isinstance(value, (int, float, np.floating)) or isinstance(value, bool):
        raise ValueError(f"{label} must be a scalar integer")
    return -_integer(-value, 0, label) if value < 0 else _integer(value, 0, label)


def _entries(value, label):
    values = np.asarray(value)
    if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape):
        raise ValueError(f"{label} must be a vector")
    return values.ravel()


def length(a):
    """Return the largest dimension, or zero for any empty dense array.

    Example: length([[1, 2, 3], [4, 5, 6]])
    """
    return 0 if isempty(a) else max(size(a))


def ndims(a):
    """Count array dimensions, with a minimum of two and trailing singleton axes omitted.

    Example: ndims(ones(2, 3, 4))
    """
    shape = size(a)
    return max(2, next((i for i in range(len(shape), 1, -1) if shape[i - 1] != 1), 2))


def isempty(a):
    """Test whether an array contains zero elements.

    Example: isempty(zeros(2, 0))
    """
    return 0 in np.shape(a)


def isscalar(a):
    """Test whether an array contains exactly one element.

    Example: isscalar([[9]])
    """
    return np.size(a) == 1


def isvector(a):
    """Test for a row or column vector. Native one-dimensional arrays are rows.

    Example: isvector([[1], [2]])
    """
    return isrow(a) or iscolumn(a)


def isrow(a):
    """Test for a two-dimensional array with exactly one row.

    Example: isrow([1, 2, 3])
    """
    return ndims(a) == 2 and size(a, 1) == 1


def iscolumn(a):
    """Test for a two-dimensional array with exactly one column.

    Example: iscolumn([[1], [2]])
    """
    return ndims(a) == 2 and size(a, 2) == 1


def ismatrix(a):
    """Test whether an array has two dimensions in the column-major dimension convention.

    Example: ismatrix(ones(2, 3, 1))
    """
    return ndims(a) == 2


def allfinite(a):
    """Test whether every numeric element is finite, including both complex parts.

    Example: allfinite([1, 2, 3])
    """
    return bool(np.all(np.isfinite(a)))


def anynan(a):
    """Test whether at least one numeric element has a NaN real or imaginary part.

    Example: anynan([1, float('nan')])
    """
    return bool(np.any(np.isnan(a)))


def squeeze(a):
    """Remove singleton dimensions from multidimensional arrays, keeping at least two axes.

    Existing scalar, native vector and matrix shapes are preserved.

    Example: squeeze(ones(1, 4, 1))
    """
    value = np.asarray(a)
    if ndims(value) == 2:
        return value.reshape(value.shape[:2])[()]
    result = np.squeeze(value)
    if result.ndim <= 1:
        return result.reshape(-1, 1)
    return result


def _permutation(a, order):
    axes = tuple(_integer(item, 1, "Dimension") - 1 for item in _entries(order, "Dimension order"))
    if len(axes) < ndims(a) or sorted(axes) != list(range(len(axes))):
        raise ValueError("Dimension order must permute each 1-based axis exactly once")
    shape = size(a)[:len(axes)]
    return np.asarray(a).reshape(shape + (1,) * (len(axes) - len(shape))), axes


def permute(a, dimorder):
    """Reorder axes using a permutation of 1-based dimensions.

    Example: permute(ones(2, 3, 4), [3, 1, 2])
    """
    value, axes = _permutation(a, dimorder)
    return value.transpose(axes)


def ipermute(a, dimorder):
    """Undo a permutation of 1-based dimensions.

    Example: ipermute(ones(4, 2, 3), [3, 1, 2])
    """
    value, axes = _permutation(a, dimorder)
    return value.transpose(np.argsort(axes))


def shiftdim(a, n=None, *, nargout=1):
    """Cycle dimensions left for positive n or prepend singleton axes for negative n.

    Omit n to strip leading singleton axes. Use nargout=2 to include the shift.

    Example: shiftdim(ones(1, 1, 4), nargout=2)
    """
    value = _array(a)
    value = value.reshape(value.shape[:ndims(value)])
    if n is None:
        shift = next((i for i, count in enumerate(value.shape) if count != 1), 0)
        shape = value.shape[shift:]
        result = value.reshape(shape + (1,) * (max(2 - len(shape), 0)))
    else:
        shift = _signed_integer(n, "Shift")
        if shift < 0:
            result = value.reshape((1,) * -shift + value.shape)
        else:
            offset = shift % value.ndim
            axes = tuple(range(value.ndim))
            result = value.transpose(axes[offset:] + axes[:offset])
    if nargout == 1:
        return result
    if nargout == 2:
        return result, shift
    raise ValueError("shiftdim supports one or two outputs")


def circshift(a, k, dim=None):
    """Circularly shift along a 1-based dimension or by one offset per axis.

    A scalar shift defaults to the first dimension whose size differs from one.

    Example: circshift([[1, 2], [3, 4]], [1, -1])
    """
    original, value, axis = _working_array(a, dim)
    if np.ndim(k) == 0:
        shift = _signed_integer(k, "Shift")
        if axis < value.ndim:
            value = np.roll(value, shift, axis=axis)
    else:
        shifts = tuple(_signed_integer(item, "Shift") for item in _entries(k, "Shifts"))
        if dim is not None or len(shifts) > value.ndim:
            raise ValueError("Use one scalar shift with dim or a vector of shifts for existing dimensions")
        value = np.roll(value, shifts, axis=tuple(range(len(shifts))))
    return value.reshape(original.shape)[()]


def flip(a, dim=None):
    """Reverse the first non-singleton dimension or the given 1-based dimension.

    Example: flip([[1, 2], [3, 4]], 2)
    """
    original, value, axis = _working_array(a, dim)
    if axis >= value.ndim:
        return original[()]
    return np.flip(value, axis=axis).reshape(original.shape)[()]


def fliplr(a):
    """Reverse the order of columns along dimension 2.

    Example: fliplr([[1, 2], [3, 4]])
    """
    return flip(a, 2)


def flipud(a):
    """Reverse the order of rows along dimension 1.

    Example: flipud([[1, 2], [3, 4]])
    """
    return flip(a, 1)


def rot90(a, k=1):
    """Rotate each array plane counterclockwise by k quarter-turns.

    Example: rot90([[1, 2], [3, 4]])
    """
    return np.rot90(_array(a), _signed_integer(k, "Rotation count"))


def _repeat_counts(repeats, length):
    counts = _entries(repeats, "Repeat counts")
    if counts.size not in (1, length):
        raise ValueError("Repeat counts must contain one value or one value per element")
    return np.asarray([_integer(count, 0, "Repeat count") for count in counts], dtype=np.intp)


def repelem(a, *repeats):
    """Repeat individual elements of a vector or specify a repeat count for each axis.

    With one repeat argument, the input must be a vector or scalar.

    Example: repelem([[1, 2], [3, 4]], [1, 2], 2)
    """
    original = np.asarray(a)
    value = _array(original)
    if len(repeats) == 1:
        if not isvector(value):
            raise ValueError("One repeat argument requires a vector or scalar input")
        axis = 1 if isrow(value) else 0
        result = np.repeat(value, _repeat_counts(repeats[0], value.shape[axis]), axis=axis)
        return result[0] if original.ndim < 2 else result
    if len(repeats) != ndims(value):
        raise ValueError("Provide one repeat argument per dimension")
    for axis, counts in enumerate(repeats):
        value = np.repeat(value, _repeat_counts(counts, value.shape[axis]), axis=axis)
    return value


def repmat(a, m, *repeats):
    """Tile a dense array. One scalar repeats both rows and columns.

    Example: repmat([[1, 2]], 2, 3)
    """
    if np.ndim(m) == 0:
        counts = (m, *repeats) if repeats else (m, m)
    elif not repeats:
        counts = _entries(m, "Repeat factors")
    else:
        raise ValueError("Supply a vector of repeat factors or individual scalar factors")
    counts = tuple(_integer(item, 0, "Repeat factor") for item in counts)
    if len(counts) < 2:
        raise ValueError("Specify a scalar repeat count or at least two repeat factors")
    value = _array(a)
    rank = max(value.ndim, len(counts))
    return np.tile(value.reshape(value.shape + (1,) * (rank - value.ndim)),
                   counts + (1,) * (rank - len(counts)))


def _index_shape(shape):
    dimensions = tuple(_integer(item, 0, "Size") for item in _entries(shape, "Dimensions"))
    maximum = np.iinfo(np.intp).max
    if len(dimensions) < 2 or max(dimensions) > maximum or prod(dimensions) > maximum:
        raise ValueError("Supply at least two dimensions with a representable total size")
    return dimensions


def _indices(values, limit):
    value = np.asarray(values)
    error = "Indices must be real integers within the stated dimensions"
    if value.dtype.kind not in "iuf":
        raise ValueError(error)
    with np.errstate(invalid="ignore"):
        valid = (value >= 1) & (value <= limit)
        if value.dtype.kind == "f":
            valid &= (value < np.iinfo(np.intp).max + 1) & (value == np.floor(value))
    if not np.all(valid):
        raise ValueError(error)
    converted = value.astype(np.intp)
    if np.any(converted > limit):
        raise ValueError(error)
    return converted - 1


def sub2ind(shape, *subscripts):
    """Convert 1-based subscripts to column-major linear indices, with scalar expansion.

    Example: sub2ind([2, 3], [1, 2], 3)
    """
    dimensions = _index_shape(shape)
    if len(subscripts) != len(dimensions):
        raise ValueError("Supply one subscript argument per dimension")
    arrays = [_indices(subscript, bound) for subscript, bound in zip(subscripts, dimensions)]
    arrays = [item.reshape(()) if item.size == 1 else item for item in arrays]
    shapes = {item.shape for item in arrays if item.ndim}
    if len(shapes) > 1:
        raise ValueError("Non-scalar subscripts must all have the same shape")
    indices = np.zeros(next(iter(shapes), ()), dtype=np.intp)
    if not indices.size:
        return indices
    stride = 1
    for axis, count in zip(arrays, dimensions):
        indices += axis * stride
        stride *= count
    return (indices + 1)[()]


def ind2sub(shape, indices, *, nargout=1):
    """Convert 1-based linear indices to subscripts, grouping trailing dimensions as needed.

    Use nargout to request the number of subscripts. One output returns the linear indices.

    Example: ind2sub([2, 3, 4], [1, 12, 24], nargout=3)
    """
    dimensions = _index_shape(shape)
    remaining = _indices(indices, prod(dimensions))
    count = _integer(nargout, 1, "Output count")
    if count == 1:
        return (remaining + 1)[()]
    if not remaining.size:
        return tuple(remaining.copy() for _ in range(count))
    lengths = dimensions[:count - 1] + (prod(dimensions[count - 1:]),)
    lengths += (1,) * (count - len(lengths))
    result = []
    for bound in lengths:
        remaining, subscript = np.divmod(remaining, bound)
        result.append((subscript + 1)[()])
    return tuple(result)


def find(a, n=None, direction="first", *, nargout=1):
    """Find 1-based linear indices of nonzeros in column-major order.

    Use nargout=2 for rows and columns, or 3 to also return the values.

    Example: find([[0, 4], [3, 0]], nargout=3)
    """
    from .sparse_m24 import _clean, issparse

    if issparse(a):
        value = _clean(a)
        counts = np.diff(value.indptr)
        indices = value.indices + np.repeat(np.arange(value.shape[1]), counts) * value.shape[0]
        found = value.data
    else:
        value = np.asarray(a)
        vector = value.ravel(order="F")
        indices = np.flatnonzero(vector)
        found = vector[indices]
    if direction not in ("first", "last"):
        raise ValueError("Direction must be 'first' or 'last'")
    if n is not None:
        count = _integer(n, 1, "Number of nonzeros")
        selection = slice(count) if direction == "first" else slice(-count, None)
        indices, found = indices[selection], found[selection]
    if nargout not in (1, 2, 3):
        raise ValueError("find supports one to three outputs")
    if (value.ndim == 0 and indices.size == 0) or value.shape == (0, 0):
        shape = (0, 0)
    elif value.ndim == 1:
        shape = (indices.size,)
    else:
        shape = (1, indices.size) if isrow(value) else (indices.size, 1)
    if nargout == 1:
        return (indices + 1).reshape(shape)
    rows = size(value, 1)
    column, row = np.divmod(indices, rows) if rows else (indices, indices)
    out = ((row + 1).reshape(shape), (column + 1).reshape(shape))
    return (*out, found.reshape(shape)) if nargout == 3 else out


def nnz(a):
    """Count nonzero elements of a dense or sparse numeric or logical array.

    Example: nnz([[0, 4], [3, 0]])
    """
    from .sparse_m24 import issparse

    return int(a.count_nonzero()) if issparse(a) else int(np.count_nonzero(a))


def nonzeros(a):
    """Return nonzero values as a column vector in column-major order.

    Example: nonzeros([[0, 4], [3, 0]])
    """
    from .sparse_m24 import _clean, issparse

    if issparse(a):
        return _clean(a).data.reshape(-1, 1)
    values = np.asarray(a).ravel(order="F")
    return values[values != 0].reshape(-1, 1)
