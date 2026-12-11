"""Cell arrays, dense partitions, and elementwise callback dispatch."""

from itertools import accumulate

import numpy as np

from .array_tools import _entries
from .catalog import _integer, _shape
from .container_types_m26 import CellArray, StructArray


def _mat_shape(array):
    shape = array.shape
    return (1,) * max(0, 2 - len(shape)) + shape


def _dense(value):
    array = np.asanyarray(value)
    if array.dtype.kind not in "biufcSUMm" and not isinstance(array, CellArray):
        raise TypeError("Dense numeric, text, temporal, or cell array is required")
    return array.reshape(_mat_shape(array))


def _cells(value):
    if not iscell(value):
        raise TypeError("Cell array is required")
    return value


def cell(*dimensions):
    """Create a cell array with each entry initialized to an empty numeric matrix.

    One scalar size makes an n-by-n array. A vector provides each axis size.

    Example: cell(2, 3)
    """
    dims = (0, 0) if not dimensions else _shape(dimensions[0], dimensions[1:], square=True)
    return CellArray(dims, (np.empty((0, 0)) for _ in range(np.prod(dims, dtype=object))))


def iscell(value):
    """Test whether a value is a cell array.

    Example: iscell(num2cell([1, 2, 3]))
    """
    return isinstance(value, CellArray)


def _character_text(value):
    from .text_chars_m26 import char_text

    return char_text(value)


def _as_char(value):
    from .text_chars_m26 import char

    return char(value)


def cellstr(value, datefmt=None, locale=None):
    """Convert text, character matrix rows, or temporal values to cells of character vectors.

    Character matrix rows have trailing whitespace removed. Existing text cells
    are accepted. Datetimes accept a legacy date format and English locale.

    Example: cellstr(['sample', 'control'])
    """
    if locale not in (None, "en_US", "en"):
        raise ValueError("Only English formatting is supported")
    if iscell(value):
        if not iscellstr(value):
            raise TypeError("Cell contents must be character arrays")
        return value.copy(order="F")
    characters = _character_text(value)
    if characters is not None:
        text = np.asarray(characters).reshape(-1, 1)
        values = [str(item).rstrip() for item in text.flat]
    else:
        array = np.asarray(value)
        if array.dtype.kind == "M":
            from .calendar_m25 import datestr

            source = datestr(array) if datefmt is None else datestr(array, datefmt)
            text = np.asarray(source, dtype=str).reshape(_mat_shape(array))
        elif array.dtype.kind == "m" and datefmt is None:
            text = np.asarray([str(item) for item in array.flat]).reshape(_mat_shape(array))
        elif array.dtype.kind in "SU" and datefmt is None:
            text = array.astype(str, copy=False).reshape(_mat_shape(array))
        else:
            raise TypeError("Text or date and duration data is required")
        values = list(text.ravel(order="F"))
    return CellArray(text.shape, (_as_char(str(item)) for item in values))


def iscellstr(value):
    """Test whether all elements of a cell array are character arrays or scalar text.

    Example: iscellstr(cellstr(['sample', 'control']))
    """
    if not iscell(value):
        return False
    from .text_chars_m26 import ischar

    return all(isinstance(item, str) or ischar(item) for item in value.flat)


def cell2mat(value):
    """Concatenate the dense arrays inside cells into one rectangular array.

    Numeric blocks use NumPy promotion. Blocks must align for concatenation
    along the cell grid's axes. Cell positions use column-major dimension order.

    Example: cell2mat(mat2cell([[1, 2, 3], [4, 5, 6]], [1, 1], [2, 1]))
    """
    source = _cells(value)
    if not source.size:
        return np.empty((0, 0))
    blocks = [_dense(item) for item in source.ravel(order="F")]
    if any(block.dtype.kind == "O" for block in blocks):
        raise TypeError("Cell contents must be dense non-cell arrays")
    ndim = max(source.ndim, max(block.ndim for block in blocks))
    grid_shape = source.shape + (1,) * (ndim - source.ndim)
    blocks = CellArray(grid_shape, (block.reshape(block.shape + (1,) * (ndim - block.ndim))
                                    for block in blocks))

    def assemble(prefix):
        axis = len(prefix)
        if axis == ndim:
            return blocks[prefix]
        return np.concatenate([assemble(prefix + (i,)) for i in range(grid_shape[axis])], axis=axis)

    try:
        return assemble(())
    except (TypeError, ValueError) as error:
        raise ValueError("Cell contents cannot be arranged into a compatible rectangular array") from error


def mat2cell(value, *distributions):
    """Partition a dense array into a cell grid using row and optional axis lengths.

    Each distribution lists nonnegative lengths that sum to its axis size.
    A row-only distribution keeps the remaining dimensions grouped together.

    Example: mat2cell([[1, 2, 3], [4, 5, 6]], [1, 1], [2, 1])
    """
    array = _dense(value)
    if len(distributions) not in (1, array.ndim):
        raise ValueError("Supply a row distribution or one distribution per dimension")
    distributions = (*distributions, *((n,) for n in array.shape[len(distributions):]))
    axes = []
    for count, distribution in zip(array.shape, distributions):
        lengths = [_integer(item, 0, "Partition length") for item in _entries(distribution, "Partition lengths")]
        if sum(lengths) != count:
            raise ValueError("Partition lengths must sum to their axis size")
        edges = tuple(accumulate(lengths, initial=0))
        axes.append(tuple(slice(low, high) for low, high in zip(edges, edges[1:])))
    shape = tuple(len(axis) for axis in axes)
    indices = (np.unravel_index(i, shape, order="F") for i in range(np.prod(shape, dtype=object)))
    blocks = (array[tuple(axis[j] for axis, j in zip(axes, index))].copy() for index in indices)
    return CellArray(shape, blocks)


def num2cell(value, dim=None):
    """Package every element, or arrays grouped along one or more 1-based dimensions.

    Example: num2cell([[1, 2, 3], [4, 5, 6]], 1)
    """
    array = _dense(value)
    if dim is None:
        return CellArray(array.shape, array.ravel(order="F"))
    dims = {_integer(item, 1, "Dimension") - 1 for item in _entries(dim, "Dimensions")}
    if any(axis >= array.ndim for axis in dims):
        # Implicit trailing dimensions contain one element and do not change the grouping.
        dims.intersection_update(range(array.ndim))
    shape = tuple(1 if axis in dims else n for axis, n in enumerate(array.shape))
    indices = (np.unravel_index(i, shape, order="F") for i in range(np.prod(shape, dtype=object)))
    blocks = (array[tuple(slice(None) if axis in dims else slice(j, j + 1)
                          for axis, j in enumerate(index))].copy()
              for index in indices)
    return CellArray(shape, blocks)


def _name_isclass(value, name):
    classes = {"cell": CellArray, "struct": StructArray}
    if name in classes:
        return isinstance(value, classes[name])
    if name in ("char", "string"):
        from .text_chars_m26 import ischar

        return ischar(value) if name == "char" else isinstance(value, str) and not ischar(value)
    dtype = {"double": "float64", "single": "float32", "logical": "bool"}.get(name, name)
    return np.asarray(value).dtype.name == dtype


def _operation(function):
    if callable(function):
        return function
    from . import catalog

    choices = {
        "abs": np.abs, "sqrt": catalog.sqrt, "sum": catalog.sum, "mean": catalog.mean, "prod": np.prod,
        "min": np.min, "max": np.max, "plus": np.add, "minus": np.subtract, "times": np.multiply,
        "isempty": lambda x: getattr(x, "size", None) == 0 if hasattr(x, "size") else np.size(x) == 0,
        "numel": catalog.numel, "prodofsize": catalog.numel,
        "size": catalog.size, "length": lambda x: max(catalog.size(x)) if np.size(x) else 0,
        "ndims": lambda x: len(catalog.size(x)), "isclass": _name_isclass,
        "islogical": lambda x: np.asarray(x).dtype.kind == "b",
        "isreal": np.isrealobj, "isnumeric": lambda x: np.asarray(x).dtype.kind in "iufc",
    }
    if not isinstance(function, str) or function not in choices:
        raise ValueError("Supply a Python callable or one of the named operations documented in help")
    return choices[function]


def _callback(function, arrays, shape, *, uniform, nargout, extra=()):
    if not isinstance(uniform, (bool, np.bool_)):
        raise TypeError("UniformOutput must be logical")
    count = _integer(nargout, 1, "Number of outputs")
    callback = _operation(function)
    outputs = [[] for _ in range(count)]
    for values in zip(*(array.ravel(order="F") for array in arrays)):
        answer = callback(*values, *extra)
        if count == 1:
            parts = (answer,)
        elif not isinstance(answer, (tuple, list)) or len(answer) != count:
            raise ValueError("The callback must return the requested number of outputs")
        else:
            parts = answer
        for results, result in zip(outputs, parts):
            if uniform:
                primitive = np.asarray(result)
                if primitive.size != 1 or primitive.dtype.kind not in "biufcUSMm":
                    raise ValueError("Uniform outputs must contain scalar values")
                result = primitive.ravel()[0]
            results.append(result)
    formatted = []
    for results in outputs:
        if not uniform:
            formatted.append(CellArray(shape, results))
        else:
            array = np.asarray(results)
            if array.dtype.kind not in "biufcUSMm":
                raise ValueError("Uniform outputs must form a homogeneous array")
            formatted.append(array.reshape(shape, order="F"))
    return formatted[0] if count == 1 else tuple(formatted)


def cellfun(function, *values, UniformOutput=True, nargout=1):
    """Apply a callable to corresponding entries of one or more same-size cell arrays.

    For named operations use abs, sqrt, sum, mean, prod, min, max, plus, minus,
    times, isempty, numel, prodofsize, size, length, ndims, isclass, islogical,
    isreal, or isnumeric. Named size and isclass accept one trailing argument.
    Set UniformOutput=False to collect arbitrary results in cells.

    Example: cellfun('sum', num2cell([[1, 2, 3], [4, 5, 6]], 1))
    """
    extra = ()
    if isinstance(function, str) and function in ("size", "isclass") and len(values) == 2 and not iscell(values[1]):
        extra, values = values[1:], values[:1]
    arrays = tuple(_cells(value) for value in values)
    if not arrays or any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Supply one or more cell arrays of the same size")
    return _callback(function, arrays, arrays[0].shape, uniform=UniformOutput, nargout=nargout, extra=extra)


def arrayfun(function, *values, UniformOutput=True, nargout=1):
    """Apply a callable or documented cellfun operation to corresponding array elements.

    Input arrays must have the same size. Use UniformOutput=False for cell
    results or nargout for functions returning more than one output.

    Example: arrayfun('plus', [[1, 2], [3, 4]], [[10, 20], [30, 40]])
    """
    arrays = tuple(_dense(value) for value in values)
    if not arrays or any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Supply one or more equally shaped input arrays")
    return _callback(function, arrays, arrays[0].shape, uniform=UniformOutput, nargout=nargout)
