"""Tables built from named dense variables."""

import numpy as np

from .array_tools import _entries
from .catalog import _integer
from .cells_m26 import _cells, _character_text, cell
from .container_types_m26 import CellArray, TableArray, StructArray, _make_struct, _table_names
from .structures_m26 import _strings


def _column(value):
    if isinstance(value, StructArray):
        if value.ndim != 2 or value.shape[1] == 0:
            raise ValueError("Structure table variables must have two dimensions and a positive width")
        return value
    array = np.asanyarray(value)
    if array.ndim > 2 or (array.dtype.kind not in "biufcSUMm" and not isinstance(array, CellArray)):
        raise TypeError("Table variables must be dense numeric, text, temporal, cell, or structure arrays")
    if array.ndim <= 1:
        return array.reshape(-1, 1).copy()
    if array.shape[1] == 0:
        raise ValueError("Each table variable must have at least one column")
    return array.copy()


def _names(value, count, label):
    return _table_names(_strings(value, label), count, label)


def _build_table(columns, rows, names, row_names):
    if rows is None:
        rows = columns[0].shape[0] if columns else (len(_strings(row_names, "Row names")) if row_names is not None else 0)
    if any(column.shape[0] != rows for column in columns):
        raise ValueError("All table variables must have the same row count")
    if names is None:
        names = tuple(f"Var{index+1}" for index in range(len(columns)))
    else:
        names = _names(names, len(columns), "Variable names")
    rows_labels = None if row_names is None else _names(row_names, rows, "Row names")
    return TableArray(names, columns, rows, rows_labels)


def _preallocate(rows, typename):
    dtype = {
        "double": "float64", "single": "float32", "logical": "bool", "int8": "int8", "int16": "int16",
        "int32": "int32", "int64": "int64", "uint8": "uint8", "uint16": "uint16", "uint32": "uint32",
        "uint64": "uint64", "string": "U1", "datetime": "datetime64[us]", "duration": "timedelta64[us]",
        "doublenan": "float64", "singlenan": "float32",
    }
    if typename == "cell":
        return cell(rows, 1)
    if typename not in dtype:
        raise ValueError(f"Unsupported table variable type {typename!r}")
    kind = dtype[typename]
    if typename in {"doublenan", "singlenan"}:
        return np.full((rows, 1), np.nan, dtype=kind)
    if typename == "datetime":
        return np.full((rows, 1), np.datetime64("NaT"), dtype=kind)
    return np.zeros((rows, 1), dtype=kind)


def table(*variables, VariableNames=None, RowNames=None, Size=None, VariableTypes=None):
    """Build a table from aligned row-bearing variables or preallocate typed columns.

    Specify VariableNames and optional RowNames. For preallocation use Size=[rows,vars]
    and VariableTypes. Native one-dimensional inputs become column variables.

    Example: table([1, 2, 3], ['alpha', 'beta', 'gamma'], VariableNames=['Id', 'Label'])
    """
    if Size is not None or VariableTypes is not None:
        if variables or Size is None or VariableTypes is None:
            raise ValueError("Preallocation requires both Size and VariableTypes without data variables")
        dimensions = tuple(_integer(item, 0, "Table dimension") for item in _entries(Size, "Size"))
        if len(dimensions) != 2:
            raise ValueError("Size must be [rows,vars]")
        rows, count = dimensions
        types = _strings(VariableTypes, "Variable types")
        if len(types) != count:
            raise ValueError("Specify one type per variable")
        return _build_table(tuple(_preallocate(rows, kind) for kind in types), rows, VariableNames, RowNames)
    columns = tuple(_column(value) for value in variables)
    return _build_table(columns, None, VariableNames, RowNames)


def istable(value):
    """Test whether a value is a table.

    Example: istable(table([1, 2], ['a', 'b']))
    """
    return isinstance(value, TableArray)


def array2table(value, *, VariableNames=None, RowNames=None):
    """Split the columns of a dense numeric, logical, text, or temporal matrix into table variables.

    A native one-dimensional Python array is taken as a row vector.

    Example: array2table([[1, 3], [2, 5]], VariableNames=['Id', 'Value'])
    """
    array = np.asanyarray(value)
    if array.ndim > 2 or array.dtype.kind not in "biufcSUMm":
        raise TypeError("Homogeneous dense matrix is required")
    array = np.atleast_2d(array)
    columns = tuple(array[:, i:i+1].copy() for i in range(array.shape[1]))
    return _build_table(columns, array.shape[0], VariableNames, RowNames)


def table2array(value):
    """Horizontally join table variables with compatible numeric, text, or temporal types.

    Numeric columns use NumPy promotion. Compatible cell and structure
    variables retain their container type.

    Example: table2array(table([1, 2], [[3, 4], [5, 6]]))
    """
    if not istable(value):
        raise TypeError("Table is required")
    arrays = value.columns
    if not arrays:
        return np.empty((value.row_count, 0))
    if all(isinstance(array, StructArray) for array in arrays):
        names = arrays[0].fields
        if any(array.fields != names for array in arrays):
            raise ValueError("Structure table variables must use the same ordered fields")
        records = np.concatenate([array._records for array in arrays], axis=1).view(CellArray)
        return StructArray(names, records)
    if any(isinstance(array, StructArray) for array in arrays):
        raise ValueError("Structure variables can only be combined with structures")
    kinds = {array.dtype.kind for array in arrays}
    if not (kinds <= set("biufc") or kinds <= set("US") or kinds in ({"M"}, {"m"}, {"O"})):
        raise ValueError("Table variables must have compatible types to form one array")
    output = np.concatenate(arrays, axis=1)
    if kinds == {"O"}:
        return output.view(CellArray)
    from .text_chars_m26 import ischar

    if all(ischar(array) for array in arrays):
        return output.view(type(arrays[0]))
    return output
