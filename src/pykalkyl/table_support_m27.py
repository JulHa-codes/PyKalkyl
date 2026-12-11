"""Shared row, variable, and container selection for table operations."""

import numpy as np

from .catalog import _integer
from .container_types_m26 import CellArray, TableArray, StructArray, _table_names
from .structures_m26 import _strings
from .calendar_types_m25 import DATETIME, DURATION, temporal_array


def _wrap_timetable(table, times, time_name="Time"):
    times = temporal_array(times)
    if times is None or times.ndim > 2 or times.ndim == 2 and 1 not in times.shape:
        raise ValueError("Row times must be a vector of datetime or duration values")
    times = times.astype(DATETIME if times.dtype.kind == "M" else DURATION).ravel()
    if len(times) != table.row_count:
        raise ValueError("Row times must match the number of data rows")
    if not isinstance(time_name, str) or not time_name or time_name in table.names:
        raise ValueError("The row-time name must be nonempty and differ from variable names")
    return {"type": "timetable", "table": table, "times": times, "time_name": time_name}


def _tabular(value):
    if isinstance(value, TableArray):
        return value, None, None
    if isinstance(value, dict) and value.get("type") == "timetable":
        if value.keys() != {"type", "table", "times", "time_name"} or not isinstance(value["table"], TableArray):
            raise ValueError("Malformed timetable")
        model = _wrap_timetable(value["table"], value["times"], value["time_name"])
        return model["table"], model["times"], model["time_name"]
    raise TypeError("Table or timetable is required")


def _take(column, index):
    return column[index, :]


def _like(parts, names, columns, *, index=None):
    data, times, time_name = parts
    if index is None:
        rows, row_names = data.row_count, data.row_names
    else:
        index = np.arange(data.row_count)[index]
        rows = len(index)
        row_names = None if data.row_names is None else tuple(data.row_names[j] for j in index)
        columns = [_take(col, index) for col in columns]
        times = None if times is None else times[index]
    result = TableArray(_table_names(tuple(names), len(columns), "Variable names"), tuple(columns), rows, row_names)
    return result if times is None else _wrap_timetable(result, times, time_name)


def _type_of(value):
    if isinstance(value, CellArray):
        return "cell"
    if isinstance(value, StructArray):
        return "struct"
    if isinstance(value, TableArray):
        return "table"
    if isinstance(value, dict):
        return value.get("type", "struct")
    from .text_chars_m26 import ischar

    if ischar(value):
        return "char"
    dtype = np.asarray(value).dtype
    if dtype.kind == "M":
        return "datetime"
    if dtype.kind == "m":
        return "duration"
    if dtype.kind in "US":
        return "string"
    return {"float64": "double", "float32": "single", "complex128": "double",
            "complex64": "single", "bool": "logical"}.get(dtype.name, dtype.name)


def _matches_type(column, requested):
    label = _type_of(column)
    if requested == "cellstr":
        from .cells_m26 import iscellstr

        return iscellstr(column)
    if requested in ("numeric", "float", "integer"):
        floating = label in {"single", "double"}
        integral = label.startswith(("int", "uint"))
        return {"numeric": floating or integral, "float": floating, "integer": integral}[requested]
    return requested == label


def _selector(items, names, columns=None, *, label="Variables"):
    if items is None:
        return list(range(len(names)))
    if isinstance(items, dict) and items.keys() == {"vartype"} and columns is not None:
        return [i for i, column in enumerate(columns) if _matches_type(column, items["vartype"])]
    if isinstance(items, CellArray) or isinstance(items, (list, str)) and (
            isinstance(items, str) or any(isinstance(item, str) for item in items)):
        labels = _strings(items, label)
        try:
            indices = [names.index(name) for name in labels]
        except ValueError as exc:
            raise ValueError(f"Unknown {label.lower()} name") from exc
    else:
        arr = np.asarray(items)
        if arr.ndim > 2 or (arr.ndim == 2 and 1 not in arr.shape):
            raise ValueError(f"{label} must be a scalar or a vector")
        if arr.dtype.kind in "US":
            return _selector(arr.ravel().tolist(), names, columns, label=label)
        if arr.dtype.kind == "b":
            if arr.size != len(names):
                raise ValueError(f"Logical {label.lower()} index length does not match the table")
            return np.flatnonzero(arr).tolist()
        indices = [_integer(item, 1, label) - 1 for item in arr.flat]
        if any(index >= len(names) for index in indices):
            raise ValueError(f"{label} index exceeds the table")
    if len(indices) != len(set(indices)):
        raise ValueError(f"{label} cannot contain duplicates")
    return indices


def _rows_of(column):
    if isinstance(column, (CellArray, StructArray)):
        return [column[row, 0] if column.shape[1] == 1 else column[row, :]
                for row in range(column.shape[0])]
    return list(column[:, 0] if column.shape[1] == 1 else column)


def _from_rows(values):
    count = len(values)
    if count == 0:
        return np.empty((0, 1), dtype=float)
    # Retain row arrays when they share width and can form a homogeneous variable.
    arrays = [np.asarray(value) for value in values]
    if (len({array.size for array in arrays}) == 1 and all(array.ndim <= 2 for array in arrays)
            and (all(array.dtype.kind in "biufc" for array in arrays)
                 or len({array.dtype.kind for array in arrays}) == 1
                 and arrays[0].dtype.kind in "USMm")):
        width = arrays[0].size
        if width > 0:
            return np.vstack([array.reshape(1, width) for array in arrays])
    return CellArray((count, 1), values)


def _table_selection(value, indices):
    parts = _tabular(value)
    table = parts[0]
    return _like(parts, [table.names[i] for i in indices], [table.columns[i] for i in indices])
