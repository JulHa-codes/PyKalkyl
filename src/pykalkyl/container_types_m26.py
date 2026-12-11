"""Cells, structures, and tables with portable typed representations."""

from dataclasses import dataclass
from itertools import islice
from math import prod
import re

import numpy as np


CONTAINER_TAGS = frozenset(("cell_value", "struct_value", "table_value"))
_FIELD_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*")
_PORTABLE_DTYPES = {
    np.dtype(name).name: np.dtype(name)
    for name in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                 "float16", "float32", "float64", "complex64", "complex128")
}


ERROR_SHAPE = "Container data length does not match its shape"


def _wire_shape(values, length, *, minimum=2):
    if (not isinstance(values, list) or not minimum <= len(values) <= 64
            or any(type(value) is not int or not 0 <= value <= np.iinfo(np.intp).max for value in values)
            or prod(values) != length):
        raise ValueError(ERROR_SHAPE)
    return tuple(values)


def _field_name(value):
    if not isinstance(value, str) or _FIELD_NAME.fullmatch(value) is None:
        raise ValueError("Structure field names must start with a letter and contain only letters, digits and underscores")
    return str(value)


def _field_names(values):
    result = tuple(_field_name(name) for name in values)
    if len(set(result)) != len(result):
        raise ValueError("Structure field names must be unique")
    return result


def _table_names(names, count, label):
    if len(names) != count or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{label} must contain one nonempty string per entry")
    result = tuple(str(name) for name in names)
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must be unique")
    return result


class CellArray(np.ndarray):
    """Heterogeneous cell array backed by an object array."""

    def __new__(cls, shape, values):
        result = np.empty(shape, dtype=object, order="F").view(cls)
        flat = result.ravel(order="F")
        remaining = iter(values)
        count = 0
        for i, value in enumerate(islice(remaining, flat.size)):
            flat[i] = value
            count += 1
        if count != flat.size or next(remaining, _END) is not _END:
            raise ValueError(ERROR_SHAPE)
        return result


_END = object()


@dataclass(frozen=True)
class StructArray:
    """Structure records with a common ordered field schema, including empty arrays."""

    fields: tuple
    _records: CellArray

    @property
    def shape(self):
        return self._records.shape

    @property
    def ndim(self):
        return self._records.ndim

    @property
    def size(self):
        return self._records.size

    def __getitem__(self, key):
        if isinstance(key, str):
            if key not in self.fields:
                raise KeyError(key)
            if self.size == 1:
                return self._records.ravel(order="F")[0][key]
            return CellArray(self.shape, (record[key] for record in self._records.ravel(order="F")))
        item = self._records[key]
        return StructArray(self.fields, item) if isinstance(item, CellArray) else dict(item)


def _make_struct(shape, fields, values):
    # Keep each record's field order aligned with the array's schema.
    return StructArray(fields, CellArray(shape, (dict(zip(fields, row, strict=True)) for row in values)))


@dataclass(frozen=True)
class TableArray:
    """A table with ordered named columns and optional row names."""

    names: tuple
    columns: tuple
    row_count: int
    row_names: tuple | None = None

    @property
    def shape(self):
        return self.row_count, len(self.names)

    @property
    def ndim(self):
        return 2

    @property
    def size(self):
        return prod(self.shape)

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                return self.columns[self.names.index(key)]
            except ValueError:
                raise KeyError(key) from None
        row, column = key
        values = self.columns[column]
        if isinstance(values, StructArray):
            cells = values[row, 0]
            return cells if values.shape[1] == 1 else values[row, :]
        return values[row, 0] if values.shape[1] == 1 else values[row, :]


def _pack_item(value):
    """Wrap primitive arrays to preserve element type and empty dimensions in typed containers."""
    if type(value) is np.ndarray or isinstance(value, np.generic) and value.dtype.kind in "biufc":
        value = np.asarray(value)
        if value.dtype.kind == "U" or value.dtype.name in _PORTABLE_DTYPES:
            dtype = "text" if value.dtype.kind == "U" else value.dtype.name
            return {"array": {"shape": list(value.shape), "dtype": dtype, "data": value.ravel(order="F").tolist()}}
    return {"value": value}


def _unpack_item(entry, decode):
    if not isinstance(entry, dict):
        raise ValueError("Invalid container item")
    if entry.keys() == {"value"}:
        return decode(entry["value"])
    if entry.keys() != {"array"}:
        raise ValueError("Invalid container item")
    array = entry["array"]
    if not isinstance(array, dict) or array.keys() != {"shape", "dtype", "data"}:
        raise ValueError("Invalid array item")
    data = array["data"]
    if not isinstance(data, list) or not isinstance(array["dtype"], str):
        raise ValueError("Invalid array data")
    shape = _wire_shape(array["shape"], len(data), minimum=0)
    values = decode(data)
    if array["dtype"] == "text":
        if any(not isinstance(value, str) for value in values):
            raise ValueError("Text array data must contain strings")
        return np.asarray(values, dtype=str).reshape(shape, order="F")[()]
    dtype = _PORTABLE_DTYPES.get(array["dtype"])
    if dtype is None or any(type(value) not in (bool, int, float, complex) for value in values):
        raise ValueError("Unsupported array item data type")
    return np.asarray(values).astype(dtype, casting="same_value").reshape(shape, order="F")[()]


def encode_container(value):
    """Return a shallow typed payload and leave nested values to the shared codec."""
    if isinstance(value, CellArray):
        return {"cell_value": {"shape": list(value.shape),
                                "data": [_pack_item(item) for item in value.ravel(order="F")]}}
    if isinstance(value, StructArray):
        return {"struct_value": {"shape": list(value.shape), "fields": list(value.fields),
                                  "data": [[_pack_item(record[name]) for name in value.fields]
                                           for record in value._records.ravel(order="F")]}}
    if isinstance(value, TableArray):
        return {"table_value": {"rows": value.row_count, "names": list(value.names),
                                 "row_names": None if value.row_names is None else list(value.row_names),
                                 "columns": [_pack_item(column) for column in value.columns]}}
    return None


def _decode_table(payload, decode):
    if payload.keys() != {"rows", "names", "row_names", "columns"}:
        raise ValueError("Invalid table payload")
    rows, names, row_names, columns = (payload[key] for key in ("rows", "names", "row_names", "columns"))
    if (type(rows) is not int or not 0 <= rows <= np.iinfo(np.intp).max or not isinstance(names, list)
            or not isinstance(columns, list) or (row_names is not None and not isinstance(row_names, list))):
        raise ValueError("Invalid table dimensions or column metadata")
    names = _table_names(names, len(columns), "Variable names")
    row_names = _table_names(row_names, rows, "Row names") if row_names is not None else None
    columns = tuple(_unpack_item(column, decode) for column in columns)
    if any(not isinstance(column, (np.ndarray, StructArray)) or len(column.shape) != 2
           or column.shape[0] != rows or column.shape[1] == 0 for column in columns):
        raise ValueError("Every table variable must be a matrix with the table's row count")
    return TableArray(names, columns, rows, row_names)


def decode_container(value, decode):
    """Validate and rebuild a typed container from its encoded form."""
    tag, payload = next(iter(value.items()))
    if not isinstance(payload, dict):
        raise ValueError("Invalid container payload")
    if tag == "table_value":
        return _decode_table(payload, decode)
    expected = {"shape", "data", "fields"} if tag == "struct_value" else {"shape", "data"}
    if payload.keys() != expected or not isinstance(payload["data"], list):
        raise ValueError("Invalid container data")
    rows = payload["data"]
    shape = _wire_shape(payload["shape"], len(rows))
    if tag == "cell_value":
        return CellArray(shape, (_unpack_item(item, decode) for item in rows))
    if not isinstance(payload["fields"], list):
        raise ValueError("Invalid structure field names")
    fields = _field_names(payload["fields"])
    if any(not isinstance(row, list) or len(row) != len(fields) for row in rows):
        raise ValueError("Structure records must match their field names")
    return _make_struct(shape, fields, ([_unpack_item(entry, decode) for entry in row] for row in rows))
