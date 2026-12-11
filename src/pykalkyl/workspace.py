"""Workspace metadata, cell editing and portable, pickle-free snapshots."""

import json
import math
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np


SCALAR_TYPES = {type(None), bool, int, float, complex, str}
ARRAY_KINDS = "biufcSUmM"
NUMERIC_KINDS = "biufc"
MAX_CELL_CHARS = 128
MAX_INSPECT_SIDE = 100
MAX_INSPECT_CELLS = 2_500
MAX_MANIFEST_BYTES = 8 * 1024 * 1024


def _numpy_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value
    return None


def _structured(value):
    from .container_types_m26 import CellArray, TableArray, StructArray
    from .text_chars_m26 import CharArray

    return isinstance(value, (CellArray, TableArray, StructArray, CharArray))


_PORTABLE_M27_TYPES = {"timetable", "categorical", "calendarDuration"}


def _portable_m27_type(value):
    tag = value.get("type") if isinstance(value, dict) else None
    return tag if isinstance(tag, str) and tag in _PORTABLE_M27_TYPES else None


def _validated_m27_value(value, kind):
    if kind == "categorical":
        from .categorical_m27 import categorical

        return categorical(value)
    if kind == "calendarDuration":
        from .calendar_duration_m27 import calendarDuration

        return calendarDuration(value)
    from .table_support_m27 import _tabular, _wrap_timetable

    return _wrap_timetable(*_tabular(value))


def _describe(value):
    from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

    if _structured(value):
        return list(value.shape), False, value.ndim <= 2
    if isinstance(value, (csc_array, csc_matrix, csr_array, csr_matrix)) and value.ndim == 2:
        return list(value.shape), False, True
    array = _numpy_value(value)
    if array is None:
        return [], type(value) in SCALAR_TYPES - {type(None)}, type(value) in SCALAR_TYPES
    shape = list(array.shape)
    writable = not isinstance(array, np.ndarray) or array.flags.writeable
    return shape, writable and len(shape) <= 2 and array.dtype.kind in NUMERIC_KINDS, (
        len(shape) <= 2 and array.dtype.kind in ARRAY_KINDS
    )


def _display(value):
    if type(value) is str:
        visible = value[:MAX_CELL_CHARS].encode("utf-8", "backslashreplace").decode("utf-8")
        return visible + ("…" if len(value) > MAX_CELL_CHARS else "")
    if type(value) is bytes:
        return _display(value[:MAX_CELL_CHARS].decode("utf-8", errors="replace"))
    if type(value) is int and value.bit_length() > 400:
        return f"<{value.bit_length()}-bit int>"
    if type(value) in SCALAR_TYPES:
        return str(value)
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return str(value)
    if isinstance(value, dict):
        fields = ", ".join(str(key) for key in value.keys())
        return _display("{" + fields + "}")
    array = _numpy_value(value)
    if array is not None and array.ndim == 0:
        item = array.item()
        if type(item) in SCALAR_TYPES or type(item) is bytes:
            return _display(item)
        return str(array)[:MAX_CELL_CHARS]
    return f"<{type(value).__name__}>"


def _grid_shape(shape):
    if not shape:
        return 1, 1
    if len(shape) == 1:
        return 1, shape[0]
    return shape[0], shape[1]


def _cell(value, shape, row, column):
    if not shape:
        if getattr(value, "ndim", None) == 0:
            return value[()]
        return value
    if len(shape) == 1:
        return value[column]
    return value[row, column]


def variable_info(name, value):
    shape, editable, inspectable = _describe(value)
    if inspectable:
        rows, columns = _grid_shape(shape)
        if not shape:
            preview = _display(_cell(value, shape, 0, 0))
        elif rows and columns:
            values = [_display(_cell(value, shape, 0, col)) for col in range(min(columns, 4))]
            if rows > 1 or columns > 4:
                values.append("…")
            preview = "[" + ", ".join(values) + "]"
        else:
            preview = "[]"
    elif "sympy" in sys.modules and isinstance(value, (sys.modules["sympy"].Basic, sys.modules["sympy"].MatrixBase)):
        preview = " ".join(str(value).split())
        preview = preview if len(preview) <= MAX_CELL_CHARS else preview[:MAX_CELL_CHARS - 1] + "…"
    else:
        preview = f"<{type(value).__name__}>"
    return {"name": name, "type": type(value).__name__, "shape": shape,
            "editable": editable, "preview": preview}


def inspect_cells(value, row, column, rows, columns):
    if any(type(item) is not int or item < 0 for item in (row, column, rows, columns)):
        raise ValueError("Cell offsets and counts must be nonnegative integers")
    if rows > MAX_INSPECT_SIDE or columns > MAX_INSPECT_SIDE or rows * columns > MAX_INSPECT_CELLS:
        raise ValueError(f"An inspection can contain at most {MAX_INSPECT_CELLS} cells")
    shape, _, inspectable = _describe(value)
    if not inspectable:
        return [[f"<{type(value).__name__}>"]] if row == column == 0 and rows and columns else []
    row_count, column_count = _grid_shape(shape)
    return [
        [_display(_cell(value, shape, r, c)) for c in range(column, min(column + columns, column_count))]
        for r in range(row, min(row + rows, row_count))
    ]


def _parse_scalar(kind, text):
    if kind is bool:
        normalized = text.strip().lower()
        if normalized in {"1", "true"}:
            return True
        if normalized in {"0", "false"}:
            return False
        raise ValueError("Enter true or false for a boolean cell")
    return kind(text)


def edit_cell(value, row, column, text):
    shape, editable, _ = _describe(value)
    if not editable:
        raise ValueError(f"Variables of type {type(value).__name__} cannot be edited")
    rows, columns = _grid_shape(shape)
    if type(row) is not int or type(column) is not int or not (0 <= row < rows and 0 <= column < columns):
        raise ValueError("Cell is outside the variable's dimensions")
    if type(text) is not str:
        raise ValueError("Cell value must be text")
    array = _numpy_value(value)
    if array is None:
        return _parse_scalar(type(value), text)

    dtype = array.dtype
    scalar_type = {"b": bool, "i": int, "u": int, "f": float, "c": complex}[dtype.kind]
    parsed = _parse_scalar(scalar_type, text)
    if scalar_type is int and not np.iinfo(dtype).min <= parsed <= np.iinfo(dtype).max:
        raise ValueError(f"Value is outside the range of {dtype}")
    with np.errstate(over="raise"):
        converted = np.asarray(parsed).astype(dtype)[()]
    if isinstance(array, np.generic):
        return converted
    index = () if not shape else (column,) if len(shape) == 1 else (row, column)
    array[index] = converted
    return array


def _encode_scalar(value):
    if type(value) is int:
        return "int", hex(value)
    if type(value) is float:
        return "float", value.hex()
    if type(value) is complex:
        return "complex", [value.real.hex(), value.imag.hex()]
    return type(value).__name__, value


def _decode_scalar(kind, value):
    if kind == "NoneType" and value is None:
        return None
    if kind == "bool" and type(value) is bool:
        return value
    if kind == "str" and type(value) is str:
        return value
    if kind == "int" and type(value) is str:
        return int(value, 16)
    if kind == "float" and type(value) is str:
        return float.fromhex(value)
    if kind == "complex" and type(value) is list and len(value) == 2 and all(type(item) is str for item in value):
        return complex(float.fromhex(value[0]), float.fromhex(value[1]))
    raise ValueError("Invalid workspace scalar")


def save_workspace(path, variables):
    """Write variables atomically and return the names of unsupported values."""
    from .graph_model_m26 import _graph, is_graph_model
    from .mcp_numeric import _encode_value

    path = Path(path)
    entries = []
    skipped = []
    temporary = tempfile.NamedTemporaryFile(prefix=".pykalkyl-", dir=path.parent, delete=False)
    try:
        with temporary, zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, value in variables.items():
                if type(value) in SCALAR_TYPES:
                    kind, data = _encode_scalar(value)
                    entries.append({"name": name, "type": kind, "value": data})
                    continue
                graph_value = is_graph_model(value)
                kind = _portable_m27_type(value)
                if _structured(value) or graph_value or kind is not None:
                    try:
                        if graph_value:
                            value = _graph(value).value()
                        elif kind is not None:
                            value = _validated_m27_value(value, kind)
                        data = _encode_value(value)
                        serialized = json.dumps(data, allow_nan=False).encode("utf-8")
                    except (TypeError, ValueError, RecursionError):
                        skipped.append(name)
                        continue
                    member = f"values/{len(entries)}.json"
                    archive.writestr(member, serialized)
                    entries.append({"name": name, "type": "typed-value", "file": member})
                    continue
                array = _numpy_value(value)
                if array is None or array.dtype.kind not in ARRAY_KINDS:
                    skipped.append(name)
                    continue
                entry = f"arrays/{len(entries)}.npy"
                with archive.open(entry, "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, np.asarray(array), allow_pickle=False)
                kind = "numpy-scalar" if isinstance(array, np.generic) else "ndarray"
                entries.append({"name": name, "type": kind, "file": entry})
            manifest = json.dumps({"version": 1, "variables": entries}, allow_nan=False).encode("utf-8")
            if len(manifest) > MAX_MANIFEST_BYTES:
                raise ValueError("Workspace manifest is too large")
            archive.writestr("manifest.json", manifest)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return skipped


def load_workspace(path):
    """Validate and decode an archive before returning any variables."""
    from .graph_model_m26 import _graph, is_graph_model
    from .mcp_numeric import _decode_value

    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        if len(set(members)) != len(members):
            raise ValueError("Workspace archive has duplicate members")
        manifest_info = archive.getinfo("manifest.json")
        if manifest_info.file_size > MAX_MANIFEST_BYTES:
            raise ValueError("Workspace manifest is too large")
        manifest = json.loads(archive.read(manifest_info))
        if not isinstance(manifest, dict) or type(manifest.get("version")) is not int or manifest["version"] != 1:
            raise ValueError("Unsupported workspace format")
        entries = manifest.get("variables")
        if type(entries) is not list:
            raise ValueError("Workspace variable list is invalid")
        used_members = {"manifest.json"}
        variables = {}
        for entry in entries:
            if type(entry) is not dict:
                raise ValueError("Workspace variable entry is invalid")
            name = entry.get("name")
            if not isinstance(name, str) or not name.isidentifier() or name.startswith("__") or name in variables:
                raise ValueError("Workspace has an invalid or duplicate variable name")
            kind = entry.get("type")
            if kind in ("numpy-scalar", "ndarray"):
                member = entry.get("file")
                if member != f"arrays/{len(variables)}.npy" or member in used_members:
                    raise ValueError("Workspace has an invalid array reference")
                used_members.add(member)
                info = archive.getinfo(member)
                with archive.open(info) as stream:
                    version = np.lib.format.read_magic(stream)
                    readers = {
                        (1, 0): np.lib.format.read_array_header_1_0,
                        (2, 0): np.lib.format.read_array_header_2_0,
                    }
                    if version not in readers:
                        raise ValueError("Unsupported workspace array format")
                    shape, _, dtype = readers[version](stream)
                    if (dtype.kind not in ARRAY_KINDS or any(dimension < 0 for dimension in shape)
                            or math.prod(shape) * dtype.itemsize != info.file_size - stream.tell()):
                        raise ValueError("Workspace array data is invalid")
                    stream.seek(0)
                    array = np.lib.format.read_array(stream, allow_pickle=False)
                if kind == "numpy-scalar":
                    if array.shape != ():
                        raise ValueError("Workspace scalar has an invalid shape")
                    array = array[()]
                variables[name] = array
            elif kind == "typed-value":
                member = entry.get("file")
                if member != f"values/{len(variables)}.json" or member in used_members:
                    raise ValueError("Workspace has an invalid typed value reference")
                used_members.add(member)
                value = _decode_value(json.loads(archive.read(member)))
                if is_graph_model(value):
                    value = _graph(value).value()
                elif (model := _portable_m27_type(value)) is not None:
                    value = _validated_m27_value(value, model)
                elif not _structured(value):
                    raise ValueError("Workspace typed value has an invalid type")
                variables[name] = value
            else:
                variables[name] = _decode_scalar(kind, entry["value"])
        if used_members != set(members):
            raise ValueError("Workspace contains unexpected files")
    return variables
