"""Bind workspace variables to a block diagram before it runs.

Three links between a model and the workspace (the session namespace) exist:

* **Parameters.** A numeric block parameter may name a workspace variable instead of a literal, for example
  ``gain = K`` or ``numerator = plant.num`` (dotted names reach struct fields, dict keys and attributes).
  Literal constants such as ``pi``, ``inf`` and ``eps`` stay literals.
* **VariableSource data.** A ``VariableSource`` block with ``variable = u`` reads its signal from the workspace:
  an array ``[t, u1, ..., un]`` (first column time, one row per sample) or a struct/dict with ``time`` and
  ``values`` (also ``signals.values``, ``Time``/``Data``).
* **External inputs.** The model setting ``external_input`` (``ExternalInput`` in ``set_property``) names a
  variable in the same formats; it drives the top-level ``Input`` blocks (columns in port order), linearly
  interpolated between samples and held outside the sampled range.

:func:`bind_workspace` returns a copy of the model XML in which every reference is replaced by the exact
literal value (``repr`` of each double, so nothing is rounded), so simulation, C, Python and FMU export
all see the same numbers. Without a workspace, a model with references does not compile and names the
variable that needs binding.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from xml.etree import ElementTree

import numpy as np

from .model_blocks import (COMPLEX_VECTOR, LIBRARY, MATRIX, NUMBER, NUMERIC, VECTOR, ModelError,
                           workspace_reference)

__all__ = ["bind_workspace", "lookup", "signal_table", "workspace_links"]

_REFERENCE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def lookup(namespace: Mapping, reference: str):
    """Return the value of ``name`` or ``name.field.field`` from a namespace (dict keys or attributes)."""
    if not isinstance(reference, str) or not _REFERENCE.fullmatch(reference):
        raise ModelError(f"{reference!r} is not a workspace variable name")
    head, *fields = reference.split(".")
    if head not in namespace or head.startswith("__"):
        raise ModelError(f"Workspace variable {head!r} is not defined")
    value = namespace[head]
    for depth, field in enumerate(fields, 1):
        path = ".".join([head, *fields[:depth]])
        if isinstance(value, Mapping):
            if field not in value:
                raise ModelError(f"Workspace variable {path!r} is not defined")
            value = value[field]
        elif isinstance(value, np.ndarray) and value.dtype.names and field in value.dtype.names:
            value = value[field]
        elif not field.startswith("_") and hasattr(value, field):
            value = getattr(value, field)
        else:
            raise ModelError(f"Workspace variable {path!r} is not defined")
    return value


def _real(value, label):
    try:
        data = np.asarray(value)
    except Exception:  # noqa: BLE001 - any conversion failure is a type error for the user
        raise ModelError(f"{label} must be numeric") from None
    if data.dtype == object and data.size == 1:
        data = np.asarray(data.item())
    if data.dtype.kind == "b":
        data = data.astype(float)
    if data.dtype.kind == "c":
        if np.any(data.imag != 0):
            raise ModelError(f"{label} must be real")
        data = data.real
    if data.dtype.kind not in "iuf":
        raise ModelError(f"{label} must be numeric")
    data = data.astype(float)
    if np.any(np.isnan(data)):
        raise ModelError(f"{label} must not contain NaN")
    return data


def _number(value) -> str:
    return repr(float(value))


def _matrix_text(rows) -> str:
    return "[" + "; ".join(" ".join(_number(x) for x in row) for row in rows) + "]"


def _complex_text(value) -> str:
    value = complex(value)
    if value.imag == 0:
        return _number(value.real)
    sign = "-" if value.imag < 0 or (value.imag == 0 and str(value.imag).startswith("-")) else "+"
    return f"{_number(value.real)}{sign}{_number(abs(value.imag))}i"


def literal(param_type, value, label: str) -> str:
    """Format a workspace value as parameter text of the given kind (exact doubles)."""
    if param_type == COMPLEX_VECTOR:
        data = np.asarray(value)
        if data.dtype.kind not in "biufc" or (data.ndim == 2 and 1 not in data.shape) or data.ndim > 2:
            raise ModelError(f"{label} must be a numeric vector")
        flat = data.reshape(-1)
        if np.any(np.isnan(flat.real)) or (data.dtype.kind == "c" and np.any(np.isnan(flat.imag))):
            raise ModelError(f"{label} must not contain NaN")
        return "[" + " ".join(_complex_text(x) for x in flat) + "]"
    data = _real(value, label)
    if param_type == NUMBER:
        if data.size != 1:
            raise ModelError(f"{label} must be a scalar, got an array of size {data.size}")
        return _number(data.reshape(-1)[0])
    if param_type == VECTOR:
        if data.ndim > 2 or (data.ndim == 2 and 1 not in data.shape and data.size):
            raise ModelError(f"{label} must be a vector, got shape {data.shape}")
        return "[" + " ".join(_number(x) for x in data.reshape(-1)) + "]"
    if param_type in (MATRIX, NUMERIC):
        if param_type == NUMERIC and data.size == 1:
            return _number(data.reshape(-1)[0])
        if data.ndim > 2:
            raise ModelError(f"{label} must be a scalar, vector or matrix, got shape {data.shape}")
        rows = np.atleast_2d(data) if data.size else np.zeros((0, 0))
        return _matrix_text(rows.tolist()) if rows.size else "[]"
    raise ModelError(f"{label}: parameters of this kind cannot come from the workspace")


def _field(value, *names):
    for name in names:
        if isinstance(value, Mapping) and name in value:
            return value[name]
        if isinstance(value, np.ndarray) and value.dtype.names and name in value.dtype.names:
            return value[name]
        if not isinstance(value, (Mapping, np.ndarray)) and hasattr(value, name):
            return getattr(value, name)
    return None


def signal_table(value, label: str):
    """Return ``(times, rows)`` of a workspace signal: ``[t, u1..un]`` or a struct with time and values."""
    times = _field(value, "time", "Time", "t")
    values = None
    if times is not None:
        values = _field(value, "values", "Values", "data", "Data")
        if values is None:
            signals = _field(value, "signals", "Signals")
            values = _field(signals, "values", "Values") if signals is not None else None
        if values is None:
            raise ModelError(f"{label} has a time field but no values (use values or signals.values)")
        times = _real(times, f"{label} time").reshape(-1)
        values = _real(values, f"{label} values")
        if values.ndim <= 1:
            values = values.reshape(-1, 1) if values.size == times.size else values.reshape(1, -1)
        elif values.ndim > 2:
            raise ModelError(f"{label} values must be a vector or a matrix")
        if values.shape[0] != times.size and values.shape[1] == times.size:
            values = values.T
        if values.shape[0] != times.size:
            raise ModelError(f"{label} needs one row of values per time ({times.size}), got {values.shape[0]}")
    else:
        table = _real(value, label)
        if table.ndim != 2 or table.shape[1] < 2 or table.shape[0] < 1:
            raise ModelError(f"{label} must be a matrix [t, u1, ..., un] with time in the first column, or a "
                             f"struct with time and values (got shape {table.shape})")
        times, values = table[:, 0], table[:, 1:]
    if not times.size:
        raise ModelError(f"{label} contains no samples")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)):
        raise ModelError(f"{label} must contain finite times and values")
    if np.any(np.diff(times) < 0):
        raise ModelError(f"{label} times must be nondecreasing")
    return times.tolist(), values.tolist()


def _input_function(times, rows):
    """Linear interpolation of the rows over times, holding the first/last row outside the range."""
    t_array = np.asarray(times, dtype=float)
    columns = np.asarray(rows, dtype=float)

    def inputs(t):
        if t <= t_array[0]:
            return columns[0].tolist()
        if t >= t_array[-1]:
            return columns[-1].tolist()
        return [float(np.interp(t, t_array, columns[:, j])) for j in range(columns.shape[1])]

    return inputs


def _parse(xml: str) -> ElementTree.Element:
    from .model_xml import _ModelTree

    data = xml.encode("utf-8") if isinstance(xml, str) else xml
    try:
        return ElementTree.fromstring(data, parser=ElementTree.XMLParser(target=_ModelTree()))
    except ElementTree.ParseError as error:
        raise ModelError(f"Malformed model XML: {error}") from None


def _blocks(system: ElementTree.Element, prefix: str = ""):
    blocks = system.find("blocks")
    for block in (blocks if blocks is not None else ()):
        if block.tag != "block":
            continue
        path = prefix + block.get("id", "?")
        yield path, block
        inner = block.find("system")
        if inner is not None:
            yield from _blocks(inner, path + ".")


def workspace_links(xml) -> list[dict]:
    """List every workspace link of a model: ``{"block", "param", "variable"}`` (block "" for the model)."""
    root = _parse(xml)
    links = []
    config = root.find("config")
    if config is not None and (config.get("external_input") or "").strip():
        links.append({"block": "", "param": "external_input", "variable": config.get("external_input").strip()})
    for path, block in _blocks(root):
        spec = LIBRARY.get(block.get("type", ""))
        if spec is None:
            continue
        types = dict(zip((name for name, _ in spec.params), spec.param_types))
        for param in block.findall("param"):
            name, text = param.get("name", ""), param.get("value", "")
            if block.get("type") == "VariableSource" and name == "variable" and text.strip():
                links.append({"block": path, "param": name, "variable": text.strip()})
                continue
            reference = workspace_reference(types.get(name), text)
            if reference is not None:
                links.append({"block": path, "param": name, "variable": reference})
    return links


def _set_param(block: ElementTree.Element, name: str, value: str) -> None:
    for param in block.findall("param"):
        if param.get("name") == name:
            param.set("value", value)
            return
    element = ElementTree.Element("param", {"name": name, "value": value})
    position = next((i for i, child in enumerate(block) if child.tag != "param"), len(block))
    block.insert(position, element)


def _absolute_fmus(root: ElementTree.Element, base: str) -> bool:
    """Make relative ``file`` paths of FMU blocks absolute (relative to the session folder ``base``)."""
    from pathlib import Path

    changed = False
    for _, block in _blocks(root):
        if block.get("type") != "FMU":
            continue
        for param in block.findall("param"):
            text = param.get("value", "").strip()
            if param.get("name") == "file" and text and not Path(text).expanduser().is_absolute():
                param.set("value", str(Path(base) / text))
                changed = True
    return changed


def bind_workspace(xml, namespace: Mapping | None, base: str | None = None):
    """Resolve all workspace links of a model.

    Returns ``(xml, inputs, changed)``: the model XML with literal values, the external-input function for
    ``simulate`` (None without ``external_input``) and whether anything was bound. Raises ``ModelError``
    naming the block, parameter and variable when a variable is missing or has the wrong shape. With ``base``
    (the session folder) relative FMU file paths are made absolute as well.
    """
    if isinstance(xml, bytes):
        xml = xml.decode("utf-8")
    links = workspace_links(xml)
    if not links:
        if base is not None and 'type="FMU"' in xml:
            root = _parse(xml)
            if _absolute_fmus(root, base):
                return '<?xml version="1.0" encoding="UTF-8"?>\n' + ElementTree.tostring(root, encoding="unicode") \
                    + "\n", None, True
        return xml, None, False
    if namespace is None:
        link = links[0]
        where = f"{link['block']!r} parameter {link['param']!r}" if link["block"] else "the model setting external_input"
        raise ModelError(f"{where} refers to the workspace variable {link['variable']!r}, but no workspace is "
                         "available")
    root = _parse(xml)
    inputs = None
    config = root.find("config")
    if config is not None and (config.get("external_input") or "").strip():
        name = config.get("external_input").strip()
        times, rows = signal_table(lookup(namespace, name), f"External input {name!r}")
        inputs = _input_function(times, rows)
    for path, block in _blocks(root):
        kind = block.get("type", "")
        spec = LIBRARY.get(kind)
        if spec is None:
            continue
        types = dict(zip((name for name, _ in spec.params), spec.param_types))
        for param in list(block.findall("param")):
            name, text = param.get("name", ""), param.get("value", "")
            if kind == "VariableSource" and name == "variable":
                variable = text.strip()
                if variable:
                    label = f"VariableSource block {path!r}: variable {variable!r}"
                    times, rows = signal_table(lookup(namespace, variable), label)
                    _set_param(block, "times", "[" + " ".join(_number(t) for t in times) + "]")
                    _set_param(block, "values", _matrix_text(rows))
                    param.set("value", "")
                continue
            reference = workspace_reference(types.get(name), text)
            if reference is None:
                continue
            label = f"{kind} block {path!r}: parameter {name!r} = {reference}"
            try:
                value = lookup(namespace, reference)
            except ModelError as error:
                raise ModelError(f"{label}: {error}") from None
            param.set("value", literal(types[name], value, label))
    if base is not None:
        _absolute_fmus(root, base)
    text = ElementTree.tostring(root, encoding="unicode")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + text + "\n", inputs, True
