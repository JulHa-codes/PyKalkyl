"""Structure arrays, field operations, and fieldwise callbacks."""

from math import prod

import numpy as np

from .array_tools import _entries
from .catalog import _integer
from .cells_m26 import _as_char, _callback, _cells, _character_text, _dense
from .container_types_m26 import CellArray, StructArray, _field_names, _make_struct


def _from_dict(value):
    fields = _field_names(value)
    return _make_struct((1, 1), fields, [value.values()])


def _structure(value):
    if isinstance(value, StructArray):
        return value
    if type(value) is dict:
        return _from_dict(value)
    raise TypeError("Structure array or a scalar Python dictionary is required")


def _records(value):
    return value._records.ravel(order="F")


def _strings(value, label):
    text = _character_text(value)
    if text is not None:
        value = text
    items = np.asanyarray(value).ravel(order="F")
    result = []
    for item in items:
        if not isinstance(item, str):
            item = _character_text(item)
        if not isinstance(item, str):
            raise TypeError(f"{label} must contain text entries")
        result.append(str(item))
    return result


def struct(*arguments):
    """Create structures from ordered field-value pairs or a scalar Python dictionary.

    Nonscalar cell-valued fields create equally shaped structure arrays.
    Other values and scalar cells are replicated across the resulting shape.

    Example: struct('label', 'test', 'values', num2cell([1, 2]))
    """
    if not arguments:
        return _from_dict({})
    if len(arguments) == 1:
        value, = arguments
        if isstruct(value):
            return _structure(value)
        if isinstance(value, (list, np.ndarray)) and np.size(value) == 0:
            return _make_struct((0, 0), (), [])
        raise TypeError("Supply a dictionary, an empty array, or field-value pairs")
    if len(arguments) % 2:
        raise TypeError("Supply field-value pairs")
    names = [_strings(name, "Field names") for name in arguments[::2]]
    if any(len(name) != 1 for name in names):
        raise ValueError("Every field name must be a single string")
    fields = _field_names(name[0] for name in names)
    values = arguments[1::2]
    shapes = {value.shape for value in values if isinstance(value, CellArray) and value.size != 1}
    if len(shapes) > 1:
        raise ValueError("Nonscalar cell values must have matching shapes")
    shape = next(iter(shapes), (1, 1))
    columns = []
    for value in values:
        if isinstance(value, CellArray):
            flat = value.ravel(order="F")
            columns.append(flat.tolist() if flat.size != 1 else [flat[0]] * prod(shape))
        else:
            columns.append([value] * prod(shape))
    return _make_struct(shape, fields, zip(*columns))


def isstruct(value):
    """Test whether a value is a structure array or a compatible Python dictionary.

    Example: isstruct(struct('gain', 2))
    """
    if isinstance(value, StructArray):
        return True
    if type(value) is not dict:
        return False
    try:
        _field_names(value)
    except ValueError:
        return False
    return True


def isfield(value, fields):
    """Check field names against a structure schema, returning one logical per name.

    Example: isfield(struct('gain', 2), ['gain', 'offset'])
    """
    chars = _character_text(fields)
    text = fields if chars is None else chars
    data = np.asanyarray(text)
    names = _strings(text, "Field names")
    available = set(_structure(value).fields) if isstruct(value) else set()
    results = np.array([name in available for name in names], dtype=bool)
    return results.reshape(data.shape, order="F")[()]


def fieldnames(value):
    """List structure field names as a column cell array in their stored order.

    Example: fieldnames(struct('gain', 2, 'offset', 4))
    """
    fields = _structure(value).fields
    return CellArray((len(fields), 1), (_as_char(field) for field in fields))


def _index(value, component):
    indices = _entries(component, "Indices")
    if len(indices) == 0:
        raise ValueError("An index list cannot be empty")
    requested = tuple(_integer(item, 1, "Index") - 1 for item in indices)
    shape = value.shape
    if len(requested) == 1:
        if requested[0] >= prod(shape):
            raise ValueError("Linear index exceeds the array size")
        return np.unravel_index(requested[0], shape, order="F")
    if len(requested) != len(shape) or any(index >= n for index, n in zip(requested, shape)):
        raise ValueError("Subscripts must match the array dimensions")
    return requested


def _record(value):
    array = _structure(value)
    if not array.size:
        raise ValueError("An empty structure has no records")
    return _records(array)[0]


def _key(part):
    if isinstance(part, str):
        return str(part)
    text = _character_text(part)
    return str(text) if isinstance(text, str) else None


def getfield(value, *path):
    """Read a field or follow nested names and one-based scalar or component indices.

    A name applied to a structure array selects its first record. Pass a
    scalar index or a vector of axis subscripts to select another record.

    Example: getfield(struct('config', struct('gain', 6)), 'config', 'gain')
    """
    result = _structure(value)
    if not path or all(_key(part) is None for part in path):
        raise ValueError("Specify at least one field name")
    for part in path:
        name = _key(part)
        if name is not None:
            record = _record(result)
            if name not in record:
                raise ValueError(f"Unknown structure field {name!r}")
            result = record[name]
        elif isinstance(result, StructArray):
            position = _index(result, part)
            result = result[position]
        else:
            array = _dense(result)
            result = array[_index(array, part)]
    return result


def _scalar_field_update(value, index, name, rest, replacement):
    target = value._records[index]
    if not isinstance(target, dict):
        raise ValueError("Select one structure record")
    if rest:
        previous = target.get(name, _from_dict({}))
        replacement = _assign(previous, rest, replacement)
    fields = value.fields if name in value.fields else (*value.fields, name)
    target = target.copy()
    target[name] = replacement
    records = value._records.copy(order="F")
    records[index] = target
    empty = np.empty((0, 0))
    return _make_struct(value.shape, fields, ([record.get(name, empty) for name in fields]
                                             for record in records.ravel(order="F")))


def _assign(value, path, replacement):
    part, *rest = path
    name = _key(part)
    if name is not None or isstruct(value):
        array = _structure(value)
        if not array.size:
            raise ValueError("Cannot update a missing structure record")
        if name is None:
            index = _index(array, part)
            if not rest or (name := _key(rest[0])) is None:
                raise ValueError("A structure-array index must be followed by a field name")
            rest = rest[1:]
        else:
            index = (0,) * array.ndim
        field, = _field_names([name])
        return _scalar_field_update(array, index, field, rest, replacement)
    array = _dense(value).copy()
    coordinate = _index(array, part)
    if rest:
        replacement = _assign(array[coordinate], rest, replacement)
    array[coordinate] = replacement
    return array


def setfield(value, *arguments):
    """Return a structure with a field set, adding nested fields as needed.

    Supply a name path and the replacement value. Existing records and array
    elements can be selected by one-based scalar or component indices.

    Example: setfield(struct('gain', 2), 'config', 'enabled', True)
    """
    if len(arguments) < 2 or all(_key(part) is None for part in arguments[:-1]):
        raise ValueError("Specify a field path and replacement value")
    return _assign(_structure(value), arguments[:-1], arguments[-1])


def rmfield(value, fields):
    """Return a structure with the named fields removed from all records.

    Example: rmfield(struct('gain', 2, 'offset', 4), 'offset')
    """
    source = _structure(value)
    excluded = set(_strings(fields, "Field names"))
    absent = excluded.difference(source.fields)
    if absent:
        raise ValueError(f"Unknown structure fields {sorted(absent)!r}")
    schema = tuple(name for name in source.fields if name not in excluded)
    return _make_struct(source.shape, schema, ([record[name] for name in schema] for record in _records(source)))


def orderfields(value, order=None, *, nargout=1):
    """Reorder fields alphabetically or using a schema, names, or 1-based permutation.

    Use nargout=2 to receive the indices of the reordered fields.

    Example: orderfields(struct('z', 1, 'a', 2), nargout=2)
    """
    source = _structure(value)
    if order is None:
        schema = tuple(sorted(source.fields))
    elif isstruct(order):
        schema = _structure(order).fields
    elif np.asanyarray(order).dtype.kind in "biuf":
        positions = tuple(_integer(item, 1, "Field position") - 1 for item in _entries(order, "Field positions"))
        if sorted(positions) != list(range(len(source.fields))):
            raise ValueError("Field positions must form a permutation")
        schema = tuple(source.fields[position] for position in positions)
    else:
        schema = tuple(_strings(order, "Field names"))
    if len(schema) != len(source.fields) or set(schema) != set(source.fields):
        raise ValueError("The order must name each source field exactly once")
    result = _make_struct(source.shape, schema, ([record[name] for name in schema] for record in _records(source)))
    if nargout == 2:
        return result, np.array([source.fields.index(name) + 1 for name in schema], dtype=np.intp)[None, :]
    if nargout != 1:
        raise ValueError("Request one or two outputs")
    return result


def struct2cell(value):
    """Convert structure fields into the first dimension of a cell array.

    Example: struct2cell(struct('a', 3, 'b', 4))
    """
    array = _structure(value)
    shape = (len(array.fields), *array.shape)
    while len(shape) > 2 and shape[-1] == 1:
        shape = shape[:-1]
    return CellArray(shape, (record[name] for record in _records(array) for name in array.fields))


def cell2struct(value, fields, dim=1):
    """Create structure records by taking fields along a selected 1-based cell dimension.

    Example: cell2struct(num2cell([[2, 4], [8, 16]]), ['low', 'high'], 1)
    """
    cells = _cells(value)
    names = _field_names(_strings(fields, "Field names"))
    axis = _integer(dim, 1, "Dimension") - 1
    if axis >= cells.ndim or len(names) != cells.shape[axis]:
        raise ValueError("The number of fields must match the selected cell dimension")
    array = np.moveaxis(cells, axis, 0)
    tail = array.shape[1:]
    shape = tail + (1,) * max(0, 2 - len(tail))
    columns = array.reshape((len(names), prod(shape)), order="F")
    return _make_struct(shape, names, (columns[:, index] for index in range(columns.shape[1])))


def structfun(function, value, *, UniformOutput=True, nargout=1):
    """Apply a Python callable or documented cellfun operation to each scalar structure field.

    Uniform results form column arrays. With UniformOutput=False, each output
    is a structure preserving the original field names.

    Example: structfun('abs', struct('gain', -2, 'offset', 5))
    """
    source = _structure(value)
    if source.size != 1:
        raise ValueError("structfun requires a scalar structure")
    record = _record(source)
    shape = (len(source.fields), 1)
    cells = CellArray(shape, (record[name] for name in source.fields))
    result = _callback(function, (cells,), shape, uniform=UniformOutput, nargout=nargout)
    if UniformOutput:
        return result

    def as_structure(out):
        return _make_struct((1, 1), source.fields, [out.ravel(order="F")])

    if nargout == 1:
        return as_structure(result)
    return tuple(as_structure(out) for out in result)


def namedargs2cell(value):
    """Interleave field names and values of a scalar structure in a row cell array.

    Example: namedargs2cell(struct('Width', 800, 'Height', 600))
    """
    source = _structure(value)
    if source.size != 1:
        raise ValueError("Scalar structure of argument names is required")
    record = _record(source)
    return CellArray((1, 2 * len(source.fields)), (part for name in source.fields
                                                  for part in (_as_char(name), record[name])))
