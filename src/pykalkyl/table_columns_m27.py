"""Variable selection, row windows, and structural table conversions."""

from collections.abc import Mapping
from itertools import chain
import operator
import sys

import numpy as np
from scipy import sparse

from .catalog import _integer
from .cells_m26 import _cells
from .container_types_m26 import CellArray, TableArray, StructArray, _field_names, _make_struct
from .structures_m26 import _strings, _structure
from .tables_m26 import _build_table, _column, _names, table, table2array
from .table_support_m27 import _from_rows, _like, _rows_of, _selector, _tabular, _table_selection, _type_of


def _size(value):
    if istabular(value):
        return _tabular(value)[0].shape
    shape = value.shape if hasattr(value, "shape") else np.shape(value)
    return (1, 1) if len(shape) == 0 else (1, shape[0]) if len(shape) == 1 else shape


def width(value):
    """Return the number of table variables or columns in an array.

    Example: width(table([1, 2], [3, 4]))
    """
    return _size(value)[1]


def height(value):
    """Return the number of rows in a table, timetable, or array.

    Example: height([[1, 2], [3, 4], [5, 6]])
    """
    return _size(value)[0]


def istabular(value):
    """Test if a value is a table or timetable.

    Example: istabular(table([1, 2]))
    """
    return isinstance(value, TableArray) or isinstance(value, dict) and value.get("type") == "timetable"


def _window(value, count, from_end):
    n = _integer(count, 0, "Number of rows")
    start = max(0, height(value) - n) if from_end else 0
    rows = slice(start, None if from_end else n)
    if istabular(value):
        parts = _tabular(value)
        return _like(parts, parts[0].names, parts[0].columns, index=rows)
    if sparse.issparse(value) or isinstance(value, StructArray):
        return value[rows, :]
    return np.atleast_2d(np.asanyarray(value))[rows, ...]


def head(value, k=8):
    """Return the first k rows of a table, timetable, or array.

    Example: head(table([10, 20, 30]), 2)
    """
    return _window(value, k, False)


def tail(value, k=8):
    """Return the last k rows of a table, timetable, or array.

    Example: tail([[1, 2], [3, 4]], 1)
    """
    return _window(value, k, True)


def variables(workspace, *names):
    """Summarize variables from a supplied workspace mapping in a table.

    Report names, shapes, byte estimates, classes, sparse and complex flags.
    `Global` is false for values supplied in an ordinary mapping.

    Example: variables({'x': [[1, 2]], 'state': 'ready'}, 'x')
    """
    if not isinstance(workspace, Mapping) and not isinstance(workspace, StructArray):
        raise TypeError("Mapping or scalar structure of workspace variables is required")
    if isinstance(workspace, StructArray):
        if workspace.size != 1:
            raise ValueError("Scalar workspace structure is required")
        workspace = workspace._records.ravel()[0]
    order = tuple(workspace) if not names else tuple(chain.from_iterable(_strings(name, "Variable names") for name in names))
    order = [name for name in dict.fromkeys(order) if name in workspace]
    samples = [workspace[name] for name in order]
    arrays = [np.asarray(value) if isinstance(value, (tuple, list)) else value for value in samples]
    shapes = [_size(value) for value in samples]
    # A cell keeps arrays of size vectors with different ranks as single variable elements.
    sizes = CellArray((len(samples), 1), (np.array(shape) for shape in shapes))
    byte_counts = [
        value.data.nbytes + getattr(value, "indices", np.empty(0)).nbytes
        + getattr(value, "indptr", np.empty(0)).nbytes if sparse.issparse(value)
        else getattr(value, "nbytes", sys.getsizeof(value))
        for value in arrays
    ]
    return table(np.asarray(order, dtype=str), sizes, byte_counts, [_type_of(value) for value in arrays],
                 [False] * len(samples), [sparse.issparse(value) for value in samples],
                 [np.iscomplexobj(value.data if sparse.issparse(value) else value) for value in arrays],
                 VariableNames=["Name", "Size", "Bytes", "Class", "Global", "Sparse", "Complex"])


def vartype(type_name):
    """Create a variable-type selector for table operations such as removevars.

    Example: vartype('numeric')
    """
    names = _strings(type_name, "Type")
    if len(names) != 1 or not names[0]:
        raise ValueError("Type must be a single nonempty name")
    return {"vartype": names[0]}


_RELATIONS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
              "==": operator.eq, "~=": operator.ne, "!=": operator.ne}


def rowfilter(source, selector=None, *, Conditions=()):
    """Create a portable row filter for named variables, or apply it to a table.

    Conditions are triples of variable name, comparison operator, and value.
    Multiple conditions are combined with logical AND.

    Example: T = table([1, 2, 3], VariableNames=['x']); rowfilter(T, rowfilter(T, Conditions=[['x', '>', 1]]))
    """
    if selector is None:
        if istabular(source):
            data, times, label = _tabular(source)
            names = list(data.names) if times is None else [label, *data.names]
        else:
            names = _strings(source, "Variable names")
        checked = []
        for condition in Conditions:
            if len(condition) != 3:
                raise ValueError("Conditions must contain a name, operator, and value")
            name, comparator, test = condition
            if name not in names or comparator not in _RELATIONS:
                raise ValueError("Unknown variable name or row filter comparison")
            checked.append([name, comparator, test])
        return {"rowfilter": {"names": names, "conditions": checked}}
    parts = _tabular(source)
    if not Conditions and isinstance(selector, dict) and selector.get("type") in ("timerange", "withtol"):
        from .timetable_m27 import _time_mask

        data, times, _ = parts
        return _like(parts, data.names, data.columns, index=_time_mask(times, selector))
    if Conditions or not isinstance(selector, dict) or selector.keys() != {"rowfilter"}:
        raise ValueError("Supply one rowfilter selector")
    data, times, label = parts
    payload = selector["rowfilter"]
    conditions = rowfilter(source, Conditions=payload["conditions"])["rowfilter"]["conditions"]
    mask = np.ones(data.row_count, dtype=bool)
    for name, comparator, test in conditions:
        if times is not None and name == label:
            column = times
        else:
            variable = data[name]
            if variable.shape[1] != 1:
                raise ValueError("Conditions require single-column variables")
            column = variable[:, 0]
        result = np.asarray(_RELATIONS[comparator](column, test))
        if result.shape != mask.shape:
            raise ValueError("Predicate must produce one logical value per row")
        mask &= result
    return _like(parts, data.names, data.columns, index=mask)


def _insertion(data, before, after, remaining):
    if before is None and after is None:
        return len(remaining)
    if before is not None and after is not None:
        raise ValueError("Specify Before or After, not both")
    index = _selector(before if before is not None else after, data.names)
    if len(index) != 1 or index[0] not in remaining:
        raise ValueError("Insertion location must select a retained variable")
    return remaining.index(index[0]) + (after is not None)


def addvars(value, *new, Before=None, After=None, NewVariableNames=None):
    """Add variables at the right edge or beside a selected existing variable.

    Example: addvars(table([1, 2], VariableNames=['A']), [3, 4], NewVariableNames=['B'])
    """
    parts = _tabular(value)
    data = parts[0]
    location = _insertion(data, Before, After, list(range(len(data.names))))
    names, cols = [], []
    for item in new:
        if istabular(item):
            nested = _tabular(item)[0]
            names.extend(nested.names)
            cols.extend(nested.columns)
        else:
            default = f"Var{len(data.names) + len(names) + 1}"
            while default in data.names or default in names:
                default += "_"
            names.append(default)
            cols.append(_column(item))
    if any(col.shape[0] != data.row_count for col in cols):
        raise ValueError("The added variables must have the same row count")
    if NewVariableNames is not None:
        names = _names(NewVariableNames, len(cols), "New variable names")
    return _like(parts, (*data.names[:location], *names, *data.names[location:]),
                 (*data.columns[:location], *cols, *data.columns[location:]))


def removevars(value, vars):
    """Delete variables named or selected by one-based or logical indices.

    Example: removevars(table([1, 2], [3, 4]), 2)
    """
    data = _tabular(value)[0]
    remove = set(_selector(vars, data.names, data.columns))
    return _table_selection(value, [i for i in range(len(data.names)) if i not in remove])


def movevars(value, vars, *, Before=None, After=None):
    """Move selected variables to the right edge or beside a retained variable.

    Example: movevars(table([1], [2], [3]), 3, Before=1)
    """
    data = _tabular(value)[0]
    indices = _selector(vars, data.names, data.columns)
    keep = [i for i in range(len(data.names)) if i not in indices]
    pos = _insertion(data, Before, After, keep)
    return _table_selection(value, keep[:pos] + indices + keep[pos:])


def renamevars(value, vars, newNames):
    """Replace the names of specified table or timetable variables.

    Example: renamevars(table([1, 2]), 1, 'Measurement')
    """
    parts = _tabular(value)
    data = parts[0]
    indices = _selector(vars, data.names, data.columns)
    names = list(data.names)
    for i, replacement in zip(indices, _names(newNames, len(indices), "New variable names")):
        names[i] = replacement
    return _like(parts, names, data.columns)


def splitvars(value, vars=None, *, NewVariableNames=None):
    """Split selected matrix-valued variables into individual columns.

    Example: splitvars(table([[1, 2], [3, 4]], VariableNames=['XY']))
    """
    parts = _tabular(value)
    data = parts[0]
    selection = set(_selector(vars, data.names, data.columns))
    number = sum(data.columns[i].shape[1] for i in selection if data.columns[i].shape[1] > 1)
    manual = iter(_names(NewVariableNames, number, "New variable names")) if NewVariableNames is not None else None
    names, columns = [], []
    for i, (name, col) in enumerate(zip(data.names, data.columns)):
        if i not in selection or col.shape[1] == 1:
            names.append(name)
            columns.append(col)
            continue
        for j in range(col.shape[1]):
            names.append(next(manual) if manual is not None else f"{name}_{j + 1}")
            columns.append(col[:, j:j + 1])
    return _like(parts, names, columns)


def mergevars(value, vars, *, NewVariableName=None, MergeAsTable=False):
    """Combine selected compatible variables into one multicolumn variable.

    Example: mergevars(table([1, 2], [3, 4]), [1, 2], NewVariableName='XY')
    """
    if MergeAsTable:
        raise ValueError("Use compatible arrays when merging table variables")
    parts = _tabular(value)
    data = parts[0]
    chosen = _selector(vars, data.names, data.columns)
    if not chosen:
        raise ValueError("Select at least one variable")
    name = "MergedVariables" if NewVariableName is None else _names(NewVariableName, 1, "Merged variable name")[0]
    combined = table2array(_tabular(_table_selection(value, chosen))[0])
    first = min(chosen)
    keep = [i for i in range(len(data.names)) if i not in chosen]
    before = [i for i in keep if i < first]
    after = [i for i in keep if i > first]
    return _like(parts, [*(data.names[i] for i in before), name, *(data.names[i] for i in after)],
                 [*(data.columns[i] for i in before), combined, *(data.columns[i] for i in after)])


def convertvars(value, vars, dataType):
    """Convert selected variables with a named class constructor or callable.

    Example: convertvars(table([1, 0, 2]), 1, 'logical')
    """
    from .catalog import numeric_functions

    parts = _tabular(value)
    data = parts[0]
    if callable(dataType):
        function = dataType
    elif dataType in {"double", "single", "logical", "int8", "uint8", "int16", "uint16", "int32", "uint32",
                      "int64", "uint64", "string", "cellstr", "datetime", "duration"}:
        function = numeric_functions()[dataType]
    else:
        raise ValueError("Unsupported target variable type")
    columns = list(data.columns)
    for i in _selector(vars, data.names, data.columns):
        converted = _column(function(columns[i]))
        if converted.shape[0] != data.row_count:
            raise ValueError("Converted variables must preserve the row count")
        columns[i] = converted
    return _like(parts, data.names, columns)


def struct2table(value, *, AsArray=False, RowNames=None):
    """Convert fields of a scalar structure or array of records to table variables.

    Example: struct2table(struct('Name', 'item', 'Value', 10), AsArray=True)
    """
    records = _structure(value)
    if records.size == 1 and not AsArray:
        record = records._records.ravel()[0]
        return table(*(record[name] for name in records.fields), VariableNames=records.fields, RowNames=RowNames)
    columns = [_from_rows([record[name] for record in records._records.ravel(order="F")]) for name in records.fields]
    return _build_table(columns, records.size, records.fields, RowNames)


def cell2table(value, *, VariableNames=None, RowNames=None):
    """Convert each column of a two-dimensional cell array to a table variable.

    Example: cell2table(num2cell([[1, 2], [3, 4]]), VariableNames=['A', 'B'])
    """
    values = _cells(value)
    if values.ndim != 2:
        raise ValueError("Two-dimensional cell array is required")
    return _build_table([_from_rows(list(values[:, j])) for j in range(values.shape[1])],
                        values.shape[0], VariableNames, RowNames)


def table2cell(value):
    """Return table data variables as cell columns, excluding names and row times.

    Example: table2cell(table([1, 2], ['first', 'second']))
    """
    data = _tabular(value)[0]
    return CellArray(data.shape, chain.from_iterable(_rows_of(col) for col in data.columns))


def table2struct(value, *, ToScalar=False):
    """Convert table variables to structure fields, with one record per row by default.

    Example: table2struct(table([1, 2], ['first', 'second'], VariableNames=['n', 'label']))
    """
    data = _tabular(value)[0]
    fields = _field_names(data.names)
    if ToScalar:
        return _make_struct((1, 1), fields, [data.columns])
    rows = zip(*(_rows_of(col) for col in data.columns)) if fields else (() for _ in range(data.row_count))
    return _make_struct((data.row_count, 1), fields, rows)
