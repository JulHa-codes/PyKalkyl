"""Relational joins and long/wide table reshaping."""

from collections import defaultdict

import numpy as np

from .calendar_m25 import _output
from .container_types_m26 import CellArray, TableArray
from .tables_m26 import _build_table, _names, table2array
from .table_support_m27 import _from_rows, _rows_of, _selector, _tabular, _wrap_timetable


_MISSING = object()


def _key(value):
    if value is None:
        return _MISSING
    array = np.asarray(value)
    if array.ndim or array.dtype.kind not in "biufUSMm":
        raise ValueError("Keys must be scalar real, string, or time values")
    if array.dtype.kind in "Mm":
        return _MISSING if np.isnat(array) else array.astype("int64").item()
    if array.dtype.kind == "f" and np.isnan(array):
        return _MISSING
    return array.item()


def _row_keys(columns, count):
    keys = [[_key(value) for value in _rows_of(column)] for column in columns]
    return list(zip(*keys)) if keys else [()] * count


def _key_order(key):
    return tuple((item is _MISSING, 0 if item is _MISSING else item) for item in key)


def _group_indices(columns, rows, *, include_missing=False):
    groups = defaultdict(list)
    for index, key in enumerate(_row_keys(columns, rows)):
        if include_missing or _MISSING not in key:
            groups[key].append(index)
    return [(key, np.array(groups[key], dtype=np.intp)) for key in sorted(groups, key=_key_order)]


def _take_missing(column, indices):
    if not np.any(indices < 0):
        return column[indices, :]
    if isinstance(column, CellArray):
        return CellArray((len(indices), column.shape[1]),
                         (column[i, j] if i >= 0 else np.empty((0, 0))
                          for j in range(column.shape[1]) for i in indices))
    if not isinstance(column, np.ndarray):
        raise ValueError("Missing rows cannot be inserted into structure-valued columns")
    kind = column.dtype.kind
    fill = {"M": np.datetime64("NaT", "us"), "m": np.timedelta64("NaT", "us"), "U": "", "S": b""}.get(kind)
    if fill is None:
        fill = np.nan if kind in "fc" else 0
    result = np.full((len(indices), column.shape[1]), fill, dtype=column.dtype)
    mask = indices >= 0
    result[mask, :] = column[indices[mask], :]
    return result


def _unique_names(names):
    result, occupied = [], set()
    for name in names:
        base = name or "Empty"
        unique, i = base, 2
        while unique in occupied:
            unique = f"{base}_{i}"
            i += 1
        result.append(unique)
        occupied.add(unique)
    return result


def _join_keys(left, right, use_times, Keys, LeftKeys, RightKeys):
    if use_times:
        return [], []
    if Keys is None and LeftKeys is None and RightKeys is None:
        Keys = [name for name in left.names if name in right.names]
    if Keys is not None:
        if LeftKeys is not None or RightKeys is not None:
            raise ValueError("Specify common keys or separate left and right keys")
        LeftKeys = RightKeys = Keys
    if LeftKeys is None or RightKeys is None:
        raise ValueError("Supply left and right keys together")
    a = _selector(LeftKeys, left.names, left.columns)
    b = _selector(RightKeys, right.names, right.columns)
    if not a or len(a) != len(b):
        raise ValueError("The inputs must have matched, nonempty key variables")
    return a, b


def _join_pairs(a_keys, b_keys, join_type):
    lookup = defaultdict(list)
    for j, key in enumerate(b_keys):
        if _MISSING not in key:
            lookup[key].append(j)
    matched = set()
    pairs = []
    for i, key in enumerate(a_keys):
        matches = lookup.get(key, ())
        if matches:
            pairs.extend((key, i, j) for j in matches)
            matched.update(matches)
        elif join_type in ("left", "full"):
            pairs.append((key, i, -1))
    if join_type in ("right", "full"):
        pairs.extend((key, -1, j) for j, key in enumerate(b_keys) if j not in matched)
    pairs.sort(key=lambda item: _key_order(item[0]))
    return tuple(np.fromiter((row[side] for row in pairs), dtype=np.intp, count=len(pairs)) for side in (1, 2))


def _join(first, second, *, Keys, LeftKeys, RightKeys, LeftVariables, RightVariables, join_type, merge, nargout):
    left, at, label = _tabular(first)
    right, bt, _ = _tabular(second)
    if (at is None) != (bt is None):
        raise ValueError("Join two tables or two timetables")
    use_times = at is not None
    if use_times and any(value is not None for value in (Keys, LeftKeys, RightKeys)):
        raise ValueError("Timetable joins use row times as their keys")
    if use_times and at.dtype.kind != bt.dtype.kind:
        raise ValueError("Row times must have the same type")
    ak, bk = _join_keys(left, right, use_times, Keys, LeftKeys, RightKeys)
    avars = _selector(LeftVariables, left.names, left.columns)
    bvars = _selector(RightVariables, right.names, right.columns)
    acols = [left.columns[i] for i in ak] if not use_times else [at[:, None]]
    bcols = [right.columns[i] for i in bk] if not use_times else [bt[:, None]]
    a_groups, b_groups = _row_keys(acols, left.row_count), _row_keys(bcols, right.row_count)
    ai, bi = _join_pairs(a_groups, b_groups, join_type)

    a_names, a_cols = [left.names[i] for i in avars], [_take_missing(left.columns[i], ai) for i in avars]
    if merge:
        for i, j in zip(ak, bk):
            if i in avars and np.any(ai < 0):
                replacement = _take_missing(right.columns[j], bi)
                # Promote string width and compatible numeric types before assignment.
                column = a_cols[avars.index(i)].astype(np.result_type(left.columns[i], replacement), copy=False)
                column[ai < 0] = replacement[ai < 0]
                a_cols[avars.index(i)] = column
        bvars = [i for i in bvars if i not in bk]
    b_names, b_cols = [right.names[i] for i in bvars], [_take_missing(right.columns[i], bi) for i in bvars]
    duplicates = set(a_names).intersection(b_names)
    names = _unique_names([*(f"{name}_left" if name in duplicates else name for name in a_names),
                           *(f"{name}_right" if name in duplicates else name for name in b_names)])
    data = _build_table(a_cols + b_cols, len(ai), names, None)
    if use_times:
        times = np.empty(len(ai), dtype=at.dtype)
        present = ai >= 0
        times[present], times[~present] = at[ai[present]], bt[bi[~present]]
        data = _wrap_timetable(data, times, label if label not in names else "RowTimes")
    return _output([data, (ai + 1).reshape(-1, 1), (bi + 1).reshape(-1, 1)], nargout)


def innerjoin(left, right, *, Keys=None, LeftKeys=None, RightKeys=None, LeftVariables=None, RightVariables=None,
              nargout=1):
    """Join matching key rows, producing all combinations of repeated key values.

    Optional index outputs contain one-based source rows. Timetables match row times.

    Example: L = table([2, 1], [20, 10], VariableNames=['id', 'left']); R = table([1, 3], [100, 300], VariableNames=['id', 'right']); innerjoin(L, R)
    """
    return _join(left, right, Keys=Keys, LeftKeys=LeftKeys, RightKeys=RightKeys, LeftVariables=LeftVariables,
                 RightVariables=RightVariables, join_type="inner", merge=True, nargout=nargout)


def outerjoin(left, right, *, Keys=None, LeftKeys=None, RightKeys=None, LeftVariables=None, RightVariables=None,
              Type="full", MergeKeys=False, nargout=1):
    """Join key rows and retain unmatched rows from the chosen side or both sides.

    Type selects full, left, or right. Missing floating and time entries use NaN or NaT.
    Optional indices use zero for an absent source row.

    Example: L = table([2, 1], [20., 10.], VariableNames=['id', 'left']); R = table([1, 3], [100., 300.], VariableNames=['id', 'right']); outerjoin(L, R, MergeKeys=True)
    """
    if Type not in ("full", "left", "right"):
        raise ValueError("Outer join type must be full, left, or right")
    return _join(left, right, Keys=Keys, LeftKeys=LeftKeys, RightKeys=RightKeys, LeftVariables=LeftVariables,
                 RightVariables=RightVariables, join_type=Type, merge=MergeKeys, nargout=nargout)


def stack(value, vars, *, ConstantVariables=None, NewDataVariableName=None, IndexVariableName=None, nargout=1):
    """Interleave one set of table variables into one variable with a text indicator.

    Repeat constant variables and timetable times for each stacked row.

    Example: T = table([1, 2], [4, 5], VariableNames=['A', 'B']); stack(T, ['A', 'B'], NewDataVariableName='X', IndexVariableName='From')
    """
    data, times, label = _tabular(value)
    selected = _selector(vars, data.names, data.columns)
    if not selected:
        raise ValueError("Choose at least one variable to stack")
    constants = ([i for i in range(len(data.names)) if i not in selected] if ConstantVariables is None
                 else _selector(ConstantVariables, data.names, data.columns))
    if set(constants).intersection(selected):
        raise ValueError("Stacked and constant variables must be disjoint")
    rows = data.row_count
    source_names = [data.names[i] for i in selected]
    matrix = [data.columns[i] for i in selected]
    if len({col.shape[1] for col in matrix}) != 1:
        raise ValueError("Stacked variables must have the same width")
    multipliers = len(selected)
    # Use the table conversion rules to test type compatibility.
    values = table2array(TableArray(tuple(source_names), tuple(matrix), rows))
    values = values.reshape(rows * multipliers, matrix[0].shape[1])
    source_rows = np.repeat(np.arange(rows), multipliers)
    constants_cols = [data.columns[i][source_rows, :] for i in constants]
    labels = np.tile(source_names, rows).reshape(-1, 1)
    name = "_".join(source_names) if NewDataVariableName is None else _names(NewDataVariableName, 1, "Data name")[0]
    index_name = f"{name}_Indicator" if IndexVariableName is None else _names(IndexVariableName, 1, "Index name")[0]
    names = [*(data.names[i] for i in constants), index_name, name]
    row_names = None if data.row_names is None else _unique_names(
        [f"{data.row_names[i]}_{source}" for i in range(rows) for source in source_names])
    result = _build_table([*constants_cols, labels, values], len(source_rows), names, row_names)
    if times is not None:
        result = _wrap_timetable(result, times[source_rows], label)
    return _output([result, (source_rows + 1)[:, None]], nargout)


def unstack(value, vars, ivar, *, GroupingVariables=None, NewVariableNames=None, AggregationFunction=None, nargout=1):
    """Spread table data across distinct indicator values, grouping the other columns.

    Repeated numerical values are summed by default. Explicit reducers can
    be sum, mean, min, max, first, last, or a Python callable.

    Example: T = table([1, 1, 2, 2], ['A', 'B', 'A', 'B'], [2., 3., 4., 5.], VariableNames=['ID', 'Type', 'Value']); unstack(T, 'Value', 'Type')
    """
    data, times, label = _tabular(value)
    chosen = _selector(vars, data.names, data.columns)
    indicator, = _selector(ivar, data.names, data.columns)
    excluded = set(chosen) | {indicator}
    group_vars = ([i for i in range(len(data.names)) if i not in excluded] if GroupingVariables is None
                  else _selector(GroupingVariables, data.names, data.columns))
    if indicator in chosen or excluded.intersection(group_vars):
        raise ValueError("Group, indicator, and data variables must be disjoint")
    indicator_rows = _rows_of(data.columns[indicator])
    labels = sorted({_key(item) for item in indicator_rows} - {_MISSING})
    grouping = [data.columns[i] for i in group_vars]
    if times is not None:
        grouping.insert(0, times[:, None])
    groups = _group_indices(grouping, data.row_count)
    representatives = np.array([indices[0] for _, indices in groups], dtype=np.intp)
    columns = [data.columns[i][representatives, :] for i in group_vars]
    names = [data.names[i] for i in group_vars]
    count = len(labels) * len(chosen)
    provided = iter(_names(NewVariableNames, count, "New variable names")) if NewVariableNames is not None else None
    for i in chosen:
        values = data.columns[i]
        default = "sum" if values.dtype.kind in "biufc" else "first"
        method = default if AggregationFunction is None else AggregationFunction
        for key in labels:
            name = str(key) if len(chosen) == 1 else f"{data.names[i]}_{key}"
            names.append(next(provided) if provided is not None else name)
            result_rows = []
            for _, indices in groups:
                matching = [j for j in indices if _key(indicator_rows[j]) == key]
                if not matching:
                    row = _take_missing(values, np.array([-1]))[0, :]
                else:
                    source = values[matching, :]
                    if callable(method):
                        row = method(source)
                    elif method in ("first", "last"):
                        row = source[0 if method == "first" else -1, :]
                    elif method in ("sum", "mean", "min", "max"):
                        row = getattr(np, method)(source, axis=0)
                    else:
                        raise ValueError("Unsupported unstack aggregation")
                result_rows.append(row)
            columns.append(_from_rows(result_rows) if result_rows else values[:0, :])
    result = _build_table(columns, len(groups), _unique_names(names), None)
    if times is not None:
        result = _wrap_timetable(result, times[representatives], label)
    return _output([result, (representatives + 1)[:, None]], nargout)


def rows2vars(value, *, VariableNamesSource=None):
    """Reorient table rows as variables and retain the original variable names.

    Example: rows2vars(table([1, 2], [3, 4], VariableNames=['A', 'B']))
    """
    data, times, _ = _tabular(value)
    source = None if VariableNamesSource is None else _selector(VariableNamesSource, data.names, data.columns)
    if source is not None and len(source) != 1:
        raise ValueError("Select exactly one name source")
    keep = [i for i in range(len(data.names)) if source is None or i != source[0]]
    new_names = (list(map(str, _rows_of(data.columns[source[0]]))) if source is not None else list(data.row_names or
                 ([str(time) for time in times] if times is not None else [f"Var{i+1}" for i in range(data.row_count)])))
    values = [_rows_of(data.columns[i]) for i in keep]
    columns = [_from_rows([column[i] for column in values]) for i in range(data.row_count)]
    return _build_table([np.asarray([data.names[i] for i in keep], dtype=str)[:, None], *columns],
                        len(keep), _unique_names(["OriginalVariableNames", *new_names]), None)
