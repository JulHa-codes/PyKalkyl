"""Grouped reductions and function application for portable tables."""

import numpy as np

from .calendar_m25 import _output
from .cells_m26 import _operation
from .container_types_m26 import CellArray, TableArray
from .structures_m26 import _strings
from .tables_m26 import _build_table, _column, _names, table, table2array
from .table_support_m27 import _from_rows, _like, _rows_of, _selector, _tabular, _type_of, _wrap_timetable
from .table_reshape_m27 import _group_indices, _row_keys, _unique_names


def _name(method):
    return method if isinstance(method, str) else getattr(method, "__name__", "Fun").lstrip("<").rstrip(">")


def _missing(array):
    if array.dtype.kind in "fc":
        return np.isnan(array)
    if array.dtype.kind in "Mm":
        return np.isnat(array)
    if array.dtype.kind in "US":
        return array == ""
    if array.dtype.kind == "O":
        return np.fromiter((value is None or isinstance(value, str) and value == "" for value in array.flat),
                           bool, array.size).reshape(array.shape)
    return np.zeros(array.shape, dtype=bool)


def _scalar_stat(method, array):
    if callable(method):
        return method(array)
    if method == "count":
        return array.size
    if method == "nummissing":
        return np.count_nonzero(_missing(array))
    visible = array[~_missing(array)]
    if method == "nnz":
        return np.count_nonzero(visible)
    if method == "numunique":
        return len(np.unique(visible))
    if method == "sum":
        return np.sum(visible)
    if method == "counts":
        return dict(zip(*(part.tolist() for part in np.unique(visible, return_counts=True))))
    if not visible.size:
        return np.nan
    if method in ("first", "last"):
        return visible[0 if method == "first" else -1]
    if method == "range":
        return np.max(visible) - np.min(visible)
    if method == "mode":
        labels, counts = np.unique(visible, return_counts=True)
        return labels[np.argmax(counts)]
    if method in ("q1", "q3"):
        from .summary_stats_m26 import quantile

        return quantile(visible, 0.25 if method == "q1" else 0.75)
    if method in ("std", "var"):
        return getattr(np, method)(visible, ddof=int(visible.size > 1))
    if method in ("min", "max", "mean", "median"):
        return getattr(np, method)(visible)
    raise ValueError(f"Unsupported summary method {method!r}")


def _by_column(method, data):
    if callable(method):
        return method(data)
    data = np.asarray(data)
    if data.ndim <= 1:
        return _scalar_stat(method, data)
    return [_scalar_stat(method, column) for column in data.T]


def _groups(data, groupvars, include_missing=False):
    groups = [] if groupvars is None else _selector(groupvars, data.names, data.columns)
    row_indices = _group_indices([data.columns[i] for i in groups], data.row_count,
                                 include_missing=include_missing)
    return groups, row_indices


def _data_selection(data, groups, selector):
    if selector is None:
        return [i for i, column in enumerate(data.columns)
                if i not in groups and hasattr(column, "dtype") and column.dtype.kind in "biufc"]
    selected = _selector(selector, data.names, data.columns)
    if set(selected).intersection(groups):
        raise ValueError("Data and grouping variables must be distinct")
    return selected


def _group_columns(data, groups, entries):
    representatives = np.fromiter((indices[0] for _, indices in entries), np.intp, len(entries))
    lengths = np.fromiter((len(indices) for _, indices in entries), np.int64, len(entries))
    return [*(data.columns[i][representatives, :] for i in groups), lengths[:, None]]


def groupsummary(value, groupvars, method=None, datavars=None, *, IncludeMissingGroups=True):
    """Count rows by group and optionally summarize selected variables.

    Supported names include sum, mean, min, max, median, std, var, and nummissing.

    Example: T = table(['A', 'B', 'A'], [1, 3, 5], VariableNames=['Group', 'Value']); groupsummary(T, 'Group', 'mean', 'Value')
    """
    data = _tabular(value)[0]
    grouping, entries = _groups(data, groupvars, IncludeMissingGroups)
    names = [*(data.names[i] for i in grouping), "GroupCount"]
    columns = _group_columns(data, grouping, entries)
    if method is not None:
        methods = [method] if callable(method) or isinstance(method, str) else method
        for func in methods:
            for i in _data_selection(data, grouping, datavars):
                values = [_by_column(func, data.columns[i][indices, :]) for _, indices in entries]
                names.append(f"{_name(func)}_{data.names[i]}")
                columns.append(_from_rows(values) if values else np.empty((0, data.columns[i].shape[1])))
    return _build_table(columns, len(entries), _unique_names(names), None)


def _predicate(method):
    if callable(method):
        return method
    if method == "all":
        return lambda *values: all(np.all(array) for array in values)
    if method == "any":
        return lambda *values: any(np.any(array) for array in values)
    if method == "allfinite":
        return lambda *values: all(np.all(np.isfinite(array)) for array in values)
    if method == "nonmissing":
        return lambda *values: not any(np.any(_missing(np.asarray(array))) for array in values)
    raise ValueError("Use a Python predicate or all, any, allfinite, or nonmissing")


def groupfilter(value, groupvars, method, datavars=None):
    """Keep rows for which a group predicate is true.

    Predicates can return a scalar or one logical value per row. MCP accepts
    all, any, allfinite, and nonmissing.

    Example: T = table(['A', 'B', 'A'], [1, 0, 5], VariableNames=['Group', 'Value']); groupfilter(T, 'Group', 'all', 'Value')
    """
    parts = _tabular(value)
    data = parts[0]
    groups, entries = _groups(data, groupvars)
    selected = _data_selection(data, groups, datavars)
    mask = np.zeros(data.row_count, dtype=bool)
    predicate = _predicate(method)
    for _, indices in entries:
        keep = np.asarray(predicate(*(data.columns[i][indices, :] for i in selected)))
        if keep.dtype.kind != "b" or keep.size not in (1, len(indices)):
            raise ValueError("A group predicate must return one logical value or one per row")
        mask[indices] = keep.ravel()
    return _like(parts, data.names, data.columns, index=mask)


def _transform(method, values):
    if callable(method):
        return method(values)
    if method in ("zscore", "rescale", "normalize"):
        from .array_transforms_m24 import normalize, rescale
        from .statistical_learning import zscore

        return {"zscore": zscore, "rescale": rescale, "normalize": normalize}[method](values)
    if method in ("meanfill", "medianfill"):
        statistic = _by_column(method.removesuffix("fill"), values)
        return np.where(_missing(values), statistic, values)
    return _by_column(method, values)


def grouptransform(value, groupvars, method, datavars=None, *, ReplaceValues=True):
    """Transform numeric values within groups without changing table row order.

    Scalar reductions are repeated within each group. Optionally append the
    transformed variables. Supports sum, mean, zscore, rescale, and other reducers.

    Example: T = table(['A', 'B', 'A'], [1., 3., 5.], VariableNames=['Group', 'Value']); grouptransform(T, 'Group', 'mean', 'Value')
    """
    parts = _tabular(value)
    data = parts[0]
    groups, entries = _groups(data, groupvars)
    selected = _data_selection(data, groups, datavars)
    out, names = list(data.columns), list(data.names)
    for i in selected:
        values = data.columns[i]
        if values.dtype.kind not in "biufc":
            raise ValueError("Transform variables must contain numeric values")
        output = values.astype(np.result_type(values, float), copy=True)
        for _, indices in entries:
            result = np.asarray(_transform(method, values[indices, :]))
            output[indices, :] = result
        if ReplaceValues:
            out[i] = output
        else:
            names.append(f"{_name(method)}_{data.names[i]}")
            out.append(output)
    return _like(parts, _unique_names(names), out)


def _apply_func(method):
    if callable(method):
        return method
    if method in ("mean", "sum", "min", "max", "median", "std"):
        def aggregate(*args):
            arrays = np.concatenate([np.asarray(argument).ravel() for argument in args])
            return _scalar_stat(method, arrays)
        return aggregate
    return _operation(method)


def rowfun(func, value, *, InputVariables=None, OutputVariableNames=None, GroupingVariables=None,
           SeparateInputs=True, OutputFormat="table"):
    """Apply a callable or named operation to each table row or group.

    Use separable variables or one combined matrix, and request table, cell,
    or uniform-array output. One output variable is supported.

    Example: T = table([1, 2], [10, 20]); rowfun('sum', T, OutputVariableNames=['Total'])
    """
    data, times, time_name = _tabular(value)
    selected = _selector(InputVariables, data.names, data.columns)
    groups, entries = _groups(data, GroupingVariables)
    grouped = GroupingVariables is not None
    if InputVariables is None and grouped:
        selected = [i for i in selected if i not in groups]
    if not selected:
        raise ValueError("Select one or more input variables")
    apply = _apply_func(func)
    values = []
    if grouped:
        batches = ([data.columns[i][indices, :] for i in selected] for _, indices in entries)
    else:
        batches = zip(*(_rows_of(data.columns[i]) for i in selected))
    for args in batches:
        if SeparateInputs:
            values.append(apply(*args))
        else:
            combined = np.concatenate([np.atleast_2d(argument) for argument in args], axis=1)
            values.append(apply(combined))
    result = _from_rows(values)
    if OutputFormat == "cell":
        return CellArray((len(values), 1), values)
    if OutputFormat == "uniform":
        if isinstance(result, CellArray):
            raise ValueError("Function results are not uniform")
        return result
    if OutputFormat != "table":
        raise ValueError("OutputFormat must be table, cell, or uniform")
    label = "Fun" if OutputVariableNames is None else _names(OutputVariableNames, 1, "Output variable name")[0]
    prefix = [*(data.names[i] for i in groups), "GroupCount"] if grouped else []
    indices = _group_columns(data, groups, entries) if grouped else []
    tab = _build_table([*indices, result], len(values), _unique_names([*prefix, label]),
                       data.row_names if not grouped else None)
    return _wrap_timetable(tab, times, time_name) if not grouped and times is not None else tab


def varfun(func, value, *, InputVariables=None, OutputFormat="table", GroupingVariables=None):
    """Apply one operation separately to selected variables, optionally within groups.

    Example: T = table([1, 2], [10, 20]); varfun('mean', T)
    """
    data, times, time_name = _tabular(value)
    groups, entries = _groups(data, GroupingVariables)
    grouped = GroupingVariables is not None
    selected = _selector(InputVariables, data.names, data.columns)
    if grouped and InputVariables is None:
        selected = [i for i in selected if i not in groups]
    if not selected:
        raise ValueError("Select one or more input variables")
    fn = _apply_func(func)
    columns = []
    for i in selected:
        if grouped:
            values = [fn(data.columns[i][indices, :]) for _, indices in entries]
            column = _from_rows(values)
        else:
            column = _column(fn(data.columns[i]))
        columns.append(column)
    names = [f"{_name(func)}_{data.names[i]}" for i in selected]
    if OutputFormat == "cell":
        return CellArray((1, len(columns)), columns)
    if OutputFormat not in ("table", "uniform"):
        raise ValueError("OutputFormat must be table, cell, or uniform")
    if grouped:
        names = [*(data.names[i] for i in groups), "GroupCount", *names]
        columns = [*_group_columns(data, groups, entries), *columns]
    rows = columns[0].shape[0]
    result = _build_table(columns, rows, _unique_names(names),
                          data.row_names if not grouped and rows == data.row_count else None)
    if OutputFormat == "uniform":
        return table2array(result)
    return _wrap_timetable(result, times, time_name) if not grouped and times is not None and rows == len(times) else result


def _summary_data(array, requested, axis):
    array = np.asarray(array)
    default = ["NumMissing", "Min", "Median", "Max", "Mean", "Std"] if array.dtype.kind in "iufc" else ["NumMissing"]
    if array.dtype.kind == "b":
        default = ["Counts"]
    methods = default if isinstance(requested, str) and requested == "default" else _strings(requested, "Statistics")
    if "none" in methods:
        return {}
    if "allstats" in methods:
        methods = [*default, "Sum", "Q1", "Q3", "Var", "Mode", "Range", "NumUnique", "NNZ"]
    fields = {}
    for method in methods:
        use = method.lower()
        key = {"nummissing": "NumMissing", "numunique": "NumUnique", "nnz": "NNZ",
               "q1": "Q1", "q3": "Q3"}.get(use, use.capitalize())
        if axis is None:
            fields[key] = _scalar_stat(use, array.ravel())
            continue
        moved = np.moveaxis(array, axis, -1)
        results = [_scalar_stat(use, moved[index]) for index in np.ndindex(moved.shape[:-1])]
        fields[key] = (np.asarray(results, dtype=object).reshape(moved.shape[:-1]).tolist()
                       if use == "counts" else np.asarray(results).reshape(moved.shape[:-1]))
    return fields


def summary(value, dim=None, *, Statistics="default"):
    """Return descriptive statistics for dense arrays or each table variable.

    Missing values are omitted by the named statistics.

    Example: summary(table([1., 3., 5.], VariableNames=['Observation']))
    """
    from .catalog import _integer

    if isinstance(value, TableArray) or isinstance(value, dict) and value.get("type") == "timetable":
        data, times, name = _tabular(value)
        result = {label: {"Size": list(column.shape), "Type": _type_of(column),
                          **_summary_data(column, Statistics, 0)}
                  for label, column in zip(data.names, data.columns) if hasattr(column, "dtype")}
        if times is not None:
            result[name] = {"Size": [len(times), 1], "Type": _type_of(times), **_summary_data(times, Statistics, None)}
        return result
    array = np.asarray(value)
    axis = None if dim in (None, "all") else _integer(dim, 1, "Dimension") - 1
    if axis is not None and axis >= array.ndim:
        array = array.reshape((*array.shape, *(1 for _ in range(axis + 1 - array.ndim))))
    return _summary_data(array, Statistics, axis)


def pivot(value, *, Rows=None, Columns=None, DataVariable=None, Method=None):
    """Pivot row and column keys into group counts or one variable's summarized values.

    Supply row and/or column variable names and optionally sum, mean, min,
    max, or another named reducer or callable.

    Example: T = table(['A', 'A', 'B'], ['x', 'y', 'x'], [2, 3, 4], VariableNames=['Group', 'Type', 'Value']); pivot(T, Rows='Group', Columns='Type', DataVariable='Value', Method='sum')
    """
    data = _tabular(value)[0]
    if Rows is None and Columns is None:
        raise ValueError("Specify Rows or Columns")
    row_vars, row_entries = _groups(data, Rows, True)
    col_vars, col_entries = _groups(data, Columns, True)
    if DataVariable is None:
        values = None
        method = Method or "count"
        if method not in ("count", "percentage"):
            raise ValueError("A data variable is required for this method")
    else:
        index, = _selector(DataVariable, data.names, data.columns)
        values = data.columns[index]
        if values.shape[1] != 1:
            raise ValueError("Pivot data must be a single-column variable")
        values = values[:, 0]
        method = Method or ("sum" if values.dtype.kind in "biufc" else "count")
    row_names = [data.names[i] for i in row_vars]
    output = _group_columns(data, row_vars, row_entries)[:-1]
    for _, col_rows in col_entries:
        if Columns is None:
            row_names.append(_name(method))
        else:
            row_names.append("_".join(str(_rows_of(data.columns[i])[col_rows[0]]) for i in col_vars))
        column = []
        for _, indices in row_entries:
            included = np.intersect1d(indices, col_rows, assume_unique=True)
            if method in ("count", "percentage"):
                count = len(included)
                column.append(100 * count / max(data.row_count, 1) if method == "percentage" else count)
            elif method == "none":
                if len(included) > 1:
                    raise ValueError("Method='none' requires at most one row per pivot cell")
                column.append(values[included[0]] if included.size else np.nan)
            else:
                column.append(_scalar_stat(method, values[included]))
        output.append(_from_rows(column))
    return _build_table(output, len(row_entries), _unique_names(row_names), None)
