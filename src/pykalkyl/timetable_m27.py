"""Portable timestamped tables, row-time selectors, and resampling."""

import numpy as np

from .calendar_dates_m27 import dateshift
from .calendar_duration_m27 import _add_calendar, _calendar_parts, calmonths, iscalendarduration
from .calendar_m25 import datetime, seconds
from .calendar_types_m25 import DATETIME, DURATION, require_temporal, temporal_array
from .container_types_m26 import TableArray
from .tables_m26 import _build_table, array2table, table
from .table_groups_m27 import _by_column
from .table_reshape_m27 import _take_missing, _unique_names
from .table_support_m27 import _from_rows, _selector, _tabular, _wrap_timetable


def istimetable(value):
    """Test whether a value has timetable storage.

    Example: istimetable(timetable(seconds([0, 1]), [2, 3]))
    """
    return isinstance(value, dict) and value.get("type") == "timetable"


def _stamp(value):
    arr = temporal_array(value)
    if arr is not None:
        return arr
    if isinstance(value, str):
        return np.asarray(datetime(value))
    raise ValueError("Use datetime or duration row times")


def _step(steps, rate):
    if steps is not None and rate is not None:
        raise ValueError("Specify TimeStep or SampleRate, not both")
    if rate is not None:
        if np.ndim(rate) or not np.isfinite(rate) or rate <= 0:
            raise ValueError("SampleRate must be a positive scalar")
        steps = seconds(1 / rate)
    if iscalendarduration(steps):
        m, d, t = _calendar_parts(steps)
        if m.size != 1 or d.size != 1 or np.any(np.isnan(m)) or np.any(np.isnan(d)) or np.isnat(t).any():
            raise ValueError("Calendar TimeStep must have one finite value")
        if np.any(m < 0) or np.any(d < 0) or np.any(t < np.timedelta64(0, "us")) or (
                not np.any(m) and not np.any(d) and not np.any(t)):
            raise ValueError("Calendar TimeStep must be positive")
        return steps
    if steps is None:
        return None
    step = require_temporal(steps, DURATION)
    if step.size != 1 or np.isnat(step).any() or not np.all(step > np.timedelta64(0, "us")):
        raise ValueError("TimeStep must be one positive finite duration")
    return step.reshape(())[()]


def _generated(rows, start, step):
    start = _stamp(start) if start is not None else np.asarray(seconds(0))
    if start.size != 1 or np.isnat(start).any():
        raise ValueError("StartTime must be a single finite timestamp")
    start = start.reshape(())[()]
    multiplier = np.arange(rows)
    if iscalendarduration(step):
        from .calendar_duration_m27 import _calendar_value

        if start.dtype.kind != "M":
            raise ValueError("Calendar steps require a datetime StartTime")
        months, days, duration = _calendar_parts(step)
        values = _calendar_value(months.item() * multiplier, days.item() * multiplier,
                                 duration.reshape(())[()] * multiplier)
        return _add_calendar(start, values)
    return start + multiplier * step


def _time_config(rows, row_times, rate, steps, start):
    step = _step(steps, rate)
    if row_times is not None:
        if step is not None or start is not None:
            raise ValueError("Explicit row times cannot be combined with time generation")
        return _stamp(row_times)
    if step is None:
        if rows == 0 and start is None:
            return np.array([], dtype=DURATION)
        raise ValueError("Supply row times or a sample interval")
    return _generated(rows, start, step)


def timetable(*variables, RowTimes=None, VariableNames=None, SampleRate=None, TimeStep=None, StartTime=None,
              Size=None, VariableTypes=None):
    """Create a table with datetime or duration row times.

    The first positional argument can be the row times, or use RowTimes.
    SampleRate and TimeStep generate regular times from StartTime.

    Example: timetable(seconds([0, 2, 5]), [10, 20, 30], VariableNames=['Reading'])
    """
    if RowTimes is None and variables and TimeStep is None and SampleRate is None:
        RowTimes, variables = variables[0], variables[1:]
    data = table(*variables, VariableNames=VariableNames, Size=Size, VariableTypes=VariableTypes)
    if not data.names and RowTimes is not None and Size is None:
        data = _build_table([], _stamp(RowTimes).size, None, None)
    return _wrap_timetable(data, _time_config(data.row_count, RowTimes, SampleRate, TimeStep, StartTime))


def array2timetable(value, *, RowTimes=None, SampleRate=None, TimeStep=None, StartTime=None, VariableNames=None):
    """Create a timetable from a homogeneous array and explicit or regular row times.

    Example: array2timetable([[1, 2], [3, 4]], SampleRate=2, VariableNames=['X', 'Y'])
    """
    data = array2table(value, VariableNames=VariableNames)
    return _wrap_timetable(data, _time_config(data.row_count, RowTimes, SampleRate, TimeStep, StartTime))


def table2timetable(value, *, RowTimesVariable=None, RowTimesValues=None, SampleRate=None, TimeStep=None,
                    StartTime=None):
    """Use a table's temporal variable or supplied times as timetable row times.

    Without a selector, use the first datetime or duration variable.

    Example: T = table(datetime(['2024-02-01', '2024-02-02']), [1, 2], VariableNames=['Date', 'Value']); table2timetable(T)
    """
    if not isinstance(value, TableArray):
        raise TypeError("Table is required")
    time_name, row_times = "Time", RowTimesValues
    explicit = any(item is not None for item in (RowTimesValues, SampleRate, TimeStep, StartTime))
    if RowTimesVariable is not None and explicit:
        raise ValueError("Choose a row-time variable or specify new times")
    if RowTimesVariable is not None or not explicit:
        if RowTimesVariable is None:
            selected = [i for i, column in enumerate(value.columns) if temporal_array(column) is not None][:1]
        else:
            selected = _selector(RowTimesVariable, value.names, value.columns)
        if len(selected) != 1:
            raise ValueError("Select exactly one temporal variable")
        at = selected[0]
        time_name, row_times = value.names[at], value.columns[at]
        value = TableArray(value.names[:at] + value.names[at+1:],
                            value.columns[:at] + value.columns[at+1:], value.row_count, value.row_names)
    return _wrap_timetable(value, _time_config(value.row_count, row_times, SampleRate, TimeStep, StartTime),
                           time_name)


def timetable2table(value, *, ConvertRowTimes=True):
    """Convert a timetable to a table, optionally retaining row times in the first variable.

    Example: timetable2table(timetable(seconds([0, 1]), [5, 8]))
    """
    data, times, name = _tabular(value)
    if times is None:
        raise TypeError("Timetable is required")
    return (_build_table((times[:, None], *data.columns), data.row_count, (name, *data.names), data.row_names)
            if ConvertRowTimes else data)


def _time_scalar(value):
    stamp = _stamp(value)
    if stamp.size != 1 or np.isnat(stamp).any():
        raise ValueError("Time bounds must be finite scalars")
    return stamp.reshape(())[()]


def timerange(startTime, endTime, intervalType="openright"):
    """Create a portable time-range selector with explicit endpoint inclusion.

    Interval types are openright, openleft, open, and closed.

    Example: timerange(datetime('2024-01-01'), datetime('2024-02-01'), 'openright')
    """
    start, end = _time_scalar(startTime), _time_scalar(endTime)
    if start.dtype.kind != end.dtype.kind or start > end:
        raise ValueError("Time bounds must use the same type and be ordered")
    intervalType = {"closedleft": "openright", "closedright": "openleft"}.get(intervalType, intervalType)
    if intervalType not in ("openright", "openleft", "open", "closed"):
        raise ValueError("Unsupported time-range interval type")
    return {"type": "timerange", "start": start, "end": end, "interval": intervalType}


def withtol(rowTimes, tol):
    """Create a portable selector that matches row times within a fixed tolerance.

    Example: withtol(seconds([1, 2]), seconds(0.1))
    """
    times = _stamp(rowTimes)
    if times.ndim > 2 or times.ndim == 2 and 1 not in times.shape or np.isnat(times).any():
        raise ValueError("Reference times must be a finite vector")
    tolerance = require_temporal(tol, DURATION)
    if tolerance.size != 1 or np.isnat(tolerance).any() or np.any(tolerance < np.timedelta64(0, "us")):
        raise ValueError("Tolerance must be a single nonnegative duration")
    return {"type": "withtol", "times": times.ravel(), "tolerance": tolerance.reshape(())[()]}


def _time_mask(times, selector):
    if times is None:
        raise TypeError("A time selector requires a timetable")
    if selector.get("type") == "timerange":
        model = timerange(selector["start"], selector["end"], selector["interval"])
        low, high = model["start"], model["end"]
        if times.dtype.kind != low.dtype.kind:
            raise ValueError("Selector and row times must use the same type")
        left = times >= low if model["interval"] in ("openright", "closed") else times > low
        right = times <= high if model["interval"] in ("openleft", "closed") else times < high
        return left & right
    model = withtol(selector["times"], selector["tolerance"])
    values = model["times"]
    if times.dtype.kind != values.dtype.kind:
        raise ValueError("Selector and row times must use the same type")
    mask = np.zeros(len(times), dtype=bool)
    for target in values:
        mask |= np.abs(times - target) <= model["tolerance"]
    return mask


_INTERVALS = {
    "secondly": ("second", 1), "minutely": ("minute", 60), "hourly": ("hour", 3600),
    "daily": ("day", 86400), "weekly": ("week", 604800),
    "monthly": ("month", None), "quarterly": ("quarter", None), "yearly": ("year", None),
}


def _regular_grid(times, key, sample_rate, time_step, start_time):
    if key == "regular":
        step = _step(time_step, sample_rate)
        if step is None:
            raise ValueError("Regular resampling requires TimeStep or SampleRate")
        if not len(times):
            return times.copy()
        start = times[0] if start_time is None else _time_scalar(start_time)
    else:
        if key not in _INTERVALS:
            raise ValueError(f"Unsupported time basis {key!r}")
        if not len(times):
            return times.copy()
        unit, span = _INTERVALS[key]
        if span is None:
            if times.dtype.kind != "M":
                raise ValueError("Monthly, quarterly and yearly grids require datetime row times")
            start = dateshift(times[0], "start", unit)
            step = calmonths({"month": 1, "quarter": 3, "year": 12}[unit])
        else:
            step = seconds(span)
            start = (dateshift(times[0], "start", unit) if times.dtype.kind == "M" else
                     (times[0] // step) * step)
    if start.dtype.kind != times.dtype.kind:
        raise ValueError("StartTime must match the row-time type")
    if start > times[-1]:
        return times[:0]
    if not iscalendarduration(step):
        count = int((times[-1] - start) // step) + 1
        return _generated(count, start, step)
    months, days, elapsed = _calendar_parts(step)
    reference = times[-1] - start
    seconds_per_step = float(months) * 28 * 86400 + float(days) * 86400 + float(elapsed / np.timedelta64(1, "s"))
    count = int(float(reference / np.timedelta64(1, "s")) / seconds_per_step) + 2
    generated = _generated(count, start, step)
    return generated[generated <= times[-1]]


def _nearest_indices(times, target, method):
    at = np.searchsorted(times, target, side="left")
    in_range = at < len(times)
    if not len(times):
        return np.full(len(target), -1)
    after = np.minimum(at, len(times) - 1)
    previous = np.maximum(at - 1, 0)
    exact = in_range & (times[after] == target)
    if method == "next":
        return np.where(in_range, at, -1)
    if method == "previous":
        return np.where(exact, after, at - 1)
    if method == "nearest":
        return np.where(np.abs(times[after] - target) < np.abs(times[previous] - target), after, previous)
    return np.where(exact, after, -1)


_AGGREGATE = {"mean", "sum", "count", "min", "max", "median", "std", "var", "firstvalue", "lastvalue"}


def _linear(column, times, target, end_values):
    if not isinstance(column, np.ndarray) or column.dtype.kind not in "iufc":
        raise ValueError("Linear resampling requires numeric variables")
    if not len(times):
        return np.full((len(target), column.shape[1]), np.nan)
    unique, sample = np.unique(times, return_index=True)
    original = (unique - unique[0]).astype(np.int64)
    new = (target - unique[0]).astype(np.int64)
    if end_values == "extrap":
        fill = np.nan
    else:
        fill = end_values
    result = np.column_stack([np.interp(new, original, column[sample, i], left=fill, right=fill)
                              for i in range(column.shape[1])])
    if end_values == "extrap" and len(original) > 1:
        for i, j, mask in ((0, 1, new < original[0]), (-1, -2, new > original[-1])):
            slope = (column[sample[j]] - column[sample[i]]) / (float(original[j]) - original[i])
            result[mask] = column[sample[i]] + (new[mask, None] - original[i]) * slope
    return result


def _resample_values(column, times, target, method, fill_value, end_values):
    if isinstance(method, str) and method == "linear":
        return _linear(column, times, target, end_values)
    if callable(method) or method in _AGGREGATE:
        start = np.searchsorted(times, target)
        end = np.r_[start[1:], len(times)] if len(start) else start
        results = []
        for low, high in zip(start, end):
            part = column[low:high, :]
            if callable(method):
                result = method(part)
            elif method == "count":
                result = np.full(column.shape[1], len(part))
            elif method in ("firstvalue", "lastvalue"):
                index = 0 if method == "firstvalue" else -1
                result = (part[index, :] if len(part) else _take_missing(column, np.array([-1]))[0, :])
            else:
                result = _by_column(method, part)
            results.append(result)
        return _from_rows(results) if results else column[:0, :]
    if method not in ("fillwithmissing", "fillwithconstant", "previous", "next", "nearest"):
        raise ValueError(f"Unsupported resampling method {method!r}")
    indices = _nearest_indices(times, target, method)
    result = _take_missing(column, indices)
    if method == "fillwithconstant":
        result[indices < 0, :] = fill_value
    elif method in ("previous", "next", "nearest") and len(times):
        below = target < times[0]
        above = target > times[-1]
        if end_values == "extrap":
            result[below] = column[0]
            result[above] = column[-1]
        else:
            result[below | above, :] = end_values
    return result


def retime(value, newTimes, method="fillwithmissing", *, SampleRate=None, TimeStep=None, StartTime=None, Constant=0,
           EndValues="extrap"):
    """Resample an irregular timetable at chosen timestamps or on a regular grid.

    Supports nearest, previous, next, linear, missing or constant filling,
    and aggregation over consecutive time bins.

    Example: TT = timetable(seconds([0, 2, 4]), [5., 9., 13.]); retime(TT, seconds([0, 1, 2]), 'linear')
    """
    data, times, label = _tabular(value)
    if times is None or np.isnat(times).any():
        raise ValueError("Retime needs a timetable with finite row times")
    order = np.argsort(times, kind="stable")
    times = times[order]
    if isinstance(newTimes, str):
        target = _regular_grid(times, newTimes, SampleRate, TimeStep, StartTime)
    else:
        if any(item is not None for item in (SampleRate, TimeStep, StartTime)):
            raise ValueError("Explicit row times cannot be combined with grid options")
        target = require_temporal(newTimes, DATETIME if times.dtype.kind == "M" else DURATION).ravel()
    if np.isnat(target).any() or np.any(target[1:] <= target[:-1]):
        raise ValueError("New row times must be finite, unique, and increasing")
    if isinstance(EndValues, str) and EndValues != "extrap" or np.ndim(EndValues):
        raise ValueError("EndValues must be extrap or a numeric scalar")
    columns = [_resample_values(column[order, :], times, target, method, Constant, EndValues)
               for column in data.columns]
    return _wrap_timetable(_build_table(columns, len(target), data.names, None), target, label)


def synchronize(first, second, *rest, newTimeBasis="union", method="fillwithmissing", **options):
    """Align two or more timetables to a union, intersection, first, last, or explicit time vector.

    Filled or interpolated variables from the inputs appear side by side.

    Example: A = timetable(seconds([0, 2]), [1., 2.], VariableNames=['A']); B = timetable(seconds([1, 2]), [3., 4.], VariableNames=['B']); synchronize(A, B)
    """
    arguments = [first, second]
    while rest and istimetable(rest[0]):
        arguments.append(rest[0])
        rest = rest[1:]
    if len(rest) > 2:
        raise TypeError("Supply at most one time basis and one method")
    if rest:
        newTimeBasis = rest[0]
    if len(rest) == 2:
        method = rest[1]
    parts = [_tabular(value) for value in arguments]
    time_sets = [part[1] for part in parts]
    if any(item is None for item in time_sets) or len({times.dtype.kind for times in time_sets}) != 1:
        raise ValueError("Supply timetables with the same row-time type")
    all_times = np.concatenate(time_sets)
    if isinstance(newTimeBasis, str):
        if newTimeBasis == "union":
            basis = np.unique(all_times)
        elif newTimeBasis == "intersection":
            basis = time_sets[0]
            for times in time_sets[1:]:
                basis = np.intersect1d(basis, times)
        elif newTimeBasis in ("first", "last"):
            basis = np.unique(time_sets[0 if newTimeBasis == "first" else -1])
        else:
            basis = _regular_grid(np.sort(all_times), newTimeBasis, options.pop("SampleRate", None),
                                  options.pop("TimeStep", None), options.pop("StartTime", None))
    else:
        basis = newTimeBasis
    models = [retime(value, basis, method, **options) for value in arguments]
    result = [_tabular(model) for model in models]
    names = _unique_names([name for data, _, _ in result for name in data.names])
    columns = [column for data, _, _ in result for column in data.columns]
    times, label = result[0][1:]
    return _wrap_timetable(_build_table(columns, len(times), names, None), times,
                           label if label not in names else _unique_names([*names, label])[-1])
