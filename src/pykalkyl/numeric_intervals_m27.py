"""Numeric and calendar intervals and timetable range queries."""

import numpy as np

from .container_types_m26 import TableArray
from .numeric_sets_m27 import _broadcast
from .statistical_learning import _outputs


_CLOSED_LOWER = {"closed", "openright", "closedleft"}
_CLOSED_UPPER = {"closed", "openleft", "closedright"}
_INTERVALS = _CLOSED_LOWER | _CLOSED_UPPER | {"open"}


def _convert_bounds(values, lower, upper):
    data = np.asarray(values)
    if data.dtype.kind == "M":
        from .calendar_m25 import datetime
        lower, upper = datetime(lower), datetime(upper)
    else:
        lower, upper = np.asarray(lower), np.asarray(upper)
    kinds = {data.dtype.kind, lower.dtype.kind, upper.dtype.kind}
    if not any(kinds.issubset(set(group)) for group in ("buif", "Mm", "US")) or kinds == {"M", "m"}:
        raise ValueError("Intervals require compatible real numeric, text, datetime or duration inputs")
    low, high = _broadcast(lower, upper)
    if np.any(low > high):
        raise ValueError("Lower bounds must not exceed upper bounds")
    return data, lower, upper


def _within(a, lower, upper, intervalType):
    if intervalType not in _INTERVALS:
        raise ValueError("Choose closed, open, closedleft, closedright, openleft, or openright")
    values, lo, hi = _convert_bounds(a, lower, upper)
    xlo, lo = _broadcast(values, lo)
    xhi, hi = _broadcast(values, hi)
    after = xlo >= lo if intervalType in _CLOSED_LOWER else xlo > lo
    before = xhi <= hi if intervalType in _CLOSED_UPPER else xhi < hi
    after, before = _broadcast(after, before)
    return (after & before)[()]


def _is_table(value):
    return isinstance(value, TableArray) or isinstance(value, dict) and value.get("type") == "timetable"


def isbetween(a, lower, upper, intervalType="closed", *, DataVariables=None, OutputFormat="logical"):
    """Test numeric, text, or temporal data and table variables against interval bounds.

    Example: isbetween([1, 2, 3, 4], 1, 4, "closedleft")
    """
    if not _is_table(a):
        if DataVariables is not None or OutputFormat != "logical":
            raise ValueError("Table options require a table or timetable input")
        return _within(a, lower, upper, intervalType)
    from .table_support_m27 import _like, _selector, _tabular

    if OutputFormat not in ("logical", "tabular"):
        raise ValueError("Choose a logical or tabular result")
    parts = _tabular(a)
    tbl = parts[0]
    selected = set(_selector(DataVariables, tbl.names, tbl.columns, label="DataVariables"))
    bounds = []
    for bound in (lower, upper):
        if _is_table(bound):
            bound = _tabular(bound)[0]
            if bound.row_count not in (1, tbl.row_count):
                raise ValueError("Tabular bounds must have one row or match the data height")
        elif np.asarray(bound).ndim != 0:
            raise ValueError("A nontabular bound must be a scalar")
        bounds.append(bound)
    names, columns = [], []
    for i, (name, column) in enumerate(zip(tbl.names, tbl.columns)):
        if i not in selected:
            if OutputFormat == "logical":
                columns.append(np.zeros(column.shape, dtype=bool))
            continue
        if any(isinstance(bound, TableArray) and name not in bound.names for bound in bounds):
            raise ValueError("Each selected variable must be present in both tabular bounds")
        lo, hi = (bound[name] if isinstance(bound, TableArray) else bound for bound in bounds)
        result = _within(column, lo, hi, intervalType)
        if result.shape != column.shape:
            raise ValueError("Bounds must match the dimensions of each selected variable")
        names.append(name)
        columns.append(result)
    if OutputFormat == "tabular":
        return _like(parts, names, columns)
    return np.column_stack(columns) if columns else np.empty((tbl.row_count, 0), dtype=bool)


def allbetween(a, lower, upper, intervalType="closed", *, DataVariables=None):
    """Determine whether every selected data element satisfies the bounds.

    Example: allbetween([1, 2, 3], 1, 3)
    """
    if _is_table(a):
        from .table_support_m27 import _tabular

        masks = isbetween(a, lower, upper, intervalType, DataVariables=DataVariables, OutputFormat="tabular")
        return all(bool(np.all(column)) for column in _tabular(masks)[0].columns)
    return bool(np.all(isbetween(a, lower, upper, intervalType, DataVariables=DataVariables)))


def between(t1, t2, components=None, *, ArithmeticMethod="default"):
    """Return calendar months, days and residual time between datetime arrays.

    Supports unzoned datetimes and calendar components Years, Quarters,
    Months, Weeks, Days and Time. Calendar values can be applied to later dates.

    Example: between(datetime("2024-01-31"), datetime("2024-03-03"), ["Months", "Days"])
    """
    from .calendar_duration_m27 import _calendar_between, _calendar_value
    from .calendar_m25 import datetime

    if ArithmeticMethod != "default":
        raise ValueError("Only the default calendar arithmetic method is available")
    keys = (["years", "months", "days", "time"] if components is None else
            [str(v).casefold() for v in np.atleast_1d(components).ravel()])
    allowed = {"years", "quarters", "months", "weeks", "days", "time"}
    if not keys or set(keys) - allowed:
        raise ValueError("Choose calendar components years, quarters, months, weeks, days or time")
    start, end = _broadcast(datetime(t1), datetime(t2))
    invalid = np.isnat(start) | np.isnat(end)
    filler = np.datetime64("1970-01-01", "us")
    months, days, time = _calendar_between(np.where(invalid, filler, start), np.where(invalid, filler, end), keys)
    return _calendar_value(np.where(invalid, np.nan, months), np.where(invalid, np.nan, days),
                           np.where(invalid, np.timedelta64("NaT", "us"), time))


def _row_times(tt):
    from .table_support_m27 import _tabular

    _, times, _ = _tabular(tt)
    if times is None:
        raise ValueError("Timetable with row times is required")
    return np.asarray(times).ravel()


def _range_query(tt, query, operation, nargout):
    from .calendar_m25 import datetime

    coords = _row_times(tt)
    if isinstance(query, dict) and query.get("type") == "timetable":
        times = _row_times(query)
        if times.dtype.kind != coords.dtype.kind:
            raise ValueError("Both timetables must use the same row time class")
        times = times[~np.isnat(times)]
        if not times.size:
            return _outputs(nargout, False, np.zeros((coords.size, 1), dtype=bool))
        lo, hi, kind = times.min(), times.max(), "closed"
    elif isinstance(query, dict) and query.get("type") == "timerange":
        if not {"start", "end", "interval"}.issubset(query):
            raise ValueError("Invalid time range structure")
        lo, hi = query["start"], query["end"]
        kind = query["interval"]
    else:
        lo = hi = query
        kind = "closed"
    if coords.dtype.kind == "M":
        # Preserve NumPy extremes as generated by the timerange constructor.
        lo = datetime(lo) if not isinstance(lo, np.datetime64) else lo
        hi = datetime(hi) if not isinstance(hi, np.datetime64) else hi
    lo, hi = np.asarray(lo), np.asarray(hi)
    if lo.size != 1 or hi.size != 1:
        raise ValueError("Range endpoints must be scalars")
    lo, hi = lo.ravel()[0], hi.ravel()[0]
    entered = np.asarray(isbetween(coords, lo, hi, kind))
    valid = coords[~np.isnat(coords)]
    verdict = False
    if valid.size:
        first, last = valid.min(), valid.max()
        if operation == "within":
            verdict = bool(np.all(entered))
        elif operation == "contains":
            verdict = bool(first <= lo and last >= hi)
        elif lo == hi and kind != "closed":
            verdict = False
        else:
            before_end = first <= hi if kind in _CLOSED_UPPER else first < hi
            after_start = last >= lo if kind in _CLOSED_LOWER else last > lo
            verdict = bool(before_end and after_start)
    return _outputs(nargout, verdict, entered[:, None])


def withinrange(tt, rangeOfTimes, *, nargout=1):
    """Check if all timetable row times lie in a selector, timetable range or single time.

    Example: withinrange(timetable(datetime(["2024-01-01", "2024-01-02"]), [[1], [2]]), timerange(datetime("2024-01-01"), datetime("2024-01-03")), nargout=2)
    """
    return _range_query(tt, rangeOfTimes, "within", nargout)


def containsrange(tt, rangeOfTimes, *, nargout=1):
    """Check if a timetable's minimum and maximum times contain the specified range.

    Example: containsrange(timetable(datetime(["2024-01-01", "2024-01-03"]), [[1], [2]]), datetime("2024-01-02"))
    """
    return _range_query(tt, rangeOfTimes, "contains", nargout)


def overlapsrange(tt, rangeOfTimes, *, nargout=1):
    """Check whether the timetable's time bounds intersect the requested time interval.

    Example: overlapsrange(timetable(datetime(["2024-01-01", "2024-01-03"]), [[1], [2]]), timerange(datetime("2024-01-02"), datetime("2024-01-04")), nargout=2)
    """
    return _range_query(tt, rangeOfTimes, "overlap", nargout)
