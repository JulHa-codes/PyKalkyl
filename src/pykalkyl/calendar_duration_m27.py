"""Gregorian calendar durations and timezone-free calendar arithmetic."""

import numpy as np

from .calendar_types_m25 import DATETIME, DURATION, US_DAY, elapsed_ticks, numeric, require_temporal, temporal_array
from .catalog import _integer
from .structures_m26 import _strings


class CalendarDuration(dict):
    """Store variable-length months and days separately from fixed elapsed time."""

    __array_priority__ = 10000

    def __add__(self, other):
        if iscalendarduration(other):
            return _calendar_value(*(a + b for a, b in zip(_calendar_parts(self), _calendar_parts(other))))
        temporal = temporal_array(other)
        if temporal is None:
            return NotImplemented
        if temporal.dtype.kind == "M":
            return _add_calendar(temporal, self)
        months, days, time = _calendar_parts(self)
        return _calendar_value(months, days, time + temporal)

    __radd__ = __add__

    def __neg__(self):
        return _calendar_value(*(-component for component in _calendar_parts(self)))

    def __sub__(self, other):
        if iscalendarduration(other):
            return self + -calendarDuration(other)
        temporal = temporal_array(other)
        if temporal is None or temporal.dtype.kind != "m":
            return NotImplemented
        return self + -temporal

    def __rsub__(self, other):
        temporal = temporal_array(other)
        if temporal is None or temporal.dtype.kind != "M":
            return NotImplemented
        return _add_calendar(temporal, -self)


def _calendar_value(months, days, time):
    months, days, time = np.broadcast_arrays(numeric(months), numeric(days), require_temporal(time, DURATION))
    for component in (months, days):
        if np.any(np.isinf(component)) or np.any(np.abs(component) >= 1 << 53):
            raise ValueError("Calendar duration components are out of range")
        if np.any(~np.isnan(component) & (component != np.trunc(component))):
            raise ValueError("Only whole calendar months and days are supported")
    return CalendarDuration(type="calendarDuration", months=months[()], days=days[()], time=time[()])


def _calendar_parts(value):
    if not iscalendarduration(value) or value.keys() != {"type", "months", "days", "time"}:
        raise TypeError("CalendarDuration is required")
    checked = _calendar_value(value["months"], value["days"], value["time"])
    return tuple(np.asarray(checked[name]) for name in ("months", "days", "time"))


def iscalendarduration(value):
    """Test whether a value is a calendar duration.

    Example: iscalendarduration(caldays(3))
    """
    return isinstance(value, dict) and value.get("type") == "calendarDuration"


def calendarDuration(*parts, Format=None, ArithmeticMethod=None):
    """Compose whole years, months, days, and an optional fixed duration or H/M/S.

    Accepts a calendar duration, an N-by-3 or N-by-6 component matrix,
    or separate components. Calendar arithmetic uses Gregorian month clipping.

    Example: calendarDuration(1, 2, 3, 4, 5, 6)
    """
    del Format
    if ArithmeticMethod not in (None, "default"):
        raise ValueError("Only the default Gregorian calendar arithmetic is supported")
    if len(parts) == 1:
        if iscalendarduration(parts[0]):
            return _calendar_value(*_calendar_parts(parts[0]))
        matrix = numeric(parts[0])
        if matrix.ndim not in (1, 2) or matrix.shape[-1] not in (3, 6):
            raise ValueError("The component matrix must have 3 or 6 columns")
        parts = tuple(matrix[..., i] for i in range(matrix.shape[-1]))
    if len(parts) not in (3, 4, 6):
        raise ValueError("Supply year, month, day and optionally duration or hour, minute, second")
    years, months, days = (numeric(part) for part in parts[:3])
    if np.any(~np.isnan(years) & (years != np.trunc(years))):
        raise ValueError("Calendar years must be integral")
    if len(parts) == 6:
        hour, minute, second = (numeric(part) for part in parts[3:])
        time = elapsed_ticks(hour * 3600.0 + minute * 60.0 + second).astype(DURATION)
    else:
        time = parts[3] if len(parts) == 4 else np.timedelta64(0, "us")
    return _calendar_value(years * 12.0 + months, days, time)


def _calendar_unit(value, field, multiplier):
    if iscalendarduration(value):
        component = _calendar_parts(value)[field]
        return np.trunc(component.astype(float) / multiplier)[()]
    array = numeric(value).astype(float)
    if np.any(~np.isnan(array) & (array != np.trunc(array))):
        raise ValueError("Calendar unit counts must be integers")
    array *= multiplier
    zero = np.timedelta64(0, "us")
    return _calendar_value(array, 0, zero) if field == 0 else _calendar_value(0, array, zero)


def caldays(value):
    """Construct whole calendar days or extract the whole-day component.

    Example: caldays([1, 2, 3])
    """
    return _calendar_unit(value, 1, 1)


def calmonths(value, *, ArithmeticMethod=None):
    """Construct whole calendar months or extract the whole-month component.

    Example: calmonths(calendarDuration(1, 3, 5))
    """
    if ArithmeticMethod not in (None, "default"):
        raise ValueError("Only the default Gregorian calendar arithmetic is supported")
    return _calendar_unit(value, 0, 1)


def calquarters(value, *, ArithmeticMethod=None):
    """Construct whole calendar quarters or read whole quarters from months.

    Example: calquarters(2)
    """
    if ArithmeticMethod not in (None, "default"):
        raise ValueError("Only the default Gregorian calendar arithmetic is supported")
    return _calendar_unit(value, 0, 3)


def calweeks(value):
    """Construct whole calendar weeks or read whole weeks from days.

    Example: calweeks(caldays(17))
    """
    return _calendar_unit(value, 1, 7)


def calyears(value):
    """Construct whole calendar years or read whole years from months.

    Example: calyears(calmonths(25))
    """
    return _calendar_unit(value, 0, 12)


def _add_calendar(dates, value):
    dates = require_temporal(dates, DATETIME)
    months, days, time = _calendar_parts(value)
    dates, months, days, time = np.broadcast_arrays(dates, months, days, time)
    missing = np.isnat(dates) | np.isnan(months) | np.isnan(days) | np.isnat(time)
    safe = np.where(missing, np.datetime64("1970-01-01", "us"), dates)
    calendarmonth = safe.astype("datetime64[M]")
    day = safe.astype("datetime64[D]")
    day_index = (day - calendarmonth.astype("datetime64[D]")).astype(np.int64)
    shifted = calendarmonth + np.where(missing, 0, months).astype("timedelta64[M]")
    first = shifted.astype("datetime64[D]")
    end = (shifted + np.timedelta64(1, "M")).astype("datetime64[D]")
    count = (end - first).astype(np.int64)
    new_day = first + np.minimum(day_index, count - 1).astype("timedelta64[D]") + np.where(
        missing, 0, days).astype("timedelta64[D]")
    if np.any(np.abs(new_day.astype(np.int64)) > 106_751_990):
        raise ValueError("Shifted date is outside the finite microsecond range")
    result = new_day.astype(DATETIME) + (safe - day.astype(DATETIME)) + time
    return np.where(missing, np.datetime64("NaT", "us"), result)[()]


def _calendar_between(first, second, components):
    earlier = second >= first
    months = np.zeros(first.shape, dtype=np.int64)
    anchor = first
    unit = next((factor for name, factor in (("months", 1), ("quarters", 3), ("years", 12))
                 if name in components), None)
    if unit is not None:
        distance = (second.astype("datetime64[M]") - first.astype("datetime64[M]")).astype(np.int64)
        months = np.trunc(distance / unit).astype(np.int64) * unit
        anchor = _add_calendar(first, calmonths(months))
        early = (earlier & (anchor > second)) | (~earlier & (anchor < second))
        months -= np.where(early, np.where(earlier, unit, -unit), 0)
        anchor = _add_calendar(first, calmonths(months))
    remainder = second - anchor
    day_unit = 1 if "days" in components else 7 if "weeks" in components else None
    days = np.zeros(first.shape, dtype=np.int64)
    if day_unit is not None:
        days = np.trunc(remainder.astype(np.int64) / (US_DAY * day_unit)).astype(np.int64) * day_unit
        remainder -= days.astype("timedelta64[D]")
    if "time" not in components:
        remainder = np.zeros(first.shape, dtype=DURATION)
    return months, days, remainder


def caldiff(value, components=None, dim=None, *, ArithmeticMethod=None):
    """Differences of neighboring dates as variable calendar components.

    Example: caldiff(datetime(['2024-01-15', '2024-03-21', '2024-04-01']))
    """
    if ArithmeticMethod not in (None, "default"):
        raise ValueError("Only the default Gregorian calendar arithmetic is supported")
    stamps = require_temporal(value, DATETIME)
    if stamps.ndim == 0:
        stamps = stamps.reshape(1)
    components = ("years", "months", "days", "time") if components is None else _strings(components, "Components")
    if not components or set(components) - {"years", "quarters", "months", "weeks", "days", "time"}:
        raise ValueError("Unsupported calendar components")
    axis = (next((i for i, size in enumerate(stamps.shape) if size != 1), 0) if dim is None else
            _integer(dim, 1, "Dimension") - 1)
    if axis >= stamps.ndim:
        shape = (*stamps.shape, *(1 for _ in range(axis - stamps.ndim)), 0)
        return _calendar_value(np.empty(shape), np.empty(shape), np.empty(shape, dtype=DURATION))
    one = np.take(stamps, range(max(stamps.shape[axis] - 1, 0)), axis=axis)
    two = np.take(stamps, range(1, stamps.shape[axis]), axis=axis)
    missing = np.isnat(one) | np.isnat(two)
    filler = np.datetime64("1970-01-01", "us")
    months, days, time = _calendar_between(np.where(missing, filler, one), np.where(missing, filler, two), components)
    return _calendar_value(np.where(missing, np.nan, months), np.where(missing, np.nan, days),
                           np.where(missing, np.timedelta64("NaT", "us"), time))
