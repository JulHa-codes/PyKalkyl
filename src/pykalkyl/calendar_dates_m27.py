"""Gregorian shifting, serial date conversion, and IANA timezone queries."""

from datetime import datetime as _PythonDate, timedelta as _PythonDelta, timezone
from pathlib import Path
from zoneinfo import TZPATH, ZoneInfo, ZoneInfoNotFoundError, available_timezones

import numpy as np

from .calendar_m25 import _date_input, _dayofweek, _duration_units, _output, datenum, datetime
from .calendar_types_m25 import (
    DATETIME, DURATION, US_DAY, US_HOUR, convert_dates, datetime_from_components, numeric, require_temporal,
)
from .catalog import _integer
from .tables_m26 import table


_MONTH_UNITS = {"year": 12, "quarter": 3, "month": 1}
_UNITS = {"week": "D", "day": "D", "hour": "h", "minute": "m", "second": "s"}
_WEEK = ("sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday")


def _date_boundary(t, unit, offset, mode):
    if unit in _MONTH_UNITS:
        span = _MONTH_UNITS[unit]
        months = t.astype("datetime64[M]").astype(np.int64)
        first = (months - months % span + offset * span + (span if mode == "end" else 0))
        if np.any(np.abs(first) > 3_000_000):
            raise ValueError("Shifted date is outside the supported range")
        result = first.astype("datetime64[M]").astype("datetime64[D]")
        if mode == "end":
            result -= np.timedelta64(1, "D")
        return result.astype(DATETIME)
    if unit not in _UNITS:
        raise ValueError("Unsupported date unit")
    spec = _UNITS[unit]
    first = t.astype(f"datetime64[{spec}]")
    if unit == "week":
        first -= (_dayofweek(t) - 1).astype("timedelta64[D]")
        return (first + (7 * offset + (6 if mode == "end" else 0)).astype("timedelta64[D]")).astype(DATETIME)
    boundary = first + (offset + int(mode == "end")).astype(f"timedelta64[{spec}]")
    return boundary.astype(DATETIME)


def _closest_date(t, boundaries):
    best = np.array(boundaries[0], copy=True)
    distance = np.abs(t - best)
    for point in boundaries[1:]:
        candidate = np.abs(t - point)
        best = np.where(candidate < distance, point, best)
        distance = np.minimum(distance, candidate)
    return best


def _weekday_shift(t, target, rule):
    if isinstance(target, str):
        label = target.lower()
        if label == "weekday":
            allowed = (2, 3, 4, 5, 6)
        elif label == "weekend":
            allowed = (1, 7)
        else:
            try:
                allowed = (_WEEK.index(label) + 1,)
            except ValueError:
                raise ValueError("Use an English day name, weekday or weekend") from None
    else:
        allowed = (_integer(target, 1, "Day of week"),)
        if allowed[0] > 7:
            raise ValueError("Day of week must be between 1 and 7")
    actual = _dayofweek(t)
    forward = [((day - actual) % 7) for day in allowed]
    backward = [-((actual - day) % 7) for day in allowed]
    if isinstance(rule, str) and rule == "nearest":
        shifts = np.minimum.reduce(forward)
        previous = np.maximum.reduce(backward)
        delta = np.where(shifts <= -previous, shifts, previous)
    else:
        steps = _rule(rule, 1)
        actual, steps = np.broadcast_arrays(actual, steps)
        ahead = np.sort(np.stack([np.broadcast_to(item, actual.shape) for item in forward]), axis=0)
        behind = np.sort(np.stack([np.broadcast_to(item, actual.shape) for item in backward]), axis=0)[::-1]
        index = np.maximum(np.abs(steps) - 1, 0)
        weeks, choice = np.divmod(index, len(allowed))
        future = np.take_along_axis(ahead, choice[None, ...], axis=0)[0] + 7 * weeks
        past = np.take_along_axis(behind, choice[None, ...], axis=0)[0] - 7 * weeks
        nearby = np.stack([day - actual for day in allowed])
        closest = np.argmin(np.abs(nearby), axis=0)[None, ...]
        within_week = np.take_along_axis(nearby, closest, axis=0)[0]
        delta = np.where(steps > 0, future, np.where(steps < 0, past, within_week))
    return t + delta.astype("timedelta64[D]")


def _rule(rule, default):
    if rule is None:
        return np.asarray(default, dtype=np.int64)
    if isinstance(rule, str):
        values = {"next": 1, "current": 0, "previous": -1}
        if rule not in values:
            raise ValueError("Unsupported date-shift rule")
        return np.asarray(values[rule], dtype=np.int64)
    values = numeric(rule)
    if np.any(~np.isfinite(values)) or np.any(np.abs(values) > 100_000_000) or np.any(values != np.trunc(values)):
        raise ValueError("Shift counts must be bounded whole values")
    return values.astype(np.int64)


def dateshift(value, mode, unit, rule=None):
    """Shift dates to calendar boundaries or to the specified day of the week.

    Supports start/end and dayofweek, next/current/previous/nearest, and integer offsets.

    Example: dateshift(datetime('2024-02-13'), 'end', 'month')
    """
    dates = require_temporal(value, DATETIME)
    missing = np.isnat(dates)
    safe = np.where(missing, np.datetime64("1970-01-01", "us"), dates)
    if mode == "dayofweek":
        shifted = _weekday_shift(safe, unit, rule)
    elif mode in ("start", "end"):
        if isinstance(rule, str) and rule == "nearest":
            shifted = _closest_date(safe, [_date_boundary(safe, unit, np.asarray(step), mode) for step in (0, -1, 1)])
        else:
            shifted = _date_boundary(safe, unit, _rule(rule, 0), mode)
    else:
        raise ValueError("Mode must be start, end, or dayofweek")
    return np.where(missing, np.datetime64("NaT", "us"), shifted)[()]


def calendar(year=None, month=None):
    """Return the Sunday-first, six-week numeric calendar of one Gregorian month.

    Example: calendar(2024, 2)
    """
    if year is None and month is None:
        stamp = datetime("today")
    elif month is None:
        stamp = _date_input(year)
    else:
        year, month = _integer(year, 0, "Year"), _integer(month, 1, "Month")
        if month > 12:
            raise ValueError("Month must be in 1 through 12")
        stamp = datetime_from_components(year, month, 1)
    if np.size(stamp) != 1 or np.isnat(np.asarray(stamp)).any():
        raise ValueError("Select one Gregorian month")
    first = np.asarray(stamp).ravel()[0].astype("datetime64[M]")
    start = first.astype("datetime64[D]")
    count = int(((first + np.timedelta64(1, "M")).astype("datetime64[D]") - start).astype(np.int64))
    weekday = int(_dayofweek(start) - 1)
    grid = np.zeros(42, dtype=int)
    grid[weekday:weekday+count] = np.arange(1, count + 1)
    return grid.reshape(6, 7)


def etime(second, first):
    """Return elapsed seconds between N-by-6 date vectors.

    Example: etime([2024, 3, 1, 0, 0, 0], [2024, 2, 29, 23, 0, 0])
    """
    def convert(value):
        arr = numeric(value)
        if arr.ndim not in (1, 2) or arr.shape[-1] != 6:
            raise ValueError("Date vectors require six columns")
        return datetime_from_components(*(arr[..., i] for i in range(6)))

    delta = convert(second) - convert(first)
    return np.where(np.isnat(delta), np.nan, delta.astype(np.int64) / 1_000_000)[()]


def exceltime(value, dateType="excel"):
    """Convert datetime values to 1900 or 1904 Excel serial days.

    Example: exceltime(datetime(['1900-02-28', '1900-03-01']))
    """
    stamps = require_temporal(value, DATETIME)
    if dateType == "excel":
        offset = np.where(stamps < np.datetime64("1900-03-01", "us"), 25568, 25569)
    elif dateType == "excel1904":
        offset = 24107
    else:
        raise ValueError("Date type must be excel or excel1904")
    return np.where(np.isnat(stamps), np.nan, stamps.astype(np.int64) / US_DAY + offset)[()]


def _conventions(value):
    flag = numeric(value)
    if np.any((flag != 0) & (flag != 1)):
        raise ValueError("Convention must be zero for 1900 or one for 1904")
    return flag


def m2xdate(value, Convention=0):
    """Convert datetimes or serial day numbers into Excel serial days.

    Example: m2xdate(datenum(2024, 1, 1), 1)
    """
    dates = _date_input(value)
    choice = _conventions(Convention)
    return np.where(choice == 0, exceltime(dates), exceltime(dates, "excel1904"))[()]


def x2mdate(value, Convention=0, outputType="datenum"):
    """Convert 1900 or 1904 Excel serial days into serial day numbers or datetime.

    Example: x2mdate([35423, 35788], 1, 'datetime')
    """
    excel, convention = np.broadcast_arrays(numeric(value), _conventions(Convention))
    date = np.where(convention == 0, convert_dates(excel, "excel"), convert_dates(excel, "excel1904"))
    if outputType == "datetime":
        return date[()]
    if outputType != "datenum":
        raise ValueError("Output type must be datetime or datenum")
    return datenum(date)


def now():
    """Return the current local date and time as a serial date number.

    Example: now()
    """
    return datenum(datetime("now"))


def today(outputType="datenum"):
    """Return the current local date at midnight as a serial date or datetime.

    Example: today('datetime')
    """
    stamp = datetime("today")
    if outputType == "datetime":
        return stamp
    if outputType != "datenum":
        raise ValueError("Output type must be datetime or datenum")
    return datenum(stamp)


def _zone(value):
    if not isinstance(value, str):
        raise ValueError("TimeZone must be an IANA zone name")
    try:
        return ZoneInfo(value)
    except (ValueError, ZoneInfoNotFoundError):
        raise ValueError(f"Unknown time zone {value!r}") from None


def _zoned(value, selected):
    dates = require_temporal(value, DATETIME)
    if selected is None:
        return dates.shape, [(np.timedelta64("NaT", "us"), np.timedelta64("NaT", "us"))] * dates.size
    zone = _zone(selected)
    epoch = _PythonDate(1970, 1, 1, tzinfo=timezone.utc)
    result = []
    for stamp in dates.flat:
        if np.isnat(stamp):
            result.append((np.timedelta64("NaT", "us"), np.timedelta64("NaT", "us")))
            continue
        try:
            wall = (epoch + _PythonDelta(microseconds=int(stamp.astype(np.int64)))).astimezone(zone)
        except OverflowError as exc:
            raise ValueError("Zoned dates must fall in the supported civil date range") from exc
        result.append((wall.utcoffset(), wall.dst() or _PythonDelta()))
    return dates.shape, result


def tzoffset(value, *, TimeZone=None, nargout=1):
    """Return UTC and daylight-saving offsets for a requested IANA time zone.

    Input dates are interpreted as UTC instants. Without TimeZone, offsets are undefined.

    Example: tzoffset(datetime('2024-07-01'), TimeZone='Europe/Berlin', nargout=2)
    """
    shape, offsets = _zoned(value, TimeZone)
    arrays = np.array(offsets, dtype=DURATION).reshape((*shape, 2))
    return _output([arrays[..., 0][()], arrays[..., 1][()]], nargout)


def isdst(value, *, TimeZone=None):
    """Test daylight savings at UTC instants for an optional IANA time zone.

    Example: isdst(datetime(['2024-01-01', '2024-07-01']), TimeZone='Europe/Berlin')
    """
    _, offsets = tzoffset(value, TimeZone=TimeZone, nargout=2)
    return (~np.isnat(offsets) & (offsets != np.timedelta64(0, "us")))[()]


def weeknum(value, W=1, E=False):
    """Return week-of-year numbers with a selected start weekday.

    W uses Sunday=1. E starts week one at the first week with at least
    four days in that year and clamps preceding days to week one.

    Example: weeknum(datetime('2024-01-14'), 2, True)
    """
    dates = _date_input(value)
    start_day = numeric(W)
    if np.any(~np.isfinite(start_day)) or np.any((start_day < 1) | (start_day > 7)) or np.any(start_day != np.trunc(start_day)):
        raise ValueError("Week start days must be integers from 1 to 7")
    if E not in (0, 1):
        raise ValueError("European flag must be zero or one")
    jan1 = dates.astype("datetime64[Y]").astype("datetime64[D]")
    offset = (_dayofweek(jan1) - start_day) % 7
    offset = np.where((offset >= 4) & bool(E), offset - 7, offset)
    elapsed = (dates.astype("datetime64[D]") - jan1).astype(float)
    return np.where(np.isnat(dates), np.nan, np.maximum(1, np.floor((elapsed + offset) / 7) + 1))[()]


def years(value):
    """Convert fixed-length years into duration or convert durations to years.

    A year consists of 365.2425 days.

    Example: years([1, 2])
    """
    return _duration_units(value, US_DAY * 365.2425)


def yyyymmdd(value):
    """Encode each date as year*10000 + month*100 + day.

    Example: yyyymmdd(datetime(['2024-01-01', '2024-02-29']))
    """
    stamps = require_temporal(value, DATETIME)
    months = stamps.astype("datetime64[M]")
    days = (stamps.astype("datetime64[D]") - months.astype("datetime64[D]")).astype(float) + 1
    part = months.astype(float)
    result = (np.floor(part / 12) + 1970) * 10_000 + (part % 12 + 1) * 100 + days
    return np.where(np.isnat(stamps), np.nan, result)[()]


def _tz_version():
    for root in TZPATH:
        info = Path(root) / "tzdata.zi"
        if info.is_file():
            with info.open(encoding="utf-8") as stream:
                line = stream.readline().split()
            if line[:2] == ["#", "version"] and len(line) > 2:
                return line[2]
    return "system"


def timezones(area=None, *, nargout=1):
    """List system IANA time zones and their standard and daylight offsets in hours.

    An area limits names to one continent or ocean. The second output
    identifies the zoneinfo database version when the system exposes it.

    Example: timezones('Pacific')
    """
    keys, regions, offsets, daylight = [], [], [], []
    selected = area.casefold() if isinstance(area, str) else None
    if area is not None and selected is None:
        raise ValueError("Time zone area must be text")
    reference_year = _PythonDate.now(timezone.utc).year
    for name in sorted(available_timezones()):
        region, slash, _ = name.partition("/")
        if not slash or selected is not None and region.casefold() != selected:
            continue
        zone = _zone(name)
        seasons = [_PythonDate(reference_year, m, 1, tzinfo=zone) for m in (1, 7)]
        samples = [(stamp.utcoffset() or _PythonDelta(), stamp.dst() or _PythonDelta()) for stamp in seasons]
        standard = (samples[0][0] - samples[0][1]).total_seconds() / 3600
        dst = max((sample[1].total_seconds() for sample in samples), key=abs) / 3600
        keys.append(name)
        regions.append(region)
        offsets.append(standard)
        daylight.append(dst)
    result = table(np.asarray(keys, dtype=str), np.asarray(regions, dtype=str), offsets, daylight,
                   VariableNames=["Name", "Area", "UTCOffset", "DSTOffset"])
    return _output([result, _tz_version()], nargout)
