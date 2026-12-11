"""Core calendar dates, duration arithmetic and date conversions."""

from datetime import datetime as _datetime, timedelta as _timedelta, timezone

import numpy as np

from .calendar_text_m25 import (
    DAY_NAMES, LEGACY_FORMAT, MONTH_NAMES, parse_dates, parse_durations, render_legacy,
)
from .calendar_types_m25 import (
    DATETIME, DURATION, EPOCH_JULIAN_DAY, EPOCH_MODIFIED_JULIAN_DAY, EPOCH_SERIAL_DAY,
    US_DAY, US_HOUR, US_MINUTE, US_SECOND, convert_dates, datetime_from_components,
    elapsed_ticks, expand, numeric, require_temporal, temporal_array,
    decode_temporal as decode_temporal, encode_temporal as encode_temporal,
)
from .catalog import _integer


def _named_options(args, options):
    seen = set()
    while len(args) >= 2 and isinstance(args[-2], str) and args[-2] in options:
        name, value = args[-2:]
        if name in seen:
            raise TypeError(f"Duplicate {name} option")
        options[name] = value
        seen.add(name)
        args = args[:-2]
    return args


def _date_rows(value, lengths):
    array = numeric(value)
    if array.ndim not in (1, 2) or array.shape[-1] not in lengths:
        return None
    return datetime_from_components(*(array[..., i] for i in range(array.shape[-1])))


def datetime(*args, InputFormat=None, ConvertFrom=None, TimeZone=None, Epoch=None,
             TicksPerSecond=1, PivotYear=None):
    """Construct microsecond datetime values from components, ISO/text dates or serial times.

    Options include InputFormat, PivotYear, ConvertFrom and TimeZone='UTC'.
    A text UTC offset is normalized to UTC. The output is a NumPy datetime.
    ConvertFrom supports datenum, posixtime, juliandate, modifiedjuliandate,
    excel, excel1904 and epochtime (optional Epoch and TicksPerSecond).

    Example: datetime(2024, [1, 2], 29, 14, 30, 5.125)
    """
    options = dict(InputFormat=InputFormat, ConvertFrom=ConvertFrom, TimeZone=TimeZone,
                   Epoch=Epoch, TicksPerSecond=TicksPerSecond, PivotYear=PivotYear)
    args = _named_options(args, options)
    zone = options["TimeZone"]
    if zone not in (None, "", "UTC"):
        raise ValueError("TimeZone must be omitted or UTC")
    fmt, source, epoch = options["InputFormat"], options["ConvertFrom"], options["Epoch"]
    pivot = options["PivotYear"]
    if pivot is not None:
        pivot = _integer(pivot, 1, "Pivot year")
    if source is not None:
        if len(args) != 1 or not isinstance(source, str) or fmt is not None:
            raise TypeError("ConvertFrom requires a single numeric input")
        if source.casefold() != "epochtime" and (epoch is not None or options["TicksPerSecond"] != 1):
            raise ValueError("Epoch and TicksPerSecond apply only to epochtime")
        if epoch is not None:
            epoch = datetime(epoch)
            if np.ndim(epoch):
                raise ValueError("Epoch must be a scalar date")
        return convert_dates(args[0], source.casefold(), epoch=epoch,
                             ticks_per_second=options["TicksPerSecond"])[()]
    if epoch is not None or options["TicksPerSecond"] != 1:
        raise ValueError("Epoch and TicksPerSecond require ConvertFrom='epochtime'")
    if len(args) == 1 and isinstance(args[0], str) and fmt is None and args[0].casefold() in {
        "now", "today", "tomorrow", "yesterday"
    }:
        relative = args[0].casefold()
    elif not args:
        relative = "now"
    else:
        relative = None
    if relative is not None:
        stamp = _datetime.now(timezone.utc if zone == "UTC" else None).replace(tzinfo=None)
        if relative != "now":
            days = {"today": 0, "tomorrow": 1, "yesterday": -1}[relative]
            stamp = stamp.replace(hour=0, minute=0, second=0, microsecond=0) + _timedelta(days=days)
        return np.datetime64(stamp, "us")

    if len(args) == 1:
        value = args[0]
        array = temporal_array(value)
        if array is not None and array.dtype.kind == "M":
            return array.astype(DATETIME, copy=False)[()]
        raw = np.asarray(value)
        if raw.dtype.kind in "UO":
            return parse_dates(value, fmt, pivot=pivot)[()]
        if fmt is not None:
            raise ValueError("InputFormat applies only to date strings")
        if not raw.size:
            return np.empty(raw.shape, dtype=DATETIME)
        dates = _date_rows(value, {3, 6})
        if dates is not None:
            return dates.reshape(-1, 1) if raw.ndim == 2 else dates[()]
        raise ValueError("Supply text, date components or a numeric input with ConvertFrom")
    if fmt is not None:
        raise ValueError("InputFormat applies only to date strings")
    return datetime_from_components(*args)[()]


def _date_input(value, format_in=None, pivot=None, *, vectors=False):
    temporal = temporal_array(value)
    if temporal is not None:
        return require_temporal(temporal, DATETIME)
    array = np.asarray(value)
    if array.dtype.kind in "UO":
        return parse_dates(value, format_in, pivot=pivot, legacy=True)
    if vectors and array.ndim in (1, 2) and array.shape[-1] == 6 and np.all(
        np.isfinite(array[..., :2]) & (np.abs(array[..., :2]) <= 250_000)
    ):
        return _date_rows(value, {6})
    return convert_dates(value, "datenum")


def _numbers(array, unit, offset=0):
    array = np.asarray(array)
    counts = array.astype(np.int64).astype(float)
    return np.where(np.isnat(array), np.nan, counts / unit + offset)[()]


def datenum(*args):
    """Convert datetime, duration, date text or numeric date vectors into serial days.

    Supply (text, format) and optional pivot year, a numeric date vector/matrix,
    or three or six separate date components.

    Example: datenum(1970, 1, 1, 12, 0, 0)
    """
    if not args:
        raise TypeError("Supply date data")
    value = args[0]
    array = temporal_array(value) if len(args) == 1 else None
    if array is not None:
        if array.dtype.kind == "m":
            return _numbers(array.astype(DURATION), US_DAY)
        dates = array.astype(DATETIME)
    elif np.asarray(value).dtype.kind in "UO":
        if len(args) > 3:
            raise TypeError("Supply date text, optional format and optional pivot year")
        fmt, pivot = _format_and_pivot(args[1:])
        dates = parse_dates(value, fmt, pivot=pivot, legacy=True)
    elif len(args) == 1:
        dates = _date_rows(value, {3, 6})
        if dates is None:
            raise ValueError("Each date vector must contain three or six components")
        if np.ndim(value) == 2:
            dates = dates.reshape(-1, 1)
    else:
        if len(args) not in {3, 6}:
            raise TypeError("Supply either three or six date components")
        dates = datetime_from_components(*args)
    return _numbers(dates, US_DAY, EPOCH_SERIAL_DAY)


def _format_and_pivot(arguments):
    fmt, pivot = None, None
    if arguments:
        first = arguments[0]
        if isinstance(first, str):
            fmt = first
        else:
            pivot = _integer(first, 1, "Pivot year")
        if len(arguments) == 2:
            if fmt is None:
                raise TypeError("Specify the format before the pivot year")
            pivot = _integer(arguments[1], 1, "Pivot year")
    return fmt, pivot


def _date_parts(dates):
    days = dates.astype("datetime64[D]")
    years = days.astype("datetime64[Y]")
    months = days.astype("datetime64[M]")
    year_numbers = years.astype(np.int64) + 1970
    month_numbers = months.astype(np.int64) % 12 + 1
    day_numbers = (days - months.astype("datetime64[D]")).astype(np.int64) + 1
    return year_numbers, month_numbers, day_numbers


def _time_parts(ticks, *, signed=False):
    if signed:
        sign = np.sign(ticks)
        ticks = np.abs(ticks)
    else:
        sign = 1
    hr, remainder = np.divmod(ticks, US_HOUR)
    mins, remainder = np.divmod(remainder, US_MINUTE)
    return hr * sign, mins * sign, remainder / US_SECOND * sign


def _date_hours(dates):
    return _time_parts(dates.astype(np.int64) % US_DAY)


def _masked(values, dates):
    return np.where(np.isnat(dates), np.nan, values)[()]


def _output(values, nargout):
    count = _integer(nargout, 1, "Number of outputs")
    if count > len(values):
        raise ValueError(f"At most {len(values)} outputs are available")
    return values[0] if count == 1 else tuple(values[:count])


def datevec(t, *args, nargout=1):
    """Convert dates to an N-by-6 matrix of date parts, or up to six separate arrays.

    Accept serial dates or text (optional legacy format and pivot year).
    Duration inputs decompose into fixed-length years, days and time.

    Example: datevec(datetime(["2024-02-29", "2000-01-01T12:30"]))
    """
    if len(args) > 2:
        raise TypeError("Use datevec(date, format, optional pivot year)")
    arr = temporal_array(t)
    if arr is not None and arr.dtype.kind == "m":
        arr = arr.astype(DURATION)
        ticks = np.where(np.isnat(arr), 0, arr.astype(np.int64))
        sign = np.sign(ticks)
        absolute = np.abs(ticks)
        years, remainder = np.divmod(absolute, int(365.2425 * US_DAY))
        days, remainder = np.divmod(remainder, US_DAY)
        parts = tuple(value * sign for value in (years, np.zeros_like(years), days, *_time_parts(remainder)))
    else:
        fmt, pivot = _format_and_pivot(args)
        arr = _date_input(t, fmt, pivot)
        parts = (*_date_parts(arr), *_date_hours(arr))
    masked = [_masked(value, arr) for value in parts]
    if nargout == 1:
        return np.column_stack([np.asarray(x).ravel(order="F") for x in masked])
    return _output(masked, nargout)


def datestr(t, format_out=-1, pivot_year=None):
    """Render datetimes, serial date numbers, six-column date vectors or text.

    Use a legacy format number from -1 to 31 or a date format string.
    Return a scalar string or a vector of date strings in column-major order.

    Example: datestr(datetime("2024-02-29T12:34:56.123"), "yyyy-mm-dd HH:MM:SS.FFF")
    """
    if pivot_year is not None:
        pivot_year = _integer(pivot_year, 1, "Pivot year")
    dates = _date_input(t, pivot=pivot_year, vectors=True)
    if isinstance(format_out, str):
        fmt = format_out
    elif format_out == -1:
        ticks = dates.astype(np.int64) % US_DAY
        fmt = LEGACY_FORMAT[int(np.all((ticks < US_SECOND) | np.isnat(dates)))]
    else:
        code = _integer(format_out, 0, "Date format")
        if code >= len(LEGACY_FORMAT):
            raise ValueError("Date format must be between -1 and 31")
        fmt = LEGACY_FORMAT[code]
    fields = (*_date_parts(dates), *_date_hours(dates), _dayofweek(dates))
    columns = [np.asarray(_masked(x, dates)).ravel(order="F") for x in fields]
    strings = [render_legacy(fmt, *row) for row in zip(*columns)]
    return strings[0] if dates.ndim == 0 else np.array(strings, dtype=str)


def year(t, year_type="iso"):
    """Return the year number, including ISO year zero, or unsigned Gregorian years.

    Example: year(datetime(["2024-02-29", "0000-01-01"]), "gregorian")
    """
    dates = _date_input(t)
    years = _date_parts(dates)[0]
    if year_type == "gregorian":
        years = np.where(years > 0, years, 1 - years)
    elif year_type != "iso":
        raise ValueError("Year type must be iso or gregorian")
    return _masked(years, dates)


def _names(indices, dates, names, short):
    names = np.array([name[:3] if short else name for name in names])
    safe = np.where(np.isnat(dates), 1, indices)
    result = np.where(np.isnat(dates), "", names[safe - 1])
    return result.item() if result.ndim == 0 else result


def month(t, month_type="monthofyear"):
    """Return one-based month numbers or full/short English month names.

    Example: month(datetime(["2024-02-29", "2024-06-01"]), "shortname")
    """
    dates = _date_input(t)
    months = _date_parts(dates)[1]
    if month_type in ("name", "shortname"):
        return _names(months, dates, MONTH_NAMES, month_type == "shortname")
    if month_type != "monthofyear":
        raise ValueError("Month type must be monthofyear, name or shortname")
    return _masked(months, dates)


def _dayofweek(dates, *, iso=False):
    midnight = dates.astype("datetime64[D]").astype(np.int64)
    return (midnight + (3 if iso else 4)) % 7 + 1


def day(t, day_type="dayofmonth"):
    """Return day-of-month, weekday, ISO weekday, day-of-year or English day names.

    Example: day(datetime(["2024-02-29", "2024-04-01"]), "dayofyear")
    """
    dates = _date_input(t)
    if day_type in ("name", "shortname"):
        return _names(_dayofweek(dates), dates, DAY_NAMES, day_type == "shortname")
    if day_type == "dayofmonth":
        values = _date_parts(dates)[2]
    elif day_type == "dayofyear":
        midnight = dates.astype("datetime64[D]")
        values = (midnight - midnight.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64) + 1
    elif day_type in ("dayofweek", "iso-dayofweek"):
        values = _dayofweek(dates, iso=day_type == "iso-dayofweek")
    else:
        raise ValueError("Unsupported day type")
    return _masked(values, dates)


def hour(t):
    """Return hours on the 24-hour clock for datetimes, serial dates or date text.

    Example: hour(datetime("2024-02-29T12:34:56.125"))
    """
    dates = _date_input(t)
    return _masked(_date_hours(dates)[0], dates)


def minute(t):
    """Return the minute component from 0 through 59.

    Example: minute(datetime("2024-02-29T12:34:56.125"))
    """
    dates = _date_input(t)
    return _masked(_date_hours(dates)[1], dates)


def second(t, second_type="secondofminute"):
    """Return fractional seconds within the minute or elapsed seconds since midnight.

    Example: second(datetime("2024-02-29T12:34:56.125"), "secondofday")
    """
    dates = _date_input(t)
    if second_type == "secondofminute":
        values = _date_hours(dates)[2]
    elif second_type == "secondofday":
        values = dates.astype(np.int64) % US_DAY / US_SECOND
    else:
        raise ValueError("Second type must be secondofminute or secondofday")
    return _masked(values, dates)


def ymd(t, *, nargout=3):
    """Return year, month and day of each datetime, in separate arrays.

    Example: ymd(datetime("2024-02-29"))
    """
    dates = require_temporal(t, DATETIME)
    return _output([_masked(x, dates) for x in _date_parts(dates)], nargout)


def hms(t, *, nargout=3):
    """Return hours, minutes and fractional seconds of datetimes or durations.

    Example: hms(duration("-52:15:02.5"))
    """
    array = temporal_array(t)
    if array is None:
        raise TypeError("Datetime or duration is required")
    if array.dtype.kind == "m":
        array = array.astype(DURATION)
        ticks = np.where(np.isnat(array), 0, array.astype(np.int64))
        fields = _time_parts(ticks, signed=True)
    else:
        array = array.astype(DATETIME)
        fields = _date_hours(array)
    return _output([_masked(x, array) for x in fields], nargout)


def weekday(t, day_form="short", language="en_US", *, nargout=1):
    """Return Sunday=1 through Saturday=7, optionally with short/long English names.

    Example: weekday(datetime("2024-02-29"), "long", nargout=2)
    """
    if day_form in ("en_US", "en", "english"):
        day_form, language = "short", day_form
    if day_form not in ("short", "long") or language not in ("en_US", "en", "english"):
        raise ValueError("Use short or long English weekday names")
    dates = _date_input(t)
    weekdays = _dayofweek(dates)
    return _output((_masked(weekdays, dates), _names(weekdays, dates, DAY_NAMES, day_form == "short")), nargout)


def isweekend(t):
    """Mark Saturdays and Sundays in a datetime array, with NaT yielding false.

    Example: isweekend(datetime(["2024-03-01", "2024-03-02", "NaT"]))
    """
    dates = require_temporal(t, DATETIME)
    daynum = _dayofweek(dates)
    return ((~np.isnat(dates)) & ((daynum == 1) | (daynum == 7)))[()]


def _end_of_month(dates):
    return (dates.astype("datetime64[M]") + np.timedelta64(1, "M")).astype("datetime64[D]") - np.timedelta64(1, "D")


def _month_dates(year_value, month_value):
    years, months = expand((year_value, month_value))
    if np.any((years < 0) | (months < 1) | (months > 12)):
        raise ValueError("Use nonnegative years and month numbers from 1 through 12")
    return datetime_from_components(years, months, 1)


def eomday(y, m):
    """Return the Gregorian number of days in each month, including leap years.

    Example: eomday([1900, 2000, 2024], 2)
    """
    dates = _month_dates(y, m)
    parts = _date_parts(_end_of_month(dates))
    return _masked(parts[2], dates)


def eomdate(t, m=None, output_type=None):
    """Return midnight at the end of the month, as a datetime or a serial date number.

    With year and month inputs the default output is datenum. A single datetime
    input defaults to a datetime result.

    Example: eomdate([2023, 2024], 2, "datetime")
    """
    if m is None:
        dates = _date_input(t)
        temporal = temporal_array(t)
        default_type = "datetime" if temporal is not None and temporal.dtype.kind == "M" else "datenum"
    else:
        dates = _month_dates(t, m)
        default_type = "datenum"
    last = _end_of_month(dates).astype(DATETIME)
    output_type = default_type if output_type is None else output_type
    if output_type == "datetime":
        return last[()]
    if output_type == "datenum":
        return _numbers(last, US_DAY, EPOCH_SERIAL_DAY)
    raise ValueError("Output type must be datenum or datetime")


def week(t, week_type="weekofyear"):
    """Return Sunday-based or ISO-style year or month week numbers.

    Use weekofyear, weekofmonth, iso-weekofyear or iso-weekofmonth.

    Example: week(datetime(["2020-12-31", "2021-01-03", "2021-01-04"]), "iso-weekofyear")
    """
    dates = require_temporal(t, DATETIME)
    days = dates.astype("datetime64[D]")
    if week_type not in ("weekofyear", "weekofmonth", "iso-weekofyear", "iso-weekofmonth"):
        raise ValueError("Unsupported week type")
    period = "datetime64[Y]" if week_type.endswith("year") else "datetime64[M]"
    if week_type.startswith("iso-"):
        # ISO assigns a week to the period containing its Thursday.
        days = days + (4 - _dayofweek(dates, iso=True)).astype("timedelta64[D]")
        start = days.astype(period).astype("datetime64[D]")
        offset = 0
    else:
        start = days.astype(period).astype("datetime64[D]")
        offset = _dayofweek(start) - 1
    elapsed = (days - start).astype(np.int64)
    return _masked((elapsed + offset) // 7 + 1, dates)


def quarter(t):
    """Return the calendar quarter, from 1 through 4, of each datetime.

    Example: quarter(datetime(["2024-03-31", "2024-04-01"]))
    """
    dates = require_temporal(t, DATETIME)
    return _masked((_date_parts(dates)[1] - 1) // 3 + 1, dates)


def juliandate(t, date_type="juliandate"):
    """Return Julian days or modified Julian days for datetime values.

    Example: juliandate(datetime("1970-01-01"), "modifiedjuliandate")
    """
    if date_type not in ("juliandate", "modifiedjuliandate"):
        raise ValueError("Date type must be juliandate or modifiedjuliandate")
    offset = EPOCH_JULIAN_DAY if date_type == "juliandate" else EPOCH_MODIFIED_JULIAN_DAY
    return _numbers(require_temporal(t, DATETIME), US_DAY, offset)


def posixtime(t):
    """Return seconds since 1970-01-01 00:00:00 UTC, with microsecond precision.

    Example: posixtime(datetime("1970-01-01T00:00:01.125Z"))
    """
    return _numbers(require_temporal(t, DATETIME), US_SECOND)


def duration(*args, InputFormat=None):
    """Construct durations from time strings or hour, minute and second components.

    Supply a fourth component for milliseconds, or one numeric array with three
    columns for hours, minutes and seconds. Durations use NumPy microsecond storage.

    Example: duration(["12:30:16.025", "-24:00:00"])
    """
    options = {"InputFormat": InputFormat}
    args = _named_options(args, options)
    matrix = False
    if len(args) == 1:
        value = args[0]
        arr = temporal_array(value)
        if arr is not None and arr.dtype.kind == "m":
            return arr.astype(DURATION)[()]
        arr = np.asarray(value)
        if arr.dtype.kind in "UO":
            return parse_durations(value, options["InputFormat"])[()]
        if not arr.size:
            return np.empty(arr.shape, dtype=DURATION)
        if arr.ndim not in (1, 2) or arr.shape[-1] != 3:
            raise ValueError("Supply a three-column array or separate time components")
        matrix = arr.ndim == 2
        args = tuple(arr[..., index] for index in range(3))
    if len(args) not in (3, 4) or options["InputFormat"] is not None:
        raise TypeError("Supply hours, minutes and seconds, with optional milliseconds")
    arrays = expand(args)
    with np.errstate(over="ignore", invalid="ignore"):
        total = sum(array.astype(float) * scale for array, scale in
                    zip(arrays, (US_HOUR, US_MINUTE, US_SECOND, 1000)))
    missing = np.logical_or.reduce([np.isnan(x) for x in arrays])
    if np.any(~np.isfinite(total) & ~missing):
        raise ValueError("Duration components are outside the finite microsecond range")
    result = elapsed_ticks(np.where(missing, np.nan, total), 1).astype(DURATION)
    return result.reshape(-1, 1) if matrix else result[()]


def _duration_units(x, scale):
    arr = temporal_array(x)
    if arr is not None and arr.dtype.kind == "m":
        return _numbers(arr.astype(DURATION), scale)
    return elapsed_ticks(x, scale).astype(DURATION)[()]


def days(x):
    """Convert numeric fixed 24-hour days to durations or durations to days.

    Example: days(duration("36:00:00"))
    """
    return _duration_units(x, US_DAY)


def hours(x):
    """Convert numeric hours to durations or durations to numeric hours.

    Example: hours([0.25, 1.5, 25])
    """
    return _duration_units(x, US_HOUR)


def minutes(x):
    """Convert numeric minutes to durations or durations to numeric minutes.

    Example: minutes(duration(1, 30, 0))
    """
    return _duration_units(x, US_MINUTE)


def seconds(x):
    """Convert numeric seconds to durations or durations to numeric seconds.

    Example: seconds([0.1, 1, 15])
    """
    return _duration_units(x, US_SECOND)


def milliseconds(x):
    """Convert numeric milliseconds to durations or durations to milliseconds.

    Example: milliseconds(duration(0, 0, 0, 125.5))
    """
    return _duration_units(x, 1000)


def _has_type(value, kind):
    try:
        array = temporal_array(value)
    except (ValueError, TypeError):
        return False
    return array is not None and array.dtype.kind == kind


def isdatetime(t):
    """Check whether a value or array uses datetime storage.

    Example: isdatetime(datetime("2024-02-29"))
    """
    return _has_type(t, "M")


def isduration(t):
    """Check whether a value or array uses duration storage.

    Example: isduration(seconds(3.75))
    """
    return _has_type(t, "m")


def isnat(t):
    """Mark missing NaT entries in a datetime array.

    Example: isnat(datetime(["NaT", "2024-02-29"]))
    """
    return np.isnat(require_temporal(t, DATETIME))[()]


def timeofday(t, *, nargout=1):
    """Return elapsed duration since midnight, optionally also returning the date at midnight.

    Example: timeofday(datetime("2024-02-29T13:10:16.004"), nargout=2)
    """
    dates = require_temporal(t, DATETIME)
    midnight = dates.astype("datetime64[D]").astype(DATETIME)
    return _output(((dates - midnight)[()], midnight[()]), nargout)


def numeric_calendar_m25_groups():
    return {
        "Dates and time": (
            datetime, datenum, datevec, datestr, year, month, day, hour, minute, second, ymd, hms,
            weekday, isweekend, eomday, eomdate, week, quarter, juliandate, posixtime,
            duration, days, hours, minutes, seconds, milliseconds, isdatetime, isduration, isnat, timeofday,
        )
    }
