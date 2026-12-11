"""Typed microsecond dates and durations, numeric conversions and data exchange."""

from datetime import date as _date, datetime as _datetime, timedelta as _timedelta, timezone
from math import prod

import numpy as np

from .catalog import _integer


DATETIME = np.dtype("datetime64[us]")
DURATION = np.dtype("timedelta64[us]")
EPOCH_SERIAL_DAY = 719529
EPOCH_JULIAN_DAY = 2440587.5
EPOCH_MODIFIED_JULIAN_DAY = 40587.0
US_SECOND = 1_000_000
US_MINUTE = 60 * US_SECOND
US_HOUR = 60 * US_MINUTE
US_DAY = 24 * US_HOUR
NAT_TICKS = -(1 << 63)
TAGS = {"datetime_value": DATETIME, "duration_value": DURATION}


def temporal_array(value):
    """Recognize NumPy temporal storage and native Python date/duration values."""
    array = np.asarray(value)
    if array.dtype.kind in "Mm":
        return array
    if array.dtype.kind == "O" and array.size:
        if all(isinstance(x, _date) for x in array.flat):
            return np.array([_python_date(x) for x in array.flat], dtype=DATETIME).reshape(array.shape)
        if all(isinstance(x, _timedelta) for x in array.flat):
            return array.astype(DURATION)
    return None


def _python_date(value):
    if isinstance(value, _datetime) and value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return np.datetime64(value, "us")


def require_temporal(value, dtype):
    array = temporal_array(value)
    if array is None or array.dtype.kind != dtype.kind:
        name = "datetime" if dtype == DATETIME else "duration"
        raise TypeError(f"{name} value or array is required")
    return array.astype(dtype, copy=False)


def numeric(value):
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise TypeError("Real numeric data is required")
    return array


def expand(values):
    arrays = [numeric(x) for x in values]
    shapes = {x.shape for x in arrays if x.size != 1}
    if len(shapes) > 1:
        raise ValueError("Array shapes must agree unless an input is scalar")
    shape = next(iter(shapes), max((x.shape for x in arrays), key=len, default=()))
    return [np.broadcast_to(x.reshape(()) if x.size == 1 else x, shape) for x in arrays]


def elapsed_ticks(seconds, scale=US_SECOND):
    value = numeric(seconds)
    with np.errstate(over="ignore"):
        rounded = np.rint(value.astype(float) * scale)
    missing = np.isnan(rounded)
    if np.any((rounded >= 1 << 63) | (rounded <= NAT_TICKS) | np.isinf(rounded)):
        raise ValueError("Date or duration is outside the finite microsecond range")
    ticks = np.where(missing, 0, rounded).astype(np.int64)
    return np.where(missing, NAT_TICKS, ticks)


def datetime_from_components(*args):
    count = len(args)
    if count not in (3, 6, 7):
        raise TypeError("Supply year, month and day, with optional hour, minute, second and millisecond")
    values = expand(args)
    shape = values[0].shape
    missing = np.logical_or.reduce([np.isnan(x) for x in values])
    values = [np.where(missing, 0.0, x.astype(float)) for x in values]
    for i, x in enumerate(values):
        if not np.isfinite(x).all() or (i < count - 1 or count == 3) and np.any(x != np.trunc(x)):
            raise ValueError("Date components must be finite integers apart from the final time component")
    year, month = values[0], values[1]
    month_offset = (year - 1970) * 12 + month - 1
    if np.any(np.abs(month_offset) > 3_000_000):
        raise ValueError("Year and month are outside the supported date range")
    start_day = month_offset.astype(np.int64).astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    offsets = [US_DAY, US_HOUR, US_MINUTE, US_SECOND, 1000]
    rest = [values[2] - 1, *values[3:]]
    # Keep near-date precision when adding subsecond values to whole calendar days.
    with np.errstate(over="ignore", invalid="ignore"):
        relative = np.rint(sum((x * scale for x, scale in zip(rest, offsets)), np.zeros(shape)))
    if not np.isfinite(relative).all():
        raise ValueError("Date components are outside the finite microsecond range")
    delta = elapsed_ticks(relative, 1)
    start = start_day * US_DAY
    positive_limit = np.maximum(start, 0)
    negative_limit = np.minimum(start, 0)
    if np.any((delta > np.iinfo(np.int64).max - positive_limit) |
              (delta < (NAT_TICKS + 1) - negative_limit)):
        raise ValueError("Date is outside the finite microsecond range")
    return np.where(missing, NAT_TICKS, start + delta).astype(DATETIME)


def convert_dates(value, source, *, epoch=None, ticks_per_second=1):
    a = numeric(value).astype(float)
    if source == "datenum":
        ticks = elapsed_ticks(a - EPOCH_SERIAL_DAY, US_DAY)
    elif source == "juliandate":
        ticks = elapsed_ticks(a - EPOCH_JULIAN_DAY, US_DAY)
    elif source == "modifiedjuliandate":
        ticks = elapsed_ticks(a - EPOCH_MODIFIED_JULIAN_DAY, US_DAY)
    elif source == "posixtime":
        ticks = elapsed_ticks(a, US_SECOND)
    elif source == "epochtime":
        ticks = elapsed_ticks(a, US_SECOND / _integer(ticks_per_second, 1, "Ticks per second"))
        if epoch is not None:
            origin = int(np.asarray(epoch, dtype=DATETIME).astype(np.int64))
            if origin == NAT_TICKS:
                raise ValueError("Epoch must be a finite datetime")
            valid = ticks != NAT_TICKS
            upper = np.iinfo(np.int64).max - max(origin, 0)
            lower = NAT_TICKS + 1 - min(origin, 0)
            if np.any(valid & ((ticks < lower) | (ticks > upper))):
                raise ValueError("Date is outside the finite microsecond range")
            ticks = np.where(valid, np.where(valid, ticks, 0) + origin, NAT_TICKS)
    elif source in ("excel", "excel1904"):
        if source == "excel":
            # Excel's 1900 date system inserts a fictitious leap day. The numeric
            # representation is accepted and normalized at the boundary.
            offset = np.where(a < 60, 25568, 25569)
        else:
            offset = 24107
        ticks = elapsed_ticks(a - offset, US_DAY)
    else:
        raise ValueError("Unsupported ConvertFrom date type")
    return ticks.astype(DATETIME)


def encode_temporal(value):
    """Encode a NumPy date/duration or a native scalar for numerical MCP."""
    if not isinstance(value, (np.ndarray, np.datetime64, np.timedelta64, _date, _timedelta)):
        return None
    array = temporal_array(value)
    if array is None:
        return None
    key = "datetime_value" if array.dtype.kind == "M" else "duration_value"
    ticks = array.astype(TAGS[key]).astype(np.int64)
    return {key: {"shape": list(array.shape), "data": [None if x == NAT_TICKS else int(x) for x in ticks.flat]}}


def decode_temporal(value):
    """Validate and decode a tagged numerical MCP date/duration value."""
    if not isinstance(value, dict) or len(value) != 1 or not TAGS.keys() >= value.keys():
        raise ValueError("Tagged date or duration is required")
    key, payload = next(iter(value.items()))
    if not isinstance(payload, dict) or payload.keys() != {"shape", "data"}:
        raise ValueError("Invalid date or duration payload")
    shape, data = payload["shape"], payload["data"]
    if (not isinstance(shape, list) or len(shape) > 64 or
            any(type(dimension) is not int or not 0 <= dimension <= np.iinfo(np.intp).max for dimension in shape) or
            not isinstance(data, list) or prod(shape) != len(data)):
        raise ValueError("Date or duration data length must match its nonnegative integer shape")
    if any(x is not None and (type(x) is not int or not NAT_TICKS < x < 1 << 63) for x in data):
        raise ValueError("Date or duration data must use signed microsecond counts or null")
    return np.array([NAT_TICKS if x is None else x for x in data], dtype=np.int64).reshape(shape).astype(TAGS[key])[()]
