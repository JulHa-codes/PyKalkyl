"""Shared helpers for the M32 geodesy, finance-curve, aerospace and navigation commands."""

import calendar
from datetime import date

import numpy as np

from .financial_cashflows import _date_number


def real(value, name="Input"):
    """Finite real numeric array (floats)."""
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf" or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite real numbers")
    return arr.astype(float)


def real_nan(value, name="Input"):
    """Real numeric array that may hold NaN but no infinities."""
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf" or np.any(np.isinf(arr.astype(float))):
        raise ValueError(f"{name} must contain real numbers")
    return arr.astype(float)


def scalar(value, name="Input"):
    arr = real(value, name)
    if arr.size != 1:
        raise ValueError(f"{name} must be a scalar")
    return float(arr.reshape(-1)[0])


def shaped(array):
    array = np.asarray(array)
    return array[()] if array.ndim == 0 else array


def integer_choice(value, allowed, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be one of {sorted(allowed)}")
    if value != int(value) or int(value) not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}")
    return int(value)


def day_number(value, name="Date"):
    try:
        return float(_date_number(value))
    except (ValueError, TypeError):
        raise ValueError(f"{name} must be an ISO date string, mm/dd/yyyy string or finite serial date") from None


def add_months(day, months, eom=True):
    """Shift an ordinal day by whole months; the end-of-month rule keeps month-end dates at month end."""
    start = date.fromordinal(int(day))
    total = start.year * 12 + start.month - 1 + int(months)
    year, month = divmod(total, 12)
    month += 1
    last = calendar.monthrange(year, month)[1]
    was_last = start.day == calendar.monthrange(start.year, start.month)[1]
    return date(year, month, last if (eom and was_last) else min(start.day, last)).toordinal()


def serial(ordinal):
    return np.asarray(ordinal, dtype=float) + 366
