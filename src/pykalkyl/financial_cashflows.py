"""Present and future cash-flow values and periodic internal rates of return."""

from datetime import date, datetime
from warnings import warn

import numpy as np

from .robotics_transforms import _real


def _date_number(value):
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("Cash-flow dates must be finite")
        value = value.astype("datetime64[us]").item()
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value)
        except ValueError:
            value = datetime.strptime(value, "%m/%d/%Y").date()
    if isinstance(value, datetime):
        seconds = (value.hour * 3600 + value.minute * 60 + value.second + value.microsecond / 1e6)
        return value.toordinal() + seconds / 86400
    if isinstance(value, date):
        return value.toordinal()
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return float(value) - 366
    raise ValueError("Use ISO dates, date objects, or finite serial date numbers")


def _cash_flows(values):
    flows = _real(values, "Cash flows")
    if not flows.size or flows.ndim > 2:
        raise ValueError("Supply a nonempty cash-flow vector or matrix of columns")
    return flows.reshape(-1, 1) if flows.ndim < 2 or flows.shape[0] == 1 else flows


def _periods(flow_dates, shape):
    length, streams = shape
    if flow_dates is None or np.size(flow_dates) == 0:
        return np.arange(length, dtype=float)[:, None]
    dates = np.asarray(flow_dates)
    if dates.size == length:
        dates = dates.reshape(length, 1)
    if dates.shape not in ((length, 1), shape):
        raise ValueError("Supply one date per payment or one date column per cash-flow stream")
    days = np.array([_date_number(d) for d in dates.flat]).reshape(dates.shape)
    if np.any(np.diff(days, axis=0) < 0):
        raise ValueError("Cash-flow dates must be chronological")
    year_lengths = np.empty(days.shape[1])
    for i, start in enumerate(np.floor(days[0]).astype(int)):
        first = date.fromordinal(int(start))
        try:
            endpoint = first.replace(year=first.year + 1)
        except ValueError:
            endpoint = first.replace(year=first.year + 1, day=28)
        year_lengths[i] = (endpoint - first).days
    return (days - days[0]) / year_lengths


def _cash_value(CashFlow, Rate, CFDates, future):
    flows = _cash_flows(CashFlow)
    rates = _real(Rate, "Interest rate")
    if rates.size not in (1, flows.shape[1]) or np.any(rates <= -1):
        raise ValueError("Supply rates greater than -1, one per stream or a single shared rate")
    t = _periods(CFDates, flows.shape)
    powers = t[-1] - t if future else -t
    with np.errstate(over="ignore", invalid="ignore"):
        factors = np.exp(powers * np.log1p(rates.ravel()))
        weighted = flows * factors
    value = np.sum(np.where(flows == 0, 0., weighted), axis=0)
    return value[0] if value.size == 1 else value


def pvvar(CashFlow, Rate, CFDates=None):
    """Discount cash flows to the first payment date, independently by column.

    The first cash flow is at period zero. Optional dates use elapsed days
    divided by the number of days to the first payment's next anniversary.

    Example: present = pvvar([-100, 40, 70], 0.07)
    """
    return _cash_value(CashFlow, Rate, CFDates, False)


def fvvar(CashFlow, Rate, CFDates=None):
    """Compound cash flows to the last payment, with optional irregular dates.

    Uses the same date convention as pvvar. Each data column is a stream.

    Example: future = fvvar([-100, 40, 70], 0.07)
    """
    return _cash_value(CashFlow, Rate, CFDates, True)


def irr(CashFlow, *, return_all=False):
    """Return the preferred real internal return of a periodic cash-flow vector.

    Supply one payment per period. Real roots with a positive compounding
    factor count as rates. Return the smallest positive rate, or the largest
    rate at or below zero. Optionally return all distinct rates as a column.

    Example: rate = irr([-100, 0, 121])
    """
    values = _cash_flows(CashFlow)
    if values.shape[1] != 1:
        raise ValueError("irr accepts one cash-flow vector")
    coefficients = np.trim_zeros(values.ravel())
    rates = np.empty(0)
    if coefficients.size > 1 and coefficients.min() < 0 < coefficients.max():
        roots = np.roots(coefficients / np.max(np.abs(coefficients)))
        real = roots[(np.abs(roots.imag) <= 4 * np.sqrt(np.finfo(float).eps) * np.abs(roots.real))
                     & (roots.real > 0)].real
        candidates = np.sort(real - 1)
        candidates[np.abs(candidates) < 32 * np.finfo(float).eps] = 0.
        keep = np.r_[True, ~np.isclose(candidates[1:], candidates[:-1], atol=1e-12, rtol=1e-9)]
        rates = candidates[keep] if candidates.size else candidates
    if rates.size > 1:
        warn("Cash flow has multiple real internal rates of return", RuntimeWarning, stacklevel=2)
    positive = rates[rates > 0]
    preferred = positive[0] if positive.size else (rates[-1] if rates.size else np.nan)
    return (preferred, rates[:, None]) if return_all else preferred
