"""Discount factors, spot yields and implied forward rates."""

from datetime import date

import numpy as np

from .financial_annuity import _scalar
from .financial_cashflows import _date_number
from .robotics_transforms import _real
from .statistical_learning import _outputs


def _year_time(start, ends, basis):
    days = ends - start
    if basis in (2, 9):
        return days / 360
    if basis in (3, 10):
        return days / 365
    first = date.fromordinal(int(start))
    if basis == 0:
        try:
            next_year = first.replace(year=first.year + 1)
        except ValueError:
            next_year = first.replace(year=first.year + 1, day=28)
        return days / (next_year - first).days
    if basis in (6, 11):
        maturities = [date.fromordinal(int(day)) for day in ends]
        return np.asarray([(m.year - first.year) + (m.month - first.month) / 12
                           + (min(m.day, 30) - min(first.day, 30)) / 360 for m in maturities])
    raise ValueError("Supported day-count bases are 0, 2, 3, 6, 9, 10 and 11")


def _curve(values, dates, settlement):
    rates = _real(values, "Curve")
    dates = np.asarray(dates)
    for vector in (rates, dates):
        if vector.ndim > 2 or (vector.ndim == 2 and 1 not in vector.shape):
            raise ValueError("Use vectors for rates and dates")
    if not rates.size or dates.size != rates.size:
        raise ValueError("Supply one maturity per curve node")
    start = _date_number(settlement)
    ends = np.asarray([_date_number(node) for node in dates.flat])
    if ends[0] <= start or np.any(np.diff(ends) <= 0):
        raise ValueError("Maturities must increase strictly after the settlement date")
    return rates.ravel(), start, ends


def _log_capitalization(rates, times, frequency):
    if frequency == -1:
        return times * rates
    if frequency == 0:
        if np.any(1 + times * rates <= 0):
            raise ValueError("Simple-interest capitalization must be positive")
        return np.log1p(times * rates)
    if frequency not in (1, 2, 3, 4, 6, 12, 365) or np.any(rates <= -frequency):
        raise ValueError("Unsupported compounding frequency or rate with nonpositive gross return")
    return times * frequency * np.log1p(rates / frequency)


def _annualized(log_capital, times, frequency):
    if np.any(times <= 0):
        raise ValueError("Maturities must remain strictly ordered under the day-count basis")
    if frequency == -1:
        return log_capital / times
    if frequency == 0:
        return np.expm1(log_capital) / times
    if frequency not in (1, 2, 3, 4, 6, 12, 365):
        raise ValueError("Unsupported compounding frequency")
    return frequency * np.expm1(log_capital / (frequency * times))


def _curve_outputs(values, dates, nargout):
    return _outputs(nargout, values[:, None], (dates + 366)[:, None])


def discrate(Settle, Maturity, Face, Price, Basis=0):
    """Calculate the annualized bank discount rate from face value and price.

    Dates may be ISO strings or serial day numbers. Supported
    day-count bases are 0, 2, 3, 6, 9, 10 and 11.

    Example: discrate("2000-01-12", "2000-06-25", 100, 97.74)
    """
    face, price = _scalar(Face, "Face value"), _scalar(Price, "Price")
    start, maturity = _date_number(Settle), _date_number(Maturity)
    if face <= 0 or price < 0 or maturity <= start:
        raise ValueError("Use a positive face value, nonnegative price and a later maturity")
    time = _year_time(start, np.asarray([maturity]), Basis)[0]
    if time <= 0:
        raise ValueError("The selected basis yields no elapsed time")
    return (1 - price / face) / time


def disc2zero(DiscRates, CurveDates, Settle, Compounding=2, Basis=0, *, nargout=1):
    """Convert discount factors to annualized zero yields at dated maturities.

    Use ISO strings or serial day numbers. nargout=2 includes the
    maturities as serial days. Bases 0, 2, 3, 6, 9, 10 and 11 are available.

    Example: disc2zero([.95, .9], ["2026-01-01", "2027-01-01"], "2025-01-01", 1, 3)
    """
    rates, start, ends = _curve(DiscRates, CurveDates, Settle)
    if np.any(rates <= 0):
        raise ValueError("Discount factors must be positive")
    result = _annualized(-np.log(rates), _year_time(start, ends, Basis), Compounding)
    return _curve_outputs(result, ends, nargout)


def zero2disc(ZeroRates, CurveDates, Settle, Compounding=2, Basis=0, *, nargout=1):
    """Convert zero yields into dated discount factors.

    Use ISO strings or serial day numbers. nargout=2 includes the
    maturities as serial days. Bases 0, 2, 3, 6, 9, 10 and 11 are available.

    Example: zero2disc([.05, .06], ["2026-01-01", "2027-01-01"], "2025-01-01", 1, 3)
    """
    rates, start, ends = _curve(ZeroRates, CurveDates, Settle)
    times = _year_time(start, ends, Basis)
    if np.any(times <= 0):
        raise ValueError("Maturities must remain strictly ordered under the day-count basis")
    result = np.exp(-_log_capitalization(rates, times, Compounding))
    return _curve_outputs(result, ends, nargout)


def _forward_curve(values, dates, settle, input_c, input_b, output_c, output_b, forward_to_zero, nargout):
    output_c = input_c if output_c is None else output_c
    input_c = output_c if input_c is None else input_c
    output_b = input_b if output_b is None else output_b
    input_b = output_b if input_b is None else input_b
    rates, start, maturities = _curve(values, dates, settle)
    input_times = _year_time(start, maturities, 0 if input_b is None else input_b)
    output_times = _year_time(start, maturities, 0 if output_b is None else output_b)
    if forward_to_zero:
        input_times = np.diff(input_times, prepend=0)
    else:
        output_times = np.diff(output_times, prepend=0)
    if np.any(input_times <= 0):
        raise ValueError("Maturities must remain strictly ordered under the day-count basis")
    log_factors = _log_capitalization(rates, input_times, 2 if input_c is None else input_c)
    cumulative = np.cumsum(log_factors) if forward_to_zero else np.diff(log_factors, prepend=0)
    result = _annualized(cumulative, output_times, 2 if output_c is None else output_c)
    return _curve_outputs(result, maturities, nargout)


def fwd2zero(ForwardRates, CurveDates, Settle, *, InputCompounding=None, InputBasis=None,
             OutputCompounding=None, OutputBasis=None, nargout=1):
    """Accumulate interval forward rates into zero yields on the maturity grid.

    Use ISO strings or serial day numbers. nargout=2 includes the
    maturities as serial days. Bases 0, 2, 3, 6, 9, 10 and 11 are available.

    Example: fwd2zero([.05, .06], ["2026-01-01", "2027-01-01"], "2025-01-01", InputBasis=3)
    """
    return _forward_curve(ForwardRates, CurveDates, Settle, InputCompounding, InputBasis,
                          OutputCompounding, OutputBasis, True, nargout)


def zero2fwd(ZeroRates, CurveDates, Settle, *, InputCompounding=None, InputBasis=None,
             OutputCompounding=None, OutputBasis=None, nargout=1):
    """Convert dated zero yields into implied forward rates for adjacent intervals.

    The first interval starts at Settle. nargout=2 includes maturities
    as serial days. Bases 0, 2, 3, 6, 9, 10 and 11 are available.

    Example: zero2fwd([.05, .06], ["2026-01-01", "2027-01-01"], "2025-01-01", InputBasis=3)
    """
    return _forward_curve(ZeroRates, CurveDates, Settle, InputCompounding, InputBasis,
                          OutputCompounding, OutputBasis, False, nargout)
