"""Zero-curve, par-yield, bootstrap and key-rate commands on regular coupon schedules (M32)."""

import numpy as np
from scipy.optimize import brentq

from .financial_rate_curves import _annualized, _curve, _log_capitalization, _year_time
from .geo_common_m32 import add_months, day_number, integer_choice, real, scalar, serial, shaped
from .statistical_learning import _outputs

_PERIODS = (1, 2, 3, 4, 6, 12)
_FREQS = (0, 1, 2, 3, 4, 6, 12, 365, -1)
_BASES = (0, 2, 3, 6, 9, 10, 11)


def _basis(value):
    return integer_choice(value, _BASES, "Basis")


def _grid(settle, maturity, period, eom=True):
    """Coupon dates after settlement (ascending) and the last coupon date on or before it."""
    step = 12 // period
    future, k = [], 0
    while True:
        day = add_months(maturity, -k * step, eom)
        if day <= settle:
            return day, future[::-1]
        future.append(day)
        k += 1
        if k > 5000:
            raise ValueError("Maturity is too far from settlement")


def _flows(settle, maturity, coupon, face, period, eom=True):
    """Return cash-flow ordinal days, amounts and accrued interest of a plain coupon bond."""
    if maturity <= settle:
        raise ValueError("Maturity must be after settlement")
    if face <= 0:
        raise ValueError("Face must be positive")
    if period == 0:
        return np.array([maturity]), np.array([face]), 0.0
    period = integer_choice(period, _PERIODS, "Period")
    prev, future = _grid(settle, maturity, period, eom)
    amounts = np.full(len(future), face * coupon / period)
    amounts[-1] += face
    accrued = face * coupon / period * (settle - prev) / (future[0] - prev)
    return np.array(future, dtype=float), amounts, accrued


def _frequency(value, name):
    return integer_choice(value, _FREQS, name)


def _pair(first, second, default, label):
    if first is None and second is None:
        return default, default
    return (second if first is None else first), (first if second is None else second)


def _node_time(start, days, basis):
    times = _year_time(start, np.asarray(days, dtype=float), basis)
    if np.any(times <= 0):
        raise ValueError("Dates must remain strictly after settlement under the chosen basis")
    return times


def _solve(function, low, high):
    try:
        return brentq(function, low, high, xtol=1e-14, rtol=1e-13, maxiter=300)
    except ValueError:
        raise ValueError("The input cannot be matched by a rate in the search range") from None


# ---- par yields ------------------------------------------------------------------------
def _continuous(rates, times, compounding):
    return _log_capitalization(rates, times, compounding) / times


def zero2pyld(ZeroRates, CurveDates, Settle, *, InputCompounding=None, InputBasis=None,
              OutputCompounding=None, OutputBasis=None, nargout=1):
    """Turn a dated zero curve into par coupon rates for bonds maturing on the curve dates.

    Coupons run backward from each node at the output frequency (1, 2, 3, 4, 6 or 12 per year) with equal
    accruals; zero rates are interpolated linearly between nodes. Returns ParRates and, with nargout=2, serial dates.

    Example: zero2pyld([0.02, 0.025, 0.03], ["2026-01-01", "2027-01-01", "2028-01-01"], "2025-01-01")
    """
    rates, start, ends = _curve(ZeroRates, CurveDates, Settle)
    if InputCompounding is None and OutputCompounding is None:
        in_c = out_c = 2
    else:
        if (OutputCompounding is None) and InputCompounding in (0, 365, -1):
            raise ValueError("Set OutputCompounding when InputCompounding is 0, 365 or -1")
        in_c, out_c = _pair(InputCompounding, OutputCompounding, 2, "Compounding")
    in_b, _ = _pair(InputBasis, OutputBasis, 0, "Basis")
    in_c, out_c = _frequency(in_c, "InputCompounding"), integer_choice(out_c, _PERIODS, "OutputCompounding")
    in_b = _basis(in_b)
    times = _node_time(start, ends, in_b)
    cont = _continuous(rates, times, in_c)
    par = np.empty(len(ends))
    for i, end in enumerate(ends):
        _, days = _grid(start, end, out_c)
        t = _node_time(start, days, in_b)
        d = np.exp(-np.interp(t, times, cont) * t)
        par[i] = out_c * (1 - d[-1]) / d.sum()
    return _outputs(nargout, par[:, None], serial(ends)[:, None])


def pyld2zero(ParRates, CurveDates, Settle, *, InputCompounding=None, InputBasis=None,
              OutputCompounding=None, OutputBasis=None, nargout=1):
    """Bootstrap zero yields from par coupon rates on a dated grid (inverse of zero2pyld).

    InputCompounding must be a coupon frequency (1, 2, 3, 4, 6 or 12). Zero rates are returned at OutputCompounding
    and OutputBasis; with nargout=2 the serial dates follow.

    Example: pyld2zero([0.02, 0.025, 0.03], ["2026-01-01", "2027-01-01", "2028-01-01"], "2025-01-01")
    """
    par, start, ends = _curve(ParRates, CurveDates, Settle)
    if InputCompounding is None and OutputCompounding is None:
        in_c = out_c = 2
    else:
        if InputCompounding is None and OutputCompounding in (0, 365, -1):
            raise ValueError("Set InputCompounding to a coupon frequency")
        in_c, out_c = _pair(InputCompounding, OutputCompounding, 2, "Compounding")
    _, out_b = _pair(InputBasis, OutputBasis, 0, "Basis")
    in_c, out_c = integer_choice(in_c, _PERIODS, "InputCompounding"), _frequency(out_c, "OutputCompounding")
    out_b = _basis(out_b)
    node_t, node_z = [], []
    for c, end in zip(par, ends):
        _, days = _grid(start, end, in_c)
        t = _node_time(start, days, out_b)

        def residual(z, c=c, t=t):
            zz = np.interp(t, node_t + [t[-1]], node_z + [z])
            d = np.exp(-zz * t)
            return c / in_c * d.sum() + d[-1] - 1

        node_z.append(_solve(residual, -0.9, 3.0))
        node_t.append(t[-1])
    times = np.array(node_t)
    zero = _annualized(np.array(node_z) * times, times, out_c)
    return _outputs(nargout, zero[:, None], serial(ends)[:, None])


# ---- zero curves from bond prices ----------------------------------------------------
def _bond_rows(bonds, settle):
    raw = list(bonds) if not isinstance(bonds, np.ndarray) else list(np.atleast_2d(bonds))
    if raw and not isinstance(raw[0], (list, tuple, np.ndarray)):
        raw = [raw]
    if not raw or any(not 2 <= len(r) <= 6 for r in raw):
        raise ValueError("Bonds needs 2 to 6 columns: Maturity, CouponRate, Face, Period, Basis, EndMonthRule")
    rows = []
    for row in raw:
        rest = [float(v) for v in row[1:]]
        values = rest + [None] * 5
        coupon = values[0]
        face = 100.0 if values[1] is None else values[1]
        period = 2 if values[2] is None else values[2]
        eom = 1 if values[4] is None else values[4]
        day = day_number(row[0], "Maturity")
        if not np.isfinite(coupon) or coupon < 0:
            raise ValueError("CouponRate must be a nonnegative decimal")
        if day <= settle:
            raise ValueError("Every maturity must be after Settle")
        rows.append((day, coupon, face, period, bool(eom)))
    return rows


def _bootstrap(rows, dirty_of, settle, compounding):
    order = sorted(range(len(rows)), key=lambda i: rows[i][0])
    unique_days, node_t, node_z = [], [], []
    solved = {}
    for index in order:
        day, coupon, face, period, eom = rows[index]
        days, amounts, accrued = _flows(settle, day, coupon, face, period, eom)
        t = _node_time(settle, days, 0)
        target = dirty_of(index, days, amounts, accrued)
        if target <= 0:
            raise ValueError("Prices must be positive")
        known_t = [t_ for d_, t_ in zip(unique_days, node_t) if d_ < day]
        known_z = [z_ for d_, z_ in zip(unique_days, node_z) if d_ < day]

        def residual(z):
            zz = np.interp(t, known_t + [t[-1]], known_z + [z])
            return float(np.sum(amounts * np.exp(-zz * t)) - target)

        solved.setdefault(day, []).append((_solve(residual, -0.9, 3.0), t[-1]))
        if index == order[-1] or rows[order[order.index(index) + 1]][0] != day:
            z_mean = float(np.mean([z for z, _ in solved[day]]))
            unique_days.append(day)
            node_t.append(solved[day][0][1])
            node_z.append(z_mean)
    ends = np.array(unique_days)
    times = np.array(node_t)
    rates = _annualized(np.array(node_z) * times, times, compounding)
    return rates, ends


def zbtprice(Bonds, Prices, Settle, OutputCompounding=2, *, nargout=1):
    """Bootstrap a zero curve from clean bond prices, one node per distinct maturity.

    Bonds rows are Maturity, CouponRate, Face (100), Period (2), Basis (accepted, act/act used), EndMonthRule (1).
    Zero rates are interpolated linearly in time between nodes; equal maturities are averaged. Returns ZeroRates and,
    with nargout=2, serial dates.

    Example: zbtprice([["2026-01-01", 0.0, 100], ["2027-01-01", 0.05, 100]], [97.5, 99.0], "2025-01-01")
    """
    settle = day_number(Settle, "Settle")
    rows = _bond_rows(Bonds, settle)
    prices = real(Prices, "Prices").ravel()
    if prices.size != len(rows):
        raise ValueError("Supply one price per bond")
    compounding = _frequency(OutputCompounding, "OutputCompounding")
    rates, ends = _bootstrap(rows, lambda i, d, a, acc: prices[i] + acc, settle, compounding)
    return _outputs(nargout, rates[:, None], serial(ends)[:, None])


def zbtyield(Bonds, Yields, Settle, OutputCompounding=2, *, nargout=1):
    """Bootstrap a zero curve from bond yields quoted with the bond's own coupon frequency.

    Same Bonds layout as zbtprice. Prices come from the periodic street-convention yield formula (Period 0 bonds
    use semiannual compounding on act/act time). Returns ZeroRates and, with nargout=2, serial dates.

    Example: zbtyield([["2026-01-01", 0.0, 100], ["2027-01-01", 0.05, 100]], [0.025, 0.05], "2025-01-01")
    """
    settle = day_number(Settle, "Settle")
    rows = _bond_rows(Bonds, settle)
    yields = real(Yields, "Yields").ravel()
    if yields.size != len(rows):
        raise ValueError("Supply one yield per bond")
    compounding = _frequency(OutputCompounding, "OutputCompounding")

    def dirty(i, days, amounts, accrued):
        y, period = yields[i], rows[i][3]
        if period == 0:
            t = _node_time(settle, days, 0)
            return float(np.sum(amounts / (1 + y / 2) ** (2 * t)))
        prev, _ = _grid(settle, rows[i][0], int(period), rows[i][4])
        w = (days[0] - settle) / (days[0] - prev)
        return float(np.sum(amounts / (1 + y / period) ** (w + np.arange(len(days)))))

    rates, ends = _bootstrap(rows, dirty, settle, compounding)
    return _outputs(nargout, rates[:, None], serial(ends)[:, None])


# ---- spread and key-rate duration ------------------------------------------------------------
def _spot(spot):
    raw = np.asarray(spot, dtype=object)
    if raw.ndim != 2 or raw.shape[1] != 2 or not raw.shape[0]:
        raise ValueError("SpotInfo must be an N-by-2 array of dates and zero rates")
    days = np.array([day_number(v, "Curve date") for v in raw[:, 0]])
    rates = real(raw[:, 1].astype(float), "Zero rates")
    if np.any(np.diff(days) <= 0):
        raise ValueError("Curve dates must increase")
    return days, rates


def bndspread(SpotInfo, Price, Coupon, Settle, Maturity, *, Period=2, Basis=0, EndMonthRule=1, Face=100):
    """Static spread over a spot curve, in basis points, that reprices a bond.

    SpotInfo is an N-by-2 array of [date, semiannual zero rate] (act/act); the spread is added to the interpolated
    semiannual rate before discounting. Price is clean. Period and Face are scalars; Price, Coupon and Maturity broadcast.

    Example: bndspread([["2026-01-01", 0.03], ["2030-01-01", 0.04]], 99.0, 0.045, "2025-01-01", "2029-01-01")
    """
    settle = day_number(Settle, "Settle")
    days, rates = _spot(SpotInfo)
    node_t = _node_time(settle, days, 0)
    price, coupon = np.broadcast_arrays(real(Price, "Price"), real(Coupon, "Coupon"))
    mats = np.asarray(Maturity, dtype=object)
    price, coupon, mats = np.broadcast_arrays(price, coupon, mats)
    face, period = scalar(Face, "Face"), Period
    out = np.empty(price.shape)
    for idx in np.ndindex(price.shape):
        cash_days, amounts, accrued = _flows(settle, day_number(mats[idx], "Maturity"), coupon[idx], face, period,
                                             bool(EndMonthRule))
        t = _node_time(settle, cash_days, 0)
        z = np.interp(t, node_t, rates)
        target = price[idx] + accrued

        def residual(s):
            return float(np.sum(amounts * (1 + (z + s) / 2) ** (-2 * t)) - target)

        out[idx] = 1e4 * _solve(residual, -0.5, 2.0)
    return shaped(out)


def bndkrdur(ZeroData, CouponRate, Settle, Maturity, *, ShiftValue=0.01, KeyRates=None, Period=2, Basis=0,
             EndMonthRule=1, Face=100, CurveCompounding=2, CurveBasis=0):
    """Key-rate durations of coupon bonds from bumped zero curves.

    ZeroData is [date, rate]. Each key rate is bumped up and down by ShiftValue with a hat-shaped (linear) profile
    that is flat beyond the outermost keys; the result is (PVdown - PVup) / (2 PV Shift), bonds by key rates.

    Example: bndkrdur([["2026-01-01", 0.03], ["2028-01-01", 0.035], ["2030-01-01", 0.04]], 0.05, "2025-01-01", "2030-01-01")
    """
    settle = day_number(Settle, "Settle")
    days, rates = _spot(ZeroData)
    comp, cbasis = _frequency(CurveCompounding, "CurveCompounding"), _basis(CurveBasis)
    shift = scalar(ShiftValue, "ShiftValue")
    if shift <= 0:
        raise ValueError("ShiftValue must be positive")
    node_t = _node_time(settle, days, cbasis)
    if KeyRates is None:
        key_t = node_t
    else:
        key_days = np.array([day_number(v, "Key rate date") for v in np.asarray(KeyRates, dtype=object).ravel()])
        key_t = _node_time(settle, key_days, cbasis)
        if np.any(np.diff(key_t) <= 0):
            raise ValueError("KeyRates must increase")
    coupon, mats = np.broadcast_arrays(real(CouponRate, "CouponRate"), np.asarray(Maturity, dtype=object))
    coupon, mats = np.atleast_1d(coupon), np.atleast_1d(mats)
    face = scalar(Face, "Face")
    result = np.zeros((coupon.size, key_t.size))

    def value(cash_t, amounts, bump):
        z = np.interp(cash_t, node_t, rates) + bump
        return float(np.sum(amounts * np.exp(-_log_capitalization(z, cash_t, comp))))

    for b in range(coupon.size):
        cash_days, amounts, _ = _flows(settle, day_number(mats.ravel()[b], "Maturity"), coupon.ravel()[b], face,
                                       Period, bool(EndMonthRule))
        t = _node_time(settle, cash_days, cbasis)
        pv = value(t, amounts, 0.0)
        for j in range(key_t.size):
            hat = np.interp(t, key_t, np.eye(key_t.size)[j])
            result[b, j] = (value(t, amounts, -shift * hat) - value(t, amounts, shift * hat)) / (2 * pv * shift)
    return shaped(result)


# ---- rate/discount conversions on time grids -------------------------------------------------
def _stub_count(settle, maturity, frequency, eom):
    step = 12 // frequency
    n = 0
    while add_months(settle, (n + 1) * step, eom) <= maturity:
        n += 1
    lower = add_months(settle, n * step, eom)
    upper = add_months(settle, (n + 1) * step, eom)
    return n + (maturity - lower) / (upper - lower)


def date2time(Settle, Maturity, Compounding=2, Basis=0, EndMonthRule=1, *, nargout=1):
    """Express maturities as elapsed compounding periods after settlement; also returns the frequency.

    Whole periods are counted with calendar-month stepping and the remainder is a day fraction of the next period.
    Compounding 365 gives day-based units, -1 gives years on the chosen basis.

    Example: date2time("2025-01-01", ["2025-07-01", "2026-01-01"])
    """
    settle = day_number(Settle, "Settle")
    freq = integer_choice(Compounding, (1, 2, 3, 4, 6, 12, 365, -1), "Compounding")
    basis = _basis(Basis)
    mats = np.atleast_1d(np.asarray(Maturity, dtype=object))
    days = np.array([day_number(v, "Maturity") for v in mats.ravel()])
    if np.any(days < settle):
        raise ValueError("Maturities must not precede Settle")
    if freq in (365, -1):
        years = _year_time(settle, days, basis)
        times = years * 365 if freq == 365 else years
    else:
        times = np.array([_stub_count(settle, d, freq, bool(EndMonthRule)) for d in days])
    times = times.reshape(mats.shape)
    out = shaped(times) if np.asarray(Maturity, dtype=object).ndim == 0 else times
    return _outputs(nargout, out, float(freq))


def time2date(Settle, Times, Compounding=2, Basis=0, EndMonthRule=1):
    """Convert elapsed compounding periods back into serial dates (rounded to whole days).

    Inverse of date2time for frequencies 1 to 12; for 365 and -1 the day count follows the basis.

    Example: time2date("2025-01-01", [1, 2])
    """
    settle = day_number(Settle, "Settle")
    freq = integer_choice(Compounding, (1, 2, 3, 4, 6, 12, 365, -1), "Compounding")
    basis = _basis(Basis)
    t = real(Times, "Times")
    if np.any(t < 0):
        raise ValueError("Times must be nonnegative")
    flat = t.ravel()
    if freq in (365, -1):
        per_day = float(_year_time(settle, np.array([settle + 1.0]), basis)[0]) * (365 if freq == 365 else 1)
        days = settle + np.round(flat / per_day)
    else:
        step, eom, days = 12 // freq, bool(EndMonthRule), []
        for value in flat:
            n = int(np.floor(value))
            lower, upper = add_months(settle, n * step, eom), add_months(settle, (n + 1) * step, eom)
            days.append(lower + np.round((value - n) * (upper - lower)))
        days = np.array(days)
    return shaped(serial(days).reshape(t.shape))


def _grid_times(valuation, ends, starts, compounding, basis, eom):
    def to_time(values):
        arr = np.atleast_1d(np.asarray(values, dtype=object))
        days = np.array([day_number(v, "Date") for v in arr.ravel()])
        if compounding in (0, -1):
            return _year_time(valuation, days, basis) if np.any(days > valuation) else np.zeros(days.shape)
        return np.asarray(date2time(valuation + 366, arr.ravel().tolist(), compounding, basis, eom, nargout=1), float)

    t_end = to_time(ends)
    t_start = np.zeros_like(t_end) if starts is None or np.size(starts) == 0 else to_time(starts)
    return t_end, t_start


def _times_input(ends, starts):
    t_end = real(ends, "EndTimes").ravel()
    t_start = np.zeros_like(t_end) if starts is None or np.size(starts) == 0 else real(starts, "StartTimes").ravel()
    if t_start.size == 1:
        t_start = np.full_like(t_end, t_start[0])
    return t_end, t_start


def _rate_inputs(Compounding, Rates, EndTimes, StartTimes, ValuationDate, Basis, EndMonthRule, label):
    comp = integer_choice(Compounding, _FREQS, "Compounding")
    basis = _basis(Basis)
    values = real(Rates, label)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2:
        raise ValueError(f"{label} must be a vector or matrix")
    if ValuationDate is None:
        t_end, t_start = _times_input(EndTimes, StartTimes)
    else:
        t_end, t_start = _grid_times(day_number(ValuationDate, "ValuationDate"), EndTimes, StartTimes, comp, basis,
                                     bool(EndMonthRule))
    if t_end.size != values.shape[0] or t_start.size != t_end.size:
        raise ValueError("EndTimes, StartTimes and the rate rows must have equal length")
    if np.any(t_end < t_start):
        raise ValueError("EndTimes must not precede StartTimes")
    return comp, values, t_end, t_start


def rate2disc(Compounding, Rates, EndTimes, StartTimes=None, ValuationDate=None, Basis=0, EndMonthRule=1, *,
              nargout=1):
    """Convert zero rates to discount factors between StartTimes and EndTimes.

    Without ValuationDate the times are periodic units (years for compounding 0 and -1); with it they are dates
    and are converted by date2time. Rates is points by curves. nargout=3 also returns end and start times.

    Example: rate2disc(2, [0.04, 0.05], [1, 2])
    """
    comp, rates, t_end, t_start = _rate_inputs(Compounding, Rates, EndTimes, StartTimes, ValuationDate, Basis,
                                               EndMonthRule, "Rates")
    t = (t_end - t_start)[:, None]
    if comp == 0:
        disc = 1 / (1 + rates * t)
    elif comp == -1:
        disc = np.exp(-rates * t)
    else:
        disc = (1 + rates / comp) ** (-t)
    return _outputs(nargout, disc, t_end[:, None], t_start[:, None])


def disc2rate(Compounding, Disc, EndTimes, StartTimes=None, ValuationDate=None, Basis=0, EndMonthRule=1, *,
              nargout=1):
    """Convert discount factors between StartTimes and EndTimes into zero rates (inverse of rate2disc).

    Same time conventions as rate2disc; zero-length intervals are rejected. nargout=3 also returns end and start times.

    Example: disc2rate(2, [0.96, 0.9], [1, 2])
    """
    comp, disc, t_end, t_start = _rate_inputs(Compounding, Disc, EndTimes, StartTimes, ValuationDate, Basis,
                                              EndMonthRule, "Disc")
    if np.any(disc <= 0):
        raise ValueError("Discount factors must be positive")
    t = (t_end - t_start)[:, None]
    if np.any(t <= 0):
        raise ValueError("Each interval needs a positive length")
    if comp == 0:
        rates = (1 / disc - 1) / t
    elif comp == -1:
        rates = -np.log(disc) / t
    else:
        rates = comp * (disc ** (-1 / t) - 1)
    return _outputs(nargout, rates, t_end[:, None], t_start[:, None])


def numeric_curves_m32():
    return (zero2pyld, pyld2zero, zbtprice, zbtyield, bndspread, bndkrdur,
            date2time, time2date, rate2disc, disc2rate)
