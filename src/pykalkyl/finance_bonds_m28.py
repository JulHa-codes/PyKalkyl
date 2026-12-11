"""Coupon bond, money-market, loan and tree pricing commands (M28)."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from .finance_dates_m28 import (
    _add_months, _basis, _dates, _days360, _DAYS_360, _from_ymd, _dim, _period, _serial, _shaped,
    _year_fraction, _ymd, _YEAR_DAYS, period_info, schedule,
)
from .statistical_learning import _outputs


def _num(value, name):
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf" or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite numeric values")
    return arr.astype(float)


def _reject(**extras):
    for name, value in extras.items():
        if value is not None:
            raise ValueError(f"{name} is not supported; only regular coupon schedules are available")


def _cashflows(rate, face, period, count):
    coupon = face * rate / period
    flows = np.full(count, coupon)
    flows[-1] += face
    return flows


def _bond_core(y, c, info, period, face):
    _, _, _, A, E, DSC, N = info
    f = float(period)
    w = DSC / E
    cpn = face * c / f
    flows = _cashflows(c, face, f, N)
    t = w + np.arange(N)
    accrued = cpn * A / E
    return flows, t, w, N, accrued


def _dirty(y, flows, t, w, N, f):
    if N == 1:
        return flows[0] / (1 + w * y / f)
    return float(np.sum(flows / (1 + y / f) ** t))


def _price_one(y, c, info, period, face):
    flows, t, w, N, accrued = _bond_core(y, c, info, period, face)
    return _dirty(y, flows, t, w, N, period) - accrued, accrued


def _prepared(first, rate_name, rate, settle, maturity, period, basis, eom, face):
    arrays = np.broadcast_arrays(_num(first, rate_name), _num(rate, "CouponRate"),
                                 _dates(settle, "Settle"), _dates(maturity, "Maturity"),
                                 _num(period, "Period"), _num(basis, "Basis"),
                                 _num(eom, "EndMonthRule"), _num(face, "Face"))
    return arrays


def _loop(arrays, fn, outputs=1):
    first, c, s, m, p, b, e, face = arrays
    out = [np.empty(first.shape) for _ in range(outputs)]
    for index in np.ndindex(first.shape):
        period, basis = _period(p[index]), _basis(b[index])
        if face[index] <= 0:
            raise ValueError("Face must be positive")
        info = period_info(s[index], m[index], period, basis, bool(e[index]))
        values = fn(first[index], c[index], info, period, face[index])
        values = values if outputs > 1 else (values,)
        for target, value in zip(out, values):
            target[index] = value
    return [_shaped(o) for o in out]


def bndprice(Yield, CouponRate, Settle, Maturity, Period=2, Basis=0, EndMonthRule=1,
             IssueDate=None, FirstCouponDate=None, LastCouponDate=None, StartDate=None,
             Face=100, *, nargout=1):
    """Price a fixed-rate coupon bond from its yield; also return accrued interest.

    Regular schedules only (no IssueDate, FirstCouponDate, LastCouponDate or StartDate). Dates are
    ISO strings or serial dates; nargout=2 adds the accrued interest.

    Example: bndprice(0.07, 0.05, "2020-03-15", "2025-01-31", 2, 0, 1, nargout=2)
    """
    _reject(IssueDate=IssueDate, FirstCouponDate=FirstCouponDate, LastCouponDate=LastCouponDate,
            StartDate=StartDate)
    arrays = _prepared(Yield, "Yield", CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face)
    price, accrued = _loop(arrays, lambda y, c, i, p, f: _price_one(y, c, i, p, f), 2)
    return _outputs(nargout, price, accrued)


def bndyield(Price, CouponRate, Settle, Maturity, Period=2, Basis=0, EndMonthRule=1,
             IssueDate=None, FirstCouponDate=None, LastCouponDate=None, StartDate=None, Face=100):
    """Return the yield to maturity of a coupon bond from its clean price.

    Regular schedules only. Solves the bndprice relation by a bracketed root search.

    Example: bndyield(95.5, 0.05, "2020-03-15", "2025-01-31")
    """
    _reject(IssueDate=IssueDate, FirstCouponDate=FirstCouponDate, LastCouponDate=LastCouponDate,
            StartDate=StartDate)
    arrays = _prepared(Price, "Price", CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face)

    def solve(price, c, info, period, face):
        if price <= 0:
            raise ValueError("Price must be positive")
        def gap(y):
            return _price_one(y, c, info, period, face)[0] - price
        lo, hi = -0.99 * period, 1.0
        while gap(hi) > 0 and hi < 1e4:
            hi *= 2
        if gap(lo) < 0 or gap(hi) > 0:
            return np.nan
        return brentq(gap, lo, hi, xtol=1e-14, rtol=1e-14)

    return _loop(arrays, solve)[0]


def _risk(y, c, info, period, face):
    flows, t, w, N, accrued = _bond_core(y, c, info, period, face)
    f = float(period)
    dirty = _dirty(y, flows, t, w, N, f)
    if N == 1:
        per = w
        mod = (w / f) / (1 + w * y / f)
        conv = 2 * (w / f) ** 2 / (1 + w * y / f) ** 2
        return mod, per / f, per, conv * f * f, conv
    pv = flows / (1 + y / f) ** t
    per = float(np.sum(t * pv) / dirty)
    year = per / f
    mod = year / (1 + y / f)
    per_conv = float(np.sum(flows * t * (t + 1) / (1 + y / f) ** (t + 2)) / dirty)
    return mod, year, per, per_conv, per_conv / f ** 2


def _yield_from_price(price, c, info, period, face):
    def gap(y):
        return _price_one(y, c, info, period, face)[0] - price
    lo, hi = -0.99 * period, 1.0
    while gap(hi) > 0 and hi < 1e4:
        hi *= 2
    if gap(lo) < 0 or gap(hi) > 0:
        raise ValueError("Price is outside the attainable range")
    return brentq(gap, lo, hi, xtol=1e-14, rtol=1e-14)


def _risk_args(value, name, kind, args):
    CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face = args
    arrays = _prepared(value, name, CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face)

    def run(first, c, info, period, face):
        y = first if kind == "yield" else _yield_from_price(first, c, info, period, face)
        return _risk(y, c, info, period, face)

    return _loop(arrays, run, 5)


def bnddurp(Price, CouponRate, Settle, Maturity, Period=2, Basis=0, EndMonthRule=1,
            IssueDate=None, FirstCouponDate=None, LastCouponDate=None, StartDate=None, Face=100,
            *, nargout=1):
    """Return modified, Macaulay (years) and periodic durations from a clean price.

    Regular schedules only. nargout=3 returns [ModDuration, YearDuration, PerDuration].

    Example: bnddurp(95.5, 0.05, "2020-03-15", "2025-01-31", nargout=3)
    """
    _reject(IssueDate=IssueDate, FirstCouponDate=FirstCouponDate, LastCouponDate=LastCouponDate,
            StartDate=StartDate)
    r = _risk_args(Price, "Price", "price", (CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face))
    return _outputs(nargout, r[0], r[1], r[2])


def bnddury(Yield, CouponRate, Settle, Maturity, Period=2, Basis=0, EndMonthRule=1,
            IssueDate=None, FirstCouponDate=None, LastCouponDate=None, StartDate=None, Face=100,
            *, nargout=1):
    """Return modified, Macaulay (years) and periodic durations from a yield.

    Regular schedules only. nargout=3 returns [ModDuration, YearDuration, PerDuration].

    Example: bnddury(0.07, 0.05, "2020-03-15", "2025-01-31", nargout=3)
    """
    _reject(IssueDate=IssueDate, FirstCouponDate=FirstCouponDate, LastCouponDate=LastCouponDate,
            StartDate=StartDate)
    r = _risk_args(Yield, "Yield", "yield", (CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face))
    return _outputs(nargout, r[0], r[1], r[2])


def bndconvp(Price, CouponRate, Settle, Maturity, Period=2, Basis=0, EndMonthRule=1,
             IssueDate=None, FirstCouponDate=None, LastCouponDate=None, StartDate=None, Face=100,
             *, nargout=1):
    """Return annual and periodic convexity of a coupon bond from its clean price.

    Regular schedules only. nargout=2 returns [YearConvexity, PerConvexity].

    Example: bndconvp(95.5, 0.05, "2020-03-15", "2025-01-31", nargout=2)
    """
    _reject(IssueDate=IssueDate, FirstCouponDate=FirstCouponDate, LastCouponDate=LastCouponDate,
            StartDate=StartDate)
    r = _risk_args(Price, "Price", "price", (CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face))
    return _outputs(nargout, r[4], r[3])


def bndconvy(Yield, CouponRate, Settle, Maturity, Period=2, Basis=0, EndMonthRule=1,
             IssueDate=None, FirstCouponDate=None, LastCouponDate=None, StartDate=None, Face=100,
             *, nargout=1):
    """Return annual and periodic convexity of a coupon bond from its yield.

    Regular schedules only. nargout=2 returns [YearConvexity, PerConvexity].

    Example: bndconvy(0.07, 0.05, "2020-03-15", "2025-01-31", nargout=2)
    """
    _reject(IssueDate=IssueDate, FirstCouponDate=FirstCouponDate, LastCouponDate=LastCouponDate,
            StartDate=StartDate)
    r = _risk_args(Yield, "Yield", "yield", (CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face))
    return _outputs(nargout, r[4], r[3])


def _cash_rows(CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face):
    arrays = _prepared(0.0, "Yield", CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face)
    if arrays[0].ndim > 1:
        raise ValueError("Supply scalar or vector bond inputs")
    n = max(arrays[0].size, 1)
    arrays = [np.atleast_1d(a) for a in arrays]
    rows = []
    for k in range(arrays[0].size):
        _, c, s, m, p, b, e, face = (a[k] for a in arrays)
        info = period_info(s, m, _period(p), _basis(b), bool(e))
        flows, t, w, N, accrued = _bond_core(0., c, info, _period(p), face)
        dates = np.r_[s, info[0][1:]]
        rows.append((np.r_[-accrued, flows], dates, np.r_[0., t]))
    width = max(len(r[0]) for r in rows)

    def pad(index):
        return np.vstack([np.r_[r[index], np.full(width - len(r[index]), np.nan)] for r in rows])

    return pad(0), pad(1), pad(2)


def cfamounts(CouponRate, Settle, Maturity, Period=2, Basis=0, EndMonthRule=1, *, Face=100, nargout=1):
    """Build coupon cash-flow amounts for bonds; the first entry is minus accrued interest.

    Rows are bonds, padded with NaN. nargout=3 adds serial dates and period time factors.

    Example: cfamounts(0.05, "2020-03-15", "2022-01-31", nargout=3)
    """
    amounts, dates, times = _cash_rows(CouponRate, Settle, Maturity, Period, Basis, EndMonthRule, Face)
    return _outputs(nargout, amounts, _serial(dates), times)


def cfdates(Settle, Maturity, Period=2, Basis=0, EndMonthRule=1):
    """Return settlement followed by the remaining coupon dates (serial dates, NaN padded).

    Regular schedules are generated backward from maturity.

    Example: cfdates("2020-03-15", "2022-01-31")
    """
    return _serial(_cash_rows(0., Settle, Maturity, Period, Basis, EndMonthRule, 100)[1])


def cftimes(Settle, Maturity, Period=2, Basis=0, EndMonthRule=1, *, nargout=1):
    """Return coupon-period time factors from settlement to each cash-flow date.

    nargout=2 also returns the cash-flow dates (serial, NaN padded).

    Example: cftimes("2020-03-15", "2022-01-31", nargout=2)
    """
    _, dates, times = _cash_rows(0., Settle, Maturity, Period, Basis, EndMonthRule, 100)
    return _outputs(nargout, times, _serial(dates))


def _acc_days(a, b, basis):
    if basis in _DAYS_360:
        return float(_days360(np.asarray(a), np.asarray(b), _DAYS_360[basis]))
    return float(b - a)


def acrubond(IssueDate, Settle, FirstCouponDate, Face, CouponRate, Period=2, Basis=0, EndMonthRule=1):
    """Return accrued interest of a fixed-coupon bond, including an irregular first period.

    Coupon dates run forward and backward from FirstCouponDate; accrual before the first coupon
    starts at the issue date.

    Example: acrubond("2020-01-15", "2020-03-15", "2020-07-31", 100, 0.05, 2)
    """
    arrays = np.broadcast_arrays(_dates(IssueDate), _dates(Settle), _dates(FirstCouponDate),
                                 _num(Face, "Face"), _num(CouponRate, "CouponRate"),
                                 _num(Period, "Period"), _num(Basis, "Basis"), _num(EndMonthRule, "EndMonthRule"))
    out = np.empty(arrays[0].shape)
    for index in np.ndindex(out.shape):
        issue, settle, first, face, rate, p, b, e = (a[index] for a in arrays)
        period, basis = _period(p), _basis(b)
        if not issue <= settle:
            raise ValueError("Settle must not precede IssueDate")
        step = 12 // period
        anchor = _ymd(np.asarray(int(first)))[2]
        eom = bool(e) and anchor == _dim(*_ymd(np.asarray(int(first)))[:2])

        def coupon(k):
            raw = _add_months(np.asarray(int(first)), step * k, False, anchor)
            if eom:
                y, m, _ = _ymd(raw)
                raw = _from_ymd(y, m, _dim(y, m))
            return float(raw)

        def length_of(lo, hi):
            if basis in (0, 8):
                return hi - lo
            return 360. / period if basis in _DAYS_360 else _YEAR_DAYS[basis] / period

        if settle <= first:
            fraction, k = 0.0, 0
            while coupon(k - 1) > issue:
                k -= 1
            # quasi-periods run from coupon(k-1) (<= issue) up to the first coupon
            for j in range(k - 1, 0):
                lo, hi = coupon(j), coupon(j + 1)
                start, stop = max(lo, issue), min(hi, settle)
                if stop > start:
                    fraction += _acc_days(start, stop, basis) / length_of(lo, hi)
        else:
            k = 0
            while coupon(k + 1) <= settle:
                k += 1
            prv, nxt = coupon(k), coupon(k + 1)
            fraction = _acc_days(prv, settle, basis) / length_of(prv, nxt)
        out[index] = face * rate / period * fraction
    return _shaped(out)


# ---- discount securities and bills ------------------------------------------------------

def _money(settle, maturity, basis):
    s, m = _dates(settle, "Settle"), _dates(maturity, "Maturity")
    s, m = np.broadcast_arrays(s, m)
    return s, m, _year_fraction(s, m, _basis(basis)), m - s


def prdisc(Settle, Maturity, Face, Discount, Basis=0):
    """Price a discount security from its bank-discount rate.

    Price = Face * (1 - Discount * yearfrac(Settle, Maturity, Basis)).

    Example: prdisc("2020-02-15", "2020-06-30", 100, 0.05, 2)
    """
    _, _, yf, _ = _money(Settle, Maturity, Basis)
    return _shaped(_num(Face, "Face") * (1 - _num(Discount, "Discount") * yf))


def ylddisc(Settle, Maturity, Face, Price, Basis=0):
    """Return the money-market yield of a discount security.

    Yield = (Face - Price) / Price / yearfrac(Settle, Maturity, Basis).

    Example: ylddisc("2020-02-15", "2020-06-30", 100, 98, 2)
    """
    _, _, yf, _ = _money(Settle, Maturity, Basis)
    price = _num(Price, "Price")
    return _shaped((_num(Face, "Face") - price) / price / yf)


def fvdisc(Settle, Maturity, Price, Discount, Basis=0):
    """Return the face value of a discount security from price and discount rate.

    Face = Price / (1 - Discount * yearfrac(Settle, Maturity, Basis)).

    Example: fvdisc("2020-02-15", "2020-06-30", 98, 0.05, 2)
    """
    _, _, yf, _ = _money(Settle, Maturity, Basis)
    return _shaped(_num(Price, "Price") / (1 - _num(Discount, "Discount") * yf))


def prmat(Settle, Maturity, Issue, IssueRate, Yield, Basis=0):
    """Price per 100 of a security that pays interest at maturity.

    Price = 100 (1 + IssueRate * yf(Issue, Maturity)) / (1 + Yield * yf(Settle, Maturity)).

    Example: prmat("2020-02-15", "2020-06-30", "2019-12-01", 0.06, 0.05, 2)
    """
    basis = _basis(Basis)
    _, m, yf_sm, _ = _money(Settle, Maturity, basis)
    yf_im = _year_fraction(_dates(Issue, "Issue"), m, basis)
    return _shaped(100 * (1 + _num(IssueRate, "IssueRate") * yf_im) / (1 + _num(Yield, "Yield") * yf_sm))


def yldmat(Settle, Maturity, Issue, Price, IssueRate, Basis=0):
    """Return the yield of a security that pays interest at maturity.

    Inverts prmat: Yield = (100 (1 + IssueRate * yf(Issue, Maturity)) / Price - 1) / yf(Settle, Maturity).

    Example: yldmat("2020-02-15", "2020-06-30", "2019-12-01", 100.3, 0.06, 2)
    """
    basis = _basis(Basis)
    _, m, yf_sm, _ = _money(Settle, Maturity, basis)
    yf_im = _year_fraction(_dates(Issue, "Issue"), m, basis)
    redemption = 100 * (1 + _num(IssueRate, "IssueRate") * yf_im)
    return _shaped((redemption / _num(Price, "Price") - 1) / yf_sm)


def _bill_days(settle, maturity):
    s, m, _, days = _money(settle, maturity, 0)
    if np.any(days <= 0):
        raise ValueError("Maturity must follow Settle")
    return days


def _bey_from_price(price, days):
    t = days / 365
    long = days > 182
    a = t / 2 - 0.25
    with np.errstate(divide="ignore", invalid="ignore"):
        simple = (100 - price) / price / t
        c = (price - 100) / price
        disc = np.sqrt(np.maximum(t * t - 4 * a * c, 0))
        quad = (-t + disc) / (2 * a)
    return np.where(long, quad, simple)


def tbillprice(Rate, Settle, Maturity):
    """Return the price per 100 of a Treasury bill from its discount rate.

    Price = 100 - Rate * 100 * days / 360 using actual days to maturity.

    Example: tbillprice(0.05, "2020-02-15", "2020-06-30")
    """
    days = _bill_days(Settle, Maturity)
    return _shaped(100 - _num(Rate, "Rate") * 100 * days / 360)


def tbillyield(Price, Settle, Maturity):
    """Return the bond-equivalent yield of a Treasury bill from its price.

    Bills beyond 182 days use the standard quadratic (semiannual compounding) correction.

    Example: tbillyield(98.5, "2020-02-15", "2020-06-30")
    """
    days = _bill_days(Settle, Maturity)
    return _shaped(_bey_from_price(_num(Price, "Price"), days))


def beytbill(Settle, Maturity, Discount):
    """Return the bond-equivalent yield of a Treasury bill from its discount rate.

    Converts the discount rate to a price and applies the tbillyield formula.

    Example: beytbill("2020-02-15", "2020-06-30", 0.05)
    """
    days = _bill_days(Settle, Maturity)
    price = 100 - _num(Discount, "Discount") * 100 * days / 360
    return _shaped(_bey_from_price(price, days))


def tbilldisc2yield(Discount, Settle, Maturity):
    """Convert a Treasury-bill discount rate to a bond-equivalent yield.

    Equivalent to beytbill with a different argument order.

    Example: tbilldisc2yield(0.05, "2020-02-15", "2020-06-30")
    """
    return beytbill(Settle, Maturity, Discount)


def tbillyield2disc(Yield, Settle, Maturity):
    """Convert a Treasury-bill bond-equivalent yield to a discount rate.

    Inverts the tbillyield formula, including the long-bill quadratic form.

    Example: tbillyield2disc(0.05, "2020-02-15", "2020-06-30")
    """
    days = _bill_days(Settle, Maturity)
    y = _num(Yield, "Yield")
    t = days / 365
    price = np.where(days > 182, 100 / ((1 + y / 2) * (1 + (t - 0.5) * y)), 100 / (1 + y * t))
    return _shaped((100 - price) * 360 / (100 * days))


# ---- loans and cash flows ---------------------------------------------------------------

def _scalar(value, name):
    arr = _num(value, name)
    if arr.size != 1:
        raise ValueError(f"{name} must be scalar")
    return float(arr.item())


def payper(Rate, NumPeriods, PresentValue, FutureValue=0, Due=0):
    """Return the level payment per period that amortizes a loan to a target balance.

    Payment = (PV - FV / (1+r)^n) * r / (1 - (1+r)^-n) for ordinary annuities; Due=1 divides by (1+r).

    Example: payper(0.01, 360, 200000)
    """
    arrays = np.broadcast_arrays(_num(Rate, "Rate"), _num(NumPeriods, "NumPeriods"),
                                 _num(PresentValue, "PresentValue"), _num(FutureValue, "FutureValue"),
                                 _num(Due, "Due"))
    r, n, pv, fv, due = arrays
    if np.any(n <= 0) or np.any((due != 0) & (due != 1)) or np.any(r <= -1):
        raise ValueError("Use positive NumPeriods, Rate > -1 and Due equal to 0 or 1")
    with np.errstate(divide="ignore", invalid="ignore"):
        growth = (1 + r) ** (-n)
        level = np.where(r == 0, (pv - fv) / n, (pv - fv * growth) * r / (1 - growth))
    return _shaped(level / (1 + r * due))


def amortize(Rate, NumPeriods, PresentValue, FutureValue=0, Due=0, *, nargout=1):
    """Return the principal-paid vector and optionally interest, balance and payment of a loan.

    Level payments in arrears (Due=0 only). nargout=4 returns [Principal, Interest, Balance, Payment]
    as column vectors plus the scalar payment.

    Example: amortize(0.01, 12, 1000, nargout=4)
    """
    if Due not in (0, False):
        raise ValueError("Only ordinary (Due=0) amortization is supported")
    r, n = _scalar(Rate, "Rate"), _scalar(NumPeriods, "NumPeriods")
    pv, fv = _scalar(PresentValue, "PresentValue"), _scalar(FutureValue, "FutureValue")
    if n < 1 or n != int(n):
        raise ValueError("NumPeriods must be a positive integer")
    n = int(n)
    pay = float(payper(r, n, pv, fv))
    balance, interest, principal, balances = pv, [], [], []
    for _ in range(n):
        i = balance * r
        p = pay - i
        balance -= p
        interest.append(i)
        principal.append(p)
        balances.append(balance)
    column = lambda v: np.asarray(v)[:, None]
    return _outputs(nargout, column(principal), column(interest), column(balances), pay)


def xirr(CashFlow, CFDates, Guess=0.1, **options):
    """Return the annual internal rate of return of irregularly dated cash flows.

    Solves sum(CF / (1+r)^((date-first)/365)) = 0; returns NaN when there is no sign change root.

    Example: xirr([-1000, 300, 400, 500], ["2020-01-01", "2020-06-01", "2020-12-01", "2021-06-01"])
    """
    if options:
        raise ValueError(f"Unsupported options: {', '.join(options)}")
    flows = _num(CashFlow, "CashFlow").ravel()
    days = _dates(CFDates, "CFDates").ravel()
    if flows.size != days.size or flows.size < 2:
        raise ValueError("Supply at least two cash flows with one date each")
    if not (np.any(flows > 0) and np.any(flows < 0)):
        return np.nan
    t = (days - days[0]) / 365

    def npv(r):
        return float(np.sum(flows / (1 + r) ** t))

    guess = _scalar(Guess, "Guess")
    lo, hi = -0.999999, max(guess, 1.0)
    while npv(hi) * npv(lo) > 0 and hi < 1e8:
        hi *= 4
    if npv(hi) * npv(lo) > 0:
        return np.nan
    return brentq(npv, lo, hi, xtol=1e-14, rtol=1e-14)


def dec2thirtytwo(DecimalPrice):
    """Convert decimal prices to thirty-second quotes (101.5 becomes 101.16).

    The fractional part is expressed in 32nds written after the decimal point.

    Example: dec2thirtytwo([101.5, 99.25])
    """
    p = _num(DecimalPrice, "DecimalPrice")
    whole = np.trunc(p)
    return _shaped(whole + np.round((p - whole) * 32, 10) / 100)


def thirtytwo2dec(QuotedPrice):
    """Convert thirty-second quotes (101.16 means 101 and 16/32) to decimal prices.

    Example: thirtytwo2dec([101.16, 99.08])
    """
    q = _num(QuotedPrice, "QuotedPrice")
    whole = np.trunc(q)
    return _shaped(whole + np.round((q - whole) * 100, 8) / 32)


# ---- Black model and binomial tree -------------------------------------------------------

def _black_inputs(price, strike, rate, time, vol):
    f, k, r, t, v = np.broadcast_arrays(*(_num(a, n) for a, n in zip(
        (price, strike, rate, time, vol), ("Price", "Strike", "Rate", "Time", "Volatility"))))
    if np.any((f <= 0) | (k <= 0) | (t < 0) | (v < 0)):
        raise ValueError("Price and Strike must be positive; Time and Volatility nonnegative")
    return f, k, r, t, v


def _black(f, k, r, t, v):
    width = v * np.sqrt(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.where(width > 0, (np.log(f / k) + width ** 2 / 2) / width, np.sign(np.log(f / k)) * np.inf)
        d2 = d1 - width
    d2 = np.where(width > 0, d2, d1)
    disc = np.exp(-r * t)
    call = disc * (f * ndtr(d1) - k * ndtr(d2))
    put = disc * (k * ndtr(-d2) - f * ndtr(-d1))
    return call, put


def blkprice(Price, Strike, Rate, Time, Volatility, *, nargout=1):
    """Price European futures options with Black's model.

    Price is the forward/futures price. nargout=2 returns [Call, Put].

    Example: blkprice(100, 95, 0.05, 0.5, 0.2, nargout=2)
    """
    call, put = _black(*_black_inputs(Price, Strike, Rate, Time, Volatility))
    return _outputs(nargout, _shaped(call), _shaped(put))


def blkimpv(Price, Strike, Rate, Time, Value, *, Limit=10, Tolerance=1e-8, Class="call"):
    """Return the implied Black-model volatility of futures options.

    Class is "call" or "put" (scalar or array). Prices outside the attainable range up to Limit give NaN.

    Example: blkimpv(100, 95, 0.05, 0.5, 8.5)
    """
    f, k, r, t, value = np.broadcast_arrays(*(_num(a, n) for a, n in zip(
        (Price, Strike, Rate, Time, Value), ("Price", "Strike", "Rate", "Time", "Value"))))
    cls = np.asarray(Class)
    labels = np.char.lower(cls.astype(str)) if cls.dtype.kind in "US" else np.where(cls.astype(bool), "call", "put")
    labels = np.broadcast_to(labels, f.shape)
    if np.any((labels != "call") & (labels != "put")):
        raise ValueError("Class must be 'call' or 'put'")
    out = np.full(f.shape, np.nan)
    for index in np.ndindex(f.shape):
        if t[index] <= 0:
            continue
        channel = 0 if labels[index] == "call" else 1

        def gap(vol):
            return float(_black(f[index], k[index], r[index], t[index], vol)[channel] - value[index])

        if gap(1e-12) <= 0 <= gap(Limit):
            out[index] = brentq(gap, 1e-12, Limit, xtol=Tolerance * 1e-3)
    return _shaped(out)


def binprice(Price, Strike, Rate, Time, Increment, Volatility, Flag, DividendRate=0, *, nargout=1):
    """Price an American option on a Cox-Ross-Rubinstein binomial tree.

    Flag is 1 for a call and 0 for a put. nargout=2 returns [AssetPrice, OptionValue] as
    (n+1)-by-(n+1) arrays: column j is time step j-1 and row i counts i-1 down-moves.

    Example: binprice(100, 95, 0.05, 1, 0.25, 0.2, 0, nargout=2)
    """
    s0, k, r, t, dt, vol, q = (_scalar(v, n) for v, n in zip(
        (Price, Strike, Rate, Time, Increment, Volatility, DividendRate),
        ("Price", "Strike", "Rate", "Time", "Increment", "Volatility", "DividendRate")))
    if Flag not in (0, 1, True, False):
        raise ValueError("Flag must be 1 (call) or 0 (put)")
    if min(s0, k, t, dt, vol) <= 0:
        raise ValueError("Price, Strike, Time, Increment and Volatility must be positive")
    steps = int(round(t / dt))
    if steps < 1 or abs(steps * dt - t) > 1e-8 * max(1, t):
        raise ValueError("Time must be a positive integer multiple of Increment")
    u = np.exp(vol * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 <= p <= 1:
        raise ValueError("Tree parameters admit arbitrage; reduce Increment or change inputs")
    discount = np.exp(-r * dt)
    j = np.arange(steps + 1)
    assets = np.zeros((steps + 1, steps + 1))
    for col in range(steps + 1):
        rows = np.arange(col + 1)
        assets[rows, col] = s0 * u ** (col - rows) * d ** rows
    sign = 1.0 if Flag in (1, True) else -1.0
    option = np.zeros_like(assets)
    option[: steps + 1, steps] = np.maximum(sign * (assets[: steps + 1, steps] - k), 0)
    for col in range(steps - 1, -1, -1):
        rows = np.arange(col + 1)
        cont = discount * (p * option[rows, col + 1] + (1 - p) * option[rows + 1, col + 1])
        option[rows, col] = np.maximum(cont, sign * (assets[rows, col] - k))
    return _outputs(nargout, assets, option)
