"""Day counts, year fractions, business days and coupon schedules (M28)."""

import calendar
from datetime import date

import numpy as np

from .financial_cashflows import _date_number

_DAYS_360 = {1: "sia", 4: "psa", 5: "isda", 6: "european", 11: "european"}
_ACT = (0, 2, 3, 7, 8, 9, 10, 12)
_YEAR_DAYS = {2: 360, 9: 360, 3: 365, 7: 365, 10: 365, 12: 365}


def _dates(value, name="Dates"):
    """Return proleptic ordinal day numbers as a float array."""
    raw = np.asarray(value, dtype=object)
    try:
        result = np.array([_date_number(v) for v in raw.ravel()], dtype=float)
    except (ValueError, TypeError):
        raise ValueError(f"{name} must be ISO date strings, mm/dd/yyyy strings or finite serial dates") from None
    return np.floor(result.reshape(raw.shape) + 1e-9)


def _serial(ordinals):
    out = np.asarray(ordinals, dtype=float) + 366
    return out[()] if out.ndim == 0 else out


def _ymd(ordinal):
    days = np.asarray(ordinal, dtype="int64") - 719163
    stamp = days.astype("datetime64[D]")
    months = stamp.astype("datetime64[M]")
    years = stamp.astype("datetime64[Y]")
    y = years.astype(int) + 1970
    m = (months - years.astype("datetime64[M]")).astype(int) + 1
    d = (stamp - months.astype("datetime64[D]")).astype(int) + 1
    return y, m, d


def _from_ymd(y, m, d):
    stamp = (np.asarray(y, dtype="int64") - 1970).astype("datetime64[Y]").astype("datetime64[M]")
    stamp = stamp + (np.asarray(m, dtype="int64") - 1).astype("timedelta64[M]")
    stamp = stamp.astype("datetime64[D]") + (np.asarray(d, dtype="int64") - 1).astype("timedelta64[D]")
    return stamp.astype("int64") + 719163


def _dim(y, m):
    return np.vectorize(lambda a, b: calendar.monthrange(int(a), int(b))[1], otypes=[int])(y, m)


def _basis(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer, float, np.floating)):
        raise ValueError("Basis must be an integer from 0 to 12")
    basis = int(value)
    if basis != value or not 0 <= basis <= 12:
        raise ValueError("Basis must be an integer from 0 to 12")
    return basis


def _days360(d1, d2, kind):
    y1, m1, a = _ymd(d1)
    y2, m2, b = _ymd(d2)
    y1, m1, a, y2, m2, b = np.broadcast_arrays(y1, m1, a, y2, m2, b)
    a, b = a.copy(), b.copy()
    last1 = (m1 == 2) & (a == _dim(y1, m1))
    last2 = (m2 == 2) & (b == _dim(y2, m2))
    if kind == "sia":
        b[last1 & last2] = 30
        a[last1] = 30
        b[(b == 31) & (a >= 30)] = 30
        a[a == 31] = 30
    elif kind == "psa":
        a[last1] = 30
        b[(b == 31) & (a >= 30)] = 30
        a[a == 31] = 30
    elif kind == "isda":
        a[a == 31] = 30
        b[(b == 31) & (a == 30)] = 30
    else:
        a[a == 31] = 30
        b[b == 31] = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (b - a)


def _count(d1, d2, basis):
    """Day count under the basis rules (signed)."""
    if basis in _DAYS_360:
        return _days360(d1, d2, _DAYS_360[basis]).astype(float)
    return d2 - d1


def _leap_days(y):
    y = np.asarray(y)
    return np.where(((y % 4 == 0) & (y % 100 != 0)) | (y % 400 == 0), 366., 365.)


def _act_act(d1, d2):
    d1, d2 = np.broadcast_arrays(d1, d2)
    sign = np.where(d2 < d1, -1., 1.)
    lo, hi = np.minimum(d1, d2), np.maximum(d1, d2)
    y1, _, _ = _ymd(lo)
    y2, _, _ = _ymd(hi)
    start_next = _from_ymd(y1 + 1, np.ones_like(y1), np.ones_like(y1))
    end_start = _from_ymd(y2, np.ones_like(y2), np.ones_like(y2))
    same = lo.astype(float) * 0 + (hi - lo) / _leap_days(y1)
    split = ((start_next - lo) / _leap_days(y1) + (y2 - y1 - 1)
             + (hi - end_start) / _leap_days(y2))
    return sign * np.where(y1 == y2, same, split)


def _year_fraction(d1, d2, basis):
    if basis in (0, 8):
        return _act_act(d1, d2)
    if basis in _YEAR_DAYS:
        return (d2 - d1) / _YEAR_DAYS[basis]
    return _count(d1, d2, basis) / 360


def _shaped(array):
    array = np.asarray(array)
    return array[()] if array.ndim == 0 else array


def _two(d1, d2):
    return np.broadcast_arrays(_dates(d1, "StartDate"), _dates(d2, "EndDate"))


def days360(StartDate, EndDate):
    """Count days between dates on a 30/360 calendar (SIA convention).

    Dates are ISO strings, mm/dd/yyyy strings or serial date numbers.

    Example: days360("2020-01-31", "2020-03-31")
    """
    a, b = _two(StartDate, EndDate)
    return _shaped(_days360(a, b, "sia"))


def days360e(StartDate, EndDate):
    """Count days between dates on a European 30E/360 calendar.

    Dates are ISO strings, mm/dd/yyyy strings or serial date numbers.

    Example: days360e("2020-01-31", "2020-03-31")
    """
    a, b = _two(StartDate, EndDate)
    return _shaped(_days360(a, b, "european"))


def days360isda(StartDate, EndDate):
    """Count days between dates on a 30/360 calendar (ISDA convention).

    Dates are ISO strings, mm/dd/yyyy strings or serial date numbers.

    Example: days360isda("2020-01-31", "2020-03-31")
    """
    a, b = _two(StartDate, EndDate)
    return _shaped(_days360(a, b, "isda"))


def days360psa(StartDate, EndDate):
    """Count days between dates on a 30/360 calendar (PSA convention).

    Dates are ISO strings, mm/dd/yyyy strings or serial date numbers.

    Example: days360psa("2020-02-29", "2020-03-31")
    """
    a, b = _two(StartDate, EndDate)
    return _shaped(_days360(a, b, "psa"))


def days365(StartDate, EndDate):
    """Count days between dates on a 365-day year that ignores leap days.

    Dates are ISO strings, mm/dd/yyyy strings or serial date numbers.

    Example: days365("2020-02-01", "2020-03-01")
    """
    a, b = _two(StartDate, EndDate)
    cumulative = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])

    def position(day):
        y, m, d = _ymd(day)
        d = np.where((m == 2) & (d == 29), 28, d)
        return 365 * y + cumulative[m - 1] + d

    return _shaped(position(b) - position(a))


def daysact(StartDate, EndDate=None):
    """Count actual days between two dates, or from a date to the current day.

    Dates are ISO strings, mm/dd/yyyy strings or serial date numbers.

    Example: daysact("2020-01-01", "2020-03-01")
    """
    if EndDate is None:
        EndDate = date.today().isoformat()
    a, b = _two(StartDate, EndDate)
    return _shaped(b - a)


def daysdif(StartDate, EndDate, Basis=0):
    """Count days between dates using a day-count basis (0-12 except business-day bases).

    Bases 1, 4, 5, 6 and 11 are 30/360 variants; the rest count actual days.

    Example: daysdif("2020-01-31", "2020-03-31", 1)
    """
    a, b = _two(StartDate, EndDate)
    return _shaped(_count(a, b, _basis(Basis)))


def yearfrac(StartDate, EndDate, Basis=0):
    """Return the fraction of a year between two dates for a day-count basis.

    Basis 0 and 8 split actual/actual by calendar year; 2/9 use act/360; 3/7/10/12 use act/365;
    1, 4, 5, 6 and 11 use their 30/360 variants.

    Example: yearfrac("2020-01-01", "2020-07-01", 2)
    """
    a, b = _two(StartDate, EndDate)
    return _shaped(_year_fraction(a, b, _basis(Basis)))


def yeardays(Year, Basis=0):
    """Return the number of days in a year for a day-count basis.

    Actual/actual bases return 365 or 366 by year; others return 360 or 365.

    Example: yeardays(2000, 0)
    """
    year = np.asarray(Year)
    if year.dtype.kind not in "iuf" or not np.all(np.isfinite(year)):
        raise ValueError("Year must be numeric")
    basis = _basis(Basis)
    if basis in (0, 8):
        return _shaped(_leap_days(year))
    return _shaped(np.full(year.shape, float(_YEAR_DAYS.get(basis, 360))))


def _add_months(ordinal, months, eom=False, anchor_day=None):
    y, m, d = _ymd(ordinal)
    total = y * 12 + (m - 1) + months
    ny, nm = total // 12, total % 12 + 1
    limit = _dim(ny, nm)
    day = np.minimum(d if anchor_day is None else anchor_day, limit)
    if eom:
        day = np.where(d == _dim(y, m), limit, day)
    return _from_ymd(ny, nm, day)


def daysadd(StartDate, NumDays, Basis=0):
    """Add days to dates on an actual or 30/360 calendar.

    Bases 1, 4, 5, 6 and 11 move on a 30-day-month calendar; actual bases add plain days.
    The 365-day bases that ignore leap days are not supported.

    Example: daysadd("2020-01-30", 30, 1)
    """
    basis = _basis(Basis)
    start = _dates(StartDate, "StartDate")
    n = np.asarray(NumDays)
    if n.dtype.kind not in "iuf" or not np.all(np.isfinite(n)) or np.any(n != np.round(n)):
        raise ValueError("NumDays must contain integers")
    if basis in (3, 7, 10, 12):
        raise ValueError("365-day bases that skip leap days are not supported")
    start, n = np.broadcast_arrays(start, n)
    if basis in _DAYS_360:
        y, m, d = _ymd(start)
        d = np.where(d == 31, 30, d)
        total = y * 360 + (m - 1) * 30 + (d - 1) + n.astype(int)
        ny, rest = total // 360, total % 360
        nm, nd = rest // 30 + 1, rest % 30 + 1
        result = _from_ymd(ny, nm, np.minimum(nd, _dim(ny, nm)))
    else:
        result = start + n
    return _serial(result)


def _weekend(weekend):
    if weekend is None:
        return np.array([1, 0, 0, 0, 0, 0, 1], dtype=bool)
    flags = np.asarray(weekend)
    if flags.size != 7 or flags.dtype.kind not in "biuf" or np.any((flags != 0) & (flags != 1)):
        raise ValueError("Weekend must be a length-7 vector of 0 and 1, starting with Sunday")
    if flags.all():
        raise ValueError("Weekend cannot mark every day of the week")
    return flags.ravel().astype(bool)


def _holidays(holidays):
    if holidays is None or np.size(holidays) == 0:
        return np.array([])
    return np.unique(_dates(holidays, "Holidays").ravel())


def _is_business(ordinal, holidays, weekend):
    ordinal = np.asarray(ordinal)
    weekday = (ordinal.astype(int) % 7)  # ordinal 1 = Monday 0001-01-01
    sunday_first = (weekday) % 7  # ordinal % 7: 0 -> Sunday, 1 -> Monday ...
    return ~(weekend[sunday_first] | np.isin(ordinal, holidays))


def isbusday(Dates, Holidays=None, Weekend=None):
    """Test whether dates are business days (not weekend or listed holidays).

    Weekend is a length-7 vector from Sunday; the default is Saturday and Sunday. Holidays
    default to none (no built-in exchange calendar).

    Example: isbusday(["2020-01-03", "2020-01-04"])
    """
    d = _dates(Dates)
    return _shaped(_is_business(d, _holidays(Holidays), _weekend(Weekend)))


def _step(ordinal, direction, holidays, weekend):
    moved = np.asarray(ordinal, dtype=float).copy()
    for index in np.ndindex(moved.shape):
        day = moved[index] + direction
        while not _is_business(day, holidays, weekend):
            day += direction
        moved[index] = day
    return moved


def busdate(Date, Direction=1, Holiday=None, Weekend=None):
    """Return the next (Direction=1) or previous (Direction=-1) business date.

    The result is strictly after or before the input. Holidays default to none.

    Example: busdate("2020-01-03")
    """
    if Direction not in (1, -1):
        raise ValueError("Direction must be 1 or -1")
    return _serial(_step(_dates(Date), Direction, _holidays(Holiday), _weekend(Weekend)))


def fbusdate(Year, Month, Holiday=None, Weekend=None):
    """Return the first business date of each given month.

    Holidays default to none.

    Example: fbusdate(2020, 8)
    """
    year, month = np.broadcast_arrays(np.asarray(Year), np.asarray(Month))
    if np.any(month < 1) | np.any(month > 12):
        raise ValueError("Month must be between 1 and 12")
    first = _from_ymd(year, month, np.ones_like(month)).astype(float)
    hol, wk = _holidays(Holiday), _weekend(Weekend)
    return _serial(_step(first - 1, 1, hol, wk))


def lbusdate(Year, Month, Holiday=None, Weekend=None):
    """Return the last business date of each given month.

    Holidays default to none.

    Example: lbusdate(2020, 8)
    """
    year, month = np.broadcast_arrays(np.asarray(Year), np.asarray(Month))
    if np.any(month < 1) | np.any(month > 12):
        raise ValueError("Month must be between 1 and 12")
    after = _from_ymd(year, month, _dim(year, month)).astype(float)
    return _serial(_step(after + 1, -1, _holidays(Holiday), _weekend(Weekend)))


def busdays(StartDate, EndDate, BDMode="daily", Holiday=None, Weekend=None):
    """List business dates between two dates (inclusive) as a column vector.

    BDMode is daily, weekly, monthly, quarterly, semiannual or annual; periodic modes keep
    the last business date of each period. Holidays default to none.

    Example: busdays("2020-01-01", "2020-01-10")
    """
    start, end = _dates(StartDate), _dates(EndDate)
    if start.size != 1 or end.size != 1:
        raise ValueError("Supply scalar start and end dates")
    mode = {"daily": 1, "d": 1, "weekly": 2, "w": 2, "monthly": 3, "m": 3, "quarterly": 4, "q": 4,
            "semiannual": 5, "s": 5, "annual": 6, "a": 6}.get(str(BDMode).lower())
    if mode is None:
        raise ValueError("BDMode must be daily, weekly, monthly, quarterly, semiannual or annual")
    s, e = int(start.item()), int(end.item())
    if e < s:
        raise ValueError("EndDate must not precede StartDate")
    days = np.arange(s, e + 1, dtype=float)
    days = days[_is_business(days, _holidays(Holiday), _weekend(Weekend))]
    if mode > 1 and days.size:
        y, m, d = _ymd(days)
        if mode == 2:
            key = days.astype(int) // 7
        else:
            key = y * 12 + (m - 1) // {3: 1, 4: 3, 5: 6, 6: 12}[mode]
        last = np.r_[key[1:] != key[:-1], True]
        days = days[last]
    return _serial(days)[:, None]


def datemnth(StartDate, NumberMonths, DayFlag=0, Basis=0, EndMonthRule=1):
    """Add whole months to dates, clamping the day to the month length.

    EndMonthRule=1 keeps month-end dates at month end; DayFlag and Basis are accepted for
    compatibility but only the calendar-day (DayFlag=0) form is supported.

    Example: datemnth("2020-01-31", 1)
    """
    if DayFlag not in (0, False):
        raise ValueError("Only DayFlag=0 (calendar days) is supported")
    _basis(Basis)
    start = _dates(StartDate, "StartDate")
    months = np.asarray(NumberMonths)
    if months.dtype.kind not in "iuf" or np.any(months != np.round(months)):
        raise ValueError("NumberMonths must contain integers")
    start, months = np.broadcast_arrays(start, months)
    return _serial(_add_months(start, months.astype(int), bool(EndMonthRule)))


def thirdwednesday(Month, Year):
    """Return the date of the third Wednesday of each given month.

    Month and year are numeric; the result is a serial date number.

    Example: thirdwednesday(3, 2020)
    """
    month, year = np.broadcast_arrays(np.asarray(Month), np.asarray(Year))
    if np.any(month < 1) | np.any(month > 12):
        raise ValueError("Month must be between 1 and 12")
    first = _from_ymd(year, month, np.ones_like(month))
    # ordinal % 7 == 3 identifies Wednesday (0 is Sunday).
    offset = (3 - first % 7) % 7
    return _serial(first + offset + 14)


def datewrkdy(StartDate, NumberDays, Holidays=None, Weekend=None):
    """Move dates forward or backward by a number of business days.

    Holidays default to none.

    Example: datewrkdy("2020-01-03", 3)
    """
    start = _dates(StartDate)
    n = np.asarray(NumberDays)
    if n.dtype.kind not in "iuf" or np.any(n != np.round(n)):
        raise ValueError("NumberDays must contain integers")
    start, n = np.broadcast_arrays(start, n)
    hol, wk = _holidays(Holidays), _weekend(Weekend)
    out = start.astype(float).copy()
    for index in np.ndindex(out.shape):
        count, direction = abs(int(n[index])), 1 if n[index] >= 0 else -1
        day = out[index]
        for _ in range(count):
            day = _step(np.asarray(day), direction, hol, wk)[()]
        out[index] = day
    return _serial(out)


# ---- coupon schedules ------------------------------------------------------------------

def _period(value):
    if value not in (1, 2, 3, 4, 6, 12):
        raise ValueError("Period must be 1, 2, 3, 4, 6 or 12")
    return int(value)


def schedule(settle, maturity, period, eom=True):
    """Coupon ordinals from the previous coupon date (<= settle) through maturity."""
    if maturity <= settle:
        raise ValueError("Maturity must be after settlement")
    step = 12 // period
    maturity = np.asarray(int(maturity))
    anchor_day = _ymd(maturity)[2]
    is_eom = bool(eom) and bool(anchor_day == _dim(*_ymd(maturity)[:2]))
    k = 0
    dates = [int(maturity)]
    while dates[-1] > settle:
        k += 1
        raw = _add_months(maturity, -step * k, False, anchor_day)
        if is_eom:
            y, m, _ = _ymd(raw)
            raw = _from_ymd(y, m, _dim(y, m))
        dates.append(int(raw))
    return np.array(dates[::-1], dtype=float)


def period_info(settle, maturity, period, basis, eom=True):
    """Return (dates, pcd, ncd, A, E, DSC, N) for a regular coupon schedule."""
    dates = schedule(settle, maturity, period, eom)
    pcd, ncd = dates[0], dates[1]
    if basis in (0, 8):
        E = ncd - pcd
        A = settle - pcd
        DSC = ncd - settle
    elif basis in _DAYS_360:
        kind = _DAYS_360[basis]
        E = 360. / period
        A = float(_days360(np.asarray(pcd), np.asarray(settle), kind))
        DSC = float(_days360(np.asarray(settle), np.asarray(ncd), kind))
    else:
        E = _YEAR_DAYS[basis] / period
        A, DSC = settle - pcd, ncd - settle
    return dates, pcd, ncd, float(A), float(E), float(DSC), len(dates) - 1


def coupon_inputs(settle, maturity, period, basis, eom, *extra):
    s = _dates(settle, "Settle")
    m = _dates(maturity, "Maturity")
    arrays = np.broadcast_arrays(s, m, np.asarray(period), np.asarray(basis), np.asarray(eom), *extra)
    return arrays


def _coupon_map(settle, maturity, period, basis, eom, fn):
    s, m, p, b, e = coupon_inputs(settle, maturity, period, basis, eom)
    out = np.empty(s.shape)
    for index in np.ndindex(s.shape):
        info = period_info(s[index], m[index], _period(p[index]), _basis(b[index]), bool(e[index]))
        out[index] = fn(info)
    return out


def cpncount(Settle, Maturity, Period=2, Basis=0, EndMonthRule=1):
    """Count the coupons payable between settlement and maturity.

    Regular schedules are generated backward from maturity.

    Example: cpncount("2020-03-15", "2022-01-31", 2)
    """
    return _shaped(_coupon_map(Settle, Maturity, Period, Basis, EndMonthRule, lambda i: float(i[6])))


def cpndaten(Settle, Maturity, Period=2, Basis=0, EndMonthRule=1):
    """Return the next coupon date after settlement as a serial date.

    Regular schedules are generated backward from maturity.

    Example: cpndaten("2020-03-15", "2022-01-31", 2)
    """
    return _shaped(_serial(_coupon_map(Settle, Maturity, Period, Basis, EndMonthRule, lambda i: i[2])))


def cpndatep(Settle, Maturity, Period=2, Basis=0, EndMonthRule=1):
    """Return the previous coupon date on or before settlement as a serial date.

    Regular schedules are generated backward from maturity.

    Example: cpndatep("2020-03-15", "2022-01-31", 2)
    """
    return _shaped(_serial(_coupon_map(Settle, Maturity, Period, Basis, EndMonthRule, lambda i: i[1])))


def cpndaysn(Settle, Maturity, Period=2, Basis=0, EndMonthRule=1):
    """Count days from settlement to the next coupon date under the basis.

    Regular schedules are generated backward from maturity.

    Example: cpndaysn("2020-03-15", "2022-01-31", 2, 1)
    """
    return _shaped(_coupon_map(Settle, Maturity, Period, Basis, EndMonthRule, lambda i: i[5]))


def cpndaysp(Settle, Maturity, Period=2, Basis=0, EndMonthRule=1):
    """Count days from the previous coupon date to settlement under the basis.

    Regular schedules are generated backward from maturity.

    Example: cpndaysp("2020-03-15", "2022-01-31", 2, 1)
    """
    return _shaped(_coupon_map(Settle, Maturity, Period, Basis, EndMonthRule, lambda i: i[3]))


def cpnpersz(Settle, Maturity, Period=2, Basis=0, EndMonthRule=1):
    """Return the days in the coupon period containing settlement under the basis.

    Actual/actual uses real days; 360 and 365 bases use basis-length/Period.

    Example: cpnpersz("2020-03-15", "2022-01-31", 2, 1)
    """
    return _shaped(_coupon_map(Settle, Maturity, Period, Basis, EndMonthRule, lambda i: i[4]))
