"""Interest-rate curves as dicts, caps/floors/swaptions, parametric curve fits and cash-flow analytics (M34).

A curve is a dict created by IRDataCurve or by the fit functions. Times are year fractions measured from the
valuation date; internally every curve is a continuously compounded zero curve.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares, minimize_scalar
from scipy.special import ndtr

from .finance_util_m34 import choice, real, scalar, shaped, vector

_COMPOUNDING = (-1, 1, 2, 3, 4, 6, 12)
_METHODS = ("linear", "logdf", "pchip")


def _comp(value, name="Compounding"):
    number = scalar(value, name)
    if number != int(number) or int(number) not in _COMPOUNDING:
        raise ValueError(f"{name} must be -1 (continuous) or one of 1, 2, 3, 4, 6, 12")
    return int(number)


def _to_cont(rates, c):
    if c == -1:
        return np.asarray(rates, dtype=float)
    if np.any(np.asarray(rates) <= -c):
        raise ValueError("Rates must exceed -Compounding")
    return c * np.log1p(np.asarray(rates, dtype=float) / c)


def _from_cont(z, c):
    return z if c == -1 else c * np.expm1(z / c)


def _times_vector(value, name="Times"):
    t = vector(value, name)
    if np.any(t <= 0):
        raise ValueError(f"{name} must be positive")
    return t


def _zero_values(times, zeros, method, t):
    """Continuous zero rate at times t from nodes (times, zeros)."""
    t = np.asarray(t, dtype=float)
    if len(times) == 1:
        return np.full(t.shape, zeros[0])
    if method == "linear":
        return np.interp(t, times, zeros)
    if method == "pchip":
        return PchipInterpolator(times, zeros, extrapolate=False)(np.clip(t, times[0], times[-1]))
    nodes = np.concatenate(([0.0], times))
    logd = np.concatenate(([0.0], -zeros * times))
    inside = np.interp(t, nodes, logd)
    last_fwd = (logd[-1] - logd[-2]) / (nodes[-1] - nodes[-2])
    values = np.where(t > nodes[-1], logd[-1] + last_fwd * (t - nodes[-1]), inside)
    first_fwd = -zeros[0]
    values = np.where(t <= nodes[1], first_fwd * t, values)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(t > 0, -values / np.where(t > 0, t, 1), zeros[0])


def _coupon_grid(maturity, period):
    n = int(np.floor(maturity * period + 1e-9))
    grid = maturity - np.arange(n) / period
    return np.sort(grid[grid > 1e-12])


def IRDataCurve(Type, Times, Data, *, Compounding=-1, Method="linear", Period=2):
    """Build a zero-curve dict from zero rates, discount factors or par yields at positive year-fraction nodes.

    Type is 'Zero', 'Discount' or 'Par'. Zero rates use Compounding (-1 continuous, or 1, 2, 3, 4, 6, 12 per year);
    par yields are for bonds paying Period coupons per year and are bootstrapped node by node. Method chooses the
    interpolation of continuous zero rates: 'linear', 'logdf' (piecewise-flat forwards) or 'pchip'. Rates are held
    flat before the first node and (except 'logdf', which holds the last forward) after the last node.

    Example: IRDataCurve("Zero", [0.5, 1, 2, 5], [0.02, 0.022, 0.025, 0.03], Compounding=2)
    """
    kind = choice(Type, ("Zero", "Discount", "Par"), "Type")
    method = choice(Method, _METHODS, "Method")
    t, data = _times_vector(Times), vector(Data, "Data")
    if t.size != data.size or np.any(np.diff(t) <= 0):
        raise ValueError("Times must increase strictly and match Data in length")
    c = _comp(Compounding)
    if kind == "Zero":
        z = _to_cont(data, c)
    elif kind == "Discount":
        if np.any(data <= 0):
            raise ValueError("Discount factors must be positive")
        z = -np.log(data) / t
    else:
        period = _comp(Period, "Period")
        if period == -1:
            raise ValueError("Period must be a coupon frequency")
        nodes_t, nodes_z = [], []
        for ti, par in zip(t, data):
            grid = _coupon_grid(ti, period)

            def residual(zi, grid=grid, par=par, ti=ti):
                zz = _zero_values(np.array(nodes_t + [ti]), np.array(nodes_z + [zi]), method, grid)
                disc = np.exp(-zz * grid)
                return par / period * disc.sum() + disc[-1] - 1

            try:
                nodes_z.append(brentq(residual, -0.9, 5.0, xtol=1e-14, rtol=1e-13))
            except ValueError:
                raise ValueError("A par yield cannot be matched by a zero rate in the search range") from None
            nodes_t.append(ti)
        z = np.array(nodes_z)
    return {"Type": "ZeroCurve", "Times": t, "ZeroRates": z, "Method": method, "Compounding": c}


def _curve_zero(curve, t):
    if not isinstance(curve, dict) or "Type" not in curve:
        raise ValueError("Curve must be a dict created by IRDataCurve, fitNelsonSiegel or fitSvensson")
    t = np.asarray(t, dtype=float)
    kind = curve["Type"]
    if kind == "ZeroCurve":
        return _zero_values(np.asarray(curve["Times"], float), np.asarray(curve["ZeroRates"], float),
                            curve.get("Method", "linear"), t)
    if kind in ("NelsonSiegel", "Svensson"):
        return _ns_eval(curve, t)
    raise ValueError("Unsupported curve Type")


def _like(original, values):
    """Scalar for scalar input, array otherwise."""
    values = np.asarray(values)
    return float(values[0]) if np.ndim(original) == 0 else values


def _curve_compounding(curve):
    return int(curve.get("Compounding", -1)) if isinstance(curve, dict) else -1


def _disc(curve, t):
    t = np.asarray(t, dtype=float)
    return np.exp(-_curve_zero(curve, t) * t)


def getZeroRates(Curve, Times, *, Compounding=None):
    """Zero rates of a curve at the given positive times, in the curve's compounding or in Compounding.

    Example: getZeroRates(IRDataCurve("Zero", [1, 2, 5], [0.02, 0.025, 0.03]), [0.5, 3])
    """
    t = _times_vector(Times)
    c = _curve_compounding(Curve) if Compounding is None else _comp(Compounding)
    return _like(Times, _from_cont(_curve_zero(Curve, t), c))


def getDiscountFactors(Curve, Times):
    """Discount factors exp(-z(t)*t) of a curve at the given positive times.

    Example: getDiscountFactors(IRDataCurve("Zero", [1, 2, 5], [0.02, 0.025, 0.03]), [1, 3])
    """
    return _like(Times, _disc(Curve, _times_vector(Times)))


def getForwardRates(Curve, Times, *, Compounding=None):
    """Forward rates over the successive intervals [0, t1], [t1, t2], ... for increasing Times.

    The rate is expressed in the curve's compounding (or Compounding) per interval length; for continuous
    compounding it is the average instantaneous forward over the interval.

    Example: getForwardRates(IRDataCurve("Zero", [1, 2, 5], [0.02, 0.025, 0.03]), [1, 2, 4])
    """
    t = _times_vector(Times)
    if np.any(np.diff(t) <= 0):
        raise ValueError("Times must increase strictly")
    c = _curve_compounding(Curve) if Compounding is None else _comp(Compounding)
    cap = _curve_zero(Curve, t) * t
    forward = np.diff(np.concatenate(([0.0], cap))) / np.diff(np.concatenate(([0.0], t)))
    return shaped(_from_cont(forward, c))


def getParYields(Curve, Times, *, Period=2):
    """Par coupon yields for bonds maturing at the given times, paying Period coupons per year.

    Coupon dates run backward from each maturity in steps of 1/Period; the yield solves coupon-bond price = 1.

    Example: getParYields(IRDataCurve("Zero", [1, 2, 5], [0.02, 0.025, 0.03]), [1, 2, 5])
    """
    t = _times_vector(Times)
    period = _comp(Period, "Period")
    if period == -1:
        raise ValueError("Period must be a coupon frequency")
    out = []
    for ti in t:
        d = _disc(Curve, _coupon_grid(ti, period))
        out.append(period * (1 - d[-1]) / d.sum())
    return _like(Times, np.array(out))


def _payment_times(maturity, period, start=0.0):
    length = maturity - start
    n = length * period
    if length <= 0 or abs(n - round(n)) > 1e-8:
        raise ValueError("The tenor must be a positive multiple of the period")
    return start + (np.arange(int(round(n))) + 1) / period


def parswaprate(Curve, Maturity, Period=1, *, StartTime=0):
    """Par fixed rate of a (possibly forward-starting) swap: (D(start) - D(end)) / sum of accrual-weighted D.

    Maturity - StartTime must be a multiple of 1/Period.

    Example: parswaprate(IRDataCurve("Zero", [1, 2, 5, 10], [0.02, 0.025, 0.03, 0.033]), 5, 2, StartTime=1)
    """
    mat, start, period = scalar(Maturity, "Maturity"), scalar(StartTime, "StartTime"), _comp(Period, "Period")
    if start < 0:
        raise ValueError("StartTime must be nonnegative")
    times = _payment_times(mat, period, start)
    d0 = 1.0 if start == 0 else float(_disc(Curve, start))
    d = _disc(Curve, times)
    return float((d0 - d[-1]) / (d.sum() / period))


# ---- caps, floors, swaptions ------------------------------------------------------------------
def _vol_vector(Volatility, count):
    vol = real(Volatility, "Volatility").ravel()
    if vol.size == 1:
        vol = np.full(count, vol[0])
    if vol.size != count or np.any(vol <= 0):
        raise ValueError("Volatility must be positive: a scalar or one value per caplet")
    return vol


def _option_value(fwd, strike, tau, vol, sign, normal):
    root = vol * np.sqrt(tau)
    if normal:
        d = (fwd - strike) / root
        return sign * (fwd - strike) * ndtr(sign * d) + root * np.exp(-0.5 * d * d) / np.sqrt(2 * np.pi)
    if np.any(fwd <= 0) or strike <= 0:
        raise ValueError("Black pricing needs positive forwards and strike; use the normal-volatility variant")
    d1 = (np.log(fwd / strike) + 0.5 * root * root) / root
    return sign * (fwd * ndtr(sign * d1) - strike * ndtr(sign * (d1 - root)))


def _strip(Curve, Strike, Maturity, Volatility, Period, Principal, sign, normal, include_first, nargout):
    strike, maturity = scalar(Strike, "Strike"), scalar(Maturity, "Maturity")
    period, principal = _comp(Period, "Period"), scalar(Principal, "Principal")
    if period == -1:
        raise ValueError("Period must be a payment frequency")
    pay = _payment_times(maturity, period)
    dt = 1 / period
    fixing = pay - dt
    disc = _disc(Curve, pay)
    prev = np.concatenate(([1.0], disc[:-1]))
    fwd = (prev / disc - 1) / dt
    keep = fixing > 1e-12
    values = np.zeros(pay.size)
    if keep.any():
        vol = _vol_vector(Volatility, int(keep.sum()))
        values[keep] = principal * dt * disc[keep] * _option_value(fwd[keep], strike, fixing[keep], vol, sign, normal)
    if include_first and not keep[0]:
        values[0] = principal * dt * disc[0] * max(sign * (fwd[0] - strike), 0.0)
    total = float(values.sum())
    if nargout == 1:
        return total
    if nargout == 2:
        return total, values
    raise ValueError("nargout must be 1 or 2")


def capbyblk(Curve, Strike, Maturity, Volatility, Period=4, Principal=100, *, IncludeFirst=False, nargout=1):
    """Interest-rate cap priced as a strip of caplets with the Black (lognormal forward) formula.

    Caplets accrue over 1/Period, are paid at the end of their period and fixed at its start; the first period is
    skipped unless IncludeFirst (then it counts at intrinsic value). Volatility is a scalar or one flat vol per
    caplet. With nargout=2 the caplet values follow the total.

    Example: capbyblk(IRDataCurve("Zero", [1, 5], [0.03, 0.035]), 0.035, 3, 0.25, 4, 100)
    """
    return _strip(Curve, Strike, Maturity, Volatility, Period, Principal, 1.0, False, IncludeFirst, nargout)


def floorbyblk(Curve, Strike, Maturity, Volatility, Period=4, Principal=100, *, IncludeFirst=False, nargout=1):
    """Interest-rate floor priced as a strip of floorlets with the Black (lognormal forward) formula.

    Conventions as for capbyblk.

    Example: floorbyblk(IRDataCurve("Zero", [1, 5], [0.03, 0.035]), 0.03, 3, 0.25, 4, 100)
    """
    return _strip(Curve, Strike, Maturity, Volatility, Period, Principal, -1.0, False, IncludeFirst, nargout)


def capbynormal(Curve, Strike, Maturity, Volatility, Period=4, Principal=100, *, IncludeFirst=False, nargout=1):
    """Interest-rate cap with the Bachelier (normal forward-rate) formula; Volatility is absolute (e.g. 0.01).

    Conventions as for capbyblk; negative forwards and strikes are allowed.

    Example: capbynormal(IRDataCurve("Zero", [1, 5], [0.03, 0.035]), 0.035, 3, 0.009, 4, 100)
    """
    return _strip(Curve, Strike, Maturity, Volatility, Period, Principal, 1.0, True, IncludeFirst, nargout)


def floorbynormal(Curve, Strike, Maturity, Volatility, Period=4, Principal=100, *, IncludeFirst=False, nargout=1):
    """Interest-rate floor with the Bachelier (normal forward-rate) formula; Volatility is absolute.

    Conventions as for capbyblk.

    Example: floorbynormal(IRDataCurve("Zero", [1, 5], [0.03, 0.035]), 0.03, 3, 0.009, 4, 100)
    """
    return _strip(Curve, Strike, Maturity, Volatility, Period, Principal, -1.0, True, IncludeFirst, nargout)


def _swaption(Curve, Strike, ExerciseTime, Tenor, Volatility, OptSpec, Period, Principal, normal):
    strike, expiry, tenor = scalar(Strike, "Strike"), scalar(ExerciseTime, "ExerciseTime"), scalar(Tenor, "Tenor")
    vol, principal, period = scalar(Volatility, "Volatility"), scalar(Principal, "Principal"), _comp(Period, "Period")
    if expiry <= 0 or vol <= 0:
        raise ValueError("ExerciseTime and Volatility must be positive")
    sign = {"call": 1.0, "payer": 1.0, "put": -1.0, "receiver": -1.0}[
        choice(OptSpec, ("call", "put", "payer", "receiver"), "OptSpec")]
    times = _payment_times(expiry + tenor, period, expiry)
    annuity = _disc(Curve, times).sum() / period
    swap_rate = (float(_disc(Curve, expiry)) - float(_disc(Curve, times[-1]))) / annuity
    return principal * annuity * float(_option_value(np.array(swap_rate), strike, expiry, vol, sign, normal))


def swaptionbyblk(Curve, Strike, ExerciseTime, Tenor, Volatility, OptSpec="call", Period=1, Principal=100):
    """European swaption with the Black formula on the forward swap rate.

    OptSpec 'call' (or 'payer') is the right to pay the fixed rate; 'put' (or 'receiver') to receive it. The swap
    starts at ExerciseTime, lasts Tenor years and pays Period times per year.

    Example: swaptionbyblk(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.037, 2, 5, 0.2, "call", 2, 100)
    """
    return _swaption(Curve, Strike, ExerciseTime, Tenor, Volatility, OptSpec, Period, Principal, False)


def swaptionbynormal(Curve, Strike, ExerciseTime, Tenor, Volatility, OptSpec="call", Period=1, Principal=100):
    """European swaption with the Bachelier formula on the forward swap rate (absolute volatility).

    Conventions as for swaptionbyblk.

    Example: swaptionbynormal(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.037, 2, 5, 0.008, "put", 2, 100)
    """
    return _swaption(Curve, Strike, ExerciseTime, Tenor, Volatility, OptSpec, Period, Principal, True)


# ---- parametric curve fits ------------------------------------------------------------------------------
def _ns_loadings(t, tau):
    x = t / tau
    slope = (1 - np.exp(-x)) / x
    return slope, slope - np.exp(-x)


def _ns_eval(curve, t):
    t = np.asarray(t, dtype=float)
    slope, curv = _ns_loadings(t, curve["Tau"])
    out = curve["Beta0"] + curve["Beta1"] * slope + curve["Beta2"] * curv
    if curve["Type"] == "Svensson":
        out = out + curve["Beta3"] * _ns_loadings(t, curve["Tau2"])[1]
    return out


def _ns_fit_data(Times, Rates, minimum, label):
    t, y = _times_vector(Times), vector(Rates, "Rates")
    if t.size != y.size or t.size < minimum:
        raise ValueError(f"{label} needs matching Times and Rates with at least {minimum} nodes")
    return t, y


def _solve_betas(columns, y):
    beta, *_ = np.linalg.lstsq(np.column_stack(columns), y, rcond=None)
    return beta


def fitNelsonSiegel(Times, Rates):
    """Fit the four-parameter Nelson-Siegel zero-rate curve to continuously compounded rates.

    The decay time Tau is found by a grid search plus bounded refinement with the linear betas solved exactly.
    Returns a curve dict (Type, Beta0, Beta1, Beta2, Tau, RMSE) usable by getZeroRates and friends.

    Example: fitNelsonSiegel([0.5, 1, 2, 3, 5, 7, 10, 20], [0.021, 0.024, 0.027, 0.029, 0.032, 0.034, 0.036, 0.038])
    """
    t, y = _ns_fit_data(Times, Rates, 4, "fitNelsonSiegel")

    def sse(tau):
        s, c = _ns_loadings(t, tau)
        b = _solve_betas([np.ones_like(t), s, c], y)
        return float(np.sum((b[0] + b[1] * s + b[2] * c - y) ** 2))

    grid = np.geomspace(0.05, 50, 120)
    best = grid[int(np.argmin([sse(g) for g in grid]))]
    res = minimize_scalar(sse, bounds=(best / 1.2, best * 1.2), method="bounded", options={"xatol": 1e-10})
    tau = res.x if res.fun <= sse(best) else best
    s, c = _ns_loadings(t, tau)
    b = _solve_betas([np.ones_like(t), s, c], y)
    rmse = float(np.sqrt(np.mean((b[0] + b[1] * s + b[2] * c - y) ** 2)))
    return {"Type": "NelsonSiegel", "Beta0": float(b[0]), "Beta1": float(b[1]), "Beta2": float(b[2]),
            "Tau": float(tau), "RMSE": rmse, "Compounding": -1}


def fitSvensson(Times, Rates):
    """Fit the six-parameter Svensson (extended Nelson-Siegel) zero-rate curve to continuously compounded rates.

    Two decay times are searched by a coarse grid followed by local least squares; the four betas are linear.
    Returns a curve dict (Type, Beta0..Beta3, Tau, Tau2, RMSE).

    Example: fitSvensson([0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30], [0.021, 0.024, 0.027, 0.029, 0.032, 0.034, 0.036, 0.037, 0.038, 0.037])
    """
    t, y = _ns_fit_data(Times, Rates, 6, "fitSvensson")

    def design(taus):
        s1, c1 = _ns_loadings(t, taus[0])
        return [np.ones_like(t), s1, c1, _ns_loadings(t, taus[1])[1]]

    def residuals(log_taus):
        cols = design(np.exp(log_taus))
        return np.column_stack(cols) @ _solve_betas(cols, y) - y

    grid = np.geomspace(0.1, 30, 14)
    start, best = None, np.inf
    for a in grid:
        for b in grid:
            if b > a * 1.05:
                val = float(np.sum(residuals(np.log([a, b])) ** 2))
                if val < best:
                    best, start = val, np.log([a, b])
    fit = least_squares(residuals, start, bounds=(np.log([0.05, 0.05]), np.log([60.0, 60.0])), xtol=1e-12, ftol=1e-14)
    taus = np.exp(fit.x)
    beta = _solve_betas(design(taus), y)
    return {"Type": "Svensson", "Beta0": float(beta[0]), "Beta1": float(beta[1]), "Beta2": float(beta[2]),
            "Beta3": float(beta[3]), "Tau": float(taus[0]), "Tau2": float(taus[1]),
            "RMSE": float(np.sqrt(np.mean(fit.fun ** 2))), "Compounding": -1}


# ---- instruments on a curve ---------------------------------------------------------------------------
def _outputs(nargout, *values):
    n = scalar(nargout, "nargout")
    if n != int(n) or not 1 <= n <= len(values):
        raise ValueError(f"nargout must be between 1 and {len(values)}")
    return values[0] if n == 1 else values[:int(n)]


def bondbyzero(Curve, CouponRate, Maturity, Period=2, Face=100, *, nargout=1):
    """Present value of a fixed-coupon bond at time 0 from a zero curve (no accrued interest).

    Coupons of Face*CouponRate/Period fall at Maturity - k/Period (> 0); the face is repaid at Maturity. With
    nargout=3 the cash flows and their times follow the price.

    Example: bondbyzero(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.05, 4, 2, 100)
    """
    coupon, face, period = scalar(CouponRate, "CouponRate"), scalar(Face, "Face"), _comp(Period, "Period")
    if period == -1 or coupon < 0 or face <= 0:
        raise ValueError("Use a coupon frequency, nonnegative CouponRate and positive Face")
    times = _coupon_grid(scalar(Maturity, "Maturity"), period)
    if times.size == 0:
        raise ValueError("Maturity is too short: no cash flow falls after time 0")
    flows = np.full(times.size, face * coupon / period)
    flows[-1] += face
    return _outputs(nargout, float(np.sum(flows * _disc(Curve, times))), flows, times)


def floatbyzero(Curve, Spread, Maturity, Period=2, Principal=100):
    """Present value of a floating-rate note at a reset date: Principal*(1 + Spread*sum of accrual-weighted D).

    Spread is a decimal margin per year over the projected forward rate.

    Example: floatbyzero(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.01, 4, 2, 100)
    """
    spread, principal, period = scalar(Spread, "Spread"), scalar(Principal, "Principal"), _comp(Period, "Period")
    times = _payment_times(scalar(Maturity, "Maturity"), period)
    return float(principal * (1 + spread * _disc(Curve, times).sum() / period))


def swapbyzero(Curve, FixedRate, Maturity, Period=2, Principal=100, *, Spread=0, Position="payer"):
    """Value of a plain swap (fixed versus projected floating plus Spread) from a zero curve.

    A payer swap pays fixed and receives floating, so its value is floating leg minus fixed leg; a receiver swap is
    the negative. Both legs use the same Period.

    Example: swapbyzero(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.035, 5, 2, 100)
    """
    rate, principal, period = scalar(FixedRate, "FixedRate"), scalar(Principal, "Principal"), _comp(Period, "Period")
    spread = scalar(Spread, "Spread")
    side = choice(Position, ("payer", "receiver"), "Position")
    times = _payment_times(scalar(Maturity, "Maturity"), period)
    d = _disc(Curve, times)
    annuity = d.sum() / period
    value = principal * ((1 - d[-1]) + spread * annuity - rate * annuity)
    return float(value if side == "payer" else -value)


def _flows(CashFlows, Times):
    cf, t = vector(CashFlows, "CashFlows"), vector(Times, "Times")
    if cf.size != t.size or np.any(t < 0):
        raise ValueError("CashFlows and Times must match in length and times must be nonnegative")
    return cf, t


def _pv(cf, t, y, c):
    if c == -1:
        return float(np.sum(cf * np.exp(-y * t)))
    if y <= -c:
        raise ValueError("Yield must exceed -Compounding")
    return float(np.sum(cf * (1 + y / c) ** (-c * t)))


def cfprice(CashFlows, Times, Yield, Compounding=2):
    """Present value of cash flows at year-fraction Times for a single yield (compounding 1/2/3/4/6/12 or -1).

    Example: cfprice([5, 5, 105], [0.5, 1, 1.5], 0.04, 2)
    """
    cf, t = _flows(CashFlows, Times)
    return _pv(cf, t, scalar(Yield, "Yield"), _comp(Compounding))


def cfyield(CashFlows, Times, Price, Compounding=2):
    """Yield at which cash flows have the given present value (root search on (-0.99*c, 10)).

    Example: cfyield([5, 5, 105], [0.5, 1, 1.5], 102.5, 2)
    """
    cf, t = _flows(CashFlows, Times)
    price, c = scalar(Price, "Price"), _comp(Compounding)
    if price <= 0:
        raise ValueError("Price must be positive")
    low = -0.99 * c if c != -1 else -2.0
    try:
        return float(brentq(lambda y: _pv(cf, t, y, c) - price, low, 10.0, xtol=1e-14, rtol=1e-13))
    except ValueError:
        raise ValueError("The price cannot be matched by a yield in the search range") from None


def cfdur(CashFlows, Times, Yield, Compounding=2):
    """Macaulay and modified duration of cash flows at a yield; returns (Macaulay, Modified).

    Example: cfdur([5, 5, 105], [0.5, 1, 1.5], 0.04, 2)
    """
    cf, t = _flows(CashFlows, Times)
    y, c = scalar(Yield, "Yield"), _comp(Compounding)
    price = _pv(cf, t, y, c)
    disc = np.exp(-y * t) if c == -1 else (1 + y / c) ** (-c * t)
    macaulay = float(np.sum(t * cf * disc) / price)
    return macaulay, macaulay if c == -1 else macaulay / (1 + y / c)


def cfconv(CashFlows, Times, Yield, Compounding=2):
    """Convexity (second derivative of price with respect to yield, divided by price) of cash flows.

    Example: cfconv([5, 5, 105], [0.5, 1, 1.5], 0.04, 2)
    """
    cf, t = _flows(CashFlows, Times)
    y, c = scalar(Yield, "Yield"), _comp(Compounding)
    price = _pv(cf, t, y, c)
    if c == -1:
        return float(np.sum(cf * t * t * np.exp(-y * t)) / price)
    return float(np.sum(cf * t * (t + 1 / c) * (1 + y / c) ** (-c * t - 2)) / price)


def cfspread(CashFlows, Times, Price, Curve):
    """Constant continuously compounded spread over a zero curve that reprices the cash flows (z-spread).

    Example: cfspread([5, 5, 105], [0.5, 1, 1.5], 101, IRDataCurve("Zero", [1, 2], [0.03, 0.035]))
    """
    cf, t = _flows(CashFlows, Times)
    price = scalar(Price, "Price")
    if price <= 0 or np.any(t <= 0):
        raise ValueError("Price must be positive and Times strictly positive")
    base = _disc(Curve, t)
    try:
        return float(brentq(lambda s: float(np.sum(cf * base * np.exp(-s * t))) - price, -0.5, 5.0, xtol=1e-14, rtol=1e-13))
    except ValueError:
        raise ValueError("The price cannot be matched by a spread in the search range") from None


def numeric_rates_m34():
    return (IRDataCurve, getZeroRates, getDiscountFactors, getForwardRates, getParYields, parswaprate, capbyblk,
            floorbyblk, capbynormal, floorbynormal, swaptionbyblk, swaptionbynormal, fitNelsonSiegel, fitSvensson,
            bondbyzero, floatbyzero, swapbyzero, cfprice, cfyield, cfdur, cfconv, cfspread)
