"""Short-rate models, recombining rate trees, curve construction, yield conversions and bond analytics (M39).

Curves are the dicts of IRDataCurve (continuously compounded zero curve internally). Short-rate trees are dicts with
Type 'RateTree'; node rates are continuously compounded per-annum rates that apply over one step Dt.
"""

from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import ncx2

from .finance_rates_m34 import IRDataCurve, _coupon_grid, _curve_zero, _disc, _zero_values
from .finance_util_m34 import choice, option_sign, real, scalar, shaped, vector

_COMPOUNDINGS = (-1, 0, 1, 2, 3, 4, 6, 12)


# ---- shared helpers -----------------------------------------------------------------------------
def _pos(value, name):
    x = scalar(value, name)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _nonneg(value, name):
    x = scalar(value, name)
    if x < 0:
        raise ValueError(f"{name} must be nonnegative")
    return x


def _int(value, name, minimum=1, maximum=None):
    x = scalar(value, name)
    if x != int(x) or x < minimum or (maximum is not None and x > maximum):
        limit = f" and at most {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be an integer of at least {minimum}{limit}")
    return int(x)


def _sign(spec, name="OptSpec"):
    s = option_sign(spec, name)
    if s.size != 1:
        raise ValueError(f"{name} must be a single 'call' or 'put'")
    return float(s.reshape(-1)[0])


def _comp(value, name="Compounding", allow_simple=False):
    x = scalar(value, name)
    allowed = _COMPOUNDINGS if allow_simple else tuple(c for c in _COMPOUNDINGS if c != 0)
    if x != int(x) or int(x) not in allowed:
        extra = "0 (simple), " if allow_simple else ""
        raise ValueError(f"{name} must be -1 (continuous), {extra}or one of 1, 2, 3, 4, 6, 12")
    return int(x)


def _df_rate(rate, c, t):
    """Discount factor for a rate with compounding c (-1 continuous, 0 simple, else periods per year)."""
    t = np.asarray(t, dtype=float)
    if c == -1:
        return np.exp(-rate * t)
    if c == 0:
        if np.any(1 + rate * t <= 0):
            raise ValueError("Simple rate gives a nonpositive discount base")
        return 1.0 / (1 + rate * t)
    if rate <= -c:
        raise ValueError("Rate must exceed -Compounding")
    return (1 + rate / c) ** (-c * t)


def _b(a, tau):
    """(1 - exp(-a tau)) / a with the a -> 0 limit."""
    tau = np.asarray(tau, dtype=float)
    return tau if a < 1e-12 else -np.expm1(-a * tau) / a


def _p0(curve, t):
    t = np.asarray(t, dtype=float)
    return np.where(t > 0, _disc(curve, np.where(t > 0, t, 1.0)), 1.0)


def _f0(curve, t):
    """Instantaneous forward rate of a curve at time t >= 0 (numerical derivative of -ln D)."""
    h = 1e-5
    t = float(t)
    if t < h:
        return float(-np.log(_disc(curve, h)) / h)
    return float((np.log(_disc(curve, t - h)) - np.log(_disc(curve, t + h))) / (2 * h))


def _check_curve(curve):
    if not isinstance(curve, dict) or "Type" not in curve:
        raise ValueError("Curve must be a dict created by IRDataCurve, bootstrapcurve or nscurve")
    _curve_zero(curve, np.array([1.0]))
    return curve


def _flows_times(CashFlows, Times):
    cf, t = vector(CashFlows, "CashFlows"), vector(Times, "Times")
    if cf.size != t.size or np.any(t <= 0):
        raise ValueError("CashFlows and Times must have equal length and Times must be positive")
    return cf, t


# ---- Vasicek ------------------------------------------------------------------------------------
def _vasicek_p(r0, a, b, s, T):
    B = _b(a, T)
    A = np.exp((B - T) * (a * a * b - s * s / 2) / (a * a) - s * s * B * B / (4 * a))
    return A * np.exp(-B * r0)


def _vasicek_args(r0, a, b, sigma):
    return scalar(r0, "r0"), _pos(a, "MeanReversion"), scalar(b, "LongRunMean"), _pos(sigma, "Sigma")


def vasicekzcb(r0, MeanReversion, LongRunMean, Sigma, T):
    """Zero-coupon bond price under the Vasicek model dr = a(b - r)dt + sigma dW (face value 1).

    Example: vasicekzcb(0.03, 0.4, 0.05, 0.01, [1, 5, 10])
    """
    r, a, b, s = _vasicek_args(r0, MeanReversion, LongRunMean, Sigma)
    t = real(T, "T")
    if np.any(t < 0):
        raise ValueError("T must be nonnegative")
    return shaped(_vasicek_p(r, a, b, s, t))


def vasicekyield(r0, MeanReversion, LongRunMean, Sigma, T):
    """Continuously compounded zero yield -ln P(0,T)/T under the Vasicek model.

    Example: vasicekyield(0.03, 0.4, 0.05, 0.01, [1, 5, 10, 30])
    """
    r, a, b, s = _vasicek_args(r0, MeanReversion, LongRunMean, Sigma)
    t = real(T, "T")
    if np.any(t <= 0):
        raise ValueError("T must be positive")
    return shaped(-np.log(_vasicek_p(r, a, b, s, t)) / t)


def _gauss_zcb_option(p_t, p_s, sigma_p, k, sign):
    """Option on a lognormal bond price: forward-measure Black formula with total volatility sigma_p."""
    h = np.log(p_s / (p_t * k)) / sigma_p + sigma_p / 2
    call = p_s * ndtr(h) - k * p_t * ndtr(h - sigma_p)
    put = k * p_t * ndtr(-h + sigma_p) - p_s * ndtr(-h)
    return call if sign > 0 else put


def vasicekzcboption(r0, MeanReversion, LongRunMean, Sigma, OptionTime, BondMaturity, Strike, OptSpec="call"):
    """European option on a zero-coupon bond (face 1) under the Vasicek model (closed form).

    Example: vasicekzcboption(0.03, 0.4, 0.05, 0.01, 1, 3, 0.9, "call")
    """
    r, a, b, s = _vasicek_args(r0, MeanReversion, LongRunMean, Sigma)
    T, S, K = _pos(OptionTime, "OptionTime"), _pos(BondMaturity, "BondMaturity"), _pos(Strike, "Strike")
    if S <= T:
        raise ValueError("BondMaturity must exceed OptionTime")
    sigma_p = s * float(_b(a, S - T)) * np.sqrt(-np.expm1(-2 * a * T) / (2 * a))
    return float(_gauss_zcb_option(_vasicek_p(r, a, b, s, T), _vasicek_p(r, a, b, s, S), sigma_p, K, _sign(OptSpec)))


def vasicekmoments(r0, MeanReversion, LongRunMean, Sigma, T):
    """Mean and variance of the Vasicek short rate at time T; returns (Mean, Variance).

    Example: vasicekmoments(0.03, 0.4, 0.05, 0.01, [1, 5])
    """
    r, a, b, s = _vasicek_args(r0, MeanReversion, LongRunMean, Sigma)
    t = real(T, "T")
    if np.any(t < 0):
        raise ValueError("T must be nonnegative")
    return shaped(b + (r - b) * np.exp(-a * t)), shaped(s * s * (-np.expm1(-2 * a * t)) / (2 * a))


def vasicekpaths(r0, MeanReversion, LongRunMean, Sigma, T, Steps, Paths, *, seed=0):
    """Simulate Vasicek short-rate paths with the exact transition law; returns a (Steps+1) x Paths matrix.

    Row 0 holds r0; row k is time k*T/Steps.

    Example: vasicekpaths(0.03, 0.4, 0.05, 0.01, 5, 10, 4, seed=1)
    """
    r, a, b, s = _vasicek_args(r0, MeanReversion, LongRunMean, Sigma)
    horizon, n, m = _pos(T, "T"), _int(Steps, "Steps"), _int(Paths, "Paths")
    dt = horizon / n
    decay, sd = np.exp(-a * dt), s * np.sqrt(-np.expm1(-2 * a * dt) / (2 * a))
    z = np.random.default_rng(int(scalar(seed, "seed"))).standard_normal((n, m))
    out = np.empty((n + 1, m))
    out[0] = r
    for k in range(n):
        out[k + 1] = b + (out[k] - b) * decay + sd * z[k]
    return out


def vasicekmle(Rates, Dt):
    """Maximum-likelihood Vasicek parameters from an equally spaced short-rate series; returns (a, b, sigma).

    Uses the exact discretization r(t+Dt) = c + phi r(t) + e with phi = exp(-a Dt) estimated by least squares.

    Example: vasicekmle(vasicekpaths(0.03, 0.4, 0.05, 0.01, 2000, 20000, 1, seed=3).ravel(), 0.1)
    """
    x, dt = vector(Rates, "Rates", 4), _pos(Dt, "Dt")
    lag, lead = x[:-1], x[1:]
    vx = np.var(lag)
    if vx <= 0:
        raise ValueError("Rates must not be constant")
    phi = np.mean((lag - lag.mean()) * (lead - lead.mean())) / vx
    if not 0 < phi < 1:
        raise ValueError("The series shows no mean reversion (estimated persistence is outside (0, 1))")
    c = lead.mean() - phi * lag.mean()
    resid = lead - c - phi * lag
    a = -np.log(phi) / dt
    return float(a), float(c / (1 - phi)), float(np.sqrt(np.mean(resid ** 2) * 2 * a / (1 - phi * phi)))


# ---- Cox-Ingersoll-Ross -------------------------------------------------------------------------
def _cir_args(r0, a, b, sigma):
    return _pos(r0, "r0"), _pos(a, "MeanReversion"), _pos(b, "LongRunMean"), _pos(sigma, "Sigma")


def _cir_ab(a, b, s, T):
    h = np.sqrt(a * a + 2 * s * s)
    e = np.expm1(h * T)
    den = (h + a) * e + 2 * h
    B = 2 * e / den
    A = (2 * h * np.exp((a + h) * T / 2) / den) ** (2 * a * b / (s * s))
    return A, B


def cirzcb(r0, MeanReversion, LongRunMean, Sigma, T):
    """Zero-coupon bond price under the Cox-Ingersoll-Ross model dr = a(b - r)dt + sigma sqrt(r) dW (face 1).

    Example: cirzcb(0.03, 0.5, 0.04, 0.08, [1, 5, 10])
    """
    r, a, b, s = _cir_args(r0, MeanReversion, LongRunMean, Sigma)
    t = real(T, "T")
    if np.any(t < 0):
        raise ValueError("T must be nonnegative")
    A, B = _cir_ab(a, b, s, t)
    return shaped(A * np.exp(-B * r))


def ciryield(r0, MeanReversion, LongRunMean, Sigma, T):
    """Continuously compounded zero yield -ln P(0,T)/T under the Cox-Ingersoll-Ross model.

    Example: ciryield(0.03, 0.5, 0.04, 0.08, [1, 5, 10, 30])
    """
    r, a, b, s = _cir_args(r0, MeanReversion, LongRunMean, Sigma)
    t = real(T, "T")
    if np.any(t <= 0):
        raise ValueError("T must be positive")
    A, B = _cir_ab(a, b, s, t)
    return shaped(-(np.log(A) - B * r) / t)


def cirzcboption(r0, MeanReversion, LongRunMean, Sigma, OptionTime, BondMaturity, Strike, OptSpec="call"):
    """European option on a zero-coupon bond (face 1) under the Cox-Ingersoll-Ross model (noncentral chi-square).

    Example: cirzcboption(0.03, 0.5, 0.04, 0.08, 1, 3, 0.9, "put")
    """
    r, a, b, s = _cir_args(r0, MeanReversion, LongRunMean, Sigma)
    T, S, K = _pos(OptionTime, "OptionTime"), _pos(BondMaturity, "BondMaturity"), _pos(Strike, "Strike")
    if S <= T:
        raise ValueError("BondMaturity must exceed OptionTime")
    sign = _sign(OptSpec)
    h = np.sqrt(a * a + 2 * s * s)
    phi = 2 * h / (s * s * np.expm1(h * T))
    psi = (a + h) / (s * s)
    A, B = _cir_ab(a, b, s, S - T)
    r_star = np.log(A / K) / B
    df = 4 * a * b / (s * s)

    def cdf(extra):
        nc = 2 * phi * phi * r * np.exp(h * T) / (phi + psi + extra)
        return float(ncx2.cdf(2 * r_star * (phi + psi + extra), df, nc))

    p_t, p_s = _cir_ab(a, b, s, T), _cir_ab(a, b, s, S)
    p_t, p_s = p_t[0] * np.exp(-p_t[1] * r), p_s[0] * np.exp(-p_s[1] * r)
    call = p_s * cdf(B) - K * p_t * cdf(0.0)
    return float(call if sign > 0 else call - p_s + K * p_t)


def cirmoments(r0, MeanReversion, LongRunMean, Sigma, T):
    """Mean and variance of the Cox-Ingersoll-Ross short rate at time T; returns (Mean, Variance).

    Example: cirmoments(0.03, 0.5, 0.04, 0.08, [1, 5])
    """
    r, a, b, s = _cir_args(r0, MeanReversion, LongRunMean, Sigma)
    t = real(T, "T")
    if np.any(t < 0):
        raise ValueError("T must be nonnegative")
    e = np.exp(-a * t)
    return shaped(b + (r - b) * e), shaped(r * s * s / a * (e - e * e) + b * s * s / (2 * a) * (1 - e) ** 2)


def cirpaths(r0, MeanReversion, LongRunMean, Sigma, T, Steps, Paths, *, seed=0):
    """Simulate CIR short-rate paths with the exact noncentral chi-square transition; (Steps+1) x Paths matrix.

    Example: cirpaths(0.03, 0.5, 0.04, 0.08, 5, 10, 4, seed=1)
    """
    r, a, b, s = _cir_args(r0, MeanReversion, LongRunMean, Sigma)
    horizon, n, m = _pos(T, "T"), _int(Steps, "Steps"), _int(Paths, "Paths")
    dt = horizon / n
    scale = s * s * (-np.expm1(-a * dt)) / (4 * a)
    df = 4 * a * b / (s * s)
    rng = np.random.default_rng(int(scalar(seed, "seed")))
    out = np.empty((n + 1, m))
    out[0] = r
    for k in range(n):
        out[k + 1] = scale * rng.noncentral_chisquare(df, out[k] * np.exp(-a * dt) / scale)
    return out


# ---- Hull-White (extended Vasicek) fitted to a curve ----------------------------------------------
def _hw_args(curve, a, sigma):
    return _check_curve(curve), _nonneg(a, "MeanReversion"), _pos(sigma, "Sigma")


def _hw_var_factor(a, t):
    """(1 - exp(-2 a t)) / (2 a) with the a -> 0 limit."""
    return t if a < 1e-12 else -np.expm1(-2 * a * t) / (2 * a)


def _hw_alpha(curve, a, sigma, t):
    """Mean short rate f(0,t) + sigma^2 (1 - e^{-at})^2 / (2 a^2) of the Hull-White model."""
    b = float(_b(a, t))
    return _f0(curve, t) + sigma * sigma * b * b / 2


def _hw_p(curve, a, sigma, t, S, r):
    """Bond price P(t,S) given the short rate r at time t (t = 0 allowed)."""
    B = _b(a, S - t)
    ln_a = (np.log(_p0(curve, S)) - np.log(_p0(curve, t)) + B * _f0(curve, t)
            - sigma * sigma / 2 * _hw_var_factor(a, t) * B * B)
    return np.exp(ln_a - B * np.asarray(r, dtype=float))


def hwbondprice(Curve, MeanReversion, Sigma, t, S, r):
    """Hull-White zero-coupon bond price P(t,S) at time t when the short rate equals r (face 1).

    The model is dr = (theta(t) - a r)dt + sigma dW with theta fitted to the curve; MeanReversion may be 0.

    Example: hwbondprice(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 1, 3, 0.03)
    """
    curve, a, s = _hw_args(Curve, MeanReversion, Sigma)
    t0, S0 = _nonneg(t, "t"), _pos(S, "S")
    if S0 <= t0:
        raise ValueError("S must exceed t")
    return shaped(_hw_p(curve, a, s, t0, S0, real(r, "r")))


def hwmeanrate(Curve, MeanReversion, Sigma, T):
    """Expected short rate f(0,T) + sigma^2 (1 - e^{-aT})^2 / (2 a^2) under the Hull-White model.

    Example: hwmeanrate(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, [1, 5])
    """
    curve, a, s = _hw_args(Curve, MeanReversion, Sigma)
    t = real(T, "T")
    if np.any(t < 0):
        raise ValueError("T must be nonnegative")
    return shaped(np.array([_hw_alpha(curve, a, s, x) for x in t.reshape(-1)]).reshape(t.shape))


def _hw_zcb_option(curve, a, s, T, S, K, sign):
    sigma_p = s * float(_b(a, S - T)) * np.sqrt(_hw_var_factor(a, T))
    return float(_gauss_zcb_option(float(_p0(curve, T)), float(_p0(curve, S)), sigma_p, K, sign))


def hwzcboption(Curve, MeanReversion, Sigma, OptionTime, BondMaturity, Strike, OptSpec="call"):
    """European option on a zero-coupon bond (face 1) in the Hull-White model fitted to a curve.

    Example: hwzcboption(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 1, 3, 0.93, "call")
    """
    curve, a, s = _hw_args(Curve, MeanReversion, Sigma)
    T, S, K = _pos(OptionTime, "OptionTime"), _pos(BondMaturity, "BondMaturity"), _pos(Strike, "Strike")
    if S <= T:
        raise ValueError("BondMaturity must exceed OptionTime")
    return _hw_zcb_option(curve, a, s, T, S, K, _sign(OptSpec))


def _hw_bond_option(curve, a, s, T, cf, times, K, sign):
    """Jamshidian decomposition of an option on a coupon bond."""
    def total(r):
        return float(np.sum(cf * _hw_p(curve, a, s, T, times, r)))

    try:
        r_star = brentq(lambda r: total(r) - K, -5.0, 5.0, xtol=1e-14, rtol=1e-13)
    except ValueError:
        raise ValueError("The strike cannot be matched by a short rate in (-5, 5)") from None
    strikes = _hw_p(curve, a, s, T, times, r_star)
    return float(sum(c * _hw_zcb_option(curve, a, s, T, t, k, sign) for c, t, k in zip(cf, times, strikes)))


def hwcouponbondoption(Curve, MeanReversion, Sigma, OptionTime, CashFlows, Times, Strike, OptSpec="call"):
    """European option on a coupon bond (Jamshidian decomposition) in the Hull-White model.

    CashFlows at Times after OptionTime are valued at the option date and compared with Strike.

    Example: hwcouponbondoption(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 1, [4, 4, 104], [2, 3, 4], 100, "call")
    """
    curve, a, s = _hw_args(Curve, MeanReversion, Sigma)
    T, K = _pos(OptionTime, "OptionTime"), _pos(Strike, "Strike")
    cf, t = _flows_times(CashFlows, Times)
    if np.any(t <= T):
        raise ValueError("Times must all exceed OptionTime")
    return _hw_bond_option(curve, a, s, T, cf, t, K, _sign(OptSpec))


def hwswaption(Curve, MeanReversion, Sigma, Expiry, Tenor, Strike, *, Freq=1, Position="payer", Notional=1):
    """European swaption price in the Hull-White model (Jamshidian), swap starting at Expiry and running Tenor years.

    A payer swaption (pay fixed Strike, receive floating) is a put on a coupon bond with strike 1.

    Example: hwswaption(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 1, 4, 0.035, Freq=2)
    """
    curve, a, s = _hw_args(Curve, MeanReversion, Sigma)
    T, tenor, K, f = _pos(Expiry, "Expiry"), _pos(Tenor, "Tenor"), _nonneg(Strike, "Strike"), _int(Freq, "Freq")
    payer = choice(Position, ("payer", "receiver"), "Position") == "payer"
    n = _periods(tenor, f, "Tenor")
    times = T + np.arange(1, n + 1) / f
    cf = np.full(n, K / f)
    cf[-1] += 1.0
    price = _hw_bond_option(curve, a, s, T, cf, times, 1.0, -1.0 if payer else 1.0)
    return _pos(Notional, "Notional") * price


def hwcapfloor(Curve, MeanReversion, Sigma, Strike, Maturity, *, Freq=4, Notional=1, Type="cap"):
    """Cap or floor value in the Hull-White model as a strip of bond options (the first, already fixed, period is excluded).

    Example: hwcapfloor(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 0.035, 3, Freq=2)
    """
    curve, a, s = _hw_args(Curve, MeanReversion, Sigma)
    K, mat, f = _nonneg(Strike, "Strike"), _pos(Maturity, "Maturity"), _int(Freq, "Freq")
    cap = choice(Type, ("cap", "floor"), "Type") == "cap"
    n = _periods(mat, f, "Maturity")
    tau = 1.0 / f
    total = 0.0
    for k in range(1, n):
        total += (1 + tau * K) * _hw_zcb_option(curve, a, s, k * tau, (k + 1) * tau, 1 / (1 + tau * K),
                                                -1.0 if cap else 1.0)
    return _pos(Notional, "Notional") * total


def _hw_paths_grid(curve, a, sigma, T, n):
    t = np.linspace(0, T, n + 1)
    return t, np.array([_hw_alpha(curve, a, sigma, x) for x in t])


def hwpaths(Curve, MeanReversion, Sigma, T, Steps, Paths, *, seed=0):
    """Simulate Hull-White short-rate paths r(t) = alpha(t) + x(t) with exact Ornstein-Uhlenbeck steps.

    Returns a (Steps+1) x Paths matrix; mean paths follow hwmeanrate.

    Example: hwpaths(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 5, 10, 4, seed=1)
    """
    curve, a, s = _hw_args(Curve, MeanReversion, Sigma)
    horizon, n, m = _pos(T, "T"), _int(Steps, "Steps"), _int(Paths, "Paths")
    dt = horizon / n
    decay, sd = np.exp(-a * dt), s * np.sqrt(_hw_var_factor(a, dt))
    z = np.random.default_rng(int(scalar(seed, "seed"))).standard_normal((n, m))
    x = np.zeros((n + 1, m))
    for k in range(n):
        x[k + 1] = x[k] * decay + sd * z[k]
    return _hw_paths_grid(curve, a, s, horizon, n)[1][:, None] + x


def pathdiscount(Rates, Dt):
    """Monte Carlo discount factors E[exp(-integral r dt)] per row of a short-rate path matrix (trapezoid rule).

    Rates is a (Steps+1) x Paths matrix with row 0 at time 0; returns a vector of length Steps+1.

    Example: pathdiscount(vasicekpaths(0.03, 0.4, 0.05, 0.01, 5, 50, 2000, seed=1), 0.1)
    """
    r, dt = real(Rates, "Rates"), _pos(Dt, "Dt")
    if r.ndim != 2 or r.shape[0] < 2:
        raise ValueError("Rates must be a matrix with at least two rows (time) and one column (path)")
    integral = np.vstack([np.zeros(r.shape[1]), np.cumsum((r[1:] + r[:-1]) / 2 * dt, axis=0)])
    return np.exp(-integral).mean(axis=1)


def futuresconvexity(Sigma, T1, T2, *, MeanReversion=0):
    """Forward-versus-futures convexity adjustment for a rate over [T1, T2] in the Hull-White model.

    Returns the amount to subtract from the futures rate to obtain the forward rate (continuous-compounding
    convention). For MeanReversion = 0 this is sigma^2 T1 T2 / 2.

    Example: futuresconvexity(0.01, 2, 2.25, MeanReversion=0.05)
    """
    s, t1, t2, a = _pos(Sigma, "Sigma"), _pos(T1, "T1"), _pos(T2, "T2"), _nonneg(MeanReversion, "MeanReversion")
    if t2 <= t1:
        raise ValueError("T2 must exceed T1")
    B = float(_b(a, t2 - t1))
    first = B * B * _hw_var_factor(a, t1) / 2
    second = B * float(_b(a, t1)) ** 2 / 2
    return float(s * s * (first + second) / (t2 - t1))


# ---- recombining short-rate trees -----------------------------------------------------------------
def _tree_dict(model, dt, counts, rates, low, probs, branches):
    steps = len(rates)
    width = int(max(counts[:steps]))
    r = np.zeros((steps, width))
    lo = np.zeros((steps, width))
    pr = np.zeros((steps, width * branches))
    for i in range(steps):
        r[i, :counts[i]] = rates[i]
        lo[i, :counts[i]] = low[i]
        pr[i, :counts[i] * branches] = np.asarray(probs[i]).reshape(-1)
    return {"Type": "RateTree", "Model": model, "Dt": float(dt), "Steps": steps, "Branches": branches,
            "Counts": np.array(counts, dtype=float), "Rates": r, "Low": lo, "Probs": pr}


def _unpack(tree):
    try:
        if tree["Type"] != "RateTree":
            raise KeyError
        dt, B = float(tree["Dt"]), int(tree["Branches"])
        counts = np.asarray(tree["Counts"], dtype=float).astype(int)
        rates = np.atleast_2d(np.asarray(tree["Rates"], dtype=float))
        low = np.atleast_2d(np.asarray(tree["Low"], dtype=float))
        probs = np.atleast_2d(np.asarray(tree["Probs"], dtype=float))
        n = counts.size - 1
        return SimpleNamespace(
            dt=dt, N=n, B=B, counts=counts,
            R=[rates[i, :counts[i]] for i in range(n)],
            L=[low[i, :counts[i]].astype(int) for i in range(n)],
            P=[probs[i, :counts[i] * B].reshape(counts[i], B) for i in range(n)])
    except (KeyError, TypeError, ValueError, IndexError):
        raise ValueError("Tree must be a dict created by holeetree, bdttree or hwtree") from None


def _advance(prices, r, low, probs, dt, size):
    """Arrow-Debreu prices of the next level."""
    nxt = np.zeros(size)
    idx = low[:, None] + np.arange(probs.shape[1])
    np.add.at(nxt, idx.ravel(), (prices[:, None] * np.exp(-r * dt)[:, None] * probs).ravel())
    return nxt


def _tree_inputs(curve, dt, steps):
    return _check_curve(curve), _pos(dt, "Dt"), _int(steps, "Steps", 1, 2000)


def holeetree(Curve, Sigma, Dt, Steps):
    """Recombining binomial Ho-Lee short-rate tree calibrated to a curve (arithmetic rates, equal probabilities).

    Node rates are r = a(i) + Sigma*sqrt(Dt)*(2j - i), j = 0..i, continuously compounded per year over one Dt step.
    The tree reprices the discount factors of the curve at every step exactly.

    Example: holeetree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.01, 0.5, 20)
    """
    curve, dt, n = _tree_inputs(Curve, Dt, Steps)
    s = _pos(Sigma, "Sigma")
    q = np.array([1.0])
    rates, low, probs = [], [], []
    for i in range(n):
        x = s * np.sqrt(dt) * (2 * np.arange(i + 1) - i)
        target = float(_disc(curve, (i + 1) * dt))
        alpha = np.log(np.sum(q * np.exp(-x * dt)) / target) / dt
        r = alpha + x
        lo, pr = np.arange(i + 1), np.full((i + 1, 2), 0.5)
        rates.append(r), low.append(lo), probs.append(pr)
        q = _advance(q, r, lo, pr, dt, i + 2)
    return _tree_dict("Ho-Lee", dt, list(range(1, n + 2)), rates, low, probs, 2)


def bdttree(Curve, Vol, Dt, Steps):
    """Recombining binomial lognormal short-rate tree (Black-Derman-Toy form) calibrated to a curve.

    Node rates are r = u(i)*exp(Vol*sqrt(Dt)*(2j - i)) with equal probabilities; Vol is the lognormal volatility of
    the short rate, a scalar or one value per step. Rates are continuously compounded per year over one Dt step and
    all discount factors of the curve are repriced exactly.

    Example: bdttree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.15, 0.5, 20)
    """
    curve, dt, n = _tree_inputs(Curve, Dt, Steps)
    vol = vector(Vol, "Vol")
    if vol.size == 1:
        vol = np.full(n, vol[0])
    if vol.size != n or np.any(vol <= 0):
        raise ValueError("Vol must be positive, a scalar or a vector with one value per step")
    q = np.array([1.0])
    rates, low, probs = [], [], []
    for i in range(n):
        shape = np.exp(vol[i] * np.sqrt(dt) * (2 * np.arange(i + 1) - i))
        target = float(_disc(curve, (i + 1) * dt))

        def residual(u, q=q, shape=shape, target=target):
            return float(np.sum(q * np.exp(-np.exp(u) * shape * dt)) - target)

        try:
            u = brentq(residual, -40.0, 8.0, xtol=1e-14, rtol=1e-13)
        except ValueError:
            raise ValueError("The curve cannot be matched by positive lognormal rates; check Vol and the curve") from None
        r = np.exp(u) * shape
        lo, pr = np.arange(i + 1), np.full((i + 1, 2), 0.5)
        rates.append(r), low.append(lo), probs.append(pr)
        q = _advance(q, r, lo, pr, dt, i + 2)
    return _tree_dict("BDT", dt, list(range(1, n + 2)), rates, low, probs, 2)


def hwtree(Curve, MeanReversion, Sigma, Dt, Steps):
    """Recombining trinomial Hull-White short-rate tree calibrated to a curve (mean reversion, branching at the edges).

    Rate spacing is sqrt(3 Var) with Var = Sigma^2 (1 - exp(-2 a Dt)) / (2 a); MeanReversion may be 0. The tree
    reprices every curve discount factor exactly.

    Example: hwtree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 0.25, 20)
    """
    curve, dt, n = _tree_inputs(Curve, Dt, Steps)
    a, s = _nonneg(MeanReversion, "MeanReversion"), _pos(Sigma, "Sigma")
    m = np.expm1(-a * dt) if a > 0 else 0.0
    var = s * s * _hw_var_factor(a, dt)
    dx = np.sqrt(3 * var)
    jmax = n if a == 0 else min(int(np.floor(0.184 / abs(m))) + 1, n)
    q = np.array([1.0])
    counts = [min(i, jmax) * 2 + 1 for i in range(n + 1)]
    rates, low, probs = [], [], []
    for i in range(n):
        mi, mn = min(i, jmax), min(i + 1, jmax)
        js = np.arange(-mi, mi + 1)
        target = float(_disc(curve, (i + 1) * dt))
        alpha = np.log(np.sum(q * np.exp(-js * dx * dt)) / target) / dt
        r = alpha + js * dx
        lo, pr = np.empty(js.size, dtype=int), np.empty((js.size, 3))
        for k, j in enumerate(js):
            jm = j * m
            j2 = jm * jm
            if j == jmax:
                lo[k], pr[k] = j - 2 + mn, (1 / 6 + (j2 + jm) / 2, -1 / 3 - j2 - 2 * jm, 7 / 6 + (j2 + 3 * jm) / 2)
            elif j == -jmax:
                lo[k], pr[k] = j + mn, (7 / 6 + (j2 - 3 * jm) / 2, -1 / 3 - j2 + 2 * jm, 1 / 6 + (j2 - jm) / 2)
            else:
                lo[k], pr[k] = j - 1 + mn, (1 / 6 + (j2 - jm) / 2, 2 / 3 - j2, 1 / 6 + (j2 + jm) / 2)
        if np.any(pr < -1e-12):
            raise ValueError("Negative branching probability: reduce Dt or MeanReversion")
        rates.append(r), low.append(lo), probs.append(pr)
        q = _advance(q, r, lo, pr, dt, counts[i + 1])
    return _tree_dict("Hull-White", dt, counts, rates, low, probs, 3)


def _step(tree, t, name, allow_zero=True):
    x = scalar(t, name) / tree.dt
    k = int(round(x))
    if abs(x - k) > 1e-8 or k < (0 if allow_zero else 1) or k > tree.N:
        raise ValueError(f"{name} must be a multiple of the tree step Dt within the tree horizon")
    return k


def _roll(tree, i, nxt, oas=0.0, shift=0.0):
    disc = np.exp(-(tree.R[i] + oas + shift) * tree.dt)
    idx = tree.L[i][:, None] + np.arange(tree.B)
    return disc * np.sum(tree.P[i] * nxt[idx], axis=1)


def _induct(tree, flows, start=0, call=None, put=None, oas=0.0, shift=0.0):
    """Backward induction of node-wise cash flows {step: amount or array}; returns the values at level start."""
    last = max(flows)
    vals = np.zeros(tree.counts[last]) + flows[last]
    for i in range(last - 1, start - 1, -1):
        vals = _roll(tree, i, vals, oas, shift)
        if call and i in call:
            vals = np.minimum(vals, call[i])
        if put and i in put:
            vals = np.maximum(vals, put[i])
        if i in flows:
            vals = vals + flows[i]
    return vals


def _zcb_levels(tree, maturity_step):
    """Unit zero-coupon bond values at every level 0..maturity_step (list of arrays)."""
    vals = [None] * (maturity_step + 1)
    vals[maturity_step] = np.ones(tree.counts[maturity_step])
    for i in range(maturity_step - 1, -1, -1):
        vals[i] = _roll(tree, i, vals[i + 1])
    return vals


def _periods(maturity, freq, name):
    x = maturity * freq
    if abs(x - round(x)) > 1e-8 or round(x) < 1:
        raise ValueError(f"{name} must be a whole number of 1/Freq periods")
    return int(round(x))


def rtreediscount(Tree):
    """Discount factors implied by a short-rate tree at times Dt, 2 Dt, ..., Steps*Dt (Arrow-Debreu prices).

    Example: rtreediscount(holeetree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.01, 0.5, 6))
    """
    tree = _unpack(Tree)
    q = np.array([1.0])
    out = []
    for i in range(tree.N):
        q = _advance(q, tree.R[i], tree.L[i], tree.P[i], tree.dt, tree.counts[i + 1])
        out.append(q.sum())
    return np.array(out)


def _bond_flows(tree, maturity, coupon, freq, face):
    mat, c, f = _pos(maturity, "Maturity"), _nonneg(coupon, "Coupon"), _int(freq, "Freq")
    n = _periods(mat, f, "Maturity")
    flows = {}
    for k in range(1, n + 1):
        flows[_step(tree, k / f, "Maturity and coupon dates", False)] = _pos(face, "Face") * c / f
    flows[max(flows)] += face
    return flows


def _exercise(tree, times, prices, name, last):
    if times is None and prices is None:
        return None
    t, p = vector(times, f"{name}Times"), vector(prices, f"{name}Prices")
    if t.size != p.size:
        raise ValueError(f"{name}Times and {name}Prices must have equal length")
    out = {}
    for ti, pi in zip(t, p):
        k = _step(tree, ti, f"{name}Times", False)
        if k >= last:
            raise ValueError(f"{name}Times must lie before maturity")
        out[k] = float(pi)
    return out


def _bond_value(tree, Maturity, Coupon, Freq, Face, CallTimes, CallPrices, PutTimes, PutPrices, oas, shift):
    flows = _bond_flows(tree, Maturity, Coupon, Freq, Face)
    last = max(flows)
    call = _exercise(tree, CallTimes, CallPrices, "Call", last)
    put = _exercise(tree, PutTimes, PutPrices, "Put", last)
    return float(_induct(tree, flows, 0, call, put, oas, shift)[0])


def rtreebond(Tree, Maturity, Coupon, *, Freq=2, Face=100, CallTimes=None, CallPrices=None, PutTimes=None,
              PutPrices=None, OAS=0):
    """Price of a fixed-coupon bond, optionally callable and putable, by backward induction on a rate tree.

    Valuation is at a coupon date (no accrued interest); Coupon is the annual rate. Maturity and exercise times must
    lie on the tree grid. At each call time the issuer redeems at the call price if that is cheaper than the
    continuation value (put: the holder sells at the put price if that is higher). OAS is a constant spread added
    to every node rate.

    Example: rtreebond(bdttree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.15, 0.5, 20), 5, 0.05, CallTimes=[3, 4], CallPrices=[100, 100])
    """
    return _bond_value(_unpack(Tree), Maturity, Coupon, Freq, Face, CallTimes, CallPrices, PutTimes, PutPrices,
                       scalar(OAS, "OAS"), 0.0)


def rtreeoas(Tree, MarketPrice, Maturity, Coupon, *, Freq=2, Face=100, CallTimes=None, CallPrices=None,
             PutTimes=None, PutPrices=None):
    """Option-adjusted spread (continuously compounded, decimal) that reprices a bond to MarketPrice on a rate tree.

    Example: rtreeoas(bdttree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.15, 0.5, 20), 101, 5, 0.05, CallTimes=[3, 4], CallPrices=[100, 100])
    """
    tree = _unpack(Tree)
    price = _pos(MarketPrice, "MarketPrice")

    def gap(s):
        return _bond_value(tree, Maturity, Coupon, Freq, Face, CallTimes, CallPrices, PutTimes, PutPrices, s, 0.0) - price

    try:
        return float(brentq(gap, -0.5, 1.0, xtol=1e-14, rtol=1e-13))
    except ValueError:
        raise ValueError("The price cannot be matched by a spread in (-0.5, 1)") from None


def rtreeeffdur(Tree, Maturity, Coupon, *, Freq=2, Face=100, CallTimes=None, CallPrices=None, PutTimes=None,
                PutPrices=None, OAS=0, Shift=1e-4):
    """Effective duration and convexity of a (callable/putable) bond; returns (Duration, Convexity).

    Computed by shifting every node rate of the tree by +-Shift without recalibrating (OAS-style shift).

    Example: rtreeeffdur(bdttree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.15, 0.5, 20), 5, 0.05, CallTimes=[3, 4], CallPrices=[100, 100])
    """
    tree, h, oas = _unpack(Tree), _pos(Shift, "Shift"), scalar(OAS, "OAS")
    args = (Maturity, Coupon, Freq, Face, CallTimes, CallPrices, PutTimes, PutPrices, oas)
    p0, up, dn = (_bond_value(tree, *args, s) for s in (0.0, h, -h))
    return float((dn - up) / (2 * p0 * h)), float((up + dn - 2 * p0) / (p0 * h * h))


def _frn_flows(tree, mat, spread, freq, face):
    n = _periods(mat, freq, "Maturity")
    tau = 1.0 / freq
    last = _step(tree, mat, "Maturity", False)
    flows = {last: face}
    for k in range(1, n + 1):
        reset = _step(tree, (k - 1) * tau, "Reset dates")
        pay = _step(tree, k * tau, "Payment dates", False)
        zcb = _zcb_levels(tree, pay)[reset]
        value = face * (1 - zcb + spread * tau * zcb)
        flows[reset] = flows.get(reset, 0.0) + value
    return flows


def rtreefrn(Tree, Maturity, *, Spread=0, Freq=2, Face=100):
    """Value of a floating-rate note on a rate tree: coupons (simple rate + Spread) set in advance, paid in arrears.

    The simple rate of each period is read from the tree's own bond prices, so with Spread = 0 the value is Face.

    Example: rtreefrn(holeetree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.01, 0.5, 20), 5, Spread=0.002)
    """
    tree = _unpack(Tree)
    flows = _frn_flows(tree, _pos(Maturity, "Maturity"), scalar(Spread, "Spread"), _int(Freq, "Freq"), _pos(Face, "Face"))
    return float(_induct(tree, flows)[0])


def rtreeswap(Tree, Maturity, FixedRate, *, Freq=2, Notional=100, Position="payer"):
    """Value of a vanilla interest-rate swap on a rate tree (floating leg priced at par, fixed leg by induction).

    Position 'payer' pays the fixed rate and receives floating.

    Example: rtreeswap(holeetree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.01, 0.5, 20), 5, 0.03)
    """
    tree = _unpack(Tree)
    payer = choice(Position, ("payer", "receiver"), "Position") == "payer"
    mat, f, k, nom = _pos(Maturity, "Maturity"), _int(Freq, "Freq"), _nonneg(FixedRate, "FixedRate"), _pos(Notional, "Notional")
    floating = float(_induct(tree, _frn_flows(tree, mat, 0.0, f, nom))[0])
    fixed = float(_induct(tree, _bond_flows(tree, mat, k, f, nom))[0])
    return floating - fixed if payer else fixed - floating


def rtreecapfloor(Tree, Strike, Maturity, *, Freq=2, Notional=1, Type="cap"):
    """Cap or floor value on a rate tree: caplets on simple rates reset in advance, paid in arrears (first period excluded).

    Example: rtreecapfloor(hwtree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 0.25, 12), 0.035, 3, Freq=2)
    """
    tree = _unpack(Tree)
    k, mat, f = _nonneg(Strike, "Strike"), _pos(Maturity, "Maturity"), _int(Freq, "Freq")
    cap = choice(Type, ("cap", "floor"), "Type") == "cap"
    n = _periods(mat, f, "Maturity")
    tau = 1.0 / f
    flows = {}
    for j in range(2, n + 1):
        reset = _step(tree, (j - 1) * tau, "Reset dates", False)
        zcb = _zcb_levels(tree, _step(tree, j * tau, "Payment dates", False))[reset]
        payoff = 1 - zcb * (1 + tau * k) if cap else zcb * (1 + tau * k) - 1
        flows[reset] = flows.get(reset, 0.0) + np.maximum(payoff, 0.0)
    if not flows:
        return 0.0
    return _pos(Notional, "Notional") * float(_induct(tree, flows)[0])


def rtreeswaption(Tree, Expiry, Tenor, Strike, *, Freq=1, Position="payer", Notional=1):
    """European swaption on a rate tree: swap value at the expiry nodes, floored at zero, discounted back.

    Example: rtreeswaption(hwtree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 0.25, 20), 1, 4, 0.035, Freq=2)
    """
    tree = _unpack(Tree)
    payer = choice(Position, ("payer", "receiver"), "Position") == "payer"
    expiry, tenor, k, f = _pos(Expiry, "Expiry"), _pos(Tenor, "Tenor"), _nonneg(Strike, "Strike"), _int(Freq, "Freq")
    e = _step(tree, expiry, "Expiry", False)
    n = _periods(tenor, f, "Tenor")
    flows = {}
    for j in range(1, n + 1):
        flows[_step(tree, expiry + j / f, "Swap payment dates", False)] = k / f
    flows[max(flows)] += 1.0
    swap = 1 - _induct(tree, flows, e)          # payer swap value per unit notional at expiry
    payoff = np.maximum(swap if payer else -swap, 0.0)
    return _pos(Notional, "Notional") * float(_induct(tree, {e: payoff})[0])


def rtreezcboption(Tree, OptionTime, BondMaturity, Strike, OptSpec="call", ExerciseStyle="european"):
    """Option on a zero-coupon bond (face 1) on a rate tree, European or American.

    Example: rtreezcboption(hwtree(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.1, 0.01, 0.25, 20), 1, 3, 0.93, "call")
    """
    tree = _unpack(Tree)
    sign, k = _sign(OptSpec), _pos(Strike, "Strike")
    american = choice(ExerciseStyle, ("european", "american"), "ExerciseStyle") == "american"
    e = _step(tree, OptionTime, "OptionTime", False)
    s = _step(tree, BondMaturity, "BondMaturity", False)
    if s <= e:
        raise ValueError("BondMaturity must exceed OptionTime")
    zcb = _zcb_levels(tree, s)
    vals = np.maximum(sign * (zcb[e] - k), 0.0)
    for i in range(e - 1, -1, -1):
        vals = _roll(tree, i, vals)
        if american:
            vals = np.maximum(vals, np.maximum(sign * (zcb[i] - k), 0.0))
    return float(vals[0])


# ---- curve construction, forwards and parametric curves --------------------------------------------
def bootstrapcurve(Types, Maturities, Rates, *, Freq=1, Method="logdf"):
    """Bootstrap a zero curve from money-market deposits and par swap rates; returns a curve dict.

    Types holds 'deposit' (simple rate to Maturity) or 'swap' (par fixed rate paid Freq times a year) per
    instrument. Maturities increase; swap maturities must be whole numbers of 1/Freq periods. Method is the
    zero-rate interpolation ('logdf', 'linear' or 'pchip').

    Example: bootstrapcurve(["deposit", "deposit", "swap", "swap", "swap"], [0.25, 0.5, 2, 5, 10], [0.02, 0.021, 0.025, 0.03, 0.033])
    """
    kinds = [str(t).strip().lower() for t in np.asarray(Types, dtype=object).reshape(-1)]
    mats, rates, f = vector(Maturities, "Maturities"), vector(Rates, "Rates"), _int(Freq, "Freq")
    method = choice(Method, ("logdf", "linear", "pchip"), "Method")
    if len(kinds) != mats.size or mats.size != rates.size or np.any(mats <= 0) or np.any(np.diff(mats) <= 0):
        raise ValueError("Types, Maturities and Rates must match; Maturities must be positive and increasing")
    nodes_t, nodes_z = [], []
    for kind, t, rate in zip(kinds, mats, rates):
        if kind == "deposit":
            if 1 + rate * t <= 0:
                raise ValueError("Deposit rate gives a nonpositive discount factor")
            z = float(np.log1p(rate * t) / t)
        elif kind == "swap":
            _periods(t, f, "Swap maturities")
            grid = _coupon_grid(t, f)

            def residual(zi, grid=grid, rate=rate, t=t):
                zz = _zero_values(np.array(nodes_t + [t]), np.array(nodes_z + [zi]), method, grid)
                disc = np.exp(-zz * grid)
                return rate / f * disc.sum() + disc[-1] - 1

            try:
                z = brentq(residual, -0.9, 5.0, xtol=1e-14, rtol=1e-13)
            except ValueError:
                raise ValueError("A swap rate cannot be matched by a zero rate in the search range") from None
        else:
            raise ValueError("Types must be 'deposit' or 'swap'")
        nodes_t.append(float(t)), nodes_z.append(float(z))
    return IRDataCurve("Zero", nodes_t, nodes_z, Compounding=-1, Method=method)


def fwdrate(Curve, T1, T2):
    """Simple forward rate (P(T1)/P(T2) - 1)/(T2 - T1) implied by a curve for the period [T1, T2].

    Example: fwdrate(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 1, 1.5)
    """
    _check_curve(Curve)
    t1, t2 = _nonneg(T1, "T1"), _pos(T2, "T2")
    if t2 <= t1:
        raise ValueError("T2 must exceed T1")
    return float((_p0(Curve, t1) / _p0(Curve, t2) - 1) / (t2 - t1))


def fravalue(Curve, T1, T2, FixedRate, *, Notional=1, Position="long"):
    """Present value of a forward rate agreement on the simple rate for [T1, T2], settled in arrears at T2.

    A long position receives the floating simple rate and pays FixedRate.

    Example: fravalue(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 1, 1.5, 0.03, Notional=1e6)
    """
    _check_curve(Curve)
    t1, t2, k = _nonneg(T1, "T1"), _pos(T2, "T2"), scalar(FixedRate, "FixedRate")
    if t2 <= t1:
        raise ValueError("T2 must exceed T1")
    long = choice(Position, ("long", "short"), "Position") == "long"
    value = float(_p0(Curve, t1) - _p0(Curve, t2) * (1 + (t2 - t1) * k))
    return _pos(Notional, "Notional") * (value if long else -value)


def nscurve(Params):
    """Curve dict from Nelson-Siegel [Beta0, Beta1, Beta2, Tau] or Svensson [Beta0, Beta1, Beta2, Beta3, Tau1, Tau2] parameters.

    The result works with getZeroRates, getDiscountFactors and every curve-based command.

    Example: getZeroRates(nscurve([0.04, -0.02, 0.01, 2.0]), [1, 5, 10])
    """
    p = vector(Params, "Params")
    if p.size == 4:
        if p[3] <= 0:
            raise ValueError("Tau must be positive")
        return {"Type": "NelsonSiegel", "Beta0": float(p[0]), "Beta1": float(p[1]), "Beta2": float(p[2]),
                "Tau": float(p[3]), "Compounding": -1}
    if p.size == 6:
        if p[4] <= 0 or p[5] <= 0:
            raise ValueError("Tau1 and Tau2 must be positive")
        return {"Type": "Svensson", "Beta0": float(p[0]), "Beta1": float(p[1]), "Beta2": float(p[2]),
                "Beta3": float(p[3]), "Tau": float(p[4]), "Tau2": float(p[5]), "Compounding": -1}
    raise ValueError("Params must have 4 (Nelson-Siegel) or 6 (Svensson) elements")


def nsforward(Params, Times):
    """Instantaneous forward rates of a Nelson-Siegel (4 parameters) or Svensson (6 parameters) curve.

    Example: nsforward([0.04, -0.02, 0.01, 2.0], [0.5, 1, 5, 10])
    """
    p, t = vector(Params, "Params"), real(Times, "Times")
    if np.any(t < 0):
        raise ValueError("Times must be nonnegative")
    nscurve(p)
    tau1 = p[4] if p.size == 6 else p[3]
    u = t / tau1
    out = p[0] + p[1] * np.exp(-u) + p[2] * u * np.exp(-u)
    if p.size == 6:
        v = t / p[5]
        out = out + p[3] * v * np.exp(-v)
    return shaped(out)


# ---- duration, rates and prices --------------------------------------------------------------------
def curvedur(CashFlows, Times, Curve, *, Bump=1e-4):
    """Effective duration and convexity of cash flows under a parallel shift of the zero curve; returns (Duration, Convexity).

    Example: curvedur([5, 5, 105], [1, 2, 3], IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]))
    """
    cf, t = _flows_times(CashFlows, Times)
    h = _pos(Bump, "Bump")
    _check_curve(Curve)
    z = _curve_zero(Curve, t)
    p0, up, dn = (float(np.sum(cf * np.exp(-(z + s) * t))) for s in (0.0, h, -h))
    if p0 == 0:
        raise ValueError("The present value is zero")
    return (dn - up) / (2 * p0 * h), (up + dn - 2 * p0) / (p0 * h * h)


def keyratedur(CashFlows, Times, Curve, KeyTimes, *, Bump=1e-4):
    """Key-rate durations: price sensitivity to triangular bumps of the zero curve centred at each key time.

    The tent weights sum to one, so the key-rate durations add up to the parallel effective duration.

    Example: keyratedur([5, 5, 105], [1, 2, 3], IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), [1, 2, 3])
    """
    cf, t = _flows_times(CashFlows, Times)
    keys, h = vector(KeyTimes, "KeyTimes"), _pos(Bump, "Bump")
    if np.any(keys <= 0) or np.any(np.diff(keys) <= 0):
        raise ValueError("KeyTimes must be positive and increasing")
    _check_curve(Curve)
    z = _curve_zero(Curve, t)
    p0 = float(np.sum(cf * np.exp(-z * t)))
    if p0 == 0:
        raise ValueError("The present value is zero")
    out = []
    for k in range(keys.size):
        xs, ys = [keys[k]], [1.0]
        if k > 0:
            xs, ys = [keys[k - 1]] + xs, [0.0] + ys
        if k < keys.size - 1:
            xs, ys = xs + [keys[k + 1]], ys + [0.0]
        w = np.interp(t, xs, ys, left=1.0 if k == 0 else 0.0, right=1.0 if k == keys.size - 1 else 0.0)
        up = float(np.sum(cf * np.exp(-(z + h * w) * t)))
        dn = float(np.sum(cf * np.exp(-(z - h * w) * t)))
        out.append((dn - up) / (2 * p0 * h))
    return np.array(out)


def rateconvert(Rate, FromCompounding, ToCompounding):
    """Convert a rate between compounding conventions (-1 continuous, or 1, 2, 3, 4, 6, 12 periods per year).

    Example: rateconvert(0.05, 2, -1)
    """
    r, a, b = real(Rate, "Rate"), _comp(FromCompounding, "FromCompounding"), _comp(ToCompounding, "ToCompounding")
    if a != -1 and np.any(r <= -a):
        raise ValueError("Rate must exceed -FromCompounding")
    cont = r if a == -1 else a * np.log1p(r / a)
    return shaped(cont if b == -1 else b * np.expm1(cont / b))


def simple2eay(Rate, Days, *, Basis=360):
    """Effective annual yield (1 + r Days/Basis)^(365/Days) - 1 of a simple money-market rate over Days days.

    Example: simple2eay(0.05, 90)
    """
    r, d, basis = real(Rate, "Rate"), real(Days, "Days"), _pos(Basis, "Basis")
    if np.any(d <= 0) or np.any(1 + r * d / basis <= 0):
        raise ValueError("Days must be positive and the growth factor positive")
    return shaped((1 + r * d / basis) ** (365.0 / d) - 1)


def eay2simple(Yield, Days, *, Basis=360):
    """Simple money-market rate over Days days equivalent to an effective annual yield.

    Example: eay2simple(0.0509, 90)
    """
    y, d, basis = real(Yield, "Yield"), real(Days, "Days"), _pos(Basis, "Basis")
    if np.any(d <= 0) or np.any(y <= -1):
        raise ValueError("Days must be positive and Yield above -1")
    return shaped(((1 + y) ** (d / 365.0) - 1) * basis / d)


def disc2mmy(Discount, Days, *, Basis=360):
    """Money-market (add-on) yield D/(1 - D Days/Basis) from a bank-discount rate.

    Example: disc2mmy(0.045, 90)
    """
    dr, d, basis = real(Discount, "Discount"), real(Days, "Days"), _pos(Basis, "Basis")
    if np.any(d <= 0) or np.any(dr * d / basis >= 1):
        raise ValueError("Days must be positive and Discount*Days/Basis below 1")
    return shaped(dr / (1 - dr * d / basis))


def mmy2disc(Yield, Days, *, Basis=360):
    """Bank-discount rate from a money-market (add-on) yield: y/(1 + y Days/Basis).

    Example: mmy2disc(0.0455, 90)
    """
    y, d, basis = real(Yield, "Yield"), real(Days, "Days"), _pos(Basis, "Basis")
    if np.any(d <= 0) or np.any(1 + y * d / basis <= 0):
        raise ValueError("Days must be positive and the growth factor positive")
    return shaped(y / (1 + y * d / basis))


def mmy2bey(Yield, *, Basis=360):
    """Bond-equivalent (365-day) yield from a money-market yield on a Basis-day year.

    Example: mmy2bey(0.05)
    """
    return shaped(real(Yield, "Yield") * 365.0 / _pos(Basis, "Basis"))


def bey2mmy(Yield, *, Basis=360):
    """Money-market yield on a Basis-day year from a bond-equivalent (365-day) yield.

    Example: bey2mmy(0.0507)
    """
    return shaped(real(Yield, "Yield") * _pos(Basis, "Basis") / 365.0)


def _cash_inputs(Coupons, CouponTimes):
    c, t = vector(Coupons, "Coupons"), vector(CouponTimes, "CouponTimes")
    if c.size != t.size or np.any(t <= 0):
        raise ValueError("Coupons and CouponTimes must have equal length and times must be positive")
    return c, t


def bondfwdprice(SpotPrice, Coupons, CouponTimes, FwdTime, Rate, *, Compounding=-1):
    """Forward price of a bond for delivery at FwdTime: (spot - PV of coupons paid before delivery) compounded at the repo rate.

    SpotPrice is the full (dirty) price; Compounding is -1 (continuous), 0 (simple) or 1, 2, 3, 4, 6, 12.

    Example: bondfwdprice(98.5, [2.5, 2.5], [0.25, 0.75], 0.5, 0.03, Compounding=0)
    """
    s, T, r = _pos(SpotPrice, "SpotPrice"), _pos(FwdTime, "FwdTime"), scalar(Rate, "Rate")
    c, ct = _cash_inputs(Coupons, CouponTimes)
    comp = _comp(Compounding, allow_simple=True)
    before = ct <= T
    pv = float(np.sum(c[before] * _df_rate(r, comp, ct[before])))
    return float((s - pv) / _df_rate(r, comp, T))


def impliedrepo(SpotPrice, FwdPrice, Coupons, CouponTimes, FwdTime, *, Compounding=0):
    """Repo rate that links a bond's spot and forward prices (inverse of bondfwdprice).

    Example: impliedrepo(98.5, 98.0, [2.5, 2.5], [0.25, 0.75], 0.5)
    """
    s, f, T = _pos(SpotPrice, "SpotPrice"), _pos(FwdPrice, "FwdPrice"), _pos(FwdTime, "FwdTime")
    comp = _comp(Compounding, allow_simple=True)

    def gap(r):
        return bondfwdprice(s, Coupons, CouponTimes, T, r, Compounding=comp) - f

    try:
        return float(brentq(gap, -0.5, 1.0, xtol=1e-14, rtol=1e-13))
    except ValueError:
        raise ValueError("The forward price cannot be matched by a repo rate in (-0.5, 1)") from None


def bondfwdcurve(CashFlows, Times, Curve, FwdTime):
    """Forward full price at FwdTime of the cash flows after FwdTime, discounted off a curve: sum of D(t) cf / D(FwdTime).

    Example: bondfwdcurve([5, 5, 105], [1, 2, 3], IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 1.5)
    """
    cf, t = _flows_times(CashFlows, Times)
    T = _pos(FwdTime, "FwdTime")
    _check_curve(Curve)
    after = t > T
    return float(np.sum(cf[after] * _disc(Curve, t[after])) / _disc(Curve, T))


def ilbprice(RealYield, RealCoupon, Maturity, *, Freq=2, Face=100, IndexRatio=1):
    """Inflation-linked bond price: index ratio times the real bond price at a periodically compounded real yield.

    Valuation is at a coupon date; coupons and principal scale with the index ratio.

    Example: ilbprice(0.01, 0.0125, 10, IndexRatio=1.08)
    """
    y, c, mat, f = scalar(RealYield, "RealYield"), _nonneg(RealCoupon, "RealCoupon"), _pos(Maturity, "Maturity"), _int(Freq, "Freq")
    n = _periods(mat, f, "Maturity")
    if y <= -f:
        raise ValueError("RealYield must exceed -Freq")
    k = np.arange(1, n + 1)
    flows = np.full(n, _pos(Face, "Face") * c / f)
    flows[-1] += Face
    return _pos(IndexRatio, "IndexRatio") * float(np.sum(flows * (1 + y / f) ** -k))


def ilbcurveprice(Curve, Inflation, RealCoupon, Maturity, *, Freq=2, Face=100, IndexRatio=1, PrincipalFloor=True):
    """Inflation-linked bond price from a nominal curve and a constant expected annual inflation rate.

    Cash flows grow with IndexRatio*(1+Inflation)^t; with PrincipalFloor the principal is never below Face
    (deflation protection). Valuation is at a coupon date.

    Example: ilbcurveprice(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), 0.02, 0.0125, 10)
    """
    _check_curve(Curve)
    pi, c, mat, f = scalar(Inflation, "Inflation"), _nonneg(RealCoupon, "RealCoupon"), _pos(Maturity, "Maturity"), _int(Freq, "Freq")
    if pi <= -1:
        raise ValueError("Inflation must exceed -1")
    n = _periods(mat, f, "Maturity")
    t = np.arange(1, n + 1) / f
    index = _pos(IndexRatio, "IndexRatio") * (1 + pi) ** t
    flows = _pos(Face, "Face") * c / f * index
    flows[-1] += Face * (max(index[-1], 1.0) if PrincipalFloor else index[-1])
    return float(np.sum(flows * _disc(Curve, t)))


def breakeveninflation(NominalYield, RealYield):
    """Breakeven inflation (1 + nominal)/(1 + real) - 1 from yields with the same compounding (Fisher relation).

    Example: breakeveninflation(0.035, 0.012)
    """
    n, r = real(NominalYield, "NominalYield"), real(RealYield, "RealYield")
    if np.any(n <= -1) or np.any(r <= -1):
        raise ValueError("Yields must exceed -1")
    return shaped((1 + n) / (1 + r) - 1)


def zcinfswaprate(NominalCurve, RealCurve, T):
    """Fair fixed rate (annually compounded) of a zero-coupon inflation swap: (D_real(T)/D_nominal(T))^(1/T) - 1.

    Example: zcinfswaprate(IRDataCurve("Zero", [1, 5, 10], [0.03, 0.035, 0.04]), IRDataCurve("Zero", [1, 5, 10], [0.01, 0.012, 0.014]), [2, 5])
    """
    _check_curve(NominalCurve), _check_curve(RealCurve)
    t = real(T, "T")
    if np.any(t <= 0):
        raise ValueError("T must be positive")
    return shaped((_disc(RealCurve, t) / _disc(NominalCurve, t)) ** (1 / t) - 1)


def numeric_fixedincome_m39():
    return {
        "Fixed Income: Short-Rate Models (M39)": (
            vasicekzcb, vasicekyield, vasicekzcboption, vasicekmoments, vasicekpaths, vasicekmle, cirzcb, ciryield,
            cirzcboption, cirmoments, cirpaths, hwbondprice, hwmeanrate, hwzcboption, hwcouponbondoption, hwswaption,
            hwcapfloor, hwpaths, pathdiscount, futuresconvexity),
        "Fixed Income: Rate Trees, Callable Bonds and OAS (M39)": (
            holeetree, bdttree, hwtree, rtreediscount, rtreebond, rtreeoas, rtreeeffdur, rtreefrn, rtreeswap,
            rtreecapfloor, rtreeswaption, rtreezcboption),
        "Fixed Income: Curves, Duration and Yield Conversions (M39)": (
            bootstrapcurve, fwdrate, fravalue, nscurve, nsforward, curvedur, keyratedur, rateconvert, simple2eay,
            eay2simple, disc2mmy, mmy2disc, mmy2bey, bey2mmy, bondfwdprice, impliedrepo, bondfwdcurve, ilbprice,
            ilbcurveprice, breakeveninflation, zcinfswaprate),
    }
