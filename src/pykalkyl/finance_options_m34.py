"""Vanilla equity-option valuation: closed forms, lattices, finite differences, early-exercise approximations (M34).

Maturities are year fractions; underlying and strike are positive numbers. Inputs may be scalars, lists or arrays
(broadcast together). Option type is 'call' or 'put' (one string or one per element).
"""

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.special import ndtr

from .finance_util_m34 import (bvn_cdf, black_scholes, each, exercise_style, option_sign, positive, real,
                               scalar, shaped)

_PHI = lambda x: np.exp(-0.5 * np.square(x)) / np.sqrt(2 * np.pi)  # noqa: E731


def _market(Price, Strike, Rate, Time, Volatility, OptSpec, DividendYield):
    arrays = [real(Price, "Price"), real(Strike, "Strike"), real(Rate, "Rate"), real(Time, "Time"),
              real(Volatility, "Volatility"), real(DividendYield, "DividendYield"), option_sign(OptSpec)]
    positive(arrays[0], "Price")
    positive(arrays[1], "Strike")
    positive(arrays[3], "Time")
    positive(arrays[4], "Volatility")
    return np.broadcast_arrays(*arrays)


def _greeks(S, K, r, T, v, q, sign):
    root = v * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * v * v) * T) / root
    d2 = d1 - root
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    price = sign * (S * dq * ndtr(sign * d1) - K * dr * ndtr(sign * d2))
    delta = sign * dq * ndtr(sign * d1)
    theta = (-S * dq * _PHI(d1) * v / (2 * np.sqrt(T)) - sign * r * K * dr * ndtr(sign * d2)
             + sign * q * S * dq * ndtr(sign * d1))
    return {"Price": price, "Delta": delta, "Gamma": dq * _PHI(d1) / (S * root),
            "Vega": S * dq * _PHI(d1) * np.sqrt(T), "Theta": theta, "Rho": sign * K * T * dr * ndtr(sign * d2),
            "Psi": -sign * S * T * dq * ndtr(sign * d1), "Lambda": np.where(price > 0, delta * S / np.where(price > 0, price, 1), 0.0)}


def optstockbybls(Price, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0):
    """Closed-form value of a European option on a stock with a continuous dividend yield.

    Price is the spot, Rate the continuously compounded risk-free rate, Time the maturity in years and Volatility
    the annualized lognormal volatility. Inputs broadcast; OptSpec is 'call' or 'put'.

    Example: optstockbybls(100, 95, 0.05, 0.75, 0.25, "put", 0.02)
    """
    S, K, r, T, v, q, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, DividendYield)
    return shaped(black_scholes(S, K, r, T, v, q, sign))


def optstocksensbybls(Price, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0):
    """Analytic option value and sensitivities under the lognormal model with a dividend yield.

    Returns a dict with Price, Delta, Gamma, Vega (per unit of volatility), Theta (per year), Rho, Psi (sensitivity to
    the dividend yield) and Lambda (elasticity Delta*Price/Value).

    Example: optstocksensbybls(100, 95, 0.05, 0.75, 0.25, "call", 0.02)
    """
    S, K, r, T, v, q, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, DividendYield)
    return {name: shaped(value) for name, value in _greeks(S, K, r, T, v, q, sign).items()}


def _black76(F, K, r, T, v, sign):
    root = v * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v * T) / root
    return d1, d1 - root


def optstockbyblk(Price, Strike, Rate, Time, Volatility, OptSpec="call"):
    """Value of a European option on a forward or futures price with lognormal dynamics.

    Price is the forward level for the option maturity; the payoff is discounted at Rate.

    Example: optstockbyblk(98, 100, 0.04, 0.5, 0.3, "call")
    """
    F, K, r, T, v, _, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, 0)
    d1, d2 = _black76(F, K, r, T, v, sign)
    return shaped(np.exp(-r * T) * sign * (F * ndtr(sign * d1) - K * ndtr(sign * d2)))


def optstocksensbyblk(Price, Strike, Rate, Time, Volatility, OptSpec="call"):
    """Forward-option value and sensitivities (Delta w.r.t. the forward, Gamma, Vega, Theta, Rho) in closed form.

    Returns a dict with Price, Delta, Gamma, Vega, Theta (per year, calendar decay) and Rho.

    Example: optstocksensbyblk(98, 100, 0.04, 0.5, 0.3, "put")
    """
    F, K, r, T, v, _, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, 0)
    d1, d2 = _black76(F, K, r, T, v, sign)
    disc = np.exp(-r * T)
    value = disc * sign * (F * ndtr(sign * d1) - K * ndtr(sign * d2))
    theta = -disc * F * _PHI(d1) * v / (2 * np.sqrt(T)) + r * value
    out = {"Price": value, "Delta": sign * disc * ndtr(sign * d1), "Gamma": disc * _PHI(d1) / (F * v * np.sqrt(T)),
           "Vega": disc * F * _PHI(d1) * np.sqrt(T), "Theta": theta, "Rho": -T * value}
    return {k: shaped(x) for k, x in out.items()}


# ---- lattices ----------------------------------------------------------------------------
def _steps(value):
    number = scalar(value, "Steps")
    if number != int(number) or not 1 <= number <= 20000:
        raise ValueError("Steps must be an integer between 1 and 20000")
    return int(number)


def _lattice(S, K, r, q, T, sign, n, u, d, p, american):
    dt = T / n
    if not 0 < p < 1:
        raise ValueError("Lattice parameters give a risk-neutral probability outside (0, 1); increase Steps")
    disc = np.exp(-r * dt)
    j = np.arange(n + 1)
    values = np.maximum(sign * (S * u ** j * d ** (n - j) - K), 0.0)
    for level in range(n - 1, -1, -1):
        values = disc * (p * values[1:level + 2] + (1 - p) * values[:level + 1])
        if american:
            jj = np.arange(level + 1)
            values = np.maximum(values, sign * (S * u ** jj * d ** (level - jj) - K))
    return float(values[0])


def optstockbycrr(Price, Strike, Rate, Time, Volatility, OptSpec="call", ExerciseStyle="european",
                  DividendYield=0, Steps=100):
    """Cox-Ross-Rubinstein binomial lattice value of a European or American stock option.

    Up factor exp(Volatility*sqrt(dt)), down factor its inverse; Steps is the number of equal time steps.

    Example: optstockbycrr(50, 52, 0.05, 2, 0.3, "put", "american", 0, 200)
    """
    S, K, r, T, v, q, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, DividendYield)
    n, american = _steps(Steps), exercise_style(ExerciseStyle)

    def one(s, k, rr, t, vv, qq, sg):
        dt = t / n
        u = np.exp(vv * np.sqrt(dt))
        d = 1 / u
        return _lattice(s, k, rr, qq, t, sg, n, u, d, (np.exp((rr - qq) * dt) - d) / (u - d), american)

    return each(one, S, K, r, T, v, q, sign)


def optstockbylr(Price, Strike, Rate, Time, Volatility, OptSpec="call", ExerciseStyle="european",
                 DividendYield=0, Steps=101):
    """Leisen-Reimer binomial lattice (inversion of the normal law centred on the strike) for stock options.

    The number of steps is raised to the next odd number; convergence in Steps is much smoother than for the
    Cox-Ross-Rubinstein lattice.

    Example: optstockbylr(100, 100, 0.05, 1, 0.2, "call", "european", 0, 51)
    """
    S, K, r, T, v, q, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, DividendYield)
    n, american = _steps(Steps), exercise_style(ExerciseStyle)
    n += 1 - n % 2

    def inverse(z):
        return 0.5 + np.sign(z) * np.sqrt(0.25 - 0.25 * np.exp(-(z / (n + 1 / 3 + 0.1 / (n + 1))) ** 2 * (n + 1 / 6)))

    def one(s, k, rr, t, vv, qq, sg):
        dt = t / n
        root = vv * np.sqrt(t)
        d1 = (np.log(s / k) + (rr - qq + 0.5 * vv * vv) * t) / root
        p, p_up = inverse(d1 - root), inverse(d1)
        growth = np.exp((rr - qq) * dt)
        u = growth * p_up / p
        d = (growth - p * u) / (1 - p)
        return _lattice(s, k, rr, qq, t, sg, n, u, d, p, american)

    return each(one, S, K, r, T, v, q, sign)


# ---- early-exercise approximations ---------------------------------------------------------
def _baw_one(S, K, r, T, v, q, sign):
    b = r - q
    european = float(black_scholes(S, K, r, T, v, q, sign))
    if (sign > 0 and q <= 0) or (sign < 0 and r <= 0):
        return european
    root = v * np.sqrt(T)
    m, nn, kf = 2 * r / v ** 2, 2 * b / v ** 2, -np.expm1(-r * T)
    shift = np.exp((b - r) * T)
    base = np.sqrt((nn - 1) ** 2 + 4 * m / kf)
    q_up, q_dn = (-(nn - 1) + base) / 2, (-(nn - 1) - base) / 2

    def d1_of(s):
        return (np.log(s / K) + (b + 0.5 * v * v) * T) / root

    if sign > 0:
        def gap(s):
            bs = float(black_scholes(s, K, r, T, v, q, 1.0))
            return s - K - bs - (1 - shift * ndtr(d1_of(s))) * s / q_up
        hi = K * 2
        while gap(hi) < 0 and hi < K * 1e9:
            hi *= 2
        critical = brentq(gap, K, hi, xtol=1e-12, rtol=1e-12)
        if S >= critical:
            return S - K
        a2 = critical / q_up * (1 - shift * ndtr(d1_of(critical)))
        return european + a2 * (S / critical) ** q_up

    def gap(s):
        bs = float(black_scholes(s, K, r, T, v, q, -1.0))
        return K - s - bs + (1 - shift * ndtr(-d1_of(s))) * s / q_dn
    critical = brentq(gap, K * 1e-9, K, xtol=1e-12, rtol=1e-12)
    if S <= critical:
        return K - S
    a1 = -critical / q_dn * (1 - shift * ndtr(-d1_of(critical)))
    return european + a1 * (S / critical) ** q_dn


def optstockbybaw(Price, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0):
    """Quadratic approximation (Barone-Adesi/Whaley type) for American stock options with a dividend yield.

    The critical exercise price is found by root search; calls without dividends and puts with nonpositive rates
    return the European value.

    Example: optstockbybaw(100, 100, 0.08, 0.25, 0.2, "put", 0.0)
    """
    S, K, r, T, v, q, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, DividendYield)
    return each(_baw_one, S, K, r, T, v, q, sign)


def _phi_fn(S, T, gamma, H, I, r, b, v):
    lam = (-r + gamma * b + 0.5 * gamma * (gamma - 1) * v * v) * T
    root = v * np.sqrt(T)
    d = -(np.log(S / H) + (b + (gamma - 0.5) * v * v) * T) / root
    kappa = 2 * b / v ** 2 + (2 * gamma - 1)
    return np.exp(lam) * S ** gamma * (ndtr(d) - (I / S) ** kappa * ndtr(d - 2 * np.log(I / S) / root))


def _psi_fn(S, T2, gamma, H, I2, I1, t1, r, b, v):
    r1, r2 = v * np.sqrt(t1), v * np.sqrt(T2)
    mu = b + (gamma - 0.5) * v * v
    e1 = (np.log(S / I1) + mu * t1) / r1
    e2 = (np.log(I2 ** 2 / (I1 * S)) + mu * t1) / r1
    e3 = (np.log(S / I1) - mu * t1) / r1
    e4 = (np.log(I2 ** 2 / (I1 * S)) - mu * t1) / r1
    f1 = (np.log(S / H) + mu * T2) / r2
    f2 = (np.log(I2 ** 2 / (H * S)) + mu * T2) / r2
    f3 = (np.log(I1 ** 2 / (H * S)) + mu * T2) / r2
    f4 = (np.log(S * I1 ** 2 / (H * I2 ** 2)) + mu * T2) / r2
    rho = np.sqrt(t1 / T2)
    lam = -r + gamma * b + 0.5 * gamma * (gamma - 1) * v * v
    kappa = 2 * b / v ** 2 + (2 * gamma - 1)
    return np.exp(lam * T2) * S ** gamma * (
        float(bvn_cdf(-e1, -f1, rho)) - (I2 / S) ** kappa * float(bvn_cdf(-e2, -f2, rho))
        - (I1 / S) ** kappa * float(bvn_cdf(-e3, -f3, -rho)) + (I1 / I2) ** kappa * float(bvn_cdf(-e4, -f4, -rho)))


def _bjs_call(S, X, T, r, b, v):
    if b >= r:
        return float(black_scholes(S, X, r, T, v, r - b, 1.0))
    t1 = 0.5 * (np.sqrt(5) - 1) * T
    beta = (0.5 - b / v ** 2) + np.sqrt((b / v ** 2 - 0.5) ** 2 + 2 * r / v ** 2)
    b_inf = beta / (beta - 1) * X
    b0 = max(X, r / (r - b) * X)
    ht1 = -(b * (T - t1) + 2 * v * np.sqrt(T - t1)) * X ** 2 / ((b_inf - b0) * b0)
    ht2 = -(b * T + 2 * v * np.sqrt(T)) * X ** 2 / ((b_inf - b0) * b0)
    i1 = b0 + (b_inf - b0) * (1 - np.exp(ht1))
    i2 = b0 + (b_inf - b0) * (1 - np.exp(ht2))
    a1, a2 = (i1 - X) * i1 ** (-beta), (i2 - X) * i2 ** (-beta)
    if S >= i2:
        return S - X
    ph = lambda g, h, i: _phi_fn(S, t1, g, h, i, r, b, v)  # noqa: E731
    ps = lambda g, h: _psi_fn(S, T, g, h, i2, i1, t1, r, b, v)  # noqa: E731
    return float(a2 * S ** beta - a2 * ph(beta, i2, i2) + ph(1, i2, i2) - ph(1, i1, i2) - X * ph(0, i2, i2)
                 + X * ph(0, i1, i2) + a1 * ph(beta, i1, i2) - a1 * ps(beta, i1) + ps(1, i1) - ps(1, X)
                 - X * ps(0, i1) + X * ps(0, X))


def _bjs_one(S, K, r, T, v, q, sign):
    european = float(black_scholes(S, K, r, T, v, q, sign))
    with np.errstate(all="ignore"):
        if sign > 0:
            value = _bjs_call(S, K, T, r, r - q, v)
        else:  # put-call transformation: swap spot/strike and interchange rate and dividend yield
            value = _bjs_call(K, S, T, q, q - r, v)
    if not np.isfinite(value):
        value = european
    return max(value, european, max(sign * (S - K), 0.0))


def optstockbybjs(Price, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0):
    """Two-step flat-boundary approximation (Bjerksund-Stensland type) for American stock options.

    Puts are priced through the call with spot/strike and rate/yield interchanged. The result is never below the
    European value or the intrinsic value.

    Example: optstockbybjs(100, 100, 0.08, 0.25, 0.2, "call", 0.1)
    """
    S, K, r, T, v, q, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, DividendYield)
    return each(_bjs_one, S, K, r, T, v, q, sign)


def _rgw_call(S, K, r, T, v, D, t1):
    sx = S - D * np.exp(-r * t1)
    if sx <= 0:
        raise ValueError("The dividend must be smaller than the escrowed present value of the spot")
    if D <= K * (1 - np.exp(-r * (T - t1))):
        return float(black_scholes(sx, K, r, T, v, 0.0, 1.0))
    gap = lambda i: float(black_scholes(i, K, r, T - t1, v, 0.0, 1.0)) - i - D + K  # noqa: E731
    hi = K * 2
    while gap(hi) > 0 and hi < K * 1e9:
        hi *= 2
    crit = brentq(gap, 1e-9 * K, hi, xtol=1e-12, rtol=1e-12)
    a1 = (np.log(sx / K) + (r + 0.5 * v * v) * T) / (v * np.sqrt(T))
    a2 = a1 - v * np.sqrt(T)
    b1 = (np.log(sx / crit) + (r + 0.5 * v * v) * t1) / (v * np.sqrt(t1))
    b2 = b1 - v * np.sqrt(t1)
    rho = -np.sqrt(t1 / T)
    value = (sx * ndtr(b1) + sx * float(bvn_cdf(a1, -b1, rho)) - K * np.exp(-r * T) * float(bvn_cdf(a2, -b2, rho))
             - (K - D) * np.exp(-r * t1) * ndtr(b2))
    return float(max(value, 0.0))


def optstockbyrgw(Price, Strike, Rate, Time, Volatility, DividendAmount, DividendTime, OptSpec="call"):
    """American call with one known cash dividend (closed form of the exercise-just-before-dividend type).

    The stock process is the spot minus the present value of the dividend; early exercise is considered only
    immediately before DividendTime (0 < DividendTime < Time) or at maturity. Only calls are supported.

    Example: optstockbyrgw(80, 82, 0.06, 0.5, 0.3, 4, 0.25)
    """
    S, K, r, T, v, D, t1, sign = np.broadcast_arrays(
        *[real(x, n) for x, n in ((Price, "Price"), (Strike, "Strike"), (Rate, "Rate"), (Time, "Time"),
                                  (Volatility, "Volatility"), (DividendAmount, "DividendAmount"),
                                  (DividendTime, "DividendTime"))], option_sign(OptSpec))
    if np.any(sign < 0):
        raise ValueError("OptSpec must be 'call': a closed form for American puts with a cash dividend is not available")
    positive(S, "Price")
    positive(K, "Strike")
    positive(T, "Time")
    positive(v, "Volatility")
    if np.any(D < 0):
        raise ValueError("DividendAmount must be nonnegative")
    if np.any((t1 <= 0) | (t1 >= T)):
        raise ValueError("DividendTime must lie strictly between 0 and Time")
    return each(_rgw_call, S, K, r, T, v, D, t1)


def _fd_one(S, K, r, T, v, q, sign, american, nx, nt):
    half = 5 * v * np.sqrt(T) + abs(np.log(K / S)) + 0.5
    nx += nx % 2
    dx = 2 * half / nx
    x = np.log(S) + (np.arange(nx + 1) - nx // 2) * dx
    spot = np.exp(x)
    payoff = np.maximum(sign * (spot - K), 0.0)
    nu = r - q - 0.5 * v * v
    lo, mid, up = 0.5 * v * v / dx ** 2 - nu / (2 * dx), -v * v / dx ** 2 - r, 0.5 * v * v / dx ** 2 + nu / (2 * dx)
    values = payoff.copy()
    dt = T / nt
    schedule = [(dt / 2, 1.0)] * 4 + [(dt, 0.5)] * (nt - 2) if nt >= 3 else [(dt, 1.0)] * nt
    elapsed = 0.0
    n_in = nx - 1
    for step, theta in schedule:
        elapsed += step
        if sign > 0:
            boundary = np.array([0.0, spot[-1] * np.exp(-q * elapsed) - K * np.exp(-r * elapsed)])
            if american:
                boundary[1] = spot[-1] - K
        else:
            boundary = np.array([K * np.exp(-r * elapsed) - spot[0] * np.exp(-q * elapsed), 0.0])
            if american:
                boundary[0] = K - spot[0]
        inner = values[1:-1]
        rhs = inner + (1 - theta) * step * (lo * values[:-2] + mid * inner + up * values[2:])
        rhs[0] += theta * step * lo * boundary[0]
        rhs[-1] += theta * step * up * boundary[1]
        ab = np.zeros((3, n_in))
        ab[0, 1:] = -theta * step * up
        ab[1] = 1 - theta * step * mid
        ab[2, :-1] = -theta * step * lo
        solved = solve_banded((1, 1), ab, rhs)
        values = np.concatenate(([boundary[0]], solved, [boundary[1]]))
        if american:
            values = np.maximum(values, payoff)
    return float(values[nx // 2])


def optstockbyfd(Price, Strike, Rate, Time, Volatility, OptSpec="call", ExerciseStyle="european",
                 DividendYield=0, PriceGridSize=200, TimeGridSize=200):
    """Crank-Nicolson finite-difference value on a log-price grid (European, or American by projection).

    The grid spans about five standard deviations around the spot; the first steps use implicit Euler smoothing.
    American exercise is imposed by taking the maximum with the payoff after every step.

    Example: optstockbyfd(100, 105, 0.05, 1, 0.25, "put", "american", 0, 200, 200)
    """
    S, K, r, T, v, q, sign = _market(Price, Strike, Rate, Time, Volatility, OptSpec, DividendYield)
    american = exercise_style(ExerciseStyle)
    nx, nt = int(scalar(PriceGridSize, "PriceGridSize")), int(scalar(TimeGridSize, "TimeGridSize"))
    if nx < 10 or nt < 2:
        raise ValueError("PriceGridSize must be at least 10 and TimeGridSize at least 2")
    return each(lambda *a: _fd_one(*a, american, nx, nt), S, K, r, T, v, q, sign)


# ---- implied volatility ----------------------------------------------------------------------------
def _implied(pricer, target, limit, tolerance):
    low, high = 1e-4, limit
    try:
        f_low, f_high = pricer(low) - target, pricer(high) - target
    except (ValueError, FloatingPointError, ZeroDivisionError):
        return np.nan
    if not (np.isfinite(f_low) and np.isfinite(f_high)) or f_low * f_high > 0:
        return np.nan
    return brentq(lambda s: pricer(s) - target, low, high, xtol=tolerance * 1e-3, rtol=1e-12, maxiter=300)


def _implied_inputs(OptionPrice, Limit, Tolerance):
    limit, tol = scalar(Limit, "Limit"), scalar(Tolerance, "Tolerance")
    if limit <= 0 or tol <= 0:
        raise ValueError("Limit and Tolerance must be positive")
    return limit, tol


def impvbybls(OptionPrice, Price, Strike, Rate, Time, OptSpec="call", DividendYield=0, *, Limit=10, Tolerance=1e-8):
    """Implied lognormal volatility from European option prices (root search on the closed form).

    Prices outside the attainable range (below intrinsic or above the upper bound) give NaN.

    Example: impvbybls(8.5, 100, 100, 0.05, 1, "call", 0.01)
    """
    limit, tol = _implied_inputs(OptionPrice, Limit, Tolerance)
    target = real(OptionPrice, "OptionPrice")
    S, K, r, T, _, q, sign = _market(Price, Strike, Rate, Time, 1.0, OptSpec, DividendYield)
    return each(lambda *a: _implied(lambda s: float(black_scholes(a[1], a[2], a[3], a[4], s, a[5], a[6])), a[0], limit, tol),
                *np.broadcast_arrays(target, S, K, r, T, q, sign))


def impvbyblk(OptionPrice, Price, Strike, Rate, Time, OptSpec="call", *, Limit=10, Tolerance=1e-8):
    """Implied lognormal volatility from forward-option prices (inverse of optstockbyblk).

    Prices outside the attainable range give NaN.

    Example: impvbyblk(7.2, 98, 100, 0.04, 0.5, "call")
    """
    limit, tol = _implied_inputs(OptionPrice, Limit, Tolerance)
    target = real(OptionPrice, "OptionPrice")
    F, K, r, T, _, _, sign = _market(Price, Strike, Rate, Time, 1.0, OptSpec, 0)

    def solve(price, f, k, rr, t, sg):
        return _implied(lambda s: float(np.exp(-rr * t) * sg * (f * ndtr(sg * _black76(f, k, rr, t, s, sg)[0])
                                                              - k * ndtr(sg * _black76(f, k, rr, t, s, sg)[1]))),
                        price, limit, tol)

    return each(solve, *np.broadcast_arrays(target, F, K, r, T, sign))


def impvbybaw(OptionPrice, Price, Strike, Rate, Time, OptSpec="call", DividendYield=0, *, Limit=10, Tolerance=1e-8):
    """Volatility implied by American option prices under the quadratic exercise approximation.

    Prices outside the attainable range give NaN.

    Example: impvbybaw(6.1, 100, 100, 0.08, 0.5, "put", 0.0)
    """
    limit, tol = _implied_inputs(OptionPrice, Limit, Tolerance)
    target = real(OptionPrice, "OptionPrice")
    S, K, r, T, _, q, sign = _market(Price, Strike, Rate, Time, 1.0, OptSpec, DividendYield)
    return each(lambda p, s_, k_, r_, t_, q_, g_: _implied(lambda s: _baw_one(s_, k_, r_, t_, s, q_, g_), p, limit, tol),
                *np.broadcast_arrays(target, S, K, r, T, q, sign))


def impvbybjs(OptionPrice, Price, Strike, Rate, Time, OptSpec="call", DividendYield=0, *, Limit=10, Tolerance=1e-8):
    """Volatility implied by American option prices under the two-step flat-boundary approximation.

    Prices outside the attainable range give NaN.

    Example: impvbybjs(6.1, 100, 100, 0.08, 0.5, "put", 0.0)
    """
    limit, tol = _implied_inputs(OptionPrice, Limit, Tolerance)
    target = real(OptionPrice, "OptionPrice")
    S, K, r, T, _, q, sign = _market(Price, Strike, Rate, Time, 1.0, OptSpec, DividendYield)
    return each(lambda p, s_, k_, r_, t_, q_, g_: _implied(lambda s: _bjs_one(s_, k_, r_, t_, s, q_, g_), p, limit, tol),
                *np.broadcast_arrays(target, S, K, r, T, q, sign))


def numeric_options_m34():
    return (optstockbybls, optstocksensbybls, optstockbyblk, optstocksensbyblk, optstockbycrr, optstockbylr,
            optstockbybaw, optstockbybjs, optstockbyrgw, optstockbyfd, impvbybls, impvbyblk, impvbybaw, impvbybjs)
