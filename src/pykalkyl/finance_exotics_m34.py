"""Path-dependent, digital and multi-asset option formulas under lognormal dynamics (M34).

Maturities are year fractions; barriers, strikes and spots are positive. Inputs broadcast; OptSpec is 'call' or 'put'.
"""

import numpy as np
from scipy.special import ndtr, roots_legendre

from .finance_util_m34 import (bvn_cdf, black_scholes, choice, each, option_sign, positive, real, scalar,
                               shaped)

_LEG_X, _LEG_W = roots_legendre(600)


def _basic(Price, Strike, Rate, Time, Volatility, DividendYield, OptSpec="call"):
    arrays = [real(Price, "Price"), real(Strike, "Strike"), real(Rate, "Rate"), real(Time, "Time"),
              real(Volatility, "Volatility"), real(DividendYield, "DividendYield"), option_sign(OptSpec)]
    positive(arrays[0], "Price")
    positive(arrays[1], "Strike")
    positive(arrays[3], "Time")
    positive(arrays[4], "Volatility")
    return np.broadcast_arrays(*arrays)


def _d(S, K, r, T, v, q):
    root = v * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * v * v) * T) / root
    return d1, d1 - root


# ---- barrier options ---------------------------------------------------------------------------------
_BARRIERS = ("DownIn", "UpIn", "DownOut", "UpOut")


def _barrier_one(S, X, r, T, v, q, phi, H, K, kind):
    down, knock_in = kind.startswith("Down"), kind.endswith("In")
    vanilla = float(black_scholes(S, X, r, T, v, q, phi))
    if (down and S <= H) or (not down and S >= H):
        return vanilla if knock_in else K
    b = r - q
    mu = (b - 0.5 * v * v) / v ** 2
    lam = np.sqrt(mu * mu + 2 * r / v ** 2)
    sq = v * np.sqrt(T)
    eta = 1.0 if down else -1.0
    x1 = np.log(S / X) / sq + (1 + mu) * sq
    x2 = np.log(S / H) / sq + (1 + mu) * sq
    y1 = np.log(H * H / (S * X)) / sq + (1 + mu) * sq
    y2 = np.log(H / S) / sq + (1 + mu) * sq
    z = np.log(H / S) / sq + lam * sq
    f1, f2, hs = S * np.exp((b - r) * T), X * np.exp(-r * T), H / S
    A = phi * f1 * ndtr(phi * x1) - phi * f2 * ndtr(phi * x1 - phi * sq)
    B = phi * f1 * ndtr(phi * x2) - phi * f2 * ndtr(phi * x2 - phi * sq)
    C = phi * f1 * hs ** (2 * (mu + 1)) * ndtr(eta * y1) - phi * f2 * hs ** (2 * mu) * ndtr(eta * y1 - eta * sq)
    D = phi * f1 * hs ** (2 * (mu + 1)) * ndtr(eta * y2) - phi * f2 * hs ** (2 * mu) * ndtr(eta * y2 - eta * sq)
    E = K * np.exp(-r * T) * (ndtr(eta * x2 - eta * sq) - hs ** (2 * mu) * ndtr(eta * y2 - eta * sq))
    F = K * (hs ** (mu + lam) * ndtr(eta * z) + hs ** (mu - lam) * ndtr(eta * z - 2 * eta * lam * sq))
    above = X > H
    call = phi > 0
    table = {
        ("DownIn", True): (C + E) if above else (A - B + D + E),
        ("UpIn", True): (A + E) if above else (B - C + D + E),
        ("DownIn", False): (B - C + D + E) if above else (A + E),
        ("UpIn", False): (A - B + D + E) if above else (C + E),
        ("DownOut", True): (A - C + F) if above else (B - D + F),
        ("UpOut", True): F if above else (A - B + C - D + F),
        ("DownOut", False): (A - B + C - D + F) if above else F,
        ("UpOut", False): (B - D + F) if above else (A - C + F),
    }
    return float(table[(kind, call)])


def barrierbybls(Price, Strike, Rate, Time, Volatility, OptSpec, BarrierSpec, Barrier, Rebate=0, DividendYield=0):
    """Continuously monitored single-barrier option in closed form (image method), with rebate.

    BarrierSpec is 'DownIn', 'UpIn', 'DownOut' or 'UpOut'. A knock-out rebate is paid when the barrier is hit,
    a knock-in rebate at maturity if it never is. If the barrier is already breached, a knock-in is a vanilla option
    and a knock-out pays the rebate.

    Example: barrierbybls(100, 95, 0.05, 1, 0.25, "call", "DownOut", 85, 2, 0.01)
    """
    S, X, r, T, v, q, phi = _basic(Price, Strike, Rate, Time, Volatility, DividendYield, OptSpec)
    kind = choice(BarrierSpec, _BARRIERS, "BarrierSpec")
    H, K = np.broadcast_arrays(real(Barrier, "Barrier"), real(Rebate, "Rebate"))
    positive(H, "Barrier")
    if np.any(K < 0):
        raise ValueError("Rebate must be nonnegative")
    return each(lambda *a: _barrier_one(*a, kind), S, X, r, T, v, q, phi, H, K)


def _dbl_one(S, X, r, T, v, q, phi, L, U, knock_in):
    vanilla = float(black_scholes(S, X, r, T, v, q, phi))
    if S <= L or S >= U:
        return vanilla if knock_in else 0.0
    ell, width = np.log(L), np.log(U / L)
    x0 = np.log(S) - ell
    lo, hi = ((max(np.log(X) - ell, 0.0), width) if phi > 0 else (0.0, min(np.log(X) - ell, width)))
    if hi <= lo:
        knocked_out = 0.0
    else:
        x = 0.5 * (hi - lo) * _LEG_X + 0.5 * (hi + lo)
        weights = 0.5 * (hi - lo) * _LEG_W
        nu = r - q - 0.5 * v * v
        s2t = v * v * T
        images = np.arange(-6, 7)[:, None] * 2 * width

        def g(z):
            return np.exp(-z * z / (2 * s2t)) / np.sqrt(2 * np.pi * s2t)

        density = (g(x - x0 + images) - g(x + x0 + images)).sum(axis=0)
        density *= np.exp(nu * (x - x0) / v ** 2 - nu * nu * T / (2 * v * v))
        payoff = np.maximum(phi * (np.exp(ell + x) - X), 0.0)
        knocked_out = float(np.exp(-r * T) * np.sum(weights * payoff * density))
    return vanilla - knocked_out if knock_in else knocked_out


def dblbarrierbybls(Price, Strike, Rate, Time, Volatility, OptSpec, BarrierSpec, LowerBarrier, UpperBarrier,
                    DividendYield=0):
    """Option with a lower and an upper continuously monitored barrier (knock-out or knock-in).

    BarrierSpec is 'KnockOut' or 'KnockIn'. The killed log-price density from the image series (13 images) is
    integrated against the payoff by Gauss-Legendre quadrature, so there is no rebate and barriers must be flat.

    Example: dblbarrierbybls(100, 100, 0.05, 1, 0.2, "call", "KnockOut", 80, 125)
    """
    S, X, r, T, v, q, phi = _basic(Price, Strike, Rate, Time, Volatility, DividendYield, OptSpec)
    kind = choice(BarrierSpec, ("KnockOut", "KnockIn"), "BarrierSpec")
    L, U = np.broadcast_arrays(real(LowerBarrier, "LowerBarrier"), real(UpperBarrier, "UpperBarrier"))
    positive(L, "LowerBarrier")
    if np.any(U <= L):
        raise ValueError("UpperBarrier must exceed LowerBarrier")
    return each(lambda *a: _dbl_one(*a, kind == "KnockIn"), S, X, r, T, v, q, phi, L, U)


def _touch_one(S, r, T, v, q, up, H, cash, at_hit):
    if (up and S >= H) or (not up and S <= H):
        return cash
    nu = r - q - 0.5 * v * v
    m, nup = (np.log(H / S), nu) if up else (np.log(S / H), -nu)
    sq = v * np.sqrt(T)
    if at_hit:
        kap = np.sqrt(nup * nup + 2 * r * v * v)
        return float(cash * (np.exp(m * (nup - kap) / v ** 2) * ndtr((-m + kap * T) / sq)
                             + np.exp(m * (nup + kap) / v ** 2) * ndtr((-m - kap * T) / sq)))
    prob = ndtr((-m + nup * T) / sq) + np.exp(2 * nup * m / v ** 2) * ndtr((-m - nup * T) / sq)
    return float(cash * np.exp(-r * T) * prob)


def touchbybls(Price, Rate, Time, Volatility, BarrierSpec, Barrier, Cash=1, DividendYield=0, PayAtHit=False):
    """One-touch digital: value of a cash amount paid when the spot touches a barrier before maturity.

    BarrierSpec is 'up' or 'down'. The payment is made at maturity by default, or at the hit time if PayAtHit is
    true. A barrier already reached gives the (undiscounted) cash amount.

    Example: touchbybls(100, 0.03, 1, 0.2, "up", 120, 10, 0, True)
    """
    S, r, T, v, q, H, cash = np.broadcast_arrays(*[real(x, n) for x, n in (
        (Price, "Price"), (Rate, "Rate"), (Time, "Time"), (Volatility, "Volatility"),
        (DividendYield, "DividendYield"), (Barrier, "Barrier"), (Cash, "Cash"))])
    positive(S, "Price")
    positive(T, "Time")
    positive(v, "Volatility")
    positive(H, "Barrier")
    up = choice(BarrierSpec, ("up", "down"), "BarrierSpec") == "up"
    return each(lambda *a: _touch_one(a[0], a[1], a[2], a[3], a[4], up, a[5], a[6], bool(PayAtHit)),
                S, r, T, v, q, H, cash)


# ---- digitals and chooser ----------------------------------------------------------------------------
def cashbybls(Price, Strike, Rate, Time, Volatility, OptSpec="call", Cash=1, DividendYield=0):
    """Cash-or-nothing digital option: a fixed amount if the option finishes in the money.

    Value Cash*exp(-Rate*Time)*N(+-d2) with the usual lognormal d2.

    Example: cashbybls(100, 105, 0.04, 0.5, 0.2, "call", 5)
    """
    S, K, r, T, v, q, phi = _basic(Price, Strike, Rate, Time, Volatility, DividendYield, OptSpec)
    _, d2 = _d(S, K, r, T, v, q)
    return shaped(real(Cash, "Cash") * np.exp(-r * T) * ndtr(phi * d2))


def assetbybls(Price, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0):
    """Asset-or-nothing digital option: pays the terminal spot if in the money.

    Value S*exp(-q*T)*N(+-d1). A call plus the matching cash digital of size Strike equals the vanilla call.

    Example: assetbybls(100, 105, 0.04, 0.5, 0.2, "put")
    """
    S, K, r, T, v, q, phi = _basic(Price, Strike, Rate, Time, Volatility, DividendYield, OptSpec)
    d1, _ = _d(S, K, r, T, v, q)
    return shaped(S * np.exp(-q * T) * ndtr(phi * d1))


def gapbybls(Price, Strike, Rate, Time, Volatility, OptSpec, PayoffStrike, DividendYield=0):
    """Gap option: triggered by Strike, with payoff computed from PayoffStrike.

    A call pays S - PayoffStrike if S exceeds Strike (a put pays PayoffStrike - S if S is below it); the payoff may
    be negative.

    Example: gapbybls(100, 95, 0.05, 1, 0.25, "call", 90)
    """
    S, K, r, T, v, q, phi = _basic(Price, Strike, Rate, Time, Volatility, DividendYield, OptSpec)
    k2 = real(PayoffStrike, "PayoffStrike")
    d1, d2 = _d(S, K, r, T, v, q)
    return shaped(phi * (S * np.exp(-q * T) * ndtr(phi * d1) - k2 * np.exp(-r * T) * ndtr(phi * d2)))


def supersharebybls(Price, Rate, Time, Volatility, LowerStrike, UpperStrike, DividendYield=0):
    """Supershare: pays Spot/LowerStrike if the terminal spot lies in [LowerStrike, UpperStrike).

    Value S*exp(-q*T)/LowerStrike * (N(d1(LowerStrike)) - N(d1(UpperStrike))).

    Example: supersharebybls(100, 0.05, 0.5, 0.2, 95, 110)
    """
    lo, hi = np.broadcast_arrays(real(LowerStrike, "LowerStrike"), real(UpperStrike, "UpperStrike"))
    if np.any(hi <= lo):
        raise ValueError("UpperStrike must exceed LowerStrike")
    S, lo, r, T, v, q, _ = _basic(Price, lo, Rate, Time, Volatility, DividendYield)
    d1_lo, _ = _d(S, lo, r, T, v, q)
    d1_hi, _ = _d(S, hi, r, T, v, q)
    return shaped(S * np.exp(-q * T) / lo * (ndtr(d1_lo) - ndtr(d1_hi)))


def chooserbybls(Price, Strike, Rate, Time, Volatility, ChooseTime, DividendYield=0):
    """Simple chooser: at ChooseTime the holder picks a call or a put (same strike) maturing at Time.

    Closed form of the call-plus-adjusted-put decomposition; ChooseTime must be inside (0, Time).

    Example: chooserbybls(50, 50, 0.08, 0.5, 0.25, 0.25)
    """
    S, K, r, T, v, q, _ = _basic(Price, Strike, Rate, Time, Volatility, DividendYield)
    tc = real(ChooseTime, "ChooseTime")
    if np.any((tc <= 0) | (tc >= T)):
        raise ValueError("ChooseTime must lie strictly between 0 and Time")
    b = r - q
    d = (np.log(S / K) + (b + 0.5 * v * v) * T) / (v * np.sqrt(T))
    y = (np.log(S / K) + b * T + 0.5 * v * v * tc) / (v * np.sqrt(tc))
    return shaped(S * np.exp((b - r) * T) * ndtr(d) - K * np.exp(-r * T) * ndtr(d - v * np.sqrt(T))
                  - S * np.exp((b - r) * T) * ndtr(-y) + K * np.exp(-r * T) * ndtr(-y + v * np.sqrt(tc)))


# ---- lookback -------------------------------------------------------------------------------------------
def _lookback_one(S, r, T, v, q, phi, strike, extremum):
    b = r - q
    if abs(b) < 1e-7:
        b = 1e-7 if b >= 0 else -1e-7
    sq, v2 = v * np.sqrt(T), v * v
    disc, grow = np.exp(-r * T), np.exp((b - r) * T)
    root_term = lambda x: 2 * b * np.sqrt(T) / v  # noqa: E731
    ratio = lambda ref: (S / ref) ** (-2 * b / v2)  # noqa: E731

    def a1(ref):
        return (np.log(S / ref) + (b + 0.5 * v2) * T) / sq

    if strike is None:  # floating strike; extremum is the running minimum (call) or maximum (put)
        m = extremum
        a = a1(m)
        if phi > 0:
            return float(S * grow * ndtr(a) - m * disc * ndtr(a - sq) + S * disc * v2 / (2 * b)
                         * (ratio(m) * ndtr(-a + root_term(0)) - np.exp(b * T) * ndtr(-a)))
        return float(m * disc * ndtr(-a + sq) - S * grow * ndtr(-a) + S * disc * v2 / (2 * b)
                     * (-ratio(m) * ndtr(a - root_term(0)) + np.exp(b * T) * ndtr(a)))
    X, m = strike, extremum  # fixed strike; extremum is the running maximum (call) or minimum (put)
    if phi > 0:
        ref = X if X > m else m
        a = a1(ref)
        base = S * grow * ndtr(a) - ref * disc * ndtr(a - sq) + S * disc * v2 / (2 * b) * (
            -ratio(ref) * ndtr(a - root_term(0)) + np.exp(b * T) * ndtr(a))
        return float(base if X > m else disc * (m - X) + base)
    ref = X if X < m else m
    a = a1(ref)
    base = (-S * grow * ndtr(-a) + ref * disc * ndtr(-a + sq) + S * disc * v2 / (2 * b) * (
        ratio(ref) * ndtr(-a + root_term(0)) - np.exp(b * T) * ndtr(-a)))
    return float(base if X < m else disc * (X - m) + base)


def lookbackbycvgsg(Price, Rate, Time, Volatility, OptSpec, Strike=None, Extremum=None, DividendYield=0):
    """Continuously monitored lookback option (floating or fixed strike) in closed form.

    Without Strike the call pays S_T - min and the put max - S_T; Extremum is the running minimum (call) or maximum
    (put) so far (default: the current spot). With Strike the call pays max(max - Strike, 0) and the put
    max(Strike - min, 0); Extremum is then the running maximum (call) or minimum (put). A cost of carry of zero is
    handled by a tiny shift of 1e-7.

    Example: lookbackbycvgsg(100, 0.06, 0.5, 0.3, "call", None, 95, 0.02)
    """
    S, r, T, v, q, phi = np.broadcast_arrays(*[real(x, n) for x, n in (
        (Price, "Price"), (Rate, "Rate"), (Time, "Time"), (Volatility, "Volatility"),
        (DividendYield, "DividendYield"))], option_sign(OptSpec))
    positive(S, "Price")
    positive(T, "Time")
    positive(v, "Volatility")
    ext = S if Extremum is None else real(Extremum, "Extremum")
    positive(ext, "Extremum")
    if Strike is None:
        if np.any((phi > 0) & (ext > S)) or np.any((phi < 0) & (ext < S)):
            raise ValueError("Extremum must be a running minimum for calls (<= Price) and a maximum for puts (>= Price)")
        return each(lambda s, rr, t, vv, qq, ph, e: _lookback_one(s, rr, t, vv, qq, ph, None, e), S, r, T, v, q, phi, ext)
    X = real(Strike, "Strike")
    positive(X, "Strike")
    if np.any((phi > 0) & (ext < S)) or np.any((phi < 0) & (ext > S)):
        raise ValueError("Extremum must be a running maximum for calls (>= Price) and a minimum for puts (<= Price)")
    return each(lambda s, rr, t, vv, qq, ph, e, x: _lookback_one(s, rr, t, vv, qq, ph, x, e), S, r, T, v, q, phi, ext, X)


# ---- Asian ------------------------------------------------------------------------------------------------
def asianbykv(Price, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0):
    """Continuously averaged geometric Asian option in closed form (adjusted carry and volatility).

    The geometric average of a lognormal path is lognormal with volatility Vol/sqrt(3) and carry (b - Vol^2/6)/2.

    Example: asianbykv(100, 100, 0.05, 1, 0.25, "call", 0.02)
    """
    S, K, r, T, v, q, phi = _basic(Price, Strike, Rate, Time, Volatility, DividendYield, OptSpec)
    b = r - q
    b_adj, v_adj = 0.5 * (b - v * v / 6), v / np.sqrt(3)
    return shaped(black_scholes(S, K, r, T, v_adj, r - b_adj, phi))


def _levy_one(S, X, r, T, v, q, phi, avg, elapsed):
    b = r - q
    if abs(b) < 1e-9:
        b = 1e-9
    m1 = S * (np.exp(b * T) - 1) / (b * T)
    m2 = (2 * np.exp((2 * b + v * v) * T) * S * S / ((b + v * v) * (2 * b + v * v) * T * T)
          + 2 * S * S / (b * T * T) * (1 / (2 * b + v * v) - np.exp(b * T) / (b + v * v)))
    total = elapsed + T
    k_adj = (total * X - elapsed * avg) / T
    scale = T / total
    disc = np.exp(-r * T)
    if k_adj <= 0:  # the average is certain to end above the strike
        return float(scale * disc * (m1 - k_adj)) if phi > 0 else 0.0
    var = np.log(m2 / (m1 * m1))
    d1 = (0.5 * np.log(m2) - np.log(k_adj)) / np.sqrt(var)
    d2 = d1 - np.sqrt(var)
    return float(scale * disc * phi * (m1 * ndtr(phi * d1) - k_adj * ndtr(phi * d2)))


def asianbylevy(Price, Strike, Rate, Time, Volatility, OptSpec="call", DividendYield=0, *, AveragePrice=0,
                Elapsed=0):
    """Arithmetic-average Asian option by lognormal moment matching (continuous averaging, optional seasoning).

    The first two moments of the continuous arithmetic average over the remaining Time are matched by a lognormal.
    For an average that has already run for Elapsed years at AveragePrice the strike is shifted accordingly.

    Example: asianbylevy(100, 100, 0.05, 1, 0.25, "call", 0.02)
    """
    S, K, r, T, v, q, phi = _basic(Price, Strike, Rate, Time, Volatility, DividendYield, OptSpec)
    avg, el = np.broadcast_arrays(real(AveragePrice, "AveragePrice"), real(Elapsed, "Elapsed"))
    if np.any(el < 0):
        raise ValueError("Elapsed must be nonnegative")
    return each(_levy_one, S, K, r, T, v, q, phi, avg, el)


# ---- two-asset options ------------------------------------------------------------------------------------
def _pair(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr, Div1, Div2, allow_zero=False):
    arrays = np.broadcast_arrays(*[real(x, n) for x, n in (
        (Price1, "Price1"), (Price2, "Price2"), (Strike, "Strike"), (Rate, "Rate"), (Time, "Time"),
        (Vol1, "Vol1"), (Vol2, "Vol2"), (Corr, "Corr"), (Div1, "DividendYield1"), (Div2, "DividendYield2"))])
    for idx, name in ((0, "Price1"), (1, "Price2"), (4, "Time"), (5, "Vol1"), (6, "Vol2")):
        positive(arrays[idx], name)
    if allow_zero:
        if np.any(arrays[2] < 0):
            raise ValueError("Strike must be nonnegative")
    else:
        positive(arrays[2], "Strike")
    if np.any(np.abs(arrays[7]) >= 1):
        raise ValueError("Corr must lie strictly between -1 and 1")
    return arrays


def spreadbykirk(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr, OptSpec="call", DividendYield1=0,
                 DividendYield2=0):
    """Spread option on S1 - S2 with strike K by Kirk's approximation (second leg shifted by the strike).

    Exact for Strike = 0 (exchange option). Puts follow from put-call parity on forwards. Correlation is that of
    the log returns.

    Example: spreadbykirk(122, 120, 3, 0.1, 0.5, 0.2, 0.2, 0.5, "call")
    """
    S1, S2, K, r, T, v1, v2, rho, q1, q2 = _pair(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr,
                                                 DividendYield1, DividendYield2, allow_zero=True)
    phi = np.broadcast_to(option_sign(OptSpec), S1.shape)
    f1, f2 = S1 * np.exp((r - q1) * T), S2 * np.exp((r - q2) * T)
    w = f2 / (f2 + K)
    vol = np.sqrt(v1 ** 2 - 2 * rho * v1 * v2 * w + (v2 * w) ** 2)
    d1 = (np.log(f1 / (f2 + K)) + 0.5 * vol ** 2 * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    call = np.exp(-r * T) * (f1 * ndtr(d1) - (f2 + K) * ndtr(d2))
    put = call - np.exp(-r * T) * (f1 - f2 - K)
    return shaped(np.where(phi > 0, call, put))


def _stulz(S1, S2, X, r, T, v1, v2, rho, q1, q2):
    b1, b2 = r - q1, r - q2
    vol = np.sqrt(v1 ** 2 + v2 ** 2 - 2 * rho * v1 * v2)
    sq = np.sqrt(T)
    d = (np.log(S1 / S2) + (b1 - b2 + 0.5 * vol ** 2) * T) / (vol * sq)
    y1 = (np.log(S1 / X) + (b1 + 0.5 * v1 ** 2) * T) / (v1 * sq)
    y2 = (np.log(S2 / X) + (b2 + 0.5 * v2 ** 2) * T) / (v2 * sq)
    r1, r2 = (v1 - rho * v2) / vol, (v2 - rho * v1) / vol
    e1, e2, disc = S1 * np.exp((b1 - r) * T), S2 * np.exp((b2 - r) * T), np.exp(-r * T)
    cmax = (e1 * bvn_cdf(y1, d, r1) + e2 * bvn_cdf(y2, -d + vol * sq, r2)
            - X * disc * (1 - bvn_cdf(-y1 + v1 * sq, -y2 + v2 * sq, rho)))
    cmin = (e1 * bvn_cdf(y1, -d, -r1) + e2 * bvn_cdf(y2, d - vol * sq, -r2)
            - X * disc * bvn_cdf(y1 - v1 * sq, y2 - v2 * sq, rho))
    return cmax, cmin, vol


def _extreme(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr, OptSpec, q1, q2, want_max):
    S1, S2, X, r, T, v1, v2, rho, q1, q2 = _pair(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr, q1, q2)
    phi = np.broadcast_to(option_sign(OptSpec), S1.shape)
    cmax, cmin, vol = _stulz(S1, S2, X, r, T, v1, v2, rho, q1, q2)
    call = cmax if want_max else cmin
    if np.all(phi > 0):
        return shaped(call)
    disc = np.exp(-r * T)
    f1, f2 = S1 * np.exp((r - q1) * T), S2 * np.exp((r - q2) * T)
    d1 = (np.log(f1 / f2) + 0.5 * vol ** 2 * T) / (vol * np.sqrt(T))
    exchange = f1 * ndtr(d1) - f2 * ndtr(d1 - vol * np.sqrt(T))
    p1 = black_scholes(S1, X, r, T, v1, q1, -1.0)
    p2 = black_scholes(S2, X, r, T, v2, q2, -1.0)
    put_min = cmin - disc * (f1 - exchange - X)
    put = (p1 + p2 - put_min) if want_max else put_min
    return shaped(np.where(phi > 0, call, put))


def maxassetbystulz(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr, OptSpec="call", DividendYield1=0,
                    DividendYield2=0):
    """Option on the maximum of two lognormal assets (closed form with bivariate normal probabilities).

    The call pays max(max(S1, S2) - K, 0), the put max(K - max(S1, S2), 0).

    Example: maxassetbystulz(100, 105, 98, 0.07, 0.75, 0.2, 0.25, 0.4, "call")
    """
    return _extreme(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr, OptSpec, DividendYield1, DividendYield2, True)


def minassetbystulz(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr, OptSpec="call", DividendYield1=0,
                    DividendYield2=0):
    """Option on the minimum of two lognormal assets (closed form with bivariate normal probabilities).

    The call pays max(min(S1, S2) - K, 0), the put max(K - min(S1, S2), 0).

    Example: minassetbystulz(100, 105, 98, 0.07, 0.75, 0.2, 0.25, 0.4, "put")
    """
    return _extreme(Price1, Price2, Strike, Rate, Time, Vol1, Vol2, Corr, OptSpec, DividendYield1, DividendYield2, False)


def numeric_exotics_m34():
    return (barrierbybls, dblbarrierbybls, touchbybls, cashbybls, assetbybls, gapbybls, supersharebybls,
            chooserbybls, lookbackbycvgsg, asianbykv, asianbylevy, spreadbykirk, maxassetbystulz, minassetbystulz)
