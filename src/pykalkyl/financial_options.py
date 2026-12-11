"""European Black-Scholes pricing, sensitivities, and volatility inversion."""

import numpy as np

from .optimization import _positive_scalar
from .robotics_transforms import _real


def _option_inputs(price, strike, rate, time, volatility, dividend):
    arrays = np.broadcast_arrays(*(_real(v, label) for v, label in zip(
        (price, strike, rate, time, volatility, dividend),
        ("Spot", "Strike", "Rate", "Time", "Volatility", "Yield"),
    )))
    spot, strike, rate, time, volatility, dividend = arrays
    if np.any((spot <= 0) | (strike <= 0) | (time < 0) | (volatility < 0)):
        raise ValueError("Spot and strike must be positive, and time and volatility must be nonnegative")
    return spot, strike, rate, time, volatility, dividend


def _discount(spot, strike, rate, time, dividend):
    with np.errstate(over="ignore", under="ignore"):
        log_s = np.log(spot) - dividend * time
        log_k = np.log(strike) - rate * time
        s, k = np.exp(log_s), np.exp(log_k)
    if not np.all(np.isfinite(s) & np.isfinite(k)):
        raise ValueError("Discounted values exceed floating-point range")
    return s, k, log_s, log_k


def _standardized(log_s, log_k, time, vol):
    width = vol * np.sqrt(time)
    diff = log_s - log_k
    initial = np.where(diff == 0, 0., np.copysign(np.inf, diff))
    standardized = np.divide(diff, width, out=initial, where=width > 0)
    return standardized + width / 2, standardized - width / 2


def _prices(s, k, log_s, log_k, t, v):
    from scipy.special import log_ndtr

    d1, d2 = _standardized(log_s, log_k, t, v)
    with np.errstate(invalid="ignore", under="ignore"):
        call_log = log_s + log_ndtr(d1)
        put_log = log_k + log_ndtr(-d2)
        call = -np.exp(call_log) * np.expm1(np.minimum(log_k + log_ndtr(d2) - call_log, 0.))
        put = -np.exp(put_log) * np.expm1(np.minimum(log_s + log_ndtr(-d1) - put_log, 0.))
    active = (v > 0) & (t > 0)
    call = np.where(active, call, np.maximum(s - k, 0.))
    put = np.where(active, put, np.maximum(k - s, 0.))
    return np.where(s > k, (s - k) + put, call), np.where(k > s, (k - s) + call, put)


def blsprice(Price, Strike, Rate, Time, Volatility, Yield=0):
    """Return European call and put prices with continuous dividends and rates.

    Finite real arrays broadcast. Zero time or volatility uses the discounted
    intrinsic values. Use consistent annualized rates and time units.

    Example: call, put = blsprice(100, 95, 0.075, 0.25, 0.313)
    """
    s, k, r, t, v, q = _option_inputs(Price, Strike, Rate, Time, Volatility, Yield)
    return _prices(*_discount(s, k, r, t, q), t, v)


def _greek_inputs(*args):
    s, k, r, t, v, q = _option_inputs(*args)
    if np.any((t == 0) | (v == 0)):
        raise ValueError("Option sensitivities require positive time and volatility")
    discounted_s, discounted_k, log_s, log_k = _discount(s, k, r, t, q)
    d1, d2 = _standardized(log_s, log_k, t, v)
    return s, r, t, v, q, discounted_s, discounted_k, d1, d2


def _normal_density(x):
    return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)


def blsdelta(Price, Strike, Rate, Time, Volatility, Yield=0):
    """Return European call and put price sensitivities per unit change in spot.

    Example: call_delta, put_delta = blsdelta(100, 95, 0.05, 1, 0.2)
    """
    from scipy.special import ndtr

    _, _, t, _, q, _, _, d1, _ = _greek_inputs(Price, Strike, Rate, Time, Volatility, Yield)
    discount = np.exp(-q * t)
    return discount * ndtr(d1), -discount * ndtr(-d1)


def blsgamma(Price, Strike, Rate, Time, Volatility, Yield=0):
    """Return the common call and put gamma per squared unit change in spot.

    Example: gamma = blsgamma(100, 95, 0.05, 1, 0.2)
    """
    s, _, t, v, q, _, _, d1, _ = _greek_inputs(Price, Strike, Rate, Time, Volatility, Yield)
    return np.exp(-q * t) * _normal_density(d1) / (s * v * np.sqrt(t))


def blsvega(Price, Strike, Rate, Time, Volatility, Yield=0):
    """Return the common call and put sensitivity per unit change in volatility.

    Example: vega = blsvega(100, 95, 0.05, 1, 0.2)
    """
    _, _, t, _, _, s, _, d1, _ = _greek_inputs(Price, Strike, Rate, Time, Volatility, Yield)
    return s * _normal_density(d1) * np.sqrt(t)


def blstheta(Price, Strike, Rate, Time, Volatility, Yield=0):
    """Return call and put theta per unit passage of calendar time.

    Example: call_theta, put_theta = blstheta(100, 95, 0.05, 1, 0.2)
    """
    from scipy.special import ndtr

    _, r, t, v, q, s, k, d1, d2 = _greek_inputs(Price, Strike, Rate, Time, Volatility, Yield)
    diffusion = -s * _normal_density(d1) * v / (2 * np.sqrt(t))
    return (diffusion + q * s * ndtr(d1) - r * k * ndtr(d2),
            diffusion - q * s * ndtr(-d1) + r * k * ndtr(-d2))


def blsrho(Price, Strike, Rate, Time, Volatility, Yield=0):
    """Return call and put sensitivities per unit change in the interest rate.

    Example: call_rho, put_rho = blsrho(100, 100, 0.05, 1, 0.2)
    """
    from scipy.special import ndtr

    _, _, t, _, _, _, k, _, d2 = _greek_inputs(Price, Strike, Rate, Time, Volatility, Yield)
    return k * t * ndtr(d2), -k * t * ndtr(-d2)


def blslambda(Price, Strike, Rate, Time, Volatility, Yield=0):
    """Return call and put elasticities, the relative spot sensitivities.

    Example: call_elasticity, put_elasticity = blslambda(100, 100, 0.05, 1, 0.2)
    """
    from scipy.special import ndtr

    _, _, _, _, _, s, _, d1, _ = _greek_inputs(Price, Strike, Rate, Time, Volatility, Yield)
    call, put = blsprice(Price, Strike, Rate, Time, Volatility, Yield)
    with np.errstate(divide="ignore", invalid="ignore"):
        return s * ndtr(d1) / call, -s * ndtr(-d1) / put


def _option_class(value):
    flags = np.asarray(value)
    if flags.dtype.kind == "b":
        return flags
    if flags.dtype.kind not in "US":
        raise ValueError("Class must contain logical indicators or 'call'/'put' labels")
    labels = np.char.lower(flags.astype(str))
    if np.any((labels != "call") & (labels != "put")):
        raise ValueError("Class must contain logical indicators or 'call'/'put' labels")
    return labels == "call"


def blsimpv(Price, Strike, Rate, Time, Value, *, Limit=10, Yield=0, Tolerance=1e-8, Class=True):
    """Recover European implied volatilities by a bounded scalar search per option.

    Class is a call/put label, logical indicator, or array. Quotes outside
    the attainable price range through Limit yield NaN.

    Example: volatility = blsimpv(100, 95, 0.075, 0.25, 10, Limit=0.5)
    """
    from scipy.optimize import brentq

    limit = _positive_scalar(Limit, "Limit")
    tolerance = _positive_scalar(Tolerance, "Tolerance")
    s, k, r, t, _, q = _option_inputs(Price, Strike, Rate, Time, 0., Yield)
    arrays = np.broadcast_arrays(*_discount(s, k, r, t, q), t, _real(Value, "Option price"),
                                 _option_class(Class))
    ds, dk, log_s, log_k, times, targets, call_flags = arrays
    results = np.full(ds.shape, np.nan)
    for index in np.ndindex(ds.shape):
        if times[index] <= 0:
            continue
        channel = 0 if call_flags[index] else 1
        target = targets[index]
        args = ds[index], dk[index], log_s[index], log_k[index], times[index]

        def price_error(volatility):
            return float(_prices(*args, volatility)[channel] - target)

        low, high = price_error(0.), price_error(limit)
        if low <= 0 <= high:
            results[index] = brentq(price_error, 0., limit, xtol=tolerance)
    return results[()]
