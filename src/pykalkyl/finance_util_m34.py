"""Shared helpers for the M34 finance commands: validation, option-type parsing, bivariate normal CDF."""

import numpy as np
from scipy.special import ndtr, roots_legendre

_GL_NODES, _GL_WEIGHTS = roots_legendre(80)


def real(value, name="Input"):
    """Finite real numeric array (floats)."""
    try:
        arr = np.asarray(value)
    except Exception:
        raise ValueError(f"{name} must contain finite real numbers") from None
    if arr.dtype.kind not in "biuf" or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite real numbers")
    return arr.astype(float)


def scalar(value, name="Input"):
    arr = real(value, name)
    if arr.size != 1:
        raise ValueError(f"{name} must be a scalar")
    return float(arr.reshape(-1)[0])


def vector(value, name="Input", minimum=1):
    arr = real(value, name)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1 or arr.size < minimum:
        raise ValueError(f"{name} must be a vector with at least {minimum} element(s)")
    return arr


def matrix(value, name="Input", min_rows=1, min_cols=1):
    arr = real(value, name)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < min_rows or arr.shape[1] < min_cols:
        raise ValueError(f"{name} must be a matrix with at least {min_rows} rows and {min_cols} columns")
    return arr


def shaped(array):
    array = np.asarray(array)
    return array[()] if array.ndim == 0 else array


def positive(array, name):
    if np.any(np.asarray(array) <= 0):
        raise ValueError(f"{name} must be positive")
    return array


def nonnegative(array, name):
    if np.any(np.asarray(array) < 0):
        raise ValueError(f"{name} must be nonnegative")
    return array


def option_sign(spec, name="OptSpec"):
    """Return +1 for calls and -1 for puts (array for lists of strings)."""
    items = np.asarray(spec, dtype=object)
    flat = []
    for item in items.reshape(-1):
        text = str(item).strip().lower() if isinstance(item, str) else ""
        if text in ("call", "c"):
            flat.append(1.0)
        elif text in ("put", "p"):
            flat.append(-1.0)
        else:
            raise ValueError(f"{name} must be 'call' or 'put'")
    return np.array(flat, dtype=float).reshape(items.shape)


def exercise_style(style):
    text = str(style).strip().lower() if isinstance(style, str) else ""
    if text not in ("european", "american"):
        raise ValueError("ExerciseStyle must be 'european' or 'american'")
    return text == "american"


def choice(value, allowed, name):
    text = str(value).strip().lower() if isinstance(value, str) else ""
    for option in allowed:
        if text == option.lower():
            return option
    raise ValueError(f"{name} must be one of {', '.join(repr(a) for a in allowed)}")


def each(function, *arrays):
    """Apply a scalar function over broadcast arrays and return a float or ndarray."""
    arrays = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in arrays])
    out = np.empty(arrays[0].shape)
    for idx in np.ndindex(out.shape):
        out[idx] = function(*[float(a[idx]) for a in arrays])
    return shaped(out)


def bvn_cdf(a, b, rho):
    """Bivariate standard normal CDF P(X<=a, Y<=b) with correlation rho (|rho| <= 1), vectorized.

    Uses Plackett's identity with the substitution rho = sin(theta) and Gauss-Legendre quadrature.
    """
    a, b, rho = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                                    np.asarray(rho, dtype=float))
    if np.any(np.abs(rho) > 1 + 1e-12):
        raise ValueError("Correlation must lie in [-1, 1]")
    rho = np.clip(rho, -1.0, 1.0)
    upper = np.arcsin(rho)
    theta = (upper[..., None] / 2) * (_GL_NODES + 1)  # nodes in [0, upper]
    s, c2 = np.sin(theta), np.maximum(np.cos(theta) ** 2, 1e-300)
    aa, bb = a[..., None], b[..., None]
    integrand = np.exp(-(aa * aa + bb * bb - 2 * aa * bb * s) / (2 * c2)) / (2 * np.pi)
    integral = (upper / 2) * (integrand * _GL_WEIGHTS).sum(axis=-1)
    return np.clip(ndtr(a) * ndtr(b) + integral, 0.0, 1.0)


def black_scholes(spot, strike, rate, time, vol, div, sign):
    """European option value, vectorized over broadcast arrays; sign is +1 (call) or -1 (put)."""
    root = vol * np.sqrt(time)
    d1 = (np.log(spot / strike) + (rate - div + 0.5 * vol * vol) * time) / root
    d2 = d1 - root
    return sign * (spot * np.exp(-div * time) * ndtr(sign * d1) - strike * np.exp(-rate * time) * ndtr(sign * d2))
