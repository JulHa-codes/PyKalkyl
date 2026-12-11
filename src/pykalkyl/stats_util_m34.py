"""Shared helpers for the M34 statistics and econometrics commands."""

import numpy as np
from scipy import stats


def num(value, label):
    """Real numeric array (floats), rejecting strings, objects and complex values."""
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise TypeError(f"{label} must be real numeric")
    return array.astype(float)


def vec(value, label, minimum=1):
    array = num(value, label).ravel()
    if array.size < minimum:
        raise ValueError(f"{label} must be a vector with at least {minimum} element(s)")
    return array


def mat(value, label, min_rows=1):
    array = num(value, label)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] < min_rows or array.shape[1] < 1:
        raise ValueError(f"{label} must be a matrix with at least {min_rows} row(s)")
    return array


def scalar(value, label, *, positive=False, nonnegative=False, integer=False, minimum=None):
    array = np.asarray(value)
    if array.dtype.kind not in "buif" or array.size != 1:
        raise TypeError(f"{label} must be a real scalar")
    x = float(array.ravel()[0])
    if not np.isfinite(x):
        raise ValueError(f"{label} must be finite")
    if integer and x != round(x):
        raise ValueError(f"{label} must be an integer")
    if positive and x <= 0:
        raise ValueError(f"{label} must be positive")
    if nonnegative and x < 0:
        raise ValueError(f"{label} must be nonnegative")
    if minimum is not None and x < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return int(x) if integer else x


def alpha_value(alpha):
    a = scalar(alpha, "Alpha")
    if not 0 < a < 1:
        raise ValueError("Alpha must lie strictly between 0 and 1")
    return a


def rng_for(seed):
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(int(scalar(seed, "seed")))


def hessian(f, x, rel=1e-4):
    """Central finite-difference Hessian of a scalar function."""
    x = np.asarray(x, float)
    n = x.size
    h = rel * np.maximum(np.abs(x), 1.0)
    H = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def pinv_cov(H):
    """Inverse of an information matrix, falling back to the pseudo-inverse."""
    try:
        cov = np.linalg.inv(H)
        if np.all(np.isfinite(cov)) and np.all(np.diag(cov) >= 0):
            return cov
    except np.linalg.LinAlgError:
        pass
    return np.linalg.pinv(H)


def normal_quantile(alpha):
    return float(stats.norm.ppf(1 - alpha / 2))


def jsonable(value):
    """Recursively convert NumPy values into plain Python containers."""
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
