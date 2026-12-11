"""Small shared validation helpers for the M34 control commands."""

import numpy as np

from .control import TransferFunction
from .linear_systems import StateSpace, _state, ss


def as_int(value, minimum, name):
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "iuf" or not np.isfinite(array.item()) \
            or float(array.item()) != round(float(array.item())):
        raise ValueError(f"{name} must be an integer scalar")
    number = int(array.item())
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return number


def as_float(value, name):
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "iuf" or not np.isfinite(array.item()):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(array.item())


def as_positive(value, name):
    number = as_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def as_matrix(value, name, *, column=False):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or array.ndim > 2 or not array.size:
        raise ValueError(f"{name} must be a nonempty real matrix")
    array = array.astype(float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    if array.ndim < 2:
        return array.reshape(-1, 1) if column else array.reshape(1, -1)
    return array


def as_vector(value, name, *, size=None):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or array.ndim > 2 or not array.size or (array.ndim == 2 and 1 not in array.shape):
        raise ValueError(f"{name} must be a nonempty real vector")
    array = array.astype(float).ravel()
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    if size is not None and array.size != size:
        raise ValueError(f"{name} must have {size} elements")
    return array


def real_state(sys, name="sys"):
    """Return the dense state-space form of a tf, zpk or ss model with real data."""
    if not isinstance(sys, (TransferFunction, StateSpace)):
        raise TypeError(f"{name} must be a model created by tf, zpk or ss")
    model = _state(sys)
    for part in (model.A, model.B, model.C, model.D):
        if np.iscomplexobj(part):
            raise ValueError("Complex models are not supported")
    return model


def symmetric(m):
    return (m + m.T) / 2


def block_diag_models(models):
    """Append state-space models (block-diagonal input/output structure)."""
    if not models:
        raise ValueError("Supply at least one model")
    ts = models[0].Ts
    if any(m.Ts != ts for m in models):
        raise ValueError("All models must share the same sample time")
    n = sum(m.A.shape[0] for m in models)
    p = sum(m.D.shape[0] for m in models)
    q = sum(m.D.shape[1] for m in models)
    a, b, c, d = np.zeros((n, n)), np.zeros((n, q)), np.zeros((p, n)), np.zeros((p, q))
    i = j = k = 0
    for m in models:
        ni, pi, qi = m.A.shape[0], m.D.shape[0], m.D.shape[1]
        a[i:i + ni, i:i + ni] = m.A
        b[i:i + ni, k:k + qi] = m.B
        c[j:j + pi, i:i + ni] = m.C
        d[j:j + pi, k:k + qi] = m.D
        i, j, k = i + ni, j + pi, k + qi
    return ss(a, b, c, d, ts)


def check_options(options, allowed, command):
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise ValueError(f"{command} does not accept the option {unknown[0]}")
