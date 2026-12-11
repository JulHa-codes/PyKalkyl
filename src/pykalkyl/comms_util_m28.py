"""Shared validation helpers for the M28 communications, aerospace, RF, array and navigation commands."""

import numpy as np


def real(value, label="Input"):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must contain finite real numbers")
    return a.astype(float)


def number(value, label="Input"):
    a = np.asarray(value)
    if a.dtype.kind not in "biufc" or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must contain finite numbers")
    return a.astype(complex if a.dtype.kind == "c" else float)


def scalar(value, label="Input"):
    a = real(value, label)
    if a.size != 1:
        raise ValueError(f"{label} must be a real scalar")
    return float(a.reshape(-1)[0])


def positive(value, label="Input"):
    a = real(value, label)
    if np.any(a <= 0):
        raise ValueError(f"{label} must be positive")
    return a


def ret(a):
    """Return Python floats for 0-d results and arrays otherwise."""
    a = np.asarray(a)
    return a.item() if a.ndim == 0 else a


def rows3(value, label, width=3):
    a = np.atleast_2d(real(value, label))
    if a.ndim != 2 or a.shape[1] != width:
        raise ValueError(f"{label} must be a row vector or matrix with {width} columns")
    return a


def columns(value, label, height):
    a = real(value, label)
    if a.ndim == 1:
        a = a.reshape(-1, 1) if a.size == height else a
    if a.ndim != 2 or a.shape[0] != height:
        raise ValueError(f"{label} must have {height} rows")
    return a


def prime(p, label="Field order"):
    if isinstance(p, (bool, np.bool_)) or int(p) != p or p < 2 or any(p % d == 0 for d in range(2, int(p ** .5) + 1)):
        raise ValueError(f"{label} must be a prime integer")
    return int(p)


def residues(value, p, label="Input"):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
        raise ValueError(f"{label} must contain integers")
    return np.mod(a.astype(np.int64), p)
