"""Gaussian error probabilities and binomial confidence limits."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar


def _as_real(values):
    array = np.asarray(values)
    if array.dtype.kind not in "uif":
        raise ValueError("Supply real numeric values")
    return array.astype(np.float32 if array.dtype == np.float32 else np.float64, copy=False)


def qfunc(x):
    """Return the standard-normal upper tail probability for each value.

    Supports real scalars or arrays and preserves single precision.

    Example: qfunc([0, 1, 8])
    """
    from scipy.special import ndtr

    return ndtr(-_as_real(x))


def qfuncinv(y):
    """Return the inverse standard-normal upper tail for probabilities in [0, 1].

    The endpoints map to positive and negative infinity. Invalid
    probabilities give NaN. Preserves single precision.

    Example: qfuncinv([0.5, 0.1, 0.01])
    """
    from scipy.special import ndtri

    return -ndtri(_as_real(y))


def berconfint(nerrs, ntrials, level=0.95):
    """Return the observed error rate and a two-sided binomial confidence interval.

    Supply scalar integer counts, with 0 <= nerrs <= ntrials and ntrials
    positive. The two-element interval column uses exact Clopper-Pearson
    limits at the given confidence level.

    Example: p, ci = berconfint(100, 1000000, 0.9)
    """
    from scipy.special import betaincinv, betainccinv

    errors = _integer(nerrs, 0, "Error count")
    trials = _integer(ntrials, 1, "Trial count")
    level = _real_scalar(level, "Confidence level")
    if errors > trials or not 0 <= level <= 1:
        raise ValueError("Require nerrs <= ntrials and a confidence level in [0, 1]")
    tail = (1 - level) / 2
    low = betaincinv(errors, trials - errors + 1, tail) if errors else 0.0
    high = betainccinv(errors + 1, trials - errors, tail) if errors < trials else 1.0
    return errors / trials, np.array([[low], [high]])
