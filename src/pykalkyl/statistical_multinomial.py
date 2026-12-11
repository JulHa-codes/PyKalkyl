"""Multinomial and hypergeometric probabilities and sample generation."""

import numpy as np

from .catalog import _integer
from .statistical_distributions import _random_inputs
from .statistical_learning import _density_result, _distribution_data, _sample_vector
from .statistical_moments import _moments
from .statistical_multivariate import _rng
from .statistical_probability import _count, _tail_operation
from .statistics import _numeric_array


def _multinomial_rows(value, label):
    original = _numeric_array(value, label)
    data = np.atleast_2d(original)
    if data.ndim != 2 or not data.shape[1]:
        raise ValueError(f"{label} must be a row vector or matrix with category columns")
    return data.astype(float, copy=False), original.dtype


def _multinomial_probabilities(p):
    probabilities, dtype = _multinomial_rows(p, "Probabilities")
    if probabilities.shape[1] == 1:
        probabilities = probabilities.T
    sums = probabilities.sum(axis=1)
    tolerance = 4 * np.finfo(np.float32 if dtype == np.float32 else np.float64).eps
    valid = (np.isfinite(probabilities) & (probabilities >= 0)).all(axis=1) & (abs(sums - 1) <= tolerance)
    result = probabilities.copy()
    result[valid] /= sums[valid, None]
    return result, valid, dtype


def mnpdf(x, p):
    """Return multinomial probability masses for row-wise category counts.

    One row of counts or probabilities broadcasts across the other input.

    Example: mnpdf([[1, 2], [2, 1]], [0.25, 0.75])
    """
    from scipy.special import gammaln, xlogy

    counts, dtype = _multinomial_rows(x, "Counts")
    probabilities, valid, probability_dtype = _multinomial_probabilities(p)
    if counts.shape[1] != probabilities.shape[1]:
        raise ValueError("Counts and probabilities must have the same number of categories")
    counts, probabilities = np.broadcast_arrays(counts, probabilities)
    good_count = _count(counts).all(axis=1)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        log_mass = (gammaln(counts.sum(axis=1) + 1) - gammaln(counts + 1).sum(axis=1)
                    + xlogy(counts, probabilities).sum(axis=1))
        mass = np.where(good_count, np.exp(log_mass), 0)
    mass = np.where(valid & ~np.isnan(counts).any(axis=1), mass, np.nan)
    output_dtype = np.float32 if np.float32 in (dtype, probability_dtype) else np.float64
    return mass.astype(output_dtype)[:, None]


def mnrnd(n, p, m=None, *, seed=None):
    """Sample row-wise multinomial count vectors from outcome probabilities.

    Supply one trial count per probability row or a shared count. A single
    distribution can be repeated m times. An optional seed uses NumPy's RNG.

    Example: mnrnd(10, [0.25, 0.75], 4, seed=7)
    """
    trials = _sample_vector(n, "Trials").astype(float)
    probabilities, valid, dtype = _multinomial_probabilities(p)
    if m is not None and (trials.size != 1 or len(probabilities) != 1):
        raise ValueError("M applies to a single multinomial distribution")
    count = max(trials.size, len(probabilities)) if m is None else _integer(m, 1, "Sample count")
    trials = np.broadcast_to(trials, (count,))
    probs = np.broadcast_to(probabilities, (count, probabilities.shape[1]))
    valid = np.broadcast_to(valid, (count,)) & _count(trials) & (trials < 2**63)
    output = np.full(probs.shape, np.nan, dtype=np.float32 if dtype == np.float32 else float)
    if valid.any():
        output[valid] = _rng(seed).multinomial(trials[valid].astype(np.int64), probs[valid])
    return output


def _hypergeometric_parameters(m, k, n):
    return ((m, "Population size"), (k, "Number of marked items"), (n, "Sample size"))


def _valid_hypergeometric(m, k, n):
    return _count(m) & (m > 0) & _count(k) & _count(n) & (k <= m) & (n <= m)


def _hypergeometric(operation, x, m, k, n):
    from scipy.stats import hypergeom

    shape, dtype, (value, m, k, n) = _distribution_data(((x, "X"), *_hypergeometric_parameters(m, k, n)))
    result = getattr(hypergeom, operation)(value, m, k, n)
    if operation == "ppf":
        result = np.where(value == 0, np.maximum(0, n - (m - k)), result)
    return _density_result(np.where(_valid_hypergeometric(m, k, n), result, np.nan), shape, dtype)


def hygepdf(x, m, k, n):
    """Evaluate mass at x marked items in n draws from m items with k marked.

    Example: hygepdf([0, 1, 2], 10, 3, 4)
    """
    return _hypergeometric("pmf", x, m, k, n)


def hygecdf(x, m, k, n, tail=None):
    """Evaluate hypergeometric probabilities or the upper tail with 'upper'.

    Example: hygecdf(2, 10, 3, 4, 'upper')
    """
    return _hypergeometric(_tail_operation(tail), x, m, k, n)


def hygeinv(p, m, k, n):
    """Evaluate hypergeometric quantiles at probabilities between zero and one.

    Example: hygeinv([0.1, 0.5, 0.9], 10, 3, 4)
    """
    return _hypergeometric("ppf", p, m, k, n)


def hygernd(m, k, n, *dimensions, seed=None):
    """Draw hypergeometric counts with scalar expansion and an optional seed.

    Example: hygernd(10, 3, 4, 2, 3, seed=2)
    """
    shape, dtype, parameters, rng = _random_inputs(_hypergeometric_parameters(m, k, n), dimensions, seed)
    m, k, n = (np.broadcast_to(x, shape) for x in parameters)
    valid = _valid_hypergeometric(m, k, n)
    output = np.full(shape, np.nan)
    normal_size = valid & (k < 10**9) & ((m - k) < 10**9)
    if normal_size.any():
        marked, unmarked, draws = (x[normal_size].astype(np.int64) for x in (k, m - k, n))
        output[normal_size] = rng.hypergeometric(marked, unmarked, draws)
    large = valid & ~normal_size
    if large.any():
        output[large] = hygeinv(rng.random(np.count_nonzero(large)), m[large], k[large], n[large])
    return _density_result(output, shape, dtype)


def hygestat(m, k, n, *, nargout=1):
    """Return hypergeometric mean and optional variance for sampling without replacement.

    Example: mean, variance = hygestat(10, 3, 4, nargout=2)
    """
    shape, dtype, (m, k, n) = _distribution_data(_hypergeometric_parameters(m, k, n))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        p = k / m
        mean = n * p
        variance = np.where(m == 1, 0, mean * (1 - p) * ((m - n) / (m - 1)))
    return _moments(nargout, shape, dtype, _valid_hypergeometric(m, k, n), mean, variance)
