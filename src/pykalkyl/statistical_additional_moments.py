"""Moments of common distribution families used in statistical workflows."""

from math import pi, sqrt

import numpy as np

from .statistical_learning import _distribution_data
from .statistical_moments import _moments
from .statistical_probability import _positive, _probability


def lognstat(mu, sigma, *, nargout=1):
    """Return lognormal mean and optional variance using the log-space parameters.

    Example: m, v = lognstat(0, 1, nargout=2)
    """
    shape, dtype, (mu, sigma) = _distribution_data(((mu, "Mu"), (sigma, "Sigma")))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        squared = sigma**2
        center = mu + squared / 2
        log_factor = squared + np.log(-np.expm1(-squared))
        mean, variance = np.exp(center), np.exp(2 * center + log_factor)
    return _moments(nargout, shape, dtype, np.isfinite(mu) & _positive(sigma), mean, variance)


def wblstat(a, b, *, nargout=1):
    """Return Weibull mean and optional variance for scale a and shape b.

    Example: m, v = wblstat(2, 3, nargout=2)
    """
    from scipy.special import gammaln

    shape, dtype, (a, b) = _distribution_data(((a, "Scale"), (b, "Shape")))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        u = 1 / b
        g1, g2 = gammaln(1 + u), gammaln(1 + 2 * u)
        log_mean = np.log(a) + g1
        # For small u, the leading log-Gamma difference avoids cancellation.
        diff = np.where(u < 1e-6, (pi**2 / 6) * u**2, g2 - 2 * g1)
        log_var = 2 * np.log(a) + g2 + np.log(-np.expm1(-diff))
        mean, variance = np.exp(log_mean), np.exp(log_var)
        variance = np.where(np.isposinf(g2), np.inf, variance)
    return _moments(nargout, shape, dtype, _positive(a) & _positive(b), mean, variance)


def unifstat(a, b, *, nargout=1):
    """Return continuous uniform mean and optional variance on [a, b].

    Example: m, v = unifstat(0, 1, nargout=2)
    """
    shape, dtype, (a, b) = _distribution_data(((a, "Lower endpoint"), (b, "Upper endpoint")))
    with np.errstate(over="ignore", invalid="ignore"):
        mean = a / 2 + b / 2
        variance = (b / sqrt(12) - a / sqrt(12))**2
    return _moments(nargout, shape, dtype, np.isfinite(a) & np.isfinite(b) & (a < b), mean, variance)


def raylstat(b, *, nargout=1):
    """Return Rayleigh mean and optional variance for scale b.

    Example: m, v = raylstat(1, nargout=2)
    """
    shape, dtype, (b,) = _distribution_data(((b, "Scale"),))
    with np.errstate(over="ignore", invalid="ignore"):
        mean = sqrt(pi / 2) * b
        variance = ((2 - pi / 2) * b) * b
    return _moments(nargout, shape, dtype, _positive(b), mean, variance)


def geostat(p, *, nargout=1):
    """Return the geometric failure-count mean and optional variance.

    Example: m, v = geostat([0.25, 0.5], nargout=2)
    """
    shape, dtype, (p,) = _distribution_data(((p, "Probability"),))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        mean = (1 - p) / p
        variance = mean / p
    return _moments(nargout, shape, dtype, _probability(p), mean, variance)


def nbinstat(r, p, *, nargout=1):
    """Return the negative-binomial failure-count mean and optional variance.

    Example: m, v = nbinstat(5, 0.5, nargout=2)
    """
    shape, dtype, (r, p) = _distribution_data(((r, "Successes"), (p, "Probability")))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        mean = (r * (1 - p)) / p
        variance = mean / p
    return _moments(nargout, shape, dtype, _positive(r) & _probability(p), mean, variance)
