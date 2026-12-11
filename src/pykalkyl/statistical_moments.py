"""Population moments for several standard distributions."""

import numpy as np

from .statistical_learning import _density_result, _distribution_data, _outputs
from .statistical_probability import _count, _nonnegative, _positive, _probability


def _moments(nargout, shape, dtype, valid, mean, variance):
    return _outputs(nargout, *(_density_result(np.where(valid, x, np.nan), shape, dtype)
                               for x in (mean, variance)))


def betastat(a, b, *, nargout=1):
    """Return the beta mean and, with two outputs, variance for positive shapes.

    Example: mean_beta, var_beta = betastat(2, 3, nargout=2)
    """
    shape, dtype, (a, b) = _distribution_data(((a, "a"), (b, "b")))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scale = np.maximum(a, b)
        mean = (a / scale) / (a / scale + b / scale)
        variance = mean * ((b / scale) / (a / scale + b / scale)) / (a + b + 1)
    return _moments(nargout, shape, dtype, _positive(a) & _positive(b), mean, variance)


def gamstat(a, b, *, nargout=1):
    """Return the gamma mean and optional variance for shape a and scale b.

    Example: mean_gamma, var_gamma = gamstat(2, 3, nargout=2)
    """
    shape, dtype, (a, b) = _distribution_data(((a, "a"), (b, "b")))
    with np.errstate(over="ignore", invalid="ignore"):
        mean = a * b
        variance = mean * b
    return _moments(nargout, shape, dtype, _positive(a) & _positive(b), mean, variance)


def normstat(mu, sigma, *, nargout=1):
    """Return the normal mean and optional variance for positive sigma.

    Example: mean_normal, var_normal = normstat(5, 2, nargout=2)
    """
    shape, dtype, (mu, sigma) = _distribution_data(((mu, "Mu"), (sigma, "Sigma")))
    with np.errstate(over="ignore"):
        return _moments(nargout, shape, dtype, np.isfinite(mu) & _positive(sigma), mu, sigma**2)


def expstat(mu, *, nargout=1):
    """Return the exponential mean and optional variance for positive scale mu.

    Example: mean_exp, var_exp = expstat(3, nargout=2)
    """
    shape, dtype, (mu,) = _distribution_data(((mu, "Mu"),))
    with np.errstate(over="ignore"):
        return _moments(nargout, shape, dtype, _positive(mu), mu, mu**2)


def binostat(n, p, *, nargout=1):
    """Return the binomial mean and optional variance, expanding scalar arguments.

    Example: mean_binom, var_binom = binostat(10, 0.2, nargout=2)
    """
    shape, dtype, (n, p) = _distribution_data(((n, "N"), (p, "P")))
    with np.errstate(invalid="ignore", over="ignore"):
        mean = n * p
        variance = mean * (1 - p)
    return _moments(nargout, shape, dtype, _count(n) & _probability(p), mean, variance)


def poisstat(rate, *, nargout=1):
    """Return the Poisson mean and optional variance, each equal to the rate.

    Example: mean_pois, var_pois = poisstat([1, 5], nargout=2)
    """
    shape, dtype, (rate,) = _distribution_data(((rate, "Rate"),))
    return _moments(nargout, shape, dtype, _nonnegative(rate), rate, rate)
