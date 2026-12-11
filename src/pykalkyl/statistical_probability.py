"""Additional continuous and discrete probability functions for dense real arrays."""

from math import log, pi

import numpy as np

from .statistical_distributions import _random_inputs
from .statistical_learning import _density_result, _distribution_data, _upper_tail


def _positive(value):
    return np.isfinite(value) & (value > 0)


def _probability(value):
    return (value >= 0) & (value <= 1)


def _nonnegative(value):
    return np.isfinite(value) & (value >= 0)


def _count(value):
    return _nonnegative(value) & (np.floor(value) == value)


def _continuous(distribution, operation, arguments, *, location=False, scale=False):
    shape, dtype, (points, *parameters) = _distribution_data(arguments)
    keywords = {}
    valid = True
    if scale:
        keywords["scale"] = parameters.pop()
        valid = _positive(keywords["scale"])
    if location:
        keywords["loc"] = parameters.pop()
        valid = valid & np.isfinite(keywords["loc"])
    for parameter in parameters:
        valid = valid & _positive(parameter)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        value = getattr(distribution, operation)(points, *parameters, **keywords)
    if operation == "pdf":
        value = np.where(np.isinf(points), 0, value)
    return _density_result(np.where(valid, value, np.nan), shape, dtype)


def _tail_operation(tail):
    return "sf" if _upper_tail(tail) else "cdf"


def _optional_tail(first, second, tail):
    if isinstance(first, str):
        if isinstance(second, str) or tail is not None:
            raise ValueError("Supply the tail option only once")
        return None, second, first
    if isinstance(second, str):
        if tail is not None:
            raise ValueError("Supply the tail option only once")
        return first, None, second
    return first, second, tail


def _draw(method, arguments, predicates, dimensions, seed):
    shape, dtype, parameters, rng = _random_inputs(arguments, dimensions, seed)
    valid = np.ones(shape, dtype=bool)
    for value, predicate in zip(parameters, predicates):
        valid &= predicate(value)
    output = np.full(shape, np.nan)
    if valid.any():
        selected = [np.broadcast_to(value, shape)[valid] for value in parameters]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            output[valid] = (getattr(rng, method)(*selected) if isinstance(method, str)
                             else method(rng, *selected))
    return _density_result(output, shape, dtype)


def betapdf(x, a, b):
    """Evaluate the beta density on [0, 1] for positive shapes a and b.

    Supports scalar expansion and singular densities at the endpoints.

    Example: betapdf([0, 0.5, 1], 2, 2)
    """
    from scipy.stats import beta

    return _continuous(beta, "pdf", ((x, "x"), (a, "a"), (b, "b")))


def betacdf(x, a, b, tail=None):
    """Evaluate the beta CDF or the accurate 'upper' tail probability.

    Beta shape parameters must be positive. Supports scalar expansion.

    Example: betacdf(0.5, 2, 3, "upper")
    """
    from scipy.stats import beta

    return _continuous(beta, _tail_operation(tail), ((x, "x"), (a, "a"), (b, "b")))


def betainv(p, a, b):
    """Evaluate beta quantiles for positive shapes a and b.

    Probabilities zero and one return the endpoints of the unit interval.

    Example: betainv([0.25, 0.5, 0.75], 2, 2)
    """
    from scipy.stats import beta

    return _continuous(beta, "ppf", ((p, "p"), (a, "a"), (b, "b")))


def betarnd(a, b, *dimensions, seed=None):
    """Draw beta samples for positive shapes with an optional NumPy seed.

    A single size gives a square array. Pass multiple sizes or a size vector
    for other output shapes. Array parameters support scalar expansion.

    Example: betarnd(2, 3, 2, 4, seed=3)
    """
    return _draw("beta", ((a, "a"), (b, "b")), (_positive, _positive), dimensions, seed)


def gampdf(x, a, b=1):
    """Evaluate the gamma density with positive shape a and scale b.

    The scale defaults to one. Supports scalar expansion.

    Example: gampdf([0, 1, 2], 2)
    """
    from scipy.stats import gamma

    return _continuous(gamma, "pdf", ((x, "x"), (a, "a"), (b, "b")), scale=True)


def gamrnd(a, b, *dimensions, seed=None):
    """Draw gamma samples with shape a and scale b.

    Supports scalar expansion, optional sizes and a repeatable NumPy seed.

    Example: gamrnd(2, 3, [2, 4], seed=3)
    """
    return _draw("gamma", ((a, "a"), (b, "b")), (_positive, _positive), dimensions, seed)


def _lognormal(operation, x, mu, sigma):
    from scipy.special import ndtr, ndtri

    shape, dtype, (points, location, scale) = _distribution_data(
        ((x, "x or probability"), (mu, "mu"), (sigma, "sigma"))
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        if operation == "ppf":
            result = np.exp(location + scale * ndtri(points))
        else:
            logs = np.log(points)
            z = (logs - location) / scale
            if operation == "pdf":
                result = np.exp(-0.5 * z**2 - logs - log(2 * pi) / 2 - np.log(scale))
                result = np.where((points <= 0) | np.isinf(points), 0, result)
            elif operation == "sf":
                result = np.where(points <= 0, 1, ndtr(-z))
            else:
                result = np.where(points <= 0, 0, ndtr(z))
    return _density_result(np.where(np.isfinite(location) & _positive(scale), result, np.nan),
                           shape, dtype)


def lognpdf(x, mu=0, sigma=1):
    """Evaluate the lognormal density for log-mean mu and positive log-deviation sigma.

    Defaults to zero and one. Inputs support scalar expansion.

    Example: lognpdf([0, 1, 2])
    """
    return _lognormal("pdf", x, mu, sigma)


def logncdf(x, mu=0, sigma=1, tail=None):
    """Evaluate the lognormal CDF or, with 'upper', its survival probability.

    The parameters are the mean and standard deviation on the logarithmic
    scale. The numeric subset returns probabilities.

    Example: logncdf([1, 2], 0, 1, "upper")
    """
    mu, sigma, tail = _optional_tail(mu, sigma, tail)
    return _lognormal(_tail_operation(tail), x, 0 if mu is None else mu,
                      1 if sigma is None else sigma)


def logninv(p, mu=0, sigma=1):
    """Evaluate lognormal quantiles for positive log-deviation sigma.

    Probabilities zero and one give zero and infinity. Supports scalar
    expansion and computes with mu directly on the logarithmic scale.

    Example: logninv([0.25, 0.5, 0.75], 0, 1)
    """
    return _lognormal("ppf", p, mu, sigma)


def lognrnd(mu, sigma, *dimensions, seed=None):
    """Draw lognormal samples using log-scale parameters and an optional seed.

    Sigma zero gives exp(mu). Choose several sizes or a size vector to
    set the output shape.

    Example: lognrnd(0, 1, [2, 4], seed=3)
    """
    return _draw("lognormal", ((mu, "mu"), (sigma, "sigma")), (np.isfinite, _nonnegative),
                 dimensions, seed)


def _weibull(operation, x, a, b):
    from scipy.stats import weibull_min

    return _continuous(weibull_min, operation, ((x, "x"), (b, "Shape"), (a, "Scale")), scale=True)


def wblpdf(x, a=1, b=1):
    """Evaluate the Weibull density with scale a and shape b.

    Both parameters are positive and default to one. Supports scalar expansion.

    Example: wblpdf([0, 1, 2], 2, 3)
    """
    return _weibull("pdf", x, a, b)


def wblcdf(x, a=1, b=1, tail=None):
    """Evaluate the Weibull CDF or 'upper' tail for scale a and shape b.

    Supports scalar expansion and returns probabilities for numeric inputs.

    Example: wblcdf(3, 2, 4, "upper")
    """
    a, b, tail = _optional_tail(a, b, tail)
    return _weibull(_tail_operation(tail), x, 1 if a is None else a, 1 if b is None else b)


def wblinv(p, a=1, b=1):
    """Evaluate Weibull quantiles with scale a and shape b.

    The positive parameters default to one. Supports scalar expansion.

    Example: wblinv([0.25, 0.5, 0.75], 2, 3)
    """
    return _weibull("ppf", p, a, b)


def wblrnd(a, b, *dimensions, seed=None):
    """Draw Weibull samples with scale a, shape b and an optional NumPy seed.

    Array parameters support scalar expansion and optional output sizes.

    Example: wblrnd(2, 3, 2, 4, seed=3)
    """
    def samples(rng, scale, shape):
        return scale * rng.weibull(shape)

    return _draw(samples, ((a, "Scale"), (b, "Shape")), (_positive, _positive), dimensions, seed)


def _extreme_value(operation, x, mu, sigma):
    from scipy.stats import gumbel_l

    return _continuous(gumbel_l, operation, ((x, "x"), (mu, "mu"), (sigma, "sigma")),
                       location=True, scale=True)


def evpdf(x, mu=0, sigma=1):
    """Evaluate the type-I extreme value density for minima.

    The location mu defaults to zero and the positive scale sigma defaults
    to one. Supports scalar expansion.

    Example: evpdf([-1, 0, 1])
    """
    return _extreme_value("pdf", x, mu, sigma)


def evcdf(x, mu=0, sigma=1, tail=None):
    """Evaluate the type-I minimum extreme value CDF or its 'upper' tail.

    Supports scalar expansion and returns numeric probabilities.

    Example: evcdf([0, 1], 0, 1, "upper")
    """
    mu, sigma, tail = _optional_tail(mu, sigma, tail)
    return _extreme_value(_tail_operation(tail), x, 0 if mu is None else mu,
                          1 if sigma is None else sigma)


def evinv(p, mu=0, sigma=1):
    """Evaluate type-I minimum extreme value quantiles.

    The location and positive scale default to zero and one.

    Example: evinv([0.25, 0.5, 0.75])
    """
    return _extreme_value("ppf", p, mu, sigma)


def evrnd(mu, sigma, *dimensions, seed=None):
    """Draw type-I minimum extreme value samples with optional sizes and seed.

    mu is a finite location and sigma is a positive scale.

    Example: evrnd(0, 1, 2, 4, seed=3)
    """
    def samples(rng, location, scale):
        return -rng.gumbel(-location, scale)

    return _draw(samples, ((mu, "mu"), (sigma, "sigma")), (np.isfinite, _positive), dimensions, seed)


def raylpdf(x, b):
    """Evaluate the Rayleigh density with positive scale b.

    Values below zero have density zero. Supports scalar expansion.

    Example: raylpdf([0, 1, 2], 1)
    """
    from scipy.stats import rayleigh

    return _continuous(rayleigh, "pdf", ((x, "x"), (b, "b")), scale=True)


def raylcdf(x, b=1, tail=None):
    """Evaluate the Rayleigh CDF or its 'upper' survival probability.

    Scale b defaults to one. Supports scalar expansion.

    Example: raylcdf(2, 1, "upper")
    """
    from scipy.stats import rayleigh

    if isinstance(b, str) and tail is None:
        tail, b = b, 1
    return _continuous(rayleigh, _tail_operation(tail), ((x, "x"), (b, "b")), scale=True)


def raylinv(p, b):
    """Evaluate Rayleigh quantiles for positive scale b.

    Probabilities zero and one yield zero and infinity.

    Example: raylinv([0.25, 0.5, 0.75], 1)
    """
    from scipy.stats import rayleigh

    return _continuous(rayleigh, "ppf", ((p, "p"), (b, "b")), scale=True)


def raylrnd(b, *dimensions, seed=None):
    """Draw Rayleigh samples with positive scale, optional sizes and seed.

    Array parameters support scalar expansion.

    Example: raylrnd(1, 2, 4, seed=3)
    """
    return _draw("rayleigh", ((b, "b"),), (_positive,), dimensions, seed)


def _geometric(operation, data, p):
    shape, dtype, (points, success) = _distribution_data(((data, "x or probability"), (p, "Success probability")))
    valid = _probability(success) & ~np.isnan(points)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        log_failure = np.log1p(-success)
        if operation == "pdf":
            result = success * np.exp(points * log_failure)
            result = np.where(points == 0, success, result)
            result = np.where((points >= 0) & np.isfinite(points) & (points == np.floor(points)), result, 0)
        elif operation == "ppf":
            result = np.maximum(0, np.ceil(np.log1p(-points) / log_failure) - 1)
            previous = -np.expm1(result * log_failure)
            actual = -np.expm1((result + 1) * log_failure)
            result = np.where((result > 0) & (previous >= points), result - 1,
                              np.where(actual < points, result + 1, result))
            result = np.where((points == 1) | (success == 0), np.inf, result)
            result = np.where((points == 0) | (success == 1), 0, result)
            valid &= _probability(points)
        else:
            exponent = (np.floor(points) + 1) * log_failure
            exponent = np.where(np.isposinf(points), -np.inf, np.where(points < 0, 0, exponent))
            result = np.exp(exponent) if operation == "sf" else -np.expm1(exponent)
    return _density_result(np.where(valid, result, np.nan), shape, dtype)


def geopdf(x, p):
    """Evaluate geometric probability mass for failures before the first success.

    Noninteger and negative counts have zero mass. Supports scalar expansion.

    Example: geopdf([0, 1, 2], 0.25)
    """
    return _geometric("pdf", x, p)


def geocdf(x, p, tail=None):
    """Evaluate the geometric CDF or the strict 'upper' tail.

    The count records failures before the first success. Thresholds use
    their floor. Success probability zero puts the waiting count at infinity.

    Example: geocdf(10, 0.25, "upper")
    """
    return _geometric(_tail_operation(tail), x, p)


def geoinv(y, p):
    """Evaluate geometric quantiles for the number of failures before success.

    The smallest possible finite count is zero. Success probability zero
    yields an infinite waiting count for positive quantile probabilities.

    Example: geoinv([0.25, 0.5, 0.75], 0.25)
    """
    return _geometric("ppf", y, p)


def geornd(p, *dimensions, seed=None):
    """Draw geometric failure counts with optional sizes and a NumPy seed.

    Success probabilities range from zero to one. Probability zero returns
    infinity and probability one returns zero.

    Example: geornd(0.25, 2, 4, seed=3)
    """
    def samples(rng, success):
        draws = rng.random(success.shape)
        waiting = np.ceil(np.log1p(-draws) / np.log1p(-success)) - 1
        return np.where(success == 0, np.inf, np.maximum(0, waiting))

    return _draw(samples, ((p, "Success probability"),), (_probability,), dimensions, seed)


def _success(value):
    return _probability(value) & (value > 0)


def _negative_binomial(operation, x, r, p):
    from scipy.stats import nbinom

    shape, dtype, (points, successes, probability) = _distribution_data(
        ((x, "x or probability"), (r, "r"), (p, "Success probability"))
    )
    valid = _positive(successes) & _success(probability)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        result = getattr(nbinom, operation)(points, successes, probability)
    if operation == "ppf":
        endpoint = _probability(points) & ((points == 0) | (probability == 1))
        result = np.where(endpoint, 0, result)
    return _density_result(np.where(valid, result, np.nan), shape, dtype)


def nbinpdf(x, r, p):
    """Evaluate negative binomial mass for failures before r successes.

    The shape r can be any positive real. The success probability lies in (0, 1].

    Example: nbinpdf([0, 1, 2], 2, 0.5)
    """
    return _negative_binomial("pmf", x, r, p)


def nbincdf(x, r, p, tail=None):
    """Evaluate the negative binomial CDF or the strict 'upper' tail.

    Supports scalar expansion and positive real shape r. Thresholds are floored.

    Example: nbincdf(5, 2, 0.5, "upper")
    """
    return _negative_binomial(_tail_operation(tail), x, r, p)


def nbininv(y, r, p):
    """Evaluate negative binomial failure-count quantiles.

    Shape r must be positive and the success probability lies in (0, 1].

    Example: nbininv([0.25, 0.5, 0.75], 2, 0.5)
    """
    return _negative_binomial("ppf", y, r, p)


def nbinrnd(r, p, *dimensions, seed=None):
    """Draw negative binomial failure counts with optional sizes and seed.

    Accepts positive real r and success probabilities in (0, 1].

    Example: nbinrnd(2, 0.5, 2, 4, seed=3)
    """
    return _draw("negative_binomial", ((r, "r"), (p, "Success probability")),
                 (_positive, _success), dimensions, seed)


def binoinv(y, n, p):
    """Evaluate binomial quantiles for n trials and success probability p.

    The trial count must be a nonnegative integer. The result at probability
    zero is zero. Degenerate probability-zero and probability-one models
    put positive quantiles at zero and n, respectively.

    Example: binoinv([0.25, 0.5, 0.75], 8, 0.5)
    """
    from scipy.stats import binom

    shape, dtype, (points, trials, success) = _distribution_data(
        ((y, "Quantile probability"), (n, "Trial count"), (p, "Success probability"))
    )
    valid = _count(trials) & _probability(success) & _probability(points)
    with np.errstate(invalid="ignore", over="ignore"):
        result = binom.ppf(points, trials, success)
    result = np.where((points == 0) | (success == 0), 0, result)
    return _density_result(np.where(valid, result, np.nan), shape, dtype)


def binornd(n, p, *dimensions, seed=None):
    """Draw binomial success counts with optional sizes and a NumPy seed.

    Accepts nonnegative integer trial counts below 2**63 and probabilities
    in [0, 1]. Inputs support scalar expansion.

    Example: binornd(8, 0.5, 2, 4, seed=3)
    """
    def trials(value):
        return _count(value) & (value < 2**63)

    def samples(rng, count, probability):
        return rng.binomial(count.astype(np.int64), probability)

    return _draw(samples, ((n, "Trial count"), (p, "Success probability")),
                 (trials, _probability), dimensions, seed)


def poissinv(p, rate):
    """Evaluate Poisson count quantiles for nonnegative rates.

    Probability zero gives zero. Rate zero gives a degenerate count of zero.

    Example: poissinv([0.25, 0.5, 0.75], 3)
    """
    from scipy.stats import poisson

    shape, dtype, (points, intensity) = _distribution_data(((p, "p"), (rate, "Rate")))
    valid = _probability(points) & _nonnegative(intensity)
    with np.errstate(invalid="ignore", over="ignore"):
        result = poisson.ppf(points, intensity)
    result = np.where((points == 0) | (intensity == 0), 0, result)
    return _density_result(np.where(valid, result, np.nan), shape, dtype)


def poissrnd(rate, *dimensions, seed=None):
    """Draw Poisson counts with optional sizes and a NumPy seed.

    Nonnegative rates support scalar expansion and follow the NumPy
    generator's supported range. A rate of zero always returns zero.

    Example: poissrnd(3, 2, 4, seed=3)
    """
    return _draw("poisson", ((rate, "Rate"),), (_nonnegative,), dimensions, seed)


def chi2rnd(nu, *dimensions, seed=None):
    """Draw chi-square samples for positive degrees of freedom.

    Supports scalar expansion, optional sizes and a NumPy seed.

    Example: chi2rnd(4, 2, 4, seed=3)
    """
    return _draw("chisquare", ((nu, "Degrees of freedom"),), (_positive,), dimensions, seed)


def trnd(nu, *dimensions, seed=None):
    """Draw Student t samples for positive degrees of freedom.

    Infinite degrees of freedom draw from the standard normal limit. Pass
    optional output sizes and a NumPy seed.

    Example: trnd(4, 2, 4, seed=3)
    """
    def samples(rng, df):
        finite = np.isfinite(df)
        output = np.empty_like(df)
        output[finite] = rng.standard_t(df[finite])
        output[~finite] = rng.standard_normal(np.count_nonzero(~finite))
        return output

    return _draw(samples, ((nu, "Degrees of freedom"),), (lambda value: value > 0,), dimensions, seed)


def frnd(nu1, nu2, *dimensions, seed=None):
    """Draw F samples for positive numerator and denominator degrees of freedom.

    Supports scalar expansion, optional sizes and a NumPy seed.

    Example: frnd(4, 9, 2, 4, seed=3)
    """
    return _draw("f", ((nu1, "Numerator degrees of freedom"), (nu2, "Denominator degrees of freedom")),
                 (_positive, _positive), dimensions, seed)
