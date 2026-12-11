"""Extreme-value and discrete distributions, moments, and likelihoods."""

import numpy as np

from .catalog import _integer
from .statistical_distributions import _random_inputs
from .statistical_learning import _density_result, _distribution_data, _sample_vector
from .statistical_probability import _tail_operation


def _arguments(*values):
    return tuple((value, f"Argument {index}") for index, value in enumerate(values, 1))


def _draw(distribution, parameters, dimensions, seed, *, location_scale=False):
    shape, dtype, data, generator = _random_inputs(_arguments(*parameters), dimensions, seed)
    return _quantile_draw(distribution, shape, dtype, data, generator, location_scale)


def _quantile_draw(distribution, shape, dtype, data, generator, location_scale):
    # Inverse sampling lets invalid parameter elements produce NaN independently.
    options = {"loc": data[-1], "scale": data[-2]} if location_scale else {}
    parameters = data[:-2] if location_scale else data
    probability = np.maximum(generator.random(shape), np.nextafter(0., 1.))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = distribution.ppf(probability, *parameters, **options)
    return _density_result(result, shape, dtype)


def _location_scale(distribution, operation, points, shape_parameter, scale, location):
    shape, dtype, (x, k, sigma, mu) = _distribution_data(
        _arguments(points, shape_parameter, scale, location))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = getattr(distribution, operation)(x, k, loc=mu, scale=sigma)
    return _density_result(result, shape, dtype)


def _moments(distribution, parameters, nargout, *, location_scale=False):
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    shape, dtype, data = _distribution_data(_arguments(*parameters))
    options = {"loc": data[-1], "scale": data[-2]} if location_scale else {}
    variables = data[:-2] if location_scale else data
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = distribution.stats(*variables, moments="m" if count == 1 else "mv", **options)
    if count == 1:
        return _density_result(values, shape, dtype)
    return tuple(_density_result(value, shape, dtype) for value in values)


def _discrete_uniform(operation, points, n):
    shape, dtype, (x, upper) = _distribution_data(_arguments(points, n))
    valid = np.isfinite(upper) & (upper >= 1) & (upper == np.floor(upper))
    with np.errstate(divide="ignore", invalid="ignore"):
        value = operation(x, upper)
    return _density_result(np.where(valid & ~np.isnan(x), value, np.nan), shape, dtype)


def unidpdf(x, n):
    """Evaluate the discrete uniform probability mass on integers 1 through n.

    Example: unidpdf([0, 1, 2, 3, 4], 3)
    """
    return _discrete_uniform(
        lambda x, upper: np.where((x >= 1) & (x <= upper) & (x == np.floor(x)), 1 / upper, 0),
        x, n)


def unidcdf(x, n, tail=None):
    """Evaluate the discrete uniform CDF, with optional 'upper' survival probabilities.

    Example: unidcdf([0, 1, 2, 3, 4], 3)
    """
    if _tail_operation(tail) == "sf":
        return _discrete_uniform(lambda x, upper: np.clip(upper - np.floor(x), 0, upper) / upper, x, n)
    return _discrete_uniform(lambda x, upper: np.clip(np.floor(x), 0, upper) / upper, x, n)


def unidinv(p, n):
    """Return discrete uniform quantiles on 1 through n, including both endpoints.

    Example: unidinv([0, .5, 1], 7)
    """
    return _discrete_uniform(
        lambda x, upper: np.where((x >= 0) & (x <= 1), np.maximum(1, np.ceil(x * upper)), np.nan),
        p, n)


def unidrnd(n, *dimensions, seed=None):
    """Draw discrete uniform samples on 1 through n, with optional sizes and seed.

    Example: unidrnd(6, 2, 3, seed=42)
    """
    shape, dtype, (upper,), generator = _random_inputs(_arguments(n), dimensions, seed)
    return _density_result(unidinv(generator.random(shape), upper), shape, dtype)


def unidstat(n, *, nargout=1):
    """Return the discrete uniform mean and, optionally, its variance.

    Example: unidstat(6, nargout=2)
    """
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    mean = _discrete_uniform(lambda _, upper: 0.5 * upper + 0.5, 0, n)
    if count == 1:
        return mean
    variance = _discrete_uniform(lambda _, upper: (upper - 1) / 12 * (upper + 1), 0, n)
    return mean, variance


def _observation_data(x, censoring, frequency):
    values = _sample_vector(x, "Observations").astype(float, copy=False).ravel()
    censored = np.zeros(values.shape, dtype=bool)
    if censoring is not None and np.size(censoring):
        flags = _sample_vector(censoring, "Censoring").ravel()
        if flags.shape != values.shape or not np.all(np.isin(flags, (0, 1))):
            raise ValueError("Supply one binary censoring flag per observation")
        censored = flags.astype(bool)
    weights = np.ones(values.shape)
    if frequency is not None and np.size(frequency):
        weights = _sample_vector(frequency, "Frequency").astype(float, copy=False).ravel()
        if weights.shape != values.shape or not np.all(np.isfinite(weights) & (weights >= 0)):
            raise ValueError("Supply one finite nonnegative frequency per observation")
    selected = weights > 0
    if not np.all(np.isfinite(values[selected])):
        raise ValueError("Observations with positive frequency must be finite")
    return values[selected], censored[selected], weights[selected]


def _likelihood(distribution, params, x, censoring, frequency, shape_count, *, fixed_location=None):
    parameters = _sample_vector(params, "Parameters").astype(float, copy=False).ravel()
    if len(parameters) != shape_count + (2 if fixed_location is None else 1):
        raise ValueError("Supply the distribution parameter vector in documented order")
    values, censored, weights = _observation_data(x, censoring, frequency)
    shape_parameters = parameters[:shape_count]
    scale = parameters[shape_count]
    location = parameters[-1] if fixed_location is None else fixed_location
    if not np.all(np.isfinite(parameters)) or not scale > 0:
        return np.inf
    result = np.empty(len(values))
    result[~censored] = distribution.logpdf(values[~censored], *shape_parameters, loc=location, scale=scale)
    result[censored] = distribution.logsf(values[censored], *shape_parameters, loc=location, scale=scale)
    return float(-weights @ result) if not np.any(np.isnan(result)) else np.inf


def _fit_sample(x):
    values, _, _ = _observation_data(x, None, None)
    if len(values) < 2 or np.ptp(values) == 0:
        raise ValueError("Supply at least two distinct finite observations")
    return values


def gevpdf(x, k=0, sigma=1, mu=0):
    """Evaluate the generalized extreme-value density with scalar expansion.

    Example: gevpdf(3, 0.1, 2, 1)
    """
    from scipy.stats import genextreme

    return _location_scale(genextreme, "pdf", x, -np.asarray(k), sigma, mu)


def gevcdf(x, k=0, sigma=1, mu=0, tail=None):
    """Evaluate the generalized extreme-value CDF or 'upper' survival probability with scalar expansion.

    Example: gevcdf(3, 0.1, 2, 1)
    """
    from scipy.stats import genextreme

    if isinstance(k, str) and tail is None:
        tail, k = k, 0
    return _location_scale(genextreme, _tail_operation(tail), x, -np.asarray(k), sigma, mu)


def gevinv(p, k=0, sigma=1, mu=0):
    """Evaluate the generalized extreme-value quantile with scalar expansion.

    Example: gevinv(.95, 0.1, 2, 1)
    """
    from scipy.stats import genextreme

    return _location_scale(genextreme, "ppf", p, -np.asarray(k), sigma, mu)


def gevrnd(k=0, sigma=1, mu=0, *dimensions, seed=None):
    """Draw generalized extreme-value samples with optional sizes and NumPy seed.

    Example: gevrnd(0.1, 2, 1, 2, 3, seed=42)
    """
    from scipy.stats import genextreme

    return _draw(genextreme, (-np.asarray(k), sigma, mu), dimensions, seed, location_scale=True)


def gevstat(k, sigma, mu, *, nargout=1):
    """Return the generalized extreme-value mean and optional variance with scalar expansion.

    Example: gevstat(0.1, 2, 1, nargout=2)
    """
    from scipy.stats import genextreme

    return _moments(genextreme, (-np.asarray(k), sigma, mu), nargout, location_scale=True)


def gppdf(x, k=0, sigma=1, theta=0):
    """Evaluate the generalized Pareto density with scalar expansion.

    Example: gppdf(3, 0.1, 2, 1)
    """
    from scipy.stats import genpareto

    return _location_scale(genpareto, "pdf", x, k, sigma, theta)


def gpcdf(x, k=0, sigma=1, theta=0, tail=None):
    """Evaluate the generalized Pareto CDF or 'upper' survival probability with scalar expansion.

    Example: gpcdf(3, 0.1, 2, 1)
    """
    from scipy.stats import genpareto

    if isinstance(k, str) and tail is None:
        tail, k = k, 0
    return _location_scale(genpareto, _tail_operation(tail), x, k, sigma, theta)


def gpinv(p, k=0, sigma=1, theta=0):
    """Evaluate the generalized Pareto quantile with scalar expansion.

    Example: gpinv(.95, 0.1, 2, 1)
    """
    from scipy.stats import genpareto

    return _location_scale(genpareto, "ppf", p, k, sigma, theta)


def gprnd(k=0, sigma=1, theta=0, *dimensions, seed=None):
    """Draw generalized Pareto samples with optional sizes and NumPy seed.

    Example: gprnd(0.1, 2, 1, 2, 3, seed=42)
    """
    from scipy.stats import genpareto

    return _draw(genpareto, (k, sigma, theta), dimensions, seed, location_scale=True)


def gpstat(k, sigma, theta, *, nargout=1):
    """Return the generalized Pareto mean and optional variance with scalar expansion.

    Example: gpstat(0.1, 2, 1, nargout=2)
    """
    from scipy.stats import genpareto

    return _moments(genpareto, (k, sigma, theta), nargout, location_scale=True)


def chi2stat(nu, *, nargout=1):
    """Return the chi-square mean and optional variance.

    Example: chi2stat(5, nargout=2)
    """
    from scipy.stats import chi2

    return _moments(chi2, (nu,), nargout)


def fstat(nu1, nu2, *, nargout=1):
    """Return the F mean and optional variance.

    Example: fstat(5, 10, nargout=2)
    """
    from scipy.stats import f

    return _moments(f, (nu1, nu2,), nargout)


def tstat(nu, *, nargout=1):
    """Return the Student t mean and optional variance.

    Example: tstat(5, nargout=2)
    """
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    shape, dtype, (df,) = _distribution_data(_arguments(nu))
    mean = _density_result(np.where(df > 1, 0., np.nan), shape, dtype)
    if count == 1:
        return mean
    variance = np.divide(df, df - 2, out=np.full(df.shape, np.nan), where=(df > 2) & np.isfinite(df))
    return mean, _density_result(np.where(df == np.inf, 1., variance), shape, dtype)


def evstat(mu, sigma, *, nargout=1):
    """Return the minimum extreme-value mean and optional variance.

    Example: evstat(0, 1, nargout=2)
    """
    return _ev_moments(mu, sigma, nargout)


def ncx2stat(nu, delta, *, nargout=1):
    """Return the noncentral chi-square mean and optional variance.

    Example: ncx2stat(5, 2, nargout=2)
    """
    from scipy.stats import ncx2

    return _moments(ncx2, (nu, delta,), nargout)


def ncx2rnd(nu, delta, *dimensions, seed=None):
    """Draw noncentral chi-square samples with optional sizes and NumPy seed.

    Example: ncx2rnd(5, 2, 2, 3, seed=42)
    """
    from scipy.stats import ncx2

    return _draw(ncx2, (nu, delta), dimensions, seed)


def nctstat(nu, delta, *, nargout=1):
    """Return the noncentral Student t mean and optional variance.

    Example: nctstat(5, 2, nargout=2)
    """
    from scipy.stats import nct

    return _moments(nct, (nu, delta,), nargout)


def nctrnd(nu, delta, *dimensions, seed=None):
    """Draw noncentral Student t samples with optional sizes and NumPy seed.

    Example: nctrnd(5, 2, 2, 3, seed=42)
    """
    from scipy.stats import nct

    return _draw(nct, (nu, delta), dimensions, seed)


def ncfstat(nu1, nu2, delta, *, nargout=1):
    """Return the noncentral F mean and optional variance.

    Example: ncfstat(5, 10, 2, nargout=2)
    """
    from scipy.stats import ncf

    return _moments(ncf, (nu1, nu2, delta,), nargout)


def ncfrnd(nu1, nu2, delta, *dimensions, seed=None):
    """Draw noncentral F samples with optional sizes and NumPy seed.

    Example: ncfrnd(5, 10, 2, 2, 3, seed=42)
    """
    from scipy.stats import ncf

    return _draw(ncf, (nu1, nu2, delta), dimensions, seed)


def _ev_moments(mu, sigma, nargout):
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    shape, dtype, (location, scale) = _distribution_data(_arguments(mu, sigma))
    mean = _density_result(np.where(scale > 0, location - np.euler_gamma * scale, np.nan), shape, dtype)
    if count == 1:
        return mean
    variance = np.where(scale > 0, (np.pi / np.sqrt(6) * scale)**2, np.nan)
    return mean, _density_result(variance, shape, dtype)


def normlike(params, x, censoring=None, frequency=None):
    """Return the negative log likelihood for [mu, sigma]. Supports optional right censoring and frequencies.

    Example: normlike([0, 1], [1, 2, 3])
    """
    from scipy.stats import norm

    return _likelihood(norm, _sample_vector(params, "Parameters").ravel()[::-1], x, censoring, frequency, 0)


def explike(mu, x, censoring=None, frequency=None):
    """Return the negative log likelihood for [mu]. Supports optional right censoring and frequencies.

    Example: explike(2, [1, 2, 3])
    """
    from scipy.stats import expon

    return _likelihood(expon, mu, x, censoring, frequency, 0, fixed_location=0)


def gamlike(params, x, censoring=None, frequency=None):
    """Return the negative log likelihood for [a, b]. Supports optional right censoring and frequencies.

    Example: gamlike([2, 3], [1, 2, 3])
    """
    from scipy.stats import gamma

    return _likelihood(gamma, params, x, censoring, frequency, 1, fixed_location=0)


def evlike(params, x, censoring=None, frequency=None):
    """Return the negative log likelihood for [mu, sigma]. Supports optional right censoring and frequencies.

    Example: evlike([0, 1], [1, 2, 3])
    """
    from scipy.stats import gumbel_l

    return _likelihood(gumbel_l, _sample_vector(params, "Parameters").ravel()[::-1], x, censoring, frequency, 0)


def lognlike(params, x, censoring=None, frequency=None):
    """Return the negative log likelihood for [mu, sigma] on the log scale. Supports optional right censoring and frequencies.

    Example: lognlike([0, 1], [1, 2, 3])
    """
    from scipy.stats import norm

    parameters = _sample_vector(params, "Parameters").astype(float, copy=False)
    if parameters.size != 2:
        raise ValueError("Supply the log-scale mean and standard deviation")
    mu, sigma = parameters
    values, censored, weights = _observation_data(x, censoring, frequency)
    if sigma <= 0 or not np.all(np.isfinite(parameters)) or np.any(values[~censored] <= 0):
        return np.inf
    with np.errstate(divide="ignore"):
        logarithms = np.log(np.maximum(values, 0))
    result = np.empty(len(values))
    observed = logarithms[~censored]
    result[~censored] = norm.logpdf(observed, loc=mu, scale=sigma) - observed
    result[censored] = norm.logsf(logarithms[censored], loc=mu, scale=sigma)
    return float(-weights @ result)


def wbllike(params, x, censoring=None, frequency=None):
    """Return the negative log likelihood for [scale, shape]. Supports optional right censoring and frequencies.

    Example: wbllike([2, 3], [1, 2, 3])
    """
    from scipy.stats import weibull_min

    return _likelihood(weibull_min, _sample_vector(params, "Parameters").ravel()[::-1], x, censoring, frequency, 1, fixed_location=0)


def gevlike(params, x):
    """Return the negative log likelihood for [k, sigma, mu] on uncensored data.

    Example: gevlike([.2, 2, 0], [1, 2, 3])
    """
    from scipy.stats import genextreme

    parameters = _sample_vector(params, "Parameters").ravel()
    if len(parameters) != 3:
        raise ValueError("Supply shape, scale and location parameters")
    return _likelihood(genextreme, parameters * [-1, 1, 1], x, None, None, 1)


def gplike(params, x):
    """Return the negative log likelihood for [k, sigma] and a fixed zero threshold.

    Example: gplike([.2, 2], [1, 2, 3])
    """
    from scipy.stats import genpareto

    return _likelihood(genpareto, params, x, None, None, 1, fixed_location=0)


def betalike(params, x):
    """Return the negative beta log likelihood for [a, b] on [0, 1].

    Example: betalike([2, 3], [.2, .4, .6])
    """
    from scipy.stats import beta

    parameters = _sample_vector(params, "Parameters").ravel()
    if len(parameters) != 2:
        raise ValueError("Supply two beta shape parameters")
    return _likelihood(beta, [*parameters, 1], x, None, None, 2, fixed_location=0)


def evfit(x):
    """Estimate [location, scale] by uncensored minimum extreme-value maximum likelihood.

    Example: evfit([-3, -1, 0, .5, 2])
    """
    from scipy.stats import gumbel_l

    return np.asarray(gumbel_l.fit(_fit_sample(x)))


def gamfit(x):
    """Estimate [shape, scale] by maximum likelihood for uncensored positive data.

    Example: gamfit([.4, 1, 2, 3, 5])
    """
    from scipy.stats import gamma

    shape, _, scale = gamma.fit(_fit_sample(x), floc=0)
    return np.array([shape, scale])


def betafit(x):
    """Estimate [a, b] by maximum likelihood for uncensored data strictly within (0, 1).

    Example: betafit([.1, .2, .4, .7, .8])
    """
    from scipy.stats import beta

    a, b, _, _ = beta.fit(_fit_sample(x), floc=0, fscale=1)
    return np.array([a, b])


def raylfit(x, alpha=.05, *, nargout=1):
    """Estimate the Rayleigh scale and optionally its exact confidence interval.

    Example: raylfit([1, 2, 3, 4], nargout=2)
    """
    from scipy.stats import chi2
    from .noise import _real_scalar

    values, _, _ = _observation_data(x, None, None)
    probability = _real_scalar(alpha, "Alpha")
    count = _integer(nargout, 1, "Output count")
    if not values.size or np.any(values < 0) or not 0 < probability < 1 or count > 2:
        raise ValueError("Supply nonnegative observations, alpha in (0, 1), and up to two outputs")
    scale = values.max()
    estimate = 0. if scale == 0 else scale * np.sqrt(np.mean((values / scale)**2) / 2)
    if count == 1:
        return estimate
    dof = 2 * values.size
    bounds = [chi2.isf(probability / 2, dof), chi2.ppf(probability / 2, dof)]
    return estimate, (estimate * np.sqrt(dof / np.asarray(bounds)))[:, None]
