"""Continuous distributions for real arrays with scalar expansion."""

import numpy as np

from .catalog import _integer, _shape
from .statistical_learning import _density_result, _distribution_data, _sample_vector, _upper_tail


def _evaluate(distribution, operation, arguments, *, scaled=False):
    shape, dtype, values = _distribution_data(arguments)
    method = getattr(distribution, operation)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        result = method(*values[:-1], scale=values[-1]) if scaled else method(*values)
    return _density_result(result, shape, dtype)


def _random_inputs(values, dimensions, seed):
    shape = None
    if dimensions:
        first = dimensions[0]
        if len(dimensions) == 1 and np.ndim(first):
            first = tuple(_sample_vector(first, "Size"))
        shape = _shape(first, dimensions[1:], square=True)
    shape, dtype, data = _distribution_data(values, shape)
    generator = np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))
    return shape, dtype, data, generator


def _valid_interval(lower, upper):
    return np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)


def unifpdf(x, a=0, b=1):
    """Evaluate the uniform density on the closed interval [a, b].

    Defaults are zero and one. Inputs support scalar expansion. A reversed
    or nonfinite interval gives NaN. At a collapsed interval the density
    at the single endpoint is infinite.

    Example: unifpdf([1, 2, 3, 4, 5], 2, 4)
    """
    shape, dtype, (points, lower, upper) = _distribution_data(((x, "x"), (a, "a"), (b, "b")))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        width = upper - lower
        height = np.where(np.isinf(width), 0.5 / (0.5 * upper - 0.5 * lower), 1 / width)
    inside = (points >= lower) & (points <= upper)
    result = np.where(_valid_interval(lower, upper) & ~np.isnan(points),
                      np.where(inside, height, 0), np.nan)
    return _density_result(result, shape, dtype)


def unifcdf(x, a=0, b=1, tail=None):
    """Evaluate the uniform CDF or the survival probability with 'upper'.

    Scalar expansion applies to points and endpoints. A collapsed interval
    is a point mass. Reversed or nonfinite endpoints give NaN.

    Example: unifcdf([1, 2, 3, 4, 5], 2, 4, "upper")
    """
    is_upper = _upper_tail(tail)
    shape, dtype, (points, lower, upper) = _distribution_data(((x, "x"), (a, "a"), (b, "b")))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        width = upper - lower
        numerator = upper - points if is_upper else points - lower
        scaled_num = 0.5 * upper - 0.5 * points if is_upper else 0.5 * points - 0.5 * lower
        fraction = np.where(np.isinf(width), scaled_num / (0.5 * upper - 0.5 * lower),
                            numerator / width)
    if is_upper:
        value = np.where(points >= upper, 0, np.where(points <= lower, 1, fraction))
    else:
        value = np.where(points >= upper, 1, np.where(points <= lower, 0, fraction))
    return _density_result(np.where(_valid_interval(lower, upper), value, np.nan), shape, dtype)


def unifinv(p, a=0, b=1):
    """Evaluate uniform quantiles with scalar expansion.

    Probabilities zero and one return a and b. Reversed or nonfinite
    endpoints and probabilities outside [0, 1] give NaN.

    Example: unifinv([0.25, 0.5, 0.75], -2, 2)
    """
    shape, dtype, (probability, lower, upper) = _distribution_data(((p, "p"), (a, "a"), (b, "b")))
    valid = _valid_interval(lower, upper) & (probability >= 0) & (probability <= 1)
    with np.errstate(invalid="ignore", over="ignore"):
        value = (1 - probability) * lower + probability * upper
    value = np.where(lower == upper, lower, value)
    return _density_result(np.where(valid, value, np.nan), shape, dtype)


def unifrnd(a, b, *dimensions, seed=None):
    """Draw uniform samples with scalar expansion and an optional NumPy seed.

    One nonnegative size produces a square array. Pass several sizes or a
    vector of sizes for another shape. With no sizes the endpoint arrays
    determine the output shape. Reversed or nonfinite endpoints give NaN.

    Example: unifrnd(-2, 2, 2, 3, seed=12)
    """
    shape, dtype, (lower, upper), generator = _random_inputs(((a, "a"), (b, "b")), dimensions, seed)
    unit = generator.random(shape)
    with np.errstate(invalid="ignore", over="ignore"):
        value = (1 - unit) * lower + unit * upper
    value = np.where(lower == upper, lower, value)
    return _density_result(np.where(_valid_interval(lower, upper), value, np.nan), shape, dtype)


def exppdf(x, mu=1):
    """Evaluate the exponential density for the positive mean mu.

    Scalar expansion applies to x and mu. The density is zero below zero.

    Example: exppdf([0, 1, 2], 2)
    """
    from scipy.stats import expon

    return _evaluate(expon, "pdf", ((x, "x"), (mu, "mu")), scaled=True)


def expcdf(x, mu=1, tail=None):
    """Evaluate the exponential CDF or accurate 'upper' tail probability.

    The mean mu defaults to 1. Supports scalar expansion. This numeric
    subset returns probabilities.

    Example: expcdf(12, 2, "upper")
    """
    from scipy.stats import expon

    if isinstance(mu, str) and tail is None:
        tail, mu = mu, 1
    operation = "sf" if _upper_tail(tail) else "cdf"
    return _evaluate(expon, operation, ((x, "x"), (mu, "mu")), scaled=True)


def expinv(p, mu=1):
    """Evaluate exponential quantiles for a positive mean, defaulting to 1.

    Scalar expansion applies. Probabilities zero and one return 0 and Inf.

    Example: expinv([0.25, 0.5, 0.75], 2)
    """
    from scipy.stats import expon

    return _evaluate(expon, "ppf", ((p, "p"), (mu, "mu")), scaled=True)


def exprnd(mu, *dimensions, seed=None):
    """Draw exponential samples for a mean array or scalar mu.

    Accepts sizes as individual arguments or a vector. One nonnegative
    size gives a square array. A seed reproduces the NumPy random stream.
    Invalid means give NaN.

    Example: exprnd(2, [2, 3], seed=12)
    """
    shape, dtype, (mean,), generator = _random_inputs(((mu, "mu"),), dimensions, seed)
    with np.errstate(invalid="ignore", over="ignore"):
        value = mean * generator.standard_exponential(shape)
    return _density_result(np.where(np.isfinite(mean) & (mean > 0), value, np.nan), shape, dtype)


def chi2pdf(x, nu):
    """Evaluate the chi-square density for positive degrees of freedom nu.

    Scalar expansion applies. The density at zero may be infinite.

    Example: chi2pdf(2, 3)
    """
    from scipy.stats import chi2

    return _evaluate(chi2, "pdf", ((x, "x"), (nu, "nu")))


def chi2cdf(x, nu, tail=None):
    """Evaluate the chi-square CDF or its 'upper' tail probability.

    Scalar expansion applies to x and the positive degrees of freedom nu.

    Example: chi2cdf(100, 2, "upper")
    """
    from scipy.stats import chi2

    operation = "sf" if _upper_tail(tail) else "cdf"
    return _evaluate(chi2, operation, ((x, "x"), (nu, "nu")))


def chi2inv(p, nu):
    """Evaluate chi-square quantiles for positive degrees of freedom nu.

    Scalar expansion applies. Probabilities zero and one return 0 and Inf.

    Example: chi2inv(0.95, 10)
    """
    from scipy.stats import chi2

    return _evaluate(chi2, "ppf", ((p, "p"), (nu, "nu")))


def fpdf(x, nu1, nu2):
    """Evaluate the F density using numerator and denominator degrees of freedom.

    Scalar expansion applies. Each distribution requires positive degrees of freedom.

    Example: fpdf([0.5, 1, 2], 3, 5)
    """
    from scipy.stats import f

    return _evaluate(f, "pdf", ((x, "x"), (nu1, "nu1"), (nu2, "nu2")))


def fcdf(x, nu1, nu2, tail=None):
    """Evaluate the F CDF or its 'upper' tail probability.

    Scalar expansion applies to x and both positive degrees of freedom.

    Example: fcdf(2, 5, 10, "upper")
    """
    from scipy.stats import f

    operation = "sf" if _upper_tail(tail) else "cdf"
    return _evaluate(f, operation, ((x, "x"), (nu1, "nu1"), (nu2, "nu2")))


def finv(p, nu1, nu2):
    """Evaluate F quantiles for positive numerator and denominator degrees of freedom.

    Scalar expansion applies. Probabilities zero and one return 0 and Inf.

    Example: finv(0.95, 5, 10)
    """
    from scipy.stats import f

    return _evaluate(f, "ppf", ((p, "p"), (nu1, "nu1"), (nu2, "nu2")))


def gamcdf(x, a, b=1, tail=None):
    """Evaluate the gamma CDF or its 'upper' tail probability.

    a is the positive shape and b is the positive scale, defaulting to 1.
    Inputs support scalar expansion. The numeric subset returns probabilities.

    Example: gamcdf(9, 2, 3, "upper")
    """
    from scipy.stats import gamma

    if isinstance(b, str) and tail is None:
        tail, b = b, 1
    operation = "sf" if _upper_tail(tail) else "cdf"
    return _evaluate(gamma, operation, ((x, "x"), (a, "a"), (b, "b")), scaled=True)


def gaminv(p, a, b=1):
    """Evaluate gamma quantiles with positive shape a and positive scale b.

    The scale defaults to 1. Supports scalar expansion. Probabilities zero
    and one return 0 and Inf.

    Example: gaminv([0.1, 0.5, 0.9], 2, 3)
    """
    from scipy.stats import gamma

    return _evaluate(gamma, "ppf", ((p, "p"), (a, "a"), (b, "b")), scaled=True)
