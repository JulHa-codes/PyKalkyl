"""Noncentral chi-square, Student t and F distributions."""

import numpy as np

from .statistical_learning import _density_result, _distribution_data
from .statistical_probability import _nonnegative, _positive, _tail_operation


def _noncentral(family, operation, points, degrees, delta):
    from scipy import stats

    labels = ("First degrees of freedom", "Second degrees of freedom")
    arguments = ((points, "Evaluation points"), *zip(degrees, labels), (delta, "Noncentrality"))
    shape, dtype, data = _distribution_data(arguments)
    points, *degrees, delta = (np.broadcast_to(value, shape) for value in data)
    valid = np.isfinite(delta) if family == "t" else _nonnegative(delta)
    for df in degrees:
        valid = valid & (df > 0 if family == "t" else _positive(df))
    noncentral = {"chi2": stats.ncx2, "t": stats.nct, "f": stats.ncf}[family]
    central = getattr(stats, family)
    output = np.full(shape, np.nan)
    zero = valid & (delta == 0)
    gaussian = valid & np.isinf(degrees[0]) if family == "t" else np.zeros(shape, dtype=bool)
    remaining = valid & ~zero & ~gaussian
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        if (zero & ~gaussian).any():
            selected = zero & ~gaussian
            output[selected] = getattr(central, operation)(points[selected], *(d[selected] for d in degrees))
        if gaussian.any():
            output[gaussian] = getattr(stats.norm, operation)(points[gaussian], loc=delta[gaussian])
        if remaining.any():
            output[remaining] = getattr(noncentral, operation)(
                points[remaining], *(d[remaining] for d in degrees), delta[remaining]
            )
        if operation == "pdf" and family != "t":
            at_origin = remaining & (points == 0)
            if at_origin.any():
                central_limit = central.pdf(0, *(d[at_origin] for d in degrees))
                output[at_origin] = np.where(np.isinf(central_limit), np.inf,
                                             central_limit * np.exp(-delta[at_origin] / 2))
    return _density_result(output, shape, dtype)


def ncx2pdf(x, nu, delta):
    """Evaluate the noncentral chi-square density, with scalar expansion.

    Example: ncx2pdf([1, 4], 3, 2)
    """
    return _noncentral("chi2", "pdf", x, (nu,), delta)


def ncx2cdf(x, nu, delta, tail=None):
    """Evaluate the noncentral chi-square CDF or the survival probability with 'upper'.

    Example: ncx2cdf(100, 4, 2, 'upper')
    """
    return _noncentral("chi2", _tail_operation(tail), x, (nu,), delta)


def ncx2inv(p, nu, delta):
    """Evaluate noncentral chi-square quantiles at probabilities in [0, 1].

    Example: ncx2inv([0.05, 0.5, 0.95], 3, 2)
    """
    return _noncentral("chi2", "ppf", p, (nu,), delta)


def nctpdf(x, nu, delta):
    """Evaluate the noncentral Student t density, with scalar expansion.

    Example: nctpdf([0, 1, 2], 10, -1)
    """
    return _noncentral("t", "pdf", x, (nu,), delta)


def nctcdf(x, nu, delta, tail=None):
    """Evaluate the noncentral Student t CDF or its upper tail.

    Example: nctcdf(20, 99, 5, 'upper')
    """
    return _noncentral("t", _tail_operation(tail), x, (nu,), delta)


def nctinv(p, nu, delta):
    """Evaluate noncentral Student t quantiles at probabilities in [0, 1].

    Example: nctinv([0.05, 0.5, 0.95], 10, 1)
    """
    return _noncentral("t", "ppf", p, (nu,), delta)


def ncfpdf(x, nu1, nu2, delta):
    """Evaluate the noncentral F density, with scalar expansion.

    Example: ncfpdf([0.5, 1, 2], 5, 10, 2)
    """
    return _noncentral("f", "pdf", x, (nu1, nu2), delta)


def ncfcdf(x, nu1, nu2, delta, tail=None):
    """Evaluate the noncentral F CDF or its upper tail.

    Example: ncfcdf(6, 5, 10, 2, 'upper')
    """
    return _noncentral("f", _tail_operation(tail), x, (nu1, nu2), delta)


def ncfinv(p, nu1, nu2, delta):
    """Evaluate noncentral F quantiles at probabilities in [0, 1].

    Example: ncfinv([0.05, 0.5, 0.95], 5, 10, 2)
    """
    return _noncentral("f", "ppf", p, (nu1, nu2), delta)
