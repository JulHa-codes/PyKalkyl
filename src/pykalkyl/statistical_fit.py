"""Distribution parameter estimates and empirical survival functions."""

import numpy as np

from .statistical_learning import _outputs, _sample_vector
from .statistics import _numeric_array


def _fit_alpha(alpha):
    if alpha is None or not np.size(alpha):
        return 0.05
    value = _numeric_array(alpha, "Alpha")
    if value.size != 1 or not 0 <= value.item() <= 1:
        raise ValueError("Alpha must be a scalar in [0, 1]")
    return float(value.item())


def _weighted_vector(x, censoring=None, freq=None):
    data = _sample_vector(x, "Data").astype(float, copy=False)
    censored = (np.zeros(data.size) if censoring is None or not np.size(censoring)
                else _sample_vector(censoring, "Censoring"))
    weight = (np.ones(data.size) if freq is None or not np.size(freq)
              else _sample_vector(freq, "Frequency").astype(float, copy=False))
    if censored.size != data.size or weight.size != data.size:
        raise ValueError("Censoring and frequency must match the data length")
    if np.isinf(weight).any() or np.any(weight < 0):
        raise ValueError("Frequencies must be finite nonnegative values")
    if np.any(~np.isin(censored, [0, 1]) & ~np.isnan(censored)):
        raise ValueError("Censoring indicators must be zero or one")
    keep = (weight > 0) & ~np.isnan(data) & ~np.isnan(censored)
    if not keep.any() or np.isinf(data[keep]).any():
        raise ValueError("Supply at least one finite positively weighted observation")
    with np.errstate(over="ignore"):
        total_weight = weight[keep].sum()
    if not np.isfinite(total_weight):
        raise ValueError("The total frequency must be finite")
    return data[keep], censored[keep].astype(bool), weight[keep]


def _fit_matrix(data):
    array = _numeric_array(data, "Data").astype(float, copy=False)
    if array.ndim > 2 or not array.size or np.isinf(array).any():
        raise ValueError("Supply a nonempty vector or matrix without infinities")
    if array.ndim < 2 or 1 in array.shape:
        return array.reshape(-1, 1), True
    return array, False


def _normal_estimates(data, weight, alpha):
    from scipy.stats import chi2, t

    count = weight.sum()
    mean = np.average(data, weights=weight)
    degrees = count - 1
    variation = np.sum(weight * (data - mean)**2)
    sd = np.sqrt(variation / degrees) if degrees > 0 else 0.0
    if degrees <= 0:
        return mean, sd, np.full((2, 1), np.nan), np.full((2, 1), np.nan)
    if variation == 0:
        return mean, sd, np.full((2, 1), mean), np.zeros((2, 1))

    margin = t.isf(alpha / 2, degrees) * sd / np.sqrt(count)
    bounds = np.array([[mean - margin], [mean + margin]])
    with np.errstate(divide="ignore"):
        scale_bounds = np.sqrt(variation / np.array([[chi2.isf(alpha / 2, degrees)],
                                                      [chi2.ppf(alpha / 2, degrees)]]))
    return mean, sd, bounds, scale_bounds


def normfit(x, alpha=0.05, *, freq=None, nargout=1):
    """Estimate a normal mean and standard deviation from an uncensored vector.

    Uses the square root of the unbiased variance estimate. Omits NaNs and
    optionally uses frequency weights. nargout selects the mean, standard
    deviation, and their two-sided confidence intervals in that order.

    Example: mu, sigma, muci, sigmaci = normfit([1, 2, 3, 4], nargout=4)
    """
    alpha = _fit_alpha(alpha)
    data, _, weight = _weighted_vector(x, freq=freq)
    return _outputs(nargout, *_normal_estimates(data, weight, alpha))


def expfit(x, alpha=0.05, censoring=None, freq=None, *, nargout=1):
    """Estimate the exponential mean and its confidence interval.

    Evaluates matrix columns independently and omits NaNs. Vectors also
    support right-censoring indicators and nonnegative frequencies. Set
    nargout=2 to include the chi-square interval.

    Example: mu, ci = expfit([1, 2, 4, 5], nargout=2)
    """
    from scipy.stats import chi2

    alpha = _fit_alpha(alpha)
    array, vector = _fit_matrix(x)
    if vector:
        data, censored, weight = _weighted_vector(x, censoring, freq)
        if np.any(data < 0):
            raise ValueError("Exponential observations must be nonnegative")
        totals = np.array([np.dot(data, weight)])
        events = np.array([weight[~censored].sum()])
    else:
        if (censoring is not None and np.size(censoring)) or (freq is not None and np.size(freq)):
            raise ValueError("Censoring and frequency weights require vector data")
        if np.any(array < 0):
            raise ValueError("Exponential observations must be nonnegative")
        totals = np.nansum(array, axis=0)
        events = np.count_nonzero(~np.isnan(array), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(events > 0, totals / events, np.nan)
        degrees = 2 * events
        limits = 2 * totals / np.vstack((chi2.isf(alpha / 2, degrees), chi2.ppf(alpha / 2, degrees)))
    limits[:, (events > 0) & (totals == 0)] = 0
    return _outputs(nargout, means.item() if vector else means[None, :], limits)


def unifit(x, alpha=0.05, *, nargout=1):
    """Estimate the lower and upper endpoints of a uniform distribution.

    Uses the sample minimum and maximum, omitting NaNs in each column.
    nargout selects from the lower endpoint, upper endpoint and their
    confidence intervals. Intervals follow the standard endpoint expansion.

    Example: low, high, lci, hci = unifit([1, 2, 3, 4], nargout=4)
    """
    alpha = _fit_alpha(alpha)
    data, vector = _fit_matrix(x)
    count = np.count_nonzero(~np.isnan(data), axis=0)
    lower = np.min(data, axis=0, initial=np.inf, where=~np.isnan(data))
    upper = np.max(data, axis=0, initial=-np.inf, where=~np.isnan(data))
    lower, upper = np.where(count, lower, np.nan), np.where(count, upper, np.nan)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        extension = (upper - lower) * np.expm1(-np.log(alpha) / count)
    extension = np.where((count >= 2) & (upper == lower) & (alpha > 0), 0, extension)
    extension = np.where(count >= 1, np.where((count == 1) | (alpha == 0), np.inf, extension), np.nan)
    return _outputs(nargout, lower.item() if vector else lower[None, :],
                    upper.item() if vector else upper[None, :],
                    np.vstack((lower - extension, lower)), np.vstack((upper, upper + extension)))


def wblfit(x, alpha=0.05, censoring=None, freq=None, *, nargout=1):
    """Estimate Weibull scale and shape using maximum likelihood.

    Accepts positive vector observations, right-censoring and frequencies.
    With nargout=2 also return a log-scale asymptotic confidence interval
    for each parameter as columns. Omits NaNs.

    Example: params, ci = wblfit([1, 2, 2.5, 4, 5], nargout=2)
    """
    from scipy.optimize import brentq
    from scipy.special import logsumexp
    from scipy.stats import norm

    alpha = _fit_alpha(alpha)
    data, censored, weight = _weighted_vector(x, censoring, freq)
    events = weight[~censored].sum()
    if np.any(data <= 0) or events <= 0:
        raise ValueError("Weibull data must be positive and include an observed event")
    logged = np.log(data)
    anchor = logged.max()
    centered = logged - anchor
    event_mean = np.average(centered[~censored], weights=weight[~censored])
    if event_mean == 0:
        raise ValueError("Weibull likelihood has no finite maximum for these observations")

    def profile_score(shape):
        tilt = np.exp(shape * centered) * weight
        return 1 / shape + event_mean - np.average(centered, weights=tilt)

    high = 1.0
    while profile_score(high) > 0:
        high *= 2
    shape = brentq(profile_score, np.finfo(float).eps, high, xtol=np.finfo(float).tiny)
    log_total = logsumexp(shape * centered, b=weight) - np.log(events)
    log_scale = anchor + log_total / shape
    with np.errstate(over="ignore", under="ignore"):
        estimate = np.array([[np.exp(log_scale), shape]])
    if nargout == 1:
        return estimate
    residual = shape * centered - log_total
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        tilted = np.exp(residual) * weight
    cross = -shape * np.dot(tilted, residual)
    info = np.array([[shape**2 * tilted.sum(), cross],
                     [cross, events + np.dot(tilted, residual**2)]])
    delta = norm.isf(alpha / 2) * np.sqrt(np.diag(np.linalg.inv(info)))
    with np.errstate(over="ignore", under="ignore"):
        interval = np.exp([log_scale, np.log(shape)] + np.vstack((-delta, delta)))
    return _outputs(nargout, estimate, interval)


def lognfit(x, alpha=0.05, *, freq=None, nargout=1):
    """Estimate the log-mean and log-deviation of uncensored positive data.

    Uses frequency weights when supplied and omits NaN observations. Set
    nargout=2 to receive the confidence intervals as columns.

    Example: params, ci = lognfit([1, 2, 4, 8], nargout=2)
    """
    alpha = _fit_alpha(alpha)
    data, _, weight = _weighted_vector(x, freq=freq)
    if np.any(data <= 0):
        raise ValueError("Lognormal observations must be positive")
    mean, sd, muci, sdci = _normal_estimates(np.log(data), weight, alpha)
    return _outputs(nargout, np.array([[mean, sd]]), np.hstack((muci, sdci)))


def ecdf(y, *, function="cdf", censoring=None, frequency=None, alpha=0.05, nargout=1):
    """Estimate an empirical CDF, survivor function, or cumulative hazard.

    Accepts vector observations, right-censoring indicators and frequencies.
    CDF and survivor use Kaplan-Meier. The cumulative hazard uses Nelson-Aalen.
    nargout selects from the values, locations and pointwise confidence limits.
    Results start with the first observed event location repeated at the baseline.

    Example: values, locations = ecdf([2, 1, 2, 5], nargout=2)
    """
    from scipy.stats import norm

    if not isinstance(function, str) or function not in ("cdf", "survivor", "cumulative hazard"):
        raise ValueError("Function must be 'cdf', 'survivor', or 'cumulative hazard'")
    alpha = _fit_alpha(alpha)
    data, censored, weights = _weighted_vector(y, censoring, frequency)
    unique, index = np.unique(data, return_inverse=True)
    events = np.bincount(index[~censored], weights=weights[~censored], minlength=unique.size)
    removals = np.bincount(index, weights=weights, minlength=unique.size)
    risk = np.cumsum(removals[::-1])[::-1]
    observed = events > 0
    if not observed.any():
        initial = 1.0 if function == "survivor" else 0.0
        return _outputs(nargout, np.array([[initial]]), unique[:1, None],
                        np.full((1, 1), np.nan), np.full((1, 1), np.nan))
    time, events, risk = unique[observed], events[observed], risk[observed]
    fraction = events / risk
    if function == "cumulative hazard":
        values = np.cumsum(fraction)
        variance = np.cumsum(fraction / risk)
        baseline, maximum = 0.0, np.inf
    else:
        survivor = np.cumprod(1 - fraction)
        values = survivor if function == "survivor" else 1 - survivor
        term = np.divide(fraction, risk - events, where=risk > events, out=np.zeros_like(events))
        variance = survivor**2 * np.cumsum(term)
        baseline, maximum = (1.0 if function == "survivor" else 0.0), 1
    with np.errstate(invalid="ignore"):
        margin = norm.isf(alpha / 2) * np.sqrt(variance)
    margin = np.where(variance == 0, 0, margin)
    lower = np.maximum(0, values - margin)
    upper = np.minimum(maximum, values + margin)
    return _outputs(nargout, np.r_[baseline, values][:, None], np.r_[time[0], time][:, None],
                    np.r_[np.nan, lower][:, None], np.r_[np.nan, upper][:, None])
