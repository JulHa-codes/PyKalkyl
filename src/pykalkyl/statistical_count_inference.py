"""Inference for binomial counts, Poisson rates, and a known normal variance."""

import numpy as np

from .statistical_learning import (_density_result, _distribution_data, _hypothesis_options,
                                  _outputs, _sample_statistics, _test_array)
from .statistics import _numeric_array, _reduction_result


def binofit(r, n, alpha=0.05, *, nargout=1):
    """Fit binomial success probabilities with optional Clopper–Pearson intervals.

    Equal-size inputs or scalar expansion give one independent fit per pair.

    Example: p, ci = binofit(55, 100, 0.01, nargout=2)
    """
    from scipy.special import betaincinv

    alpha = _hypothesis_options(alpha, "both")
    shape, dtype, (success, count) = _distribution_data(((r, "Successes"), (n, "Trials")))
    if (not np.all(np.isfinite(success) & (success >= 0) & (success <= count))
            or not np.all(np.isfinite(count) & (count > 0) & (count == np.floor(count)))):
        raise ValueError("Require positive integer trial counts and successes between zero and the trial count")
    estimate = _density_result(success / count, shape, dtype)
    lower = np.where(success == 0, 0, betaincinv(success, count - success + 1, alpha / 2))
    upper = np.where(success == count, 1, betaincinv(success + 1, count - success, 1 - alpha / 2))
    ci = np.column_stack((lower.ravel(order="F"), upper.ravel(order="F"))).astype(dtype)
    return _outputs(nargout, estimate, ci)


def poissfit(x, alpha=0.05, *, nargout=1):
    """Estimate the Poisson rate and optional normal-approximation intervals.

    Fit a vector once or fit each matrix column separately, ignoring NaNs.

    Example: rate, ci = poissfit([0, 1, 2, 4], nargout=2)
    """
    from scipy.special import ndtri

    alpha = _hypothesis_options(alpha, "both")
    data = _numeric_array(x, "Counts")
    if data.ndim > 2:
        raise ValueError("Counts must be a vector or matrix")
    columns = data.reshape(-1, 1) if data.ndim <= 1 or 1 in data.shape else data
    valid = columns[~np.isnan(columns)]
    if not np.all(np.isfinite(valid) & (valid >= 0) & (valid == np.floor(valid))):
        raise ValueError("Counts must be nonnegative integers")
    counts = (~np.isnan(columns)).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.nansum(columns, axis=0, dtype=float) / counts
        half_width = -ndtri(alpha / 2) * np.sqrt(rate / counts)
    ci = np.vstack((np.maximum(0, rate - half_width), rate + half_width))
    single = data.ndim <= 1 or 1 in data.shape
    return _outputs(nargout, rate[0] if single else rate[None, :], ci)


def ztest(x, m, sigma, *, alpha=0.05, tail="both", dim=None, nargout=1):
    """Test a sample mean against m with known positive population sigma.

    Omits NaNs. Outputs are the test decision, p-value, interval, and z score.

    Example: h, p, ci, z = ztest([3, 4, 5, 6], 3, 2, nargout=4)
    """
    from scipy.special import ndtr, ndtri

    alpha = _hypothesis_options(alpha, tail)
    hypothesized = _numeric_array(m, "Mean")
    deviation = _numeric_array(sigma, "Sigma")
    if hypothesized.ndim != 0 or not np.isfinite(hypothesized) or deviation.ndim != 0 or not 0 < deviation < np.inf:
        raise ValueError("Mean must be finite and Sigma must be finite and positive")
    original, samples, axis = _test_array(x, dim, "Samples")
    if np.isinf(samples).any():
        raise ValueError("Samples must not contain infinities")
    count, mean, _ = _sample_statistics(samples, axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = deviation / np.sqrt(count)
        z = (mean - hypothesized) / error
    if tail == "both":
        p = 2 * ndtr(-np.abs(z))
        margin = -ndtri(alpha / 2) * error
        lower, upper = mean - margin, mean + margin
    elif tail == "left":
        p = ndtr(z)
        lower, upper = np.full_like(mean, -np.inf), mean - ndtri(alpha) * error
    else:
        p = ndtr(-z)
        lower, upper = mean + ndtri(alpha) * error, np.full_like(mean, np.inf)
    lower, upper = np.where(count, lower, np.nan), np.where(count, upper, np.nan)
    ci = np.concatenate((lower, upper), axis=axis)
    if original.ndim < 2 and p.size == 1:
        ci = ci.ravel()
    h = np.where(np.isnan(p), np.nan, p <= alpha)
    h, p, z = (_reduction_result(value, original, axis) for value in (h, p, z))
    return _outputs(nargout, h, p, ci, z)


def fishertest(x, *, alpha=0.05, tail="both", nargout=1):
    """Apply Fisher's exact test to a 2-by-2 nonnegative integer count table.

    Optional outputs give the p-value and sample odds ratio with asymptotic
    confidence interval. Zero cells give an unbounded interval.

    Example: h, p, details = fishertest([[1, 9], [11, 3]], nargout=3)
    """
    from scipy.special import ndtri
    from scipy.stats import fisher_exact

    alpha = _hypothesis_options(alpha, tail)
    data = _numeric_array(x, "Count table").astype(float)
    if (data.shape != (2, 2) or not np.all(np.isfinite(data) & (data >= 0) & (data == np.floor(data)))
            or data.max() > np.iinfo(np.int64).max // 4):
        raise ValueError("Supply a 2-by-2 table of nonnegative integer counts")
    if np.all(data >= 1e7):
        raise ValueError("Fisher's exact test requires at least one count below 10 million")
    result = fisher_exact(data.astype(np.int64), alternative={"both": "two-sided", "left": "less", "right": "greater"}[tail])
    odds = result.statistic
    if np.any(data == 0):
        ci = np.array([-np.inf, np.inf])
    else:
        margin = -ndtri(alpha / 2) * np.sqrt(np.sum(1 / data))
        ci = odds * np.exp(np.array([-margin, margin]))
    return _outputs(nargout, bool(result.pvalue <= alpha), result.pvalue,
                    {"OddsRatio": odds, "ConfidenceInterval": ci})
