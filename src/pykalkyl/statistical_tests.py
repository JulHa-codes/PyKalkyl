"""Goodness-of-fit tests, tests of variance, and cross-tabulation."""

from itertools import zip_longest
from math import prod, sqrt

import numpy as np

from .statistical_learning import (
    _hypothesis_options, _outputs, _sample_statistics, _sample_vector, _test_array,
)
from .statistics import _numeric_array, _reduction_result


def _test_sample(x, name):
    data = _sample_vector(x, name).astype(float, copy=False)
    data = data[~np.isnan(data)]
    if not data.size or np.isinf(data).any():
        raise ValueError(f"{name} must contain finite observations")
    return data


def _ks_options(alpha, tail):
    alpha = _hypothesis_options(alpha, "both")
    if not isinstance(tail, str) or tail not in ("unequal", "larger", "smaller"):
        raise ValueError("Tail must be 'unequal', 'larger', or 'smaller'")
    return alpha


def _ks_distance(positive, negative, tail):
    if tail == "larger":
        return max(0.0, positive)
    if tail == "smaller":
        return max(0.0, negative)
    return max(positive, negative)


def kstest(x, *, cdf=None, alpha=0.05, tail="unequal", nargout=1):
    """Test a predetermined continuous CDF with the one-sample K-S statistic.

    The default CDF is standard normal. A two-column numeric table specifies
    increasing coordinates and their probabilities, covering the sample.
    Tail 'larger' compares the empirical CDF against the hypothesized CDF
    from above. Set nargout=4 for the exact-null critical value as well.

    Example: h, p, statistic = kstest([-1, 0, 0.5, 1, 2], nargout=3)
    """
    from scipy.special import ndtr
    from scipy.stats import ksone, kstwo

    alpha = _ks_options(alpha, tail)
    data = np.sort(_test_sample(x, "x"))
    count = data.size
    if cdf is None:
        probabilities = ndtr(data)
    else:
        table = _numeric_array(cdf, "CDF table").astype(float, copy=False)
        if (table.ndim != 2 or table.shape[1] != 2 or table.shape[0] < 2
                or not np.isfinite(table).all()):
            raise ValueError("CDF must be a finite two-column table")
        coordinates, cdf_values = table.T
        if (np.any(coordinates[1:] <= coordinates[:-1]) or np.any(cdf_values[1:] < cdf_values[:-1])
                or cdf_values[0] < 0 or cdf_values[-1] > 1):
            raise ValueError("CDF coordinates must increase and probabilities must rise within [0, 1]")
        if coordinates[0] > data[0] or coordinates[-1] < data[-1]:
            raise ValueError("CDF coordinates must cover the sample range")
        probabilities = np.interp(data, coordinates, cdf_values)

    steps = np.arange(count) / count
    statistic = _ks_distance(np.max((steps + 1 / count) - probabilities),
                             np.max(probabilities - steps), tail)
    distribution = kstwo if tail == "unequal" else ksone
    pvalue = float(distribution.sf(statistic, count))
    critical = distribution.isf(alpha, count) if nargout == 4 else None
    return _outputs(nargout, pvalue <= alpha, pvalue, statistic, critical)


def kstest2(x1, x2, *, alpha=0.05, tail="unequal", nargout=1):
    """Compare two continuous distributions with the two-sample K-S test.

    Omits NaNs independently. Tail 'larger' maximizes the first CDF minus
    the second and 'smaller' reverses their order. The test uses the
    asymptotic correction based on the two sample sizes.

    Example: h, p, statistic = kstest2([1, 2, 3], [5, 6, 7], nargout=3)
    """
    from scipy.special import kolmogorov

    alpha = _ks_options(alpha, tail)
    first = np.sort(_test_sample(x1, "x1"))
    second = np.sort(_test_sample(x2, "x2"))
    grid = np.concatenate((first, second))
    difference = (first.searchsorted(grid, side="right") / first.size
                  - second.searchsorted(grid, side="right") / second.size)
    statistic = _ks_distance(difference.max(), -difference.min(), tail)
    effective = sqrt(first.size * second.size / (first.size + second.size))
    scaled = (effective + 0.12 + 0.11 / effective) * statistic
    pvalue = float(kolmogorov(scaled) if tail == "unequal" else np.exp(-2 * scaled**2))
    return _outputs(nargout, pvalue <= alpha, pvalue, statistic)


def signtest(x, y=0, *, alpha=0.05, tail="both", method=None, nargout=1):
    """Test a median or the median of paired differences with the sign test.

    Omits zero differences and NaNs. The default uses exact inclusive
    binomial tails below 100 nonzero differences and a continuity-corrected
    normal approximation otherwise. nargout selects p, decision and stats.

    Example: p, h, stats = signtest([1, 2, 3, -1, 4], nargout=3)
    """
    from scipy.special import ndtr
    from scipy.stats import binom

    alpha = _hypothesis_options(alpha, tail)
    first = _sample_vector(x, "x").astype(float, copy=False)
    second = _sample_vector(y, "Median or paired data").astype(float, copy=False)
    if (not first.size or second.size not in (1, first.size) or np.isinf(first).any()
            or np.isinf(second).any() or (second.size == 1 and np.isnan(second[0]))):
        raise ValueError("Supply finite paired data of equal lengths or a finite null median")
    if method is not None and (not isinstance(method, str) or method not in ("exact", "approximate")):
        raise ValueError("Method must be 'exact' or 'approximate'")
    positive = int(np.count_nonzero(first > second))
    negative = int(np.count_nonzero(first < second))
    count = positive + negative
    zvalue = np.nan
    if count == 0:
        pvalue = 1.0
    elif method == "exact" or (method is None and count < 100):
        lower = binom.cdf(positive, count, 0.5)
        upper = binom.sf(positive - 1, count, 0.5)
        pvalue = _pvalue(lower, upper, tail)
    else:
        correction = 0.5 * np.sign(positive - negative)
        zvalue = (positive - count / 2 - correction) / (sqrt(count) / 2)
        pvalue = _pvalue(ndtr(zvalue), ndtr(-zvalue), tail)
    return _outputs(nargout, float(pvalue), bool(pvalue <= alpha), {"sign": positive, "zval": zvalue})


def jbtest(x, alpha=0.05, *, nargout=1):
    """Test normality with the Jarque-Bera statistic and asymptotic chi-square.

    Uses the standardized second, third and fourth central moments of the
    finite observations. NaNs are omitted. nargout selects h, p, the test
    statistic and its asymptotic critical value in that order.

    Example: h, p, statistic = jbtest([-2, -1, 0, 1, 4], nargout=3)
    """
    from scipy.stats import chi2

    alpha = _hypothesis_options(alpha, "both")
    data = _test_sample(x, "x")
    if data.size < 3:
        raise ValueError("Jarque-Bera requires at least three finite observations")
    magnitude = np.max(np.abs(data))
    scale = data / magnitude if magnitude else data
    centered = scale - scale.mean()
    variance = np.mean(centered**2)
    if variance == 0:
        raise ValueError("Jarque-Bera requires nonconstant data")
    standardized = centered / sqrt(variance)
    skew = np.mean(standardized**3)
    excess = np.mean(standardized**4) - 3
    statistic = data.size * (skew**2 + excess**2 / 4) / 6
    pvalue = chi2.sf(statistic, 2)
    return _outputs(nargout, bool(pvalue <= alpha), pvalue, statistic, chi2.isf(alpha, 2))


def _pvalue(lower, upper, tail):
    if tail == "left":
        return lower
    if tail == "right":
        return upper
    return np.minimum(1, 2 * np.minimum(lower, upper))


def _variance_interval(value, distribution, df, alpha, tail):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if tail == "left":
            return np.zeros_like(value), value / distribution.ppf(alpha, *df)
        if tail == "right":
            return value / distribution.isf(alpha, *df), np.full_like(value, np.inf)
        return value / distribution.isf(alpha / 2, *df), value / distribution.ppf(alpha / 2, *df)


def _variance_outputs(pvalue, lower, upper, stats, original, axis, alpha, nargout):
    def reduce(value):
        return _reduction_result(value, original, axis)

    valid = ~np.isnan(pvalue)
    decision = np.where(valid, pvalue <= alpha, np.nan)
    interval = np.concatenate((np.where(valid, lower, np.nan), np.where(valid, upper, np.nan)), axis=axis)
    if original.ndim < 2 and pvalue.size == 1:
        interval = interval.ravel()
    return _outputs(nargout, reduce(decision), reduce(pvalue), interval,
                    {label: reduce(value) for label, value in stats.items()})


def vartest(x, v, *, alpha=0.05, tail="both", dim=None, nargout=1):
    """Test a normal population variance against the scalar v using chi-square.

    The 1-based sample dimension defaults to the first nonsingleton axis.
    Omits NaNs. nargout selects h, p, a confidence interval for variance
    and the chi-square statistic with degrees of freedom.

    Example: h, p, ci, stats = vartest([1, 2, 3, 4], 2, nargout=4)
    """
    from scipy.stats import chi2

    alpha = _hypothesis_options(alpha, tail)
    value = _numeric_array(v, "Null variance")
    if value.size != 1 or not np.isfinite(value.item()) or value.item() < 0:
        raise ValueError("Null variance must be a finite nonnegative scalar")
    original, data, axis = _test_array(x, dim, "x")
    if np.isinf(data).any():
        raise ValueError("x must not contain infinities")
    count, _, variance = _sample_statistics(data, axis)
    degrees = count - 1
    sums = degrees * variance
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        statistic = sums / value.item()
    probability = _pvalue(chi2.cdf(statistic, degrees), chi2.sf(statistic, degrees), tail)
    if value.item() == 0:
        probability = np.where(sums == 0, 1, probability)
    lower, upper = _variance_interval(sums, chi2, (degrees,), alpha, tail)
    return _variance_outputs(probability, lower, upper, {"chisqstat": statistic, "df": degrees},
                             original, axis, alpha, nargout)


def vartest2(x, y, *, alpha=0.05, tail="both", dim=None, nargout=1):
    """Test equality of two normal population variances with the F statistic.

    Sample lengths can differ on the selected 1-based dimension. Omits
    NaNs independently. nargout selects h, p, a variance-ratio interval
    and the F statistic with its two degrees of freedom.

    Example: h, p, ci, stats = vartest2([1, 2, 3], [3, 5, 6, 7], nargout=4)
    """
    from scipy.stats import f

    alpha = _hypothesis_options(alpha, tail)
    original, first, axis = _test_array(x, dim, "x")
    other = _numeric_array(y, "y")
    if dim is None and (original.ndim < 2 or (original.ndim == 2 and 1 in original.shape)):
        if other.ndim < 2 or (other.ndim == 2 and 1 in other.shape):
            first = first.reshape(-1, 1) if axis == 0 else first.reshape(1, -1)
            other = other.reshape(-1, 1) if axis == 0 else other.reshape(1, -1)
    _, second, _ = _test_array(other, axis + 1, "y")
    if first.shape[:axis] + first.shape[axis + 1:] != second.shape[:axis] + second.shape[axis + 1:]:
        raise ValueError("Samples must have the same size outside the sample dimension")
    if np.isinf(first).any() or np.isinf(second).any():
        raise ValueError("Samples must not contain infinities")
    n1, _, v1 = _sample_statistics(first, axis)
    n2, _, v2 = _sample_statistics(second, axis)
    df1, df2 = n1 - 1, n2 - 1
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        statistic = v1 / v2
    probability = _pvalue(f.cdf(statistic, df1, df2), f.sf(statistic, df1, df2), tail)
    lower, upper = _variance_interval(statistic, f, (df1, df2), alpha, tail)
    stats = {"fstat": statistic, "df1": df1, "df2": df2}
    return _variance_outputs(probability, lower, upper, stats, original, axis, alpha, nargout)


def _category_indices(values, include_missing):
    labels = np.asarray(values, dtype=object)
    if labels.ndim > 2 or (labels.ndim == 2 and 1 not in labels.shape):
        raise ValueError("Grouping variables must be row or column vectors")
    normalized = []
    for label in labels.flat:
        if label is None or (isinstance(label, str) and label == ""):
            normalized.append(None)
        elif isinstance(label, (float, np.floating)) and np.isnan(label):
            normalized.append(None)
        elif isinstance(label, (str, int, bool, float, np.integer, np.bool_, np.floating)):
            normalized.append(label)
        else:
            raise ValueError("Use numeric or text group labels")
    categories = list(dict.fromkeys(label for label in normalized if label is not None))
    if categories and all(not isinstance(label, str) for label in categories):
        categories.sort()
    if include_missing and None in normalized:
        categories.append(None)
    mapping = {label: index for index, label in enumerate(categories)}
    indices = np.fromiter((mapping.get(label, -1) for label in normalized), dtype=np.intp, count=labels.size)
    return indices, ["<missing>" if label is None else str(label) for label in categories]


def crosstab(*groups, include_missing=False, nargout=1):
    """Count combinations of two or more categorical grouping vectors.

    Numeric levels sort by value and text levels keep their first appearance.
    Incomplete rows are omitted by default. Set include_missing=True to
    treat missing entries as levels. nargout selects counts, Pearson chi-square
    statistic, asymptotic p-value and a table with one label column per group.

    Example: table, chi2, p, labels = crosstab([1, 1, 2, 2], ["a", "a", "a", "b"], nargout=4)
    """
    from scipy.special import chdtrc

    if len(groups) < 2:
        raise ValueError("Supply at least two grouping vectors")
    if not isinstance(include_missing, (bool, np.bool_)):
        raise ValueError("include_missing must be a boolean")
    indices, labels = zip(*(_category_indices(group, include_missing) for group in groups))
    if any(index.size != indices[0].size for index in indices[1:]):
        raise ValueError("Grouping vectors must have equal lengths")
    shape = tuple(len(levels) for levels in labels)
    complete = np.logical_and.reduce([index >= 0 for index in indices])
    counts = np.zeros(shape, dtype=np.int64)
    np.add.at(counts, tuple(index[complete] for index in indices), 1)
    if nargout == 1:
        return counts
    total = np.count_nonzero(complete)
    if total:
        expected = np.array(float(total))
        occupied = []
        for axis in range(len(groups)):
            other_axes = tuple(d for d in range(len(groups)) if d != axis)
            marginal = counts.sum(axis=other_axes, keepdims=True)
            occupied.append(np.count_nonzero(marginal))
            expected = expected * (marginal / total)
        present = expected > 0
        statistic = float(np.sum((counts[present] - expected[present])**2 / expected[present]))
        degrees = prod(occupied) - sum(occupied) + len(groups) - 1
        pvalue = float(chdtrc(degrees, statistic)) if degrees > 0 else np.nan
    else:
        statistic = pvalue = np.nan
    return _outputs(nargout, counts, statistic, pvalue,
                    [list(row) for row in zip_longest(*labels, fillvalue="")])
