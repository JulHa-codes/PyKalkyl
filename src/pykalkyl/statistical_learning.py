"""Distributions, hypothesis tests, and models for dense numeric data."""

from dataclasses import dataclass
from math import isfinite, sqrt
from warnings import catch_warnings, filterwarnings

import numpy as np

from .catalog import _integer, _shape, _working_array, size
from .statistics import _numeric_array, _reduction_result


def _distribution_data(values, shape=None):
    """Expand scalars, using PyKalkyl's row convention for flat vectors."""
    arrays = [_numeric_array(value, label) for value, label in values]
    nonscalars = [a for a in arrays if a.size != 1]
    if shape is None:
        shape = max(nonscalars or arrays, key=lambda a: a.ndim).shape
    padded_shape = (1,) * max(0, 2 - len(shape)) + shape
    if any(size(a) != padded_shape for a in nonscalars):
        raise ValueError("Nonscalar distribution arguments must have the same size")
    single = any(a.dtype == np.float32 for a in arrays)
    expanded = tuple(a.astype(np.float64, copy=False).reshape(shape if a.size != 1 else ())
                     for a in arrays)
    return shape, np.float32 if single else np.float64, expanded


def _density_result(value, shape, dtype):
    with np.errstate(over="ignore"):
        return np.asarray(value, dtype=dtype).reshape(shape)[()]


def _upper_tail(tail):
    if tail is not None and (not isinstance(tail, str) or tail != "upper"):
        raise ValueError("Tail must be 'upper' or omitted")
    return tail is not None


def normpdf(x, mu=0, sigma=1):
    """Evaluate the normal density with scalar expansion. Sigma must be positive.

    Example: normpdf([0, 1, 2])
    """
    from scipy.stats import norm

    shape, dtype, data = _distribution_data(((x, "x"), (mu, "mu"), (sigma, "sigma")))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return _density_result(norm.pdf(*data), shape, dtype)


def normcdf(x, mu=0, sigma=1, tail=None):
    """Evaluate a normal CDF or, with 'upper', its survival probability.

    A zero standard deviation gives a point mass at mu. Supports scalar
    expansion. Parameter-covariance confidence bounds are outside this subset.

    Example: normcdf(8, 0, 1, "upper")
    """
    from scipy.special import ndtr

    if isinstance(mu, str) or isinstance(sigma, str):
        if tail is not None:
            raise ValueError("Supply the tail option only once")
        if isinstance(mu, str):
            tail, mu = mu, 0
        else:
            tail, sigma = sigma, 1
    upper = _upper_tail(tail)
    shape, dtype, (points, mean, scale) = _distribution_data(
        ((x, "x"), (mu, "mu"), (sigma, "sigma"))
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        standardized = (points - mean) / scale
        value = ndtr(-standardized if upper else standardized)
    at_mass = np.where(upper, points < mean, points >= mean)
    at_mass = np.where(np.isnan(points) | np.isnan(mean), np.nan, at_mass)
    value = np.where(scale == 0, at_mass, np.where(scale > 0, value, np.nan))
    return _density_result(value, shape, dtype)


def norminv(p, mu=0, sigma=1):
    """Evaluate normal quantiles with scalar expansion and positive sigma.

    Probabilities zero and one yield the infinite endpoints. Parameter-
    covariance confidence bounds are outside this subset.

    Example: norminv([0.025, 0.5, 0.975])
    """
    from scipy.stats import norm

    shape, dtype, data = _distribution_data(((p, "p"), (mu, "mu"), (sigma, "sigma")))
    with np.errstate(invalid="ignore", over="ignore"):
        return _density_result(norm.ppf(*data), shape, dtype)


def normrnd(mu, sigma, *dimensions, seed=None):
    """Draw normal variates with an optional shape and NumPy random seed.

    A single size gives a square matrix. Otherwise pass sizes separately or
    in a vector. Array parameters determine the shape when no sizes are given.
    Sigma zero returns mu. Negative sigma gives NaN.

    Example: normrnd(0, 1, 2, 3, seed=42)
    """
    shape = None
    if dimensions:
        first = dimensions[0]
        if len(dimensions) == 1 and np.ndim(first):
            first = tuple(_sample_vector(first, "Size"))
        shape = _shape(first, dimensions[1:], square=True)
    shape, dtype, (mean, scale) = _distribution_data(((mu, "mu"), (sigma, "sigma")), shape)
    generator = np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))
    with np.errstate(invalid="ignore", over="ignore"):
        values = mean + scale * generator.standard_normal(shape)
    values = np.where(scale == 0, mean, np.where(scale > 0, values, np.nan))
    return _density_result(values, shape, dtype)


def binopdf(x, n, p):
    """Evaluate the binomial probability mass at integer counts.

    One or more inputs can be scalars. Values outside the support have mass zero.

    Example: binopdf([0, 1, 2], 2, 0.5)
    """
    from scipy.stats import binom

    shape, dtype, data = _distribution_data(((x, "x"), (n, "n"), (p, "p")))
    return _density_result(binom.pmf(*data), shape, dtype)


def binocdf(x, n, p, tail=None):
    """Evaluate the binomial CDF, or P(X > x) with the 'upper' option.

    Nonscalar arguments must have the same size. Thresholds are rounded down.

    Example: binocdf(1, 4, 0.5, "upper")
    """
    from scipy.stats import binom

    shape, dtype, data = _distribution_data(((x, "x"), (n, "n"), (p, "p")))
    operation = binom.sf if _upper_tail(tail) else binom.cdf
    return _density_result(operation(*data), shape, dtype)


def poisspdf(x, rate):
    """Evaluate the Poisson probability mass for a given rate.

    Supports scalar expansion and the degenerate distribution at rate zero.

    Example: poisspdf([0, 1, 2], 2)
    """
    from scipy.stats import poisson

    shape, dtype, data = _distribution_data(((x, "x"), (rate, "Rate")))
    return _density_result(poisson.pmf(*data), shape, dtype)


def poisscdf(x, rate, tail=None):
    """Evaluate the Poisson CDF, or P(X > x) with the 'upper' option.

    Supports scalar expansion and the degenerate distribution at rate zero.

    Example: poisscdf(4, 2, "upper")
    """
    from scipy.stats import poisson

    shape, dtype, data = _distribution_data(((x, "x"), (rate, "Rate")))
    operation = poisson.sf if _upper_tail(tail) else poisson.cdf
    return _density_result(operation(*data), shape, dtype)


def tpdf(x, nu):
    """Evaluate Student's t density for positive degrees of freedom.

    Supports scalar expansion. Infinite degrees of freedom use the normal limit.

    Example: tpdf([0, 1, 2], 5)
    """
    from scipy.stats import t

    shape, dtype, data = _distribution_data(((x, "x"), (nu, "Degrees of freedom")))
    with np.errstate(over="ignore"):
        return _density_result(t.pdf(*data), shape, dtype)


def tcdf(x, nu, tail=None):
    """Evaluate Student's t CDF or, with 'upper', its survival probability.

    Nonscalar arguments must have the same size. Degrees of freedom must be positive.

    Example: tcdf(2, 10, "upper")
    """
    from scipy.stats import t

    shape, dtype, data = _distribution_data(((x, "x"), (nu, "Degrees of freedom")))
    operation = t.sf if _upper_tail(tail) else t.cdf
    return _density_result(operation(*data), shape, dtype)


def tinv(p, nu):
    """Evaluate Student's t quantiles with scalar expansion.

    Probabilities zero and one yield the infinite endpoints.

    Example: tinv([0.025, 0.5, 0.975], 12)
    """
    from scipy.stats import t

    shape, dtype, data = _distribution_data(((p, "p"), (nu, "Degrees of freedom")))
    return _density_result(t.ppf(*data), shape, dtype)


def _outputs(nargout, *values):
    count = _integer(nargout, 1, "nargout")
    if count > len(values):
        raise ValueError(f"nargout must be between 1 and {len(values)}")
    return values[0] if count == 1 else values[:count]


def _hypothesis_options(alpha, tail):
    value = _numeric_array(alpha, "Alpha")
    if value.size != 1 or not 0 < value.item() < 1:
        raise ValueError("Alpha must be a scalar between 0 and 1")
    if not isinstance(tail, str) or tail not in ("both", "left", "right"):
        raise ValueError("Tail must be 'both', 'left', or 'right'")
    return float(value.item())


def _sample_statistics(values, axis):
    count = np.count_nonzero(~np.isnan(values), axis=axis, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        average = np.nansum(values, axis=axis, keepdims=True) / count
        variance = np.nansum((values - average)**2, axis=axis, keepdims=True) / (count - 1)
    variance = np.where((count > 1) & np.isfinite(average), variance, np.nan)
    return count, average, variance


def _ttest_results(difference, offset, error, df, sd, original, axis, alpha, tail, nargout):
    from scipy.special import stdtr, stdtrit

    with np.errstate(divide="ignore", invalid="ignore"):
        tstat = (difference - offset) / error
    if tail == "both":
        p = 2 * stdtr(df, -np.abs(tstat))
        delta = -stdtrit(df, alpha / 2) * error
        lower, upper = difference - delta, difference + delta
    elif tail == "left":
        p = stdtr(df, tstat)
        lower, upper = np.full_like(difference, -np.inf), difference - stdtrit(df, alpha) * error
    else:
        p = stdtr(df, -tstat)
        lower, upper = difference + stdtrit(df, alpha) * error, np.full_like(difference, np.inf)

    def reduce(value):
        return _reduction_result(value, original, axis)

    valid = ~np.isnan(p)
    h = np.where(valid, p <= alpha, np.nan)
    interval_valid = (df > 0) & ~np.isnan(error)
    interval = np.concatenate((np.where(interval_valid, lower, np.nan),
                               np.where(interval_valid, upper, np.nan)), axis=axis)
    if original.ndim < 2:
        interval = interval.ravel() if p.size == 1 else interval
    deviations = tuple(reduce(v) for v in sd)
    deviations = deviations[0] if len(deviations) == 1 else np.concatenate(sd, axis=axis)
    if len(sd) == 2 and original.ndim < 2 and p.size == 1:
        deviations = deviations.ravel()
    return _outputs(nargout, reduce(h), reduce(p), interval,
                    {"tstat": reduce(tstat), "df": reduce(df), "sd": deviations})


def _test_array(data, dim, label):
    original, working, axis = _working_array(_numeric_array(data, label), dim)
    if axis >= 64:
        raise ValueError("Dimension exceeds the NumPy array limit")
    if axis >= working.ndim:
        working = working.reshape(working.shape + (1,) * (axis + 1 - working.ndim))
    return original, working.astype(float, copy=False), axis


def ttest(x, y=0, *, alpha=0.05, tail="both", dim=None, nargout=1):
    """Run a one-sample or paired Student t-test, omitting NaNs.

    Use y as a scalar null mean or an equally shaped paired sample. Dim is
    1-based. nargout selects from h, p, confidence interval, and test statistics.

    Example: h, p, ci, stats = ttest([1, 2, 3, 4], nargout=4)
    """
    alpha = _hypothesis_options(alpha, tail)
    original, data, axis = _test_array(x, dim, "x")
    other = _numeric_array(y, "Null mean or y")
    if other.size == 1:
        offset = float(other.item())
    else:
        if size(other) != size(original):
            raise ValueError("Paired samples must have the same size")
        with np.errstate(invalid="ignore", over="ignore"):
            data = data - other.astype(float, copy=False).reshape(data.shape)
        offset = 0

    count, average, variance = _sample_statistics(data, axis)
    sd = np.sqrt(variance)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = sd / np.sqrt(count)
    return _ttest_results(average, offset, error, count - 1, (sd,), original, axis, alpha, tail, nargout)


def ttest2(x, y, *, alpha=0.05, tail="both", vartype="equal", dim=None, nargout=1):
    """Run an independent two-sample t-test, omitting NaNs.

    Use vartype='unequal' for Welch's test and 1-based dim to select the sample
    axis. nargout selects from h, p, confidence interval, and test statistics.

    Example: h, p = ttest2([1, 2, 3, 4], [4, 6, 8], vartype="unequal", nargout=2)
    """
    alpha = _hypothesis_options(alpha, tail)
    if not isinstance(vartype, str) or vartype not in ("equal", "unequal"):
        raise ValueError("Variance type must be 'equal' or 'unequal'")
    original, left, axis = _test_array(x, dim, "x")
    original_y = _numeric_array(y, "y")
    if dim is None and (original.ndim <= 1 or (original.ndim == 2 and 1 in original.shape)):
        if original_y.ndim <= 1 or (original_y.ndim == 2 and 1 in original_y.shape):
            left = left.reshape(-1, 1) if axis == 0 else left.reshape(1, -1)
            original_y = original_y.reshape(-1, 1) if axis == 0 else original_y.reshape(1, -1)
    _, right, _ = _test_array(original_y, axis + 1, "y")
    if left.shape[:axis] + left.shape[axis + 1:] != right.shape[:axis] + right.shape[axis + 1:]:
        raise ValueError("Independent samples must have the same size outside the sample dimension")

    n, a, v = _sample_statistics(left, axis)
    m, b, w = _sample_statistics(right, axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        if vartype == "equal":
            df = n + m - 2
            pooled = (np.where(n == 1, 0, (n - 1) * v) + np.where(m == 1, 0, (m - 1) * w)) / df
            sd = (np.sqrt(pooled),)
            error = sd[0] * np.sqrt(1 / n + 1 / m)
        else:
            vx, vy = v / n, w / m
            error = np.sqrt(vx + vy)
            df = (vx + vy)**2 / (vx**2 / (n - 1) + vy**2 / (m - 1))
            sd = (np.sqrt(v), np.sqrt(w))
    return _ttest_results(a - b, 0, error, df, sd, original, axis, alpha, tail, nargout)


def _sample_vector(data, label):
    values = _numeric_array(data, label)
    if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape):
        raise ValueError(f"{label} must be a vector")
    return values.reshape(-1)


def _exact_rank_tails(ranks, count, observed):
    """Compute inclusive permutation tails using integer counts of doubled ranks."""
    from math import comb

    ranks = np.asarray(2 * ranks, dtype=np.intp)
    observed = round(2 * observed)
    distribution = [dict() for _ in range(count + 1)]
    distribution[0][0] = 1
    for index, rank in enumerate(ranks, 1):
        for selected in range(min(count, index), 0, -1):
            target = distribution[selected]
            for subtotal, ways in distribution[selected - 1].items():
                total = subtotal + rank
                target[total] = target.get(total, 0) + ways
    possibilities = comb(ranks.size, count)
    observed_distribution = distribution[-1]
    left = sum(ways for total, ways in observed_distribution.items() if total <= observed)
    right = sum(ways for total, ways in observed_distribution.items() if total >= observed)
    return left / possibilities, right / possibilities


def ranksum(x, y, *, alpha=0.05, tail="both", method=None, nargout=1):
    """Run a Wilcoxon rank-sum test on independent vectors, omitting NaNs.

    Small samples use exact permutation probabilities, including ties. Larger
    samples use the tie-adjusted normal approximation. Select with method=
    'exact' or 'approximate'. nargout selects from p, h, and test statistics.

    Example: p, h = ranksum([1, 2, 3], [4, 5, 6], nargout=2)
    """
    from scipy.special import ndtr
    from scipy.stats import mannwhitneyu, rankdata

    alpha = _hypothesis_options(alpha, tail)
    if method is not None and (not isinstance(method, str) or method not in ("exact", "approximate")):
        raise ValueError("Method must be 'exact' or 'approximate'")
    first, second = (_sample_vector(data, label) for data, label in ((x, "x"), (y, "y")))
    first, second = first[~np.isnan(first)], second[~np.isnan(second)]
    n, m = first.size, second.size
    if min(n, m) == 0:
        raise ValueError("Each sample must contain at least one nonmissing observation")

    ranks = rankdata(np.concatenate((first, second)))
    observed = float(ranks[:n].sum())
    _, ties = np.unique(ranks, return_counts=True)
    exact = method == "exact" or (method is None and min(n, m) < 10 and n + m < 20)
    stats = {"ranksum": observed}
    if exact:
        if np.any(ties > 1):
            if n <= m:
                left, right = _exact_rank_tails(ranks, n, observed)
            else:
                right, left = _exact_rank_tails(ranks, m, ranks[n:].sum())
        else:
            left = mannwhitneyu(first, second, alternative="less", method="exact").pvalue
            right = mannwhitneyu(first, second, alternative="greater", method="exact").pvalue
    else:
        delta = observed - n * (n + m + 1) / 2
        sizes = ties.astype(float)
        tie_adjustment = np.sum(sizes**3 - sizes) / ((n + m) * (n + m - 1))
        scale = sqrt(max(0, n * m * (n + m + 1 - tie_adjustment) / 12))
        z = (delta - 0.5 * np.sign(delta)) / scale if scale else 0.0
        stats["zval"] = z
        left, right = (ndtr(z), ndtr(-z)) if scale else (1.0, 1.0)
    p = left if tail == "left" else right if tail == "right" else min(1.0, 2 * min(left, right))
    return _outputs(nargout, float(p), p <= alpha, stats)


def zscore(x, flag=0, dim=None, *, nargout=1):
    """Center and standardize slices along 1-based dimensions or 'all'.

    Flag 0 uses sample deviation and 1 uses population deviation. A constant
    slice maps to zeros. NaNs propagate. nargout selects from z, mean, and sd.

    Example: z, mu, sigma = zscore([[1, 8], [3, 8]], nargout=3)
    """
    normalization = _integer(flag, 0, "Flag")
    if normalization > 1:
        raise ValueError("Flag must be 0 (sample) or 1 (population)")
    original = _numeric_array(x, "x")
    dtype = np.float32 if original.dtype == np.float32 else np.float64
    values = original.astype(dtype, copy=False)
    _, working, default_axis = _working_array(values, None)
    if isinstance(dim, str) and dim == "all":
        axes = tuple(range(working.ndim))
    elif dim is None:
        axes = (default_axis,)
    else:
        dimensions = _sample_vector(dim, "Dimensions")
        axes = tuple(_integer(item, 1, "Dimension") - 1 for item in dimensions)
        if not axes or len(set(axes)) != len(axes):
            raise ValueError("Supply one or more distinct dimensions")
    active = tuple(axis for axis in axes if axis < working.ndim)
    length = int(np.prod([working.shape[axis] for axis in active], dtype=np.intp))
    with catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        filterwarnings("ignore", "Degrees of freedom <= 0 for slice", RuntimeWarning)
        mu = np.mean(working, axis=active, keepdims=True)
        sd = np.std(working, axis=active, ddof=int(normalization == 0 and length > 1), keepdims=True)
        z = (working - mu) / np.where(sd == 0, 1, sd)
    if len(active) == working.ndim or original.ndim == 0 or (original.ndim == 1 and 1 in active):
        mu, sd = mu.ravel()[0], sd.ravel()[0]
    elif original.ndim == 1:
        mu, sd = mu[0], sd[0]
    return _outputs(nargout, z.reshape(original.shape)[()], mu, sd)


def _observations(data, label="X", *, column_vector=False):
    values = _numeric_array(data, label).astype(float, copy=False)
    if values.ndim < 2:
        values = values.reshape(-1, 1) if column_vector else values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] == 0 or np.isinf(values).any():
        raise ValueError(f"{label} must be a real observation matrix without infinities")
    return values


def pca(x, *, centered=True, economy=True, num_components=None, rows="complete", nargout=1):
    """Compute principal components by SVD with observations in rows.

    Centering and economy output are enabled by default. Use rows='complete'
    to exclude NaN rows or 'all' to require complete data. nargout selects
    from loadings, scores, variances, T-squared, explained percent, and mean.

    Example: coeff, score = pca([[1, 2], [2, 3], [5, 6]], nargout=2)
    """
    values = _observations(x)
    if isinstance(centered, str) and centered in ("on", "off"):
        centered = centered == "on"
    if not isinstance(centered, (bool, np.bool_)) or not isinstance(economy, (bool, np.bool_)):
        raise ValueError("Centered and economy must be boolean")
    if not isinstance(rows, str) or rows not in ("complete", "all"):
        raise ValueError("Rows must be 'complete' or 'all'")
    keep = ~np.isnan(values).any(axis=1)
    if rows == "all" and not keep.all():
        raise ValueError("Rows='all' requires complete observations")
    data = values[keep]
    variables = data.shape[1]
    count = variables if num_components is None else _integer(num_components, 1, "Number of components")
    if count > variables:
        raise ValueError("Number of components exceeds the number of variables")
    degrees = len(data) - int(centered)
    if degrees < 1:
        raise ValueError("PCA requires positive degrees of freedom in complete observations")

    mu = data.mean(axis=0, keepdims=True) if centered else np.zeros((1, variables))
    deviations = data - mu
    full_basis = not economy and len(data) < variables
    u, singular, basis = np.linalg.svd(deviations, full_matrices=full_basis)
    reliable_n = min(degrees, variables)
    total_n = reliable_n if economy else variables
    output_n = min(count, total_n) if economy or count < degrees else variables

    coefficients = basis[:output_n].T.copy()
    leading = np.argmax(np.abs(coefficients), axis=0)
    signs = np.where(coefficients[leading, np.arange(output_n)] < 0, -1, 1)
    coefficients *= signs
    if _integer(nargout, 1, "nargout") == 1:
        return coefficients

    kept_n = min(reliable_n, output_n)
    score = np.full((len(values), output_n), np.nan)
    score[keep, :kept_n] = u[:, :kept_n] * singular[:kept_n] * signs[:kept_n]
    score[keep, kept_n:] = 0

    variances = np.zeros(total_n)
    variances[:reliable_n] = singular[:reliable_n]**2 / degrees
    with np.errstate(invalid="ignore"):
        explained = 100 * (variances / variances.sum())
    tolerance = singular[0] * max(deviations.shape) * np.finfo(float).eps
    rank = np.count_nonzero(singular[:reliable_n] > tolerance)
    tsquared = np.full((len(values), 1), np.nan)
    tsquared[keep, 0] = degrees * np.sum(u[:, :rank]**2, axis=1)
    return _outputs(nargout, coefficients, score, variances.reshape(-1, 1), tsquared,
                    explained.reshape(-1, 1), mu)


def _kmeans_centers(data, count, start, generator):
    from scipy.spatial.distance import cdist

    if not isinstance(start, str):
        return start.copy()
    if start == "sample":
        return data[generator.choice(len(data), count, replace=False)].copy()
    selected = np.zeros(len(data), dtype=bool)
    nearest = np.full(len(data), np.inf)
    initial = np.empty((count, data.shape[1]))
    for index in range(count):
        if index == 0 or not nearest.any():
            point = generator.choice(np.flatnonzero(~selected))
        else:
            weights = nearest / nearest.max()
            point = generator.choice(len(data), p=weights / weights.sum())
        selected[point] = True
        initial[index] = data[point]
        distance = cdist(data, data[[point]], metric="sqeuclidean")[:, 0]
        if not np.isfinite(distance).all():
            raise ValueError("Squared distances overflowed")
        nearest = np.minimum(nearest, distance)
    return initial


def _kmeans_batch(data, centers, iterations, empty_action):
    from scipy.spatial.distance import cdist

    points = np.arange(len(data))
    count = len(centers)
    previous = None
    for _ in range(iterations):
        distances = cdist(data, centers, metric="sqeuclidean")
        if not np.isfinite(distances).all():
            raise ValueError("Squared distances overflowed")
        labels = np.argmin(distances, axis=1)
        nearest = distances[points, labels]
        if previous is not None:
            labels = np.where(distances[points, previous] == nearest, previous, labels)
        counts = np.bincount(labels, minlength=count)
        for vacant in np.flatnonzero(counts == 0):
            if empty_action == "error":
                raise ValueError("A k-means cluster has no observations")
            farthest = int(np.argmax(np.where(counts[labels] > 1, nearest, -np.inf)))
            counts[labels[farthest]] -= 1
            labels[farthest] = vacant
            counts[vacant] = 1
        if np.array_equal(labels, previous):
            break
        previous = labels
        centers = np.zeros_like(centers)
        np.add.at(centers, labels, data)
        centers /= counts[:, None]
    distances = cdist(data, centers, metric="sqeuclidean")
    if not np.isfinite(distances).all():
        raise ValueError("Squared distances overflowed")
    sums = np.bincount(labels, weights=distances[points, labels], minlength=count)
    return labels, centers, sums, distances


def kmeans(x, k, *, start="plus", replicates=1, max_iter=100, empty_action="singleton",
           seed=None, nargout=1):
    """Cluster observations by squared Euclidean distance. Labels start at 1.

    Start with k-means++ ('plus'), random data rows ('sample'), or a k-by-p
    centroid matrix. Use a NumPy seed for repeatable starts. NaN rows are
    excluded. nargout selects from labels, centroids, within-cluster distance
    sums, and the point-to-centroid distance matrix.

    Example: idx, centers = kmeans([[0], [1], [10], [11]], 2, seed=3, nargout=2)
    """
    values = _observations(x)
    keep = ~np.isnan(values).any(axis=1)
    data = values[keep]
    count = _integer(k, 1, "Cluster count")
    runs = _integer(replicates, 1, "Replicates")
    iterations = _integer(max_iter, 1, "Maximum iterations")
    if count > len(data):
        raise ValueError("Cluster count exceeds the number of complete observations")
    if not isinstance(empty_action, str) or empty_action not in ("singleton", "error"):
        raise ValueError("Empty action must be 'singleton' or 'error'")
    if isinstance(start, str):
        if start not in ("plus", "sample"):
            raise ValueError("Start must be 'plus', 'sample', or a centroid matrix")
    else:
        start = _observations(start, "Start")
        if start.shape != (count, data.shape[1]) or not np.isfinite(start).all() or runs != 1:
            raise ValueError("Supply one finite k-by-p centroid matrix for a single run")

    generator = np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))
    best = None
    for _ in range(runs):
        initial = _kmeans_centers(data, count, start, generator)
        candidate = _kmeans_batch(data, initial, iterations, empty_action)
        if best is None or candidate[2].sum() < best[2].sum():
            best = candidate
    labels, centers, sums, distances = best
    indices = np.full((len(values), 1), np.nan) if not keep.all() else np.empty((len(values), 1), dtype=int)
    indices[keep, 0] = labels + 1
    all_distances = np.full((len(values), count), np.nan)
    all_distances[keep] = distances
    return _outputs(nargout, indices, centers, sums.reshape(-1, 1), all_distances)


_DISTANCE_METRICS = {
    "euclidean": "euclidean", "squaredeuclidean": "sqeuclidean",
    "seuclidean": "seuclidean", "cityblock": "cityblock", "minkowski": "minkowski",
    "chebychev": "chebyshev", "mahalanobis": "mahalanobis", "cosine": "cosine",
    "correlation": "correlation", "spearman": "correlation", "hamming": "hamming",
    "jaccard": "jaccard",
}


def _jaccard_distance(a, b):
    present = np.count_nonzero((a != 0) | (b != 0))
    return np.count_nonzero(a != b) / present if present else 0.0


def pdist(x, distance="euclidean", dist_parameter=None):
    """Compute condensed pairwise distances between rows of a matrix.

    Supported metrics are euclidean, squaredeuclidean, seuclidean, cityblock,
    minkowski, chebychev, mahalanobis, cosine, correlation, spearman, hamming,
    and jaccard. Use dist_parameter for scale, exponent, or covariance.
    Distances involving a row with NaNs are NaN.

    Example: distances = pdist([[0, 0], [3, 0], [3, 4]])
    """
    from scipy.spatial.distance import pdist as scipy_pdist

    data = _observations(x)
    if not isinstance(distance, str) or distance not in _DISTANCE_METRICS:
        raise ValueError("Unsupported pairwise distance")
    if dist_parameter is not None and distance not in ("seuclidean", "minkowski", "mahalanobis"):
        raise ValueError("DistParameter applies to seuclidean, minkowski, and mahalanobis")
    metric = _DISTANCE_METRICS[distance]
    options = {}
    missing = np.isnan(data).any(axis=1)
    if distance == "minkowski":
        p = _numeric_array(2 if dist_parameter is None else dist_parameter, "Minkowski exponent")
        if p.size != 1 or not isfinite(p.item()) or p.item() <= 0:
            raise ValueError("Minkowski exponent must be a finite positive scalar")
        options["p"] = float(p.item())
    elif distance == "seuclidean":
        if dist_parameter is None:
            from .statistics import std

            scale = std(data, 0, 1, "omitnan").ravel()
        else:
            scale = _sample_vector(dist_parameter, "Scale").astype(float)
            if scale.size != data.shape[1] or not np.all(np.isfinite(scale) & (scale > 0)):
                raise ValueError("Scale must contain one finite positive value per variable")
        options["V"] = scale**2
    elif distance == "mahalanobis":
        if dist_parameter is None:
            complete = data[~missing]
            if len(complete) < 2:
                raise ValueError("Mahalanobis covariance requires at least two complete observations")
            covariance = np.atleast_2d(np.cov(complete, rowvar=False))
        else:
            covariance = np.atleast_2d(_numeric_array(dist_parameter, "Covariance"))
        shape = (data.shape[1],) * 2
        if (covariance.shape != shape or not np.isfinite(covariance).all()
                or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=0)):
            raise ValueError("Covariance must be a finite symmetric p-by-p matrix")
        try:
            np.linalg.cholesky(covariance)
            options["VI"] = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            raise ValueError("Covariance must be positive definite") from None
    elif distance == "spearman":
        from scipy.stats import rankdata

        data = rankdata(data, axis=1, nan_policy="propagate")
    elif distance == "jaccard":
        metric = _jaccard_distance
    result = scipy_pdist(data, metric, **options)
    if missing.any():
        offset = 0
        for index, missing_row in enumerate(missing[:-1]):
            remaining = missing[index + 1:]
            pairs = result[offset:offset + remaining.size]
            if missing_row:
                pairs[:] = np.nan
            else:
                pairs[remaining] = np.nan
            offset += remaining.size
    return result


def squareform(x, direction=None):
    """Convert between a condensed distance vector and a symmetric matrix.

    Supply 'tomatrix' or 'tovector' to resolve scalar ambiguity. A NaN pair
    is symmetric when both off-diagonal entries are NaN.

    Example: squareform(pdist([[0], [2], [5]]))
    """
    from scipy.spatial.distance import squareform as scipy_squareform

    values = _numeric_array(x, "Distances")
    if direction is not None and (not isinstance(direction, str) or direction not in ("tomatrix", "tovector")):
        raise ValueError("Direction must be 'tomatrix' or 'tovector'")
    vector = values.ndim < 2 or (values.ndim == 2 and 1 in values.shape)
    if direction == "tomatrix" or (direction is None and vector):
        if not vector:
            raise ValueError("Supply a condensed distance vector")
        return scipy_squareform(values.reshape(-1), force="tomatrix")
    if values.ndim < 2 and values.size == 1:
        values = values.reshape(1, 1)
    if (values.ndim != 2 or values.shape[0] != values.shape[1]
            or np.any(values.diagonal() != 0)
            or not np.array_equal(values, values.T, equal_nan=True)):
        raise ValueError("Supply a symmetric square distance matrix with zero diagonal")
    return scipy_squareform(values, force="tovector", checks=False)


@dataclass(frozen=True, eq=False)
class LinearModel:
    """Least-squares model fitted to numeric predictors."""

    coefficients: np.ndarray
    standard_errors: np.ndarray
    p_values: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    r_squared: float
    rmse: float
    df_error: int
    num_observations: int
    intercept: bool

    def predict(self, x):
        """Return predictions for new observation rows."""
        predictors = len(self.coefficients) - self.intercept
        data = _observations(x, column_vector=predictors == 1)
        if data.shape[1] != predictors:
            raise ValueError("Use the same number of predictor columns as the fitted model")
        if self.intercept:
            return data @ self.coefficients[1:] + self.coefficients[0]
        return data @ self.coefficients


def fitlm(x, y, *, intercept=True):
    """Fit an ordinary least-squares model to numeric predictors and response.

    Rows are observations. A flat x is one predictor. Rows with NaNs in x or
    y are excluded, and training diagnostics retain their positions. The
    model provides .coefficients, .standard_errors, .p_values, .fitted,
    .residuals, .r_squared, .rmse, .df_error, and .predict(x). The intercept,
    if fitted, is the first coefficient. Rank-deficient fits use minimum-norm
    coefficients and report NaN for coefficient inference.

    Example: fitlm([0, 1, 2, 3], [1, 3, 5, 7]).predict([4, 5])
    """
    from scipy.special import stdtr

    data = _observations(x, column_vector=True)
    response = _sample_vector(y, "Response").astype(float)
    if len(data) != len(response) or np.isinf(response).any():
        raise ValueError("Response must have one finite or NaN entry per observation")
    if not isinstance(intercept, (bool, np.bool_)):
        raise ValueError("Intercept must be boolean")
    keep = ~np.isnan(response) & ~np.isnan(data).any(axis=1)
    observed = response[keep]
    if observed.size == 0:
        raise ValueError("Linear regression requires at least one complete observation")

    predictors = data[keep]
    design = np.column_stack((np.ones(len(predictors)), predictors)) if intercept else predictors
    coefficients, _, rank, _ = np.linalg.lstsq(design, observed, rcond=None)
    fitted = np.full(len(data), np.nan)
    fitted[keep] = design @ coefficients
    residuals = response - fitted
    residual_sum = np.dot(residuals[keep], residuals[keep])
    degrees = len(observed) - rank
    rmse = sqrt(residual_sum / degrees) if degrees > 0 else np.nan
    centered = observed - observed.mean() if intercept else observed
    total_sum = np.dot(centered, centered)
    r_squared = 1 - residual_sum / total_sum if total_sum else np.nan
    errors = np.full_like(coefficients, np.nan)
    p_values = errors.copy()
    if rank == len(coefficients) and degrees > 0:
        triangular = np.linalg.qr(design, mode="r")
        inverse = np.linalg.solve(triangular, np.eye(rank))
        errors = rmse * np.linalg.norm(inverse, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            p_values = 2 * stdtr(degrees, -np.abs(coefficients / errors))
    return LinearModel(coefficients, errors, p_values, fitted, residuals, float(r_squared),
                       float(rmse), int(degrees), len(observed), bool(intercept))
