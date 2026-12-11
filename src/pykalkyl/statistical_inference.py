"""Grouped tests, ranks, dispersion, and ordinary least-squares diagnostics."""

from math import sqrt
from warnings import catch_warnings, filterwarnings

import numpy as np

from .catalog import _integer, _working_array
from .statistical_learning import _hypothesis_options, _observations, _outputs, _sample_vector
from .statistics import _all_elements, _numeric_array


def _group_codes(group):
    labels = np.asarray(group, dtype=object)
    if labels.ndim > 2 or (labels.ndim == 2 and 1 not in labels.shape):
        raise ValueError("Group labels must be a row or column vector")
    codes = np.full(labels.size, -1, dtype=np.intp)
    groups = {}
    for index, label in enumerate(labels.flat):
        if label is None or (isinstance(label, str) and not label.strip()):
            continue
        if isinstance(label, (float, np.floating)) and np.isnan(label):
            continue
        if not isinstance(label, (str, int, float, np.integer, np.floating, np.bool_)):
            raise ValueError("Use numeric or text group labels")
        codes[index] = groups.setdefault(label, len(groups))
    return codes, [str(label) for label in groups]


def _group_samples(data, group, displayopt):
    if not isinstance(displayopt, str) or displayopt.lower() != "off":
        raise ValueError("The numerical wrapper uses displayopt='off'")
    values = _numeric_array(data, "Sample data").astype(float, copy=False)
    if not 1 <= values.ndim <= 2 or np.isinf(values).any():
        raise ValueError("Supply a real vector or matrix without infinities")
    vector = values.ndim == 1 or 1 in values.shape
    if group is None or not np.size(group):
        if vector:
            raise ValueError("Specify a group label for each observation of a vector")
        sample_codes = np.arange(values.shape[1])
        names = [str(number) for number in range(1, values.shape[1] + 1)]
    else:
        sample_codes, names = _group_codes(group)
        if sample_codes.size != (values.size if vector else values.shape[1]):
            raise ValueError("Supply one label per observation of a vector or per matrix column")
    flat = values.ravel(order="F")
    codes = sample_codes if vector else np.repeat(sample_codes, values.shape[0])
    present = (codes >= 0) & ~np.isnan(flat)
    codes = codes[present]
    order = np.argsort(codes, kind="stable")
    codes = codes[order]
    breaks = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    if not breaks.size:
        raise ValueError("At least two nonempty groups are required")
    samples = np.split(flat[present][order], breaks)
    used_names = [names[code] for code in codes[np.r_[0, breaks]]]
    return samples, used_names


def _group_summary(samples):
    counts = np.asarray([sample.size for sample in samples])
    means = np.asarray([sample.mean() for sample in samples])
    overall = np.average(means, weights=counts)
    between = float(counts @ (means - overall)**2)
    within = sum(float((sample - mean) @ (sample - mean)) for sample, mean in zip(samples, means))
    return counts, means, between, within


def anova1(y, group=None, displayopt="off", *, nargout=1):
    """Run one-way analysis of variance on a matrix or labeled vector.

    Matrix columns identify groups by default. Matching labels combine
    columns. A vector requires a label per observation. Omit NaN samples
    and missing labels. nargout selects p, an ANOVA table as nested lists
    and a statistics dictionary. The wrapper returns numerical results.

    Example: p, tbl, stats = anova1([[1, 4], [2, 5], [3, 6]], nargout=3)
    """
    from scipy.special import fdtrc

    samples, names = _group_samples(y, group, displayopt)
    counts, means, between, within = _group_summary(samples)
    degrees = len(samples) - 1
    error_degrees = int(counts.sum()) - len(samples)
    ms_groups = between / degrees
    ms_error = within / error_degrees if error_degrees > 0 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = float(np.divide(ms_groups, ms_error))
    p = float(fdtrc(degrees, error_degrees, statistic))
    source = "Columns" if group is None or not np.size(group) else "Groups"
    table = [["Source", "SS", "df", "MS", "F", "Prob>F"],
             [source, between, degrees, ms_groups, statistic, p],
             ["Error", within, error_degrees, ms_error, None, None],
             ["Total", between + within, degrees + error_degrees, None, None, None]]
    report = {"gnames": names, "n": counts, "source": "anova1", "means": means,
              "df": error_degrees, "s": sqrt(ms_error)}
    return _outputs(nargout, p, table, report)


def kruskalwallis(x, group=None, displayopt="off", *, nargout=1):
    """Run the one-way Kruskal-Wallis test with tie-adjusted ranks.

    Accept matrix columns or a vector with observation labels. Omit NaN
    samples and missing labels. nargout selects the p-value, rank ANOVA
    table and a statistics dictionary. The wrapper returns numerical results.

    Example: p, tbl, stats = kruskalwallis([[1, 4], [2, 5], [3, 6]], nargout=3)
    """
    from scipy.special import chdtrc

    samples, names = _group_samples(x, group, displayopt)
    ranks, ties = _rank_vector(np.concatenate(samples))
    ranks_by_group = np.split(ranks, np.cumsum([sample.size for sample in samples[:-1]]))
    counts, means, between, within = _group_summary(ranks_by_group)
    degrees = len(samples) - 1
    error_degrees = len(ranks) - len(samples)
    total = between + within
    # Normalizing by the total rank variance applies the usual tie correction.
    statistic = (len(ranks) - 1) * between / total if total else 0.0
    p = float(chdtrc(degrees, statistic))
    source = "Columns" if group is None or not np.size(group) else "Groups"
    table = [["Source", "SS", "df", "MS", "Chi-sq", "Prob>Chi-sq"],
             [source, between, degrees, between / degrees, statistic, p],
             ["Error", within, error_degrees, within / error_degrees if error_degrees else np.nan, None, None],
             ["Total", total, degrees + error_degrees, None, None, None]]
    report = {"gnames": names, "n": counts, "source": "kruskalwallis",
              "meanranks": means, "sumt": float(np.sum(ties**3 - ties))}
    return _outputs(nargout, p, table, report)


def _rank_vector(vector, both_ends=False):
    """Rank nonmissing values and return the sizes of their tie groups."""
    good = np.flatnonzero(~np.isnan(vector))
    ranks = np.full(vector.shape, np.nan)
    if not good.size:
        return ranks, np.empty(0, dtype=float)
    ordered = good[np.argsort(vector[good], kind="stable")]
    sorted_values = vector[ordered]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    counts = np.diff(starts, append=good.size)
    raw_ranks = np.arange(1, good.size + 1)
    if both_ends:
        raw_ranks = np.minimum(raw_ranks, raw_ranks[::-1])
    averages = np.add.reduceat(raw_ranks.astype(float), starts) / counts
    ranks[ordered] = np.repeat(averages, counts)
    return ranks, counts.astype(float)


def _rank_flags(tieflag, bidirectional):
    flags = np.asarray([tieflag, bidirectional])
    if flags.shape != (2,) or flags.dtype.kind not in "biuf" or not np.all((flags == 0) | (flags == 1)):
        raise ValueError("Rank flags must be scalar zero or one")
    if bool(tieflag) and bool(bidirectional):
        raise ValueError("Choose either Kendall tie adjustments or ranks from both ends")


def tiedrank(x, tieflag=0, bidirectional=0, *, nargout=1):
    """Assign average ranks to ties and keep NaN positions.

    Operates on vectors, the columns of a matrix, or the second dimension
    of an N-D array. Set tieflag=1 for Kendall adjustments, or
    bidirectional=1 for rank 1 at both ends. nargout=2 adds tie adjustments.

    Example: rankings, tieadj = tiedrank([-2, 1, 3, 1, 4], nargout=2)
    """
    _rank_flags(tieflag, bidirectional)
    original = _numeric_array(x, "x")
    vector = original.ndim < 2 or (original.ndim == 2 and 1 in original.shape)
    axis = 0 if vector or original.ndim == 2 else 1
    values = original.ravel() if vector else original
    moved = np.moveaxis(values, axis, -1)
    count = 3 if tieflag else 1
    ranks = np.empty(moved.shape)
    adjustments = np.empty((*moved.shape[:-1], count))
    for index in np.ndindex(moved.shape[:-1]):
        ranks[index], sizes = _rank_vector(moved[index], bool(bidirectional))
        pairs = sizes * (sizes - 1)
        if tieflag:
            adjustments[index] = [pairs.sum() / 2,
                                  pairs @ (sizes - 2),
                                  pairs @ (2 * sizes + 5)]
        else:
            adjustments[index] = pairs @ (sizes + 1) / 2
    ranks = np.moveaxis(ranks, -1, axis).reshape(original.shape)[()]
    adjustments = np.moveaxis(adjustments, -1, axis)
    if vector:
        adjustments = adjustments.reshape(3, 1) if tieflag else adjustments.item()
    return _outputs(nargout, ranks, adjustments)


def _signed_rank_tails(ranks, observed):
    # Doubled average ranks are integers. Count sign assignments by their sum.
    weights = (2 * ranks).astype(np.intp).tolist()
    total = sum(weights)
    threshold = min(round(2 * observed), total - round(2 * observed))
    ways = [1] + [0] * threshold
    reached = 0
    for weight in weights:
        reached = min(reached + weight, threshold)
        for subtotal in range(reached, weight - 1, -1):
            ways[subtotal] += ways[subtotal - weight]
    denominator = 1 << len(weights)
    lower = sum(ways) / denominator
    upper = (denominator - sum(ways[:-1])) / denominator
    return (lower, upper) if 2 * observed <= total - 2 * observed else (upper, lower)


def signrank(x, y=0, *, alpha=0.05, tail="both", method=None, nargout=1):
    """Run a one-sample or paired Wilcoxon signed-rank test.

    Pass a null median or paired sample as y. Omit NaNs and zero differences.
    Use exact sign-permutation probabilities up to 15 observations by
    default, or the asymptotic normal calculation. nargout selects p, h,
    and a dictionary with the positive rank sum and optional z value.

    Example: p, h = signrank([1, 2, 3, 4, 5, 6], nargout=2)
    """
    from scipy.special import ndtr

    alpha = _hypothesis_options(alpha, tail)
    if method is not None and (not isinstance(method, str) or method not in ("exact", "approximate")):
        raise ValueError("Method must be 'exact' or 'approximate'")
    first = _sample_vector(x, "x")
    other = _sample_vector(y, "Null median or sample y")
    if other.size not in (1, first.size):
        raise ValueError("Paired samples must have equal lengths")
    if np.isinf(first).any() or np.isinf(other).any():
        raise ValueError("Samples may contain NaNs but must not contain infinities")
    with np.errstate(over="ignore", invalid="ignore"):
        difference = first.astype(float) - other.astype(float)
        tolerance = (np.spacing(np.abs(first.astype(np.float32 if first.dtype == np.float32 else float)))
                     + np.spacing(np.abs(other.astype(np.float32 if other.dtype == np.float32 else float)))
                     if other.size != 1 else 0)
    nonzero = ~np.isnan(difference) & (np.abs(difference) > 0) & (np.abs(difference) >= tolerance)
    difference = difference[nonzero]
    ranks, _ = _rank_vector(np.abs(difference))
    observed = float(ranks[difference > 0].sum())
    stats = {"signedrank": observed, "zval": []}
    if not ranks.size:
        if method == "approximate":
            stats["zval"] = 0.0
        return _outputs(nargout, 1.0, False, stats)
    if method == "exact" or (method is None and ranks.size <= 15):
        left, right = _signed_rank_tails(ranks, observed)
    else:
        z = (2 * observed - ranks.sum()) / np.sqrt(ranks @ ranks)
        stats["zval"] = float(z)
        left, right = ndtr(z), ndtr(-z)
    p = float(left if tail == "left" else right if tail == "right" else min(1.0, 2 * min(left, right)))
    return _outputs(nargout, p, p <= alpha, stats)


def mad(x, flag=0, dim=None):
    """Compute mean or median absolute deviation, omitting NaNs.

    Flag 0 (default) uses the mean and flag 1 uses the median. The result
    uses the first nonsingleton dimension by default. Pass 1-based axes
    individually or as a vector, or pass 'all'.

    Example: mad([[1, 2], [3, 6], [5, 9]], 1)
    """
    if isinstance(flag, (bool, np.bool_)):
        flag = int(flag)
    flag = _integer(flag, 0, "Flag")
    if flag > 1:
        raise ValueError("Flag must be zero or one")
    values = _numeric_array(x, "x")
    original, working, default = _working_array(values, None)
    all_values = _all_elements(original, dim)
    if all_values:
        working, axes = original, None
    elif dim is None:
        axes = (default,)
    else:
        axes = tuple(_integer(value, 1, "Dimension") - 1 for value in _sample_vector(dim, "Dimensions"))
        if not axes or len(set(axes)) != len(axes):
            raise ValueError("Supply one or more distinct dimensions")
        axes = tuple(axis for axis in axes if axis < working.ndim)
    reducer = np.nanmedian if flag else np.nanmean
    with catch_warnings(), np.errstate(invalid="ignore", over="ignore"):
        filterwarnings("ignore", "(?:Mean of empty slice|All-NaN slice encountered)", RuntimeWarning)
        center = reducer(working, axis=axes, keepdims=True)
        result = reducer(np.abs(working - center), axis=axes, keepdims=not all_values)
    if original.ndim == 0 or all_values or (original.ndim == 1 and 1 in axes):
        return result.reshape(())[()]
    return result.reshape(-1) if original.ndim == 1 else result


def regress(y, X, alpha=0.05, *, nargout=1):
    """Fit ordinary least squares from an explicit numeric design matrix.

    The caller supplies the intercept column of ones when desired. Rank-
    deficient columns are pivoted and redundant coefficients set to zero.
    NaN observations are omitted. nargout selects coefficients, coefficient
    intervals, residuals, externally studentized residual intervals, and
    [R-squared, F, p, error variance]. F and p require an intercept.

    Example: coefficients = regress([1, 3, 5, 7], [[1, 0], [1, 1], [1, 2], [1, 3]])
    """
    from scipy.linalg import qr, solve_triangular
    from scipy.special import fdtrc, stdtrit

    alpha = _hypothesis_options(alpha, "both")
    count = _integer(nargout, 1, "nargout")
    if count > 5:
        raise ValueError("nargout must be between 1 and 5")
    design = _observations(X, column_vector=True)
    outcome = _sample_vector(y, "Response").astype(float)
    if outcome.size != len(design) or np.isinf(outcome).any():
        raise ValueError("Supply one real response without infinities per design row")
    kept = ~np.isnan(outcome) & ~np.isnan(design).any(axis=1)
    x, y = design[kept], outcome[kept]
    n, columns = x.shape
    if not n:
        raise ValueError("Regression requires at least one complete observation")
    q, r, order = qr(x, mode="economic", pivoting=True, check_finite=False)
    rank = int(np.count_nonzero(np.abs(np.diag(r)) > max(x.shape) * np.finfo(float).eps * abs(r[0, 0])))
    factor = r[:rank, :rank]
    basis = q[:, :rank]
    active = order[:rank]
    coefs = np.zeros((columns, 1))
    coefs[active, 0] = solve_triangular(factor, basis.T @ y, check_finite=False)
    if count == 1:
        return coefs

    errors = y - x[:, active] @ coefs[active, 0]
    squared_error = float(errors @ errors)
    degrees = n - rank
    mse = squared_error / degrees if degrees else np.nan
    inverse = solve_triangular(factor, np.eye(rank), check_finite=False)
    standard = np.sqrt(mse * np.sum(inverse**2, axis=1))
    half_width = -stdtrit(degrees, alpha / 2) * standard
    limits = np.zeros((columns, 2))
    limits[active] = coefs[active] + np.column_stack((-half_width, half_width))
    if count == 2:
        return coefs, limits

    residuals = np.full((len(kept), 1), np.nan)
    residuals[kept, 0] = errors
    if count == 3:
        return coefs, limits, residuals

    leverage = np.maximum(0, 1 - np.sum(basis**2, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        deleted_mse = (squared_error - errors**2 / leverage) / (degrees - 1)
        variance = np.maximum(deleted_mse, 0) * leverage
    variance[(leverage <= np.finfo(float).eps) | (degrees <= 1)] = np.nan
    residual_width = -stdtrit(degrees - 1, alpha / 2) * np.sqrt(variance)
    residual_limits = np.full((len(kept), 2), np.nan)
    residual_limits[kept] = np.column_stack((errors - residual_width, errors + residual_width))
    if count == 4:
        return coefs, limits, residuals, residual_limits

    centered_y = y - y.mean()
    total = float(centered_y @ centered_y)
    r_squared = 1 - squared_error / total if total else np.nan
    statistic = p = np.nan
    if degrees > 0 and rank > 1 and np.any(np.all(x == 1, axis=0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            statistic = float(np.divide(max(0, total - squared_error) / (rank - 1), mse))
        p = float(fdtrc(rank - 1, degrees, statistic))
    summary = np.array([[r_squared, statistic, p, mse]])
    return coefs, limits, residuals, residual_limits, summary
