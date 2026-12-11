"""Goodness-of-fit, dispersion, runs and factorial tests for numeric samples."""

import numpy as np

from .catalog import _integer
from .statistical_groups import _labels
from .statistical_learning import _hypothesis_options, _outputs, _sample_vector
from .statistics import _numeric_array


def chi2gof(x, *, edges=None, nbins=10, expected=None, nparams=None, emin=5,
           frequency=None, alpha=0.05, nargout=1):
    """Test goodness of fit using normal-fit or supplied expected bin counts.

    Supports histogram edges, frequency counts, fitted parameter adjustment,
    and pooling low-count tail bins. The third output holds pooled details.

    Example: h, p = chi2gof([1, 2, 3, 4], edges=[0, 2.5, 5], expected=[2, 2], emin=0, nargout=2)
    """
    from scipy.special import ndtr
    from scipy.stats import chi2

    alpha = _hypothesis_options(alpha, "both")
    samples = _sample_vector(x, "Data").astype(float)
    weights = np.ones(len(samples)) if frequency is None else _sample_vector(frequency, "Frequency").astype(float)
    if (len(weights) != len(samples) or np.isinf(samples).any()
            or not np.all(np.isfinite(weights) & (weights >= 0) & (weights == np.floor(weights)))):
        raise ValueError("Use finite counts and finite or missing observations")
    keep = ~np.isnan(samples) & (weights > 0)
    samples, weights = samples[keep], weights[keep]
    count = weights.sum()
    if count == 0:
        raise ValueError("At least one observation is required")
    if edges is None:
        bins = np.histogram_bin_edges(samples, bins=_integer(nbins, 2, "NBins"))
        bins[[0, -1]] = [-np.inf, np.inf]
    else:
        bins = _sample_vector(edges, "Edges").astype(float)
        if bins.size < 3 or not np.all(np.diff(bins) > 0) or samples.min() < bins[0] or samples.max() > bins[-1]:
            raise ValueError("Supply increasing bin edges covering all samples")
    observed = np.histogram(samples, bins, weights=weights)[0]
    parameters = (2 if expected is None else 0) if nparams is None else _integer(nparams, 0, "NParams")
    if expected is None:
        mean = np.average(samples, weights=weights)
        variance = np.average((samples - mean)**2, weights=weights)
        if variance <= 0:
            raise ValueError("A fitted normal distribution requires varying observations")
        limits = (bins - mean) / np.sqrt(variance)
        mass = np.where(limits[:-1] > 0, ndtr(-limits[:-1]) - ndtr(-limits[1:]), np.diff(ndtr(limits)))
        anticipated = count * mass
    else:
        anticipated = _sample_vector(expected, "Expected counts").astype(float)
        if (len(anticipated) != len(observed) or not np.all(np.isfinite(anticipated) & (anticipated >= 0))
                or not np.isclose(anticipated.sum(), count)):
            raise ValueError("Expected counts must match the bins and sum to the observed count")
    minimum = _integer(emin, 0, "EMin")
    start, stop = 0, len(observed)
    while stop - start > 1 and anticipated[start] < minimum:
        observed[start + 1] += observed[start]
        anticipated[start + 1] += anticipated[start]
        start += 1
    while stop - start > 1 and anticipated[stop - 1] < minimum:
        observed[stop - 2] += observed[stop - 1]
        anticipated[stop - 2] += anticipated[stop - 1]
        stop -= 1
    boundary = np.r_[bins[0], bins[start + 1:stop], bins[-1]]
    observed, anticipated = observed[start:stop], anticipated[start:stop]
    nonzero = anticipated > 0
    statistic = (np.inf if np.any(observed[~nonzero]) else
                 np.sum((observed[nonzero] - anticipated[nonzero])**2 / anticipated[nonzero]))
    df = len(observed) - 1 - parameters
    probability = chi2.sf(statistic, df) if df > 0 else np.nan
    return _outputs(nargout, bool(probability <= alpha), probability,
                    {"chi2stat": statistic, "df": df, "edges": boundary, "O": observed, "E": anticipated})


def _runs_exact(observed, above, below):
    from scipy.special import gammaln, logsumexp

    def choose(n, k):
        valid = (k >= 0) & (k <= n)
        return np.where(valid, gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1), -np.inf)

    runs = np.arange(2, min(2 * min(above, below) + 1, above + below) + 1)
    a, b = (runs + 1) // 2, runs // 2
    log_count = np.logaddexp(choose(above - 1, a - 1) + choose(below - 1, b - 1),
                             choose(above - 1, b - 1) + choose(below - 1, a - 1))
    total = choose(above + below, above)
    return tuple(np.exp(logsumexp(log_count[mask]) - total) for mask in (runs <= observed, runs >= observed))


def runstest(x, value=None, *, alpha=0.05, tail="both", method="exact", nargout=1):
    """Test runs above and below the mean or a supplied threshold.

    Values equal to the threshold and NaNs are omitted. Choose exact or
    continuity-corrected normal probabilities for the runs count.

    Example: h, p, details = runstest([1, 1, 1, 5, 5, 5], nargout=3)
    """
    from scipy.special import ndtr

    alpha = _hypothesis_options(alpha, tail)
    if not isinstance(method, str) or method not in ("exact", "approximate"):
        raise ValueError("Method must be 'exact' or 'approximate'")
    data = _sample_vector(x, "Data").astype(float)
    data = data[~np.isnan(data)]
    if not data.size or not np.isfinite(data).all():
        raise ValueError("Supply finite or missing observations")
    cutoff = data.mean() if value is None else _numeric_array(value, "Threshold")
    if np.ndim(cutoff) or not np.isfinite(cutoff):
        raise ValueError("Threshold must be a finite scalar")
    signs = data[data != cutoff] > cutoff
    above = int(signs.sum())
    below = len(signs) - above
    if not above or not below:
        raise ValueError("Require observations both above and below the threshold")
    runs = 1 + np.count_nonzero(signs[1:] != signs[:-1])
    count = len(signs)
    mean = 1 + 2 * above * below / count
    variance = 2 * above * below * (2 * above * below - count) / (count**2 * (count - 1))
    z = (runs - mean) / np.sqrt(variance) if variance > 0 else 0.0
    if method == "exact" or variance == 0:
        left, right = _runs_exact(runs, above, below)
    else:
        left = ndtr((runs + 0.5 - mean) / np.sqrt(variance))
        right = ndtr((mean - runs + 0.5) / np.sqrt(variance))
    p = float(np.clip({"both": 2 * min(left, right), "left": left, "right": right}[tail], 0, 1))
    return _outputs(nargout, p <= alpha, p, {"nruns": runs, "n1": above, "n0": below, "z": z})


def vartestn(x, group=None, *, test_type="Bartlett", displayopt="off", nargout=1):
    """Compare independent group variances with Bartlett, Levene, or O'Brien tests.

    Use matrix columns or one label per vector sample. Outputs are p-value
    and statistics, with NaN samples and missing group labels omitted.

    Example: p, stats = vartestn([[1, 4], [2, 2], [3, 1], [4, 8]], nargout=2)
    """
    from scipy import stats

    if displayopt != "off":
        raise ValueError("The numerical command uses displayopt='off'")
    data = _numeric_array(x, "Data").astype(float)
    if data.ndim > 2 or np.isinf(data).any():
        raise ValueError("Data must be a vector or matrix without infinities")
    if group is None:
        samples = [column[~np.isnan(column)] for column in np.atleast_2d(data).T]
    else:
        data = _sample_vector(data, "Data")
        indices, names, _ = _labels(group)
        if indices.size != data.size:
            raise ValueError("Supply one group label per observation")
        samples = [data[(indices == i) & ~np.isnan(data)] for i in range(len(names))]
        samples = [sample for sample in samples if len(sample)]
    if len(samples) < 2 or any(len(sample) < 2 for sample in samples):
        raise ValueError("At least two groups of two observations are required")
    if test_type == "Bartlett":
        deviations = np.array([sample.std(ddof=1) for sample in samples])
        if np.any(deviations == 0):
            statistic, p = (np.inf, 0.0) if np.any(deviations > 0) else (np.nan, np.nan)
        else:
            statistic, p = stats.bartlett(*samples)
        details = {"chisqstat": statistic, "df": len(samples) - 1}
    else:
        if test_type == "OBrien":
            if any(len(sample) < 3 for sample in samples):
                raise ValueError("O'Brien's test requires three observations per group")
            deviations = stats.obrientransform(*samples)
        elif test_type == "LeveneQuadratic":
            deviations = [(sample - sample.mean())**2 for sample in samples]
        elif test_type == "LeveneAbsolute":
            deviations = [abs(sample - sample.mean()) for sample in samples]
        elif test_type == "BrownForsythe":
            deviations = [abs(sample - np.median(sample)) for sample in samples]
        else:
            raise ValueError("Unsupported variance test type")
        if all(np.ptp(sample) == 0 for sample in deviations):
            statistic, p = (np.inf, 0.0) if np.ptp([sample[0] for sample in deviations]) else (np.nan, np.nan)
        else:
            statistic, p = stats.f_oneway(*deviations)
        details = {"fstat": statistic, "df": [len(samples) - 1, sum(map(len, samples)) - len(samples)]}
    return _outputs(nargout, p, details)


def ansaribradley(x, y, *, alpha=0.05, tail="both", nargout=1):
    """Test equal dispersion with SciPy's Ansari-Bradley exact or normal method.

    Optional outputs contain the p-value and symmetric rank-sum statistic.

    Example: h, p, stats = ansaribradley([-10, 0, 10], [-1, 0, 1], nargout=3)
    """
    from scipy.stats import ansari

    alpha = _hypothesis_options(alpha, tail)
    first, second = _sample_vector(x, "X"), _sample_vector(y, "Y")
    first, second = first[~np.isnan(first)], second[~np.isnan(second)]
    if min(first.size, second.size) < 2 or not np.all(np.isfinite(np.r_[first, second])):
        raise ValueError("Each sample needs at least two finite observations")
    # SciPy uses the normal approximation automatically for tied pooled ranks.
    from warnings import catch_warnings, filterwarnings

    with catch_warnings():
        filterwarnings("ignore", "Ties preclude use of exact statistic", UserWarning)
        result = ansari(first, second, alternative={"both": "two-sided", "left": "less", "right": "greater"}[tail])
    return _outputs(nargout, bool(result.pvalue <= alpha), result.pvalue, {"W": result.statistic})


def _experiment(y, reps, displayopt):
    if displayopt != "off":
        raise ValueError("The numerical command uses displayopt='off'")
    array = _numeric_array(y, "Data").astype(float)
    repeats = _integer(reps, 1, "Replicates")
    if (array.ndim != 2 or array.shape[1] < 2 or len(array) < 2 * repeats or len(array) % repeats
            or not np.isfinite(array).all()):
        raise ValueError("Supply a complete balanced treatment matrix with at least two row and column levels")
    return array.reshape(-1, repeats, array.shape[1])


def friedman(x, reps=1, displayopt="off", *, nargout=1):
    """Compare treatment columns by ranks within complete randomized blocks.

    Consecutive rows form each replicate block. Returns the asymptotic
    p-value, optional test table, and optional group mean ranks.

    Example: friedman([[1, 3, 4], [4, 1, 9], [2, 5, 7], [6, 3, 8]])
    """
    from scipy.stats import chi2, rankdata

    data = _experiment(x, reps, displayopt)
    blocks, repeats, columns = data.shape
    ranks = rankdata(data.reshape(blocks, -1), axis=1)
    center = (ranks.shape[1] + 1) / 2
    within = np.sum((ranks - center)**2)
    means = ranks.reshape(data.shape).mean(axis=(0, 1))
    between = blocks * repeats * np.sum((means - center)**2)
    df = columns - 1
    statistic = (ranks.shape[1] - 1) * blocks * between / within if within > 0 else np.nan
    p = chi2.sf(statistic, df)
    table = [["Source", "SS", "df", "MS", "Chi-sq", "Prob>Chi-sq"],
             ["Columns", between, df, between / df, statistic, p],
             ["Error", within - between, blocks * (ranks.shape[1] - 1) - df, None, None, None],
             ["Total", within, blocks * (ranks.shape[1] - 1), None, None, None]]
    return _outputs(nargout, p, table, {"meanranks": means[None, :], "n": blocks * repeats})


def anova2(y, reps=1, displayopt="off", *, nargout=1):
    """Run balanced two-way ANOVA with complete numeric observations.

    The p-value row is in column, row, interaction order. Interaction is
    estimated only with replication. Optional outputs give an ANOVA table
    and fitted group summaries.

    Example: anova2([[1, 3], [2, 7], [3, 8], [4, 11]], 2)
    """
    from scipy.stats import f

    data = _experiment(y, reps, displayopt)
    rows, repeats, cols = data.shape
    row_means, column_means = data.mean(axis=(1, 2)), data.mean(axis=(0, 1))
    cell_means, center = data.mean(axis=1), data.mean()
    ss_rows = repeats * cols * np.sum((row_means - center)**2)
    ss_cols = repeats * rows * np.sum((column_means - center)**2)
    ss_interaction = repeats * np.sum((cell_means - row_means[:, None] - column_means + center)**2)
    dfr, dfc = rows - 1, cols - 1
    effects = [("Columns", ss_cols, dfc), ("Rows", ss_rows, dfr)]
    if repeats > 1:
        effects.append(("Interaction", ss_interaction, dfr * dfc))
        error = np.sum((data - cell_means[:, None, :])**2)
        dfe = rows * cols * (repeats - 1)
    else:
        error, dfe = ss_interaction, dfr * dfc
    table = [["Source", "SS", "df", "MS", "F", "Prob>F"]]
    mse = error / dfe
    probabilities = []
    for label, ss, degrees in effects:
        ms = ss / degrees
        statistic = ms / mse if mse > 0 else (np.inf if ms > 0 else np.nan)
        p = f.sf(statistic, degrees, dfe)
        probabilities.append(p)
        table.append([label, ss, degrees, ms, statistic, p])
    table.extend([["Error", error, dfe, mse, None, None], ["Total", np.sum((data - center)**2), data.size - 1, None, None, None]])
    return _outputs(nargout, np.array([probabilities]), table,
                    {"rowmeans": row_means[:, None], "colmeans": column_means[None, :], "df": dfe, "s": np.sqrt(mse)})
