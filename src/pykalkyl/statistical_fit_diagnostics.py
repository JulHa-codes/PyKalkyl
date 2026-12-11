"""Distribution diagnostics and regression residual autocorrelation tests."""

import numpy as np

from .catalog import _integer
from .statistical_learning import _outputs
from .statistics import _numeric_array


def _complete_sample(x, minimum=4):
    data = _numeric_array(x, "Sample")
    if data.ndim > 2 or (data.ndim == 2 and 1 not in data.shape):
        raise ValueError("Supply a sample vector")
    data = data.ravel()
    data = data[~np.isnan(data)].astype(float)
    if len(data) < minimum or not np.isfinite(data).all() or np.ptp(data) == 0:
        raise ValueError(f"Supply at least {minimum} varying finite observations")
    return data


def _significance(alpha):
    level = float(np.asarray(alpha).item())
    if not 0 < level < 1:
        raise ValueError("The significance level must lie between zero and one")
    return level


def _calibrate(data, statistic, generator, alpha, simulations, seed, nargout, *, lower=False):
    value = float(statistic(data[None, :])[0])
    count = _integer(simulations, 100, "Simulation count")
    level = _significance(alpha)
    rng = np.random.default_rng(seed)
    null = np.empty(count)
    batch_size = max(1, min(1024, 262144 // len(data)))
    for start in range(0, count, batch_size):
        stop = min(count, start + batch_size)
        null[start:stop] = statistic(generator(rng, (stop - start, len(data))))
    extreme = np.count_nonzero(null <= value) if lower else np.count_nonzero(null >= value)
    probability = (extreme + 1) / (count + 1)
    critical = np.quantile(null, level if lower else 1 - level)
    return _outputs(nargout, probability <= level, probability, value, critical)


def _fitted_cdf(data, distribution, log_tails=False):
    from scipy.special import log_ndtr, ndtr

    ordered = np.sort(data, axis=1)
    if distribution == "exponential":
        standard = ordered / data.mean(axis=1, keepdims=True)
        cdf = -np.expm1(-standard)
        with np.errstate(divide="ignore"):
            return (np.log(cdf), -standard) if log_tails else cdf
    center = data.mean(axis=1, keepdims=True)
    standard = (ordered - center) / data.std(axis=1, ddof=1, keepdims=True)
    return (log_ndtr(standard), log_ndtr(-standard)) if log_tails else ndtr(standard)


def adtest(x, *, Distribution="norm", Alpha=.05, simulations=9999, seed=0, nargout=1):
    """Run a composite Anderson-Darling test using Monte Carlo calibration.

    Available families are normal ('norm'), exponential ('exp') and
    lognormal ('logn'). The simulation refits each null sample.

    Example: adtest([-2, -.4, -.1, .2, .7, 1.8], nargout=4)
    """
    data = _complete_sample(x)
    distribution = str(Distribution).casefold()
    if distribution not in ("norm", "normal", "exp", "exponential", "logn", "lognormal"):
        raise ValueError("Use norm, exp, or logn as Distribution")
    if distribution in ("logn", "lognormal"):
        if np.any(data <= 0):
            raise ValueError("A lognormal sample requires positive observations")
        data = np.log(data)
    exponential = distribution in ("exp", "exponential")
    if exponential and np.any(data < 0):
        raise ValueError("An exponential sample requires nonnegative observations")
    sample_size = len(data)
    odd_weights = (2 * np.arange(sample_size) + 1) / sample_size

    def statistic(values):
        log_cdf, log_survival = _fitted_cdf(values, "exponential" if exponential else "normal", True)
        return -sample_size - (log_cdf + log_survival[:, ::-1]) @ odd_weights

    generator = np.random.Generator.exponential if exponential else np.random.Generator.normal
    return _calibrate(data, statistic, lambda rng, shape: generator(rng, size=shape),
                      Alpha, simulations, seed, nargout)


def lillietest(x, *, Distribution="normal", Alpha=.05, simulations=9999, seed=0, nargout=1):
    """Test a fitted normal or exponential family with the Lilliefors statistic.

    Monte Carlo p-values and critical values use a reproducible seed.

    Example: lillietest([-2, -.4, -.1, .2, .7, 1.8], nargout=4)
    """
    data = _complete_sample(x)
    family = str(Distribution).casefold()
    if family not in ("normal", "exponential"):
        raise ValueError("Use normal or exponential as Distribution")
    if family == "exponential" and np.any(data < 0):
        raise ValueError("An exponential sample requires nonnegative observations")
    before = np.arange(len(data)) / len(data)
    after = before + 1 / len(data)

    def statistic(values):
        cdf = _fitted_cdf(values, family)
        return np.maximum(np.max(cdf - before, axis=1), np.max(after - cdf, axis=1))

    generator = np.random.Generator.exponential if family == "exponential" else np.random.Generator.normal
    return _calibrate(data, statistic, lambda rng, shape: generator(rng, size=shape),
                      Alpha, simulations, seed, nargout)


def rjtest(x, *, Alpha=.05, simulations=9999, seed=0, nargout=1):
    """Apply the Ryan-Joiner normality test with Blom normal scores.

    The reference null is simulated at the observed sample size.

    Example: rjtest([-2, -.4, -.1, .2, .7, 1.8], nargout=4)
    """
    from scipy.special import ndtri

    data = _complete_sample(x)
    ranks = np.arange(1, len(data) + 1)
    scores = ndtri((ranks - 3/8) / (len(data) + .25))
    scores /= np.linalg.norm(scores)

    def statistic(values):
        ordered = np.sort(values, axis=1)
        ordered -= ordered.mean(axis=1, keepdims=True)
        return (ordered @ scores) / np.linalg.norm(ordered, axis=1)

    return _calibrate(data, statistic, lambda rng, shape: rng.normal(size=shape),
                      Alpha, simulations, seed, nargout, lower=True)


def barttest(x, alpha=.05, *, nargout=1):
    """Estimate the number of dimensions by testing the trailing PCA variances.

    Optional outputs give the sequential Bartlett p-values and chi-squares.

    Example: barttest([[0, 1], [1, 1], [3, 3], [4, 5], [7, 7]], nargout=3)
    """
    from scipy.stats import chi2

    data = _numeric_array(x, "Observations")
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError("Supply an observation matrix")
    data = data[~np.isnan(data).any(axis=1)]
    rows, width = data.shape
    if rows <= width or not np.isfinite(data).all():
        raise ValueError("Use finite data with more complete rows than columns")
    alpha = _significance(alpha)
    eigenvalues = np.linalg.svd(data - data.mean(axis=0), compute_uv=False)[::-1]**2
    prob, statistics = [], []
    for m in range(width, 1, -1):
        tail = eigenvalues[:m]
        coefficient = rows - 1 - (2 * width + 11) / 6 - (width - m) * 2 / 3
        if tail[-1] == 0:
            statistic = 0.
        elif tail[0] == 0:
            statistic = np.inf
        else:
            discrepancy = -np.log(tail / tail.mean()).sum()
            statistic = max(0., coefficient * discrepancy)
        statistics.append(statistic)
        prob.append(chi2.sf(statistic, (m - 1) * (m + 2) / 2))
    dimension = next((i for i, p in enumerate(prob, 1) if p > alpha), width)
    return _outputs(nargout, dimension, np.asarray(prob)[:, None], np.asarray(statistics)[:, None])


def dwtest(r, x, *, Method="approximate", Tail="both", nargout=1):
    """Run the Durbin-Watson test with the normal approximation.

    Supply residuals and the same numeric design matrix used to fit the
    model. Tail='right' tests for positive serial correlation.

    Example: dwtest([.5, -.4, -.2, .1, .2, -.4, .2], [[1], [1], [1], [1], [1], [1], [1]], nargout=2)
    """
    from scipy.special import ndtr

    residuals = _numeric_array(r, "Residuals").ravel().astype(float)
    design = _numeric_array(x, "Design")
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2 or len(design) != len(residuals):
        raise ValueError("Supply one design row per residual")
    valid = ~np.isnan(residuals) & ~np.isnan(design).any(axis=1)
    design, residuals = design[valid], residuals[valid]
    rows, width = design.shape
    if (rows <= width + 1 or not np.isfinite(residuals).all() or not np.isfinite(design).all()
            or not np.any(residuals)):
        raise ValueError("Supply a finite design with at least two residual degrees of freedom")
    if Method != "approximate" or Tail not in ("both", "left", "right"):
        raise ValueError("Use the approximate method with both, left or right tail")
    directions, triangular = np.linalg.qr(design, mode="reduced")
    if width and np.linalg.matrix_rank(triangular) < width:
        raise ValueError("The design must have full column rank")
    adjacent = np.diff(directions, axis=0)
    aq = np.vstack((-adjacent[0], -np.diff(adjacent, axis=0), adjacent[-1]))
    qaq = adjacent.T @ adjacent
    trace = 2 * (rows - 1) - np.trace(qaq)
    trace_squared = 6 * rows - 8 - 2 * np.sum(aq**2) + np.sum(qaq**2)
    df = rows - width
    variance = 2 * (trace_squared - trace**2 / df) / (df * (df + 2))
    if variance <= 0:
        raise ValueError("The Durbin-Watson null statistic has zero variance")
    statistic = np.sum(np.diff(residuals)**2) / np.sum(residuals**2)
    z = (statistic - trace / df) / np.sqrt(variance)
    p = ndtr(z) if Tail == "right" else ndtr(-z) if Tail == "left" else 2 * ndtr(-abs(z))
    return _outputs(nargout, p, statistic)
