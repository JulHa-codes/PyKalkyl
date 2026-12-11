"""Descriptive statistics and correlations for dense sample arrays."""

from warnings import catch_warnings, simplefilter

import numpy as np

from .catalog import _integer, _working_array
from .statistical_learning import _observations, _outputs
from .statistics import _all_elements, _missing_option, _numeric_array, _reduction_result


def _summary(x, dim, operation, *, complex_ok=False):
    original = _numeric_array(x, "Data", complex_ok=complex_ok)
    dtype = original.dtype if original.dtype.kind in "fc" else np.float64
    if _all_elements(original, dim):
        return np.asarray(operation(original.astype(dtype).ravel()), dtype=dtype)[()]
    _, working, axis = _working_array(original, dim)
    data = working.astype(dtype, copy=False)
    if axis >= data.ndim:
        return operation(data[..., None]).astype(dtype, copy=False).reshape(original.shape)[()]
    values = operation(np.moveaxis(data, axis, -1))
    result = np.expand_dims(values, axis).astype(dtype, copy=False)
    return _reduction_result(result, original, axis)


def _average(values, omit):
    with catch_warnings(), np.errstate(invalid="ignore"):
        simplefilter("ignore", RuntimeWarning)
        return (np.nanmean if omit else np.mean)(values, axis=-1)


def geomean(x, dim=None, missing="includenan"):
    """Compute geometric means of nonnegative data with optional NaN omission.

    Example: geomean([1, 4, 16])
    """
    dim, omit = _missing_option(dim, missing)
    if np.any(_numeric_array(x, "Data") < 0):
        raise ValueError("Geometric mean requires nonnegative data")

    def reduce(values):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.exp(_average(np.log(values), omit))

    return _summary(x, dim, reduce)


def harmmean(x, dim=None, missing="includenan"):
    """Compute harmonic means of real data with optional NaN omission.

    Example: harmmean([1, 2, 4])
    """
    dim, omit = _missing_option(dim, missing)

    def reduce(values):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return 1 / _average(1 / values, omit)

    return _summary(x, dim, reduce)


def trimmean(x, percent, flag="round", dim=None):
    """Compute trimmed means, omitting NaNs along a selected dimension or 'all'.

    Percent is the total removed across both tails. Use 'round', 'floor' or
    'weighted' to handle fractional numbers of excluded observations.

    Example: trimmean([0, 2, 3, 99], 50)
    """
    fraction = _numeric_array(percent, "Percent")
    if fraction.ndim != 0 or not 0 <= fraction <= 100:
        raise ValueError("Percent must be between 0 and 100")
    if not isinstance(flag, str) or flag not in ("round", "floor", "weighted"):
        if dim is not None:
            raise ValueError("Flag must be 'round', 'floor', or 'weighted'")
        dim, flag = flag, "round"

    def reduce(values):
        ordered = np.sort(values, axis=-1)
        count = np.sum(~np.isnan(ordered), axis=-1, keepdims=True)
        cut = count * (float(fraction) / 200)
        if flag == "round":
            cut = np.floor(cut + 0.5)
        elif flag == "floor":
            cut = np.floor(cut)
        ranks = np.arange(values.shape[-1])
        weights = np.maximum(0, np.minimum(ranks + 1, count - cut) - np.maximum(ranks, cut))
        kept = np.where(weights > 0, ordered, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (kept * weights).sum(axis=-1) / weights.sum(axis=-1)

    return _summary(x, dim, reduce)


def moment(x, order, dim=None):
    """Compute population-normalized central moments for nonnegative integer orders.

    Uses real or complex arrays, with a 1-based dimension or 'all'.

    Example: moment([1, 2, 3], 2)
    """
    order = _integer(order, 0, "Order")

    def reduce(values):
        with np.errstate(invalid="ignore", over="ignore"):
            centered = values - _average(values, False)[..., None]
            return _average(centered**order, False)

    return _summary(x, dim, reduce, complex_ok=True)


def _shape_moment(x, flag, dim, kurt):
    bias = _integer(flag, 0, "Flag")
    if bias > 1:
        raise ValueError("Flag must be 0 or 1")

    def reduce(values):
        with np.errstate(invalid="ignore"):
            centered = values - _average(values, True)[..., None]
        # Scaling cancels from these ratios and avoids large fourth powers.
        scale = np.max(np.where(np.isnan(centered), 0, abs(centered)), axis=-1, initial=0)
        n = np.sum(~np.isnan(values), axis=-1).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = centered / scale[..., None]
            second = _average(scaled**2, True)
            if kurt:
                ratio = _average(scaled**4, True) / second**2
                corrected = 3 + (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * ratio - 3 * (n - 1))
                return ratio if bias else np.where(n > 3, corrected, np.nan)
            ratio = _average(scaled**3, True) / second**1.5
            return ratio if bias else np.where(n > 2, np.sqrt(n * (n - 1)) / (n - 2) * ratio, np.nan)

    return _summary(x, dim, reduce)


def skewness(x, flag=1, dim=None):
    """Compute sample skewness, omitting NaNs. Flag 0 corrects sample bias.

    Example: skewness([0, 0, 0, 2], 0)
    """
    return _shape_moment(x, flag, dim, False)


def kurtosis(x, flag=1, dim=None):
    """Compute Pearson kurtosis, omitting NaNs. Flag 0 corrects sample bias.

    Example: kurtosis([0, 0, 0, 2], 0)
    """
    return _shape_moment(x, flag, dim, True)


def _correlation_options(kind, rows, partial=False):
    methods = ("pearson", "spearman") if partial else ("pearson", "spearman", "kendall")
    if not isinstance(kind, str) or kind.lower() not in methods:
        raise ValueError(f"Type must be one of {', '.join(methods)}")
    if not isinstance(rows, str) or rows not in ("all", "complete", "pairwise"):
        raise ValueError("Rows must be 'all', 'complete', or 'pairwise'")
    return kind.lower()


def _correlation_inputs(x, y, rows):
    x = _observations(x, column_vector=True)
    same = y is None
    y = x if same else _observations(y, "Y", column_vector=True)
    if x.shape[0] != y.shape[0]:
        raise ValueError("X and Y must have the same number of rows")
    if rows == "complete":
        keep = ~(np.isnan(x).any(axis=1) | np.isnan(y).any(axis=1))
        x, y = x[keep], y[keep]
    return x, y, same


def _correlation_matrices(x, y, same, evaluate):
    rho = np.empty((x.shape[1], y.shape[1]))
    pvalue = np.empty_like(rho)
    for i, a in enumerate(x.T):
        for j in range(i if same else 0, y.shape[1]):
            rho[i, j], pvalue[i, j] = evaluate(i, j, a, y[:, j])
            if same:
                rho[j, i], pvalue[j, i] = rho[i, j], pvalue[i, j]
    return rho, pvalue


def corr(x, y=None, *, type="pearson", rows="all", nargout=1):
    """Correlate columns with Pearson, Spearman or Kendall coefficients.

    Use complete or pairwise rows to omit NaNs. With two outputs, returns
    two-sided p-values from SciPy, including asymptotic rank-test p-values.

    Example: rho, p = corr([1, 3, 2, 4], [4, 3, 2, 1], nargout=2)
    """
    from scipy import stats

    kind = _correlation_options(type, rows)
    left, right, same = _correlation_inputs(x, y, rows)
    evaluate = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[kind]

    def pair(i, j, a, b):
        if rows == "pairwise":
            keep = ~(np.isnan(a) | np.isnan(b))
            a, b = a[keep], b[keep]
        if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
            return np.nan, np.nan
        result = evaluate(a, b)
        return result.statistic, result.pvalue

    return _outputs(nargout, *_correlation_matrices(left, right, same, pair))


def partialcorr(x, y=None, z=None, *, type="pearson", rows="all", nargout=1):
    """Correlate column residuals after controlling for other variables.

    With two positional matrices, the second is the shared control matrix.
    With only X supplied, all remaining columns act as controls. Supports
    Pearson and rank-based Spearman partial correlation and two-sided tests.

    Example: partialcorr([[1, 0], [2, 1], [4, 1], [5, 3], [8, 2]])
    """
    from scipy.special import stdtr
    from scipy.stats import rankdata

    kind = _correlation_options(type, rows, partial=True)
    if z is None:
        y, z = None, y
    left, right, same = _correlation_inputs(x, y, "all")
    controls = None if z is None else _observations(z, "Z", column_vector=True)
    if controls is not None and left.shape[0] != controls.shape[0]:
        raise ValueError("X and Z must have the same number of rows")
    if rows == "complete":
        keep = ~(np.isnan(left).any(axis=1) | np.isnan(right).any(axis=1))
        if controls is not None:
            keep &= ~np.isnan(controls).any(axis=1)
            controls = controls[keep]
        left, right = left[keep], right[keep]

    def pair(i, j, a, b):
        covariates = controls if controls is not None else np.delete(left, [i, j], axis=1)
        sample = np.column_stack((a, b, covariates))
        missing = np.isnan(sample).any(axis=1)
        if rows == "pairwise":
            sample = sample[~missing]
        elif missing.any():
            return np.nan, np.nan
        if len(sample) < 2:
            return np.nan, np.nan
        if kind == "spearman":
            sample = rankdata(sample, axis=0)
        sample -= sample.mean(axis=0)
        responses = sample[:, :2]
        predictors = sample[:, 2:]
        coefficients, _, rank, _ = np.linalg.lstsq(predictors, responses, rcond=None)
        residuals = responses - predictors @ coefficients
        norms = np.linalg.norm(residuals, axis=0)
        if np.any(norms <= np.finfo(float).eps * len(sample) * np.linalg.norm(responses, axis=0)):
            return np.nan, np.nan
        directions = residuals / norms
        r = np.clip(directions[:, 0] @ directions[:, 1], -1, 1)
        df = len(sample) - rank - 2
        if df < 1:
            return r, np.nan
        p = 0.0 if abs(r) == 1 else 2 * stdtr(df, -abs(r) * np.sqrt(df / (1 - r**2)))
        return r, p

    return _outputs(nargout, *_correlation_matrices(left, right, same, pair))


def _symmetric_matrix(a, label):
    matrix = np.atleast_2d(_numeric_array(a, label)).astype(float, copy=False)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0)):
        raise ValueError(f"{label} must be a finite real symmetric square matrix")
    return matrix


def corrcov(c, *, nargout=1):
    """Convert a covariance matrix to correlation and optional standard deviations.

    Example: R, sigma = corrcov([[4, 3], [3, 9]], nargout=2)
    """
    matrix = _symmetric_matrix(c, "Covariance")
    variances = np.diag(matrix)
    if np.any(variances < 0):
        raise ValueError("Covariance diagonal must be nonnegative")
    sigma = np.sqrt(variances)
    scale = np.outer(sigma, sigma)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        result = np.divide(matrix, scale, out=np.full_like(matrix, np.nan), where=scale != 0)
    return _outputs(nargout, result, sigma[:, None])


def cholcov(x, allow_possemidef=True, *, nargout=1):
    """Factor covariance as T.T @ T; report invalidity with a second output.

    Positive definite covariance gives an upper triangular factor. A positive
    semidefinite factor uses the retained eigenvalues when allowed.

    Example: T, status = cholcov([[1, 1], [1, 1]], nargout=2)
    """
    matrix = _symmetric_matrix(x, "Covariance")
    if np.ndim(allow_possemidef) or allow_possemidef not in (False, True):
        raise ValueError("AllowPosSemiDef must be true or false")
    try:
        factor = np.linalg.cholesky(matrix).T
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(matrix)
        tolerance = len(matrix) * np.finfo(float).eps * max(abs(values), default=0)
        negative = int(np.count_nonzero(values < -tolerance))
        if negative or not allow_possemidef:
            return _outputs(nargout, np.empty((0, 0)), max(1, negative))
        positive = values > tolerance
        factor = np.sqrt(values[positive])[:, None] * vectors[:, positive].T
    return _outputs(nargout, factor, 0)


def nearcorr(a, *, tolerance=1e-6, max_iterations=200):
    """Find the nearest unweighted correlation matrix by alternating projections.

    Example: nearcorr([[1, 1.2], [1.2, 1]])
    """
    matrix = _symmetric_matrix(a, "A")
    tolerance = _numeric_array(tolerance, "Tolerance")
    if tolerance.ndim != 0 or not 0 < tolerance < np.inf:
        raise ValueError("Tolerance must be a finite positive scalar")
    iterations = _integer(max_iterations, 1, "MaxIterations")
    current = matrix.copy()
    correction = np.zeros_like(current)
    for _ in range(iterations):
        shifted = current - correction
        values, vectors = np.linalg.eigh(shifted)
        projected = (vectors * np.maximum(values, 0)) @ vectors.T
        correction = projected - shifted
        updated = projected.copy()
        np.fill_diagonal(updated, 1)
        error = max(np.linalg.norm(updated - current), np.linalg.norm(updated - projected))
        if error <= tolerance * max(1, np.linalg.norm(updated)):
            scale = np.sqrt(np.diag(projected))
            result = projected / np.outer(scale, scale)
            np.fill_diagonal(result, 1)
            return result
        current = updated
    raise RuntimeError("Nearest correlation matrix failed to converge")
