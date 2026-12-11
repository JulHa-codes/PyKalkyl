"""Multivariate embeddings, Procrustes alignment and regularized regression."""

import numpy as np

from .catalog import _integer
from .statistical_clusters_extra import _precomputed_distances
from .statistical_descriptive import _symmetric_matrix
from .statistical_learning import _observations, _outputs, _sample_vector
from .statistics import _numeric_array


def _orient_columns(columns):
    maximum = np.argmax(np.abs(columns), axis=0)
    return columns * np.where(columns[maximum, np.arange(columns.shape[1])] < 0, -1, 1)


def cmdscale(D, p=None, *, nargout=1):
    """Recover classical MDS coordinates from pairwise distances or similarities.

    Accept condensed distances, a square distance matrix or a symmetric
    unit-diagonal similarity matrix. nargout=2 includes eigenvalues.

    Example: cmdscale([1, 2, 1], nargout=2)
    """
    matrix = _numeric_array(D, "Distances")
    if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]:
        diagonal = np.diag(matrix)
        if np.all(diagonal == 1) and np.allclose(matrix, matrix.T) and np.all(matrix <= 1):
            matrix = np.sqrt(1 - matrix)
        elif np.all(diagonal == 0) and np.array_equal(matrix, np.triu(matrix)):
            matrix = matrix + matrix.T
    matrix = _precomputed_distances(matrix)
    count = len(matrix)
    limit = count if p is None else _integer(p, 1, "Embedding dimension")
    if limit > count:
        raise ValueError("Embedding dimension must not exceed the number of observations")
    scale = float(matrix.max())
    distances = (matrix / scale)**2 if scale else matrix
    averages = distances.mean(axis=0)
    gram = -.5 * (distances - averages[:, None] - averages + averages.mean())
    eigenvalues, vectors = np.linalg.eigh(gram)
    eigenvalues, vectors = eigenvalues[::-1][:limit], vectors[:, ::-1][:, :limit]
    threshold = np.max(np.abs(eigenvalues)) * count * np.finfo(float).eps
    positive = eigenvalues > threshold
    result = _orient_columns(vectors[:, positive]) * (scale * np.sqrt(eigenvalues[positive]))
    return _outputs(nargout, result, (eigenvalues * scale**2)[:, None])


def pcacov(V, *, nargout=1):
    """Return principal component loadings directly from a covariance matrix.

    Optional outputs give variances and their percentages, in descending order.

    Example: pcacov([[4, 1], [1, 2]], nargout=3)
    """
    covariance = _symmetric_matrix(V, "Covariance")
    if not covariance.size:
        raise ValueError("Supply a nonempty covariance matrix")
    values, vectors = np.linalg.eigh(covariance)
    if values[0] < -1e-12 * max(0, values[-1]):
        raise ValueError("Covariance must be positive semidefinite")
    variances = np.maximum(values[::-1, None], 0)
    with np.errstate(invalid="ignore"):
        explained = 100 * variances / variances.sum()
    return _outputs(nargout, _orient_columns(vectors[:, ::-1]), variances, explained)


def procrustes(X, Y, *, Scaling=True, Reflection="best", nargout=1):
    """Align corresponding landmarks through rotation, translation and scaling.

    The rows correspond to points. The comparison may have fewer columns
    than the target. Optional results give landmarks and transformation.

    Example: procrustes([[0, 0], [1, 0], [0, 1]], [[1, 1], [1, 3], [-1, 1]], nargout=3)
    """
    target = _observations(X, "Target", column_vector=True)
    original = _observations(Y, "Comparison", column_vector=True)
    rows, dimensions = target.shape
    width = original.shape[1]
    if (rows != len(original) or rows < 2 or width > dimensions
            or not np.isfinite(target).all() or not np.isfinite(original).all()):
        raise ValueError("Supply complete paired landmark rows and no more comparison columns than target columns")
    if not isinstance(Scaling, (bool, np.bool_)) or (Reflection != "best" and not isinstance(Reflection, (bool, np.bool_))):
        raise ValueError("Scaling must be boolean and Reflection must be best or boolean")
    comparison = np.pad(original, ((0, 0), (0, dimensions - width)))
    center_x, center_y = target.mean(axis=0), comparison.mean(axis=0)
    a, b = target - center_x, comparison - center_y
    norm_x, norm_y = np.linalg.norm(a), np.linalg.norm(b)
    if norm_x == 0 or norm_y == 0:
        raise ValueError("Each set of landmarks must have nonzero dispersion")
    u, singular, v = np.linalg.svd((b / norm_y).T @ (a / norm_x))
    if Reflection != "best" and (np.linalg.det(u @ v) < 0) != Reflection:
        u[:, -1] *= -1
        singular[-1] *= -1
    rotation = u @ v
    scale = max(0., singular.sum()) * norm_x / norm_y if Scaling else 1.
    shift = center_x - scale * (center_y @ rotation)
    aligned = scale * (comparison @ rotation) + shift
    distance = np.sum(((target - aligned) / norm_x)**2)
    transform = {"T": rotation[:width, :], "b": scale, "c": np.broadcast_to(shift, (rows, dimensions))}
    return _outputs(nargout, distance, aligned, transform)


def _independent_basis(matrix):
    from scipy.linalg import qr

    basis, upper, order = qr(matrix, mode="economic", pivoting=True)
    diagonals = np.abs(upper.diagonal())
    rank = np.count_nonzero(diagonals > diagonals.max() * max(matrix.shape) * np.finfo(float).eps)
    return basis[:, :rank], upper[:rank, :rank], order[:rank]


def _canonical_stats(correlations, left_rank, right_rank, rows):
    from scipy import stats

    log_lambda = np.log(np.maximum(1 - correlations**2, 0), where=correlations < 1,
                        out=np.full(len(correlations), -np.inf))
    log_lambda = np.cumsum(log_lambda[::-1])[::-1]
    indexes = np.arange(len(correlations))
    p, q = left_rank - indexes, right_rank - indexes
    df1 = p * q
    denominator = p**2 + q**2 - 5
    power = np.sqrt(np.divide(p**2 * q**2 - 4, denominator,
                              out=np.ones(len(p)), where=denominator > 0))
    power = np.where(power > 0, power, 1)
    center = rows - 1 - (left_rank + right_rank + 1) / 2
    df2 = center * power + 1 - df1 / 2
    f = np.where(df2 > 0, np.expm1(-log_lambda / power) * df2 / df1, np.nan)
    chi = -log_lambda * center
    p_chi = stats.chi2.sf(chi, df1)
    values = {"Wilks": np.exp(log_lambda), "df1": df1, "df2": df2, "F": f,
              "pF": stats.f.sf(f, df1, df2), "chisq": chi, "pChisq": p_chi,
              "dfe": df1, "p": p_chi}
    return {name: array[None, :] for name, array in values.items()}


def canoncorr(X, Y, *, nargout=2):
    """Return canonical coefficients for two sets of paired observations.

    Optional outputs give correlations, scores and Wilks, Bartlett and Rao
    diagnostics. Remove rows with missing values in either variable set.

    Example: canoncorr([[1, 0], [2, 2], [3, 1], [4, 6], [5, 3]], [3, 1, 2, 6, 4], nargout=5)
    """
    left, right = (_observations(data, column_vector=True) for data in (X, Y))
    if len(left) != len(right):
        raise ValueError("Both matrices must have the same observation rows")
    keep = ~np.isnan(left).any(axis=1) & ~np.isnan(right).any(axis=1)
    a, b = left[keep], right[keep]
    rows = len(a)
    if rows < 2:
        raise ValueError("Supply at least two complete observation pairs")
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    qa, ra, ia = _independent_basis(a)
    qb, rb, ib = _independent_basis(b)
    if not len(ia) or not len(ib):
        raise ValueError("Both variable sets must vary")
    u, correlations, v = np.linalg.svd(qa.T @ qb, full_matrices=False)
    correlations = np.clip(correlations, 0, 1)
    coeff_a = np.zeros((a.shape[1], len(correlations)))
    coeff_b = np.zeros((b.shape[1], len(correlations)))
    coeff_a[ia] = np.linalg.solve(ra, u) * np.sqrt(rows - 1)
    coeff_b[ib] = np.linalg.solve(rb, v.T) * np.sqrt(rows - 1)
    tests = _canonical_stats(correlations, len(ia), len(ib), rows) if nargout == 6 else None
    return _outputs(nargout, coeff_a, coeff_b, correlations[None, :], a @ coeff_a, b @ coeff_b, tests)


def ridge(y, X, k, scaled=1):
    """Compute standardized ridge regressions for scalar or vector penalties.

    Return one coefficient column per k. Set scaled=0 for coefficients
    on the original data scale with an intercept in the first row.

    Example: ridge([1, 1, 3, 5], [[0, 4], [1, 2], [2, 0], [4, 2]], [0, 1, 3], 0)
    """
    design = _observations(X, "Predictors", column_vector=True)
    target = _sample_vector(y, "Response").astype(float).ravel()
    penalties = _sample_vector(k, "Penalties").astype(float).ravel()
    if len(design) != len(target) or np.isinf(target).any() or not len(penalties):
        raise ValueError("Supply one response per predictor row and at least one penalty")
    if not np.all(np.isfinite(penalties) & (penalties >= 0)) or scaled not in (0, 1):
        raise ValueError("Penalties must be finite and nonnegative, and scaled must be 0 or 1")
    keep = ~np.isnan(design).any(axis=1) & ~np.isnan(target)
    design, target = design[keep], target[keep]
    if len(design) < 2:
        raise ValueError("At least two complete rows are required")
    center = design.mean(axis=0)
    scale = design.std(axis=0, ddof=1)
    scale[scale == 0] = 1
    u, s, v = np.linalg.svd((design - center) / scale, full_matrices=False)
    threshold = s.max() * max(design.shape) * np.finfo(float).eps
    nonzero = s > threshold
    denominator = s[:, None]**2 + penalties
    weights = np.divide(s[:, None], denominator, where=nonzero[:, None], out=np.zeros_like(denominator))
    coefficients = v.T @ ((u.T @ (target - target.mean()))[:, None] * weights)
    if scaled:
        return coefficients
    coefficients /= scale[:, None]
    const = target.mean() - center @ coefficients
    return np.vstack((const, coefficients))
