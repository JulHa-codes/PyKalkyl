"""Distance matrices and exhaustive nearest-neighbor search."""

import numpy as np

from .catalog import _integer
from .statistical_descriptive import _symmetric_matrix
from .statistical_learning import (_DISTANCE_METRICS, _jaccard_distance, _observations,
                                  _outputs, _sample_vector)
from .statistics import _numeric_array, std


def _covariance_factor(reference, covariance):
    if covariance is None:
        complete = reference[~np.isnan(reference).any(axis=1)]
        if complete.shape[0] < 2:
            raise ValueError("Covariance requires at least two complete observations")
        centered = complete - complete.mean(axis=0)
        matrix = centered.T @ centered / (len(complete) - 1)
    else:
        matrix = _symmetric_matrix(covariance, "Covariance")
        if matrix.shape != (reference.shape[1],) * 2:
            raise ValueError("Covariance dimension must match the number of variables")
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        raise ValueError("Covariance must be positive definite") from None


def _distance_data(x, y, distance, parameter):
    from scipy.linalg import solve_triangular

    reference, queries = _observations(x), _observations(y, "Y")
    if reference.shape[1] != queries.shape[1]:
        raise ValueError("X and Y must have the same number of columns")
    if not isinstance(distance, str) or distance.lower() not in _DISTANCE_METRICS:
        raise ValueError("Unsupported distance metric")
    distance = distance.lower()
    if parameter is not None and distance not in ("seuclidean", "minkowski", "mahalanobis"):
        raise ValueError("DistParameter applies to seuclidean, minkowski, and mahalanobis")
    metric = _DISTANCE_METRICS[distance]
    options = {}
    if distance == "seuclidean":
        scale = std(reference, 0, 1, "omitnan").ravel() if parameter is None else _sample_vector(parameter, "Scale")
        if scale.size != reference.shape[1] or not np.all(np.isfinite(scale) & (scale >= 0)):
            raise ValueError("Scale must contain one finite nonnegative value per variable")
        options["V"] = scale.astype(float)**2
    elif distance == "minkowski":
        exponent = _numeric_array(2 if parameter is None else parameter, "Minkowski exponent")
        if exponent.ndim != 0 or not 0 < exponent < np.inf:
            raise ValueError("Minkowski exponent must be a finite positive scalar")
        options["p"] = float(exponent)
    elif distance == "mahalanobis":
        factor = _covariance_factor(reference, parameter)
        reference = solve_triangular(factor, reference.T, lower=True, check_finite=False).T
        queries = solve_triangular(factor, queries.T, lower=True, check_finite=False).T
        metric = "euclidean"
    elif distance == "spearman":
        from scipy.stats import rankdata

        reference = rankdata(reference, axis=1)
        queries = rankdata(queries, axis=1)
    elif distance == "jaccard":
        metric = _jaccard_distance
    return reference, queries, metric, options


def _distances(reference, queries, metric, options):
    from scipy.spatial.distance import cdist

    matrix = cdist(reference, queries, metric=metric, **options)
    matrix[np.isnan(reference).any(axis=1), :] = np.nan
    matrix[:, np.isnan(queries).any(axis=1)] = np.nan
    return matrix


def _distance_blocks(reference, queries, metric, options):
    width = max(1, 1_048_576 // max(1, len(reference)))
    for start in range(0, len(queries), width):
        stop = min(start + width, len(queries))
        yield slice(start, stop), _distances(reference, queries[start:stop], metric, options)


def pdist2(x, y, distance="euclidean", dist_parameter=None, *, smallest=None, largest=None, nargout=1):
    """Compute pairwise row distances between two observation matrices.

    Use smallest or largest to rank the neighbors of each row in Y, with
    one-based row indices in X as an optional second output.

    Example: D, I = pdist2([[0, 0], [3, 4]], [[1, 0]], smallest=1, nargout=2)
    """
    if smallest is not None and largest is not None:
        raise ValueError("Specify only one of Smallest and Largest")
    data = _distance_data(x, y, distance, dist_parameter)
    requested = smallest if largest is None else largest
    if requested is None:
        if nargout != 1:
            raise ValueError("Sorted indices require Smallest or Largest")
        return _outputs(nargout, _distances(*data))
    reference, queries, _, _ = data
    count = min(len(reference), _integer(requested, 1, "Number of distances"))
    distances = np.empty((count, len(queries)))
    indices = np.empty(distances.shape, dtype=np.intp)
    for columns, block in _distance_blocks(*data):
        sort_key = block if largest is None else -block
        sorted_indices = np.argsort(sort_key, axis=0, kind="stable")[:count]
        distances[:, columns] = np.take_along_axis(block, sorted_indices, axis=0)
        indices[:, columns] = sorted_indices + 1
    return _outputs(nargout, distances, indices)


def knnsearch(x, y, *, k=1, distance="euclidean", dist_parameter=None, include_ties=False, nargout=1):
    """Find K nearest rows of X for every query row of Y.

    Returns 1-based indices and optional distances. With include_ties, each
    query yields its own vector of results. Equal distances use index order.

    Example: I, D = knnsearch([[0, 0], [3, 4]], [[1, 0]], nargout=2)
    """
    count = _integer(k, 1, "K")
    if not isinstance(include_ties, (bool, np.bool_)):
        raise ValueError("IncludeTies must be a boolean")
    if not include_ties:
        distances, indices = pdist2(x, y, distance, dist_parameter, smallest=count, nargout=2)
        if distances.shape[0] != count:
            raise ValueError("K cannot exceed the number of reference rows")
        if np.isnan(distances).any():
            indices = np.where(np.isnan(distances), np.nan, indices)
        return _outputs(nargout, indices.T, distances.T)

    data = _distance_data(x, y, distance, dist_parameter)
    if count > len(data[0]):
        raise ValueError("K cannot exceed the number of reference rows")
    indices, distances = [], []
    for _, block in _distance_blocks(*data):
        for column in block.T:
            order = np.argsort(column, kind="stable")
            cutoff = column[order[count - 1]]
            valid = order[~np.isnan(column[order]) if np.isnan(cutoff) else column[order] <= cutoff]
            indices.append(valid + 1)
            distances.append(column[valid])
    return _outputs(nargout, indices, distances)


def rangesearch(x, y, r, *, distance="euclidean", dist_parameter=None, sort_indices=True, nargout=1):
    """Find all reference rows at distance at most r from each query row.

    Returns per-query vectors of one-based row indices and optional distances.

    Example: I, D = rangesearch([[0, 0], [1, 1], [3, 4]], [[0, 1]], 1, nargout=2)
    """
    radius = _numeric_array(r, "Radius")
    if radius.ndim != 0 or not 0 <= radius < np.inf:
        raise ValueError("Radius must be a finite nonnegative scalar")
    if not isinstance(sort_indices, (bool, np.bool_)):
        raise ValueError("SortIndices must be a boolean")
    indices, distances = [], []
    for _, block in _distance_blocks(*_distance_data(x, y, distance, dist_parameter)):
        for column in block.T:
            within = np.flatnonzero(column <= radius)
            if sort_indices:
                within = within[np.argsort(column[within], kind="stable")]
            indices.append(within + 1)
            distances.append(column[within])
    return _outputs(nargout, indices, distances)


def mahal(y, x):
    """Return squared Mahalanobis distances to the mean of reference rows X.

    Uses sample covariance estimated on complete reference observations.

    Example: mahal([[1, 1], [0, 0]], [[0, 0], [0, 2], [2, 0], [2, 2]])
    """
    from scipy.linalg import solve_triangular

    reference, queries = _observations(x), _observations(y, "Y")
    if reference.shape[1] != queries.shape[1]:
        raise ValueError("X and Y must have the same number of columns")
    reference = reference[~np.isnan(reference).any(axis=1)]
    factor = _covariance_factor(reference, None)
    centered = queries - reference.mean(axis=0)
    normalized = solve_triangular(factor, centered.T, lower=True, check_finite=False)
    return np.square(normalized).sum(axis=0)[:, None]
