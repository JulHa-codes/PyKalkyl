"""Agglomerative clustering and numerical silhouette scores."""

import numpy as np

from .catalog import _integer
from .statistical_inference import _group_codes
from .statistical_learning import _observations, _sample_vector, pdist, squareform
from .statistics import _numeric_array


def _metric_name(metric):
    if not isinstance(metric, str):
        raise ValueError("Supply a named distance metric")
    name = metric.lower()
    return "squaredeuclidean" if name == "sqeuclidean" else name


def _distances(values):
    result = _sample_vector(values, "Pairwise distances").astype(float, copy=False)
    if not np.all(np.isfinite(result) & (result >= 0)):
        raise ValueError("Pairwise distances must be finite and nonnegative")
    return result


def linkage(x, method="single", metric=None, dist_parameter=None):
    """Build an agglomerative cluster tree with 1-based node IDs.

    Supply an observation matrix or condensed pairwise distances as a flat
    or row vector. Choose single, complete, average, weighted, centroid,
    median, or ward. Observation matrices accept metrics from pdist.
    The result has columns child 1, child 2, and merge distance.

    Example: tree = linkage([[0], [1], [8], [10]], "complete")
    """
    from scipy.cluster.hierarchy import linkage as scipy_linkage

    methods = ("single", "complete", "average", "weighted", "centroid", "median", "ward")
    if not isinstance(method, str) or method.lower() not in methods:
        raise ValueError("Unsupported linkage method")
    method = method.lower()
    values = _numeric_array(x, "x")
    condensed = (values.ndim < 2 or (values.ndim == 2 and values.shape[0] == 1)) and metric is None
    if condensed:
        if dist_parameter is not None:
            raise ValueError("A distance parameter requires an observation matrix")
        distances = _distances(values)
    else:
        values = _observations(values)
        metric = "euclidean" if metric is None else _metric_name(metric)
        if method in ("centroid", "median", "ward") and metric != "euclidean":
            raise ValueError(f"{method} requires Euclidean distances")
        distances = _distances(pdist(values, metric, dist_parameter))
    if not distances.size:
        return np.empty((0, 3))
    tree = scipy_linkage(distances, method=method)[:, :3]
    tree[:, :2] += 1
    return tree


def _scipy_tree(Z):
    values = _numeric_array(Z, "Tree").astype(float, copy=False)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("Supply a finite (n-1)-by-3 linkage matrix")
    n = len(values) + 1
    if np.any(values[:, 2] < 0):
        raise ValueError("Tree distances must be nonnegative")
    ids = values[:, :2] - 1
    if np.any((ids < 0) | (ids >= np.arange(n, 2 * n - 1)[:, None]) | (ids != np.floor(ids))):
        raise ValueError("Tree children must reference existing, 1-based nodes")
    ids = ids.astype(np.intp)
    if np.unique(ids).size != ids.size:
        raise ValueError("Tree nodes must be merged once")
    sizes = np.ones(2 * n - 1)
    for row, (first, second) in enumerate(ids, n):
        sizes[row] = sizes[first] + sizes[second]
    return np.column_stack((ids, values[:, 2], sizes[n:]))


def _ordered_labels(labels):
    _, first, reverse = np.unique(labels, return_index=True, return_inverse=True)
    renumber = np.empty(first.size, dtype=np.intp)
    renumber[np.argsort(first)] = np.arange(1, len(first) + 1)
    return renumber[reverse]


def cluster(Z, cutoff=None, *, maxclust=None, criterion=None, depth=2):
    """Cut a linkage tree and return 1-based cluster IDs by observation.

    Pass scalar or vector cutoff thresholds for the distance or inconsistency
    criterion. Without an explicit criterion cutoff uses inconsistency.
    Alternatively use maxclust for distance-based cuts with at most that
    many clusters. Vector options give one output column per cut.

    Example: groups = cluster(linkage([[0], [1], [8], [10]]), maxclust=2)
    """
    from scipy.cluster.hierarchy import fcluster, inconsistent

    tree = _scipy_tree(Z)
    n = len(tree) + 1
    if (cutoff is None) == (maxclust is None):
        raise ValueError("Specify exactly one of cutoff or maxclust")
    if criterion is None:
        criterion = "distance" if maxclust is not None else "inconsistent"
    if not isinstance(criterion, str) or criterion.lower() not in ("distance", "inconsistent"):
        raise ValueError("Criterion must be 'distance' or 'inconsistent'")
    criterion = criterion.lower()
    depth = _integer(depth, 1, "Depth")
    labels = []
    if maxclust is not None:
        if criterion != "distance":
            raise ValueError("The maxclust option uses the distance criterion")
        limits = _sample_vector(maxclust, "Maximum cluster counts")
        for count in limits:
            count = _integer(count, 1, "Maximum cluster count")
            solved = (np.arange(1, n + 1) if count >= n
                      else fcluster(tree, count, criterion="maxclust"))
            labels.append(_ordered_labels(solved))
    else:
        limits = _sample_vector(cutoff, "Cutoffs")
        if not np.all(np.isfinite(limits) & (limits > 0)):
            raise ValueError("Cutoffs must be finite and positive")
        coefficients = inconsistent(tree, d=depth) if criterion == "inconsistent" and len(tree) else None
        for threshold in limits:
            # scipy's threshold is inclusive. The explicit cutoff here is strict.
            below = np.nextafter(float(threshold), -np.inf)
            solved = fcluster(tree, below, criterion=criterion, depth=depth, R=coefficients) if len(tree) else [1]
            labels.append(_ordered_labels(solved))
    if not labels:
        raise ValueError("Supply at least one cutoff or maximum cluster count")
    return np.column_stack(labels)


def silhouette(X, clust, distance="sqeuclidean", dist_parameter=None):
    """Return numeric silhouette scores with singleton clusters scoring one.

    Supply observation rows and their labels, or pass condensed distances
    instead of a metric and omit X with []. Uses squared Euclidean distances
    by default. Rows with NaN data or missing labels give NaN outputs.

    Example: scores = silhouette([[0], [1], [8], [10]], [1, 1, 2, 2])
    """
    codes, _ = _group_codes(clust)
    if isinstance(distance, str):
        observations = _observations(X, column_vector=True)
        if len(observations) != codes.size:
            raise ValueError("Supply one cluster label per observation")
        keep = (codes >= 0) & ~np.isnan(observations).any(axis=1)
        if not keep.any():
            return np.full((codes.size, 1), np.nan)
        distances = pdist(observations[keep], _metric_name(distance), dist_parameter)
        pairs = squareform(_distances(distances), "tomatrix")
    else:
        if dist_parameter is not None:
            raise ValueError("A precomputed distance vector takes no additional parameter")
        distances = _sample_vector(distance, "Pairwise distances")
        if distances.size != codes.size * (codes.size - 1) // 2:
            raise ValueError("Distance vector length must match the number of observations")
        keep = codes >= 0
        pairs = squareform(distances, "tomatrix")[np.ix_(keep, keep)]
        if not np.all(np.isfinite(pairs) & (pairs >= 0)):
            raise ValueError("Pairwise distances for retained observations must be finite and nonnegative")
    result = np.full((codes.size, 1), np.nan)
    kept_codes = codes[keep]
    groups, inverse, counts = np.unique(kept_codes, return_inverse=True, return_counts=True)
    if not groups.size:
        return result
    within = np.zeros(kept_codes.size)
    nearest = np.full(kept_codes.size, np.inf)
    for group, count in enumerate(counts):
        mask = inverse == group
        total = pairs[:, mask].sum(axis=1)
        within[mask] = total[mask] / max(1, count - 1)
        nearest[~mask] = np.minimum(nearest[~mask], total[~mask] / count)
    scale = np.maximum(within, nearest)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = (nearest - within) / scale
    scores[scale == 0] = 0
    scores[counts[inverse] == 1] = 1
    result[keep, 0] = scores
    return result
