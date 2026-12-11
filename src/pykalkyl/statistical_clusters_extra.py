"""Density clusters and diagnostics for agglomerative trees."""

from collections import deque

import numpy as np

from .catalog import _integer
from .statistical_clustering import _distances, _metric_name, _scipy_tree, cluster, linkage
from .statistical_learning import _observations, _outputs, pdist, squareform
from .statistics import _numeric_array


def cophenet(Z, Y, *, nargout=1):
    """Compare observed distances with first-common-cluster merge heights.

    Supply a one-based linkage tree and its condensed distance vector.
    Use nargout=2 to also return the cophenetic distances.

    Example: cophenet([[1, 2, 1], [3, 4, 3]], [1, 4, 3], nargout=2)
    """
    from scipy.cluster.hierarchy import cophenet as cophenetic

    tree = _scipy_tree(Z)
    values = _distances(Y).ravel()
    n = len(tree) + 1
    if values.size != n * (n - 1) // 2:
        raise ValueError("The distance vector length must match the number of observations")
    if not len(tree):
        return _outputs(nargout, np.nan, np.empty((1, 0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        similarity, distances = cophenetic(tree, values)
    return _outputs(nargout, similarity, distances[None, :])


def inconsistent(Z, d=2):
    """Compute depth-limited mean, deviation, count and inconsistency of merges.

    Example: inconsistent([[1, 2, 1], [3, 4, 3]], 2)
    """
    from scipy.cluster.hierarchy import inconsistent as coefficients

    tree = _scipy_tree(Z)
    depth = _integer(d, 1, "Depth")
    return coefficients(tree, d=depth) if len(tree) else np.empty((0, 4))


def clusterdata(X, *, Cutoff=None, MaxClust=None, Criterion=None,
                Distance="euclidean", Linkage="single", Depth=2, P=None):
    """Build and cut a hierarchical cluster tree from observation rows.

    Pass Cutoff or MaxClust, and choose the linkage and distance as
    with linkage and cluster.

    Example: clusterdata([[0], [1], [8], [10]], MaxClust=2)
    """
    data = _observations(X, column_vector=True)
    if not len(data) or not np.isfinite(data).all():
        raise ValueError("Supply a nonempty finite observation matrix")
    tree = linkage(data, Linkage, Distance, P)
    return cluster(tree, Cutoff, maxclust=MaxClust, criterion=Criterion, depth=Depth)


def _precomputed_distances(x):
    matrix = _numeric_array(x, "Pairwise distances")
    if matrix.ndim == 1 or (matrix.ndim == 2 and matrix.shape[0] == 1 and matrix.size != 1):
        matrix = squareform(_distances(matrix), "tomatrix")
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size
            or not np.isfinite(matrix).all() or np.any(matrix < 0)
            or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=0) or np.any(np.diag(matrix) != 0)):
        raise ValueError("Supply a symmetric nonnegative distance matrix with zero diagonal")
    return matrix


def _neighborhoods(X, epsilon, metric, exponent):
    from scipy.spatial import cKDTree

    if metric == "precomputed":
        mask = _precomputed_distances(X) <= epsilon
    else:
        data = _observations(X, column_vector=True)
        if not len(data) or not np.isfinite(data).all():
            raise ValueError("Supply finite samples in a nonempty observation matrix")
        powers = {"cityblock": 1, "euclidean": 2, "squaredeuclidean": 2, "chebychev": np.inf}
        if metric == "minkowski" or metric in powers:
            power = powers.get(metric, exponent)
            if not power >= 1:
                raise ValueError("The Minkowski exponent must be at least one")
            radius = np.sqrt(epsilon) if metric == "squaredeuclidean" else epsilon
            tree = cKDTree(data)
            return tree.query_ball_point(data, radius, p=power, return_length=True), (
                lambda index: tree.query_ball_point(data[index], radius, p=power))
        mask = _precomputed_distances(pdist(data, metric)) <= epsilon
    return mask.sum(axis=1), lambda index: np.flatnonzero(mask[index])


def dbscan(X, epsilon, minpts, *, Distance="euclidean", P=2, nargout=1):
    """Cluster observations using density reachability and mark noise with -1.

    Core points count themselves toward minpts. Supply observations or
    precomputed distances. The optional second result marks core points.

    Example: dbscan([0, .1, .2, 3, 3.1, 3.2, 8], .15, 2, nargout=2)
    """
    radius = float(np.asarray(epsilon).item())
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Epsilon must be positive and finite")
    minimum = _integer(minpts, 1, "Minimum neighbors")
    counts, neighbors = _neighborhoods(X, radius, _metric_name(Distance), float(np.asarray(P).item()))
    core = counts >= minimum
    labels = np.full(counts.size, -1, dtype=np.intp)
    number = 0
    for start in np.flatnonzero(core):
        if labels[start] != -1:
            continue
        number += 1
        labels[start] = number
        frontier = deque([start])
        while frontier:
            for near in neighbors(frontier.popleft()):
                if labels[near] == -1:
                    labels[near] = number
                    if core[near]:
                        frontier.append(near)
    return _outputs(nargout, labels[:, None], core[:, None])
