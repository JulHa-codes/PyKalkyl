"""M32 feature-ranking commands: chi-square scores and Laplacian scores."""

import math

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist

from .statistical_learning import _outputs


def _num(value, label):
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise TypeError(f"{label} must be real numeric")
    return array.astype(float)


def _discretize(col, bins, categorical):
    ok = ~np.isnan(col)
    codes = np.full(col.size, -1)
    if categorical:
        _, inverse = np.unique(col[ok], return_inverse=True)
        codes[ok] = inverse
    elif np.unique(col[ok]).size <= bins:
        _, inverse = np.unique(col[ok], return_inverse=True)
        codes[ok] = inverse
    else:
        edges = np.unique(np.quantile(col[ok], np.linspace(0, 1, bins + 1)[1:-1]))
        codes[ok] = np.searchsorted(edges, col[ok], side="right")
    return codes


def fscchi2(X, Y, NumBins=10, CategoricalPredictors=None, nargout=1):
    """Rank predictors with chi-square independence tests against a class response.

    idx = fscchi2(X, y); [idx, scores] = fscchi2(X, y, NumBins=5, CategoricalPredictors=[2], nargout=2).
    Continuous predictors are cut into NumBins equal-frequency bins (columns with at most NumBins distinct values keep their values as categories); CategoricalPredictors lists 1-based columns used as is. Scores are -log(p) computed from the log survival function, so tiny p-values give large finite scores instead of Inf. Rows with a missing response or predictor value are ignored per predictor. idx is 1-based, best predictor first, ties keep column order.

    Example: fscchi2([[1, 5], [2, 4], [3, 6], [4, 5], [5, 7], [6, 4], [7, 6], [8, 5]], [0, 0, 0, 0, 1, 1, 1, 1], NumBins=2)
    """
    X = _num(X, "X")
    if X.ndim != 2:
        raise ValueError("X must be a matrix")
    y = np.asarray(Y).ravel()
    if y.size != X.shape[0]:
        raise ValueError("Y must have one entry per row of X")
    bins = int(NumBins)
    if bins < 2:
        raise ValueError("NumBins must be at least 2")
    cats = set() if CategoricalPredictors is None else {int(c) - 1 for c in np.asarray(CategoricalPredictors).ravel()}
    if y.dtype.kind == "f":
        yok = ~np.isnan(y)
    else:
        yok = np.ones(y.size, dtype=bool)
    scores = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        codes = _discretize(X[:, j], bins, j in cats)
        use = yok & (codes >= 0)
        if use.sum() < 2:
            scores[j] = 0.0
            continue
        _, yi = np.unique(y[use], return_inverse=True)
        _, xi = np.unique(codes[use], return_inverse=True)
        table = np.zeros((xi.max() + 1, yi.max() + 1))
        np.add.at(table, (xi, yi), 1)
        if table.shape[0] < 2 or table.shape[1] < 2:
            scores[j] = 0.0
            continue
        expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
        chi = float(((table - expected) ** 2 / expected).sum())
        dof = (table.shape[0] - 1) * (table.shape[1] - 1)
        scores[j] = float(-stats.chi2.logsf(chi, dof))
    order = np.argsort(-scores, kind="stable")
    return _outputs(nargout, (order + 1).reshape(1, -1).astype(float), scores.reshape(1, -1))


def _mutual_info(a, b):
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    joint = table / table.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())


def fscmrmr(X, Y, NumBins=10, CategoricalPredictors=None, nargout=1):
    """Rank predictors by minimum-redundancy maximum-relevance (mutual information quotient).

    idx = fscmrmr(X, y); [idx, scores] = fscmrmr(X, y, NumBins=5, nargout=2).
    Mutual information is a plug-in estimate on NumBins equal-frequency bins (not the adaptive partitioning of the reference), so rankings can differ on small samples. Greedy order: most relevant first, then the largest relevance / mean redundancy quotient (zero redundancy wins by relevance); zero-relevance predictors come last in column order. scores are in column order and hold the quotient at the step of selection (relevance when redundancy is zero). Rows with missing values are dropped.

    Example: fscmrmr([[1, 5, 1], [2, 4, 2], [3, 6, 3], [4, 5, 4], [5, 7, 1], [6, 4, 2], [7, 6, 3], [8, 5, 4]], [0, 0, 0, 0, 1, 1, 1, 1], NumBins=2)
    """
    X = _num(X, "X")
    if X.ndim != 2:
        raise ValueError("X must be a matrix")
    y = np.asarray(Y).ravel()
    if y.size != X.shape[0]:
        raise ValueError("Y must have one entry per row of X")
    bins = int(NumBins)
    if bins < 2:
        raise ValueError("NumBins must be at least 2")
    ok = ~np.isnan(X).any(axis=1)
    if y.dtype.kind == "f":
        ok &= ~np.isnan(y)
    X, y = X[ok], y[ok]
    if X.shape[0] < 2:
        raise ValueError("Too few complete rows")
    cats = set() if CategoricalPredictors is None else {int(c) - 1 for c in np.asarray(CategoricalPredictors).ravel()}
    codes = [_discretize(X[:, j], bins, j in cats) for j in range(X.shape[1])]
    _, yc = np.unique(y, return_inverse=True)
    p = X.shape[1]
    rel = np.array([_mutual_info(c, yc) for c in codes])
    red = np.zeros((p, p))
    for i in range(p):
        for j in range(i + 1, p):
            red[i, j] = red[j, i] = _mutual_info(codes[i], codes[j])
    positive = [j for j in range(p) if rel[j] > 1e-12]
    chosen, scores = [], np.zeros(p)
    if positive:
        first = max(positive, key=lambda j: (rel[j], -j))
        chosen.append(first)
        scores[first] = rel[first]
        while len(chosen) < len(positive):
            best, best_key = None, None
            for j in positive:
                if j in chosen:
                    continue
                r = red[j, chosen].mean()
                key = (1, rel[j]) if r <= 1e-12 else (0, rel[j] / r)
                if best_key is None or key > best_key:
                    best, best_key = j, key
            chosen.append(best)
            scores[best] = best_key[1]
    chosen += [j for j in range(p) if j not in chosen]
    return _outputs(nargout, (np.array(chosen) + 1).reshape(1, -1).astype(float), scores.reshape(1, -1))


def fsulaplacian(X, NumNeighbors=None, KernelScale=1.0, Distance="euclidean", nargout=1):
    """Rank features without labels by their Laplacian score on a nearest-neighbour graph.

    idx = fsulaplacian(X); [idx, scores] = fsulaplacian(X, NumNeighbors=5, KernelScale=2, nargout=2).
    The graph joins each row to its NumNeighbors nearest rows (symmetrized), with weights exp(-d^2 / (2*KernelScale^2)). A feature scores f'Sf / f'Df after removing its degree-weighted mean, so larger means more locality-preserving; scores follow column order, idx is 1-based and sorted descending. Distances: euclidean, cityblock, chebychev, cosine, correlation.

    Example: fsulaplacian([[1, 0.2, 5], [2, 0.8, 1], [3, 0.1, 4], [4, 0.9, 2], [5, 0.3, 3], [6, 0.7, 6]], NumNeighbors=2)
    """
    X = _num(X, "X")
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError("X must be a matrix with at least three rows")
    if np.isnan(X).any():
        raise ValueError("X must not contain missing values")
    n = X.shape[0]
    k = max(1, int(round(math.log(n)))) if NumNeighbors is None else int(NumNeighbors)
    if not 1 <= k < n:
        raise ValueError("NumNeighbors must be between 1 and rows-1")
    scale = float(KernelScale)
    if scale <= 0:
        raise ValueError("KernelScale must be positive")
    metric = {"euclidean": "euclidean", "cityblock": "cityblock", "chebychev": "chebyshev",
              "cosine": "cosine", "correlation": "correlation"}.get(str(Distance).lower())
    if metric is None:
        raise ValueError("Unsupported Distance")
    D = cdist(X, X, metric)
    np.fill_diagonal(D, np.inf)
    nearest = np.argsort(D, axis=1, kind="stable")[:, :k]
    adj = np.zeros((n, n), dtype=bool)
    adj[np.repeat(np.arange(n), k), nearest.ravel()] = True
    adj = adj | adj.T
    np.fill_diagonal(D, 0.0)
    S = np.where(adj, np.exp(-(D**2) / (2 * scale**2)), 0.0)
    deg = S.sum(axis=1)
    scores = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        f = X[:, j]
        f = f - (f @ deg) / deg.sum()
        denom = float(f @ (deg * f))
        scores[j] = float(f @ S @ f) / denom if denom > 0 else 0.0
    order = np.argsort(-scores, kind="stable")
    return _outputs(nargout, (order + 1).reshape(1, -1).astype(float), scores.reshape(1, -1))


def numeric_stats_m32_select_groups():
    return {"Feature ranking": (fscchi2, fscmrmr, fsulaplacian)}
