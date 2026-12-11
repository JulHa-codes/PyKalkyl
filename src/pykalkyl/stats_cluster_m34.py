"""M34 clustering evaluation, mixture models, anomaly scores, two-sample and classifier comparison tests."""

import math

import numpy as np
from scipy import special, stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import cdist, pdist, squareform

from .stats_util_m34 import alpha_value, jsonable, mat, num, rng_for, scalar, vec


# ------------------------------------------------------------------ k-means and linkage helpers

def _kmeans_plus(X, k, rng):
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(cdist(X, np.array(centers), "sqeuclidean"), axis=1)
        total = d2.sum()
        probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centers.append(X[rng.choice(n, p=probs)])
    return np.array(centers)


def _lloyd(X, k, rng, replicates=5, iterations=100):
    best, best_cost = None, np.inf
    for _ in range(replicates):
        centers = _kmeans_plus(X, k, rng)
        labels = None
        for _ in range(iterations):
            new = np.argmin(cdist(X, centers, "sqeuclidean"), axis=1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            for j in range(k):
                members = X[labels == j]
                centers[j] = members.mean(axis=0) if members.size else X[rng.integers(X.shape[0])]
        cost = float(np.sum((X - centers[labels]) ** 2))
        if cost < best_cost:
            best, best_cost = labels.copy(), cost
    return best


def _relabel(labels):
    _, inverse = np.unique(labels, return_inverse=True)
    return inverse


def _within(X, labels):
    total = 0.0
    for c in np.unique(labels):
        members = X[labels == c]
        total += float(np.sum((members - members.mean(axis=0)) ** 2))
    return total


def _criterion_value(X, labels, name):
    n = X.shape[0]
    labels = _relabel(labels)
    k = int(labels.max()) + 1
    if k < 2:
        return float("nan")
    centers = np.array([X[labels == j].mean(axis=0) for j in range(k)])
    if name == "calinskiharabasz":
        overall = X.mean(axis=0)
        sizes = np.bincount(labels)
        between = float(np.sum(sizes * np.sum((centers - overall) ** 2, axis=1)))
        within = _within(X, labels)
        if within == 0:
            return float("inf")
        return (between / (k - 1)) / (within / (n - k))
    if name == "daviesbouldin":
        spread = np.array([np.mean(np.linalg.norm(X[labels == j] - centers[j], axis=1)) for j in range(k)])
        sep = cdist(centers, centers)
        ratios = (spread[:, None] + spread[None, :]) / np.where(sep > 0, sep, np.nan)
        np.fill_diagonal(ratios, -np.inf)
        return float(np.mean(np.nanmax(ratios, axis=1)))
    if name == "silhouette":
        D = cdist(X, X)
        scores = np.zeros(n)
        for i in range(n):
            own = labels == labels[i]
            if own.sum() > 1:
                a = D[i, own].sum() / (own.sum() - 1)
                b = min(D[i, labels == j].mean() for j in range(k) if j != labels[i])
                scores[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
        return float(scores.mean())
    raise ValueError("Unknown criterion")


def _cluster_with(X, method, k, rng):
    if method == "kmeans":
        return _lloyd(X, k, rng)
    if method == "linkage":
        Z = hierarchy.linkage(X, "ward")
        return hierarchy.fcluster(Z, k, "maxclust")
    if method == "gmdistribution":
        return np.array(fitgmdist(X, k, seed=int(rng.integers(2**31)), Replicates=3)["Cluster"]) - 1
    raise ValueError("clust must be 'kmeans', 'linkage', 'gmdistribution' or a matrix of cluster labels")


def _gap(X, method, ks, rng, B, reference):
    n, d = X.shape
    log_w = np.array([math.log(max(_within(X, _relabel(_cluster_with(X, method, k, rng))), 1e-300)) for k in ks])
    if reference == "pca":
        centered = X - X.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        rotated = centered @ vt.T
        lo, hi = rotated.min(axis=0), rotated.max(axis=0)
    else:
        lo, hi = X.min(axis=0), X.max(axis=0)
    ref = np.zeros((B, len(ks)))
    for b in range(B):
        Z = lo + (hi - lo) * rng.random((n, d))
        if reference == "pca":
            Z = Z @ vt + X.mean(axis=0)
        for i, k in enumerate(ks):
            ref[b, i] = math.log(max(_within(Z, _relabel(_cluster_with(Z, method, k, rng))), 1e-300))
    expected = ref.mean(axis=0)
    se = ref.std(axis=0) * math.sqrt(1 + 1.0 / B)
    return expected - log_w, log_w, expected, se


def evalclusters(X, clust, criterion, *, KList=None, seed=None, B=100, ReferenceDistribution="PCA"):
    """Score candidate numbers of clusters with an internal validity index and pick the best.

    X holds observations in rows. clust is 'kmeans' (k-means++ with restarts), 'linkage' (Ward tree cut into k groups), 'gmdistribution' (Gaussian mixture, hard assignment) or a matrix whose columns are label vectors, one per candidate solution. criterion is 'CalinskiHarabasz' (variance ratio, larger is better), 'DaviesBouldin' (smaller is better), 'silhouette' (mean silhouette, larger is better) or 'gap' (Tibshirani gap statistic with B reference sets drawn from a PCA-aligned box or a plain box, ReferenceDistribution 'PCA' or 'uniform'; the smallest k whose gap is within one standard error of the next one is chosen). KList lists candidate k for the named methods (default 1..5 for gap, 2..5 otherwise). Returns a dict with InspectedK, CriterionValues, OptimalK, OptimalY (labels, 1-based), CriterionName and, for gap, LogW, ExpectedLogW and SE.

    Example: evalclusters([[0, 0], [0, 1], [1, 0], [8, 8], [8, 9], [9, 8]], "kmeans", "silhouette", KList=[2, 3], seed=1)
    """
    data = mat(X, "X", 3)
    if not np.all(np.isfinite(data)):
        raise ValueError("X must contain only finite values")
    key = str(criterion).lower().replace("-", "").replace("_", "")
    if key not in ("calinskiharabasz", "daviesbouldin", "silhouette", "gap"):
        raise ValueError("criterion must be CalinskiHarabasz, DaviesBouldin, silhouette or gap")
    rng = rng_for(seed)
    n = data.shape[0]
    solutions = {}
    if isinstance(clust, str):
        method = clust.lower()
        if method not in ("kmeans", "linkage", "gmdistribution"):
            raise ValueError("clust must be 'kmeans', 'linkage', 'gmdistribution' or a matrix of cluster labels")
        ks = [int(v) for v in vec(KList if KList is not None else (range(1, 6) if key == "gap" else range(2, 6)), "KList")]
        if min(ks) < (1 if key == "gap" else 2) or max(ks) > n - 1:
            raise ValueError("KList entries must lie between 2 (1 for gap) and n-1")
        if key != "gap":
            for k in ks:
                solutions[k] = _relabel(_cluster_with(data, method, k, rng))
    else:
        method = None
        labels = num(clust, "clust")
        labels = labels[:, None] if labels.ndim == 1 else labels
        if labels.shape[0] != n:
            raise ValueError("clust must have one row per observation")
        if key == "gap":
            raise ValueError("The gap criterion needs a clustering method name, not fixed labels")
        for j in range(labels.shape[1]):
            solutions[int(np.unique(labels[:, j]).size)] = _relabel(labels[:, j])
        ks = list(solutions)
    extra = {}
    if key == "gap":
        gap, log_w, expected, se = _gap(data, method, ks, rng, int(scalar(B, "B", positive=True, integer=True)),
                                        str(ReferenceDistribution).lower())
        values = gap
        optimal = ks[-1]
        for i in range(len(ks) - 1):
            if gap[i] >= gap[i + 1] - se[i + 1]:
                optimal = ks[i]
                break
        optimal_labels = _relabel(_cluster_with(data, method, optimal, rng))
        extra = {"LogW": log_w, "ExpectedLogW": expected, "SE": se}
    else:
        values = np.array([_criterion_value(data, solutions[k], key) for k in ks])
        pick = np.nanargmin(values) if key == "daviesbouldin" else np.nanargmax(values)
        optimal = ks[int(pick)]
        optimal_labels = solutions[optimal]
    names = {"calinskiharabasz": "CalinskiHarabasz", "daviesbouldin": "DaviesBouldin", "silhouette": "silhouette", "gap": "gap"}
    return jsonable({"CriterionName": names[key], "InspectedK": ks, "CriterionValues": values, "OptimalK": optimal,
                     "OptimalY": optimal_labels + 1, **extra})


# ------------------------------------------------------------------ leaf ordering

def optimalleaforder(tree, D, *, Criterion="adjacent"):
    """Reorder the leaves of a cluster tree so that neighbouring leaves are as close as possible.

    tree is an (n-1)-by-3 merge table with 1-based node ids, as built by linkage; D holds the pairwise distances either as a condensed vector or a square matrix. The order minimizes the summed distance between adjacent leaves among all orders compatible with the tree. Returns a 1-based permutation of the leaves. Only Criterion 'adjacent' is available.

    Example: optimalleaforder([[1, 2, 1.0], [3, 4, 1.0], [5, 6, 6.4]], [1.0, 7.0, 8.0, 6.4, 7.5, 1.0])
    """
    if str(Criterion).lower() != "adjacent":
        raise ValueError("Criterion must be 'adjacent'")
    t = mat(tree, "tree")
    if t.shape[1] < 3:
        raise ValueError("tree must have three columns: child, child, distance")
    n = t.shape[0] + 1
    d = num(D, "D")
    if d.ndim == 2:
        if d.shape != (n, n):
            raise ValueError("D must be n-by-n for a tree with n leaves")
        d = squareform(d, checks=False)
    d = d.ravel()
    if d.size != n * (n - 1) // 2:
        raise ValueError("D must hold one distance per pair of leaves")
    full = squareform(d, checks=False)
    children = {}
    leaves = {i: np.array([i]) for i in range(n)}
    table = {i: np.zeros((1, 1)) for i in range(n)}
    free = set(range(n))
    for i in range(n - 1):
        a, b = int(t[i, 0]) - 1, int(t[i, 1]) - 1
        if a == b or a not in free or b not in free:
            raise ValueError("tree contains an invalid merge")
        node = n + i
        children[node] = (a, b)
        free -= {a, b}
        free.add(node)
        la, lb = leaves[a], leaves[b]
        # table[v][u, w]: cheapest arrangement of the leaves under v that starts at u and ends at w
        mid = (table[a][:, :, None] + full[np.ix_(la, lb)][None, :, :]).min(axis=1)
        across = (mid[:, :, None] + table[b][None, :, :]).min(axis=1)
        joined = np.full((la.size + lb.size,) * 2, np.inf)
        joined[: la.size, la.size:] = across
        joined[la.size:, : la.size] = across.T
        leaves[node], table[node] = np.concatenate((la, lb)), joined

    def arrange(node, start, end):
        if node < n:
            return [node]
        a, b = children[node]
        first, second = (a, b) if start in leaves[a] else (b, a)
        lf, ls = leaves[first], leaves[second]
        i0, j0 = int(np.where(lf == start)[0][0]), int(np.where(ls == end)[0][0])
        cost = table[first][i0][:, None] + full[np.ix_(lf, ls)] + table[second][:, j0][None, :]
        m, k = np.unravel_index(int(np.argmin(cost)), cost.shape)
        return arrange(first, start, int(lf[m])) + arrange(second, int(ls[k]), end)

    root = n + n - 2
    top = table[root]
    u, w = np.unravel_index(int(np.argmin(top)), top.shape)
    order = arrange(root, int(leaves[root][u]), int(leaves[root][w]))
    return np.array(order) + 1


# ------------------------------------------------------------------ Gaussian mixtures

def _log_gauss(X, mu, cov):
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mu).T)
    return -0.5 * np.sum(z**2, axis=0) - np.sum(np.log(np.diag(L))) - 0.5 * d * math.log(2 * math.pi)


def _mixture_logs(X, mu, covs, w):
    return np.column_stack([math.log(w[j]) + _log_gauss(X, mu[j], covs[j]) for j in range(len(w))])


def fitgmdist(X, k, *, seed=None, Replicates=1, CovarianceType="full", SharedCovariance=False,
              RegularizationValue=0.0, MaxIter=200, Tolerance=1e-6):
    """Fit a Gaussian mixture with k components by expectation-maximization.

    X holds observations in rows. CovarianceType is 'full' or 'diagonal'; SharedCovariance forces one covariance for all components; RegularizationValue is added to every covariance diagonal. The best of Replicates k-means++-started runs (largest likelihood) is kept. Returns a dict with mu (k-by-d), Sigma (list of d-by-d matrices, a single one when shared), ComponentProportion, NegativeLogLikelihood, AIC, BIC, Converged, NumIterations, Cluster (1-based hard assignment of X) and the settings.

    Example: fitgmdist([[0, 0], [0.5, 0.2], [0.1, 0.9], [6, 6], [6.4, 5.8], [5.7, 6.5], [0.3, 0.4], [6.1, 6.2]], 2, seed=1)
    """
    data = mat(X, "X", 2)
    n, d = data.shape
    k = scalar(k, "k", integer=True, positive=True)
    if k > n:
        raise ValueError("k cannot exceed the number of observations")
    reg = scalar(RegularizationValue, "RegularizationValue", nonnegative=True)
    kind = str(CovarianceType).lower()
    if kind not in ("full", "diagonal"):
        raise ValueError("CovarianceType must be 'full' or 'diagonal'")
    shared = bool(SharedCovariance)
    rng = rng_for(seed)
    best = None
    for _ in range(max(1, int(Replicates))):
        labels = _lloyd(data, k, rng, replicates=1, iterations=20) if k > 1 else np.zeros(n, int)
        resp = np.eye(k)[labels]
        last = -np.inf
        converged, iterations = False, 0
        for iterations in range(1, int(MaxIter) + 1):
            nk = resp.sum(axis=0) + 1e-10
            w = nk / n
            mu = (resp.T @ data) / nk[:, None]
            covs = []
            for j in range(k):
                diff = data - mu[j]
                c = (resp[:, j, None] * diff).T @ diff / nk[j]
                covs.append(np.diag(np.diag(c)) if kind == "diagonal" else c)
            if shared:
                pooled = sum(nk[j] * covs[j] for j in range(k)) / nk.sum()
                covs = [pooled] * k
            covs = [c + reg * np.eye(d) + 1e-10 * np.eye(d) for c in covs]
            logs = _mixture_logs(data, mu, covs, w)
            total = special.logsumexp(logs, axis=1)
            ll = float(total.sum())
            resp = np.exp(logs - total[:, None])
            if abs(ll - last) < Tolerance * abs(ll):
                converged = True
                break
            last = ll
        if best is None or ll > best["ll"]:
            best = {"ll": ll, "mu": mu, "covs": covs, "w": w, "iter": iterations, "conv": converged, "resp": resp}
    free_cov = (d if kind == "diagonal" else d * (d + 1) // 2) * (1 if shared else k)
    params = k * d + free_cov + k - 1
    nll = -best["ll"]
    sigma = [best["covs"][0]] if shared else best["covs"]
    return jsonable({
        "mu": best["mu"], "Sigma": sigma, "ComponentProportion": best["w"], "NegativeLogLikelihood": nll,
        "AIC": 2 * nll + 2 * params, "BIC": 2 * nll + params * math.log(n), "Converged": best["conv"],
        "NumIterations": best["iter"], "NumComponents": k, "NumVariables": d, "CovarianceType": kind,
        "SharedCovariance": shared, "RegularizationValue": reg, "Cluster": np.argmax(best["resp"], axis=1) + 1,
    })


def gmdistribution(mu, sigma, p=None):
    """Build a Gaussian mixture object (a dict) from component means, covariances and proportions.

    mu is k-by-d. sigma is a list of k covariance matrices (k-by-d-by-d), one d-by-d matrix shared by all components, or a k-by-d array of diagonal variances. p holds the component proportions (default: equal); they are normalized to sum to one. The dict reports the overall Mean, the total mixture Covariance, and the settings.

    Example: gmdistribution([[0, 0], [3, 3]], [[[1, 0], [0, 1]], [[2, 0.3], [0.3, 1]]], [0.3, 0.7])
    """
    means = mat(mu, "mu")
    k, d = means.shape
    s = num(sigma, "sigma")
    if s.ndim == 3:
        if s.shape != (k, d, d):
            raise ValueError("sigma must contain one d-by-d matrix per component")
        covs, kind, shared = list(s), "full", False
    elif s.ndim == 2 and s.shape == (d, d):
        covs, kind, shared = [s] * k, "full", True
    elif s.ndim == 2 and s.shape == (k, d):
        covs, kind, shared = [np.diag(r) for r in s], "diagonal", False
    else:
        raise ValueError("sigma must be k-by-d-by-d, d-by-d (shared) or k-by-d (diagonal variances)")
    for c in covs:
        if not np.allclose(c, c.T) or np.min(np.linalg.eigvalsh(c)) <= 0:
            raise ValueError("Every covariance must be symmetric positive definite")
    w = np.full(k, 1.0 / k) if p is None else vec(p, "p")
    if w.size != k or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("p must hold k nonnegative proportions")
    w = w / w.sum()
    overall = w @ means
    total = sum(w[j] * (covs[j] + np.outer(means[j] - overall, means[j] - overall)) for j in range(k))
    return jsonable({"mu": means, "Sigma": [covs[0]] if shared else covs, "ComponentProportion": w,
                     "NumComponents": k, "NumVariables": d, "CovarianceType": kind, "SharedCovariance": shared,
                     "Mean": overall, "Covariance": total})


# ------------------------------------------------------------------ anomaly scores

def _threshold_flags(scores, fraction):
    f = scalar(fraction, "ContaminationFraction", nonnegative=True)
    if f > 1:
        raise ValueError("ContaminationFraction must lie in [0, 1]")
    threshold = float(scores.max()) if f == 0 else float(np.quantile(scores, 1 - f))
    return scores > threshold, threshold


def lof(X, *, NumNeighbors=None, ContaminationFraction=0):
    """Local outlier factor of every observation.

    X holds observations in rows. For each point the neighbourhood is every point within its k-th nearest distance (so ties enlarge it), the local reachability density is the inverse mean reachability distance, and the factor is the mean neighbour density divided by the own density; values near 1 are typical, large values are isolated points. NumNeighbors defaults to min(20, n-1). Points whose factor exceeds a threshold are flagged: the threshold is the largest score for ContaminationFraction 0 (nothing flagged) or the matching upper quantile otherwise. Returns (flags, scores).

    Example: lof([[0, 0], [0, 1], [1, 0], [1, 1], [0.5, 0.5], [9, 9]], NumNeighbors=3)
    """
    data = mat(X, "X", 3)
    n = data.shape[0]
    k = min(20, n - 1) if NumNeighbors is None else scalar(NumNeighbors, "NumNeighbors", integer=True, positive=True)
    if k >= n:
        raise ValueError("NumNeighbors must be smaller than the number of observations")
    D = cdist(data, data)
    np.fill_diagonal(D, np.inf)
    kdist = np.sort(D, axis=1)[:, k - 1]
    neighbours = [np.where(D[i] <= kdist[i])[0] for i in range(n)]
    lrd = np.empty(n)
    for i in range(n):
        reach = np.maximum(kdist[neighbours[i]], D[i, neighbours[i]])
        mean_reach = reach.mean()
        lrd[i] = 1.0 / mean_reach if mean_reach > 0 else np.inf
    scores = np.empty(n)
    for i in range(n):
        ratio = lrd[neighbours[i]] / lrd[i] if np.isfinite(lrd[i]) else np.where(np.isfinite(lrd[neighbours[i]]), 0.0, 1.0)
        scores[i] = float(np.mean(ratio))
    flags, _ = _threshold_flags(scores, ContaminationFraction)
    return flags, scores


def _harmonic_c(m):
    if m <= 1:
        return 0.0
    if m == 2:
        return 1.0
    return 2.0 * (math.log(m - 1) + 0.5772156649015329) - 2.0 * (m - 1) / m


def _path_lengths(data, sample, everyone, depth, limit, rng, out):
    """Grow one isolation tree on the sampled rows and record the path length of every row."""
    if everyone.size == 0:
        return
    m = sample.size
    if m <= 1 or depth >= limit:
        out[everyone] = depth + _harmonic_c(m)
        return
    sub = data[sample]
    lo, hi = sub.min(axis=0), sub.max(axis=0)
    usable = np.where(hi > lo)[0]
    if usable.size == 0:
        out[everyone] = depth + _harmonic_c(m)
        return
    j = int(rng.choice(usable))
    cut = rng.uniform(lo[j], hi[j])
    s_left = data[sample, j] < cut
    e_left = data[everyone, j] < cut
    _path_lengths(data, sample[s_left], everyone[e_left], depth + 1, limit, rng, out)
    _path_lengths(data, sample[~s_left], everyone[~e_left], depth + 1, limit, rng, out)


def iforest(X, *, NumLearners=100, NumObservationsPerLearner=None, ContaminationFraction=0, seed=None):
    """Isolation-forest anomaly scores for the rows of X.

    Each of NumLearners random trees is grown on a subsample (default min(256, n) rows) by splitting a random feature at a random value; points isolated after fewer splits are more anomalous. The score is 2^(-E[path length]/c(m)) with the usual normalizer c(m), so values close to 1 are anomalies and values below 0.5 are typical. The flag threshold is the largest score for ContaminationFraction 0 (nothing flagged) or the matching upper quantile. Returns (flags, scores).

    Example: iforest([[0, 0], [0, 1], [1, 0], [1, 1], [0.5, 0.5], [0.2, 0.8], [9, 9]], NumLearners=20, seed=1)
    """
    data = mat(X, "X", 3)
    n = data.shape[0]
    trees = scalar(NumLearners, "NumLearners", integer=True, positive=True)
    m = min(256, n) if NumObservationsPerLearner is None else scalar(NumObservationsPerLearner, "NumObservationsPerLearner", integer=True, positive=True)
    if m > n or m < 2:
        raise ValueError("NumObservationsPerLearner must lie between 2 and the number of observations")
    rng = rng_for(seed)
    limit = math.ceil(math.log2(m))
    total = np.zeros(n)
    everyone = np.arange(n)
    for _ in range(trees):
        sample = rng.choice(n, size=m, replace=False)
        lengths = np.zeros(n)
        _path_lengths(data, sample, everyone, 0, limit, rng, lengths)
        total += lengths
    mean_len = total / trees
    scores = 2.0 ** (-mean_len / _harmonic_c(m))
    flags, _ = _threshold_flags(scores, ContaminationFraction)
    return flags, scores


# ------------------------------------------------------------------ tests

def mmdtest(X, Y, *, Alpha=0.05, NumPermutations=500, Bandwidth=None, seed=None):
    """Two-sample test based on the maximum mean discrepancy with a Gaussian kernel.

    X and Y hold observations in rows (same number of columns). The statistic is the unbiased estimate of the squared discrepancy; the kernel width defaults to the median pooled pairwise distance. The p-value comes from NumPermutations random relabelings (add-one correction), so a seed makes it reproducible. Returns (h, p, stat) with h true when p <= Alpha.

    Example: mmdtest([[0.1], [0.4], [-0.2], [0.3], [0.0], [-0.5]], [[2.1], [1.8], [2.6], [2.2], [1.9], [2.4]], NumPermutations=99, seed=1)
    """
    x, y = mat(X, "X", 2), mat(Y, "Y", 2)
    if x.shape[1] != y.shape[1]:
        raise ValueError("X and Y must have the same number of columns")
    a = alpha_value(Alpha)
    perms = scalar(NumPermutations, "NumPermutations", integer=True, positive=True)
    pooled = np.vstack((x, y))
    nx, n = x.shape[0], pooled.shape[0]
    D2 = cdist(pooled, pooled, "sqeuclidean")
    bw = float(np.median(pdist(pooled))) if Bandwidth is None else scalar(Bandwidth, "Bandwidth", positive=True)
    if bw <= 0:
        raise ValueError("The pooled sample has no spread")
    K = np.exp(-D2 / (2 * bw**2))

    def mmd2(ix, iy):
        kxx, kyy, kxy = K[np.ix_(ix, ix)], K[np.ix_(iy, iy)], K[np.ix_(ix, iy)]
        m, q = len(ix), len(iy)
        return ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (q * (q - 1))
                - 2 * kxy.mean())

    base = np.arange(n)
    stat = float(mmd2(base[:nx], base[nx:]))
    rng = rng_for(seed)
    exceed = 0
    for _ in range(perms):
        order = rng.permutation(n)
        if mmd2(order[:nx], order[nx:]) >= stat:
            exceed += 1
    p = (1 + exceed) / (1 + perms)
    return bool(p <= a), float(p), stat


def compareHoldout(predictions1, predictions2, labels, *, Alternative="unequal", Test="asymptotic", Alpha=0.05):
    """Compare the accuracy of two classifiers on the same held-out labels.

    predictions1, predictions2 and labels are equally long vectors (numbers or strings). Only the discordant cases matter: b counts observations the first classifier gets wrong and the second right, c the reverse. Test 'asymptotic' uses z=(b-c)/sqrt(b+c); 'exact' a binomial(b+c, 1/2) test; 'midp' the exact test with half weight on the observed count. Alternative 'unequal', 'less' (first less accurate) or 'greater' (first more accurate). Returns (h, p, e1, e2) with h true when p < Alpha and e1, e2 the error rates.

    Example: compareHoldout([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], [1, 1, 1, 1, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1, 1, 1, 0, 1])
    """
    p1, p2, y = (np.asarray(v).ravel() for v in (predictions1, predictions2, labels))
    if not (p1.size == p2.size == y.size) or y.size == 0:
        raise ValueError("predictions1, predictions2 and labels must be nonempty and equally long")
    a = alpha_value(Alpha)
    alt = str(Alternative).lower()
    test = str(Test).lower()
    if alt not in ("unequal", "less", "greater"):
        raise ValueError("Alternative must be 'unequal', 'less' or 'greater'")
    if test not in ("asymptotic", "exact", "midp"):
        raise ValueError("Test must be 'asymptotic', 'exact' or 'midp'")
    wrong1, wrong2 = p1 != y, p2 != y
    b = int(np.sum(wrong1 & ~wrong2))
    c = int(np.sum(~wrong1 & wrong2))
    m = b + c
    if m == 0:
        p = 1.0
    elif test == "asymptotic":
        z = (b - c) / math.sqrt(m)
        p = {"unequal": 2 * stats.norm.sf(abs(z)), "less": stats.norm.sf(z), "greater": stats.norm.cdf(z)}[alt]
    else:
        mid = 0.5 * stats.binom.pmf(b, m, 0.5) if test == "midp" else 0.0
        upper = stats.binom.sf(b - 1, m, 0.5) - mid
        lower = stats.binom.cdf(b, m, 0.5) - mid
        p = {"less": upper, "greater": lower, "unequal": 2 * min(upper, lower)}[alt]
    p = float(min(1.0, max(0.0, p)))
    return bool(p < a), p, float(wrong1.mean()), float(wrong2.mean())
