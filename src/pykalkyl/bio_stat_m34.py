"""Sampling, classifier scoring, feature ranking, expression tests and structure superposition (M34)."""

import math

import numpy as np
from scipy import stats

from .bio_ms_m32 import _filter


def _matrix(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or a.ndim != 2 or not np.all(np.isfinite(a)) or a.size == 0:
        raise ValueError(f"{label} must be a nonempty finite numeric matrix")
    return a.astype(float)


def _labels(value, label):
    arr = np.asarray(value).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{label} must not be empty")
    return arr


def _count_or_labels(n):
    arr = np.asarray(n)
    if arr.ndim == 0:
        if arr.dtype.kind not in "iuf" or int(arr) != arr or arr < 1:
            raise ValueError("n must be a positive integer or a vector of group labels")
        return int(arr), None
    labels = arr.reshape(-1)
    return labels.size, labels


def crossvalind(method, n, *args, Seed=None):
    """Index sets for validation, drawn with a seeded generator. n is a count or a vector of group labels.

    'Kfold', n, K=5 returns fold numbers 1..K for every observation (group sizes stay balanced per label).
    'HoldOut', n, P=0.5 returns (train, test) logical arrays with round(P*N) test cases (P >= 1: a count).
    'LeaveMOut', n, M=1 returns (train, test) with M random test cases.
    'Resubstitution', n, [P, Q] returns (train, test) drawn independently with fractions P and Q (default 1).

    Example: crossvalind("Kfold", 10, 3, Seed=0)
    """
    kind = str(method).lower()
    size, labels = _count_or_labels(n)
    rng = np.random.default_rng(Seed)
    groups = [np.arange(size)] if labels is None else [np.flatnonzero(labels == g) for g in np.unique(labels)]
    if kind == "kfold":
        k = 5 if not args else args[0]
        if int(k) != k or k < 2 or k > size:
            raise ValueError("K must be an integer from 2 to the number of observations")
        folds = np.zeros(size, dtype=int)
        offset = 0
        for idx in groups:
            perm = rng.permutation(idx)
            folds[perm] = (np.arange(perm.size) + offset) % int(k) + 1
            offset += perm.size
        return folds
    train = np.zeros(size, dtype=bool)
    test = np.zeros(size, dtype=bool)
    if kind == "holdout":
        p = 0.5 if not args else args[0]
        if not p > 0 or p >= size or (p < 1 and round(p * size) < 1):
            raise ValueError("P must be a fraction in (0, 1) or a count smaller than the observations")
        fraction = p if p < 1 else p / size
        for idx in groups:
            count = int(round(fraction * idx.size))
            perm = rng.permutation(idx)
            test[perm[:count]] = True
        train = ~test
        return train, test
    if kind == "leavemout":
        m = 1 if not args else args[0]
        if int(m) != m or m < 1 or m >= size:
            raise ValueError("M must be an integer smaller than the number of observations")
        test[rng.permutation(size)[:int(m)]] = True
        return ~test, test
    if kind == "resubstitution":
        pq = np.atleast_1d(np.asarray(args[0] if args else [1.0, 1.0], dtype=float))
        if pq.size == 1:
            pq = np.array([pq[0], pq[0]])
        if pq.size != 2 or np.any(pq <= 0) or np.any(pq > 1):
            raise ValueError("The argument must be fractions P and Q in (0, 1]")
        train[rng.permutation(size)[:max(1, int(round(pq[0] * size)))]] = True
        test[rng.permutation(size)[:max(1, int(round(pq[1] * size)))]] = True
        return train, test
    raise ValueError("method must be 'Kfold', 'HoldOut', 'LeaveMOut' or 'Resubstitution'")


def classperf(truth, predicted, *, Positive=None):
    """Classification scores from true and predicted labels, returned as a dict.

    Always: Classes, ConfusionMatrix (rows true, columns predicted), CorrectRate, ErrorRate. With exactly two
    classes also Sensitivity, Specificity, PositivePredictiveValue, NegativePredictiveValue, PositiveLikelihood,
    NegativeLikelihood, Prevalence and the counts TP, FP, TN, FN. Positive names the positive class (default:
    the larger label). Undefined ratios are NaN.

    Example: classperf([1, 1, 0, 0, 1, 0], [1, 0, 0, 0, 1, 1])
    """
    t, p = _labels(truth, "truth"), _labels(predicted, "predicted")
    if t.size != p.size:
        raise ValueError("truth and predicted must have the same length")
    classes = sorted(set(t.tolist()) | set(p.tolist()))
    if len(classes) < 2:
        raise ValueError("At least two different labels are needed")
    index = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for a, b in zip(t.tolist(), p.tolist()):
        cm[index[a], index[b]] += 1
    n = t.size
    out = {"Classes": classes, "ConfusionMatrix": cm, "CorrectRate": float(np.trace(cm) / n),
           "ErrorRate": float(1 - np.trace(cm) / n)}
    if len(classes) == 2:
        pos = classes[1] if Positive is None else Positive
        if pos not in index:
            raise ValueError("Positive must be one of the labels")
        i = index[pos]
        j = 1 - i
        tp, fn, fp, tn = int(cm[i, i]), int(cm[i, j]), int(cm[j, i]), int(cm[j, j])

        def ratio(a, b):
            return a / b if b else float("nan")

        sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
        out.update({"TP": tp, "FP": fp, "TN": tn, "FN": fn, "Sensitivity": sens, "Specificity": spec,
                    "PositivePredictiveValue": ratio(tp, tp + fp), "NegativePredictiveValue": ratio(tn, tn + fn),
                    "PositiveLikelihood": ratio(sens, 1 - spec) if spec == spec else float("nan"),
                    "NegativeLikelihood": ratio(1 - sens, spec) if sens == sens else float("nan"),
                    "Prevalence": (tp + fn) / n})
    return out


def _two_groups(X, group, label="X"):
    a = _matrix(X, label)
    g = _labels(group, "group")
    if g.size != a.shape[1]:
        raise ValueError("group needs one label per column of X")
    classes = np.unique(g)
    if classes.size != 2:
        raise ValueError("group must contain exactly two classes")
    return a[:, g == classes[0]], a[:, g == classes[1]]


def rankfeatures(X, group, *, Criterion="ttest", NumberOfIndices=None):
    """Rank features (rows of X; columns are observations) for separating two classes; returns (index, score).

    index lists 1-based rows from best to worst; criteria: 'ttest' (absolute pooled t), 'entropy' (symmetric
    Gaussian relative entropy), 'bhattacharyya' (Gaussian distance), 'roc' (|area under the ROC curve - 0.5|),
    'wilcoxon' (absolute rank-sum z). The score vector is aligned with index.

    Example: rankfeatures([[1, 2, 3, 10, 11, 12], [5, 1, 4, 3, 6, 2]], [0, 0, 0, 1, 1, 1])
    """
    a, b = _two_groups(X, group)
    n1, n2 = a.shape[1], b.shape[1]
    kind = str(Criterion).lower()
    m1, m2 = a.mean(axis=1), b.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "ttest":
            if n1 + n2 < 3:
                raise ValueError("At least three observations are needed")
            v1, v2 = a.var(axis=1, ddof=1) if n1 > 1 else np.zeros(a.shape[0]), \
                b.var(axis=1, ddof=1) if n2 > 1 else np.zeros(a.shape[0])
            pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
            score = np.abs((m1 - m2) / np.sqrt(pooled * (1 / n1 + 1 / n2)))
        elif kind in ("entropy", "bhattacharyya"):
            v1, v2 = a.var(axis=1, ddof=1), b.var(axis=1, ddof=1)
            d2 = (m1 - m2) ** 2
            if kind == "entropy":
                score = 0.25 * (v1 / v2 + v2 / v1 - 2 + d2 * (1 / v1 + 1 / v2))
            else:
                score = 0.25 * np.log(0.25 * (v1 / v2 + v2 / v1 + 2)) + 0.25 * d2 / (v1 + v2)
        elif kind in ("roc", "wilcoxon"):
            both = np.concatenate([a, b], axis=1)
            ranks = np.apply_along_axis(stats.rankdata, 1, both)
            r1 = ranks[:, :n1].sum(axis=1)
            if kind == "roc":
                score = np.abs((r1 - n1 * (n1 + 1) / 2) / (n1 * n2) - 0.5)
            else:
                score = np.abs((r1 - n1 * (n1 + n2 + 1) / 2) / math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12))
        else:
            raise ValueError("Criterion must be 'ttest', 'entropy', 'bhattacharyya', 'roc' or 'wilcoxon'")
    score = np.where(np.isnan(score), 0.0, score)
    order = np.argsort(-score, kind="stable")
    if NumberOfIndices is not None:
        k = int(NumberOfIndices)
        if k != NumberOfIndices or not 1 <= k <= order.size:
            raise ValueError("NumberOfIndices must be an integer from 1 to the number of features")
        order = order[:k]
    return order + 1, score[order]


def mattest(X, Y, *, Vartype="equal", Paired=False):
    """Row-wise two-sample t-test between expression matrices (rows genes, columns samples); returns (p, t).

    Vartype 'equal' pools the variances, 'unequal' uses Welch's test; Paired compares matching columns.
    p-values are two-sided.

    Example: mattest([[1, 2, 3, 4], [5, 5, 6, 5]], [[6, 7, 8, 9], [5, 6, 5, 5]])
    """
    a, b = _matrix(X, "X"), _matrix(Y, "Y")
    if a.shape[0] != b.shape[0]:
        raise ValueError("X and Y need the same number of rows")
    kind = str(Vartype).lower()
    if kind not in ("equal", "unequal"):
        raise ValueError("Vartype must be 'equal' or 'unequal'")
    if min(a.shape[1], b.shape[1]) < 2:
        raise ValueError("Each group needs at least two columns")
    if Paired:
        if a.shape != b.shape:
            raise ValueError("Paired data need matrices of equal size")
        res = stats.ttest_rel(a, b, axis=1)
    else:
        res = stats.ttest_ind(a, b, axis=1, equal_var=kind == "equal")
    return np.asarray(res.pvalue), np.asarray(res.statistic)


def geneentropyfilter(data, *, Percentile=10, AbsValue=None):
    """Keep rows whose profile entropy exceeds the percentile (or absolute) threshold: returns (mask, filtered).

    The entropy (bits) of a row is taken from its histogram with ceil(log2(n) + 1) equal-width bins.

    Example: geneentropyfilter([[1, 1, 1, 1], [1, 2, 3, 4], [1, 1, 1, 9]], Percentile=40)
    """
    def entropy(a):
        bins = int(math.ceil(math.log2(a.shape[1]) + 1))
        out = np.zeros(a.shape[0])
        for i, row in enumerate(a):
            if row.max() == row.min():
                continue
            counts, _ = np.histogram(row, bins=bins)
            p = counts[counts > 0] / row.size
            out[i] = -np.sum(p * np.log2(p))
        return out

    return _filter(data, entropy, Percentile, AbsValue)


def pdbsuperpose(coords1, coords2):
    """Best rigid superposition of two equal-size point sets (Kabsch); returns (rmsd, rotation, translation, moved).

    Points are the rows of an N-by-3 array (a 3-by-N array is also accepted). moved = coords2 @ rotation.T +
    translation is the second set placed onto the first; rmsd is measured between coords1 and moved.

    Example: pdbsuperpose([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], [[0, 0, 0], [0, 1, 0], [-2, 0, 0], [0, 0, 3]])
    """
    def points(v, label):
        a = np.asarray(v)
        if a.dtype.kind not in "biuf" or a.ndim != 2 or not np.all(np.isfinite(a)):
            raise ValueError(f"{label} must be a finite numeric matrix")
        a = a.astype(float)
        if a.shape[1] != 3 and a.shape[0] == 3:
            a = a.T
        if a.shape[1] != 3:
            raise ValueError(f"{label} must have three coordinates per point")
        return a

    p, q = points(coords1, "coords1"), points(coords2, "coords2")
    if p.shape != q.shape:
        raise ValueError("Both point sets must have the same size")
    if p.shape[0] < 3:
        raise ValueError("At least three points are needed")
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    u, _, vt = np.linalg.svd((q - qc).T @ (p - pc))
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    rot = (u @ np.diag([1.0, 1.0, d]) @ vt).T
    t = pc - rot @ qc
    moved = q @ rot.T + t
    return float(np.sqrt(np.mean(np.sum((p - moved) ** 2, axis=1)))), rot, t, moved


def numeric_bio_stat_m34_functions():
    return (crossvalind, classperf, rankfeatures, mattest, geneentropyfilter, pdbsuperpose)
