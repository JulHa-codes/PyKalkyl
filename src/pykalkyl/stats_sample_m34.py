"""M34 model-agnostic interpretation, fairness measures, MCMC samplers, quasi-random points and data partitions."""

import itertools
import math
import warnings

import numpy as np
from scipy.stats import qmc

from .stats_util_m34 import jsonable, mat, num, rng_for, scalar, vec


def _predict(predfun, X):
    if not callable(predfun):
        raise TypeError("predfun must be callable")
    out = np.asarray(predfun(X), dtype=float).ravel()
    if out.size != X.shape[0]:
        raise ValueError("predfun must return one prediction per row")
    return out


# ------------------------------------------------------------------ interpretation

def permutationImportance(predfun, X, y, *, Loss="mse", NumRepeats=5, seed=None):
    """Importance of each predictor, measured as the loss increase after shuffling its column.

    predfun maps an observation matrix to predictions. Loss is 'mse', 'mcr' (misclassification rate) or a callable loss(y, prediction). Each column is permuted NumRepeats times; the importance is the mean loss increase over the unshuffled loss. Returns (importance, spread) with the standard deviation across repeats as the second output.

    Example: permutationImportance(lambda Z: 2 * Z[:, 0], [[1, 5], [2, 3], [3, 8], [4, 1], [5, 9], [6, 2]], [2, 4, 6, 8, 10, 12], seed=1)
    """
    data = mat(X, "X", 2)
    target = np.asarray(y).ravel()
    if target.size != data.shape[0]:
        raise ValueError("y must have one entry per row of X")
    repeats = scalar(NumRepeats, "NumRepeats", integer=True, positive=True)
    if callable(Loss):
        loss = lambda t, p: float(Loss(t, p))
    elif str(Loss).lower() == "mse":
        loss = lambda t, p: float(np.mean((np.asarray(t, float) - p) ** 2))
    elif str(Loss).lower() == "mcr":
        loss = lambda t, p: float(np.mean(np.asarray(t) != p))
    else:
        raise ValueError("Loss must be 'mse', 'mcr' or a callable")
    rng = rng_for(seed)
    base = loss(target, _predict(predfun, data))
    gains = np.zeros((repeats, data.shape[1]))
    for r in range(repeats):
        for j in range(data.shape[1]):
            shuffled = data.copy()
            shuffled[:, j] = data[rng.permutation(data.shape[0]), j]
            gains[r, j] = loss(target, _predict(predfun, shuffled)) - base
    return gains.mean(axis=0), gains.std(axis=0)


def partialDependence(predfun, X, feature, *, NumPoints=20, Grid=None):
    """Partial dependence of predictions on one predictor.

    predfun maps an observation matrix to predictions and feature is the 1-based predictor column. For every grid value that column is overwritten in all rows of X and the predictions are averaged. The grid is NumPoints equally spaced values between the observed minimum and maximum unless Grid is given. Returns (dependence, grid).

    Example: partialDependence(lambda Z: Z[:, 0] ** 2 + Z[:, 1], [[1, 0], [2, 1], [3, 0], [4, 1]], 1, Grid=[0, 1, 2])
    """
    data = mat(X, "X", 1)
    j = scalar(feature, "feature", integer=True, positive=True) - 1
    if j >= data.shape[1]:
        raise ValueError("feature exceeds the number of columns of X")
    if Grid is None:
        pts = scalar(NumPoints, "NumPoints", integer=True, minimum=2)
        grid = np.linspace(data[:, j].min(), data[:, j].max(), pts)
    else:
        grid = vec(Grid, "Grid")
    out = np.empty(grid.size)
    for i, g in enumerate(grid):
        trial = data.copy()
        trial[:, j] = g
        out[i] = _predict(predfun, trial).mean()
    return out, grid


def shapley(predfun, X, query, *, NumPermutations=200, seed=None):
    """Shapley values of one query point against a background sample.

    A coalition S of predictors takes the query's values while the remaining predictors are drawn from the rows of the background matrix X; the coalition value is the mean prediction. With at most 10 predictors all coalitions are enumerated (exact values); otherwise NumPermutations random predictor orderings are averaged. Returns (phi, baseline) where baseline is the mean background prediction and sum(phi) = f(query) - baseline.

    Example: shapley(lambda Z: 3 * Z[:, 0] - Z[:, 1], [[0, 0], [1, 2], [2, 4], [3, 6]], [2, 1])
    """
    data = mat(X, "X", 1)
    q = vec(query, "query")
    p = data.shape[1]
    if q.size != p:
        raise ValueError("query must have one entry per column of X")

    def value(mask):
        trial = np.where(mask[None, :], q[None, :], data)
        return float(_predict(predfun, trial).mean())

    baseline = value(np.zeros(p, bool))
    phi = np.zeros(p)
    if p <= 10:
        cache = {}

        def v(subset):
            if subset not in cache:
                mask = np.zeros(p, bool)
                mask[list(subset)] = True
                cache[subset] = value(mask)
            return cache[subset]

        fact = [math.factorial(i) for i in range(p + 1)]
        for j in range(p):
            others = [i for i in range(p) if i != j]
            for size in range(p):
                weight = fact[size] * fact[p - size - 1] / fact[p]
                for s in itertools.combinations(others, size):
                    phi[j] += weight * (v(tuple(sorted(s + (j,)))) - v(s))
    else:
        rng = rng_for(seed)
        count = scalar(NumPermutations, "NumPermutations", integer=True, positive=True)
        for _ in range(count):
            mask = np.zeros(p, bool)
            previous = baseline
            for j in rng.permutation(p):
                mask[j] = True
                current = value(mask)
                phi[j] += current - previous
                previous = current
        phi /= count
    return phi, baseline


# ------------------------------------------------------------------ fairness

def fairnessMetrics(y, predicted, sensitive, *, ReferenceGroup=None, PositiveClass=1):
    """Group fairness measures for binary predictions.

    y holds true labels, predicted the predicted labels and sensitive the group of each observation. For each group the positive prediction rate, true positive rate, false positive rate, positive predictive value and accuracy are reported. Against ReferenceGroup (default: the first group in sorted order) the dict also holds StatisticalParityDifference (rate difference), DisparateImpact (rate ratio), EqualOpportunityDifference (true-positive-rate difference) and AverageAbsoluteOddsDifference (mean absolute difference of false- and true-positive rates). Undefined ratios are None.

    Example: fairnessMetrics([1, 0, 1, 0, 1, 1, 0, 0], [1, 0, 0, 0, 1, 1, 1, 0], ["a", "a", "a", "a", "b", "b", "b", "b"])
    """
    t, p, g = (np.asarray(v).ravel() for v in (y, predicted, sensitive))
    if not (t.size == p.size == g.size) or t.size == 0:
        raise ValueError("y, predicted and sensitive must be nonempty and equally long")
    groups = np.unique(g)
    if groups.size < 2:
        raise ValueError("At least two groups are required")
    ref = groups[0] if ReferenceGroup is None else ReferenceGroup
    if ref not in groups:
        raise ValueError("ReferenceGroup is not one of the groups")
    pos = PositiveClass

    def rate(a, b):
        return float(a / b) if b > 0 else float("nan")

    rows = {}
    for grp in groups:
        m = g == grp
        tt, pp = t[m] == pos, p[m] == pos
        rows[grp] = {
            "count": int(m.sum()), "rate": rate(pp.sum(), m.sum()), "tpr": rate((tt & pp).sum(), tt.sum()),
            "fpr": rate((~tt & pp).sum(), (~tt).sum()), "ppv": rate((tt & pp).sum(), pp.sum()),
            "acc": rate((tt == pp).sum(), m.sum()),
        }
    r0 = rows[ref]
    spd = [rows[k]["rate"] - r0["rate"] for k in groups]
    di = [rate(rows[k]["rate"], r0["rate"]) if r0["rate"] > 0 else float("nan") for k in groups]
    eod = [rows[k]["tpr"] - r0["tpr"] for k in groups]
    aaod = [0.5 * (abs(rows[k]["fpr"] - r0["fpr"]) + abs(rows[k]["tpr"] - r0["tpr"])) for k in groups]
    return jsonable({
        "Groups": [v.item() if hasattr(v, "item") else v for v in groups],
        "ReferenceGroup": ref.item() if hasattr(ref, "item") else ref,
        "GroupCount": [rows[k]["count"] for k in groups], "PositiveRate": [rows[k]["rate"] for k in groups],
        "TruePositiveRate": [rows[k]["tpr"] for k in groups], "FalsePositiveRate": [rows[k]["fpr"] for k in groups],
        "PositivePredictiveValue": [rows[k]["ppv"] for k in groups], "Accuracy": [rows[k]["acc"] for k in groups],
        "StatisticalParityDifference": spd, "DisparateImpact": di, "EqualOpportunityDifference": eod,
        "AverageAbsoluteOddsDifference": aaod,
    })


def fairnessWeights(sensitive, y):
    """Reweighing weights that remove the dependence between group and label.

    For an observation in group s with label c the weight is P(s)*P(c)/P(s,c), using empirical frequencies, so that a weighted sample treats group and label as independent. Returns one weight per observation.

    Example: fairnessWeights(["a", "a", "a", "b", "b", "b", "b", "a"], [1, 1, 0, 0, 0, 1, 0, 1])
    """
    s, c = np.asarray(sensitive).ravel(), np.asarray(y).ravel()
    if s.size != c.size or s.size == 0:
        raise ValueError("sensitive and y must be nonempty and equally long")
    n = s.size
    w = np.empty(n)
    for grp in np.unique(s):
        for lab in np.unique(c):
            m = (s == grp) & (c == lab)
            if m.any():
                w[m] = (np.sum(s == grp) / n) * (np.sum(c == lab) / n) / (m.sum() / n)
    return w


# ------------------------------------------------------------------ samplers

def _log_density(pdf, logpdf):
    if (pdf is None) == (logpdf is None):
        raise ValueError("Supply exactly one of pdf or logpdf")
    f = pdf if pdf is not None else logpdf
    if not callable(f):
        raise TypeError("pdf and logpdf must be callable")
    if logpdf is not None:
        return lambda x: float(logpdf(x))

    def log_of(x):
        v = float(pdf(x))
        return math.log(v) if v > 0 else -np.inf

    return log_of


def mhsample(start, nsamples, *, pdf=None, logpdf=None, proprnd=None, Width=1.0, Burnin=0, Thin=1, seed=None):
    """Metropolis-Hastings sampling from an unnormalized density.

    start is the initial point (scalar or vector). The target is given by pdf(x) or logpdf(x). Proposals are Gaussian random-walk steps of standard deviation Width, or, with proprnd(x), values returned by that callable (it must be a symmetric proposal). Burnin states are discarded and every Thin-th state is kept. Returns (samples, acceptance) with one row per sample and the overall acceptance rate.

    Example: mhsample(0.0, 200, logpdf=lambda x: -0.5 * (x - 1.0) ** 2, Width=1.5, Burnin=50, seed=1)
    """
    x = vec(start, "start")
    n = scalar(nsamples, "nsamples", integer=True, positive=True)
    burn = scalar(Burnin, "Burnin", integer=True, nonnegative=True)
    thin = scalar(Thin, "Thin", integer=True, positive=True)
    width = scalar(Width, "Width", positive=True)
    log_target = _log_density(pdf, logpdf)
    if proprnd is not None and not callable(proprnd):
        raise TypeError("proprnd must be callable")
    scalar_state = np.asarray(start).ndim == 0
    rng = rng_for(seed)
    current = x.copy()
    lp = log_target(current[0] if scalar_state else current)
    if not np.isfinite(lp):
        raise ValueError("The target density must be positive at start")
    out, accepted, steps = [], 0, 0
    for it in range(burn + n * thin):
        if proprnd is None:
            cand = current + width * rng.standard_normal(current.size)
        else:
            cand = np.asarray(proprnd(current[0] if scalar_state else current), float).ravel()
        lc = log_target(cand[0] if scalar_state else cand)
        steps += 1
        if np.log(rng.random()) < lc - lp:
            current, lp = cand, lc
            accepted += 1
        if it >= burn and (it - burn) % thin == thin - 1:
            out.append(current.copy())
    return np.array(out), accepted / steps


def slicesample(initial, nsamples, *, pdf=None, logpdf=None, Width=10.0, Burnin=0, Thin=1, seed=None):
    """Slice sampling (coordinate-wise stepping out and shrinkage) from an unnormalized density.

    initial is the starting point; the target is pdf(x) or logpdf(x). Width is the initial bracket size, scalar or one per coordinate. Burnin sweeps are discarded and every Thin-th sweep is kept. Returns (samples, evaluations) with the number of density evaluations as the second output.

    Example: slicesample(0.0, 200, logpdf=lambda x: -0.5 * x ** 2, Width=3, Burnin=20, seed=1)
    """
    x0 = vec(initial, "initial")
    n = scalar(nsamples, "nsamples", integer=True, positive=True)
    burn = scalar(Burnin, "Burnin", integer=True, nonnegative=True)
    thin = scalar(Thin, "Thin", integer=True, positive=True)
    width = np.broadcast_to(vec(Width, "Width"), x0.shape).astype(float)
    if np.any(width <= 0):
        raise ValueError("Width must be positive")
    log_target = _log_density(pdf, logpdf)
    scalar_state = np.asarray(initial).ndim == 0
    count = [0]

    def lt(v):
        count[0] += 1
        return log_target(v[0] if scalar_state else v)

    rng = rng_for(seed)
    x = x0.copy()
    if not np.isfinite(lt(x)):
        raise ValueError("The target density must be positive at initial")
    out = []
    for it in range(burn + n * thin):
        for j in range(x.size):
            level = lt(x) + math.log(rng.random())
            left = x[j] - width[j] * rng.random()
            right = left + width[j]
            for _ in range(200):
                trial = x.copy()
                trial[j] = left
                if lt(trial) <= level:
                    break
                left -= width[j]
            for _ in range(200):
                trial = x.copy()
                trial[j] = right
                if lt(trial) <= level:
                    break
                right += width[j]
            while True:
                cand = x.copy()
                cand[j] = rng.uniform(left, right)
                if lt(cand) > level:
                    x = cand
                    break
                if cand[j] < x[j]:
                    left = cand[j]
                else:
                    right = cand[j]
        if it >= burn and (it - burn) % thin == thin - 1:
            out.append(x.copy())
    return np.array(out), count[0]


# ------------------------------------------------------------------ quasi-random points

def _first_primes(d):
    primes, c = [], 2
    while len(primes) < d:
        if all(c % p for p in primes if p * p <= c):
            primes.append(c)
        c += 1
    return primes


def haltonset(d, n, *, Skip=0, Leap=0):
    """First n points of the Halton sequence in d dimensions (unscrambled, van der Corput in successive prime bases).

    Skip drops that many leading points and Leap keeps every (Leap+1)-th point afterwards. With Skip 0 the first point is the origin. Returns an n-by-d array in [0, 1).

    Example: haltonset(2, 5, Skip=1)
    """
    dim = scalar(d, "d", integer=True, positive=True)
    count = scalar(n, "n", integer=True, positive=True)
    skip = scalar(Skip, "Skip", integer=True, nonnegative=True)
    leap = scalar(Leap, "Leap", integer=True, nonnegative=True)
    if dim > 500:
        raise ValueError("d must not exceed 500")
    index = skip + np.arange(count, dtype=np.int64) * (leap + 1)
    out = np.zeros((count, dim))
    for col, base in enumerate(_first_primes(dim)):
        f = 1.0 / base
        k = index.copy()
        value = np.zeros(count)
        while np.any(k > 0):
            value += f * (k % base)
            k //= base
            f /= base
        out[:, col] = value
    return out


def sobolset(d, n, *, Skip=0, Leap=0, Scramble=False, seed=None):
    """First n points of a Sobol low-discrepancy sequence in d dimensions.

    Skip drops leading points and Leap keeps every (Leap+1)-th point. Scramble applies a random digital shift (seeded by seed). Without scrambling the first point is the origin. Returns an n-by-d array in [0, 1).

    Example: sobolset(2, 4)
    """
    dim = scalar(d, "d", integer=True, positive=True)
    count = scalar(n, "n", integer=True, positive=True)
    skip = scalar(Skip, "Skip", integer=True, nonnegative=True)
    leap = scalar(Leap, "Leap", integer=True, nonnegative=True)
    if dim > 21201:
        raise ValueError("d must not exceed 21201")
    engine = qmc.Sobol(dim, scramble=bool(Scramble), seed=None if seed is None else int(seed))
    if skip:
        engine.fast_forward(skip)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pts = engine.random(count * (leap + 1))
    return pts[:: leap + 1][:count]


# ------------------------------------------------------------------ design and partitions

def randomizeRunOrder(design, *, seed=None):
    """Shuffle the run order (rows) of an experimental design.

    Returns (shuffled, order) where order holds the 1-based original row index of each shuffled row.

    Example: randomizeRunOrder([[-1, -1], [1, -1], [-1, 1], [1, 1]], seed=3)
    """
    d = mat(design, "design")
    order = rng_for(seed).permutation(d.shape[0])
    return d[order], order + 1


def tspartition(N, Method, value=None, *, TestSize=1, TrainSize=None):
    """Time-ordered training and test index sets for N observations.

    Method 'Holdout': value is the test share (0 < value < 1) or a test count (integer >= 1); the last observations form the test set. 'ExpandingWindow': value is the number of consecutive test blocks of TestSize observations ending at N (default 5); each training set holds everything before its block. 'SlidingWindow': like the expanding form but training sets keep a fixed length TrainSize (default: N - value*TestSize). Returns a dict with Method, NumObservations, NumTestSets, TestSize, TrainSize, Training and Test (lists of 1-based index lists).

    Example: tspartition(10, "ExpandingWindow", 3, TestSize=2)
    """
    n = scalar(N, "N", integer=True, minimum=2)
    method = str(Method).lower()
    if method == "holdout":
        v = 0.2 if value is None else scalar(value, "value", positive=True)
        m = int(round(v * n)) if v < 1 else int(v)
        if v >= 1 and v != int(v):
            raise ValueError("A holdout count must be an integer")
        if m < 1 or m >= n:
            raise ValueError("The holdout must leave at least one training and one test observation")
        blocks = [(0, n - m, n - m, n)]
    elif method in ("expandingwindow", "slidingwindow"):
        k = 5 if value is None else scalar(value, "value", integer=True, positive=True)
        ts = scalar(TestSize, "TestSize", integer=True, positive=True)
        first = n - k * ts
        if first < 1:
            raise ValueError("Too few observations for the requested test blocks")
        if method == "slidingwindow":
            tr = first if TrainSize is None else scalar(TrainSize, "TrainSize", integer=True, positive=True)
            if tr > first:
                raise ValueError("TrainSize exceeds the observations before the first test block")
        blocks = []
        for i in range(k):
            start = first + i * ts
            lo = 0 if method == "expandingwindow" else start - tr
            blocks.append((lo, start, start, start + ts))
    else:
        raise ValueError("Method must be 'Holdout', 'ExpandingWindow' or 'SlidingWindow'")
    training = [list(range(a + 1, b + 1)) for a, b, _, _ in blocks]
    test = [list(range(c + 1, d + 1)) for _, _, c, d in blocks]
    return {"Method": {"holdout": "Holdout", "expandingwindow": "ExpandingWindow", "slidingwindow": "SlidingWindow"}[method],
            "NumObservations": n, "NumTestSets": len(blocks), "TestSize": [len(t) for t in test],
            "TrainSize": [len(t) for t in training], "Training": training, "Test": test}
