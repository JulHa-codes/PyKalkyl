"""M28 classification, survival, experimental design, tests and clustering commands."""

import numpy as np
from scipy import optimize, special, stats
from scipy.spatial.distance import cdist

from .catalog import _integer
from .statistical_experimental_design import fullfact, x2fx as _x2fx
from .statistical_hidden_markov import _symbols
from .statistical_learning import _outputs, kmeans
from .statistics_reg_m28 import _mat, _rng, _xy


def x2fx(X, model):
    if isinstance(model, str) and model.lower() == "interaction":
        model = "interactions"
    return _x2fx(X, model)


def _labels(group, n, label="group"):
    values = list(np.asarray(group, dtype=object).ravel()) if not isinstance(group, np.ndarray) else list(group.ravel())
    if len(values) != n:
        raise ValueError(f"{label} must have one entry per observation")
    classes = sorted(set(values))
    index = {c: i for i, c in enumerate(classes)}
    return np.array([index[v] for v in values]), classes


# ----------------------------------------------------------------- classify

def classify(sample, training, group, type="linear", prior="empirical", *, nargout=1):
    """Discriminant analysis classification.

    class = classify(sample, training, group); [class, err, posterior, logp] = classify(sample, training, group, "quadratic", "uniform", nargout=4).
    type: linear, quadratic, diaglinear, diagquadratic, mahalanobis. prior: 'empirical', 'uniform' or a vector in sorted class order.
    err is the resubstitution error rate on training. For mahalanobis, class minimizes the Mahalanobis distance (priors ignored) and posterior is the normalized exp(-d^2/2).

    Example: classify([[1, 1], [8, 8]], [[0, 0], [1, 2], [2, 1], [8, 9], [9, 8], [9, 9]], [1, 1, 1, 2, 2, 2])
    """
    T = _mat(training, "training")
    S = _mat(sample, "sample")
    if S.shape[1] != T.shape[1]:
        raise ValueError("sample and training must have the same number of columns")
    g, classes = _labels(group, len(T), "group")
    k = len(classes)
    kind = str(type).lower()
    if kind not in ("linear", "quadratic", "diaglinear", "diagquadratic", "mahalanobis"):
        raise ValueError("Unsupported discriminant type")
    p = T.shape[1]
    counts = np.bincount(g, minlength=k)
    if (counts < 2).any() and kind in ("quadratic", "mahalanobis", "diagquadratic"):
        raise ValueError("Each group needs at least two observations")
    if isinstance(prior, str):
        if prior.lower() == "empirical":
            pri = counts / counts.sum()
        elif prior.lower() == "uniform":
            pri = np.full(k, 1 / k)
        else:
            raise ValueError("prior must be 'empirical', 'uniform' or a vector")
    else:
        pri = np.asarray(prior, float).ravel()
        if pri.size != k or (pri < 0).any() or not np.isclose(pri.sum(), 1):
            raise ValueError("prior must be a probability vector with one entry per group")
    means = np.array([T[g == c].mean(axis=0) for c in range(k)])
    covs = [np.cov(T[g == c], rowvar=False).reshape(p, p) for c in range(k)]
    pooled = sum((counts[c] - 1) * covs[c] for c in range(k)) / max(len(T) - k, 1)
    if kind in ("diaglinear", "diagquadratic"):
        covs = [np.diag(np.diag(c)) for c in covs]
        pooled = np.diag(np.diag(pooled))

    def log_density(X):
        out = np.zeros((len(X), k))
        for c in range(k):
            cov = pooled if kind in ("linear", "diaglinear") else covs[c]
            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0:
                raise ValueError("Covariance matrix is not positive definite")
            diff = X - means[c]
            out[:, c] = -0.5 * (np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff) + logdet + p * np.log(2 * np.pi))
        return out

    def predict(X):
        ld = log_density(X)
        if kind == "mahalanobis":
            d2 = -2 * ld - np.array([np.linalg.slogdet(covs[c])[1] + p * np.log(2 * np.pi) for c in range(k)])
            post = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / 2)
            post /= post.sum(axis=1, keepdims=True)
            return np.argmin(d2, axis=1), post, special.logsumexp(ld + np.log(np.maximum(pri, 1e-300)), axis=1)
        joint = ld + np.log(np.maximum(pri, 1e-300))
        logp = special.logsumexp(joint, axis=1)
        return np.argmax(joint, axis=1), np.exp(joint - logp[:, None]), logp

    pred, post, logp = predict(S)
    err = float(np.mean(predict(T)[0] != g))
    out = np.array(classes, dtype=object)[pred]
    if all(isinstance(c, (int, float, np.integer, np.floating)) for c in classes):
        out = out.astype(float) if any(isinstance(c, (float, np.floating)) for c in classes) else out.astype(int)
    return _outputs(nargout, out.reshape(-1, 1), err, post, logp.reshape(-1, 1))


# ------------------------------------------------------------------- mnrfit

def mnrfit(X, Y, *, Model="nominal", nargout=1):
    """Multinomial (nominal or ordinal logistic) regression.

    B = mnrfit(X, Y); [B, dev, stats] = mnrfit(X, Y, Model="ordinal", nargout=3).
    Y holds category numbers 1..k or an n-by-k count matrix. Nominal B is (p+1)-by-(k-1) (log odds against the last category, intercept first row).
    Ordinal B is a (k-1+p)-vector: k-1 cumulative-logit intercepts followed by common slopes (logit P(Y<=j) = a_j + x*b).
    dev is the deviance; stats is a dict with beta, dfe, se, covb, t and p (se from the numerical observed information). Interactions are not supported.

    Example: mnrfit([[1], [2], [3], [4], [5], [6], [7], [8]], [1, 1, 2, 1, 2, 3, 2, 3])
    """
    X = _mat(X, "X")
    n, p = X.shape
    Y = np.asarray(Y, float)
    if Y.ndim == 1 or Y.shape[1] == 1:
        lab = Y.ravel().astype(int)
        if len(lab) != n or lab.min() < 1:
            raise ValueError("Y must hold one positive integer category per row of X")
        k = lab.max()
        counts = np.eye(k)[lab - 1]
    else:
        counts = Y
        if counts.shape[0] != n or (counts < 0).any():
            raise ValueError("Y count matrix must be nonnegative with one row per observation")
        k = counts.shape[1]
    if k < 2:
        raise ValueError("Need at least two categories")
    model = str(Model).lower()
    if model not in ("nominal", "ordinal"):
        raise ValueError("Model must be 'nominal' or 'ordinal'")
    A = np.hstack([np.ones((n, 1)), X])
    if model == "nominal":
        def probs(theta):
            B = theta.reshape(p + 1, k - 1)
            eta = np.hstack([A @ B, np.zeros((n, 1))])
            return special.softmax(eta, axis=1)
        start = np.zeros((p + 1) * (k - 1))
    else:
        def probs(theta):
            a, b = theta[:k - 1], theta[k - 1:]
            cum = special.expit(a[None, :] + (X @ b)[:, None])
            cum = np.hstack([np.zeros((n, 1)), cum, np.ones((n, 1))])
            return np.maximum(np.diff(cum, axis=1), 1e-300)
        tot = counts.sum(axis=0).cumsum()[:-1] / counts.sum()
        start = np.concatenate([special.logit(np.clip(tot, 1e-3, 1 - 1e-3)), np.zeros(p)])

    def nll(theta):
        pr = probs(theta)
        return -np.sum(counts * np.log(np.maximum(pr, 1e-300)))

    res = optimize.minimize(nll, start, method="BFGS", options={"gtol": 1e-9, "maxiter": 5000})
    res = optimize.minimize(nll, res.x, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000}) \
        if not res.success and res.fun > 1e-6 else res
    theta = res.x
    sat = -np.sum(special.xlogy(counts, counts / np.maximum(counts.sum(axis=1, keepdims=True), 1e-300)))
    dev = 2 * (res.fun - sat)
    m = theta.size
    H = np.zeros((m, m))
    for i in range(m):
        h = 1e-4 * max(abs(theta[i]), 1)
        for j in range(i, m):
            hj = 1e-4 * max(abs(theta[j]), 1)
            ei, ej = np.eye(m)[i] * h, np.eye(m)[j] * hj
            H[i, j] = H[j, i] = (nll(theta + ei + ej) - nll(theta + ei - ej) - nll(theta - ei + ej) + nll(theta - ei - ej)) / (4 * h * hj)
    covb = np.linalg.pinv(H)
    se = np.sqrt(np.maximum(np.diag(covb), 0))
    B = theta.reshape(p + 1, k - 1) if model == "nominal" else theta.reshape(-1, 1)
    se_out = se.reshape(p + 1, k - 1) if model == "nominal" else se.reshape(-1, 1)
    dfe = float(n * (k - 1) - m)
    t = B / se_out
    st = {"beta": theta.reshape(-1, 1), "dfe": dfe, "se": se_out, "covb": covb, "t": t, "p": 2 * stats.norm.sf(np.abs(t))}
    return _outputs(nargout, B, dev, st)


# ------------------------------------------------------------------ coxphfit

def coxphfit(X, T, *, Censoring=None, Baseline=None, nargout=1):
    """Cox proportional hazards regression (Breslow handling of ties).

    b = coxphfit(X, T); [b, logl, H, stats] = coxphfit(X, T, Censoring=c, nargout=4).
    Censoring is 1 for censored times. H is a two-column matrix [cumulative baseline hazard, time] at distinct event times evaluated at Baseline
    (default mean(X)). stats is a dict with beta, se, z and p. Frequency, Efron ties and strata are not supported.

    Example: coxphfit([[1], [0], [1], [0], [1], [0], [0], [1]], [2, 5, 8, 3, 4, 9, 7, 1], Censoring=[0, 0, 0, 1, 0, 0, 0, 0])
    """
    X = _mat(X, "X")
    n, p = X.shape
    T = np.asarray(T, float).ravel()
    if T.size != n or (T < 0).any() or not np.isfinite(T).all():
        raise ValueError("T must hold one nonnegative time per observation")
    cens = np.zeros(n, bool) if Censoring is None else np.asarray(Censoring, bool).ravel()
    if cens.size != n:
        raise ValueError("Censoring must have one entry per observation")
    event = ~cens
    if not event.any():
        raise ValueError("At least one uncensored observation is required")
    base = X.mean(axis=0) if Baseline is None else np.asarray(Baseline, float).ravel()
    Xc = X - base
    times = np.unique(T[event])
    risk = [T >= t for t in times]
    dsets = [event & (T == t) for t in times]

    def lik(b, need_hess=True):
        eta = Xc @ b
        shift = eta.max()
        e = np.exp(eta - shift)
        ll, grad, hess = 0.0, np.zeros(p), np.zeros((p, p))
        for r, d in zip(risk, dsets):
            s0 = e[r].sum()
            s1 = e[r] @ Xc[r]
            m = d.sum()
            ll += eta[d].sum() - m * (np.log(s0) + shift)
            grad += Xc[d].sum(axis=0) - m * s1 / s0
            if need_hess:
                s2 = (Xc[r] * e[r, None]).T @ Xc[r]
                hess -= m * (s2 / s0 - np.outer(s1, s1) / s0 ** 2)
        return ll, grad, hess

    b = np.zeros(p)
    ll, grad, hess = lik(b)
    for _ in range(100):
        try:
            step = np.linalg.solve(-hess, grad)
        except np.linalg.LinAlgError:
            raise ValueError("Singular information matrix in coxphfit") from None
        scale = 1.0
        while scale > 1e-10:
            new_ll, g2, h2 = lik(b + scale * step)
            if new_ll >= ll - 1e-12:
                break
            scale /= 2
        b = b + scale * step
        done = abs(new_ll - ll) < 1e-12 * (1 + abs(ll)) and np.max(np.abs(scale * step)) < 1e-9
        ll, grad, hess = new_ll, g2, h2
        if done:
            break
    cov = np.linalg.inv(-hess)
    se = np.sqrt(np.diag(cov))
    z = b / se
    eta = Xc @ b
    e = np.exp(eta)
    increments = np.array([d.sum() / e[r].sum() for r, d in zip(risk, dsets)])
    H = np.column_stack([np.cumsum(increments), times])
    st = {"beta": b.reshape(-1, 1), "se": se.reshape(-1, 1), "z": z.reshape(-1, 1),
          "p": (2 * stats.norm.sf(np.abs(z))).reshape(-1, 1)}
    return _outputs(nargout, b.reshape(-1, 1), ll, H, st)


# ------------------------------------------------------------------- manova1

def manova1(X, group, alpha=0.05, *, nargout=1):
    """One-way multivariate analysis of variance.

    d = manova1(X, group); [d, p, stats] = manova1(X, group, 0.05, nargout=3).
    d estimates the dimension of the space containing the group means. p holds the sequential Wilks lambda p-values. stats is a dict with
    lambda, chisq, chisqdf, eigenval, eigenvec (scaled to unit pooled within-group variance), canon, mdist, gmdist and gnames.

    Example: manova1([[1, 2], [2, 3], [3, 3], [6, 7], [7, 8], [8, 9]], [1, 1, 1, 2, 2, 2], nargout=2)
    """
    X = _mat(X, "X")
    n, p = X.shape
    g, names = _labels(group, n)
    k = len(names)
    if k < 2 or n <= k + p - 1:
        raise ValueError("Need at least two groups and more observations than groups plus variables")
    mean = X.mean(axis=0)
    W = np.zeros((p, p)); B = np.zeros((p, p))
    gm = np.zeros((k, p))
    for c in range(k):
        Xi = X[g == c]
        gm[c] = Xi.mean(axis=0)
        W += (Xi - gm[c]).T @ (Xi - gm[c])
        B += len(Xi) * np.outer(gm[c] - mean, gm[c] - mean)
    w, v = np.linalg.eig(np.linalg.solve(W, B))
    order = np.argsort(-w.real)
    r = min(k - 1, p)
    eig = np.maximum(w.real[order][:r], 0)
    vec = v.real[:, order][:, :r]
    scale = np.sqrt(np.einsum("ij,jk,ki->i", vec.T, W / (n - k), vec))
    vec = vec / scale
    lam = np.array([np.prod(1 / (1 + eig[i:])) for i in range(r)])
    chisq = -(n - 1 - (p + k) / 2) * np.log(lam)
    df = np.array([(p - i) * (k - 1 - i) for i in range(r)], float)
    pv = stats.chi2.sf(chisq, df)
    d = int(next((i for i in range(r) if pv[i] > alpha), r))
    pooled = np.linalg.inv(W / (n - k))
    diff = X[:, None, :] - gm[None]
    mdist = np.einsum("ngi,ij,ngj->ng", diff, pooled, diff)[np.arange(n), g]
    gd = gm[:, None, :] - gm[None]
    gmdist = np.einsum("abi,ij,abj->ab", gd, pooled, gd)
    st = {"W": W, "B": B, "T": W + B, "dfW": float(n - k), "dfB": float(k - 1), "dfT": float(n - 1),
          "lambda": lam.reshape(-1, 1), "chisq": chisq.reshape(-1, 1), "chisqdf": df.reshape(-1, 1),
          "eigenval": eig.reshape(-1, 1), "eigenvec": vec, "canon": (X - mean) @ vec, "mdist": mdist.reshape(-1, 1),
          "gmdist": gmdist, "gnames": [str(c) for c in names]}
    return _outputs(nargout, d, pv.reshape(-1, 1), st)


# ---------------------------------------------------------------- sampsizepwr

def _power(test, p0, p1, n, alpha, tail, ratio):
    if test in ("z", "t", "t2"):
        sigma = p0[1]
        delta = (p1 - p0[0]) / sigma
        if test == "t2":
            ncp = delta / np.sqrt(1 / n + 1 / (ratio * n))
            df = n + ratio * n - 2
        else:
            ncp = delta * np.sqrt(n)
            df = n - 1
        if test == "z":
            dist = stats.norm(loc=ncp)
            crit = stats.norm.ppf
            upper = lambda c: dist.sf(c)
            lower = lambda c: dist.cdf(-c)
        else:
            crit = lambda q: stats.t.ppf(q, df)
            upper = lambda c: stats.nct.sf(c, df, ncp)
            lower = lambda c: stats.nct.cdf(-c, df, ncp)
        if tail == "both":
            c = crit(1 - alpha / 2)
            return float(upper(c) + lower(c))
        c = crit(1 - alpha)
        return float(upper(c) if tail == "right" else lower(c))
    if test == "var":
        df = n - 1
        v0, v1 = p0[0], p1
        if tail == "both":
            lo, hi = stats.chi2.ppf(alpha / 2, df), stats.chi2.isf(alpha / 2, df)
            return float(stats.chi2.sf(hi * v0 / v1, df) + stats.chi2.cdf(lo * v0 / v1, df))
        if tail == "right":
            return float(stats.chi2.sf(stats.chi2.isf(alpha, df) * v0 / v1, df))
        return float(stats.chi2.cdf(stats.chi2.ppf(alpha, df) * v0 / v1, df))
    n = int(n)
    ks = np.arange(n + 1)
    pm0 = stats.binom.pmf(ks, n, p0)
    if tail == "both":
        pv = np.array([pm0[pm0 <= pm0[k] * (1 + 1e-7)].sum() for k in ks])
    elif tail == "right":
        pv = stats.binom.sf(ks - 1, n, p0)
    else:
        pv = stats.binom.cdf(ks, n, p0)
    return float(stats.binom.pmf(ks, n, p1)[pv <= alpha].sum())


def sampsizepwr(testtype, p0, p1=None, pwr=None, n=None, *, Alpha=0.05, Tail="both", Ratio=1, nargout=1):
    """Sample size and power for z, t, two-sample t, variance and exact binomial tests.

    nout = sampsizepwr("t", [0, 1], 0.5, 0.9); pwr1 = sampsizepwr("t", [0, 1], 0.5, None, 30); p1 = sampsizepwr("z", [0, 1], None, 0.8, 20).
    testtype 'z', 't' (p0 = [mu0 sigma]), 't2' (two-sample, Ratio = n2/n1, returns n1), 'var' (p0 = variance), 'p' (p0 = proportion, exact test).
    Tail 'both', 'right' or 'left'. With power given, nargout=2 also returns the achieved power. Solving for p1 searches on the alternative side
    given by Tail ('left' below p0, otherwise above).

    Example: sampsizepwr("z", [0, 1], 0.5, 0.9, nargout=2)
    """
    test = str(testtype).lower()
    if test not in ("z", "t", "t2", "var", "p"):
        raise ValueError("testtype must be 'z', 't', 't2', 'var' or 'p'")
    tail = str(Tail).lower()
    if tail not in ("both", "left", "right"):
        raise ValueError("Tail must be 'both', 'left' or 'right'")
    if not 0 < Alpha < 1:
        raise ValueError("Alpha must be in (0, 1)")
    p0 = np.atleast_1d(np.asarray(p0, float)).ravel()
    if test in ("z", "t", "t2") and p0.size != 2 or test in ("var", "p") and p0.size != 1:
        raise ValueError("p0 has the wrong number of elements for this test")
    ratio = float(Ratio)
    if sum(v is not None for v in (p1, pwr, n)) != 2:
        raise ValueError("Specify exactly two of p1, power and n")

    def power(pp1, nn):
        return _power(test, p0, pp1, nn, float(Alpha), tail, ratio)

    if pwr is None:
        return float(power(float(p1), _integer(n, 2, "n")))
    pwr = float(pwr)
    if not 0 < pwr < 1:
        raise ValueError("power must be in (0, 1)")
    if p1 is None:
        nn = _integer(n, 2, "n")
        if test == "p":
            lo, hi = (1e-9, p0[0]) if tail == "left" else (p0[0], 1 - 1e-9)
        elif test == "var":
            lo, hi = (1e-9 * p0[0], p0[0]) if tail == "left" else (p0[0], 1e6 * p0[0])
        else:
            base = p0[0]
            lo, hi = (base - 50 * p0[1], base) if tail == "left" else (base, base + 50 * p0[1])
        eps = 1e-9 * max(abs(lo), abs(hi), 1)
        f = lambda v: power(v, nn) - pwr
        a, b = (lo, hi - eps) if tail == "left" else (lo + eps, hi)
        if f(a) * f(b) > 0:
            raise ValueError("Cannot reach the requested power with this n")
        return float(optimize.brentq(f, a, b, xtol=1e-12))
    p1 = float(p1)
    if test == "p":
        for nn in range(2, 20001):
            if power(p1, nn) >= pwr:
                break
        else:
            raise ValueError("Sample size exceeds the search limit")
    else:
        lo, hi = 2, 4
        while power(p1, hi) < pwr:
            hi *= 2
            if hi > 10 ** 9:
                raise ValueError("Sample size exceeds the search limit")
        while lo < hi:
            mid = (lo + hi) // 2
            if power(p1, mid) >= pwr:
                hi = mid
            else:
                lo = mid + 1
        nn = lo
    return _outputs(nargout, nn, power(p1, nn))


def capability(data, specs):
    """Process capability indices for a sample.

    S = capability(data, specs) with specs = [lower, upper]. Returns a dict with mu, sigma (sample std), P, Pl, Pu (normal-model probabilities
    inside, below and above the limits), Cp, Cpl, Cpu and Cpk.

    Example: capability([9.8, 10.1, 10.0, 9.9, 10.2, 10.0], [9.0, 11.0])
    """
    x = np.asarray(data, float).ravel()
    x = x[~np.isnan(x)]
    s = np.asarray(specs, float).ravel()
    if x.size < 2 or s.size != 2 or s[0] >= s[1]:
        raise ValueError("Need at least two observations and specs [lower, upper] with lower < upper")
    mu, sigma = x.mean(), x.std(ddof=1)
    pl, pu = stats.norm.cdf(s[0], mu, sigma), stats.norm.sf(s[1], mu, sigma)
    cpl, cpu = (mu - s[0]) / (3 * sigma), (s[1] - mu) / (3 * sigma)
    return {"mu": mu, "sigma": sigma, "P": 1 - pl - pu, "Pl": pl, "Pu": pu, "Cp": (s[1] - s[0]) / (6 * sigma),
            "Cpl": cpl, "Cpu": cpu, "Cpk": min(cpl, cpu)}


# -------------------------------------------------------- feature selection

def fsrftest(X, y, *, nargout=2):
    """Rank numeric predictors for regression with univariate F-tests.

    [idx, scores] = fsrftest(X, y). Each predictor is regressed alone on y; scores are -log(p) of the F-test. idx is the 1-based
    ranking (descending score). Categorical predictors are not supported.

    Example: fsrftest([[1, 5], [2, 3], [3, 8], [4, 1], [5, 9]], [1.2, 1.9, 3.2, 3.8, 5.1])
    """
    X, y = _xy(X, y)
    n, p = X.shape
    if n < 3:
        raise ValueError("Need at least three observations")
    scores = np.zeros(p)
    sst = ((y - y.mean()) ** 2).sum()
    for j in range(p):
        x = X[:, j] - X[:, j].mean()
        ssx = (x ** 2).sum()
        ssr = (x @ (y - y.mean())) ** 2 / ssx if ssx > 0 else 0.0
        sse = sst - ssr
        pv = 1.0 if ssr == 0 else (0.0 if sse <= 0 else stats.f.sf(ssr / (sse / (n - 2)), 1, n - 2))
        scores[j] = -np.log(pv) if pv > 0 else np.inf
    idx = np.argsort(-scores, kind="stable") + 1
    return _outputs(nargout, idx.reshape(1, -1), scores.reshape(1, -1))


def relieff(X, y, K, *, method="classification", prior="empirical", updates="all", seed=None, nargout=2):
    """ReliefF (classification) and RReliefF (regression) predictor importance.

    [ranks, weights] = relieff(X, y, 10); relieff(X, y, 5, method="regression"). K nearest neighbors per update, uniform neighbor weights,
    L1 distances on range-scaled numeric predictors. updates 'all' or an integer number of random instances (use seed).

    Example: relieff([[1, 5], [1, 2], [2, 8], [8, 1], [9, 9], [9, 3]], [1, 1, 1, 2, 2, 2], 2)
    """
    X = _mat(X, "X")
    n, p = X.shape
    K = _integer(K, 1, "K")
    kind = str(method).lower()
    if kind not in ("classification", "regression"):
        raise ValueError("method must be 'classification' or 'regression'")
    rng_x = X.max(axis=0) - X.min(axis=0)
    rng_x = np.where(rng_x == 0, 1.0, rng_x)
    Z = X / rng_x
    if updates == "all":
        inst = np.arange(n)
    else:
        inst = _rng(seed).choice(n, size=_integer(updates, 1, "updates"), replace=False)
    m = len(inst)
    w = np.zeros(p)
    if kind == "classification":
        g, classes = _labels(y, n, "y")
        c = len(classes)
        counts = np.bincount(g, minlength=c)
        pri = counts / n if str(prior).lower() == "empirical" else np.full(c, 1 / c)
        for i in inst:
            dist = np.abs(Z - Z[i]).sum(axis=1)
            dist[i] = np.inf
            for cls in range(c):
                members = np.where(g == cls)[0]
                members = members[members != i]
                if len(members) == 0:
                    continue
                near = members[np.argsort(dist[members], kind="stable")[:K]]
                diff = np.abs(Z[near] - Z[i]).mean(axis=0)
                if cls == g[i]:
                    w -= diff / m
                else:
                    w += pri[cls] / (1 - pri[g[i]]) * diff / m
    else:
        yv = np.asarray(y, float).ravel()
        if yv.size != n:
            raise ValueError("y must have one entry per observation")
        yr = yv.max() - yv.min() or 1.0
        ndc, nda = 0.0, np.zeros(p)
        ndcda = np.zeros(p)
        for i in inst:
            dist = np.abs(Z - Z[i]).sum(axis=1)
            dist[i] = np.inf
            near = np.argsort(dist, kind="stable")[:K]
            dy = np.abs(yv[near] - yv[i]) / yr
            dx = np.abs(Z[near] - Z[i])
            ndc += dy.mean()
            nda += dx.mean(axis=0)
            ndcda += (dy[:, None] * dx).mean(axis=0)
        w = ndcda / ndc - (nda - ndcda) / (m - ndc)
    ranks = np.argsort(-w, kind="stable") + 1
    return _outputs(nargout, ranks.reshape(1, -1), w.reshape(1, -1))


# --------------------------------------------------------------- tests

def linhyptest(beta, COVB, c=None, H=None, dfe=None, *, nargout=1):
    """Linear hypothesis test H*beta = c.

    p = linhyptest(beta, COVB); [p, t, r] = linhyptest(beta, COVB, c, H, dfe, nargout=3).
    Default c = 0 and H = identity. Without dfe (or dfe = Inf) the statistic t is chi-square with r degrees of freedom; with finite dfe
    t is the F statistic (quadratic form / r) with (r, dfe) degrees of freedom. r is the rank of H.

    Example: linhyptest([1.0, 2.0], [[0.1, 0], [0, 0.2]], [0, 0], [[1, 0], [0, 1]], 20, nargout=3)
    """
    b = np.asarray(beta, float).ravel()
    V = _mat(COVB, "COVB")
    if V.shape != (b.size, b.size):
        raise ValueError("COVB must be p-by-p")
    Hm = np.eye(b.size) if H is None else _mat(H, "H")
    if Hm.shape[1] != b.size:
        raise ValueError("H must have one column per coefficient")
    cv = np.zeros(Hm.shape[0]) if c is None else np.asarray(c, float).ravel()
    if cv.size != Hm.shape[0]:
        raise ValueError("c must have one entry per row of H")
    r = int(np.linalg.matrix_rank(Hm))
    d = Hm @ b - cv
    q = float(d @ np.linalg.pinv(Hm @ V @ Hm.T) @ d)
    if dfe is None or np.isinf(dfe):
        t, pv = q, float(stats.chi2.sf(q, r))
    else:
        t = q / r
        pv = float(stats.f.sf(t, r, dfe))
    return _outputs(nargout, pv, t, r)


def testcholdout(YHat1, YHat2, Y, *, Alpha=0.05, Test="asymptotic", Alternative="unequal", nargout=1):
    """McNemar test comparing the accuracy of two classifiers on held-out data.

    h = testcholdout(YHat1, YHat2, Y); [h, p, e1, e2] = testcholdout(..., Test="exact", Alternative="less", nargout=4).
    Test is 'asymptotic' (chi-square, normal for one-sided), 'exact' or 'midp'. Alternative 'unequal' or one-sided 'greater' (e1 > e2) / 'less'.
    e1 and e2 are misclassification rates. Cost matrices are not supported.

    Example: testcholdout([1, 1, 0, 0, 1, 0, 1, 1], [1, 0, 0, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1, 0, 1], nargout=3)
    """
    a, b, y = (np.asarray(v, dtype=object).ravel() for v in (YHat1, YHat2, Y))
    if not (a.size == b.size == y.size) or a.size == 0:
        raise ValueError("YHat1, YHat2 and Y must have the same nonzero length")
    w1, w2 = a != y, b != y
    n10, n01 = int(np.sum(w1 & ~w2)), int(np.sum(~w1 & w2))
    alt, test = str(Alternative).lower(), str(Test).lower()
    if alt not in ("unequal", "greater", "less") or test not in ("asymptotic", "exact", "midp"):
        raise ValueError("Invalid Test or Alternative")
    m = n10 + n01
    if test == "asymptotic":
        if m == 0:
            p = 1.0
        elif alt == "unequal":
            p = float(stats.chi2.sf((n10 - n01) ** 2 / m, 1))
        else:
            z = (n10 - n01) / np.sqrt(m)
            p = float(stats.norm.sf(z) if alt == "greater" else stats.norm.cdf(z))
    else:
        low = min(n10, n01)
        if alt == "unequal":
            p = min(1.0, 2 * stats.binom.cdf(low, m, 0.5))
            if test == "midp":
                p = max(0.0, p - stats.binom.pmf(low, m, 0.5))
        else:
            k = n10 if alt == "greater" else n01
            p = float(stats.binom.sf(k - 1, m, 0.5))
            if test == "midp":
                p -= 0.5 * stats.binom.pmf(k, m, 0.5)
            p = max(0.0, p)
    return _outputs(nargout, bool(p < Alpha), p, float(w1.mean()), float(w2.mean()))


def swtest(x, alpha=0.05, *, nargout=1):
    """Shapiro-Wilk normality test.

    h = swtest(x); [h, p, swstat] = swtest(x, 0.01, nargout=3). h is True when normality is rejected at level alpha. NaNs are ignored; needs 3 to 5000 values.

    Example: swtest([2.1, 2.5, 1.9, 3.2, 2.8, 2.2, 2.6, 3.0], nargout=3)
    """
    v = np.asarray(x, float).ravel()
    v = v[~np.isnan(v)]
    if not 3 <= v.size <= 5000 or not 0 < alpha < 1:
        raise ValueError("Need 3 to 5000 observations and Alpha in (0, 1)")
    res = stats.shapiro(v)
    return _outputs(nargout, bool(res.pvalue < alpha), float(res.pvalue), float(res.statistic))


def partialcorri(y, x, z=None, *, nargout=1):
    """Partial correlation of each y column with each x column, controlling for the other x columns (and z).

    rho = partialcorri(y, x); [rho, pval] = partialcorri(y, x, z, nargout=2). Rows with NaN are removed. p-values use the t distribution with n-2-k degrees of freedom.

    Example: partialcorri([1, 2, 4, 3, 6, 5], [[1, 2], [2, 1], [3, 5], [4, 3], [5, 6], [6, 4]], nargout=2)
    """
    Y = _mat(y, "y")
    Xm = _mat(x, "x", rows=Y.shape[0])
    Zm = np.zeros((len(Y), 0)) if z is None else _mat(z, "z", rows=len(Y))
    keep = ~np.isnan(np.hstack([Y, Xm, Zm])).any(axis=1)
    Y, Xm, Zm = Y[keep], Xm[keep], Zm[keep]
    n = len(Y)
    rho = np.zeros((Y.shape[1], Xm.shape[1]))
    pval = np.zeros_like(rho)

    def resid(v, C):
        A = np.hstack([np.ones((n, 1)), C])
        return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]

    for j in range(Xm.shape[1]):
        C = np.hstack([np.delete(Xm, j, axis=1), Zm])
        df = n - 2 - C.shape[1]
        if df <= 0:
            raise ValueError("Too few observations for the number of control variables")
        rx = resid(Xm[:, j], C)
        for i in range(Y.shape[1]):
            ry = resid(Y[:, i], C)
            r = float(rx @ ry / np.sqrt((rx @ rx) * (ry @ ry)))
            rho[i, j] = r
            t = r * np.sqrt(df / max(1 - r ** 2, 1e-300))
            pval[i, j] = 2 * stats.t.sf(abs(t), df)
    return _outputs(nargout, rho, pval)


def gctest(Y1, Y2, Y3=None, *, NumLags=1, Constant=True, Alpha=0.05, Test="chi-square", nargout=1):
    """Block-wise Granger causality test.

    h = gctest(Y1, Y2); [h, pValue, stat, cValue] = gctest(Y1, Y2, Y3, NumLags=2, Test="f", nargout=4).
    Null hypothesis: lags of Y1 do not Granger-cause (help predict) Y2, optionally conditioning on Y3. Compares a restricted and an unrestricted
    least squares regression. Test 'chi-square' (default) or 'f'. Inputs are T-by-k matrices.

    Example: gctest([1.0, 3.2, 2.1, 5.4, 3.9, 7.7, 6.1, 8.8, 8.3, 11.0, 9.1, 12.5], [2.0, 1.5, 4.2, 3.1, 6.6, 5.2, 8.1, 7.7, 10.3, 9.0, 11.9, 10.1], nargout=3)
    """
    A = _mat(Y1, "Y1")
    B = _mat(Y2, "Y2", rows=A.shape[0])
    C = None if Y3 is None else _mat(Y3, "Y3", rows=A.shape[0])
    L = _integer(NumLags, 1, "NumLags")
    T = A.shape[0]
    test = str(Test).lower()
    if test not in ("chi-square", "f"):
        raise ValueError("Test must be 'chi-square' or 'f'")

    def lags(M):
        return np.hstack([M[L - i - 1:T - i - 1] for i in range(L)])

    yt = B[L:]
    own = [lags(B)] + ([lags(C)] if C is not None else [])
    restricted = np.hstack(own)
    full = np.hstack([restricted, lags(A)])
    if Constant:
        restricted = np.hstack([np.ones((T - L, 1)), restricted])
        full = np.hstack([np.ones((T - L, 1)), full])
    if full.shape[0] <= full.shape[1]:
        raise ValueError("Too few observations for the requested lags")
    rss = lambda M: (yt - M @ np.linalg.lstsq(M, yt, rcond=None)[0])
    er, eu = rss(restricted), rss(full)
    k = yt.shape[1]
    nlag = full.shape[1] - restricted.shape[1]
    if test == "f":
        # multivariate responses: likelihood-ratio style with det of residual covariances
        dfe = full.shape[0] - full.shape[1]
        if k == 1:
            stat = ((er ** 2).sum() - (eu ** 2).sum()) / nlag / ((eu ** 2).sum() / dfe)
            pv, cv = stats.f.sf(stat, nlag, dfe), stats.f.ppf(1 - Alpha, nlag, dfe)
        else:
            raise ValueError("The F test requires a single response column in Y2")
    else:
        if k == 1:
            stat = (full.shape[0]) * ((er ** 2).sum() - (eu ** 2).sum()) / (eu ** 2).sum()
        else:
            stat = full.shape[0] * (np.linalg.slogdet(er.T @ er)[1] - np.linalg.slogdet(eu.T @ eu)[1])
        dof = nlag * k
        pv, cv = stats.chi2.sf(stat, dof), stats.chi2.ppf(1 - Alpha, dof)
    return _outputs(nargout, bool(pv < Alpha), float(pv), float(stat), float(cv))


# ------------------------------------------------------------ categorical

def onehotencode(A, dim=2, *, ClassNames=None, DataType="double"):
    """One-hot encode categorical labels along a singleton dimension.

    B = onehotencode(["a", "b", "a"], 2) turns a label vector (treated as a column) into an n-by-k indicator matrix with classes in sorted order (or ClassNames order).
    size(A, dim) must be 1. DataType 'double' (default), 'single', 'int8'..'int64', 'uint8'..'uint64' or 'logical'.

    Example: onehotencode(["red", "green", "red", "blue"], 2)
    """
    arr = np.asarray(A, dtype=object)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    dim = _integer(dim, 1, "dim")
    if arr.ndim > 2:
        raise ValueError("A must be a vector or matrix")
    if dim <= arr.ndim and arr.shape[dim - 1] != 1:
        raise ValueError("size(A, dim) must be 1")
    classes = sorted(set(arr.ravel())) if ClassNames is None else list(np.asarray(ClassNames, dtype=object).ravel())
    if len(set(classes)) != len(classes):
        raise ValueError("ClassNames must be unique")
    dtypes = {"logical": bool, "double": float, "single": np.float32}
    for bits in (8, 16, 32, 64):
        dtypes[f"int{bits}"] = getattr(np, f"int{bits}")
        dtypes[f"uint{bits}"] = getattr(np, f"uint{bits}")
    if DataType not in dtypes:
        raise ValueError("Unsupported DataType")
    lookup = {c: i for i, c in enumerate(classes)}
    shape = list(arr.shape) + [1] * max(0, dim - arr.ndim)
    flat = arr.reshape([s for i, s in enumerate(shape) if i != dim - 1])
    out_shape = shape.copy()
    out_shape[dim - 1] = len(classes)
    out = np.zeros(out_shape, dtype=dtypes[DataType])
    idx = np.array([lookup.get(v, -1) for v in flat.ravel()]).reshape(flat.shape)
    moved = np.moveaxis(out, dim - 1, -1)
    for pos in np.ndindex(flat.shape):
        if idx[pos] >= 0:
            moved[pos][idx[pos]] = 1
    return out


def onehotdecode(B, classes, dim=2, *, DataType=None):
    """Decode one-hot (or probability) rows into class labels using the largest entry.

    labels = onehotdecode([[1, 0], [0, 1]], ["a", "b"], 2) returns a column of labels. Rows with no positive entry decode to NaN (numeric) or an empty string.

    Example: onehotdecode([[0.1, 0.9], [0.8, 0.2]], ["no", "yes"], 2)
    """
    M = np.asarray(B, float)
    cls = np.asarray(classes, dtype=object).ravel()
    dim = _integer(dim, 1, "dim")
    if dim > M.ndim or M.shape[dim - 1] != cls.size:
        raise ValueError("size(B, dim) must equal the number of classes")
    best = np.argmax(M, axis=dim - 1)
    top = np.max(M, axis=dim - 1)
    out = cls[best]
    numeric = all(isinstance(c, (int, float, np.integer, np.floating)) for c in cls)
    out = np.where(top > 0, out, np.nan if numeric else "")
    out = np.expand_dims(out, dim - 1)
    return out.astype(float) if numeric else out


# -------------------------------------------------------------- designs

def fracfact(gen):
    """Two-level fractional factorial design from a generator string.

    X = fracfact("a b ab c") builds a -1/+1 design; single letters are basic factors and other words are products of them (a leading '-' flips the sign).
    Rows run through the basic factors with the first one changing slowest; basic factors are sorted alphabetically. The leading '-' is an extension.

    Example: fracfact("a b ab")
    """
    if not isinstance(gen, str) or not gen.split():
        raise ValueError("gen must be a nonempty string of words")
    words = gen.split()
    basic = sorted({w.lstrip("+-") for w in words if len(w.lstrip("+-")) == 1})
    if not basic or any(not w.lstrip("+-").isalpha() or not w.lstrip("+-").islower() for w in words):
        raise ValueError("Words must be lower-case letters with at least one single-letter factor")
    k = len(basic)
    rows = np.array([[1 if (r >> (k - 1 - i)) & 1 else -1 for i in range(k)] for r in range(2 ** k)])
    out = []
    for w in words:
        sign = -1 if w.startswith("-") else 1
        letters = w.lstrip("+-")
        if any(ch not in basic for ch in letters):
            raise ValueError("Every letter must also appear as a single-letter word")
        col = sign * np.prod([rows[:, basic.index(ch)] for ch in letters], axis=0)
        out.append(col)
    return np.column_stack(out).astype(float)


def candgen(nfactors, model="linear", *, nargout=1):
    """Candidate set for D-optimal design.

    dCand = candgen(3, "quadratic"); [dCand, X] = candgen(2, "interaction", nargout=2). Factors take levels -1, 0, 1 for quadratic and
    purequadratic models and -1, 1 otherwise; the first factor varies fastest. X is the model matrix from x2fx.

    Example: candgen(2, "linear")
    """
    nf = _integer(nfactors, 1, "nfactors")
    three = isinstance(model, str) and model.lower() in ("quadratic", "purequadratic")
    levels = 3 if three else 2
    grid = np.asarray(fullfact([levels] * nf)) - 1.0
    if not three:
        grid = grid * 2 - 1
    return _outputs(nargout, grid, np.asarray(x2fx(grid, model)))


def _logdet(M):
    s, ld = np.linalg.slogdet(M.T @ M)
    return ld if s > 0 else -np.inf


def candexch(C, nrows, *, seed=None, MaxIter=10, Tries=10, nargout=1):
    """D-optimal row selection from a candidate model matrix by row exchange.

    rowlist = candexch(C, nrows); returns 1-based indices of the chosen rows of C (C is the model matrix, e.g. from x2fx(candgen(...))).
    Starts from random subsets (Tries restarts, use seed); repeated exchanges maximize det(C(rows,:)'*C(rows,:)) and the best try is kept.

    Example: candexch([[1, -1, -1], [1, 1, -1], [1, -1, 1], [1, 1, 1], [1, 0, 0]], 3, seed=0)
    """
    C = _mat(C, "C")
    nrows = _integer(nrows, 1, "nrows")
    if nrows < C.shape[1]:
        raise ValueError("nrows must be at least the number of model terms")
    g = _rng(seed)
    best_rows, best_val = None, -np.inf
    for _ in range(_integer(Tries, 1, "Tries")):
        rows = list(g.permutation(len(C))[:nrows]) if nrows <= len(C) else list(g.integers(0, len(C), nrows))
        best = _logdet(C[rows])
        for _ in range(100):
            if np.isfinite(best):
                break
            rows = list(g.integers(0, len(C), nrows))
            best = _logdet(C[rows])
        for _ in range(int(MaxIter)):
            improved = False
            for pos in range(nrows):
                current = rows[pos]
                for cand in range(len(C)):
                    rows[pos] = cand
                    val = _logdet(C[rows])
                    if val > best + 1e-10:
                        best, current, improved = val, cand, True
                rows[pos] = current
            if not improved:
                break
        if best > best_val:
            best_val, best_rows = best, list(rows)
    if not np.isfinite(best_val):
        raise ValueError("Could not find a nonsingular design")
    return np.array(best_rows).reshape(-1, 1) + 1


def rowexch(nfactors, nruns, model="linear", *, seed=None, nargout=2):
    """D-optimal design by row exchange over the candgen candidate set.

    [settings, X] = rowexch(2, 4, "linear", seed=0). Returns the design settings (runs-by-factors) and its model matrix.

    Example: rowexch(2, 4, "linear", seed=0, nargout=2)
    """
    cand, Xc = candgen(nfactors, model, nargout=2)
    rows = candexch(Xc, nruns, seed=seed)[:, 0] - 1
    return _outputs(nargout, cand[rows], Xc[rows])


def cordexch(nfactors, nruns, model="linear", *, seed=None, MaxIter=10, nargout=2):
    """D-optimal design by coordinate exchange.

    [settings, X] = cordexch(2, 4, "linear", seed=0). Each coordinate moves among the levels used by candgen (-1/1, or -1/0/1 for quadratic models) to maximize det(X'*X).

    Example: cordexch(2, 4, "linear", seed=1, nargout=2)
    """
    nf, nr = _integer(nfactors, 1, "nfactors"), _integer(nruns, 1, "nruns")
    cand = candgen(nf, model)
    levels = np.unique(cand)
    g = _rng(seed)
    best, D = -np.inf, None
    for _ in range(100):
        D = g.choice(levels, size=(nr, nf))
        best = _logdet(np.asarray(x2fx(D, model)))
        if np.isfinite(best):
            break
    else:
        raise ValueError("Cannot build a nonsingular design; increase nruns")
    for _ in range(int(MaxIter)):
        improved = False
        for i in range(nr):
            for j in range(nf):
                keep = D[i, j]
                for lv in levels:
                    D[i, j] = lv
                    val = _logdet(np.asarray(x2fx(D, model)))
                    if val > best + 1e-10:
                        best, keep, improved = val, lv, True
                D[i, j] = keep
        if not improved:
            break
    return _outputs(nargout, D, np.asarray(x2fx(D, model)))


def daugment(dStart, nAugment, model="linear", *, nargout=2):
    """D-optimal augmentation of an existing design.

    [dAug, X] = daugment(dStart, nAugment, "linear") appends nAugment runs chosen greedily (with exchange) from the candgen set; the original runs are kept first.

    Example: daugment([[-1, -1], [1, 1]], 2, "linear", nargout=2)
    """
    D0 = _mat(dStart, "dStart")
    na = _integer(nAugment, 1, "nAugment")
    cand = candgen(D0.shape[1], model)
    Xc = np.asarray(x2fx(cand, model))
    X0 = np.asarray(x2fx(D0, model))
    chosen = []
    for _ in range(na):
        vals = [_logdet(np.vstack([X0] + [Xc[c] for c in chosen] + [Xc[i]])) for i in range(len(cand))]
        chosen.append(int(np.argmax(vals)))
    for _ in range(10):
        improved = False
        for pos in range(na):
            vals = [_logdet(np.vstack([X0] + [Xc[c] for k, c in enumerate(chosen) if k != pos] + [Xc[i]]))
                    for i in range(len(cand))]
            if max(vals) > _logdet(np.vstack([X0] + [Xc[c] for c in chosen])) + 1e-10:
                chosen[pos] = int(np.argmax(vals))
                improved = True
        if not improved:
            break
    return _outputs(nargout, np.vstack([D0, cand[chosen]]), np.vstack([X0, Xc[chosen]]))


# ------------------------------------------------------- hmm and clustering

def hmmtrain(seqs, TRGUESS, EMITGUESS, *, Tolerance=1e-4, Maxiterations=100, Symbols=None, nargout=2):
    """Baum-Welch estimation of hidden Markov model probabilities.

    [ESTTR, ESTEMIT] = hmmtrain(seqs, TRGUESS, EMITGUESS); seqs is one sequence or a list of sequences. The model starts in state 1 at step 0 (as in hmmdecode).
    Iteration stops when the relative changes in log likelihood, transitions and emissions are all below Tolerance. Rows without observations keep their guess.
    nargout=3 also returns the final log-likelihood. Viterbi training and pseudocounts are not supported.

    Example: hmmtrain([[1, 2, 2, 1, 2, 1, 1, 2, 2, 2]], [[0.5, 0.5], [0.4, 0.6]], [[0.6, 0.4], [0.3, 0.7]])
    """
    tr, em = np.array(TRGUESS, float), np.array(EMITGUESS, float)
    sequences = [seqs] if np.ndim(seqs[0]) == 0 else list(seqs)
    n_states = len(tr)
    last = -np.inf
    for _ in range(_integer(Maxiterations, 1, "Maxiterations")):
        A, E, total = np.zeros_like(tr), np.zeros_like(em), 0.0
        for s in sequences:
            trans, w = _symbols(s, tr, em, Symbols)
            length = w.shape[1]
            if length == 0:
                continue
            alpha = np.zeros((n_states, length)); beta = np.zeros((n_states, length)); scale = np.zeros(length)
            prior = trans[0]
            for t in range(length):
                a = prior * w[:, t]
                scale[t] = a.sum()
                if scale[t] == 0:
                    raise ValueError("A sequence has zero probability under the current model")
                alpha[:, t] = a / scale[t]
                prior = alpha[:, t] @ trans
            beta[:, -1] = 1
            for t in range(length - 2, -1, -1):
                beta[:, t] = trans @ (w[:, t + 1] * beta[:, t + 1]) / scale[t + 1]
            gamma = alpha * beta
            total += np.log(scale).sum()
            A[0] += gamma[:, 0]
            for t in range(length - 1):
                A += alpha[:, t][:, None] * trans * (w[:, t + 1] * beta[:, t + 1])[None, :] / scale[t + 1]
            symbols_idx = _symbols_index(s, em, Symbols)
            for t in range(length):
                E[:, symbols_idx[t]] += gamma[:, t]
        new_tr = np.where(A.sum(axis=1, keepdims=True) > 0, A / np.maximum(A.sum(axis=1, keepdims=True), 1e-300), tr)
        new_em = np.where(E.sum(axis=1, keepdims=True) > 0, E / np.maximum(E.sum(axis=1, keepdims=True), 1e-300), em)
        done = (abs(total - last) <= Tolerance * (1 + abs(total))
                and np.linalg.norm(new_tr - tr) <= Tolerance * (1 + np.linalg.norm(tr))
                and np.linalg.norm(new_em - em) <= Tolerance * (1 + np.linalg.norm(em)))
        tr, em, last = new_tr, new_em, total
        if done:
            break
    return _outputs(nargout, tr, em, last)


def _symbols_index(seq, em, symbols):
    from .statistical_hidden_markov import _alphabet, _indexed_labels, _sequence
    return _indexed_labels(_sequence(seq, "Symbol sequence"), _alphabet(symbols, em.shape[1], "Symbols"), "Symbol sequence")


_PDIST = {"euclidean": "euclidean", "sqeuclidean": "sqeuclidean", "squaredeuclidean": "sqeuclidean",
          "cityblock": "cityblock", "chebychev": "chebyshev", "cosine": "cosine", "correlation": "correlation",
          "hamming": "hamming", "minkowski": "minkowski"}


def kmedoids(X, k, *, Distance="sqeuclidean", seed=None, nargout=1):
    """k-medoids clustering with the PAM algorithm (BUILD initialization, then SWAP).

    idx = kmedoids(X, 2); [idx, C, sumd, D, midx, info] = kmedoids(X, 2, Distance="cityblock", nargout=6).
    Deterministic (the seed argument is accepted for compatibility and unused). Distance: euclidean, sqeuclidean, cityblock, chebychev, cosine, correlation, hamming, minkowski.
    sumd are within-cluster sums of distances; labels start at 1.

    Example: kmedoids([[0], [1], [2], [10], [11], [12]], 2, nargout=5)
    """
    X = _mat(X, "X")
    n = len(X)
    k = _integer(k, 1, "k")
    if k > n:
        raise ValueError("k must not exceed the number of observations")
    metric = _PDIST.get(str(Distance).lower())
    if metric is None:
        raise ValueError("Unsupported Distance")
    Dm = cdist(X, X, metric)
    medoids = [int(np.argmin(Dm.sum(axis=1)))]
    while len(medoids) < k:
        cur = Dm[:, medoids].min(axis=1)
        gain = [np.maximum(cur - Dm[:, j], 0).sum() if j not in medoids else -1 for j in range(n)]
        medoids.append(int(np.argmax(gain)))
    cost = Dm[:, medoids].min(axis=1).sum()
    iterations = 0
    while True:
        iterations += 1
        best = (cost, None)
        for pos in range(k):
            for cand in range(n):
                if cand in medoids:
                    continue
                trial = medoids.copy()
                trial[pos] = cand
                val = Dm[:, trial].min(axis=1).sum()
                if val < best[0] - 1e-12:
                    best = (val, trial)
        if best[1] is None:
            break
        cost, medoids = best
    medoids = sorted(medoids)
    D = Dm[:, medoids]
    assign = np.argmin(D, axis=1)
    sumd = np.array([D[assign == c, c].sum() for c in range(k)])
    info = {"algorithm": "pam", "start": "build", "distance": str(Distance), "iterations": iterations, "bestReplicate": 1}
    return _outputs(nargout, (assign + 1).reshape(-1, 1), X[medoids], sumd.reshape(-1, 1), D,
                    (np.array(medoids) + 1).reshape(-1, 1), info)


def spectralcluster(X, k, *, Distance="euclidean", SimilarityGraph="knn", NumNeighbors=None, KernelScale=1,
                    LaplacianNormalization="randomwalk", seed=None, nargout=1):
    """Spectral clustering of observations.

    idx = spectralcluster(X, 2); [idx, V, D] = spectralcluster(X, 2, SimilarityGraph="fullyconnected", KernelScale=2, seed=0, nargout=3).
    Builds a Gaussian-weighted similarity graph (knn: edge if either point is among the other's NumNeighbors nearest, default max(round(log(n)),1);
    fullyconnected), takes the k smallest eigenvectors of the normalized Laplacian ('randomwalk', 'symmetric', 'none') and clusters rows with kmeans (5 replicates, seed).
    Cluster numbering is arbitrary. V holds the eigenvectors and D the eigenvalues.

    Example: spectralcluster([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]], 2, NumNeighbors=2, seed=0)
    """
    X = _mat(X, "X")
    n = len(X)
    k = _integer(k, 1, "k")
    if k > n:
        raise ValueError("k must not exceed the number of observations")
    metric = _PDIST.get(str(Distance).lower())
    if metric is None:
        raise ValueError("Unsupported Distance")
    dist = cdist(X, X, metric)
    scale = float(KernelScale)
    if scale <= 0:
        raise ValueError("KernelScale must be positive")
    S = np.exp(-(dist ** 2) / (2 * scale ** 2))
    graph = str(SimilarityGraph).lower()
    if graph == "knn":
        nn = max(int(round(np.log(n))), 1) if NumNeighbors is None else _integer(NumNeighbors, 1, "NumNeighbors")
        mask = np.zeros((n, n), bool)
        order = np.argsort(dist + np.diag(np.full(n, np.inf)), axis=1, kind="stable")[:, :nn]
        mask[np.repeat(np.arange(n), order.shape[1]), order.ravel()] = True
        S = np.where(mask | mask.T, S, 0.0)
    elif graph in ("fullyconnected", "fully_connected"):
        S = S.copy()
    else:
        raise ValueError("SimilarityGraph must be 'knn' or 'fullyconnected'")
    np.fill_diagonal(S, 0)
    deg = S.sum(axis=1)
    if (deg <= 0).any():
        raise ValueError("The similarity graph has an isolated point; increase NumNeighbors or KernelScale")
    norm = str(LaplacianNormalization).lower()
    if norm == "none":
        Lm = np.diag(deg) - S
    elif norm == "symmetric":
        d = 1 / np.sqrt(deg)
        Lm = np.eye(n) - d[:, None] * S * d[None, :]
    elif norm == "randomwalk":
        Lm = np.eye(n) - S / deg[:, None]
    else:
        raise ValueError("LaplacianNormalization must be 'randomwalk', 'symmetric' or 'none'")
    if norm == "randomwalk":
        d = 1 / np.sqrt(deg)
        w, v = np.linalg.eigh(np.eye(n) - d[:, None] * S * d[None, :])
        w, v = w[:k], v[:, :k] * d[:, None]
    else:
        w, v = np.linalg.eigh(Lm)
        w, v = w[:k], v[:, :k]
    embed = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300) if norm == "symmetric" else v
    idx = kmeans(embed, k, replicates=5, seed=0 if seed is None else seed)
    return _outputs(nargout, idx, v, w.reshape(-1, 1))


# ------------------------------------------------------------------- misc

def ecdfhist(f, x, m=10, *, nargout=2):
    """Histogram heights computed from an empirical cumulative distribution function.

    [n, xc] = ecdfhist(f, x, 10) with f, x from ecdf. m is a bin count or a vector of bin centers. n are probability densities (bin probability / width) and xc the centers. No plot is drawn.

    Example: ecdfhist([0.25, 0.5, 0.75, 1.0], [1.0, 2.0, 3.0, 4.0], 2, nargout=2)
    """
    F = np.asarray(f, float).ravel()
    x = np.asarray(x, float).ravel()
    if F.size != x.size or F.size < 2:
        raise ValueError("f and x must be vectors of equal length (at least 2)")
    if np.ndim(m) == 0:
        count = _integer(m, 1, "m")
        edges = np.linspace(x.min(), x.max(), count + 1)
        centers = (edges[:-1] + edges[1:]) / 2
    else:
        centers = np.sort(np.asarray(m, float).ravel())
        if centers.size > 1:
            mid = (centers[:-1] + centers[1:]) / 2
            edges = np.concatenate([[centers[0] - (mid[0] - centers[0])], mid, [centers[-1] + (centers[-1] - mid[-1])]])
        else:
            edges = np.array([centers[0] - 0.5, centers[0] + 0.5])
    # right-continuous step function through (x, F), zero before the first point
    def cum(v):
        pos = np.searchsorted(x, v, side="right")
        return np.where(pos == 0, 0.0, F[np.maximum(pos - 1, 0)])
    heights = np.diff(cum(edges)) / np.diff(edges)
    return _outputs(nargout, heights.reshape(-1, 1), centers.reshape(-1, 1))


def normspec(specs, mu=0, sigma=1):
    """Probability that a normal variable falls within specification limits (no plot is drawn).

    p = normspec([lower, upper], mu, sigma); use -Inf or Inf for open limits.

    Example: normspec([-1, 1], 0, 1)
    """
    s = np.asarray(specs, float).ravel()
    if s.size != 2 or s[0] >= s[1]:
        raise ValueError("specs must be [lower, upper] with lower < upper")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return float(stats.norm.cdf(s[1], mu, sigma) - stats.norm.cdf(s[0], mu, sigma))


_REG_STATS = ("beta", "yhat", "r", "mse", "rsquare", "adjrsquare", "tstat", "fstat", "dwstat", "leverage",
              "standres", "studres", "cookd", "covb", "hatmat")


def regstats(y, X, model="linear", whichstats=None):
    """Regression diagnostics for linear models; returns a dict of the requested statistics.

    s = regstats(y, X, "linear", ["beta", "rsquare"]). model 'linear' (intercept + X), 'interaction', 'quadratic', 'purequadratic' via x2fx.
    whichstats from beta, yhat, r, mse, rsquare, adjrsquare, tstat (dict beta/se/t/pval/dfe), fstat (dict sse/ssr/dfe/dfr/f/pval), dwstat, leverage, standres, studres, cookd, covb, hatmat; default all.

    Example: regstats([1.1, 1.9, 3.2, 3.9, 5.1], [1, 2, 3, 4, 5], "linear", ["beta", "rsquare", "mse"])
    """
    Xm = _mat(X, "X")
    y = _mat(y, "y", rows=Xm.shape[0])[:, 0]
    if not (np.isfinite(Xm).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    mode = str(model).lower()
    if mode == "linear":
        A = np.hstack([np.ones((len(y), 1)), Xm])
    elif mode in ("interaction", "quadratic", "purequadratic"):
        A = np.asarray(x2fx(Xm, mode))
    else:
        raise ValueError("Unsupported model")
    want = list(_REG_STATS) if whichstats is None else ([whichstats] if isinstance(whichstats, str) else list(whichstats))
    if any(w not in _REG_STATS for w in want):
        raise ValueError("Unknown statistic requested")
    n, p = A.shape
    if n <= p:
        raise ValueError("Need more observations than coefficients")
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    yhat = A @ beta
    r = y - yhat
    dfe = n - p
    sse = float(r @ r)
    mse = sse / dfe
    pinv = np.linalg.pinv(A.T @ A)
    covb = mse * pinv
    hat = A @ pinv @ A.T
    h = np.diag(hat)
    sst = float(((y - y.mean()) ** 2).sum())
    has_const = bool(np.any(np.all(A == 1, axis=0)))
    ssr = sst - sse
    dfr = p - 1
    se = np.sqrt(np.diag(covb))
    t = beta / se
    out = {
        "beta": beta.reshape(-1, 1), "yhat": yhat.reshape(-1, 1), "r": r.reshape(-1, 1), "mse": mse,
        "rsquare": 1 - sse / sst, "adjrsquare": 1 - (sse / dfe) / (sst / (n - 1)),
        "tstat": {"beta": beta.reshape(-1, 1), "se": se.reshape(-1, 1), "t": t.reshape(-1, 1),
                  "pval": (2 * stats.t.sf(np.abs(t), dfe)).reshape(-1, 1), "dfe": float(dfe)},
        "fstat": {"sse": sse, "ssr": ssr, "dfe": float(dfe), "dfr": float(dfr),
                  "f": (ssr / dfr) / mse if has_const and dfr > 0 else np.nan,
                  "pval": stats.f.sf((ssr / dfr) / mse, dfr, dfe) if has_const and dfr > 0 else np.nan},
        "dwstat": {"dw": float(np.sum(np.diff(r) ** 2) / sse)},
        "leverage": h.reshape(-1, 1), "standres": (r / np.sqrt(mse * (1 - h))).reshape(-1, 1),
        "covb": covb, "hatmat": hat,
    }
    s_i = np.sqrt((sse - r ** 2 / (1 - h)) / (dfe - 1)) if dfe > 1 else np.full(n, np.nan)
    out["studres"] = (r / (s_i * np.sqrt(1 - h))).reshape(-1, 1)
    out["cookd"] = (r ** 2 * h / (p * mse * (1 - h) ** 2)).reshape(-1, 1)
    return {w: out[w] for w in want}


def polyconf(p, x, S, *, alpha=0.05, PredOpt="observation", nargout=1):
    """Confidence intervals for polynomial predictions.

    [y, delta] = polyconf(p, x, S, nargout=2) with S the structure from polyfit (dict with R, df, normr); y +/- delta is a pointwise (1-alpha) interval for a future observation (PredOpt='observation', default) or the fitted curve (PredOpt='curve').

    Example: polyconf([2.0, 1.0], [1, 2, 3], {"R": [[2.0, 3.0], [0.0, 1.0]], "df": 2, "normr": 0.5}, nargout=2)
    """
    coef = np.asarray(p, float).ravel()
    xs = np.asarray(x, float)
    if not isinstance(S, dict) or not {"R", "df", "normr"} <= set(S):
        raise ValueError("S must be a structure with R, df and normr")
    R = np.asarray(S["R"], float)
    deg = coef.size - 1
    if R.shape != (deg + 1, deg + 1):
        raise ValueError("S.R does not match the polynomial order")
    V = np.vander(xs.ravel(), deg + 1)
    y = V @ coef
    L = np.linalg.solve(R.T, V.T).T
    scale = float(S["normr"]) / np.sqrt(float(S["df"]))
    extra = 1.0 if str(PredOpt).lower() == "observation" else 0.0
    if str(PredOpt).lower() not in ("observation", "curve"):
        raise ValueError("PredOpt must be 'observation' or 'curve'")
    se = scale * np.sqrt(extra + (L ** 2).sum(axis=1))
    delta = stats.t.ppf(1 - alpha / 2, float(S["df"])) * se
    return _outputs(nargout, y.reshape(xs.shape), delta.reshape(xs.shape))


def numeric_statistics_ml_m28_groups():
    return {"Statistics": (classify, mnrfit, coxphfit, manova1, sampsizepwr, capability, fsrftest, relieff,
                           linhyptest, testcholdout, swtest, partialcorri, onehotencode, onehotdecode,
                           fracfact, candgen, candexch, rowexch, cordexch, daugment, hmmtrain, kmedoids,
                           spectralcluster, ecdfhist, normspec, regstats, polyconf),
            "Econometrics": (gctest,)}
