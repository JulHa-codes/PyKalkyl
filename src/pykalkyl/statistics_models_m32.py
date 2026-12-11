"""M32 model-fitting statistics: n-way ANOVA, multivariate regression, robust covariance."""

import itertools
import math

import numpy as np
from scipy import stats

from .statistical_learning import _outputs


def _num(value, label):
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise TypeError(f"{label} must be real numeric")
    return array.astype(float)


# ---------------------------------------------------------------- anovan

def _effect_columns(labels):
    levels = sorted(set(labels.tolist()))
    if len(levels) < 2:
        raise ValueError("Every grouping variable needs at least two levels")
    codes = np.array([levels.index(v) for v in labels.tolist()])
    cols = np.zeros((labels.size, len(levels) - 1))
    for j in range(len(levels) - 1):
        cols[:, j] = (codes == j).astype(float) - (codes == len(levels) - 1).astype(float)
    return cols


def _terms_for(model, k):
    if isinstance(model, str):
        key = model.lower()
        order = {"linear": 1, "interaction": 2, "full": k}.get(key)
        if order is None:
            raise ValueError("Model must be 'linear', 'interaction', 'full', or an integer order")
    else:
        order = int(model)
        if order < 1:
            raise ValueError("Model order must be at least 1")
    order = min(order, k)
    return [c for r in range(1, order + 1) for c in itertools.combinations(range(k), r)]


def _rss(design, y):
    if design.shape[1] == 0:
        return float(np.sum(y**2)), 0
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    r = y - design @ beta
    return float(r @ r), int(rank)


def anovan(y, group, Model="linear", SSType=3, VarNames=None, nargout=1):
    """Multi-factor analysis of variance for categorical factors.

    p = anovan(y, {g1, g2}); [p, tbl, stats, terms] = anovan(y, {g1, g2}, Model="interaction", SSType=2, nargout=4).
    Sum-to-zero coding; SSType 1, 2 or 3 (default 3); Model linear, interaction, full or an interaction order. Rows with NaN in y or the groups are dropped. tbl is a dict of columns (Source, SumSq, df, MeanSq, F, Prob) with Error and Total rows last; terms is a 0/1 matrix, one row per term. Fixed effects and continuous predictors are the only supported case.

    Example: anovan([1.0, 1.2, 2.1, 2.3, 3.2, 3.0, 1.1, 1.4, 2.0, 2.6, 3.1, 3.4], [[1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3], [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2]])
    """
    y = _num(y, "Y").ravel()
    if not isinstance(group, (list, tuple)):
        group = [np.asarray(group)[:, j] for j in range(np.asarray(group).shape[1])] if np.asarray(group).ndim == 2 else [group]
    if not group:
        raise ValueError("At least one grouping variable is required")
    labels = []
    for g in group:
        g = np.asarray(g).ravel()
        if g.size != y.size:
            raise ValueError("Each grouping variable must match Y in length")
        labels.append(g)
    keep = ~np.isnan(y)
    for g in labels:
        if g.dtype.kind == "f":
            keep &= ~np.isnan(g)
    y = y[keep]
    labels = [g[keep] for g in labels]
    k = len(labels)
    n = y.size
    names = [f"X{i + 1}" for i in range(k)] if VarNames is None else list(VarNames)
    if len(names) != k:
        raise ValueError("VarNames must have one name per factor")
    main = [_effect_columns(g) for g in labels]
    terms = _terms_for(Model, k)
    blocks = []
    for term in terms:
        cols = main[term[0]]
        for t in term[1:]:
            cols = np.column_stack([cols[:, i] * main[t][:, j] for i in range(cols.shape[1]) for j in range(main[t].shape[1])])
        blocks.append(cols)
    one = np.ones((n, 1))

    def design(indices):
        return np.hstack([one] + [blocks[i] for i in indices]) if indices else one

    all_idx = list(range(len(terms)))
    full_rss, full_rank = _rss(design(all_idx), y)
    df_err = n - full_rank
    if df_err <= 0:
        raise ValueError("No residual degrees of freedom: more parameters than observations")
    ss, df = [], []
    for i, term in enumerate(terms):
        if SSType == 3:
            ref = [j for j in all_idx if j != i]
            r0, rk0 = _rss(design(ref), y)
            r1, rk1 = full_rss, full_rank
        elif SSType == 2:
            ref = [j for j in all_idx if not set(term) <= set(terms[j])]
            r0, rk0 = _rss(design(ref), y)
            r1, rk1 = _rss(design(ref + [i]), y)
        elif SSType == 1:
            ref = all_idx[:i]
            r0, rk0 = _rss(design(ref), y)
            r1, rk1 = _rss(design(ref + [i]), y)
        else:
            raise ValueError("SSType must be 1, 2 or 3")
        ss.append(r0 - r1)
        df.append(rk1 - rk0)
    ss, df = np.array(ss), np.array(df, dtype=float)
    ms = ss / np.where(df > 0, df, np.nan)
    mse = full_rss / df_err
    F = ms / mse
    p = stats.f.sf(F, df, df_err)
    p = np.where(df > 0, p, np.nan)
    if not np.all(np.isfinite(p)):
        raise ValueError("Some terms are not estimable from these data")
    sources = ["*".join(names[i] for i in t) for t in terms] + ["Error", "Total"]
    total = float(np.sum((y - y.mean()) ** 2))
    table = {
        "Source": sources,
        "SumSq": np.append(ss, [full_rss, total]),
        "df": np.append(df, [df_err, n - 1.0]),
        "MeanSq": np.append(ms, [mse, np.nan]).tolist(),
        "F": np.append(F, [np.nan, np.nan]).tolist(),
        "Prob": np.append(p, [np.nan, np.nan]).tolist(),
    }
    for key in ("MeanSq", "F", "Prob"):
        table[key] = [None if not np.isfinite(v) else float(v) for v in table[key]]
    beta, *_ = np.linalg.lstsq(design(all_idx), y, rcond=None)
    info = {"coeffs": beta, "resid": y - design(all_idx) @ beta}
    term_matrix = np.zeros((len(terms), k))
    for i, t in enumerate(terms):
        term_matrix[i, list(t)] = 1
    return _outputs(nargout, p.reshape(-1, 1), table, info, term_matrix)


# ---------------------------------------------------------------- mvregress

def _is_cell(X):
    return isinstance(X, (list, tuple)) and len(X) > 0 and np.ndim(X[0]) == 2


def _designs(X, n, d):
    if _is_cell(X):
        mats = [_num(m, "X") for m in X]
        if len(mats) == 1:
            mats = mats * n
        if len(mats) != n or any(m.ndim != 2 or m.shape[0] != d for m in mats):
            raise ValueError("A cell X needs one d-by-K matrix, or n of them")
        k = mats[0].shape[1]
        if any(m.shape[1] != k for m in mats):
            raise ValueError("All design matrices need the same number of columns")
        return mats, None
    X = _num(X, "X")
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[0] != n:
        raise ValueError("X and Y need the same number of rows")
    p = X.shape[1]
    if d == 1:
        return [row.reshape(1, p) for row in X], None
    eye = np.eye(d)
    return [np.kron(eye, row.reshape(1, p)) for row in X], p


def _observed_loglik(designs, Y, beta, Sigma):
    total = 0.0
    for Xi, yi in zip(designs, Y):
        o = ~np.isnan(yi)
        if not o.any():
            continue
        S = Sigma[np.ix_(o, o)]
        r = yi[o] - Xi[o] @ beta
        sign, logdet = np.linalg.slogdet(S)
        total += -0.5 * (o.sum() * math.log(2 * math.pi) + logdet + r @ np.linalg.solve(S, r))
    return total


def _information(designs, Y, Sigma):
    k = designs[0].shape[1]
    info = np.zeros((k, k))
    for Xi, yi in zip(designs, Y):
        o = ~np.isnan(yi)
        if o.any():
            Xo = Xi[o]
            info += Xo.T @ np.linalg.solve(Sigma[np.ix_(o, o)], Xo)
    return info


def _fit(designs, Y, diagonal, maxiter, tolbeta, tolobj):
    n, d = Y.shape
    k = designs[0].shape[1]
    complete = ~np.isnan(Y).any(axis=1)
    if complete.sum() == 0:
        raise ValueError("At least one complete response row is needed")
    Sigma = np.eye(d)
    beta = np.zeros(k)
    # starting values from complete rows by ordinary least squares
    A = np.vstack([designs[i] for i in np.flatnonzero(complete)])
    b = np.concatenate([Y[i] for i in np.flatnonzero(complete)])
    beta = np.linalg.lstsq(A, b, rcond=None)[0]
    res = Y[complete] - np.array([designs[i] @ beta for i in np.flatnonzero(complete)])
    Sigma = res.T @ res / max(complete.sum(), 1) + 1e-10 * np.eye(d)
    if diagonal:
        Sigma = np.diag(np.diag(Sigma))
    last = -np.inf
    for _ in range(maxiter):
        filled = np.empty_like(Y)
        extra = np.zeros((d, d))
        for i in range(n):
            yi = Y[i]
            mu = designs[i] @ beta
            o = ~np.isnan(yi)
            filled[i] = yi
            if (~o).any():
                if o.any():
                    Soo = Sigma[np.ix_(o, o)]
                    Smo = Sigma[np.ix_(~o, o)]
                    gain = np.linalg.solve(Soo, Smo.T).T
                    filled[i, ~o] = mu[~o] + gain @ (yi[o] - mu[o])
                    cond = Sigma[np.ix_(~o, ~o)] - gain @ Smo.T
                else:
                    filled[i, ~o] = mu[~o]
                    cond = Sigma[np.ix_(~o, ~o)]
                block = np.zeros((d, d))
                block[np.ix_(~o, ~o)] = cond
                extra += block
        inv = np.linalg.inv(Sigma)
        lhs = sum(Xi.T @ inv @ Xi for Xi in designs)
        rhs = sum(Xi.T @ inv @ yi for Xi, yi in zip(designs, filled))
        new_beta = np.linalg.solve(lhs, rhs)
        E = filled - np.array([Xi @ new_beta for Xi in designs])
        new_sigma = (E.T @ E + extra) / n
        if diagonal:
            new_sigma = np.diag(np.diag(new_sigma))
        ll = _observed_loglik(designs, Y, new_beta, new_sigma)
        change = np.linalg.norm(new_beta - beta) / (np.linalg.norm(new_beta) + 1e-300) / math.sqrt(k) if k else 0
        beta, Sigma = new_beta, new_sigma
        if change < tolbeta and abs(ll - last) < tolobj * (abs(ll) + 1):
            last = ll
            break
        last = ll
    return beta, Sigma, E, last


def mvregress(X, Y, CovType="full", MaxIter=100, TolBeta=None, TolObj=None, nargout=1):
    """Multivariate normal regression by maximum likelihood (ECM for missing responses).

    beta = mvregress(X, Y); [beta, Sigma, E, CovB, logL] = mvregress(X, Y, nargout=5); X may be n-by-p (beta is p-by-d) or a list of d-by-K design matrices (beta is K-by-1).
    NaN in Y are imputed by their conditional expectation and rows with NaN in X are dropped. Sigma is the ML estimate (divisor n). CovB is the inverse expected information of the observed responses (no separate Hessian variant). CovType "diagonal" fits only the variances.

    Example: mvregress([[1, 0.2], [1, 0.9], [1, 1.7], [1, 2.4], [1, 3.1]], [[1.1, 2.0], [1.9, 2.9], [3.2, 4.3], [3.8, 5.1], [5.2, 6.4]])
    """
    Y = _num(Y, "Y")
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    if Y.ndim != 2:
        raise ValueError("Y must be a matrix")
    n, d = Y.shape
    designs, p = _designs(X, n, d)
    bad = np.array([np.isnan(m).any() for m in designs])
    if bad.any():
        designs = [m for m, b in zip(designs, bad) if not b]
        Y = Y[~bad]
        n = Y.shape[0]
    if CovType not in ("full", "diagonal"):
        raise ValueError("CovType must be 'full' or 'diagonal'")
    tb = math.sqrt(np.finfo(float).eps) if TolBeta is None else float(TolBeta)
    to = np.finfo(float).eps ** 0.75 if TolObj is None else float(TolObj)
    beta, Sigma, E, ll = _fit(designs, Y, CovType == "diagonal", int(MaxIter), tb, to)
    covb = np.linalg.inv(_information(designs, Y, Sigma))
    out_beta = beta.reshape(d, p).T if p is not None else beta.reshape(-1, 1)
    return _outputs(nargout, out_beta, Sigma, E, covb, float(ll))


def _vech_cov(Sigma, n):
    d = Sigma.shape[0]
    pairs = [(i, j) for j in range(d) for i in range(j, d)]
    cov = np.empty((len(pairs), len(pairs)))
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            cov[a, b] = (Sigma[i, k] * Sigma[j, l] + Sigma[i, l] * Sigma[j, k]) / n
    return cov


def mvregresslike(X, Y, b, SIGMA, alg="mvn", Type="hessian", Format="beta", nargout=1):
    """Negative log-likelihood and coefficient covariance of a multivariate normal regression.

    nlogL = mvregresslike(X, Y, b, SIGMA, "mvn"); [nlogL, COVB] = mvregresslike(X, Y, b, SIGMA, "ecm", "fisher", "full", nargout=2).
    X is n-by-p (d = 1) or a list of d-by-p designs, b a coefficient column and SIGMA the d-by-d covariance. Algorithm "mvn" drops rows with NaN in Y; "ecm"/"cwls" keep their observed parts. COVB is the inverse expected information for both Type values; Format "full" appends the normal-theory covariance of the lower-triangular entries of SIGMA.

    Example: mvregresslike([[1, 0.5], [1, 1.5], [1, 2.5], [1, 3.5]], [[1.0], [2.1], [2.9], [4.2]], [0.1, 1.0], [[0.05]], "mvn")
    """
    Y = _num(Y, "Y")
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    n, d = Y.shape
    if _is_cell(X):
        designs, _ = _designs(X, n, d)
    else:
        Xm = _num(X, "X")
        if d != 1:
            raise ValueError("Use a list of design matrices when d > 1")
        designs, _ = _designs(Xm, n, 1)
    beta = _num(b, "b").ravel()
    Sigma = _num(SIGMA, "SIGMA")
    if Sigma.shape != (d, d) or not np.allclose(Sigma, Sigma.T):
        raise ValueError("SIGMA must be a symmetric d-by-d matrix")
    if beta.size != designs[0].shape[1]:
        raise ValueError("b must have one entry per design column")
    if not isinstance(alg, str) or alg.lower() not in ("mvn", "ecm", "cwls"):
        raise ValueError("alg must be 'mvn', 'ecm' or 'cwls'")
    if Type not in ("hessian", "fisher") or Format not in ("beta", "full"):
        raise ValueError("Type must be 'hessian' or 'fisher'; Format 'beta' or 'full'")
    if alg.lower() == "mvn":
        keep = ~np.isnan(Y).any(axis=1)
        designs = [m for m, k in zip(designs, keep) if k]
        Y = Y[keep]
    if np.linalg.eigvalsh(Sigma).min() <= 0:
        raise ValueError("SIGMA must be positive definite")
    nll = -_observed_loglik(designs, Y, beta, Sigma)
    covb = np.linalg.inv(_information(designs, Y, Sigma))
    if Format == "full":
        vech = _vech_cov(Sigma, Y.shape[0])
        size = covb.shape[0] + vech.shape[0]
        full = np.zeros((size, size))
        full[:covb.shape[0], :covb.shape[0]] = covb
        full[covb.shape[0]:, covb.shape[0]:] = vech
        covb = full
    return _outputs(nargout, float(nll), covb)


# ---------------------------------------------------------------- robustcov

def _mcd_stats(x, idx):
    sub = x[idx]
    mu = sub.mean(axis=0)
    cov = np.atleast_2d(np.cov(sub, rowvar=False, bias=True))
    return mu, cov


def _dist2(x, mu, cov):
    c = cov + 1e-12 * np.eye(cov.shape[0]) * max(np.trace(cov), 1e-12)
    diff = x - mu
    return np.einsum("ij,ij->i", diff @ np.linalg.inv(c), diff)


def robustcov(x, OutlierFraction=0.5, Method="fmcd", NumTrials=500, seed=0, nargout=1):
    """Minimum covariance determinant estimate of location and scatter (FAST-MCD style).

    sig = robustcov(x); [sig, mu, mah, outliers, s] = robustcov(x, OutlierFraction=0.25, nargout=5).
    Random elemental starts with concentration steps (seeded, NumTrials of them); sig carries the normal-consistency factor and no small-sample correction or reweighting. mah are robust distances, outliers flag distances above sqrt(chi2inv(0.975, p)). Approximate relative to the reference implementation; only Method "fmcd".

    Example: robustcov([[1.0, 2.1], [2.0, 3.9], [3.0, 6.2], [4.0, 7.8], [5.0, 10.1], [6.0, 12.2], [30.0, -5.0], [7.0, 13.8]])
    """
    x = _num(x, "X")
    if x.ndim != 2:
        raise ValueError("X must be a matrix")
    x = x[~np.isnan(x).any(axis=1)]
    n, p = x.shape
    if not isinstance(Method, str) or Method.lower() != "fmcd":
        raise ValueError("Only Method 'fmcd' is supported")
    of = float(OutlierFraction)
    if not 0 <= of <= 0.5:
        raise ValueError("OutlierFraction must lie in [0, 0.5]")
    if n <= p + 1:
        raise ValueError("More observations than variables plus one are required")
    h0 = (n + p + 1) // 2
    h = int(2 * h0 - n + 2 * (n - h0) * (1 - of))
    h = min(max(h, h0 if of == 0.5 else p + 1), n)
    rng = np.random.default_rng(seed)

    def csteps(mu, cov, steps):
        for _ in range(steps):
            idx = np.argsort(_dist2(x, mu, cov))[:h]
            mu, cov = _mcd_stats(x, idx)
        return mu, cov

    candidates = []
    for _ in range(int(NumTrials)):
        subset = rng.choice(n, size=p + 1, replace=False)
        mu, cov = _mcd_stats(x, subset)
        if np.linalg.matrix_rank(cov) < p:
            extra = rng.permutation(n)
            for j in extra:
                if j in subset:
                    continue
                subset = np.append(subset, j)
                mu, cov = _mcd_stats(x, subset)
                if np.linalg.matrix_rank(cov) == p:
                    break
        mu, cov = csteps(mu, cov, 2)
        det = np.linalg.slogdet(cov + 1e-12 * np.eye(p))[1]
        candidates.append((det, mu, cov))
    candidates.sort(key=lambda t: t[0])
    best = None
    for _, mu, cov in candidates[:10]:
        prev = np.inf
        for _ in range(100):
            idx = np.argsort(_dist2(x, mu, cov))[:h]
            mu, cov = _mcd_stats(x, idx)
            det = np.linalg.slogdet(cov + 1e-12 * np.eye(p))[1]
            if abs(prev - det) < 1e-12:
                break
            prev = det
        if best is None or det < best[0]:
            best = (det, mu, cov, idx)
    _, mu, cov, idx = best
    alpha = h / n
    factor = alpha / stats.chi2.cdf(stats.chi2.ppf(alpha, p), p + 2)
    sig = cov * factor
    mah = np.sqrt(_dist2(x, mu, sig))
    outliers = (mah > math.sqrt(stats.chi2.ppf(0.975, p))).astype(float)
    info = {"Method": "fmcd", "h": h, "Ind": np.sort(idx) + 1}
    return _outputs(nargout, sig, mu.reshape(1, -1), mah.reshape(1, -1), outliers.reshape(1, -1), info)


def numeric_stats_m32_models_groups():
    return {"Statistical models": (anovan, mvregress, mvregresslike, robustcov)}
