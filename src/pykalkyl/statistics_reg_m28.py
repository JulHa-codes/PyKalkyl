"""M28 regression, variable selection and latent-variable commands."""

import re

import numpy as np
from scipy import optimize, special, stats

from .catalog import _integer
from .statistical_learning import _outputs


def _mat(value, label, *, rows=None):
    a = np.asarray(value)
    if a.dtype.kind not in "buif":
        raise TypeError(f"{label} must be a real numeric array")
    a = a.astype(float)
    if a.ndim == 0:
        a = a.reshape(1, 1)
    elif a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"{label} must be a matrix")
    if rows is not None and a.shape[0] != rows:
        raise ValueError(f"{label} must have {rows} rows")
    return a


def _xy(X, y):
    X = _mat(X, "X")
    y = _mat(y, "y", rows=X.shape[0])
    if y.shape[1] != 1:
        raise ValueError("y must be a vector")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    return X, y[:, 0]


def _rng(seed):
    return np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))


# ------------------------------------------------------------------- lasso

def _soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0)


def _lambda_grid(lam, lam_max, num, ratio):
    if lam is not None:
        grid = np.sort(np.atleast_1d(_mat(lam, "Lambda").ravel()))[::-1]
        if (grid < 0).any():
            raise ValueError("Lambda must be nonnegative")
        return grid
    num = _integer(num, 1, "NumLambda")
    if not 0 <= ratio < 1:
        raise ValueError("LambdaRatio must be in [0, 1)")
    if lam_max <= 0:
        return np.zeros(1)
    if num == 1:
        return np.array([lam_max])
    return np.geomspace(lam_max, lam_max * max(ratio, 1e-12), num)


def _prepare(X, standardize):
    mu = X.mean(axis=0)
    sd = X.std(axis=0) if standardize else np.ones(X.shape[1])
    sd = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd, mu, sd


def lasso(X, y, *, Alpha=1, Lambda=None, NumLambda=100, LambdaRatio=1e-4, Standardize=True,
          MaxIter=100000, RelTol=1e-4, nargout=1):
    """Lasso or elastic net regularized least squares by coordinate descent.

    B = lasso(X, y); [B, FitInfo] = lasso(X, y, Alpha=0.5, Lambda=[0.1, 0.01], nargout=2).
    Minimizes 1/(2N)*RSS + Lambda*(Alpha*|b|_1 + (1-Alpha)/2*|b|_2^2) with an unpenalized intercept. B has one column per Lambda
    (descending); FitInfo is a dict with Intercept, Lambda, Alpha, DF and MSE. Cross-validation is not supported.

    Example: lasso([[1, 0], [2, 1], [3, 0], [4, 2], [5, 1]], [1, 2, 3, 5, 5], Lambda=0.1)
    """
    X, y = _xy(X, y)
    n, p = X.shape
    alpha = float(Alpha)
    if not 0 < alpha <= 1:
        raise ValueError("Alpha must be in (0, 1]")
    Z, mu, sd = _prepare(X, Standardize)
    yc = y - y.mean()
    lam_max = np.max(np.abs(Z.T @ yc)) / (n * alpha)
    grid = _lambda_grid(Lambda, lam_max, NumLambda, LambdaRatio)
    beta = np.zeros(p)
    B = np.zeros((p, len(grid)))
    colsq = (Z ** 2).sum(axis=0) / n
    resid = yc.copy()
    for k, lam in enumerate(grid):
        for _ in range(int(MaxIter)):
            change = 0.0
            for j in range(p):
                if colsq[j] == 0:
                    continue
                rho = Z[:, j] @ resid / n + colsq[j] * beta[j]
                new = _soft(rho, lam * alpha) / (colsq[j] + lam * (1 - alpha))
                if new != beta[j]:
                    resid -= Z[:, j] * (new - beta[j])
                    change = max(change, abs(new - beta[j]) * np.sqrt(colsq[j]))
                    beta[j] = new
            if change <= RelTol * 1e-4 * max(np.sqrt(np.mean(yc ** 2)), 1e-12):
                break
        B[:, k] = beta / sd
    intercept = y.mean() - mu @ B
    fitted = X @ B + intercept
    mse = ((y[:, None] - fitted) ** 2).mean(axis=0)
    info = {"Intercept": intercept.reshape(1, -1), "Lambda": grid.reshape(1, -1), "Alpha": alpha,
            "DF": (B != 0).sum(axis=0).reshape(1, -1), "MSE": mse.reshape(1, -1)}
    return _outputs(nargout, B, info)


def _glm_parts(distr):
    if distr == "normal":
        return (lambda eta: eta, lambda mu: np.ones_like(mu),
                lambda y, mu: (y - mu) ** 2)
    if distr == "binomial":
        def dev(y, mu):
            with np.errstate(divide="ignore", invalid="ignore"):
                return 2 * (special.xlogy(y, y / mu) + special.xlogy(1 - y, (1 - y) / (1 - mu)))
        return (lambda eta: special.expit(eta), lambda mu: mu * (1 - mu), dev)
    if distr == "poisson":
        def dev(y, mu):
            return 2 * (special.xlogy(y, y / mu) - (y - mu))
        return (lambda eta: np.exp(np.clip(eta, -30, 30)), lambda mu: mu, dev)
    raise ValueError("Distribution must be 'normal', 'binomial', or 'poisson'")


def lassoglm(X, y, distr="normal", *, Alpha=1, Lambda=None, NumLambda=100, LambdaRatio=1e-4,
             Standardize=True, nargout=1):
    """Lasso or elastic net regularized generalized linear model with canonical link.

    B = lassoglm(X, y, "binomial"); [B, FitInfo] = lassoglm(X, y, "poisson", Lambda=0.05, nargout=2).
    Minimizes Deviance/N + Lambda*(Alpha*|b|_1 + (1-Alpha)/2*|b|_2^2); distr is 'normal', 'binomial' (y in {0,1}) or 'poisson'.
    FitInfo is a dict with Intercept, Lambda, Alpha, DF and Deviance. Cross-validation is not supported.

    Example: lassoglm([[0], [1], [2], [3], [4], [5]], [0, 0, 1, 0, 1, 1], "binomial", Lambda=0.01)
    """
    X, y = _xy(X, y)
    distr = str(distr).lower()
    inverse, variance, deviance = _glm_parts(distr)
    if distr == "binomial" and ((y < 0) | (y > 1)).any():
        raise ValueError("Binomial responses must lie in [0, 1]")
    if distr == "poisson" and (y < 0).any():
        raise ValueError("Poisson responses must be nonnegative")
    n, p = X.shape
    alpha = float(Alpha)
    if not 0 < alpha <= 1:
        raise ValueError("Alpha must be in (0, 1]")
    Z, mu_x, sd = _prepare(X, Standardize)
    lam_max = 2 * np.max(np.abs(Z.T @ (y - y.mean()))) / (n * alpha)
    grid = _lambda_grid(Lambda, lam_max, NumLambda, LambdaRatio)
    b0 = {"normal": y.mean(), "binomial": np.log(y.mean() / (1 - y.mean())) if 0 < y.mean() < 1 else 0.0,
          "poisson": np.log(max(y.mean(), 1e-12))}[distr]
    beta = np.zeros(p)
    B = np.zeros((p, len(grid)))
    icpt = np.zeros(len(grid))
    devs = np.zeros(len(grid))
    for k, lam in enumerate(grid):
        pen = lam / 2.0
        for _ in range(200):
            eta = b0 + Z @ beta
            mu = np.clip(inverse(eta), 1e-10, None) if distr != "normal" else eta
            if distr == "binomial":
                mu = np.clip(mu, 1e-10, 1 - 1e-10)
            w = np.maximum(variance(mu), 1e-10)
            z = eta + (y - mu) / w
            old = np.append(b0, beta)
            for _ in range(500):
                moved = 0.0
                r = z - b0 - Z @ beta
                shift = (w * r).sum() / w.sum()
                b0 += shift
                r -= shift
                for j in range(p):
                    num = (w * Z[:, j] * (r + Z[:, j] * beta[j])).sum() / n
                    den = (w * Z[:, j] ** 2).sum() / n
                    new = _soft(num, pen * alpha) / (den + pen * (1 - alpha)) if den > 0 else 0.0
                    if new != beta[j]:
                        r -= Z[:, j] * (new - beta[j])
                        moved = max(moved, abs(new - beta[j]))
                        beta[j] = new
                if max(moved, abs(shift)) < 1e-12:
                    break
            if np.max(np.abs(np.append(b0, beta) - old)) < 1e-10:
                break
        B[:, k] = beta / sd
        icpt[k] = b0 - mu_x @ B[:, k]
        mu_hat = inverse(b0 + Z @ beta)
        devs[k] = np.nansum(deviance(y, mu_hat))
    info = {"Intercept": icpt.reshape(1, -1), "Lambda": grid.reshape(1, -1), "Alpha": alpha,
            "DF": (B != 0).sum(axis=0).reshape(1, -1), "Deviance": devs.reshape(1, -1)}
    return _outputs(nargout, B, info)


# --------------------------------------------------------------- robustfit

_TUNE = {"bisquare": 4.685, "andrews": 1.339, "cauchy": 2.385, "fair": 1.4, "huber": 1.345,
         "logistic": 1.205, "talwar": 2.795, "welsch": 2.985, "ols": 1.0}


def _weight(name, r):
    a = np.abs(r)
    with np.errstate(all="ignore"):
        return {
            "bisquare": lambda: (a < 1) * (1 - r ** 2) ** 2,
            "andrews": lambda: (a < np.pi) * np.sin(r) / r,
            "cauchy": lambda: 1 / (1 + r ** 2),
            "fair": lambda: 1 / (1 + a),
            "huber": lambda: 1 / np.maximum(1, a),
            "logistic": lambda: np.tanh(r) / r,
            "talwar": lambda: 1.0 * (a < 1),
            "welsch": lambda: np.exp(-r ** 2),
            "ols": lambda: np.ones_like(r),
        }[name]()


def robustfit(X, y, wfun="bisquare", tune=None, const="on", *, nargout=1):
    """Robust linear regression by iteratively reweighted least squares.

    b = robustfit(X, y); [b, stats] = robustfit(X, y, "huber", nargout=2).
    wfun is one of bisquare, andrews, cauchy, fair, huber, logistic, talwar, welsch, ols. const 'on' adds an intercept (first element of b).
    stats is a dict with ols_s, robust_s, mad_s, s, resid, rstud, se, covb, coeffcorr, t, p, w, R, dfe and h. se/covb use s^2*inv(X'WX), an approximation of the exact estimate.

    Example: robustfit([1, 2, 3, 4, 5, 6], [1.1, 2.0, 2.9, 4.2, 5.0, 20.0])
    """
    X = _mat(X, "X")
    y = _mat(y, "y", rows=X.shape[0])[:, 0]
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X and y must be finite")
    name = str(wfun).lower()
    if name not in _TUNE:
        raise ValueError("Unsupported weight function")
    if str(const).lower() not in ("on", "off"):
        raise ValueError("const must be 'on' or 'off'")
    c = _TUNE[name] if tune is None else float(tune)
    A = np.hstack([np.ones((len(y), 1)), X]) if str(const).lower() == "on" else X
    n, p = A.shape
    if n <= p:
        raise ValueError("Need more observations than coefficients")
    Q, R = np.linalg.qr(A)
    h = np.minimum(np.sum(Q ** 2, axis=1), 0.9999)
    adj = 1 / np.sqrt(1 - h)
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    ols_resid = y - A @ b
    ols_s = np.sqrt(np.sum(ols_resid ** 2) / (n - p))
    tiny = np.finfo(float).eps

    def mad_sigma(r):
        rs = np.sort(np.abs(r))
        return max(np.median(rs[p - 1:]) / 0.6745, tiny * 0) if len(rs) >= p else 0.0

    w = np.ones(n)
    s = 0.0
    for _ in range(50):
        previous = b
        r = (y - A @ b) * adj
        s = mad_sigma(y - A @ b)
        s = max(s, 1e-12 * max(1.0, np.abs(y).max()))
        w = _weight(name, r / (s * c))
        sw = np.sqrt(w)
        b = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        if np.all(np.abs(b - previous) <= np.sqrt(tiny) * np.maximum(np.abs(b), np.abs(previous)) + 1e-12):
            break
    resid = y - A @ b
    robust_s = max(s, 0.0)
    mad_s = mad_sigma(resid)
    covb = robust_s ** 2 * np.linalg.inv((A * w[:, None]).T @ A)
    se = np.sqrt(np.diag(covb))
    dfe = n - p
    t = b / se
    st = {"ols_s": ols_s, "robust_s": robust_s, "mad_s": mad_s, "s": robust_s,
          "resid": resid.reshape(-1, 1), "rstud": (resid / (robust_s * np.sqrt(1 - h))).reshape(-1, 1),
          "se": se.reshape(-1, 1), "covb": covb,
          "coeffcorr": covb / np.outer(se, se), "t": t.reshape(-1, 1),
          "p": (2 * stats.t.sf(np.abs(t), dfe)).reshape(-1, 1), "w": w.reshape(-1, 1),
          "R": R, "dfe": float(dfe), "h": h.reshape(-1, 1)}
    return _outputs(nargout, b.reshape(-1, 1), st)


# -------------------------------------------------------------- stepwisefit

def _fit_terms(A, y):
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    return coef, resid, float(resid @ resid)


def stepwisefit(X, y, *, penter=0.05, premove=0.10, inmodel=None, maxiter=np.inf, nargout=1):
    """Stepwise linear regression with F-test entry and removal.

    b = stepwisefit(X, y); [b, se, pval, inmodel, stats, nextstep, history] = stepwisefit(X, y, penter=0.05, premove=0.1, nargout=7).
    An intercept is always included. Each step removes the in-model term with the largest p-value above premove, otherwise adds the
    out-of-model term with the smallest p-value below penter. b, se and pval refer to each term in the final model, or to
    the term as it would enter. stats is a dict with intercept, rmse, df0 and fstat; history has in and rmse per step.

    Example: stepwisefit([[1, 2], [2, 1], [3, 5], [4, 3], [5, 6], [6, 4]], [1, 3, 2, 5, 5, 7])
    """
    X, y = _xy(X, y)
    n, p = X.shape
    if not 0 < penter <= premove <= 1:
        raise ValueError("Require 0 < penter <= premove <= 1")
    inm = np.zeros(p, bool) if inmodel is None else np.asarray(inmodel, bool).ravel().copy()
    if inm.size != p:
        raise ValueError("inmodel must have one entry per column of X")
    ones = np.ones((n, 1))
    history_in, history_rmse = [], []

    def stat_table():
        k = int(inm.sum())
        A = np.hstack([ones, X[:, inm]])
        coef, resid, sse = _fit_terms(A, y)
        dfe = n - k - 1
        pvals = np.full(p, np.nan)
        for j in range(p):
            if inm[j]:
                B = np.hstack([ones, X[:, inm & (np.arange(p) != j)]])
                _, _, sse0 = _fit_terms(B, y)
            else:
                B = np.hstack([A, X[:, [j]]])
                sse0, sse1 = sse, _fit_terms(B, y)[2]
                dfn = n - k - 2
                if dfn <= 0 or sse1 <= 0:
                    pvals[j] = 1.0
                    continue
                pvals[j] = stats.f.sf((sse0 - sse1) / (sse1 / dfn), 1, dfn)
                continue
            pvals[j] = 1.0 if dfe <= 0 or sse <= 0 else stats.f.sf((sse0 - sse) / (sse / dfe), 1, dfe)
        return sse, dfe, pvals

    steps = 0
    while steps < maxiter:
        sse, dfe, pvals = stat_table()
        history_in.append(inm.copy())
        history_rmse.append(np.sqrt(sse / dfe) if dfe > 0 else np.nan)
        out_p = np.where(inm, pvals, -np.inf)
        j = int(np.argmax(out_p))
        if inm.any() and out_p[j] > premove:
            inm[j] = False
        else:
            in_p = np.where(~inm, pvals, np.inf)
            j = int(np.argmin(in_p))
            if (~inm).any() and in_p[j] < penter:
                inm[j] = True
            else:
                break
        steps += 1
    sse, dfe, pvals = stat_table()
    k = int(inm.sum())
    A = np.hstack([ones, X[:, inm]])
    coef, _, _ = _fit_terms(A, y)
    mse = sse / dfe if dfe > 0 else np.nan
    cov = mse * np.linalg.pinv(A.T @ A)
    b = np.zeros(p)
    se = np.full(p, np.nan)
    b[inm] = coef[1:]
    se[inm] = np.sqrt(np.diag(cov))[1:]
    for j in np.where(~inm)[0]:
        B = np.hstack([A, X[:, [j]]])
        c2, _, s2 = _fit_terms(B, y)
        d2 = n - k - 2
        b[j] = c2[-1]
        if d2 > 0:
            se[j] = np.sqrt(s2 / d2 * np.linalg.pinv(B.T @ B)[-1, -1])
    sst = float(np.sum((y - y.mean()) ** 2))
    fstat = ((sst - sse) / k) / (sse / dfe) if k and dfe > 0 and sse > 0 else np.nan
    st = {"intercept": coef[0], "rmse": np.sqrt(mse) if dfe > 0 else np.nan, "df0": float(dfe),
          "fstat": fstat, "pval": stats.f.sf(fstat, k, dfe) if np.isfinite(fstat) else np.nan}
    history = {"in": np.array(history_in).T if history_in else np.zeros((p, 0), bool),
               "rmse": np.array(history_rmse).reshape(1, -1)}
    return _outputs(nargout, b.reshape(-1, 1), se.reshape(-1, 1), pvals.reshape(-1, 1),
                    inm.reshape(1, -1), st, 0, history)


# --------------------------------------------------------------- plsregress

def plsregress(X, Y, ncomp, *, nargout=2):
    """Partial least squares regression using the SIMPLS algorithm.

    [XL, YL] = plsregress(X, Y, ncomp); [XL, YL, XS, YS, BETA, PCTVAR, MSE, stats] = plsregress(X, Y, 3, nargout=8).
    BETA has the intercept in its first row. MSE is the in-sample (not cross-validated) mean squared error for 0..ncomp components.
    stats is a dict with W (weights), T2, Xresiduals and Yresiduals.

    Example: plsregress([[1, 2], [2, 1], [3, 5], [4, 3], [5, 6]], [1, 3, 2, 5, 5], 1, nargout=5)
    """
    X = _mat(X, "X")
    Y = _mat(Y, "Y", rows=X.shape[0])
    n, p = X.shape
    k = _integer(ncomp, 1, "ncomp")
    if k > min(n - 1, p):
        raise ValueError("ncomp must not exceed min(n-1, p)")
    mx, my = X.mean(axis=0), Y.mean(axis=0)
    X0, Y0 = X - mx, Y - my
    S = X0.T @ Y0
    W = np.zeros((p, k)); T = np.zeros((n, k)); XL = np.zeros((p, k)); YL = np.zeros((Y.shape[1], k))
    V = np.zeros((p, k))
    for i in range(k):
        U, _, _ = np.linalg.svd(S, full_matrices=False)
        r = U[:, 0]
        t = X0 @ r
        nt = np.linalg.norm(t)
        t, r = t / nt, r / nt
        loading = X0.T @ t
        q = Y0.T @ t
        W[:, i], T[:, i], XL[:, i], YL[:, i] = r, t, loading, q
        v = loading.copy()
        for _ in range(2):
            v -= V[:, :i] @ (V[:, :i].T @ v)
        v /= np.linalg.norm(v)
        V[:, i] = v
        S = S - np.outer(v, v @ S)
        S -= V[:, :i + 1] @ (V[:, :i + 1].T @ S)
    YS = Y0 @ YL / np.sum(YL ** 2, axis=0)
    beta = W @ YL.T
    BETA = np.vstack([my - mx @ beta, beta])
    ssx, ssy = (X0 ** 2).sum(), (Y0 ** 2).sum()
    pct = np.vstack([np.sum(XL ** 2, axis=0) / ssx, np.sum(YL ** 2, axis=0) / ssy])
    Xres = X0 - T @ XL.T
    Yres = Y0 - T @ YL.T
    mse = np.zeros((2, k + 1))
    mse[0, 0], mse[1, 0] = ssx / (n * p), ssy / (n * Y.shape[1])
    for i in range(1, k + 1):
        mse[0, i] = ((X0 - T[:, :i] @ XL[:, :i].T) ** 2).sum() / (n * p)
        mse[1, i] = ((Y0 - T[:, :i] @ YL[:, :i].T) ** 2).sum() / (n * Y.shape[1])
    st = {"W": W, "T2": np.sum(T ** 2 / np.var(T, axis=0, ddof=1), axis=1, keepdims=True),
          "Xresiduals": Xres, "Yresiduals": Yres}
    return _outputs(nargout, XL, YL, T, YS, BETA, pct, mse, st)


# ------------------------------------------------------------ nnmf / factors

def nnmf(A, k, *, Algorithm="als", Replicates=1, MaxIter=1000, TolFun=1e-4, TolX=1e-4, seed=None, nargout=2):
    """Nonnegative matrix factorization A ~ W*H.

    [W, H] = nnmf(A, k); [W, H, D] = nnmf(A, 2, Algorithm="mult", Replicates=3, seed=1, nargout=3).
    Algorithm is 'als' (default) or 'mult'. D is the root-mean-square residual norm(A-W*H,'fro')/sqrt(n*m). Random
    starts use seed, so results can differ from other implementations.

    Example: nnmf([[1, 2], [2, 4], [3, 6]], 1, seed=0, nargout=3)
    """
    A = _mat(A, "A")
    if (A < 0).any() or not np.isfinite(A).all():
        raise ValueError("A must be finite and nonnegative")
    n, m = A.shape
    k = _integer(k, 1, "k")
    if k > min(n, m):
        raise ValueError("k must not exceed the matrix dimensions")
    alg = str(Algorithm).lower()
    if alg not in ("als", "mult"):
        raise ValueError("Algorithm must be 'als' or 'mult'")
    g = _rng(seed)
    best = None
    scale = np.sqrt(max(A.mean(), 1e-12) / k)
    for _ in range(_integer(Replicates, 1, "Replicates")):
        W, H = g.uniform(size=(n, k)) * scale, g.uniform(size=(k, m)) * scale
        prev = np.inf
        for _ in range(int(MaxIter)):
            if alg == "als":
                H = np.maximum(np.linalg.lstsq(W, A, rcond=None)[0], 0)
                W = np.maximum(np.linalg.lstsq(H.T, A.T, rcond=None)[0].T, 0)
            else:
                H *= (W.T @ A) / np.maximum(W.T @ W @ H, 1e-300)
                W *= (A @ H.T) / np.maximum(W @ H @ H.T, 1e-300)
            d = np.linalg.norm(A - W @ H) / np.sqrt(n * m)
            if prev - d <= TolFun * max(prev, 1e-300) and prev < np.inf:
                break
            prev = d
        d = np.linalg.norm(A - W @ H) / np.sqrt(n * m)
        if best is None or d < best[2]:
            best = (W.copy(), H.copy(), d)
    return _outputs(nargout, *best)


def _orthomax(A, gamma, normalize, reltol, maxit):
    p, m = A.shape
    h = np.sqrt((A ** 2).sum(axis=1)) if normalize else np.ones(p)
    h = np.where(h == 0, 1.0, h)
    L = A / h[:, None]
    T = np.eye(m)
    d = 0.0
    for _ in range(int(maxit)):
        B = L @ T
        G = L.T @ (B ** 3 - gamma / p * B @ np.diag((B ** 2).sum(axis=0)))
        U, s, Vt = np.linalg.svd(G)
        T = U @ Vt
        if s.sum() < d * (1 + reltol):
            break
        d = s.sum()
    return (L @ T) * h[:, None], T


def rotatefactors(A, *, Method="varimax", Normalize="on", Reltol=1e-6, Maxit=250, Power=4, Coeff=1, nargout=1):
    """Rotate factor loadings with orthomax-family methods or promax.

    B = rotatefactors(A); [B, T] = rotatefactors(A, Method="quartimax", nargout=2) with B = A*T for orthogonal methods.
    Method: varimax, quartimax, equamax, parsimax, orthomax (Coeff), promax (Power; oblique, B = A*T).

    Example: rotatefactors([[0.8, 0.3], [0.7, 0.4], [0.2, 0.9], [0.3, 0.8]], nargout=2)
    """
    A = _mat(A, "A")
    p, m = A.shape
    if m < 2:
        return _outputs(nargout, A, np.eye(m))
    norm = str(Normalize).lower() == "on"
    method = str(Method).lower()
    gam = {"varimax": 1.0, "quartimax": 0.0, "equamax": m / 2, "parsimax": p * (m - 1) / (p + m - 2),
           "orthomax": float(Coeff), "promax": 1.0}
    if method not in gam:
        raise ValueError("Unsupported rotation method")
    B, T = _orthomax(A, gam[method], norm, Reltol, Maxit)
    if method == "promax":
        Q = B * np.abs(B) ** (float(Power) - 1)
        U = np.linalg.solve(B.T @ B, B.T @ Q)
        U = U * np.sqrt(np.diag(np.linalg.inv(U.T @ U)))
        T = T @ U
        B = A @ T
    return _outputs(nargout, B, T)


def factoran(X, m, *, rotate="varimax", nargout=1):
    """Maximum likelihood factor analysis of the correlation matrix.

    lambda = factoran(X, m); [lambda, psi, T, stats, F] = factoran(X, 2, rotate="none", nargout=5).
    rotate is 'varimax' (default), 'quartimax', 'equamax', 'parsimax', 'promax' or 'none'. psi holds uniquenesses (bounded below by 0.005),
    T the rotation, stats a dict with loglike, dfe, chisq and p, and F the weighted least squares (Bartlett) scores.

    Example: factoran([[1, 2, 3, 4], [2, 1, 4, 3], [3, 5, 2, 6], [4, 3, 6, 5], [5, 6, 5, 8], [6, 4, 8, 7], [7, 9, 6, 9], [8, 7, 9, 12]], 1, nargout=2)
    """
    X = _mat(X, "X")
    n, d = X.shape
    m = _integer(m, 1, "m")
    dfe = ((d - m) ** 2 - (d + m)) / 2
    if dfe < 0:
        raise ValueError("Too many factors for the number of variables")
    R = np.corrcoef(X, rowvar=False)
    if d == 1:
        raise ValueError("Need at least two variables")
    lo = 0.005

    def loadings(psi):
        s = 1 / np.sqrt(psi)
        w, v = np.linalg.eigh(R * np.outer(s, s))
        order = np.argsort(w)[::-1]
        w, v = w[order], v[:, order]
        L = (np.sqrt(psi)[:, None] * v[:, :m]) * np.sqrt(np.maximum(w[:m] - 1, 0))
        return L, w

    def objective(psi):
        _, w = loadings(psi)
        tail = w[m:]
        return float(np.sum(np.log(tail) - tail) + (d - m))  # negative of the ML discrepancy
    start = (1 - 0.5 * m / d) / np.diag(np.linalg.inv(R))
    res = optimize.minimize(lambda x: -objective(x), np.clip(start, lo, 1), bounds=[(lo, 1)] * d, method="L-BFGS-B")
    psi = res.x
    L, _ = loadings(psi)
    T = np.eye(m)
    method = str(rotate).lower()
    if method != "none" and m > 1:
        L, T = rotatefactors(L, Method=method, nargout=2)
    sign = np.where(L.sum(axis=0) < 0, -1.0, 1.0)
    L = L * sign
    T = T * sign
    fmin = -objective(psi)
    chisq = (n - 1 - (2 * d + 5) / 6 - 2 * m / 3) * fmin
    sig = L @ L.T + np.diag(psi)
    loglike = -(n / 2) * (np.linalg.slogdet(sig)[1] + np.trace(np.linalg.solve(sig, R)) + d * np.log(2 * np.pi))
    st = {"loglike": loglike, "dfe": dfe, "chisq": chisq if dfe > 0 else np.nan,
          "p": stats.chi2.sf(chisq, dfe) if dfe > 0 else np.nan}
    Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    Pi = 1 / psi
    F = Z @ (Pi[:, None] * L) @ np.linalg.inv(L.T @ (Pi[:, None] * L))
    return _outputs(nargout, L, psi.reshape(-1, 1), T, st, F)


def ppca(Y, k, *, Options=None, nargout=1, MaxIter=2000, TolFun=1e-8):
    """Probabilistic principal component analysis by EM, with support for NaN-coded missing values.

    coeff = ppca(Y, k); [coeff, score, pcvar, mu, v, S] = ppca(Y, 2, nargout=6).
    coeff is orthonormal (p-by-k); pcvar are component variances including noise variance v; S is a dict with Recon and RMSResiduals.
    Deterministic start from a PCA of the mean-filled data.

    Example: ppca([[1, 2, 3], [2, 4, 7], [3, 6, 8], [4, 8, 13], [5, 10, 14]], 1, nargout=3)
    """
    Y = _mat(Y, "Y")
    n, p = Y.shape
    k = _integer(k, 1, "k")
    if k > min(n, p) or np.isinf(Y).any():
        raise ValueError("k must not exceed the matrix dimensions; Y must not contain Inf")
    obs = ~np.isnan(Y)
    if (obs.sum(axis=0) == 0).any() or (obs.sum(axis=1) == 0).any():
        raise ValueError("Each row and column needs at least one observed value")
    mu = np.nanmean(Y, axis=0)
    filled = np.where(obs, Y, mu)
    U, s, Vt = np.linalg.svd(filled - mu, full_matrices=False)
    W = Vt[:k].T * (s[:k] / np.sqrt(n)) + 1e-6
    rest = (s[k:] ** 2).sum() / (n * max(p - k, 1)) if p > k else 1e-3
    v = max(rest, 1e-6)
    prev = -np.inf
    for _ in range(int(MaxIter)):
        Ex = np.zeros((n, k)); Exx = np.zeros((n, k, k))
        for i in range(n):
            o = obs[i]
            Wo = W[o]
            Minv = np.linalg.inv(Wo.T @ Wo + v * np.eye(k))
            Ex[i] = Minv @ Wo.T @ (Y[i, o] - mu[o])
            Exx[i] = v * Minv + np.outer(Ex[i], Ex[i])
        Wn = np.zeros_like(W)
        for j in range(p):
            rows = obs[:, j]
            Wn[j] = np.linalg.solve(Exx[rows].sum(axis=0), ((Y[rows, j] - mu[j])[:, None] * Ex[rows]).sum(axis=0))
        vn = 0.0
        for i in range(n):
            o = obs[i]
            r = Y[i, o] - mu[o]
            vn += r @ r - 2 * r @ (Wn[o] @ Ex[i]) + np.trace(Wn[o].T @ Wn[o] @ Exx[i])
        v = max(vn / obs.sum(), 1e-12)
        W = Wn
        ll = -0.5 * obs.sum() * np.log(v)
        ll -= 0.5 * sum(((Y[i, obs[i]] - mu[obs[i]] - W[obs[i]] @ Ex[i]) ** 2).sum() / v for i in range(n))
        if abs(ll - prev) < TolFun * abs(ll):
            break
        prev = ll
    U2, s2, V2t = np.linalg.svd(W, full_matrices=False)
    coeff = U2
    for j in range(k):
        idx = np.argmax(np.abs(coeff[:, j]))
        if coeff[idx, j] < 0:
            coeff[:, j] = -coeff[:, j]
    S2 = np.diag(s2) @ V2t
    score = np.zeros((n, k))
    for i in range(n):
        o = obs[i]
        Wo = W[o]
        z = np.linalg.solve(Wo.T @ Wo + v * np.eye(k), Wo.T @ (Y[i, o] - mu[o]))
        score[i] = coeff.T @ (W @ z)
    pcvar = (s2 ** 2 + v).reshape(-1, 1)
    recon = score @ coeff.T + mu
    rms = np.sqrt(np.mean((Y[obs] - recon[obs]) ** 2))
    return _outputs(nargout, coeff, score, pcvar, mu.reshape(1, -1), v, {"Recon": recon, "RMSResiduals": rms})


# ------------------------------------------------------------------- mdscale

def mdscale(D, p, *, Criterion="stress", MaxIter=500, seed=None, nargout=1):
    """Multidimensional scaling of a dissimilarity matrix or vector.

    Y = mdscale(D, 2); [Y, stress, disparities] = mdscale(D, 2, Criterion="metricstress", nargout=3).
    D is a square symmetric matrix or a pdist-style vector. Criterion 'stress' (default, Kruskal nonmetric) or 'metricstress'.
    Optimized by SMACOF from a classical MDS start, so local minima can differ between solvers; Y is centered.

    Example: mdscale([[0, 3, 4], [3, 0, 5], [4, 5, 0]], 2, Criterion="metricstress", nargout=2)
    """
    D = np.asarray(D, float)
    if D.ndim == 1:
        m = int(round((1 + np.sqrt(1 + 8 * D.size)) / 2))
        if m * (m - 1) // 2 != D.size:
            raise ValueError("D vector length is not valid for pdist output")
        M = np.zeros((m, m))
        M[np.triu_indices(m, 1)] = D
        D = M + M.T
    n = D.shape[0]
    if D.ndim != 2 or D.shape != (n, n) or not np.allclose(D, D.T) or (D < 0).any() or np.diag(D).any():
        raise ValueError("D must be a symmetric, nonnegative matrix with zero diagonal")
    p = _integer(p, 1, "p")
    if p >= n:
        raise ValueError("p must be less than the number of objects")
    crit = str(Criterion).lower()
    if crit not in ("stress", "metricstress"):
        raise ValueError("Criterion must be 'stress' or 'metricstress'")
    J = np.eye(n) - 1 / n
    w, v = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
    order = np.argsort(w)[::-1][:p]
    Y = v[:, order] * np.sqrt(np.maximum(w[order], 1e-12))
    if seed is not None:
        Y = Y + _rng(seed).normal(scale=1e-3 * D.max(), size=Y.shape)
    iu = np.triu_indices(n, 1)
    target = D[iu]
    sortorder = np.argsort(target, kind="stable")

    def dists(Z):
        return np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))

    def disparities(dz):
        if crit == "metricstress":
            return target
        dhat = np.empty_like(target)
        dhat[sortorder] = optimize.isotonic_regression(dz[iu][sortorder], increasing=True).x
        return dhat

    last = np.inf
    for _ in range(int(MaxIter)):
        dz = dists(Y)
        dhat = disparities(dz)
        Dh = np.zeros((n, n))
        Dh[iu] = dhat
        Dh = Dh + Dh.T
        with np.errstate(divide="ignore", invalid="ignore"):
            Bm = np.where(dz > 0, -Dh / dz, 0.0)
        Bm[np.diag_indices(n)] = -Bm.sum(axis=1)
        Y = Bm @ Y / n
        stress = np.sqrt(np.sum((dz[iu] - dhat) ** 2) / np.sum(dz[iu] ** 2))
        if abs(last - stress) < 1e-10:
            break
        last = stress
    Y = Y - Y.mean(axis=0)
    dz = dists(Y)
    dhat = disparities(dz)
    stress = np.sqrt(np.sum((dz[iu] - dhat) ** 2) / np.sum(dz[iu] ** 2))
    if crit == "metricstress":
        stress = np.sqrt(np.sum((dz[iu] - target) ** 2) / np.sum(target ** 2))
    return _outputs(nargout, Y, stress, dhat.reshape(-1, 1))


# ----------------------------------------------------------------- statset

_STATSET = ("Display", "MaxFunEvals", "MaxIter", "TolBnd", "TolFun", "TolX", "GradObj", "Jacobian", "Robust",
            "WgtFun", "Tune", "UseParallel", "UseSubstreams", "Streams", "DerivStep", "FunValCheck", "OutputFcn")


def statset(old=None, **options):
    """Create or update a statistics options structure.

    opts = statset(MaxIter=200, Display="off"); opts = statset(opts, TolX=1e-8). Unset options are None.

    Example: statset(MaxIter=200, Display="off")
    """
    result = {name: None for name in _STATSET}
    if old is not None:
        if not isinstance(old, dict) or not set(old) <= set(_STATSET):
            raise TypeError("The first argument must be an options structure from statset")
        result.update(old)
    lookup = {n.lower(): n for n in _STATSET}
    for key, value in options.items():
        canonical = lookup.get(key.lower())
        if canonical is None:
            raise ValueError(f"Unknown option '{key}'")
        if canonical == "Display" and value not in (None, "off", "iter", "final", "notify"):
            raise ValueError("Display must be 'off', 'iter', 'final', or 'notify'")
        result[canonical] = value
    return result


def statget(options, name, default=None):
    """Read one option from a statset structure, falling back to a default.

    value = statget(statset(MaxIter=200), "MaxIter", 100).

    Example: statget(statset(MaxIter=200), "MaxIter", 100)
    """
    if not isinstance(options, dict):
        raise TypeError("options must be a structure")
    lookup = {n.lower(): n for n in _STATSET}
    canonical = lookup.get(str(name).lower())
    if canonical is None:
        raise ValueError(f"Unknown option '{name}'")
    value = options.get(canonical)
    return default if value is None else value


# --------------------------------------------------------------- nonlinear fit

_HOUGEN_TEXT = None


def _model(modelfun):
    if callable(modelfun):
        return modelfun
    if not isinstance(modelfun, str):
        raise TypeError("modelfun must be a callable or an expression string")
    text = re.sub(r"b\((\d+)\)", lambda m: f"b[{int(m.group(1)) - 1}]", modelfun)
    text = re.sub(r"x\(:,\s*(\d+)\)", lambda m: f"x[:, {int(m.group(1)) - 1}]", text)
    text = text.replace("^", "**").replace(".*", "*").replace("./", "/")
    if not re.fullmatch(r"[\w\s\[\]\(\)\+\-\*/\.,:]*", text):
        raise ValueError("modelfun contains unsupported characters")
    space = {"__builtins__": {}, "exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos, "tan": np.tan,
             "sqrt": np.sqrt, "abs": np.abs, "tanh": np.tanh, "atan": np.arctan, "pi": np.pi}
    code = compile(text, "<modelfun>", "eval")
    if any(name not in space and name not in ("b", "x") for name in code.co_names):
        raise ValueError("modelfun uses an unsupported name")

    def evaluate(b, x):
        return np.asarray(eval(code, space, {"b": b, "x": x}), float)
    return evaluate


def _jacobian(fun, b, x):
    base = fun(b, x).ravel()
    J = np.zeros((base.size, b.size))
    for j in range(b.size):
        step = 1e-6 * max(abs(b[j]), 1e-3)
        e = np.zeros_like(b)
        e[j] = step
        J[:, j] = (fun(b + e, x).ravel() - fun(b - e, x).ravel()) / (2 * step)
    return J


def nlinfit(X, y, modelfun, beta0, *, nargout=1):
    """Nonlinear least squares regression.

    beta = nlinfit(X, y, "b(1)*exp(b(2)*x)", [1, 0.1]); [beta, R, J, CovB, MSE] = nlinfit(..., nargout=5).
    modelfun is an expression string in b(k) and x or x(:,k) (also b[k]/x[:,k]) with exp, log, sin, cos, tan, sqrt, abs, tanh, atan, pi; ^ means power.
    R = y - yhat, J the Jacobian at beta, CovB = MSE*inv(J'J). Uses Levenberg-Marquardt; ErrorModel options are not supported.

    Example: nlinfit([0, 1, 2, 3, 4], [1.0, 2.7, 7.4, 20.1, 54.6], "b(1)*exp(b(2)*x)", [1, 1])
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    b0 = np.asarray(beta0, float).ravel()
    fun = _model(modelfun)
    if X.ndim == 2 and X.shape[1] == 1:
        X = X[:, 0]
    if not (np.isfinite(y).all() and np.isfinite(b0).all()):
        raise ValueError("y and beta0 must be finite")
    if len(y) <= len(b0):
        raise ValueError("Need more observations than parameters")
    sol = optimize.least_squares(lambda b: fun(b, X).ravel() - y, b0, method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14)
    beta = sol.x
    R = y - fun(beta, X).ravel()
    J = _jacobian(fun, beta, X)
    dfe = len(y) - len(beta)
    mse = float(R @ R) / dfe
    cov = mse * np.linalg.pinv(J.T @ J)
    return _outputs(nargout, beta.reshape(-1, 1), R.reshape(-1, 1), J, cov, mse)


def nlparci(beta, resid, *, Jacobian=None, Covar=None, Alpha=0.05):
    """Confidence intervals for nonlinear regression coefficients.

    ci = nlparci(beta, resid, Jacobian=J) or nlparci(beta, resid, Covar=CovB, Alpha=0.05); returns a p-by-2 matrix.
    Uses Wald intervals beta +/- t(1-Alpha/2, n-p)*se.

    Example: nlparci([1.0, 0.5], [0.1, -0.1, 0.05, -0.05], Jacobian=[[1, 0], [1, 1], [1, 2], [1, 3]])
    """
    b = np.asarray(beta, float).ravel()
    r = np.asarray(resid, float).ravel()
    dfe = len(r) - len(b)
    if dfe <= 0:
        raise ValueError("Need more residuals than coefficients")
    if (Jacobian is None) == (Covar is None):
        raise ValueError("Specify exactly one of Jacobian or Covar")
    if Jacobian is not None:
        J = _mat(Jacobian, "Jacobian", rows=len(r))
        cov = float(r @ r) / dfe * np.linalg.inv(J.T @ J)
    else:
        cov = _mat(Covar, "Covar")
    se = np.sqrt(np.diag(cov))
    t = stats.t.ppf(1 - Alpha / 2, dfe)
    return np.column_stack([b - t * se, b + t * se])


def nlpredci(modelfun, x, beta, resid, *, Jacobian=None, Covar=None, Alpha=0.05, PredOpt="curve", nargout=1):
    """Confidence or prediction intervals for nonlinear model predictions.

    ypred = nlpredci("b(1)*exp(b(2)*x)", xnew, beta, resid, Jacobian=J); [ypred, delta] = nlpredci(..., nargout=2).
    PredOpt 'curve' (mean response) or 'observation' (adds MSE). Pointwise Wald intervals ypred +/- delta.

    Example: nlpredci("b(1)+b(2)*x", [1, 2], [1.0, 2.0], [0.1, -0.1, 0.05, -0.05], Jacobian=[[1, 0], [1, 1], [1, 2], [1, 3]], nargout=2)
    """
    fun = _model(modelfun)
    b = np.asarray(beta, float).ravel()
    r = np.asarray(resid, float).ravel()
    xx = np.asarray(x, float)
    dfe = len(r) - len(b)
    if dfe <= 0:
        raise ValueError("Need more residuals than coefficients")
    mse = float(r @ r) / dfe
    if (Jacobian is None) == (Covar is None):
        raise ValueError("Specify exactly one of Jacobian or Covar")
    cov = mse * np.linalg.inv(_mat(Jacobian, "Jacobian", rows=len(r)).T @ _mat(Jacobian, "Jacobian").copy()) \
        if Jacobian is not None else _mat(Covar, "Covar")
    if str(PredOpt).lower() not in ("curve", "observation"):
        raise ValueError("PredOpt must be 'curve' or 'observation'")
    ypred = fun(b, xx).ravel()
    Jx = _jacobian(fun, b, xx)
    var = np.einsum("ij,jk,ik->i", Jx, cov, Jx)
    if str(PredOpt).lower() == "observation":
        var = var + mse
    delta = stats.t.ppf(1 - Alpha / 2, dfe) * np.sqrt(var)
    return _outputs(nargout, ypred.reshape(-1, 1), delta.reshape(-1, 1))


def hougen(beta, x):
    """Hougen-Watson reaction rate model.

    yhat = hougen(beta, x) with beta a 5-vector and x an n-by-3 matrix of partial pressures: (b1*x2 - x3/b5)/(1 + b2*x1 + b3*x2 + b4*x3).

    Example: hougen([1, 0.05, 0.02, 0.1, 2], [[470, 300, 10], [285, 80, 10]])
    """
    b = np.asarray(beta, float).ravel()
    x = _mat(x, "x")
    if b.size != 5 or x.shape[1] != 3:
        raise ValueError("beta must have 5 elements and x 3 columns")
    return ((b[0] * x[:, 1] - x[:, 2] / b[4]) / (1 + b[1] * x[:, 0] + b[2] * x[:, 1] + b[3] * x[:, 2])).reshape(-1, 1)


def numeric_statistics_reg_m28_groups():
    return {"Statistics": (lasso, lassoglm, robustfit, stepwisefit, plsregress, nnmf, rotatefactors, factoran,
                           ppca, mdscale, statset, statget, nlinfit, nlparci, nlpredci, hougen)}
