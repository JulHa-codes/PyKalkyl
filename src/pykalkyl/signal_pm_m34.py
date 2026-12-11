"""Predictive-maintenance helpers: degradation models, remaining useful life, discords/motifs, recursive estimation."""

import numpy as np
from scipy import integrate as _int
from scipy import stats as _st

from .signal_util_m34 import positive, scalar, vec, whole, real_matrix


# ---------------------------------------------------------------- degradation models

def _kalman_update(mean, cov, regressors, values, noise_var):
    mean, cov = mean.copy(), cov.copy()
    for h, y in zip(regressors, values):
        s = h @ cov @ h + noise_var
        k = cov @ h / s
        mean = mean + k * (y - h @ mean)
        cov = cov - np.outer(k, h @ cov)
    return mean, cov


def _data(Time, Values):
    if (Time is None) != (Values is None):
        raise ValueError("Give both Time and Values or neither")
    if Time is None:
        return None, None
    t, y = vec(Time, "Time"), vec(Values, "Values")
    if t.size != y.size:
        raise ValueError("Time and Values must have the same length")
    return t, y


def linearDegradationModel(*, Theta=1.0, ThetaVariance=1.0, Phi=0.0, PhiVariance=0.0, NoiseVariance=1.0,
                           Time=None, Values=None):
    """Linear degradation model y = Phi + Theta*t with Gaussian parameter uncertainty; returns a dict.

    The prior is Theta ~ N(Theta, ThetaVariance), Phi ~ N(Phi, PhiVariance) with observation noise
    NoiseVariance. If Time and Values are given, the parameters are updated by Kalman filtering
    (Bayesian linear regression); the dict stores the posterior and the last observation time.

    Example: m = linearDegradationModel(Theta=1, ThetaVariance=1, NoiseVariance=0.01, Time=[1, 2, 3, 4, 5], Values=[2.4, 4.4, 6.4, 8.4, 10.4])
    """
    th, tv = scalar(Theta, "Theta"), scalar(ThetaVariance, "ThetaVariance")
    ph, pv = scalar(Phi, "Phi"), scalar(PhiVariance, "PhiVariance")
    nv = scalar(NoiseVariance, "NoiseVariance")
    if tv < 0 or pv < 0 or nv < 0:
        raise ValueError("Variances must not be negative")
    t, y = _data(Time, Values)
    mean, cov = np.array([ph, th]), np.diag([pv, tv])
    last = 0.0
    if t is not None:
        mean, cov = _kalman_update(mean, cov, [np.array([1.0, s]) for s in t], y, max(nv, 1e-12))
        last = float(t[-1])
    return {"Type": "linear", "Theta": float(mean[1]), "ThetaVariance": float(cov[1, 1]), "Phi": float(mean[0]),
            "PhiVariance": float(cov[0, 0]), "Covariance": cov, "NoiseVariance": nv, "LastTime": last}


def exponentialDegradationModel(*, Theta=1.0, ThetaVariance=1.0, Beta=1.0, BetaVariance=1.0, Phi=-1.0,
                                NoiseVariance=1.0, Time=None, Values=None):
    """Exponential degradation model y = Phi + Theta*exp(Beta*t); returns a dict.

    Working on ln(y - Phi) = ln(Theta) + Beta*t, the prior is Gaussian in (ln Theta, Beta) (the
    variance of ln Theta follows from ThetaVariance by the delta method) and NoiseVariance is the
    variance of the log observations. Given Time and Values (all above Phi) the posterior is found
    by Kalman filtering.

    Example: m = exponentialDegradationModel(Phi=0, Theta=1, ThetaVariance=0.1, Beta=0.2, BetaVariance=0.1, NoiseVariance=0.001, Time=[0, 1, 2, 3, 4], Values=[1.0, 1.22, 1.49, 1.82, 2.23])
    """
    th, tv = positive(Theta, "Theta"), scalar(ThetaVariance, "ThetaVariance")
    be, bv = scalar(Beta, "Beta"), scalar(BetaVariance, "BetaVariance")
    ph, nv = scalar(Phi, "Phi"), scalar(NoiseVariance, "NoiseVariance")
    if tv < 0 or bv < 0 or nv < 0:
        raise ValueError("Variances must not be negative")
    t, y = _data(Time, Values)
    mean, cov = np.array([np.log(th), be]), np.diag([tv / th ** 2, bv])
    last = 0.0
    if t is not None:
        if np.any(y <= ph):
            raise ValueError("Values must exceed Phi")
        mean, cov = _kalman_update(mean, cov, [np.array([1.0, s]) for s in t], np.log(y - ph), max(nv, 1e-12))
        last = float(t[-1])
    th_post = float(np.exp(mean[0]))
    return {"Type": "exponential", "Theta": th_post, "ThetaVariance": float(cov[0, 0] * th_post ** 2),
            "Beta": float(mean[1]), "BetaVariance": float(cov[1, 1]), "Phi": ph, "Covariance": cov,
            "NoiseVariance": nv, "LastTime": last}


def reliabilitySurvivalModel(lifespans, *, Distribution="weibull"):
    """Lifetime distribution fitted to failure ages; returns a dict.

    Distribution is 'weibull', 'lognormal' or 'exponential'; parameters are maximum-likelihood
    estimates with zero location. The dict holds Distribution and Parameters (shape and scale for
    Weibull, sigma and median for lognormal, mean for exponential).

    Example: m = reliabilitySurvivalModel([95, 110, 80, 130, 120, 105, 90, 140], Distribution='weibull')
    """
    life = vec(lifespans, "lifespans")
    if life.size < 3 or np.any(life <= 0):
        raise ValueError("lifespans needs at least 3 positive values")
    kind = str(Distribution).lower()
    if kind == "weibull":
        c, _, scale = _st.weibull_min.fit(life, floc=0)
        params = [float(c), float(scale)]
    elif kind == "lognormal":
        s, _, scale = _st.lognorm.fit(life, floc=0)
        params = [float(s), float(scale)]
    elif kind == "exponential":
        params = [float(life.mean())]
    else:
        raise ValueError("Distribution must be 'weibull', 'lognormal' or 'exponential'")
    return {"Type": "survival", "Distribution": kind, "Parameters": np.array(params)}


def _frozen(model):
    p = model["Parameters"]
    kind = model["Distribution"]
    if kind == "weibull":
        return _st.weibull_min(p[0], scale=p[1])
    if kind == "lognormal":
        return _st.lognorm(p[0], scale=p[1])
    return _st.expon(scale=p[0])


def predictRUL(model, threshold):
    """Remaining useful life from a model dict; returns (rul, [lower, upper]) (90 percent interval).

    Linear/exponential models (from linearDegradationModel / exponentialDegradationModel) give the
    time until the trend reaches the threshold value, minus the last observation time; the
    interval uses 5/95 percent quantiles of the slope (or Beta). For a reliabilitySurvivalModel the
    second argument is the current age: the result is the mean residual life E[T-age | T>age] with
    the 5/95 percent quantiles of the residual life.

    Example: rul, ci = predictRUL(linearDegradationModel(Phi=0, Theta=2, ThetaVariance=0.01), 20)
    """
    if not isinstance(model, dict) or "Type" not in model:
        raise ValueError("model must be a dict made by one of the degradation or survival model commands")
    thr = scalar(threshold, "threshold")
    z = _st.norm.ppf(0.95)
    kind = model["Type"]
    if kind == "survival":
        dist = _frozen(model)
        age = thr
        if age < 0:
            raise ValueError("age must not be negative")
        s0 = dist.sf(age)
        if s0 <= 0:
            raise ValueError("No survivors beyond this age under the fitted model")
        mean = _int.quad(dist.sf, age, np.inf, limit=200)[0] / s0
        lo, hi = (dist.ppf(1 - s0 * (1 - q)) - age for q in (0.05, 0.95))
        return float(mean), np.array([lo, hi])
    now = float(model["LastTime"])
    if kind == "linear":
        slope, sd, off = model["Theta"], np.sqrt(model["ThetaVariance"]), model["Phi"]
        if thr <= off + slope * now:
            raise ValueError("The threshold has already been reached")

        def life(s):
            return (thr - off) / s - now if s > 0 else np.inf

        return float(life(slope)), np.array([life(slope + z * sd), life(slope - z * sd)])
    if kind == "exponential":
        beta, sd = model["Beta"], np.sqrt(model["BetaVariance"])
        off, th = model["Phi"], model["Theta"]
        if thr <= off:
            raise ValueError("threshold must exceed Phi")
        if beta <= 0:
            raise ValueError("The fitted trend is not growing")
        numer = np.log(thr - off) - np.log(th)

        def life(b):
            return numer / b - now if b > 0 else np.inf

        if numer / beta <= now:
            raise ValueError("The threshold has already been reached")
        return float(life(beta)), np.array([life(beta + z * sd), life(beta - z * sd)])
    raise ValueError("Unknown model type")


# ---------------------------------------------------------------- discords, motifs, dimension

def _znorm_distance(x, m):
    v = vec(x, "x")
    w = whole(m, 3, "m")
    if v.size < 2 * w + 1:
        raise ValueError("x must be longer than twice the subsequence length")
    win = np.lib.stride_tricks.sliding_window_view(v, w)
    if win.shape[0] > 4000:
        raise ValueError("At most 4000 subsequences are supported")
    sd = win.std(axis=1, keepdims=True)
    z = (win - win.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1)
    d = np.sqrt(np.maximum(0.0, 2 * (w - z @ z.T)))
    idx = np.arange(win.shape[0])
    d[np.abs(idx[:, None] - idx[None, :]) < w] = np.inf
    return d, w


def findDiscord(x, m, *, NumDiscords=1):
    """Most unusual subsequences of length m; returns (index, neighbor, distance) (0-based).

    Subsequences are z-normalised; each one's distance is that to its nearest non-overlapping
    neighbour. The NumDiscords largest nearest-neighbour distances are returned, successive ones
    at least m samples apart.

    Example: i, nn, d = findDiscord(sin(linspace(0, 40, 400)) + (linspace(0, 399, 400) == 200)*3, 20)
    """
    dist, w = _znorm_distance(x, m)
    prof, nn = dist.min(axis=1), dist.argmin(axis=1)
    k = whole(NumDiscords, 1, "NumDiscords")
    work = prof.copy()
    out = []
    for _ in range(k):
        if not np.isfinite(work).any() or np.all(work < 0):
            break
        i = int(np.argmax(np.where(np.isfinite(work), work, -1)))
        out.append(i)
        work[max(0, i - w + 1):i + w] = -1
    out = np.array(out)
    return out, nn[out], prof[out]


def findMotif(x, m, *, NumMotifs=1):
    """Most similar pairs of subsequences of length m; returns (pairs, distance) (0-based indices).

    Subsequences are z-normalised; the pair with the smallest distance comes first, and later pairs
    avoid windows within m samples of earlier members.

    Example: p, d = findMotif(sin(linspace(0, 12.56, 300))**3, 40)
    """
    dist, w = _znorm_distance(x, m)
    prof = dist.min(axis=1)
    nn = dist.argmin(axis=1)
    k = whole(NumMotifs, 1, "NumMotifs")
    work = prof.copy()
    pairs, vals = [], []
    for _ in range(k):
        if not np.isfinite(work).any():
            break
        i = int(np.argmin(work))
        j = int(nn[i])
        pairs.append(sorted((i, j)))
        vals.append(float(prof[i]))
        for q in (i, j):
            work[max(0, q - w + 1):q + w] = np.inf
    return np.array(pairs), np.array(vals)


def correlationDimension(x, lag=1, dim=2, *, NumPoints=20):
    """Grassberger-Procaccia correlation dimension of a delay embedding; returns (cd, r, c).

    Points (x[i], x[i+lag], ..., x[i+(dim-1)*lag]) are embedded; pairs closer than lag*dim samples
    in time are ignored. The correlation sum C(r) is evaluated at NumPoints radii between the 1st
    and 10th percentile of the pair distances and cd is the slope of log C against log r.

    Example: cd, r, c = correlationDimension(sin(linspace(0, 60, 1000)) + 0.5*sin(sqrt(2)*linspace(0, 60, 1000)), 5, 3)
    """
    v = vec(x, "x")
    lg, dm = whole(lag, 1, "lag"), whole(dim, 1, "dim")
    npts = whole(NumPoints, 3, "NumPoints")
    n = v.size - (dm - 1) * lg
    if n < 20 or n > 4000:
        raise ValueError("The embedding needs between 20 and 4000 points")
    pts = np.column_stack([v[k * lg:k * lg + n] for k in range(dm)])
    diff = pts[:, None, :] - pts[None, :, :]
    d = np.sqrt((diff ** 2).sum(axis=2))
    idx = np.arange(n)
    mask = np.abs(idx[:, None] - idx[None, :]) >= lg * dm
    dist = d[mask]
    dist = dist[dist > 0]
    lo, hi = np.percentile(dist, [1, 10])
    if not 0 < lo < hi:
        raise ValueError("The data have no spread of distances")
    r = np.geomspace(lo, hi, npts)
    c = np.array([(dist < q).mean() for q in r])
    if np.any(c <= 0):
        raise ValueError("Too few close pairs for the estimate")
    return float(np.polyfit(np.log(r), np.log(c), 1)[0]), r, c


# ---------------------------------------------------------------- evaluation and test data

def rocmetrics(labels, scores, *, PositiveClass=None):
    """Receiver operating characteristic of a binary classifier; returns a dict.

    Keys: FPR, TPR, Thresholds (first threshold is infinity) and AUC (trapezoid rule). Labels hold
    two distinct values; PositiveClass picks the positive one (default the larger). A sample is
    predicted positive when its score is at least the threshold.

    Example: r = rocmetrics([0, 0, 1, 1, 1, 0], [0.1, 0.4, 0.35, 0.8, 0.9, 0.2])
    """
    lab = np.asarray(labels).ravel()
    sc = vec(scores, "scores")
    if lab.size != sc.size:
        raise ValueError("labels and scores must have the same length")
    classes = np.unique(lab)
    if classes.size != 2:
        raise ValueError("labels must contain exactly two distinct values")
    pos = classes[1] if PositiveClass is None else PositiveClass
    if pos not in classes:
        raise ValueError("PositiveClass does not occur in labels")
    y = (lab == pos).astype(float)
    order = np.argsort(-sc, kind="stable")
    ss, yy = sc[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.concatenate((np.nonzero(np.diff(ss))[0], [ss.size - 1]))
    tpr = np.concatenate(([0.0], tp[last] / y.sum()))
    fpr = np.concatenate(([0.0], fp[last] / (1 - y).sum()))
    thr = np.concatenate(([np.inf], ss[last]))
    return {"FPR": fpr, "TPR": tpr, "Thresholds": thr, "AUC": float(np.trapezoid(tpr, fpr))}


# ---------------------------------------------------------------- recursive estimation

def _rls(regressors, y, lam, theta0, p0):
    p = regressors.shape[1]
    theta = np.zeros(p) if theta0 is None else vec(theta0, "InitialParameters").copy()
    if theta.size != p:
        raise ValueError("InitialParameters has the wrong length")
    cov = np.eye(p) * p0
    hist = np.empty((y.size, p))
    pred = np.empty(y.size)
    for n in range(y.size):
        h = regressors[n]
        pred[n] = h @ theta
        k = cov @ h / (lam + h @ cov @ h)
        theta = theta + k * (y[n] - pred[n])
        cov = (cov - np.outer(k, h @ cov)) / lam
        hist[n] = theta
    return theta, hist, pred


def _rls_options(ForgettingFactor, InitialCovariance):
    lam = scalar(ForgettingFactor, "ForgettingFactor")
    if not 0 < lam <= 1:
        raise ValueError("ForgettingFactor must lie in (0, 1]")
    return lam, positive(InitialCovariance, "InitialCovariance")


def recursiveLS(y, H, *, ForgettingFactor=1.0, InitialParameters=None, InitialCovariance=1e4):
    """Recursive least squares for y[n] = H[n,:] . theta; returns (theta, history, ypred).

    H is N-by-p. The exponential forgetting factor lies in (0, 1]; the covariance starts at
    InitialCovariance times the identity. history holds theta after each sample, ypred the
    one-step-ahead predictions.

    Example: th, hist, yp = recursiveLS([2, 3, 5, 4, 7], [[1, 1], [1, 2], [1, 3], [1, 2], [1, 4]])
    """
    out = vec(y, "y")
    reg = real_matrix(H, "H")
    reg = reg.reshape(-1, 1) if reg.ndim == 1 else reg
    if reg.shape[0] != out.size:
        raise ValueError("H needs one row per output sample")
    lam, p0 = _rls_options(ForgettingFactor, InitialCovariance)
    return _rls(reg, out, lam, InitialParameters, p0)


def _lagged(sig, lag_start, count, n):
    """Columns sig[n - lag_start - k] for k=0..count-1 (zero before the record)."""
    padded = np.concatenate((np.zeros(lag_start + count), sig))
    shift = lag_start + count
    return np.column_stack([padded[shift - lag_start - k:shift - lag_start - k + n] for k in range(count)])


def recursiveAR(y, order, *, ForgettingFactor=1.0, InitialCovariance=1e4):
    """Recursive autoregressive fit y[n] = -a1 y[n-1] - ... - ana y[n-na] + e; returns (A, history).

    A = [1, a1, ..., ana]; history lists the a-coefficients after each sample.

    Example: A, hist = recursiveAR([1, 0.8, 0.64, 0.51, 0.41, 0.33, 0.26, 0.21], 1)
    """
    out = vec(y, "y")
    na = whole(order, 1, "order")
    lam, p0 = _rls_options(ForgettingFactor, InitialCovariance)
    theta, hist, _ = _rls(-_lagged(out, 1, na, out.size), out, lam, None, p0)
    return np.concatenate(([1.0], theta)), hist


def recursiveARX(y, u, na, nb, nk=1, *, ForgettingFactor=1.0, InitialCovariance=1e4):
    """Recursive ARX fit A(q) y = B(q) u(n-nk) + e; returns (A, B, history).

    A = [1, a1..ana]; B = [0 (nk times), b0..b(nb-1)]. history lists [a, b] after each sample.

    Example: A, B, hist = recursiveARX([0, 1, 1.5, 1.2, 1.4, 1.1], [1, 1, 0, 1, 0, 1], 1, 1, 1)
    """
    out, inp = vec(y, "y"), vec(u, "u")
    if out.size != inp.size:
        raise ValueError("y and u must have the same length")
    a, b, d = whole(na, 0, "na"), whole(nb, 1, "nb"), whole(nk, 0, "nk")
    lam, p0 = _rls_options(ForgettingFactor, InitialCovariance)
    reg = np.hstack([-_lagged(out, 1, a, out.size) if a else np.zeros((out.size, 0)), _lagged(inp, d, b, out.size)])
    theta, hist, _ = _rls(reg, out, lam, None, p0)
    return np.concatenate(([1.0], theta[:a])), np.concatenate((np.zeros(d), theta[a:])), hist


def recursiveARMAX(y, u, na, nb, nc, nk=1, *, ForgettingFactor=1.0, InitialCovariance=1e4):
    """Recursive ARMAX fit A(q) y = B(q) u(n-nk) + C(q) e by extended least squares; returns (A, B, C, history).

    The unknown noise terms are replaced by the residuals after each update. A = [1, a..], B = [0
    (nk times), b..], C = [1, c..].

    Example: A, B, C, hist = recursiveARMAX([0, 1, 1.5, 1.2, 1.4, 1.1, 1.3, 1.2], [1, 1, 0, 1, 0, 1, 1, 0], 1, 1, 1, 1)
    """
    out, inp = vec(y, "y"), vec(u, "u")
    if out.size != inp.size:
        raise ValueError("y and u must have the same length")
    a, b, c, d = whole(na, 0, "na"), whole(nb, 1, "nb"), whole(nc, 1, "nc"), whole(nk, 0, "nk")
    lam, p0 = _rls_options(ForgettingFactor, InitialCovariance)
    n = out.size
    base = np.hstack([-_lagged(out, 1, a, n) if a else np.zeros((n, 0)), _lagged(inp, d, b, n)])
    p = a + b + c
    theta, cov = np.zeros(p), np.eye(p) * p0
    errors = np.zeros(n)
    hist = np.empty((n, p))
    for k in range(n):
        past = np.array([errors[k - 1 - j] if k - 1 - j >= 0 else 0.0 for j in range(c)])
        h = np.concatenate((base[k], past))
        prior = out[k] - h @ theta
        gain = cov @ h / (lam + h @ cov @ h)
        theta = theta + gain * prior
        cov = (cov - np.outer(gain, h @ cov)) / lam
        errors[k] = out[k] - h @ theta
        hist[k] = theta
    return (np.concatenate(([1.0], theta[:a])), np.concatenate((np.zeros(d), theta[a:a + b])),
            np.concatenate(([1.0], theta[a + b:])), hist)
