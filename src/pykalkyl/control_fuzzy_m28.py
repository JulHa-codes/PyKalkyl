"""Fuzzy membership functions, defuzzification, fuzzy arithmetic and clustering."""

import numpy as np

from .constrained_optimization import _count, _outputs


def _x(value):
    x = np.asarray(value)
    if x.dtype.kind not in "biuf" or not np.isfinite(x.astype(float)).all():
        raise ValueError("x must contain finite real numbers")
    return x.astype(float)


def _params(params, count, name):
    p = np.asarray(params)
    if p.dtype.kind not in "iuf" or p.size != count or not np.isfinite(p.astype(float)).all():
        raise ValueError(f"{name} parameters must be a vector of {count} finite numbers")
    return p.astype(float).ravel()


def _ratio(num, den):
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


def trimf(x, params):
    """Evaluate a triangular membership function with parameters [a b c].

    Zero below a and above c with a peak of one at b; a == b or b == c gives a vertical edge.

    Example: y = trimf([0, 1, 2, 3, 4], [1, 2, 3])
    """
    x, (a, b, c) = _x(x), _params(params, 3, "trimf")
    if a > b or b > c:
        raise ValueError("trimf requires a <= b <= c")
    rise = np.where(b > a, _ratio(x - a, b - a), (x >= b).astype(float))
    fall = np.where(c > b, _ratio(c - x, c - b), (x <= b).astype(float))
    return np.maximum(np.minimum(rise, fall), 0.0)


def trapmf(x, params):
    """Evaluate a trapezoidal membership function with parameters [a b c d].

    Rises on [a, b], equals one on [b, c] and falls on [c, d].

    Example: y = trapmf([0, 1, 2, 3, 4, 5], [1, 2, 3, 4])
    """
    x, (a, b, c, d) = _x(x), _params(params, 4, "trapmf")
    if not a <= b <= c <= d:
        raise ValueError("trapmf requires a <= b <= c <= d")
    rise = np.where(b > a, _ratio(x - a, b - a), (x >= b).astype(float))
    fall = np.where(d > c, _ratio(d - x, d - c), (x <= c).astype(float))
    return np.maximum(np.minimum(np.minimum(rise, 1.0), fall), 0.0)


def gaussmf(x, params):
    """Evaluate a Gaussian membership function with parameters [sigma c].

    Example: y = gaussmf([0, 1, 2], [1, 1])
    """
    x, (sigma, c) = _x(x), _params(params, 2, "gaussmf")
    if sigma == 0:
        raise ValueError("sigma must be nonzero")
    return np.exp(-((x - c) ** 2) / (2 * sigma ** 2))


def gauss2mf(x, params):
    """Evaluate a two-sided Gaussian membership with parameters [sigma1 c1 sigma2 c2].

    The left curve rises to one at c1, the right curve falls from c2; one is held between.

    Example: y = gauss2mf([0, 1, 2, 3, 4], [0.5, 1, 1, 3])
    """
    x, (s1, c1, s2, c2) = _x(x), _params(params, 4, "gauss2mf")
    if s1 == 0 or s2 == 0:
        raise ValueError("sigma values must be nonzero")
    left = np.where(x < c1, np.exp(-((x - c1) ** 2) / (2 * s1 ** 2)), 1.0)
    right = np.where(x > c2, np.exp(-((x - c2) ** 2) / (2 * s2 ** 2)), 1.0)
    return left * right


def gbellmf(x, params):
    """Evaluate a generalized bell membership 1/(1+|(x-c)/a|^(2b)) with parameters [a b c].

    Example: y = gbellmf([0, 1, 2, 3], [1, 2, 1.5])
    """
    x, (a, b, c) = _x(x), _params(params, 3, "gbellmf")
    if a == 0:
        raise ValueError("a must be nonzero")
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.abs((x - c) / a) ** (2 * b))


def _sig(x, a, c):
    return 0.5 * (1 + np.tanh(0.5 * a * (x - c)))


def sigmf(x, params):
    """Evaluate a sigmoidal membership 1/(1+exp(-a(x-c))) with parameters [a c].

    Example: y = sigmf([0, 1, 2, 3], [2, 1.5])
    """
    x, (a, c) = _x(x), _params(params, 2, "sigmf")
    return _sig(x, a, c)


def dsigmf(x, params):
    """Evaluate the difference of two sigmoids with parameters [a1 c1 a2 c2].

    Example: y = dsigmf([0, 1, 2, 3, 4], [5, 1, 5, 3])
    """
    x, (a1, c1, a2, c2) = _x(x), _params(params, 4, "dsigmf")
    return _sig(x, a1, c1) - _sig(x, a2, c2)


def psigmf(x, params):
    """Evaluate the product of two sigmoids with parameters [a1 c1 a2 c2].

    Example: y = psigmf([0, 1, 2, 3, 4], [5, 1, -5, 3])
    """
    x, (a1, c1, a2, c2) = _x(x), _params(params, 4, "psigmf")
    return _sig(x, a1, c1) * _sig(x, a2, c2)


def smf(x, params):
    """Evaluate the spline-based S-shaped membership with parameters [a b].

    Zero up to a, one from b, smooth quadratic splines between.

    Example: y = smf([0, 1, 2, 3, 4], [1, 3])
    """
    x, (a, b) = _x(x), _params(params, 2, "smf")
    if a > b:
        raise ValueError("smf requires a <= b")
    if a == b:
        return (x >= a).astype(float)
    mid = (a + b) / 2
    return np.where(x <= a, 0.0, np.where(x <= mid, 2 * ((x - a) / (b - a)) ** 2,
                                          np.where(x < b, 1 - 2 * ((x - b) / (b - a)) ** 2, 1.0)))


def zmf(x, params):
    """Evaluate the spline-based Z-shaped membership with parameters [a b].

    Example: y = zmf([0, 1, 2, 3, 4], [1, 3])
    """
    x, (a, b) = _x(x), _params(params, 2, "zmf")
    if a > b:
        raise ValueError("zmf requires a <= b")
    return 1.0 - smf(x, [a, b])


def pimf(x, params):
    """Evaluate the spline-based PI-shaped membership with parameters [a b c d].

    The product of smf([a b]) and zmf([c d]).

    Example: y = pimf([0, 1, 2, 3, 4, 5], [1, 2, 3, 4])
    """
    x, (a, b, c, d) = _x(x), _params(params, 4, "pimf")
    if not a <= b <= c <= d:
        raise ValueError("pimf requires a <= b <= c <= d")
    return smf(x, [a, b]) * zmf(x, [c, d])


def linsmf(x, params):
    """Evaluate the linear saturated S-shaped membership with parameters [a b].

    Example: y = linsmf([0, 1, 2, 3, 4], [1, 3])
    """
    x, (a, b) = _x(x), _params(params, 2, "linsmf")
    if a > b:
        raise ValueError("linsmf requires a <= b")
    if a == b:
        return (x >= a).astype(float)
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def linzmf(x, params):
    """Evaluate the linear saturated Z-shaped membership with parameters [a b].

    Example: y = linzmf([0, 1, 2, 3, 4], [1, 3])
    """
    x, (a, b) = _x(x), _params(params, 2, "linzmf")
    if a > b:
        raise ValueError("linzmf requires a <= b")
    return 1.0 - linsmf(x, [a, b])


_MFS = {"trimf": trimf, "trapmf": trapmf, "gaussmf": gaussmf, "gauss2mf": gauss2mf,
        "gbellmf": gbellmf, "sigmf": sigmf, "dsigmf": dsigmf, "psigmf": psigmf, "smf": smf,
        "zmf": zmf, "pimf": pimf, "linsmf": linsmf, "linzmf": linzmf}


def evalmf(x, params, type):
    """Evaluate a named membership function (trimf, trapmf, gaussmf, gbellmf, smf, ...).

    Example: y = evalmf([0, 1, 2, 3], [1, 2, 3], 'trimf')
    """
    if not isinstance(type, str) or type not in _MFS:
        raise ValueError("type must be one of " + ", ".join(sorted(_MFS)))
    return _MFS[type](x, params)


def defuzz(x, mf, type):
    """Defuzzify a membership function sampled on x to one crisp value.

    type is 'centroid', 'bisector', 'mom', 'som', 'lom', 'wtaver' or 'wtsum'. The centroid is
    sum(x*mf)/sum(mf) on the samples (the sample mean of x if mf is all zero); the bisector
    is the first sample where the cumulative membership reaches half the total.

    Example: v = defuzz([0, 1, 2, 3, 4], [0, 0.5, 1, 0.5, 0], 'centroid')
    """
    xs, ms = _x(x).ravel(), _x(mf).ravel()
    if xs.size != ms.size or not xs.size:
        raise ValueError("x and mf must be nonempty vectors of the same length")
    if not isinstance(type, str):
        raise ValueError("type must be a string")
    total = ms.sum()
    if type in ("centroid", "wtaver"):
        return float(np.sum(xs * ms) / total) if total else float(xs.mean())
    if type == "wtsum":
        return float(np.sum(xs * ms))
    if type == "bisector":
        if total == 0:
            return float(xs.mean())
        return float(xs[np.flatnonzero(np.cumsum(ms) >= total / 2)[0]])
    if type in ("mom", "som", "lom"):
        top = xs[ms == ms.max()]
        return float({"mom": top.mean(), "som": top.min(), "lom": top.max()}[type])
    raise ValueError("type must be centroid, bisector, mom, som, lom, wtaver or wtsum")


def probor(x):
    """Return the probabilistic OR 1 - prod(1 - x) along the first nonsingleton dimension.

    Example: y = probor([0.2, 0.5, 0.7])
    """
    values = _x(x)
    if values.ndim == 0:
        return float(values)
    if values.ndim == 1 or 1 in values.shape:
        return float(1 - np.prod(1 - values.ravel()))
    return 1 - np.prod(1 - values, axis=0, keepdims=True)


def fuzarith(x, A, B, operator):
    """Apply fuzzy arithmetic ('sum', 'sub', 'prod', 'div') to membership functions A and B on x.

    Uses interval arithmetic on alpha-cuts at every membership level present in A and B;
    the result C is sampled on the same grid x (values outside x are truncated).

    Example: C = fuzarith(linspace(0, 10, 101), trimf(linspace(0, 10, 101), [1, 2, 3]), trimf(linspace(0, 10, 101), [3, 4, 5]), 'sum')
    """
    xs, ma, mb = _x(x).ravel(), _x(A).ravel(), _x(B).ravel()
    if not (xs.size == ma.size == mb.size) or xs.size < 2:
        raise ValueError("x, A and B must be vectors of the same length (at least 2)")
    if operator not in ("sum", "sub", "prod", "div"):
        raise ValueError("operator must be 'sum', 'sub', 'prod' or 'div'")
    levels = np.unique(np.r_[ma[ma > 0], mb[mb > 0]])
    result = np.zeros_like(xs)
    for level in levels:
        ia, ib = xs[ma >= level], xs[mb >= level]
        if not (ia.size and ib.size):
            continue
        la, ha, lb, hb = ia.min(), ia.max(), ib.min(), ib.max()
        if operator == "sum":
            lo, hi = la + lb, ha + hb
        elif operator == "sub":
            lo, hi = la - hb, ha - lb
        elif operator == "prod":
            corners = [la * lb, la * hb, ha * lb, ha * hb]
            lo, hi = min(corners), max(corners)
        else:
            if lb <= 0 <= hb:
                raise ValueError("Divisor support contains zero")
            corners = [la / lb, la / hb, ha / lb, ha / hb]
            lo, hi = min(corners), max(corners)
        result = np.where((xs >= lo - 1e-12) & (xs <= hi + 1e-12), np.maximum(result, level), result)
    return result.reshape(np.asarray(x).shape) if np.asarray(x).ndim else result


def fcm(data, Nc, options=None, *, seed=None, nargout=1):
    """Cluster rows of data with fuzzy c-means into Nc clusters.

    options = [m, maxIter, minImprove] (defaults [2, 100, 1e-5]). Returns the centers, the
    Nc-by-N partition matrix U and the objective value per iteration. The optional keyword
    seed makes the random initial partition reproducible.

    Example: centers, U, obj = fcm([[0, 0], [0.1, 0], [5, 5], [5.1, 5]], 2, seed=1, nargout=3)
    """
    count = _count(nargout, 3)
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    clusters = int(Nc)
    if x.ndim != 2 or not np.isfinite(x).all() or not 2 <= clusters <= x.shape[0] or clusters != Nc:
        raise ValueError("data must be a finite matrix and Nc an integer between 2 and the number of rows")
    opts = [2.0, 100, 1e-5] if options is None or not np.size(options) else list(np.ravel(options))
    opts = (opts + [2.0, 100, 1e-5][len(opts):])[:3]
    m, iterations, improve = float(opts[0]), int(opts[1]), float(opts[2])
    if m <= 1:
        raise ValueError("The exponent m must be greater than 1")
    rng = np.random.default_rng(seed)
    u = rng.random((clusters, x.shape[0]))
    u /= u.sum(axis=0)
    objective = []
    for _ in range(iterations):
        w = u ** m
        centers = (w @ x) / w.sum(axis=1, keepdims=True)
        dist = np.sqrt(((x[None, :, :] - centers[:, None, :]) ** 2).sum(axis=2))
        objective.append(float(np.sum(w * dist ** 2)))
        dist = np.fmax(dist, 1e-300)
        power = dist ** (-2 / (m - 1))
        u = power / power.sum(axis=0)
        if len(objective) > 1 and abs(objective[-1] - objective[-2]) < improve:
            break
    w = u ** m
    centers = (w @ x) / w.sum(axis=1, keepdims=True)
    return _outputs(count, centers, u, np.asarray(objective).reshape(-1, 1))


def subclust(data, clusterInfluenceRange, *, nargout=1):
    """Find cluster centers by Chiu's subtractive clustering.

    clusterInfluenceRange is a scalar radius ra in (0, 1] relative to the data range (default
    squash 1.25, accept ratio 0.5, reject ratio 0.15). Returns the centers (rows) and the
    Gaussian spreads sigma = ra*(max - min)/sqrt(8) per dimension.

    Example: centers, sigma = subclust([[0, 0], [0.1, 0.1], [5, 5], [5.1, 5.1]], 0.5, nargout=2)
    """
    count = _count(nargout, 2)
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    ra = float(clusterInfluenceRange)
    if x.ndim != 2 or not np.isfinite(x).all() or not x.size or not 0 < ra <= 1e6:
        raise ValueError("data must be a finite nonempty matrix and the influence range positive")
    low, high = x.min(axis=0), x.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    z = (x - low) / span
    alpha, beta = 4 / ra ** 2, 4 / (1.25 * ra) ** 2
    d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(axis=2)
    potential = np.exp(-alpha * d2).sum(axis=1)
    first = potential.max()
    chosen = []
    for _ in range(x.shape[0]):
        i = int(np.argmax(potential))
        peak = potential[i]
        if chosen and peak <= 0.15 * first:
            break
        if chosen and peak < 0.5 * first:
            nearest = np.sqrt(min(((z[i] - z[j]) ** 2).sum() for j in chosen))
            if peak / first + nearest / ra < 1:
                potential[i] = 0.0
                continue
        chosen.append(i)
        potential = potential - peak * np.exp(-beta * d2[i])
        potential[i] = 0.0
        if potential.max() <= 0:
            break
    centers = x[chosen]
    sigma = ra * span / np.sqrt(8) * np.ones(x.shape[1])
    return _outputs(count, centers, sigma.reshape(1, -1))


FUZZY_COMMANDS = (trimf, trapmf, gaussmf, gauss2mf, gbellmf, sigmf, dsigmf, psigmf, smf, zmf, pimf,
                  linsmf, linzmf, evalmf, defuzz, probor, fuzarith, fcm, subclust)
