"""M28 generic distribution commands (pdf, cdf, icdf, random, mle), range and copulas."""

import numpy as np
from scipy import optimize, special, stats

from .catalog import _integer
from .statistical_learning import _outputs


def _num(value, label):
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise TypeError(f"{label} must be real numeric")
    return array.astype(float)


# name -> (aliases, parameter count, factory(*params) -> frozen scipy distribution, discrete)
def _tables():
    def geom(p):
        return stats.geom(p, loc=-1)

    return {
        "normal": (("norm",), 2, lambda m, s: stats.norm(m, s), False),
        "lognormal": (("logn",), 2, lambda m, s: stats.lognorm(s, scale=np.exp(m)), False),
        "exponential": (("exp",), 1, lambda m: stats.expon(scale=m), False),
        "gamma": (("gam",), 2, lambda a, b: stats.gamma(a, scale=b), False),
        "weibull": (("wbl",), 2, lambda a, b: stats.weibull_min(b, scale=a), False),
        "beta": ((), 2, lambda a, b: stats.beta(a, b), False),
        "uniform": (("unif",), 2, lambda a, b: stats.uniform(a, b - a), False),
        "binomial": (("bino",), 2, lambda n, p: stats.binom(n, p), True),
        "poisson": (("poiss",), 1, lambda m: stats.poisson(m), True),
        "geometric": (("geo",), 1, geom, True),
        "negativebinomial": (("nbin",), 2, lambda r, p: stats.nbinom(r, p), True),
        "hypergeometric": (("hyge",), 3, lambda m, k, n: stats.hypergeom(m, k, n), True),
        "rayleigh": (("rayl",), 1, lambda b: stats.rayleigh(scale=b), False),
        "t": (("tdist",), 1, lambda nu: stats.t(nu), False),
        "f": (("fdist",), 2, lambda a, b: stats.f(a, b), False),
        "chisquare": (("chi2",), 1, lambda nu: stats.chi2(nu), False),
        "extremevalue": (("ev",), 2, lambda m, s: stats.gumbel_l(m, s), False),
        "generalizedextremevalue": (("gev",), 3, lambda k, s, m: stats.genextreme(-k, m, s), False),
        "generalizedpareto": (("gp",), 3, lambda k, s, th: stats.genpareto(k, th, s), False),
        "halfnormal": (("hn",), 2, lambda m, s: stats.halfnorm(m, s), False),
        "logistic": ((), 2, lambda m, s: stats.logistic(m, s), False),
        "loglogistic": (("loglogistic",), 2, lambda m, s: stats.fisk(1 / s, scale=np.exp(m)), False),
        "nakagami": ((), 2, lambda m, w: stats.nakagami(m, scale=np.sqrt(w)), False),
        "rician": (("rice",), 2, lambda s, sg: stats.rice(s / sg, scale=sg), False),
        "inversegaussian": (("invgauss",), 2, lambda m, lam: stats.invgauss(m / lam, scale=lam), False),
        "birnbaumsaunders": (("bs",), 2, lambda b, g: stats.fatiguelife(g, scale=b), False),
        "tlocationscale": (("tls",), 3, lambda m, s, nu: stats.t(nu, m, s), False),
    }


def _lookup(name):
    if not isinstance(name, str):
        raise TypeError("Distribution name must be a string")
    key = name.lower().replace(" ", "").replace("-", "").replace("_", "")
    for canonical, entry in _tables().items():
        if key == canonical or key in entry[0]:
            return canonical, entry
    raise ValueError(f"Unknown distribution name '{name}'")


def _frozen(name, params):
    canonical, (_, count, factory, discrete) = _lookup(name)
    if len(params) != count:
        raise ValueError(f"The {canonical} distribution needs {count} parameter(s)")
    values = [_num(p, "Distribution parameter") for p in params]
    return factory(*values), discrete


def _tail_arg(args):
    args = list(args)
    upper = False
    if args and isinstance(args[-1], str):
        if args[-1].lower() != "upper":
            raise ValueError("The trailing option must be 'upper'")
        upper = True
        args.pop()
    return args, upper


def pdf(name, x, *params):
    """Evaluate a named probability density or mass function.

    pdf(name, x, A, B, C) with names such as 'Normal', 'Gamma', 'Weibull', 'Beta', 'Binomial', 'Poisson', 'hyge'.

    Example: pdf("Normal", [0, 1], 0, 1)
    """
    dist, discrete = _frozen(name, params)
    x = _num(x, "x")
    with np.errstate(all="ignore"):
        return dist.pmf(x) if discrete else dist.pdf(x)


def cdf(name, x, *params):
    """Evaluate a named cumulative distribution function, with an optional trailing 'upper'.

    cdf(name, x, A, B, C) or cdf(name, x, A, 'upper') for the upper tail.

    Example: cdf("Gamma", [1, 2], 2, 1)
    """
    params, upper = _tail_arg(params)
    dist, _ = _frozen(name, params)
    x = _num(x, "x")
    with np.errstate(all="ignore"):
        return dist.sf(x) if upper else dist.cdf(x)


def icdf(name, p, *params):
    """Evaluate a named inverse cumulative distribution function (quantile function).

    icdf(name, p, A, B, C) returns the smallest x with cdf(x) >= p for discrete names.

    Example: icdf("Weibull", [0.25, 0.5], 2, 1.5)
    """
    dist, _ = _frozen(name, params)
    p = _num(p, "p")
    with np.errstate(all="ignore"):
        result = dist.ppf(p)
    return np.where((p < 0) | (p > 1), np.nan, result)


def random(name, *args, seed=None):
    """Generate random variates from a named distribution.

    random(name, A, B, C, m, n) draws an m-by-n array; omitted sizes follow the broadcast parameter shape. Use seed for repeatable draws.

    Example: random("Normal", 0, 1, 2, 3, seed=1)
    """
    canonical, (_, count, factory, _) = _lookup(name)
    if len(args) < count:
        raise ValueError(f"The {canonical} distribution needs {count} parameter(s)")
    params, sizes = args[:count], args[count:]
    dist, _ = _frozen(name, params)
    if sizes:
        if len(sizes) == 1 and np.ndim(sizes[0]):
            shape = tuple(_integer(s, 0, "Size") for s in np.asarray(sizes[0]).ravel())
        else:
            shape = tuple(_integer(s, 0, "Size") for s in sizes)
            if len(shape) == 1:
                shape = (shape[0], shape[0])
    else:
        shape = np.broadcast(*[_num(p, "parameter") for p in params]).shape
    generator = np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))
    with np.errstate(all="ignore"):
        result = dist.rvs(size=shape, random_state=generator)
    return np.asarray(result)


def range_(x, dim=None):
    """Range (maximum minus minimum) of a sample.

    range(x) works along the first non-singleton dimension; range(x, dim) along dim.

    Example: range([[1, 5], [4, 2]], 2)
    """
    x = _num(x, "x")
    if x.ndim == 0:
        return np.float64(0.0)
    if dim is None:
        axis = next((i for i, n in enumerate(x.shape) if n != 1), 0)
    else:
        axis = _integer(dim, 1, "Dimension") - 1
        if axis >= x.ndim:
            return np.zeros_like(x)
    return np.max(x, axis=axis, keepdims=True) - np.min(x, axis=axis, keepdims=True)


range_.__name__ = "range"


# --------------------------------------------------------------------- mle

def _fit_params(canonical, data, frequency, ntrials):
    w = frequency
    n = w.sum()
    mean = np.sum(w * data) / n
    if canonical == "normal":
        return np.array([mean, np.sqrt(np.sum(w * (data - mean) ** 2) / n)])
    if canonical == "lognormal":
        if (data <= 0).any():
            raise ValueError("Lognormal data must be positive")
        lg = np.log(data)
        m = np.sum(w * lg) / n
        return np.array([m, np.sqrt(np.sum(w * (lg - m) ** 2) / n)])
    if canonical == "exponential":
        return np.array([mean])
    if canonical == "poisson":
        return np.array([mean])
    if canonical == "geometric":
        return np.array([1 / (1 + mean)])
    if canonical == "binomial":
        if ntrials is None:
            raise ValueError("Binomial requires the NTrials option")
        return np.array([ntrials, mean / ntrials])
    if canonical == "rayleigh":
        return np.array([np.sqrt(np.sum(w * data ** 2) / (2 * n))])
    if canonical == "uniform":
        return np.array([data.min(), data.max()])
    if canonical == "inversegaussian":
        lam = n / np.sum(w * (1 / data - 1 / mean))
        return np.array([mean, lam])
    if canonical == "halfnormal":
        return np.array([0.0, np.sqrt(np.sum(w * data ** 2) / n)])
    if canonical == "logistic":
        fit = stats.logistic.fit(np.repeat(data, w.astype(int)))
        return np.array(fit)
    if canonical == "gamma":
        s = np.log(mean) - np.sum(w * np.log(data)) / n
        a = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
        for _ in range(50):
            a -= (np.log(a) - special.digamma(a) - s) / (1 / a - special.polygamma(1, a))
        return np.array([a, mean / a])
    if canonical == "weibull":
        top = data.max()
        scaled = data / top
        lg = np.log(scaled)

        def equation(k):
            dk = scaled ** k
            return np.sum(w * dk * lg) / np.sum(w * dk) - 1 / k - np.sum(w * lg) / n

        k = optimize.brentq(equation, 1e-3, 1e3)
        return np.array([top * (np.sum(w * scaled ** k) / n) ** (1 / k), k])
    expanded = np.repeat(data, w.astype(int))
    if canonical == "beta":
        a, b, _, _ = stats.beta.fit(expanded, floc=0, fscale=1)
        return np.array([a, b])
    if canonical == "loglogistic":
        c, _, scale = stats.fisk.fit(expanded, floc=0)
        return np.array([np.log(scale), 1 / c])
    if canonical == "extremevalue":
        loc, scale = stats.gumbel_l.fit(expanded)
        return np.array([loc, scale])
    if canonical == "generalizedextremevalue":
        c, loc, scale = stats.genextreme.fit(expanded)
        return np.array([-c, scale, loc])
    if canonical == "tlocationscale":
        nu, loc, scale = stats.t.fit(expanded)
        return np.array([loc, scale, nu])
    raise ValueError(f"mle does not support the {canonical} distribution")


def _loglik(canonical, theta, data, w, ntrials):
    entry = _tables()[canonical]
    try:
        dist = entry[2](*theta)
        values = dist.logpmf(data) if entry[3] else dist.logpdf(data)
    except Exception:
        return -np.inf
    return float(np.sum(w * values))


def mle(data, *, Distribution="Normal", Alpha=0.05, Frequency=None, NTrials=None, nargout=1):
    """Maximum likelihood parameter estimates with Wald confidence intervals (log scale for positive scale/shape parameters).

    phat = mle(data, Distribution="Gamma"); [phat, pci] = mle(data, Distribution="Weibull", Alpha=0.05, nargout=2).
    Estimates use the parameterizations listed for each distribution. Intervals use the numerical observed information (Wald).
    Supported: Normal, Lognormal, Exponential, Gamma, Weibull, Beta, Poisson, Binomial (NTrials), Geometric, Rayleigh, Uniform, Logistic, InverseGaussian, HalfNormal, LogLogistic, ExtremeValue, GeneralizedExtremeValue, tLocationScale. Uniform gets no interval.

    Example: mle([1.2, 0.8, 2.5, 1.9, 3.1, 0.7], Distribution="Gamma", nargout=2)
    """
    canonical, _ = _lookup(Distribution)
    x = _num(data, "data").ravel()
    if not np.isfinite(x).all() or x.size == 0:
        raise ValueError("data must contain finite values")
    w = np.ones_like(x) if Frequency is None else _num(Frequency, "Frequency").ravel()
    if w.shape != x.shape or (w < 0).any():
        raise ValueError("Frequency must be nonnegative with one entry per observation")
    alpha = float(_num(Alpha, "Alpha"))
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1")
    phat = _fit_params(canonical, x, w, None if NTrials is None else float(NTrials))
    n = w.sum()
    free = [i for i in range(len(phat))
            if not (canonical == "binomial" and i == 0)
            and not (canonical == "halfnormal" and i == 0)
            and canonical != "uniform"]
    ci = np.full((2, len(phat)), np.nan)
    if canonical in ("normal",) and n > 1:
        mean, s = phat
        s_unb = s * np.sqrt(n / (n - 1))
        t = stats.t.ppf(1 - alpha / 2, n - 1)
        ci[:, 0] = mean + np.array([-1, 1]) * t * s_unb / np.sqrt(n)
        ci[:, 1] = s_unb * np.sqrt((n - 1) / stats.chi2.ppf([1 - alpha / 2, alpha / 2], n - 1))
    elif free:
        z = stats.norm.ppf(1 - alpha / 2)
        theta0 = phat.copy()
        k = len(free)
        hessian = np.zeros((k, k))
        steps = np.maximum(np.abs(theta0[free]), 1e-2) * 1e-3

        def ll(delta):
            theta = theta0.copy()
            theta[free] += delta
            return _loglik(canonical, theta, x, w, NTrials)

        base = np.zeros(k)
        for i in range(k):
            for j in range(i, k):
                ei, ej = np.eye(k)[i] * steps[i], np.eye(k)[j] * steps[j]
                value = (ll(base + ei + ej) - ll(base + ei - ej) - ll(base - ei + ej) + ll(base - ei - ej)) / (4 * steps[i] * steps[j])
                hessian[i, j] = hessian[j, i] = value
        try:
            cov = np.linalg.inv(-hessian)
            se = np.sqrt(np.diag(cov))
        except np.linalg.LinAlgError:
            se = np.full(k, np.nan)
        positive = {"gamma": (0, 1), "weibull": (0, 1), "beta": (0, 1), "exponential": (0,), "poisson": (0,),
                    "rayleigh": (0,), "inversegaussian": (0, 1), "loglogistic": (1,), "logistic": (1,),
                    "extremevalue": (1,), "generalizedextremevalue": (1,), "tlocationscale": (1, 2),
                    "lognormal": (1,), "halfnormal": (1,)}.get(canonical, ())
        for pos, i in enumerate(free):
            if i in positive and phat[i] > 0:
                ci[:, i] = phat[i] * np.exp(np.array([-1, 1]) * z * se[pos] / phat[i])
            else:
                ci[:, i] = phat[i] + np.array([-1, 1]) * z * se[pos]
    elif canonical == "binomial":
        pass
    for i in range(len(phat)):
        if i not in free:
            ci[:, i] = phat[i] if canonical in ("binomial", "halfnormal") and i == 0 else ci[:, i]
    if canonical == "uniform":
        ci = np.vstack([phat, phat])
    return _outputs(nargout, phat.reshape(1, -1), ci)


# ----------------------------------------------------------------- copulas

_FAMILIES = {"gaussian": "gaussian", "t": "t", "clayton": "clayton", "frank": "frank", "gumbel": "gumbel"}


def _family(name):
    if not isinstance(name, str) or name.lower() not in _FAMILIES:
        raise ValueError("Copula family must be 'Gaussian', 't', 'Clayton', 'Frank', or 'Gumbel'")
    return _FAMILIES[name.lower()]


def _unit(u):
    u = _num(u, "U")
    if u.ndim != 2 or u.shape[1] < 2:
        raise ValueError("U must be an n-by-d matrix with d >= 2")
    if (u < 0).any() or (u > 1).any():
        raise ValueError("U must have values in [0, 1]")
    return u


def _corr(rho, d=None):
    r = _num(rho, "Rho")
    if r.size == 1 and d == 2 or (r.size == 1 and d is None):
        r = np.array([[1.0, r.item()], [r.item(), 1.0]])
    if r.ndim != 2 or r.shape[0] != r.shape[1] or not np.allclose(r, r.T) or not np.allclose(np.diag(r), 1):
        raise ValueError("Rho must be a symmetric correlation matrix with unit diagonal")
    if np.linalg.eigvalsh(r).min() <= 0:
        raise ValueError("Rho must be positive definite")
    return r


def _alpha(family, alpha):
    a = float(_num(alpha, "alpha"))
    if family == "clayton" and a <= 0 or family == "gumbel" and a < 1 or family == "frank" and a == 0:
        raise ValueError(f"Invalid {family} parameter")
    return a


def _archi_pdf(family, a, u, v):
    with np.errstate(all="ignore"):
        if family == "clayton":
            return (1 + a) * (u * v) ** (-1 - a) * (u ** -a + v ** -a - 1) ** (-2 - 1 / a)
        if family == "frank":
            den = (1 - np.exp(-a)) - (1 - np.exp(-a * u)) * (1 - np.exp(-a * v))
            return a * (1 - np.exp(-a)) * np.exp(-a * (u + v)) / den ** 2
        x, y = -np.log(u), -np.log(v)
        s = x ** a + y ** a
        return (np.exp(-s ** (1 / a)) * (x * y) ** (a - 1) / (u * v) * s ** (2 / a - 2)
                * (1 + (a - 1) * s ** (-1 / a)))


def copulapdf(family, u, param, nu=None):
    """Copula probability density at points in the unit hypercube.

    copulapdf('Gaussian', U, rho), copulapdf('t', U, rho, nu), copulapdf('Clayton'|'Frank'|'Gumbel', U, alpha) with bivariate U for Archimedean families.

    Example: copulapdf("Clayton", [[0.2, 0.3], [0.5, 0.6]], 1.5)
    """
    fam = _family(family)
    u = _unit(u)
    d = u.shape[1]
    with np.errstate(all="ignore"):
        if fam == "gaussian":
            r = _corr(param, d)
            z = stats.norm.ppf(u)
            quad = np.einsum("ij,jk,ik->i", z, np.linalg.inv(r) - np.eye(d), z)
            return np.exp(-0.5 * quad) / np.sqrt(np.linalg.det(r))
        if fam == "t":
            if nu is None:
                raise ValueError("The t copula needs nu")
            r, nu = _corr(param, d), float(_num(nu, "nu"))
            if nu <= 0:
                raise ValueError("nu must be positive")
            z = stats.t.ppf(u, nu)
            joint = stats.multivariate_t(np.zeros(d), r, df=nu).pdf(z)
            return np.atleast_1d(joint) / np.prod(stats.t.pdf(z, nu), axis=1)
        if d != 2:
            raise ValueError("Archimedean copula densities are bivariate")
        return _archi_pdf(fam, _alpha(fam, param), u[:, 0], u[:, 1])


def copulacdf(family, u, param, nu=None):
    """Copula cumulative distribution function.

    copulacdf('Gaussian', U, rho), copulacdf('t', U, rho, nu), copulacdf('Clayton'|'Frank'|'Gumbel', U, alpha) for d >= 2.
    Gaussian and t use numerical multivariate integration (scipy).

    Example: copulacdf("Gumbel", [[0.2, 0.3], [0.5, 0.6]], 2)
    """
    fam = _family(family)
    u = _unit(u)
    d = u.shape[1]
    with np.errstate(all="ignore"):
        if fam == "gaussian":
            r = _corr(param, d)
            z = np.clip(stats.norm.ppf(u), -40, 40)
            return np.array([stats.multivariate_normal(np.zeros(d), r).cdf(row) for row in z])
        if fam == "t":
            if nu is None:
                raise ValueError("The t copula needs nu")
            r, nu = _corr(param, d), float(_num(nu, "nu"))
            z = np.clip(stats.t.ppf(u, nu), -1e6, 1e6)
            dist = stats.multivariate_t(np.zeros(d), r, df=nu)
            return np.array([dist.cdf(row) for row in z])
        a = _alpha(fam, param)
        if fam == "clayton":
            return np.where((u == 0).any(axis=1), 0.0, np.maximum(np.sum(u ** -a, axis=1) - d + 1, 0) ** (-1 / a))
        if fam == "gumbel":
            return np.exp(-np.sum((-np.log(u)) ** a, axis=1) ** (1 / a))
        num = np.prod(np.expm1(-a * u), axis=1)
        return -np.log1p(num / np.expm1(-a) ** (d - 1)) / a


def _conditional_inverse(fam, a, u, t):
    if fam == "clayton":
        return ((t ** (-a / (1 + a)) - 1) * u ** -a + 1) ** (-1 / a)
    if fam == "frank":
        return -np.log1p(t * np.expm1(-a) / (t + (1 - t) * np.exp(-a * u))) / a

    def cond(v, uu, tt):  # d/du of the Gumbel copula
        x, y = -np.log(uu), -np.log(v)
        s = x ** a + y ** a
        return np.exp(-s ** (1 / a)) * s ** (1 / a - 1) * x ** (a - 1) / uu - tt

    return np.array([optimize.brentq(cond, 1e-300, 1 - 1e-16, args=(uu, tt), xtol=1e-14) for uu, tt in zip(u, t)])


def copularnd(family, param, n, nu=None, *, d=None, seed=None):
    """Random vectors from a copula.

    copularnd('Gaussian', rho, n), copularnd('t', rho, n, nu), copularnd('Clayton'|'Frank'|'Gumbel', alpha, n, d=2). Use seed for repeatable output.
    Archimedean d > 2 uses Marshall-Olkin sampling and needs a positive Frank parameter.

    Example: copularnd("Gaussian", [[1, 0.5], [0.5, 1]], 4, seed=1)
    """
    fam = _family(family)
    n = _integer(n, 1, "n")
    g = np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))
    if fam in ("gaussian", "t"):
        r = _corr(param)
        z = g.standard_normal((n, len(r))) @ np.linalg.cholesky(r).T
        if fam == "gaussian":
            return stats.norm.cdf(z)
        if nu is None:
            raise ValueError("The t copula needs nu")
        nu = float(_num(nu, "nu"))
        w = np.sqrt(nu / g.chisquare(nu, size=(n, 1)))
        return stats.t.cdf(z * w, nu)
    a = _alpha(fam, param)
    d = 2 if d is None else _integer(d, 2, "d")
    if d == 2:
        u, t = g.uniform(size=n), g.uniform(size=n)
        return np.column_stack([u, _conditional_inverse(fam, a, u, t)])
    e = g.exponential(size=(n, d))
    if fam == "clayton":
        v = g.gamma(1 / a, size=(n, 1))
        return (1 + e / v) ** (-1 / a)
    if fam == "frank":
        if a < 0:
            raise ValueError("Frank copula with d > 2 requires a positive parameter")
        v = g.logseries(1 - np.exp(-a), size=(n, 1))
        return -np.log1p(-(1 - np.exp(-a)) * np.exp(-e / v)) / a
    th = 1 / a
    angle, w = g.uniform(0, np.pi, size=(n, 1)), g.exponential(size=(n, 1))
    if th == 1:
        v = np.ones((n, 1))
    else:
        v = (np.sin((1 - th) * angle) / w) ** ((1 - th) / th) * np.sin(th * angle) / np.sin(angle) ** (1 / th)
    return np.exp(-(e / v) ** th)


def _debye1(a):
    return optimize_integral(a)


def optimize_integral(a):
    from scipy import integrate
    return integrate.quad(lambda t: t / np.expm1(t), 0, a)[0] / a


def _tau(fam, a):
    if fam == "clayton":
        return a / (a + 2)
    if fam == "gumbel":
        return 1 - 1 / a
    if fam == "frank":
        return 1 - 4 / a * (1 - _debye1(a))
    raise ValueError("Unsupported family")


def copulastat(family, param, nu=None, *, type="Kendall"):
    """Rank correlation implied by a copula parameter.

    copulastat('Gaussian', rho), copulastat('t', rho), copulastat('Clayton'|'Frank'|'Gumbel', alpha) with type 'Kendall' or 'Spearman'.
    Spearman is available for Gaussian only. Bivariate parameters (scalar rho) give a scalar; a correlation matrix gives a matrix.

    Example: copulastat("Clayton", 2)
    """
    fam = _family(family)
    kind = str(type).lower()
    if kind not in ("kendall", "spearman"):
        raise ValueError("type must be 'Kendall' or 'Spearman'")
    if fam in ("gaussian", "t"):
        r = _num(param, "Rho")
        if kind == "kendall":
            return 2 / np.pi * np.arcsin(r)
        if fam == "gaussian":
            return 6 / np.pi * np.arcsin(r / 2)
        raise ValueError("Spearman correlation is not supported for the t copula")
    if kind == "spearman":
        raise ValueError("Spearman correlation is supported for the Gaussian copula only")
    return _tau(fam, _alpha(fam, param))


def copulaparam(family, rho, *, type="Kendall"):
    """Copula parameter that gives a target rank correlation.

    copulaparam('Gaussian'|'t', r), copulaparam('Clayton'|'Frank'|'Gumbel', tau); type 'Kendall' (default) or 'Spearman' (Gaussian only).
    Clayton needs tau > 0 and Gumbel tau >= 0; Frank accepts any nonzero tau.

    Example: copulaparam("Gumbel", 0.5)
    """
    fam = _family(family)
    kind = str(type).lower()
    if kind not in ("kendall", "spearman"):
        raise ValueError("type must be 'Kendall' or 'Spearman'")
    r = _num(rho, "rho")
    if (np.abs(r) > 1).any():
        raise ValueError("Rank correlation must be within [-1, 1]")
    if fam in ("gaussian", "t"):
        if kind == "kendall":
            return np.sin(np.pi * r / 2)
        if fam == "gaussian":
            return 2 * np.sin(np.pi * r / 6)
        raise ValueError("Spearman correlation is not supported for the t copula")
    if kind == "spearman":
        raise ValueError("Spearman correlation is supported for the Gaussian copula only")
    if fam == "clayton":
        if (r <= 0).any():
            raise ValueError("Clayton requires positive Kendall tau")
        return 2 * r / (1 - r)
    if fam == "gumbel":
        if (r < 0).any() or (r >= 1).any():
            raise ValueError("Gumbel requires Kendall tau in [0, 1)")
        return 1 / (1 - r)

    def solve(tau):
        if tau == 0:
            raise ValueError("Frank requires nonzero tau")
        lo, hi = (1e-6, 700.0) if tau > 0 else (-700.0, -1e-6)
        return optimize.brentq(lambda a: _tau(fam, a) - tau, lo, hi)

    return np.vectorize(solve, otypes=[float])(r)


def copulafit(family, u, *, nargout=1):
    """Fit a copula to data in the unit hypercube.

    rho = copulafit('Gaussian', U); [rho, nu] = copulafit('t', U, nargout=2); alpha = copulafit('Clayton'|'Frank'|'Gumbel', U) (bivariate).
    Gaussian uses the correlation of the normal scores; t inverts Kendall tau for rho and maximizes the likelihood over nu; Archimedean maximizes the one-parameter likelihood. These are approximate relative to full maximum likelihood.

    Example: copulafit("Gaussian", [[0.1, 0.2], [0.4, 0.5], [0.7, 0.9], [0.9, 0.6], [0.3, 0.1]])
    """
    fam = _family(family)
    u = _unit(u)
    if (u <= 0).any() or (u >= 1).any():
        raise ValueError("U must lie strictly inside (0, 1)")
    n, d = u.shape
    if fam == "gaussian":
        z = stats.norm.ppf(u)
        c = z.T @ z / n
        s = np.sqrt(np.diag(c))
        return c / np.outer(s, s)
    if fam == "t":
        tau = np.array([[1.0 if i == j else stats.kendalltau(u[:, i], u[:, j])[0] for j in range(d)] for i in range(d)])
        rho = np.sin(np.pi * tau / 2)
        w, v = np.linalg.eigh(rho)
        rho = (v * np.maximum(w, 1e-8)) @ v.T
        s = np.sqrt(np.diag(rho))
        rho = rho / np.outer(s, s)
        nu = optimize.minimize_scalar(
            lambda x: -np.sum(np.log(copulapdf("t", u, rho, x))), bounds=(1.0, 200.0), method="bounded").x
        return _outputs(nargout, rho, nu)
    if d != 2:
        raise ValueError("Archimedean copula fitting is bivariate")
    lo, hi = {"clayton": (1e-4, 50), "gumbel": (1.0, 50), "frank": (1e-4, 50)}[fam]
    result = optimize.minimize_scalar(
        lambda a: -np.sum(np.log(_archi_pdf(fam, a, u[:, 0], u[:, 1]))), bounds=(lo, hi), method="bounded")
    best = result.x
    if fam == "frank":
        neg = optimize.minimize_scalar(
            lambda a: -np.sum(np.log(_archi_pdf(fam, a, u[:, 0], u[:, 1]))), bounds=(-50, -1e-4), method="bounded")
        if neg.fun < result.fun:
            best = neg.x
    return best


def numeric_statistics_dist_m28_groups():
    return {"Statistics": (pdf, cdf, icdf, random, mle, copulapdf, copulacdf, copularnd,
                           copulastat, copulaparam, copulafit)}
