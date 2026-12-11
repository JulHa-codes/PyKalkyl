"""M34 probability distribution objects (plain dicts): constructors, maximum-likelihood fitting, truncation, intervals."""

import math

import numpy as np
from scipy import integrate, optimize, special, stats

from .stats_util_m34 import alpha_value, hessian, jsonable, normal_quantile, num, pinv_cov, scalar, vec

INF = float("inf")


def _pos(*v):
    return all(np.isfinite(x) and x > 0 for x in v)


def _fin(*v):
    return all(np.isfinite(x) for x in v)


# canonical name -> definition
_SPECS = {}


def _define(name, label, params, defaults, example, factory, valid, *, discrete=False, positive=(), free=None):
    _SPECS[name.lower()] = {
        "name": name, "label": label, "params": params, "defaults": defaults, "example": example,
        "factory": factory, "valid": valid, "discrete": discrete, "positive": tuple(positive),
        "free": tuple(free) if free is not None else tuple(params),
    }


_define("Normal", "normal", ("mu", "sigma"), (0, 1), (1.5, 2), lambda m, s: stats.norm(m, s),
        lambda m, s: _fin(m) and _pos(s), positive=("sigma",))
_define("Lognormal", "lognormal", ("mu", "sigma"), (0, 1), (0.5, 0.8), lambda m, s: stats.lognorm(s, scale=math.exp(m)),
        lambda m, s: _fin(m) and _pos(s), positive=("sigma",))
_define("Exponential", "exponential", ("mu",), (1,), (2.5,), lambda m: stats.expon(scale=m),
        lambda m: _pos(m), positive=("mu",))
_define("Gamma", "gamma", ("a", "b"), (1, 1), (2, 3), lambda a, b: stats.gamma(a, scale=b),
        lambda a, b: _pos(a, b), positive=("a", "b"))
_define("Weibull", "Weibull", ("A", "B"), (1, 1), (2, 1.5), lambda a, b: stats.weibull_min(b, scale=a),
        lambda a, b: _pos(a, b), positive=("A", "B"))
_define("Beta", "beta", ("a", "b"), (1, 1), (2, 5), lambda a, b: stats.beta(a, b),
        lambda a, b: _pos(a, b), positive=("a", "b"))
_define("Uniform", "uniform", ("Lower", "Upper"), (0, 1), (1, 4), lambda lo, hi: stats.uniform(lo, hi - lo),
        lambda lo, hi: _fin(lo, hi) and hi > lo, free=())
_define("Poisson", "Poisson", ("lambda",), (1,), (4,), lambda m: stats.poisson(m),
        lambda m: _pos(m), discrete=True, positive=("lambda",))
_define("Binomial", "binomial", ("N", "p"), (1, 0.5), (10, 0.3), lambda n, p: stats.binom(int(n), p),
        lambda n, p: _fin(n, p) and n >= 1 and n == round(n) and 0 <= p <= 1, discrete=True, free=("p",))
_define("Rayleigh", "Rayleigh", ("B",), (1,), (2,), lambda b: stats.rayleigh(scale=b),
        lambda b: _pos(b), positive=("B",))
_define("Logistic", "logistic", ("mu", "sigma"), (0, 1), (1, 2), lambda m, s: stats.logistic(m, s),
        lambda m, s: _fin(m) and _pos(s), positive=("sigma",))
_define("Loglogistic", "log-logistic", ("mu", "sigma"), (0, 1), (1, 0.4), lambda m, s: stats.fisk(1 / s, scale=math.exp(m)),
        lambda m, s: _fin(m) and _pos(s), positive=("sigma",))
_define("HalfNormal", "half-normal", ("mu", "sigma"), (0, 1), (1, 2), lambda m, s: stats.halfnorm(m, s),
        lambda m, s: _fin(m) and _pos(s), positive=("sigma",), free=())
_define("InverseGaussian", "inverse Gaussian", ("mu", "lambda"), (1, 1), (2, 3), lambda m, lam: stats.invgauss(m / lam, scale=lam),
        lambda m, lam: _pos(m, lam), positive=("mu", "lambda"))
_define("Nakagami", "Nakagami", ("mu", "omega"), (1, 1), (2, 3), lambda m, w: stats.nakagami(m, scale=math.sqrt(w)),
        lambda m, w: _pos(w) and np.isfinite(m) and m >= 0.5, positive=("mu", "omega"))
_define("Rician", "Rician", ("s", "sigma"), (1, 1), (1, 0.5), lambda s, sg: stats.rice(s / sg, scale=sg),
        lambda s, sg: np.isfinite(s) and s >= 0 and _pos(sg), positive=("sigma",), free=())
_define("BirnbaumSaunders", "Birnbaum-Saunders", ("beta", "gamma"), (1, 1), (2, 0.5), lambda b, g: stats.fatiguelife(g, scale=b),
        lambda b, g: _pos(b, g), positive=("beta", "gamma"))
_define("ExtremeValue", "extreme value (minimum)", ("mu", "sigma"), (0, 1), (1, 2), lambda m, s: stats.gumbel_l(m, s),
        lambda m, s: _fin(m) and _pos(s), positive=("sigma",))
_define("GeneralizedExtremeValue", "generalized extreme value", ("k", "sigma", "mu"), (0, 1, 0), (0.2, 1.5, 3),
        lambda k, s, m: stats.genextreme(-k, m, s), lambda k, s, m: _fin(k, m) and _pos(s), positive=("sigma",))
_define("GeneralizedPareto", "generalized Pareto", ("k", "sigma", "theta"), (1, 1, 1), (0.2, 1.5, 1),
        lambda k, s, th: stats.genpareto(k, th, s), lambda k, s, th: _fin(k, th) and _pos(s), positive=("sigma",), free=())
_define("NegativeBinomial", "negative binomial", ("R", "p"), (1, 0.5), (3, 0.4), lambda r, p: stats.nbinom(r, p),
        lambda r, p: _pos(r) and np.isfinite(p) and 0 < p <= 1, discrete=True, free=())
_define("tLocationScale", "location-scale t", ("mu", "sigma", "nu"), (0, 1, 5), (1, 2, 6), lambda m, s, nu: stats.t(nu, m, s),
        lambda m, s, nu: _fin(m) and _pos(s, nu), positive=("sigma", "nu"))
_define("Triangular", "triangular", ("a", "b", "c"), (0, 0.5, 1), (0, 1, 4),
        lambda a, b, c: stats.triang((b - a) / (c - a), loc=a, scale=c - a),
        lambda a, b, c: _fin(a, b, c) and a <= b <= c and a < c, free=())
_define("Loguniform", "log-uniform", ("Lower", "Upper"), (1, 4), (1, 10), lambda lo, hi: stats.loguniform(lo, hi),
        lambda lo, hi: _pos(lo, hi) and hi > lo, free=())
_define("Burr", "Burr type XII", ("alpha", "c", "k"), (1, 1, 1), (2, 3, 1.5), lambda a, c, k: stats.burr12(c, k, scale=a),
        lambda a, c, k: _pos(a, c, k), positive=("alpha", "c", "k"), free=())


def _lookup(name):
    if not isinstance(name, str):
        raise TypeError("Distribution name must be a string")
    key = name.lower().replace(" ", "").replace("-", "").replace("_", "")
    aliases = {"norm": "normal", "logn": "lognormal", "exp": "exponential", "gam": "gamma", "wbl": "weibull",
               "unif": "uniform", "poiss": "poisson", "bino": "binomial", "rayl": "rayleigh", "ev": "extremevalue",
               "gev": "generalizedextremevalue", "gp": "generalizedpareto", "nbin": "negativebinomial",
               "invgauss": "inversegaussian", "bs": "birnbaumsaunders", "tls": "tlocationscale", "tri": "triangular"}
    key = aliases.get(key, key)
    if key not in _SPECS:
        raise ValueError(f"Unknown distribution name '{name}'")
    return _SPECS[key]


def _param_values(spec, args, kwargs):
    names = spec["params"]
    values = dict(zip(names, spec["defaults"]))
    if len(args) > len(names):
        raise ValueError(f"{spec['name']} takes at most {len(names)} parameter(s): {', '.join(names)}")
    for n, v in zip(names, args):
        values[n] = v
    lowered = {n.lower(): n for n in names}
    for key, v in kwargs.items():
        canon = lowered.get(key.rstrip("_").lower())
        if canon is None:
            raise ValueError(f"Unknown parameter '{key}' for {spec['name']}; expected {', '.join(names)}")
        values[canon] = v
    return [scalar(values[n], f"Parameter {n}") for n in names]


def _frozen(spec, values):
    return spec["factory"](*values)


def _truncated_stats(frozen, spec, lo, hi):
    """Mean, variance, median and IQR of a distribution restricted to [lo, hi]."""
    discrete = spec["discrete"]
    clo, chi = frozen.cdf(lo) if not discrete else frozen.cdf(math.ceil(lo) - 1), frozen.cdf(hi)
    mass = chi - clo
    if not mass > 0:
        raise ValueError("The truncation interval has no probability mass")
    if discrete:
        a = math.ceil(lo) if np.isfinite(lo) else int(frozen.ppf(1e-15))
        b = math.floor(hi) if np.isfinite(hi) else int(frozen.ppf(1 - 1e-15))
        k = np.arange(a, b + 1)
        w = frozen.pmf(k) / mass
        mean = float(np.sum(k * w))
        var = float(np.sum((k - mean) ** 2 * w))

        def q(p):
            target = clo + p * mass
            return float(frozen.ppf(min(target, 1 - 1e-15)))
    else:
        a, b = max(lo, frozen.ppf(1e-14)), min(hi, frozen.ppf(1 - 1e-14))
        mean = integrate.quad(lambda x: x * frozen.pdf(x), a, b, limit=200)[0] / mass
        var = integrate.quad(lambda x: (x - mean) ** 2 * frozen.pdf(x), a, b, limit=200)[0] / mass

        def q(p):
            return float(frozen.ppf(clo + p * mass))
    return mean, var, q(0.5), q(0.75) - q(0.25)


def _build(spec, values, truncation=None, fit=None):
    frozen = _frozen(spec, values)
    names = spec["params"]
    support = [float(v) for v in frozen.support()]
    if truncation is None:
        mean, var = (float(v) for v in frozen.stats("mv"))
        median, iqr = float(frozen.median()), float(frozen.ppf(0.75) - frozen.ppf(0.25))
        sup = support
    else:
        mean, var, median, iqr = _truncated_stats(frozen, spec, *truncation)
        sup = [max(support[0], truncation[0]), min(support[1], truncation[1])]
    obj = {
        "DistributionName": spec["name"], "IsTruncated": truncation is not None,
        "Truncation": list(truncation) if truncation is not None else None,
        "NumParameters": len(names), "ParameterNames": list(names), "ParameterValues": list(values),
        "Parameters": dict(zip(names, values)), "Mean": mean, "Variance": var,
        "Std": math.sqrt(var) if var >= 0 else float("nan"), "Median": median, "IQR": iqr,
        "Support": [None if not np.isfinite(s) else s for s in sup],
    }
    if fit is not None:
        obj.update(fit)
    return jsonable(obj)


def makedist(name, *args, **kwargs):
    """Create a probability distribution object (a dict) from a distribution name and its parameters.

    Parameters are given in the documented order, e.g. makedist("Normal", 1, 2), or by name, e.g. makedist("Gamma", a=2, b=3). Omitted parameters take standard defaults. The result lists ParameterNames, ParameterValues, Mean, Variance, Std, Median, IQR and Support (None marks an unbounded side). Supported names: Normal, Lognormal, Exponential, Gamma, Weibull, Beta, Uniform, Poisson, Binomial, Rayleigh, Logistic, Loglogistic, HalfNormal, InverseGaussian, Nakagami, Rician, BirnbaumSaunders, ExtremeValue, GeneralizedExtremeValue, GeneralizedPareto, NegativeBinomial, tLocationScale, Triangular, Loguniform and Burr. Use lambda_ as keyword for a parameter named lambda.

    Example: makedist("Gamma", a=2, b=3)
    """
    spec = _lookup(name)
    values = _param_values(spec, args, kwargs)
    if not spec["valid"](*values):
        raise ValueError(f"Invalid parameter values for the {spec['name']} distribution")
    return _build(spec, values)


def _constructor(spec):
    label = spec["label"]
    names = ", ".join(spec["params"])
    example = f"{spec['name']}Distribution(" + ", ".join(repr(v) for v in spec["example"]) + ")"

    def make(*args, **kwargs):
        values = _param_values(spec, args, kwargs)
        if not spec["valid"](*values):
            raise ValueError(f"Invalid parameter values for the {spec['name']} distribution")
        return _build(spec, values)

    make.__name__ = f"{spec['name']}Distribution"
    make.__qualname__ = make.__name__
    make.__doc__ = (
        f"Build a {label} distribution object (a dict) from its parameters.\n\n"
        f"Parameters in order: {names}; each may also be passed by name and defaults to a standard value. "
        "The dict holds the parameter values together with Mean, Variance, Std, Median, IQR and Support "
        "(None marks an unbounded side). It is the same object that makedist builds for this family.\n\n"
        f"Example: {example}"
    )
    return make


_CLASS_ORDER = ("Normal", "Lognormal", "Exponential", "Gamma", "Weibull", "Beta", "Uniform", "Poisson", "Binomial",
                "Rayleigh", "Logistic", "Loglogistic", "HalfNormal", "InverseGaussian", "Nakagami", "Rician",
                "BirnbaumSaunders", "ExtremeValue", "GeneralizedExtremeValue", "GeneralizedPareto", "NegativeBinomial",
                "tLocationScale", "Triangular", "Loguniform", "Burr")
CONSTRUCTORS = tuple(_constructor(_SPECS[n.lower()]) for n in _CLASS_ORDER)
globals().update({c.__name__: c for c in CONSTRUCTORS})


# ------------------------------------------------------------------ fitting

def _fit_params(spec, x, n_trials):
    key = spec["name"]
    n = x.size
    positive_only = {"Lognormal", "Gamma", "Weibull", "Rayleigh", "Loglogistic", "InverseGaussian", "Nakagami",
                     "BirnbaumSaunders", "Exponential"}
    if key in positive_only and np.any(x <= 0) and key != "Exponential":
        raise ValueError(f"{key} data must be positive")
    if key == "Exponential" and np.any(x < 0):
        raise ValueError("Exponential data must be nonnegative")
    if key == "Normal":
        if n < 2:
            raise ValueError("At least two observations are required")
        return [x.mean(), x.std(ddof=1)]
    if key == "Lognormal":
        lx = np.log(x)
        return [lx.mean(), lx.std(ddof=1)]
    if key == "Exponential":
        return [x.mean()]
    if key == "Gamma":
        a, _, b = stats.gamma.fit(x, floc=0)
        return [a, b]
    if key == "Weibull":
        c, _, scale = stats.weibull_min.fit(x, floc=0)
        return [scale, c]
    if key == "Beta":
        if np.any(x <= 0) or np.any(x >= 1):
            raise ValueError("Beta data must lie strictly between 0 and 1")
        a, b, _, _ = stats.beta.fit(x, floc=0, fscale=1)
        return [a, b]
    if key == "Uniform":
        return [x.min(), x.max()]
    if key == "Poisson":
        if np.any(x < 0) or np.any(x != np.round(x)):
            raise ValueError("Poisson data must be nonnegative integers")
        return [x.mean()]
    if key == "Binomial":
        if np.any(x < 0) or np.any(x != np.round(x)):
            raise ValueError("Binomial data must be nonnegative integers")
        trials = int(x.max()) if n_trials is None else int(n_trials)
        if trials < 1 or x.max() > trials:
            raise ValueError("N must be a positive integer not smaller than the largest count")
        return [trials, x.sum() / (trials * n)]
    if key == "Rayleigh":
        return [math.sqrt(np.mean(x**2) / 2)]
    if key == "Logistic":
        loc, scale = stats.logistic.fit(x)
        return [loc, scale]
    if key == "Loglogistic":
        loc, scale = stats.logistic.fit(np.log(x))
        return [loc, scale]
    if key == "InverseGaussian":
        mu = x.mean()
        return [mu, n / np.sum(1 / x - 1 / mu)]
    if key == "ExtremeValue":
        loc, scale = stats.gumbel_l.fit(x)
        return [loc, scale]
    if key == "tLocationScale":
        df, loc, scale = stats.t.fit(x)
        return [loc, scale, df]
    if key == "Nakagami":
        nu, _, scale = stats.nakagami.fit(x, floc=0)
        return [nu, scale**2]
    if key == "BirnbaumSaunders":
        c, _, scale = stats.fatiguelife.fit(x, floc=0)
        return [scale, c]
    if key == "GeneralizedExtremeValue":
        c, loc, scale = stats.genextreme.fit(x)
        return [-c, scale, loc]
    raise ValueError(f"Fitting is not supported for the {key} distribution")


def _nll(spec, values, x):
    if not spec["valid"](*values):
        return np.inf
    frozen = _frozen(spec, values)
    ll = frozen.logpmf(x) if spec["discrete"] else frozen.logpdf(x)
    return float(-np.sum(ll))


def fitdist(x, name, *, Frequency=None, N=None):
    """Fit a distribution to data by maximum likelihood and return it as a distribution object (dict).

    name selects the family (see makedist). Frequency gives integer replication counts per observation. For Binomial, N is the number of trials (default: the largest count). The Normal and Lognormal scale estimates use the unbiased divisor n-1. The result extends the makedist object with NumObservations, NLogL (negative log-likelihood), ParameterCovariance (inverse observed information of the free parameters, from finite differences) and FreeParameters. Supported: Normal, Lognormal, Exponential, Gamma, Weibull, Beta, Uniform, Poisson, Binomial, Rayleigh, Logistic, Loglogistic, InverseGaussian, ExtremeValue, tLocationScale, Nakagami, BirnbaumSaunders, GeneralizedExtremeValue.

    Example: fitdist([0.8, 1.9, 1.2, 2.6, 0.7, 1.5, 3.1, 2.2], "Gamma")
    """
    spec = _lookup(name)
    data = vec(x, "x", 2 if spec["name"] in ("Normal", "Lognormal") else 1)
    if Frequency is not None:
        freq = vec(Frequency, "Frequency")
        if freq.size != data.size or np.any(freq < 0) or np.any(freq != np.round(freq)):
            raise ValueError("Frequency must hold one nonnegative integer per observation")
        data = np.repeat(data, freq.astype(int))
        if data.size == 0:
            raise ValueError("Frequency removes every observation")
    if not np.all(np.isfinite(data)):
        raise ValueError("x must contain only finite values")
    values = [float(v) for v in _fit_params(spec, data, N)]
    if not spec["valid"](*values):
        raise ValueError("The data do not determine valid parameter values")
    free = spec["free"]
    cov = None
    if free:
        index = [spec["params"].index(f) for f in free]

        def objective(theta):
            trial = list(values)
            for i, t in zip(index, theta):
                trial[i] = t
            return _nll(spec, trial, data)

        H = hessian(objective, [values[i] for i in index], rel=1e-5)
        cov = pinv_cov(H).tolist()
    extra = {"NumObservations": int(data.size), "NLogL": _nll(spec, values, data),
             "ParameterCovariance": cov, "FreeParameters": list(free)}
    return _build(spec, values, fit=extra)


def _distribution_input(pd):
    if not isinstance(pd, dict) or "DistributionName" not in pd or "ParameterValues" not in pd:
        raise TypeError("pd must be a distribution object created by makedist or fitdist")
    spec = _lookup(pd["DistributionName"])
    values = [float(v) for v in pd["ParameterValues"]]
    return spec, values


def _bound(value, default, label):
    if value is None:
        return default
    array = np.asarray(value)
    if array.dtype.kind not in "buif" or array.size != 1 or np.isnan(float(array.ravel()[0])):
        raise TypeError(f"{label} must be a real scalar or None")
    return float(array.ravel()[0])


def truncate(pd, lower, upper):
    """Restrict a distribution object to the interval [lower, upper] and recompute its summary values.

    pd is a dict from makedist or fitdist. An already truncated object is narrowed to the intersection. Mean, Variance, Median and IQR refer to the conditional distribution (computed by numerical integration or summation); the result stores the interval in Truncation. Use None or inf for an open side.

    Example: truncate(makedist("Normal", 0, 1), 0, None)
    """
    spec, values = _distribution_input(pd)
    lo, hi = _bound(lower, -INF, "lower"), _bound(upper, INF, "upper")
    if pd.get("Truncation"):
        old_lo, old_hi = pd["Truncation"]
        lo, hi = max(lo, _bound(old_lo, -INF, "lower")), min(hi, _bound(old_hi, INF, "upper"))
    if not lo < hi:
        raise ValueError("lower must be smaller than upper")
    return _build(spec, values, truncation=(lo, hi))


def paramci(pd, *, Alpha=0.05):
    """Wald confidence intervals for the parameters of a fitted distribution object.

    pd must come from fitdist so that it carries ParameterCovariance. Returns an array with one row [lower, upper] per entry of ParameterNames; parameters that must stay positive use an interval on the logarithmic scale, others a symmetric normal interval. Parameters that were not estimated (fixed or without covariance) give NaN rows.

    Example: paramci(fitdist([0.8, 1.9, 1.2, 2.6, 0.7, 1.5, 3.1, 2.2], "Normal"))
    """
    spec, values = _distribution_input(pd)
    a = alpha_value(Alpha)
    cov = pd.get("ParameterCovariance")
    if cov is None:
        raise ValueError("pd does not carry a parameter covariance; fit it with fitdist first")
    cov = np.asarray(cov, float)
    free = list(pd.get("FreeParameters", spec["params"]))
    z = normal_quantile(a)
    out = np.full((len(values), 2), np.nan)
    for i, f in enumerate(free):
        j = spec["params"].index(f)
        se = math.sqrt(max(cov[i, i], 0.0))
        v = values[j]
        if f in spec["positive"] and v > 0:
            out[j] = [v * math.exp(-z * se / v), v * math.exp(z * se / v)]
        else:
            out[j] = [v - z * se, v + z * se]
    return out


def negloglik(pd, *, data=None):
    """Negative log-likelihood of a distribution object.

    Without data the value stored by fitdist (NLogL) is returned; with data the log-density (or log-mass) of the observations under the object's parameters is summed. Truncated objects are not supported with data.

    Example: negloglik(makedist("Normal", 0, 1), data=[0.1, -0.4, 1.2])
    """
    spec, values = _distribution_input(pd)
    if data is None:
        if "NLogL" not in pd:
            raise ValueError("pd has no stored NLogL; pass data or use a fitted object")
        return float(pd["NLogL"])
    if pd.get("IsTruncated"):
        raise ValueError("Truncated distribution objects are not supported here")
    return _nll(spec, values, vec(data, "data"))


def mlecov(params, data, *, pdf=None, logpdf=None, nloglf=None):
    """Asymptotic covariance of maximum-likelihood estimates, from a numerical Hessian.

    params is the parameter vector at the optimum. Describe the model by one callable: pdf(data, *params) or logpdf(data, *params) returning one value per observation, or nloglf(params, data) returning the total negative log-likelihood. Returns the inverse of the finite-difference Hessian of the negative log-likelihood.

    Example: mlecov([1.0, 2.0], [0.3, 1.8, 2.5, 1.1, 0.9, 2.2], logpdf=lambda x, m, s: -0.5 * ((x - m) / s) ** 2 - log(s))
    """
    theta = vec(params, "params")
    x = vec(data, "data")
    given = [f is not None for f in (pdf, logpdf, nloglf)]
    if sum(given) != 1:
        raise ValueError("Supply exactly one of pdf, logpdf or nloglf")
    for f in (pdf, logpdf, nloglf):
        if f is not None and not callable(f):
            raise TypeError("pdf, logpdf and nloglf must be callable")
    if nloglf is not None:
        def objective(t):
            return float(nloglf(t, x))
    elif logpdf is not None:
        def objective(t):
            return float(-np.sum(logpdf(x, *t)))
    else:
        def objective(t):
            return float(-np.sum(np.log(pdf(x, *t))))
    H = hessian(objective, theta, rel=1e-5)
    return pinv_cov(H)
