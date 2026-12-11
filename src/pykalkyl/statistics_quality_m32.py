"""M32 quality-control and effect-size commands (control charts, run rules, gauge R&R, effect sizes)."""

import math

import numpy as np
from scipy import integrate, optimize, special, stats

from .statistical_learning import _outputs


def _vector(value, label):
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise TypeError(f"{label} must be real numeric")
    return array.astype(float)


def _c4(n):
    n = np.asarray(n, dtype=float)
    return np.sqrt(2.0 / (n - 1)) * np.exp(special.gammaln(n / 2) - special.gammaln((n - 1) / 2))


def _d2_d3(n):
    """Mean and standard deviation of the range of n standard normal values."""
    cdf = stats.norm.cdf

    def first(x):
        return 1 - cdf(x) ** n - (1 - cdf(x)) ** n

    d2 = integrate.quad(first, -np.inf, np.inf)[0]

    # E[R^2] via the joint density of the extremes
    def tail(r):
        # P(range > r)
        value = integrate.quad(lambda x: n * stats.norm.pdf(x) * (cdf(x + r) - cdf(x)) ** (n - 1), -np.inf, np.inf)[0]
        return 1 - value

    second_moment = 2 * integrate.quad(lambda r: r * tail(r), 0, 12)[0]
    return d2, math.sqrt(max(second_moment - d2 * d2, 0.0))


def _groups(x, group):
    x = _vector(x, "X")
    if group is None:
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.ndim != 2:
            raise ValueError("X must be a vector or a matrix of subgroups (one row each)")
        return [row[~np.isnan(row)] for row in x]
    g = np.asarray(group).ravel()
    xv = x.ravel()
    if g.size != xv.size:
        raise ValueError("Group must have one entry per element of X")
    labels = sorted(set(g.tolist()))
    return [xv[(g == label) & ~np.isnan(xv)] for label in labels]


def controlchart(X, group=None, ChartType="xbar", NSigma=3, Lambda=0.4, Mean=None, Sigma=None,
                 Unit=1, Width=5, Sizes=None, nargout=1):
    """Control-chart statistics and limits for xbar, s, r, i, mr, ma, ewma, p, np, c and u charts.

    stats = controlchart(X, ChartType="xbar"); [stats, plotdata] = controlchart(X, group, ChartType="r", nargout=2).
    Rows of X are subgroups (or labels in group). Attribute charts (p, np) read counts in X and subgroup sizes from Sizes; u and c use Unit. Sigma defaults to the mean of s/c4 over subgroups (moving range over 1.128 for i/mr). plotdata holds pts, cl, lcl, ucl, ooc as arrays; mr drops the undefined first point. No plot is drawn; Laney charts are not implemented.

    Example: controlchart([[5.1, 4.9, 5.0], [5.3, 5.2, 4.8], [4.7, 5.0, 5.1], [5.0, 5.1, 4.9]], ChartType="xbar", nargout=2)
    """
    kind = ChartType.lower() if isinstance(ChartType, str) else None
    if kind not in ("xbar", "s", "r", "ewma", "i", "mr", "ma", "p", "np", "u", "c"):
        raise ValueError("Unsupported ChartType")
    ns = float(NSigma)
    if ns <= 0:
        raise ValueError("NSigma must be positive")
    out = {}
    if kind in ("p", "np", "u", "c"):
        counts = _vector(X, "X").ravel()
        if np.isnan(counts).any() or (counts < 0).any():
            raise ValueError("Counts must be nonnegative and not missing")
        if kind in ("p", "np"):
            size = np.full(counts.size, 1.0) if Sizes is None else np.broadcast_to(_vector(Sizes, "Sizes").ravel(), counts.shape)
            if (size <= 0).any() or (counts > size).any():
                raise ValueError("Sizes must be positive and at least the counts")
            pbar = counts.sum() / size.sum() if Mean is None else float(Mean)
            if kind == "p":
                pts, cl = counts / size, np.full(counts.size, pbar)
                se = np.sqrt(pbar * (1 - pbar) / size)
            else:
                pts, cl = counts, size * pbar
                se = np.sqrt(size * pbar * (1 - pbar))
            lcl, ucl = np.maximum(cl - ns * se, 0), cl + ns * se
            if kind == "p":
                ucl = np.minimum(ucl, 1.0)
            else:
                ucl = np.minimum(ucl, size)
            out = {"count": counts, "mu": float(pbar), "n": size}
        else:
            unit = np.broadcast_to(_vector(Unit, "Unit").ravel(), counts.shape).astype(float)
            if (unit <= 0).any():
                raise ValueError("Unit must be positive")
            m = counts.sum() / unit.sum() if Mean is None else float(Mean)
            if kind == "u":
                pts, cl = counts / unit, np.full(counts.size, m)
                se = np.sqrt(m / unit)
            else:
                pts, cl = counts, np.full(counts.size, m * unit.mean() if Mean is None else m)
                se = np.sqrt(cl)
            lcl, ucl = np.maximum(cl - ns * se, 0), cl + ns * se
            out = {"count": counts, "mu": float(m), "n": unit}
        plot = {"pts": pts, "cl": cl, "lcl": lcl, "ucl": ucl, "se": se}
    elif kind in ("i", "mr", "ma", "ewma"):
        x = _vector(X, "X").ravel()
        if group is not None:
            groups = _groups(X, group)
            x = np.array([g.mean() for g in groups])
        if np.isnan(x).any() or x.size < 2:
            raise ValueError("Needs at least two observations without missing values")
        mr = np.abs(np.diff(x))
        sigma = float(Sigma) if Sigma is not None else float(mr.mean() / 1.128)
        mean = float(Mean) if Mean is not None else float(x.mean())
        out = {"mean": x, "i": np.arange(1, x.size + 1), "mr": mr, "mu": mean, "sigma": sigma}
        if kind == "i":
            pts, cl = x, np.full(x.size, mean)
            se = np.full(x.size, sigma)
            lcl, ucl = cl - ns * se, cl + ns * se
        elif kind == "mr":
            d2, d3 = 1.128, 0.8525
            cl = np.full(mr.size, d2 * sigma)
            se = np.full(mr.size, d3 * sigma)
            pts, lcl, ucl = mr, np.maximum(cl - ns * se, 0), cl + ns * se
        elif kind == "ma":
            w = int(Width)
            if w < 1:
                raise ValueError("Width must be at least 1")
            pts = np.array([x[max(0, i - w + 1):i + 1].mean() for i in range(x.size)])
            counts = np.minimum(np.arange(1, x.size + 1), w)
            se = sigma / np.sqrt(counts)
            cl = np.full(x.size, mean)
            lcl, ucl = cl - ns * se, cl + ns * se
            out["ma"] = pts
        else:
            lam = float(Lambda)
            if not 0 < lam <= 1:
                raise ValueError("Lambda must lie in (0, 1]")
            z = np.empty(x.size)
            prev = mean
            for i, v in enumerate(x):
                prev = lam * v + (1 - lam) * prev
                z[i] = prev
            pts = z
            se = sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * np.arange(1, x.size + 1))))
            cl = np.full(x.size, mean)
            lcl, ucl = cl - ns * se, cl + ns * se
        plot = {"pts": pts, "cl": cl, "lcl": lcl, "ucl": ucl, "se": se}
    else:
        subgroups = _groups(X, group)
        sizes = np.array([g.size for g in subgroups])
        if (sizes < 2).any():
            raise ValueError("Each subgroup needs at least two observations")
        means = np.array([g.mean() for g in subgroups])
        sds = np.array([g.std(ddof=1) for g in subgroups])
        ranges = np.array([g.max() - g.min() for g in subgroups])
        sigma = float(Sigma) if Sigma is not None else float(np.mean(sds / _c4(sizes)))
        mean = float(Mean) if Mean is not None else float(np.average(means, weights=sizes))
        out = {"mean": means, "std": sds, "range": ranges, "n": sizes, "i": np.arange(1, sizes.size + 1),
               "mu": mean, "sigma": sigma}
        if kind == "xbar":
            se = sigma / np.sqrt(sizes)
            pts, cl = means, np.full(sizes.size, mean)
            lcl, ucl = cl - ns * se, cl + ns * se
        elif kind == "s":
            c4 = _c4(sizes)
            cl = c4 * sigma
            se = sigma * np.sqrt(1 - c4 * c4)
            pts, lcl, ucl = sds, np.maximum(cl - ns * se, 0), cl + ns * se
        else:
            table = {int(k): _d2_d3(int(k)) for k in set(sizes.tolist())}
            d2 = np.array([table[int(k)][0] for k in sizes])
            d3 = np.array([table[int(k)][1] for k in sizes])
            cl, se = d2 * sigma, d3 * sigma
            pts, lcl, ucl = ranges, np.maximum(cl - ns * se, 0), cl + ns * se
        plot = {"pts": pts, "cl": cl, "lcl": lcl, "ucl": ucl, "se": se}
    plot["ooc"] = ((plot["pts"] < plot["lcl"]) | (plot["pts"] > plot["ucl"])).astype(float)
    if nargout == 1:
        return out
    return _outputs(nargout, out, plot)


_WE = {
    "we1": ("above", 3, 1, 1), "we2": ("above", 2, 2, 3), "we3": ("above", 1, 4, 5), "we4": ("above", 0, 8, 8),
    "we5": ("below", 3, 1, 1), "we6": ("below", 2, 2, 3), "we7": ("below", 1, 4, 5), "we8": ("below", 0, 8, 8),
}
_N = {"n1": None, "n2": None, "n3": None, "n4": None, "n5": None, "n6": None, "n7": None, "n8": None}
_ALL = tuple(_WE) + ("we9", "we10") + tuple(_N)


def _k_of_m(cond, k, m):
    n = cond.size
    result = np.zeros(n, dtype=bool)
    for i in range(m - 1, n):
        window = cond[i - m + 1:i + 1]
        if cond[i] and window.sum() >= k:
            result[i] = True
    return result


def _rule(name, x, cl, se):
    z = (x - cl) / se
    if name in _WE:
        side, mult, k, m = _WE[name]
        cond = z > mult if side == "above" else z < -mult
        return _k_of_m(cond, k, m)
    if name == "we9" or name == "n7":
        return _k_of_m(np.abs(z) < 1, 15, 15)
    if name == "we10":
        return _k_of_m(np.abs(z) > 1, 8, 8) & (_k_of_m(z > 1, 8, 8) | _k_of_m(z < -1, 8, 8))
    if name == "n1":
        return np.abs(z) > 3
    if name == "n2":
        return _k_of_m(z > 0, 9, 9) | _k_of_m(z < 0, 9, 9)
    if name == "n3":
        out = np.zeros(x.size, dtype=bool)
        d = np.diff(x)
        for i in range(5, x.size):
            w = d[i - 5:i]
            out[i] = bool(np.all(w > 0) or np.all(w < 0))
        return out
    if name == "n4":
        out = np.zeros(x.size, dtype=bool)
        d = np.sign(np.diff(x))
        for i in range(13, x.size):
            w = d[i - 13:i]
            out[i] = bool(np.all(w != 0) and np.all(w[1:] == -w[:-1]))
        return out
    if name == "n5":
        return _k_of_m(z > 2, 2, 3) | _k_of_m(z < -2, 2, 3)
    if name == "n6":
        return _k_of_m(z > 1, 4, 5) | _k_of_m(z < -1, 4, 5)
    if name == "n8":
        return _k_of_m(np.abs(z) > 1, 8, 8)
    raise ValueError(f"Unknown rule '{name}'")


def controlrules(rules, X, cl, se, nargout=1):
    """Flag points that break Western Electric (we1-we10) or Nelson (n1-n8) run rules.

    R = controlrules("we2", x, cl, se); [R, applied] = controlrules(["we1", "n2"], x, 0, 1, nargout=2); "we" and "n" select whole families.
    R has one 0/1 column per rule (a vector for one rule); a flag marks the last point of a violating run. Points with NaN in x, cl or se never flag.

    Example: controlrules("we1", [0.5, 3.4, -0.2, 1.0], 0, 1)
    """
    names = [rules] if isinstance(rules, str) else list(rules)
    expanded = []
    for r in names:
        if not isinstance(r, str):
            raise TypeError("Rule names must be strings")
        key = r.lower()
        if key == "we":
            expanded += [k for k in _ALL if k.startswith("we")]
        elif key == "n":
            expanded += [k for k in _ALL if k.startswith("n")]
        elif key in _ALL:
            expanded.append(key)
        else:
            raise ValueError(f"Unknown rule '{r}'")
    x = _vector(X, "X").ravel()
    c = np.broadcast_to(_vector(cl, "CL").ravel(), x.shape) if np.size(cl) in (1, x.size) else None
    s = np.broadcast_to(_vector(se, "SE").ravel(), x.shape) if np.size(se) in (1, x.size) else None
    if c is None or s is None:
        raise ValueError("CL and SE must be scalars or match X")
    valid = ~(np.isnan(x) | np.isnan(c) | np.isnan(s))
    if (s[valid] <= 0).any():
        raise ValueError("SE must be positive")
    columns = []
    for name in expanded:
        xs = np.where(valid, x, np.nan)
        # run over the valid points only (missing points are skipped, not bridged)
        flags = np.zeros(x.size, dtype=bool)
        idx = np.flatnonzero(valid)
        if idx.size:
            flags[idx] = _rule(name, x[idx], c[idx], s[idx])
        columns.append(flags)
    R = np.column_stack(columns) if len(columns) > 1 else columns[0]
    return _outputs(nargout, R.astype(float), expanded)


def _crossed(y, part, operator):
    y = _vector(y, "Y").ravel()
    part = np.asarray(part).ravel()
    if part.size != y.size:
        raise ValueError("Part must match Y in length")
    parts = sorted(set(part.tolist()))
    if operator is None:
        ops = [0]
        operator = np.zeros(y.size)
    else:
        operator = np.asarray(operator).ravel()
        if operator.size != y.size:
            raise ValueError("Operator must match Y in length")
        ops = sorted(set(operator.tolist()))
    cells = {}
    for yi, pi, oi in zip(y, part.tolist(), operator.tolist()):
        cells.setdefault((pi, oi), []).append(yi)
    counts = {len(v) for v in cells.values()}
    if len(cells) != len(parts) * len(ops) or len(counts) != 1:
        raise ValueError("Gauge R&R requires a balanced crossed design (same replicates in every part/operator cell)")
    r = counts.pop()
    data = np.array([[cells[(p, o)] for o in ops] for p in parts], dtype=float)
    return data


def gagerr(y, part, operator=None, SigmaMultiplier=5.15, Model="linear", Spec=None, nargout=1):
    """Gauge repeatability and reproducibility from a balanced crossed study (ANOVA method).

    results = gagerr(y, part, operator); [results, stats] = gagerr(y, [part operator], nargout=2); Model="linear" or "interaction".
    results rows: Gage R&R, Repeatability, Reproducibility, Operator, Part*Operator, Part-to-part; columns Variance, PercentVariance, Sigma, StudyVariation, PercentStudyVariation. stats holds ndc (2 * part sigma / gage sigma), prr, ptr (NaN-free: 0 without Spec) and SigmaMultiplier. Random operators only; negative variance estimates are set to zero.

    Example: gagerr([2.1, 2.0, 2.4, 2.5, 3.1, 3.0, 3.3, 3.4, 4.0, 4.1, 4.4, 4.2], [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], [1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2])
    """
    if operator is None:
        g = np.asarray(part)
        if g.ndim == 2 and g.shape[1] == 2:
            part, operator = g[:, 0], g[:, 1]
    if Model not in ("linear", "interaction"):
        raise ValueError("Model must be 'linear' or 'interaction'")
    mult = float(SigmaMultiplier)
    if mult <= 0:
        raise ValueError("SigmaMultiplier must be positive")
    data = _crossed(y, part, operator)  # parts x operators x replicates
    p, o, r = data.shape
    if p < 2:
        raise ValueError("At least two parts are required")
    grand = data.mean()
    pm, om = data.mean(axis=(1, 2)), data.mean(axis=(0, 2))
    cm = data.mean(axis=2)
    ss_part = o * r * np.sum((pm - grand) ** 2)
    ss_op = p * r * np.sum((om - grand) ** 2)
    ss_cell = r * np.sum((cm - grand) ** 2)
    ss_int = ss_cell - ss_part - ss_op
    ss_err = np.sum((data - cm[..., None]) ** 2)
    if o == 1:
        ss_op = ss_int = 0.0
        df_part, df_err = p - 1, p * (r - 1)
        if df_err <= 0:
            raise ValueError("Replicates are needed to estimate repeatability")
        ms_part, ms_err = ss_part / df_part, ss_err / df_err
        v_e, v_op, v_int = ms_err, 0.0, 0.0
        v_part = max((ms_part - ms_err) / r, 0.0)
    else:
        df_part, df_op, df_int, df_err = p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)
        ms_part, ms_op, ms_int = ss_part / df_part, ss_op / df_op, ss_int / df_int
        if Model == "interaction":
            if df_err <= 0:
                raise ValueError("Replicates are needed for the interaction model")
            ms_err = ss_err / df_err
            v_e = ms_err
            v_int = max((ms_int - ms_err) / r, 0.0)
            v_op = max((ms_op - ms_int) / (p * r), 0.0)
            v_part = max((ms_part - ms_int) / (o * r), 0.0)
        else:
            df_res = df_err + df_int
            ms_err = (ss_err + ss_int) / df_res
            v_e, v_int = ms_err, 0.0
            v_op = max((ms_op - ms_err) / (p * r), 0.0)
            v_part = max((ms_part - ms_err) / (o * r), 0.0)
    v_repro = v_op + v_int
    v_grr = v_e + v_repro
    v_total = v_grr + v_part
    var = np.array([v_grr, v_e, v_repro, v_op, v_int, v_part])
    sigma = np.sqrt(var)
    study = mult * sigma
    results = np.column_stack([var, 100 * var / v_total, sigma, study, 100 * sigma / math.sqrt(v_total)])
    ndc = 2 * math.sqrt(v_part) / math.sqrt(v_grr) if v_grr > 0 else 0.0
    ptr = 0.0
    if Spec is not None:
        spec = _vector(Spec, "Spec").ravel()
        if spec.size != 2 or spec[1] <= spec[0]:
            raise ValueError("Spec must be [lower, upper]")
        ptr = mult * math.sqrt(v_grr) / (spec[1] - spec[0])
    info = {"ndc": float(ndc), "prr": float(100 * math.sqrt(v_grr / v_total)), "ptr": float(ptr),
            "SigmaMultiplier": mult}
    return _outputs(nargout, results, info)


def _hedges_j(df):
    return math.exp(special.gammaln(df / 2) - 0.5 * math.log(df / 2) - special.gammaln((df - 1) / 2))


def _bootstrap(stat, samples, alpha, count, seed):
    rng = np.random.default_rng(seed)
    values = np.empty(count)
    for i in range(count):
        values[i] = stat(*[s[rng.integers(0, s.size, s.size)] for s in samples])
    return np.quantile(values, [alpha / 2, 1 - alpha / 2])


def _cliff(x, y):
    return float((np.sign(x[:, None] - y[None, :])).mean())


def _ks(x, y):
    return float(stats.ks_2samp(x, y).statistic)


def meanEffectSize(X, Y=None, Effect="meandiff", Mean=0.0, Paired=False, Alpha=0.05, NumBootstraps=1000, seed=0):
    """Effect size between two samples (or one sample against a mean) with a confidence interval.

    r = meanEffectSize(x, y, Effect="cohen"); effects: meandiff (default), cohen (bias-corrected, Hedges g), glass, cliff, kstest, mediandiff. One-sample form takes Mean.
    Returns {"Effect": value, "ConfidenceIntervals": [lower, upper]}. meandiff uses t intervals and cohen a noncentral-t inversion; the other effects use a seeded percentile bootstrap (NumBootstraps resamples). Paired=True analyses differences for meandiff and cohen.

    Example: meanEffectSize([5.1, 4.8, 5.6, 5.0, 5.3], [4.2, 4.6, 4.9, 4.4, 4.7], Effect="cohen")
    """
    kinds = ("meandiff", "cohen", "glass", "cliff", "kstest", "mediandiff")
    kind = Effect.lower() if isinstance(Effect, str) else None
    if kind not in kinds:
        raise ValueError(f"Effect must be one of {kinds}")
    alpha = float(Alpha)
    if not 0 < alpha < 1:
        raise ValueError("Alpha must lie in (0, 1)")
    x = _vector(X, "X").ravel()
    x = x[~np.isnan(x)]
    if Y is None:
        if kind not in ("meandiff", "cohen"):
            raise ValueError("This effect needs two samples")
        one, mu0 = x, float(Mean)
    else:
        y = _vector(Y, "Y").ravel()
        if Paired:
            if x.size != y.size:
                raise ValueError("Paired samples need equal length")
            if kind not in ("meandiff", "cohen"):
                raise ValueError("Paired data support meandiff and cohen only")
            one, mu0 = x - y, 0.0
        else:
            one = None
            y = y[~np.isnan(y)]
    if Y is None or Paired:
        n = one.size
        if n < 2:
            raise ValueError("At least two observations are required")
        sd = one.std(ddof=1)
        if kind == "meandiff":
            d = one.mean() - mu0
            h = stats.t.ppf(1 - alpha / 2, n - 1) * sd / math.sqrt(n)
            return {"Effect": float(d), "ConfidenceIntervals": [float(d - h), float(d + h)]}
        df = n - 1
        t = (one.mean() - mu0) / (sd / math.sqrt(n))
        j = _hedges_j(df)
        lo, hi = _nct_ci(t, df, alpha)
        scale = j / math.sqrt(n)
        return {"Effect": float(j * t / math.sqrt(n)), "ConfidenceIntervals": [float(lo * scale), float(hi * scale)]}
    nx, ny = x.size, y.size
    if nx < 2 or ny < 2:
        raise ValueError("Each sample needs at least two observations")
    if kind == "meandiff":
        d = x.mean() - y.mean()
        vx, vy = x.var(ddof=1), y.var(ddof=1)
        df = nx + ny - 2
        sp = math.sqrt(((nx - 1) * vx + (ny - 1) * vy) / df)
        h = stats.t.ppf(1 - alpha / 2, df) * sp * math.sqrt(1 / nx + 1 / ny)
        return {"Effect": float(d), "ConfidenceIntervals": [float(d - h), float(d + h)]}
    if kind == "cohen":
        df = nx + ny - 2
        sp = math.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / df)
        j = _hedges_j(df)
        t = (x.mean() - y.mean()) / (sp * math.sqrt(1 / nx + 1 / ny))
        lo, hi = _nct_ci(t, df, alpha)
        scale = j * math.sqrt(1 / nx + 1 / ny)
        return {"Effect": float(j * (x.mean() - y.mean()) / sp), "ConfidenceIntervals": [float(lo * scale), float(hi * scale)]}
    stat = {
        "glass": lambda a, b: (a.mean() - b.mean()) / a.std(ddof=1),
        "cliff": _cliff,
        "kstest": _ks,
        "mediandiff": lambda a, b: np.median(a) - np.median(b),
    }[kind]
    ci = _bootstrap(stat, (x, y), alpha, int(NumBootstraps), seed)
    return {"Effect": float(stat(x, y)), "ConfidenceIntervals": [float(ci[0]), float(ci[1])]}


def _nct_ci(t, df, alpha):
    """Noncentrality interval such that the observed t is at the (1-a/2, a/2) quantiles."""
    def solve(prob):
        f = lambda ncp: stats.nct.cdf(t, df, ncp) - prob
        lo, hi = t - 10.0, t + 10.0
        while f(lo) < 0:
            lo -= 10
        while f(hi) > 0:
            hi += 10
        return optimize.brentq(f, lo, hi, xtol=1e-12)
    return solve(1 - alpha / 2), solve(alpha / 2)


def numeric_stats_m32_quality_groups():
    return {"Quality and effect size": (controlchart, controlrules, gagerr, meanEffectSize)}
