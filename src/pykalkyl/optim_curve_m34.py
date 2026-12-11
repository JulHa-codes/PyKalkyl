"""Curve and surface fitting additions (M34): smoothing, thin-plate and polynomial surfaces, spline curves."""

import re
from math import factorial

import numpy as np

from .optim_util_m34 import choice, integer, outputs, real_array, vector

_SMOOTH_METHODS = ("moving", "lowess", "loess", "sgolay", "rlowess", "rloess")


def _local_estimate(x, y, i, span, degree, weights, kind, fallback=None):
    """Fit one local polynomial around sample i and return its value at x[i]."""
    n = x.size
    if kind == "window":
        half = (span - 1) // 2
        start = min(max(i - half, 0), n - span)
        idx = np.arange(start, start + span)
        w = np.ones(span) * weights[idx]
    else:
        dist = np.abs(x - x[i])
        idx = np.argsort(dist, kind="stable")[:span]
        reach = dist[idx].max()
        w = np.ones(idx.size) if reach == 0 else (1 - (dist[idx] / reach) ** 3) ** 3
        w = w * weights[idx]
    xs = x[idx] - x[i]
    deg = min(degree, max(np.unique(xs).size - 1, 0))
    sw = np.sqrt(w)
    design = np.vander(xs, deg + 1, increasing=True) * sw[:, None]
    if not np.any(sw > 0):
        return y[i] if fallback is None else fallback
    coef = np.linalg.lstsq(design, y[idx] * sw, rcond=None)[0]
    return coef[0]


def smooth(*args, degree=2):
    """Smooth a data vector with a moving average or a local regression.

    Call as smooth(y), smooth(y, span), smooth(y, span, method), smooth(y, span, 'sgolay', degree)
    or with leading sample sites x. method is 'moving' (default, window shrinks symmetrically at
    the ends), 'lowess' (local lines), 'loess' (local parabolas), 'sgolay' (local polynomials of
    the given degree, uniform weights) or the robust variants 'rlowess' and 'rloess'. The default
    span is 5 samples; a span below 1 is a fraction of the sample count. Moving-average and
    sgolay spans are forced to an odd count. The result has the shape of y.

    Example: ys = smooth([1, 3, 2, 5, 4, 6, 8, 7], 3)
    """
    items = list(args)
    if not items:
        raise ValueError("Supply the data vector y")
    first = items.pop(0)
    if items and not isinstance(items[0], str) and np.size(items[0]) > 1:
        x = vector(first, "x")
        y_in = real_array(items.pop(0), "y")
    else:
        y_in = real_array(first, "y")
        x = None
    y = y_in.reshape(-1)
    n = y.size
    if n == 0:
        raise ValueError("y must be a nonempty vector")
    if x is None:
        x = np.arange(1.0, n + 1)
    elif x.size != n:
        raise ValueError("x and y must have the same length")
    span = 5.0
    if items and not isinstance(items[0], str):
        span = vector(items.pop(0), "span", size=1)[0]
    method = "moving"
    if items and isinstance(items[0], str):
        method = choice(items.pop(0), _SMOOTH_METHODS, "method")
    if items:
        degree = items.pop(0)
    if items:
        raise ValueError("Too many input arguments")
    degree = integer(degree, 0, "degree")
    if span <= 0:
        raise ValueError("span must be positive")
    count = int(round(span * n)) if span < 1 else int(span)
    count = max(1, min(count, n))
    if method in ("moving", "sgolay"):
        count = count if count % 2 else count - 1
        count = max(1, count)
    if method == "moving":
        half = (count - 1) // 2
        csum = np.concatenate(([0.0], np.cumsum(y)))
        result = np.empty(n)
        for i in range(n):
            h = min(half, i, n - 1 - i)
            result[i] = (csum[i + h + 1] - csum[i - h]) / (2 * h + 1)
        return result.reshape(y_in.shape)
    if method == "sgolay":
        if count <= degree:
            raise ValueError("The span must exceed the polynomial degree")
        weights, kind, deg = np.ones(n), "window", degree
    else:
        deg = 1 if method.endswith("lowess") else 2
        weights, kind = np.ones(n), "nearest"
    result = np.array([_local_estimate(x, y, i, count, deg, weights, kind) for i in range(n)])
    if method.startswith("r"):
        for _ in range(5):
            resid = y - result
            scale = np.median(np.abs(resid))
            if scale <= 1e-7 * np.mean(np.abs(y)):
                break
            u = resid / (6 * scale)
            weights = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
            result = np.array([_local_estimate(x, y, i, count, deg, weights, kind, result[i]) for i in range(n)])
    return result.reshape(y_in.shape)


def _tps_kernel(a, b):
    """Radial kernel r^2 log r / (8 pi) between two point sets (columns are points)."""
    d2 = ((a[:, :, None] - b[:, None, :]) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = np.where(d2 > 0, d2 * np.log(d2) / 2, 0.0)
    return kernel / (8 * np.pi)


def tpaps(x, y, p=None, *, Weights=None, nargout=1):
    """Fit a smoothing thin-plate spline to scattered samples in the plane.

    x is 2-by-n (one site per column) and y has n values. The surface minimizes
    p*sum(w*(y-f)^2) + (1-p)*integral of the squared second derivatives; p=1 interpolates and p=0
    gives the best plane. Without p, p = 1/(1+h^2/6) is used, with h the mean site spacing
    (a heuristic default). Returns a dict (evaluate with feval) and, with nargout 2 or 3, the
    fitted values at the sites and the smoothing parameter used.

    Example: f = tpaps([[0, 1, 0, 1, 0.5], [0, 0, 1, 1, 0.5]], [0, 1, 1, 2, 1.1], 0.9)
    """
    sites = real_array(x, "x")
    values = vector(y, "y")
    if sites.ndim != 2 or sites.shape[0] != 2:
        if sites.ndim == 2 and sites.shape[1] == 2 and sites.shape[0] == values.size:
            sites = sites.T
        else:
            raise ValueError("x must have two rows, one site per column")
    n = sites.shape[1]
    if values.size != n or n < 3:
        raise ValueError("Supply at least 3 sites and one value per site")
    w = np.ones(n) if Weights is None else vector(Weights, "Weights", size=n)
    if np.any(w <= 0):
        raise ValueError("Weights must be positive")
    poly = np.column_stack((np.ones(n), sites.T))
    if np.linalg.matrix_rank(poly) < 3:
        raise ValueError("The sites must not all lie on one line")
    if p is None:
        area = max(np.ptp(sites[0]) * np.ptp(sites[1]), 1e-300)
        h2 = area / n
        rho = 1.0 / (1.0 + h2 / 6.0)
    else:
        rho = float(vector(p, "p", size=1)[0])
        if not 0 <= rho <= 1:
            raise ValueError("p must lie between 0 and 1")
    kernel = _tps_kernel(sites, sites)
    lam = 0.0 if rho == 1 else (1 - rho) / rho if rho > 0 else np.inf
    if np.isinf(lam):
        coef = np.zeros(n)
        plane = np.linalg.lstsq(poly * np.sqrt(w)[:, None], values * np.sqrt(w), rcond=None)[0]
    else:
        system = np.zeros((n + 3, n + 3))
        system[:n, :n] = kernel + lam * np.diag(1.0 / w)
        system[:n, n:] = poly
        system[n:, :n] = poly.T
        solution = np.linalg.solve(system, np.concatenate((values, np.zeros(3))))
        coef, plane = solution[:n], solution[n:]
    fit = {"form": "tps", "Sites": sites, "Coefficients": coef, "Polynomial": plane,
           "SmoothingParameter": rho}
    fitted = kernel @ coef + poly @ plane
    return outputs(nargout, fit, fitted, rho)


def _poly_terms(i, j):
    top = max(i, j)
    return [(a, b) for a in range(i + 1) for b in range(j + 1) if a + b <= top]


def sfit(fittype, x, y, z, *, Weights=None, nargout=1):
    """Fit a surface z = f(x, y) to scattered samples.

    fittype is 'polyij' (i, j from 1 to 5; terms x^a y^b with a<=i, b<=j, a+b<=max(i,j), listed in the
    returned Terms, solved by weighted least squares) or an interpolant: 'linearinterp', 'nearestinterp', 'cubicinterp',
    'thinplateinterp'. Returns a dict (evaluate with feval) and, with nargout=2, a goodness-of-fit
    dict with sse, rsquare, dfe, adjrsquare and rmse.

    Example: f, gof = sfit('poly11', [0, 1, 0, 1, 2], [0, 0, 1, 1, 2], [1, 3, 2, 4, 7], nargout=2)
    """
    xs, ys, zs = vector(x, "x"), vector(y, "y"), vector(z, "z")
    if not (xs.size == ys.size == zs.size):
        raise ValueError("x, y and z must have the same length")
    if not isinstance(fittype, str):
        raise ValueError("fittype must be text")
    n = xs.size
    name = fittype.lower()
    w = np.ones(n) if Weights is None else vector(Weights, "Weights", size=n)
    if np.any(w < 0):
        raise ValueError("Weights must be nonnegative")
    match = re.fullmatch(r"poly([1-5])([1-5])", name)
    if match:
        terms = _poly_terms(int(match.group(1)), int(match.group(2)))
        if n < len(terms):
            raise ValueError("More samples than polynomial terms are required")
        design = np.column_stack([xs ** a * ys ** b for a, b in terms])
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(design * sw[:, None], zs * sw, rcond=None)[0]
        fit = {"form": "sfit", "Model": name, "Terms": [list(t) for t in terms], "Coefficients": coef}
        resid = zs - design @ coef
        sse = float(np.sum(w * resid ** 2))
        dfe = n - len(terms)
        mean = np.sum(w * zs) / np.sum(w)
        sst = float(np.sum(w * (zs - mean) ** 2))
        rsq = 1 - sse / sst if sst > 0 else 1.0
        gof = {"sse": sse, "rsquare": rsq, "dfe": dfe,
               "adjrsquare": 1 - (1 - rsq) * (n - 1) / dfe if dfe > 0 else rsq,
               "rmse": float(np.sqrt(sse / dfe)) if dfe > 0 else 0.0}
    elif name in ("linearinterp", "nearestinterp", "cubicinterp", "thinplateinterp"):
        if n < 3:
            raise ValueError("Interpolants need at least 3 samples")
        fit = {"form": "sfit", "Model": name, "x": xs, "y": ys, "z": zs}
        gof = {"sse": 0.0, "rsquare": 1.0, "dfe": 0, "adjrsquare": 1.0, "rmse": 0.0}
    else:
        raise ValueError("fittype must be polyij (i, j in 1..5), linearinterp, nearestinterp, "
                         "cubicinterp or thinplateinterp")
    return outputs(nargout, fit, gof)


def _eval_sfit(f, xq, yq):
    xq, yq = np.broadcast_arrays(real_array(xq, "x"), real_array(yq, "y"))
    model = f["Model"]
    if model.startswith("poly"):
        coef = np.asarray(f["Coefficients"], float)
        return sum(c * xq ** a * yq ** b for c, (a, b) in zip(coef, f["Terms"]))
    from scipy.interpolate import RBFInterpolator, griddata

    pts = np.column_stack((np.asarray(f["x"], float), np.asarray(f["y"], float)))
    z = np.asarray(f["z"], float)
    query = np.column_stack((xq.ravel(), yq.ravel()))
    if model == "thinplateinterp":
        out = RBFInterpolator(pts, z, kernel="thin_plate_spline")(query)
    else:
        out = griddata(pts, z, query, method=model[:-6])
    return out.reshape(xq.shape)


def _eval_tps(f, xq, yq):
    if yq is None:
        q = real_array(xq, "x")
        q = q.reshape(2, -1) if q.ndim == 1 and q.size == 2 else q
        if q.ndim != 2 or q.shape[0] != 2:
            raise ValueError("Query sites must be 2-by-m")
        shape = (q.shape[1],)
    else:
        a, b = np.broadcast_arrays(real_array(xq, "x"), real_array(yq, "y"))
        shape = a.shape
        q = np.vstack((a.ravel(), b.ravel()))
    sites = np.asarray(f["Sites"], float)
    plane = np.asarray(f["Polynomial"], float)
    val = _tps_kernel(q, sites) @ np.asarray(f["Coefficients"], float)
    val = val + plane[0] + plane[1] * q[0] + plane[2] * q[1]
    return val.reshape(shape)


def _eval_curve(f, t):
    breaks = np.asarray(f["Breaks"], float)
    coefs = np.asarray(f["Coefficients"], float)
    pts = real_array(t, "t")
    flat = pts.ravel()
    idx = np.clip(np.searchsorted(breaks, flat, side="right") - 1, 0, breaks.size - 2)
    dt = flat - breaks[idx]
    out = np.zeros((coefs.shape[0], flat.size))
    for power in range(coefs.shape[2]):
        out += coefs[:, idx, power] * dt ** (coefs.shape[2] - 1 - power)
    return out if pts.ndim else out[:, 0]


def feval(fun, *args):
    """Evaluate a fitted object or callable at the given sites.

    Accepts the dicts built by tpaps (feval(f, xq) with a 2-by-m array or feval(f, X, Y)), sfit
    (feval(f, X, Y)) and cscvn (feval(f, t), one column per parameter value), a polynomial fit
    object, or any Python callable.

    Example: values = feval(sfit('poly11', [0, 1, 0, 1], [0, 0, 1, 1], [0, 1, 2, 3]), [0.5, 0.25], [0.5, 1])
    """
    if isinstance(fun, dict):
        form = fun.get("form")
        if form == "sfit":
            if len(args) != 2:
                raise ValueError("A surface needs both x and y")
            return _eval_sfit(fun, *args)
        if form == "tps":
            if len(args) not in (1, 2):
                raise ValueError("Supply a 2-by-m array of sites, or x and y")
            return _eval_tps(fun, args[0], args[1] if len(args) == 2 else None)
        if form == "cscvn":
            if len(args) != 1:
                raise ValueError("A spline curve takes one parameter array")
            return _eval_curve(fun, args[0])
        raise ValueError("The dict is not a fitted object")
    if callable(fun):
        return fun(*args)
    raise ValueError("fun must be a fitted object or a callable")


def cscvn(points):
    """Build a cubic spline curve through points in space, one point per column.

    The parameter grows by the square root of the chord length between neighbors. End conditions
    are natural (zero second derivative), or periodic when the first and last points coincide.
    Returns a dict with Breaks and Coefficients (dimension-by-pieces-by-4, descending powers
    relative to each break); evaluate with feval(curve, t).

    Example: curve = cscvn([[0, 1, 2, 3], [0, 1, 0, 1]])
    """
    from scipy.interpolate import CubicSpline

    pts = real_array(points, "points")
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError("points must be a dimension-by-n array with at least 2 columns")
    chord = np.sqrt(np.sqrt(((np.diff(pts, axis=1)) ** 2).sum(axis=0)))
    if np.any(chord == 0):
        raise ValueError("Consecutive points must be distinct")
    t = np.concatenate(([0.0], np.cumsum(chord)))
    closed = pts.shape[1] > 2 and np.allclose(pts[:, 0], pts[:, -1])
    spline = CubicSpline(t, pts.T, bc_type="periodic" if closed else "natural")
    return {"form": "cscvn", "Breaks": t, "Coefficients": np.transpose(spline.c, (2, 1, 0)),
            "Dimension": pts.shape[0]}


def chbpnt(t, k):
    """Compute the extremal sites of the Chebyshev spline for a knot sequence.

    t is a nondecreasing knot sequence and k the spline order (at least 2). The result has
    len(t)-k sites on the basic interval at which the unit-norm spline of that order alternates
    between +1 and -1; they are a well-conditioned choice for interpolation. Found by iterating
    collocation and extremum search starting from the knot averages.

    Example: tau = chbpnt([0, 0, 0, 0, 1, 2, 2, 2, 2], 4)
    """
    from scipy.interpolate import BSpline
    from scipy.optimize import minimize_scalar

    knots = vector(t, "t")
    order = integer(k, 2, "k")
    if np.any(np.diff(knots) < 0):
        raise ValueError("t must be nondecreasing")
    n = knots.size - order
    if n < 2:
        raise ValueError("t needs at least k+2 knots")
    a, b = knots[order - 1], knots[n]
    if not a < b:
        raise ValueError("The basic interval of t is empty")
    tau = np.array([knots[i + 1:i + order].mean() for i in range(n)])
    sign = (-1.0) ** np.arange(n)
    inner = np.unique(np.clip(knots, a, b))
    grid = np.unique(np.concatenate([np.linspace(inner[i], inner[i + 1], 301) for i in range(inner.size - 1)]))
    for _ in range(200):
        design = BSpline.design_matrix(tau, knots, order - 1).toarray()
        spline = BSpline(knots, np.linalg.solve(design, sign), order - 1, extrapolate=False)
        values = spline(grid)
        flips = np.flatnonzero(np.sign(values[1:]) * np.sign(values[:-1]) < 0) + 1
        segments = np.split(np.arange(grid.size), flips)
        if len(segments) != n:
            raise ValueError("The knot sequence does not admit the expected alternation")
        new = np.empty(n)
        for i, seg in enumerate(segments):
            j = seg[np.argmax(np.abs(values[seg]))]
            lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
            if j == 0 or j == grid.size - 1:
                new[i] = grid[j]
            else:
                res = minimize_scalar(lambda s: -abs(float(spline(s))), bounds=(lo, hi), method="bounded",
                                      options={"xatol": 1e-13})
                new[i] = res.x
        change = np.max(np.abs(new - tau))
        tau = new
        if change < 1e-11 * (b - a):
            break
    return tau


def newknt(f, newl):
    """Choose new breaks that spread the spline's highest-derivative jumps evenly.

    f is a scalar spline of order k (a piecewise polynomial). The jump of the (k-1)-st derivative at
    each break is turned into a density (jump/mesh width)^(1/k); newl pieces are then placed so
    each carries equal integrated density. Returns a knot sequence with k-fold end knots. A spline
    without jumps gives uniform pieces.

    Example: knots = newknt(csapi([0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 1, 1]), 4)
    """
    from .curve_fitting import _piecewise
    from .spline_tools import augknt

    spline = _piecewise(f)
    pieces = integer(newl, 1, "newl")
    order = spline.c.shape[0]
    keep = spline.x[:-1] < spline.x[1:]
    x = np.concatenate((spline.x[:-1][keep], spline.x[-1:]))
    h = np.diff(x)
    top = spline.c[0][keep] * factorial(order - 1)
    jumps = np.abs(np.diff(top))
    jumps[jumps <= 1e-9 * max(np.abs(top).max(), 1e-300)] = 0.0
    dens = np.zeros(x.size)
    if jumps.size:
        local = (h[:-1] + h[1:]) / 2
        dens[1:-1] = (jumps / local) ** (1.0 / order)
        dens[0], dens[-1] = dens[1], dens[-2]
    mass = h * (dens[:-1] + dens[1:]) / 2
    if not mass.sum() > 0:
        breaks = np.linspace(x[0], x[-1], pieces + 1)
    else:
        mass = mass + 1e-3 * mass.sum() * h / h.sum()
        cum = np.concatenate(([0.0], np.cumsum(mass)))
        breaks = np.interp(np.linspace(0, cum[-1], pieces + 1), cum, x)
    return augknt(breaks, order)

