"""Curve fitting data preparation, fit-object queries and spline helpers (M28)."""

import numpy as np

from .catalog import _integer
from .constrained_optimization import _count, _outputs
from .curve_fitting import fnval
from .curve_models import PolynomialCurve, PolynomialFitType, fittype


def _numeric(values, label):
    array = np.asarray(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{label} must contain real numbers")
    return array.astype(float)


def prepareCurveData(xData, yData):
    """Return finite, paired column vectors for curve fitting.

    Flattens x and y into columns and drops pairs holding NaN or Inf. An empty xData
    means 1:numel(yData). Returns the pair (xOut, yOut).

    Example: xOut, yOut = prepareCurveData([1, 2, 3, 4], [2, float('nan'), 6, 8])
    """
    y = _numeric(yData, "yData").reshape(-1, order="F")
    x = np.arange(1.0, y.size + 1) if np.size(xData) == 0 else _numeric(xData, "xData").reshape(-1, order="F")
    if x.size != y.size:
        raise ValueError("xData and yData must have the same number of elements")
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep].reshape(-1, 1), y[keep].reshape(-1, 1)


def prepareSurfaceData(xData, yData, zData):
    """Return finite column vectors x, y, z for surface fitting.

    Accepts equal-size arrays, or vectors x (length n) and y (length m) with z of size m-by-n,
    which are expanded as a grid. Triples holding NaN or Inf are dropped.

    Example: x, y, z = prepareSurfaceData([1, 2, 3], [10, 20], [[1, 2, 3], [4, 5, 6]])
    """
    x, y, z = (_numeric(v, n) for v, n in ((xData, "xData"), (yData, "yData"), (zData, "zData")))
    if z.ndim == 2 and x.ndim <= 1 and y.ndim <= 1 and z.shape != x.shape and (
            x.size, y.size) == (z.shape[1], z.shape[0]):
        x, y = np.meshgrid(x.reshape(-1), y.reshape(-1))
    elif x.shape != z.shape or y.shape != z.shape:
        if not (x.size == y.size == z.size):
            raise ValueError("x, y and z must have the same size, or z must be numel(y)-by-numel(x)")
    x, y, z = (v.reshape(-1, order="F") for v in (x, y, z))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return x[keep].reshape(-1, 1), y[keep].reshape(-1, 1), z[keep].reshape(-1, 1)


def excludedata(xdata, ydata, *criteria):
    """Mark data points to exclude from a fit as a logical array.

    Name/value criteria: 'domain' [x1 x2] excludes x outside it, 'range' [y1 y2] excludes y
    outside it, 'box' [x1 x2 y1 y2] excludes points outside the box, 'indices' excludes the
    given 1-based indices. A point is marked if any criterion excludes it.

    Example: outliers = excludedata([1, 2, 3, 4, 5], [1, 4, 9, 16, 25], "domain", [2, 4])
    """
    x, y = _numeric(xdata, "xdata"), _numeric(ydata, "ydata")
    if x.shape != y.shape and x.size != y.size:
        raise ValueError("xdata and ydata must have the same size")
    if len(criteria) % 2 or not criteria:
        raise ValueError("Supply name/value criteria such as 'domain', [x1 x2]")
    flat_x, flat_y = x.reshape(-1), y.reshape(-1)
    marked = np.zeros(flat_x.size, dtype=bool)
    for name, value in zip(criteria[0::2], criteria[1::2]):
        key = name.lower() if isinstance(name, str) else None
        if key in ("domain", "range"):
            limits = _numeric(value, key).reshape(-1)
            if limits.size != 2 or limits[0] > limits[1]:
                raise ValueError(f"'{key}' needs an ordered two-element interval")
            data = flat_x if key == "domain" else flat_y
            marked |= (data < limits[0]) | (data > limits[1])
        elif key == "box":
            box = _numeric(value, "box").reshape(-1)
            if box.size != 4 or box[0] > box[1] or box[2] > box[3]:
                raise ValueError("'box' needs [x1 x2 y1 y2] with ordered limits")
            marked |= ((flat_x < box[0]) | (flat_x > box[1]) | (flat_y < box[2]) | (flat_y > box[3]))
        elif key == "indices":
            for index in np.ravel(_numeric(value, "indices")):
                position = _integer(index, 1, "Excluded index") - 1
                if position >= flat_x.size:
                    raise ValueError("Excluded indices must lie within the data")
                marked[position] = True
        else:
            raise ValueError("Criteria must be 'domain', 'range', 'box' or 'indices'")
    return marked.reshape(x.shape)


def _statistics(values):
    data = values[np.isfinite(values)]
    if not data.size:
        raise ValueError("No finite data remain")
    return {"num": int(data.size), "max": float(data.max()), "min": float(data.min()),
            "mean": float(data.mean()), "median": float(np.median(data)),
            "range": float(data.max() - data.min()),
            "std": float(data.std(ddof=1)) if data.size > 1 else float("nan")}


def datastats(x, y=None, *, nargout=1):
    """Return descriptive statistics of finite data as a dict.

    Fields: num, max, min, mean, median, range, std (sample standard deviation). NaN and Inf
    are ignored. With y, nargout=2 returns the statistics of x and of y.

    Example: xds = datastats([1, 2, 3, 4, 10])
    """
    count = _count(nargout, 2)
    if count == 2 and y is None:
        raise ValueError("Supply y to request two outputs")
    first = _statistics(_numeric(x, "x").reshape(-1))
    return first if count == 1 else (first, _statistics(_numeric(y, "y").reshape(-1)))


def franke(x, y):
    """Evaluate Franke's bivariate test function on equal-size or broadcastable arrays.

    Sum of four Gaussian peaks, commonly used on [0, 1] x [0, 1].

    Example: z = franke([0, 0.5, 1], [0, 0.5, 1])
    """
    a, b = np.broadcast_arrays(_numeric(x, "x"), _numeric(y, "y"))
    z = (0.75 * np.exp(-((9 * a - 2) ** 2 + (9 * b - 2) ** 2) / 4)
         + 0.75 * np.exp(-((9 * a + 1) ** 2) / 49 - (9 * b + 1) / 10)
         + 0.5 * np.exp(-((9 * a - 7) ** 2 + (9 * b - 3) ** 2) / 4)
         - 0.2 * np.exp(-(9 * a - 4) ** 2 - (9 * b - 7) ** 2))
    return z[()] if z.ndim == 0 else z


def knt2mlt(t, *, nargout=1):
    """Return the multiplicity index of each knot of a sequence.

    The sequence is sorted first; m(j) counts equal knots before position j,
    so [1 2 2 3 3 3] gives [0 0 1 0 1 2]. nargout=2 also returns the sorted knots.

    Example: m = knt2mlt([1, 2, 2, 3, 3, 3])
    """
    count = _count(nargout, 2)
    knots = _numeric(t, "t")
    if knots.ndim > 2 or (knots.ndim == 2 and 1 not in knots.shape):
        raise ValueError("t must be a vector")
    flat = np.sort(knots.reshape(-1))
    first = np.r_[True, flat[1:] != flat[:-1]]
    starts = np.maximum.accumulate(np.where(first, np.arange(flat.size), 0))
    multiplicity = (np.arange(flat.size) - starts).astype(float)
    return _outputs(count, multiplicity.reshape(knots.shape), flat.reshape(knots.shape))


def fnjmp(f, x):
    """Return the jump f(x+) - f(x-) of a scalar spline at the sites x.

    Works with splines from csapi, csaps, spmak, ppmak and the other fn* commands.

    Example: jump = fnjmp(ppmak([0, 1, 2], [[1, 0], [2, 1]]), [1])
    """
    return fnval(f, x) - fnval(f, x, "l")


_FIT_OPTIONS = {
    "linearleastsquares": ("LinearLeastSquares", {"Normalize": "off", "Exclude": [], "Weights": [],
                                                   "Robust": "Off", "Lower": [], "Upper": []}),
    "nonlinearleastsquares": ("NonlinearLeastSquares", {
        "Normalize": "off", "Exclude": [], "Weights": [], "Robust": "Off", "StartPoint": [],
        "Lower": [], "Upper": [], "Algorithm": "Trust-Region", "DiffMaxChange": 0.1,
        "DiffMinChange": 1e-8, "Display": "Notify", "MaxFunEvals": 600, "MaxIter": 400,
        "TolFun": 1e-6, "TolX": 1e-6}),
    "smoothingspline": ("SmoothingSpline", {"Normalize": "off", "Exclude": [], "Weights": [],
                                             "SmoothingParam": []}),
    "lowessfit": ("LowessFit", {"Normalize": "off", "Exclude": [], "Weights": [], "Span": 0.25,
                                "Robust": "Off"}),
}
for _name in ("NearestInterpolant", "LinearInterpolant", "PchipInterpolant", "CubicSplineInterpolant"):
    _FIT_OPTIONS[_name.lower()] = (_name, {"Normalize": "off", "Exclude": [], "Weights": []})


def fitoptions(*args, **named):
    """Create a fit options dict for a fitting method.

    fitoptions('Method', 'NonlinearLeastSquares', 'Lower', [0, 0]) and fitoptions(options,
    'Name', value) are supported; fitoptions() gives Method 'None'. Methods: LinearLeastSquares,
    NonlinearLeastSquares, SmoothingSpline, LowessFit and the four interpolants. Field names
    are case-insensitive. This builds the structure; fit does not consume it.

    Example: options = fitoptions("Method", "NonlinearLeastSquares", "Lower", [0, 0])
    """
    args = list(args)
    options = {"Method": "None"}
    if args and isinstance(args[0], dict):
        options = dict(args.pop(0))
    if args and isinstance(args[0], str) and args[0].lower() in _FIT_OPTIONS and len(args) % 2:
        args.insert(0, "Method")
    if len(args) % 2:
        raise ValueError("Supply name/value pairs")
    pairs = list(zip(args[0::2], args[1::2])) + list(named.items())
    for name, value in pairs:
        if not isinstance(name, str):
            raise ValueError("Option names must be text")
        if name.lower() == "method":
            method = str(value).lower()
            if method not in _FIT_OPTIONS:
                raise ValueError("Unsupported fit Method '" + str(value) + "'")
            canonical, defaults = _FIT_OPTIONS[method]
            options = {"Method": canonical, **defaults}
            continue
        if options["Method"] == "None":
            raise ValueError("Set the 'Method' option first")
        fields = {key.lower(): key for key in options}
        if name.lower() not in fields:
            raise ValueError(f"'{name}' is not an option of Method {options['Method']}")
        options[fields[name.lower()]] = value
    return options


def cfit(ftype, *coefficients):
    """Create a polynomial fit object from a fit type and coefficient values.

    Supports poly1 to poly9 with coefficients in descending powers, p1 first.
    The result evaluates as f(x) and works with coeffvalues, differentiate and integrate.

    Example: f = cfit("poly2", 1, 0, -2)
    """
    model = fittype(ftype)
    values = np.asarray(coefficients, dtype=float).reshape(-1)
    if values.size != model.degree + 1 or not np.isfinite(values).all():
        raise ValueError(f"A poly{model.degree} fit needs {model.degree + 1} finite coefficients")
    values.flags.writeable = False
    return PolynomialCurve(model, values, np.full((values.size,) * 2, np.nan), 0.0, 1.0, float("nan"), 0)


def _model(fun):
    if isinstance(fun, (PolynomialCurve, PolynomialFitType)) or isinstance(fun, str):
        return fittype(fun)
    raise ValueError("Supply a polynomial fit object, fit type or 'poly1' to 'poly9'")


def argnames(fun):
    """Return the names of the input arguments of a polynomial fit type or fit.

    Example: names = argnames(fittype("poly2"))
    """
    _model(fun)
    return ["x"]




def indepnames(fun):
    """Return the independent variable name of a polynomial fit type or fit.

    Example: names = indepnames(fittype("poly2"))
    """
    _model(fun)
    return ["x"]


def dependnames(fun):
    """Return the dependent variable name of a polynomial fit type or fit.

    Example: names = dependnames(fittype("poly2"))
    """
    _model(fun)
    return ["y"]


def numargs(fun):
    """Return the number of input arguments of a polynomial fit type or fit (always 1).

    Example: n = numargs(fittype("poly3"))
    """
    _model(fun)
    return 1


def numcoeffs(fun):
    """Return the number of coefficients of a polynomial fit type or fit.

    Example: n = numcoeffs(fittype("poly3"))
    """
    return _model(fun).degree + 1


def islinear(fun):
    """Return true when the model is linear in its coefficients (all polynomials are).

    Example: tf = islinear(fittype("poly2"))
    """
    _model(fun)
    return True


def category(fun):
    """Return the model category of a polynomial fit type or fit ('library').

    Example: name = category(fittype("poly2"))
    """
    _model(fun)
    return "library"


def probnames(fun):
    """Return the problem-dependent parameter names (none for polynomial models).

    Example: names = probnames(fittype("poly2"))
    """
    _model(fun)
    return []


def probvalues(fun):
    """Return the problem-dependent parameter values (none for polynomial models).

    Example: values = probvalues(cfit("poly1", 2, 1))
    """
    if not isinstance(fun, PolynomialCurve):
        raise ValueError("Supply a fitted or constructed polynomial fit object")
    return []


def formula(fun):
    """Return the model equation of a polynomial fit type or fit as text.

    Example: text = formula(fittype("poly2"))
    """
    degree = _model(fun).degree
    terms = [f"p{degree + 1 - k}*x" + (f"^{k}" if k > 1 else "") for k in range(degree, 0, -1)]
    return " + ".join(terms + [f"p{degree + 1}"])


def _polynomial(fun):
    if not isinstance(fun, PolynomialCurve):
        raise ValueError("Supply a polynomial fit object from fit or cfit")
    return fun


def differentiate(fun, x, *, nargout=1):
    """Differentiate a polynomial fit object at the points x.

    Returns the first derivative; nargout=2 also returns the second derivative.
    Accounts for centering and scaling from Normalize='on'.

    Example: d = differentiate(cfit("poly2", 1, 0, -2), [0, 1, 2])
    """
    count = _count(nargout, 2)
    curve = _polynomial(fun)
    points = _numeric(x, "x")
    z = (points - curve.center) / curve.scale
    first = np.polyder(curve.coefficients)
    values = [np.polyval(first, z) / curve.scale]
    if count == 2:
        values.append(np.polyval(np.polyder(first), z) / curve.scale ** 2)
    values = [v[()] if v.ndim == 0 else v for v in values]
    return values[0] if count == 1 else tuple(values)


def integrate(fun, x, x0):
    """Integrate a polynomial fit object from x0 to the points x.

    x0 is a scalar starting point (the integral is zero there).

    Example: area = integrate(cfit("poly2", 1, 0, -2), [1, 2], 0)
    """
    curve = _polynomial(fun)
    points, start = _numeric(x, "x"), _numeric(x0, "x0")
    if start.size != 1:
        raise ValueError("x0 must be a scalar")
    anti = np.polyint(curve.coefficients)
    value = curve.scale * (np.polyval(anti, (points - curve.center) / curve.scale)
                           - np.polyval(anti, (start.item() - curve.center) / curve.scale))
    return value[()] if value.ndim == 0 else value
