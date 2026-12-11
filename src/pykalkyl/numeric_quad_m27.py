"""Adaptive quadrature and interpolation of cumulative definite integrals."""

import heapq
from itertools import count

import numpy as np
from scipy import integrate, interpolate

from .array_tools import _entries
from .catalog import _integer
from .numeric_sets_m27 import _real_scalar
from .statistical_kernel_density import ksdensity
from .statistical_learning import _outputs


_NAMES = {
    "sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "abs": np.abs, "square": np.square, "identity": lambda x: x,
    "one": lambda *x: np.ones_like(x[0]), "zero": lambda *x: np.zeros_like(x[0]),
    "times": lambda *x: np.prod(x), "sum": lambda *x: np.sum(x),
}


def _callback(fun):
    operation = _NAMES.get(fun) if isinstance(fun, str) else fun
    if not callable(operation):
        raise ValueError("Callable or a documented built-in integrand is required")
    return operation


def _tolerance(absolute, relative):
    a, r = _real_scalar(absolute, "absolute tolerance"), _real_scalar(relative, "relative tolerance")
    if min(a, r) < 0 or max(a, r) == 0:
        raise ValueError("Tolerances must be nonnegative, with at least one positive")
    return a, r


def _scalar_complex(value):
    raw = np.asarray(value)
    if raw.size != 1 or raw.dtype.kind not in "buifc" or np.isnan(raw).any():
        raise ValueError("Integration bounds must be numeric scalars")
    return raw.item()


def _verify(status):
    if not status.success:
        raise ValueError("Quadrature did not reach the requested tolerance")


def _adaptive(fun, first, last, *, absolute, relative, points=None, limit=10000, array=False):
    callback = _callback(fun)
    a, b = _scalar_complex(first), _scalar_complex(last)
    way = np.asarray([] if points is None else _entries(points, "Waypoints"))
    if way.dtype.kind not in "buifc" or not np.isfinite(way).all():
        raise ValueError("Waypoints must be finite numeric values")

    def evaluate(x):
        y = np.asarray(callback(x))
        if y.dtype.kind not in "buifc" or (not array and y.size != 1) or not np.isfinite(y).all():
            raise ValueError("Integrand must return finite numeric values")
        return y if array else y.item()

    if a == b and not np.iscomplexobj(way):
        return evaluate(a) * 0, 0.0
    if any(np.iscomplexobj(x) for x in (a, b, way)):
        path = np.r_[a, way, b]
        if not np.isfinite(path).all():
            raise ValueError("A complex contour must have finite nodes")
        result, error = 0, 0.0
        for start, stop in zip(path, path[1:]):
            if stop != start:
                value, estimate, status = integrate.quad_vec(
                    lambda t: (stop - start) * evaluate(start + t * (stop - start)), 0, 1,
                    epsabs=absolute / max(1, len(path) - 1), epsrel=relative, limit=limit, full_output=True,
                )
                _verify(status)
                result += value
                error += estimate
        return result, float(error)
    if np.any((way <= min(a, b)) | (way >= max(a, b))):
        raise ValueError("Real waypoints must lie strictly between the bounds")
    result, error, status = integrate.quad_vec(evaluate, a, b, epsabs=absolute, epsrel=relative,
                                              points=way, limit=limit, full_output=True)
    _verify(status)
    return result, float(error)


def integral(fun, xmin, xmax, *, AbsTol=1e-10, RelTol=1e-6, Waypoints=None, ArrayValued=False):
    """Integrate a real interval or a finite complex contour by adaptive Gauss–Kronrod.

    Accepts Python callbacks and fixed named integrands for JSON calls. Use
    ArrayValued for a callback returning the same shaped array for each point.

    Example: integral("sin", 0, 3.141592653589793)
    """
    a, r = _tolerance(AbsTol, RelTol)
    return _adaptive(fun, xmin, xmax, absolute=a, relative=r, points=Waypoints, array=ArrayValued)[0]


def quadgk(fun, a, b, *, AbsTol=1e-10, RelTol=1e-6, Waypoints=None,
           MaxIntervalCount=650, nargout=1):
    """Evaluate a one-dimensional adaptive Gauss–Kronrod integral and optional error bound.

    Example: quadgk("exp", 0, 2, nargout=2)
    """
    absolute, relative = _tolerance(AbsTol, RelTol)
    limit = _integer(MaxIntervalCount, 1, "maximum interval count")
    result = _adaptive(fun, a, b, absolute=absolute, relative=relative, points=Waypoints, limit=limit)
    return _outputs(nargout, *result)


def _bound(value):
    if callable(value):
        return value
    endpoint = _real_scalar(value, "bound", finite=False)
    return lambda *unused: endpoint


def _nested(fun, lower, upper, tolerances):
    callback = _callback(fun)
    lo, hi = [_bound(a) for a in lower], [_bound(a) for a in upper]
    a, r = tolerances

    def at(depth, previous):
        if depth == len(lo):
            value = np.asarray(callback(*previous))
            if value.size != 1 or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise ValueError("Finite real scalar integrand is required")
            return value.item()
        start, end = _real_scalar(lo[depth](*previous), "lower bound", finite=False), _real_scalar(hi[depth](*previous), "upper bound", finite=False)
        if start == end:
            return 0.0
        value, _, status = integrate.quad_vec(lambda x: at(depth+1, (*previous, x)), start, end,
                                               epsabs=a, epsrel=r, full_output=True)
        _verify(status)
        return value

    return at(0, ())


def _tiled(fun, a, b, c, d, absolute, relative, limit):
    callback = _callback(fun)
    lo, hi = _bound(c), _bound(d)
    x0, x1 = _real_scalar(a, "lower x bound"), _real_scalar(b, "upper x bound")
    if x0 == x1:
        return 0.0, 0.0
    rules = [np.polynomial.legendre.leggauss(n) for n in (5, 9)]
    calls = 0

    def evaluate(bounds, points, weights):
        nonlocal calls
        left, right, bottom, top = bounds
        xx = left + (points + 1) * (right-left) / 2
        yy = bottom + (points + 1) * (top-bottom) / 2
        value = 0.0
        for i, xx_i in enumerate(xx):
            x = x0 + xx_i * (x1 - x0)
            low = _real_scalar(lo(x), "lower y bound")
            high = _real_scalar(hi(x), "upper y bound")
            span = high - low
            for j, yy_j in enumerate(yy):
                z = _real_scalar(callback(x, low + yy_j * span), "integrand")
                value += weights[i] * weights[j] * z * span
        calls += len(points)**2
        return (x1-x0) * (right-left) * (top-bottom) * value / 4

    pending = []
    ids = count()
    def tile(bounds):
        low = evaluate(bounds, *rules[0])
        high = evaluate(bounds, *rules[1])
        estimate = abs(high - low)
        heapq.heappush(pending, (-estimate, next(ids), high, bounds))
        return high, estimate

    total, error = tile((0., 1., 0., 1.))
    while error > max(absolute, relative * abs(total)):
        if calls + 4 * sum(len(nodes) ** 2 for nodes, _ in rules) > limit:
            raise ValueError("Tiled quadrature did not reach tolerance within MaxFunEvals")
        e, _, previous, (left, right, bottom, top) = heapq.heappop(pending)
        total -= previous
        error += e
        middle_x, middle_y = (left+right)/2, (bottom+top)/2
        for x in ((left, middle_x), (middle_x, right)):
            for y in ((bottom, middle_y), (middle_y, top)):
                value, estimate = tile((*x, *y))
                total += value
                error += estimate
    return total, max(error, 0.0)


def integral2(fun, xmin, xmax, ymin, ymax, *, AbsTol=1e-10, RelTol=1e-6, Method="auto"):
    """Integrate a real function over a two-dimensional region with dependent bounds.

    Choose iterated or adaptive tiled integration. Named JSON integrands include times, sum and one.

    Example: integral2("times", 0, 1, 0, 2)
    """
    a, r = _tolerance(AbsTol, RelTol)
    if Method in ("auto", "iterated"):
        return _nested(fun, [xmin, ymin], [xmax, ymax], (a, r))
    if Method == "tiled":
        return _tiled(fun, xmin, xmax, ymin, ymax, a, r, 100000)[0]
    raise ValueError("Choose auto, iterated, or tiled")


def integral3(fun, xmin, xmax, ymin, ymax, zmin, zmax, *, AbsTol=1e-10, RelTol=1e-6, Method="auto"):
    """Integrate a real function over three nested real intervals.

    This form uses iterated adaptive quadrature, including callable inner limits.

    Example: integral3("times", 0, 1, 0, 1, 0, 2)
    """
    options = _tolerance(AbsTol, RelTol)
    if Method not in ("auto", "iterated"):
        raise ValueError("Choose auto or iterated")
    return _nested(fun, [xmin, ymin, zmin], [xmax, ymax, zmax], options)


def quad2d(fun, a, b, c, d, *, AbsTol=1e-10, RelTol=1e-6, MaxFunEvals=100000, nargout=1):
    """Integrate a real function over a finite tiled 2-D region.

    Quadrature recursively splits the tile with the largest estimated error.

    Example: quad2d("sum", 0, 1, 0, 2, nargout=2)
    """
    absolute, relative = _tolerance(AbsTol, RelTol)
    maximum = _integer(MaxFunEvals, 106, "maximum number of function evaluations")
    result = _tiled(fun, a, b, c, d, absolute, relative, maximum)
    return _outputs(nargout, *result)


class _IntegralInterpolant(dict):
    def __call__(self, x):
        data = np.asarray(x)
        mesh = np.asarray(self.get("mesh"))
        coefficients = np.asarray(self.get("coefficients"))
        if (mesh.ndim != 1 or mesh.size < 2 or mesh.dtype.kind not in "iuf"
                or not np.isfinite(mesh).all() or np.any(np.diff(mesh) <= 0)
                or coefficients.shape != (4, mesh.size - 1)
                or coefficients.dtype.kind not in "iuf" or not np.isfinite(coefficients).all()):
            raise ValueError("Invalid integral interpolant structure")
        if data.dtype.kind not in "buif":
            raise ValueError("Evaluation points must be real")
        if np.any((data < mesh[0]) | (data > mesh[-1]) | ~np.isfinite(data)):
            raise ValueError("Evaluation points must be finite and inside the sampled interval")
        pp = interpolate.PPoly(coefficients, mesh)
        return pp(data)[()]


def integralInterpolant(integrand, lower, upper=None, *,
                        AbsoluteTolerance=1e-10, RelativeTolerance=1e-6, Waypoints=None):
    """Create a reusable cubic Hermite interpolant of a scalar definite integral.

    Call the result in a Python session, or pass the returned structure and
    evaluation points back to integralInterpolant over JSON.

    Example: integralInterpolant(integralInterpolant("square", 0, 1), [0.25, 0.5])
    """
    if isinstance(integrand, dict) and integrand.get("type") == "integralInterpolant":
        return _IntegralInterpolant(integrand)(lower)
    callback = _callback(integrand)
    origin, end = _real_scalar(lower, "lower bound"), _real_scalar(upper, "upper bound")
    a, r = _tolerance(AbsoluteTolerance, RelativeTolerance)
    if end == origin:
        raise ValueError("Use distinct finite bounds")
    start, stop = sorted((origin, end))
    way = np.asarray([] if Waypoints is None else _entries(Waypoints, "Waypoints"))
    if way.dtype.kind not in "buif":
        raise ValueError("Waypoints must be real")
    if np.any((way <= start) | (way >= stop) | ~np.isfinite(way)):
        raise ValueError("Waypoints must be finite and interior")
    mesh = np.unique(np.r_[np.linspace(start, stop, 17), way])
    def area(left, right):
        return _adaptive(callback, left, right, absolute=a/4, relative=r/4)[0]
    def split(x, y, partial, left_slope, right_slope, depth):
        midpoint = (x+y)/2
        half = area(x, midpoint)
        hermite = partial/2 + (y-x)*(left_slope-right_slope)/8
        if abs(half - hermite) > max(a/2, r*abs(partial)/2) and depth < 20:
            midpoint_slope = _scalar_complex(callback(midpoint))
            return [*split(x, midpoint, half, left_slope, midpoint_slope, depth+1),
                    *split(midpoint, y, partial-half, midpoint_slope, right_slope, depth+1)]
        return [(y, partial, right_slope)]
    slopes = [_scalar_complex(callback(i)) for i in mesh]
    nodes = [(start, 0., slopes[0])]
    for x, y, lo, hi in zip(mesh, mesh[1:], slopes, slopes[1:]):
        nodes.extend(split(x, y, area(x, y), lo, hi, 0))
    x, pieces, slopes = zip(*nodes)
    if np.iscomplexobj(pieces) or np.iscomplexobj(slopes):
        raise ValueError("Use a real integrand for interpolation")
    cumulative = np.cumsum(pieces)
    if origin > end:
        cumulative -= cumulative[-1]
    curves = interpolate.CubicHermiteSpline(x, cumulative, slopes)
    return _IntegralInterpolant(type="integralInterpolant", mesh=np.array(x), coefficients=curves.c)


def kde(a, *, EvaluationPoints=None, ProbabilityFcn="pdf", Bandwidth=None,
        NumPoints=None, Weights=None, nargout=2):
    """Estimate a univariate Gaussian kernel density or cumulative distribution.

    Optional outputs include the estimation grid and bandwidth.

    Example: kde([0.1, 0.4, 0.5, 1.1], EvaluationPoints=[0.25, 0.75], Bandwidth=0.2, nargout=3)
    """
    samples = _entries(a, "samples")
    return ksdensity(samples, EvaluationPoints, Bandwidth=Bandwidth, Function=ProbabilityFcn,
                     NumPoints=NumPoints, Weights=Weights, nargout=nargout)
