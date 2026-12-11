"""Univariate, real-valued piecewise polynomial splines."""

import numpy as np

from .catalog import _integer


def _real_array(values, label):
    values = np.asarray(values)
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{label} must contain real numbers")
    values = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must contain finite numbers")
    return values


def _vector(values, label):
    values = _real_array(values, label)
    if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape):
        raise ValueError(f"{label} must be a row or column vector")
    return values.reshape(-1)


def _data(x, y, weights=None):
    x = _vector(x, "Data sites x")
    y = _vector(y, "Data values y")
    if x.size != y.size:
        raise ValueError("Data sites and values must have the same length")
    w = np.ones(x.size) if weights is None else _vector(weights, "Error weights w")
    if w.size != x.size or np.any(w < 0):
        raise ValueError("Supply one nonnegative error weight per data site")
    positive = w > 0
    if not np.all(positive):
        x, y, w = x[positive], y[positive], w[positive]

    # Leave already ordered data untouched and pool observations at repeated sites.
    if not np.all(x[1:] > x[:-1]):
        x, groups = np.unique(x, return_inverse=True)
        totals = np.bincount(groups, weights=w)
        if not np.all(np.isfinite(totals)):
            raise ValueError("Combined error weights at a repeated site must be finite")
        y = np.bincount(groups, weights=(w / totals[groups]) * y)
        w = totals
    if x.size < 2:
        raise ValueError("Supply at least two distinct data sites with positive weight")
    return x, y, w


def csapi(x, y, xx=None):
    """Interpolate real samples with a univariate not-a-knot cubic spline.

    Supply row or column vectors with one scalar value per site. Sites are
    sorted and repeated values averaged. Omit xx for a callable SciPy spline,
    or pass xx to evaluate it with the shape of the supplied points.

    Example: csapi([0, 1, 2, 3], [0, 1, 8, 27], [0.5, 1.5])
    """
    from scipy.interpolate import CubicSpline

    x, y, _ = _data(x, y)
    spline = CubicSpline(x, y)
    return spline if xx is None else fnval(spline, xx)


def _smoothing_bands(h, w):
    """Return lower bands of the natural-spline mass and data terms."""
    # Q takes differences of neighboring interval slopes. Each of its columns
    # is nonzero at three consecutive sites, so Q.T @ inv(W) @ Q has five bands.
    inverse_steps = 1 / h
    left = inverse_steps[:-1]
    right = inverse_steps[1:]
    center = -(left + right)
    mass = np.zeros((3, left.size))
    mass[0] = (h[:-1] + h[1:]) / 3
    mass[1, :-1] = h[1:-1] / 6
    data = np.zeros_like(mass)
    data[0] = left**2 / w[:-2] + center**2 / w[1:-1] + right**2 / w[2:]
    data[1, :-1] = (center[:-1] * left[1:] / w[1:-2]
                    + right[:-1] * center[1:] / w[2:-1])
    data[2, :-2] = right[:-2] * left[2:] / w[2:-2]
    return mass, data


def _smoothing_spline(x, y, w, p):
    from scipy.interpolate import CubicSpline, PPoly
    from scipy.linalg import solveh_banded

    if x.size == 2 or p == 1:
        return CubicSpline(x, y, bc_type="natural"), 1.0 if p < 0 else p
    if p == 0:
        span = x[-1] - x[0]
        sites = (x - x[0]) / span
        weights = w / w.max()
        center = np.average(sites, weights=weights)
        average = np.average(y, weights=weights)
        slope = (np.sum(weights * (sites - center) * (y - average))
                 / np.sum(weights * (sites - center)**2))
        return PPoly([[slope / span], [average - center * slope]], x[[0, -1]]), p

    h = np.diff(x)
    mass, data = _smoothing_bands(h, w)
    if p < 0:
        # Balance the traces of the two terms in the smoothing system.
        p = 1 / (1 + np.sum(mass[0]) / np.sum(data[0]))
    rhs = np.diff(np.diff(y) / h)
    try:
        u = solveh_banded(p * mass + (1 - p) * data, rhs, lower=True)
    except np.linalg.LinAlgError as error:
        raise ValueError("The smoothing system is ill-conditioned for these data and p") from error
    interior = np.pad(u, 1)
    residual = np.diff(np.diff(interior) / h, prepend=0, append=0)
    fitted = y - (1 - p) * (residual / w)
    curvature = p * interior
    coefficients = np.vstack((
        np.diff(curvature) / (6 * h),
        curvature[:-1] / 2,
        np.diff(fitted) / h - h * (2 * curvature[:-1] + curvature[1:]) / 6,
        fitted[:-1],
    ))
    return PPoly(coefficients, x), p


def csaps(x, y, p=None, xx=None, w=None, *, return_smoothing=False):
    """Fit a natural cubic smoothing spline to univariate real data.

    Use p in [0, 1], from a least-squares line to natural interpolation.
    Omit p, pass [], or pass a negative p for automatic trace balancing.
    Optional nonnegative error weights w give relative importance to each
    sample. Zero excludes a sample. Repeated sites are pooled by weight.
    Omit xx or pass [] for a callable SciPy spline. Pass evaluation points
    to return its values. With return_smoothing=True, also return the p used.

    Example: csaps([0, 1, 2], [0, 1, 0], 0.5, [0, 1, 2])
    """
    x, y, w = _data(x, y, w)
    smoothing = -1.0
    if p is not None:
        parameter = _real_array(p, "Smoothing parameter p")
        if parameter.size:
            if parameter.size != 1 or parameter.item() > 1:
                raise ValueError("Supply one smoothing parameter p no greater than 1")
            smoothing = parameter.item()
    spline, smoothing = _smoothing_spline(x, y, w, smoothing)
    result = spline if xx is None or np.size(xx) == 0 else fnval(spline, xx)
    return (result, smoothing) if return_smoothing else result


def _piecewise(spline):
    from scipy.interpolate import BSpline, PPoly

    if isinstance(spline, BSpline) and spline.c.ndim == 1 and not np.iscomplexobj(spline.c):
        from .spline_tools import _piecewise_basis

        return _piecewise_basis(spline)

    if not isinstance(spline, PPoly) or spline.c.ndim != 2 or np.iscomplexobj(spline.c):
        raise ValueError("Supply a real scalar spline created by csapi, csaps, fnder, or fnint")
    return spline


def fnval(f, x, side=None):
    """Evaluate a scalar spline at x and preserve the shape of the points.

    Accepts either (f, x) or (x, f). By default, use the piece to the right
    of an interior break. Pass 'l' to use the piece to the left. Outside
    the basic interval, extend the first or last piece.

    Example: fnval(csapi([0, 1, 2], [0, 1, 4]), [0.5, 1.5])
    """
    from scipy.interpolate import BSpline, PPoly

    if isinstance(x, (BSpline, PPoly)):
        f, x = x, f
    spline = _piecewise(f)
    points = _real_array(x, "Evaluation points")
    if side is None:
        values = spline(points, extrapolate=True)
    elif isinstance(side, str) and side == "l":
        pieces = np.clip(np.searchsorted(spline.x, points, side="left") - 1,
                         0, spline.x.size - 2)
        values = np.polyval(spline.c[:, pieces], points - spline.x[pieces])
    else:
        raise ValueError("Pass 'l' to evaluate the left side of interior breaks")
    if isinstance(f, BSpline):
        values = np.where((points < spline.x[0]) | (points > spline.x[-1]), 0., values)
    return values[()] if points.ndim == 0 else values


def fnder(f, dorder=1):
    """Return a scalar spline differentiated dorder times (default 1).

    A negative dorder integrates repeatedly with zero constants at the
    left endpoint of the basic interval. Order 0 returns an equivalent spline.

    Example: fnval(fnder(csapi([0, 1, 2], [0, 1, 4])), [0.5, 1.5])
    """
    spline = _piecewise(f)
    order = _real_array(dorder, "Derivative order")
    if order.ndim != 0:
        raise ValueError("Derivative order must be a scalar integer")
    value = order.item()
    magnitude = _integer(abs(value), 0, "Derivative order magnitude")
    return spline.derivative(magnitude if value >= 0 else -magnitude)


def fnint(f, value=0):
    """Return an antiderivative normalized to value at the left endpoint.

    The default value at the left endpoint of the basic interval is zero.

    Example: fnval(fnint(csapi([0, 1], [0, 2])), [0, 0.5, 1])
    """
    spline = _piecewise(f)
    constant = _real_array(value, "Integration constant")
    if constant.ndim != 0:
        raise ValueError("Integration constant must be scalar")
    integral = spline.antiderivative()
    integral.c[-1] += constant
    return integral
