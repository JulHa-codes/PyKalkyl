"""Representation and analysis of real scalar univariate splines."""

import numpy as np

from .catalog import _integer
from .curve_fitting import _data, _piecewise, _smoothing_spline, _vector, fnder, fnval
from .optimization import _finite_scalar
from .spline_tools import fnzeros


def fn2fm(f, form=None):
    """Convert between piecewise power form and scalar univariate B-form.

    Use 'pp' for a piecewise power polynomial, or 'B-'/'BB' for a B-spline
    with full knot multiplicity at each break. Conversion preserves values
    on the basic interval. With no form, return the supplied representation.

    Example: basis = fn2fm(ppmak([0, 1, 2], [[1, 0], [1, 1]]), 'B-')
    """
    from scipy.interpolate import BPoly, BSpline, PPoly

    spline = _piecewise(f)
    if form is None:
        return f
    if form == "pp":
        return spline
    if form not in ("B-", "BB"):
        raise ValueError("Supported spline forms are 'pp', 'B-' and 'BB'")
    keep = spline.x[:-1] < spline.x[1:]
    edges = np.r_[spline.x[:-1][keep], spline.x[-1]]
    power = PPoly(spline.c[:, keep], edges)
    bernstein = BPoly.from_power_basis(power)
    order = bernstein.c.shape[0]
    return BSpline(np.repeat(edges, order), bernstein.c.ravel(order="F"), order - 1, extrapolate=False)


def fntlr(f, dorder, x):
    """Return values and successive unnormalized derivatives at real sites.

    Each column corresponds to a site. Row 1 is f, and row dorder contains
    the derivative of order dorder-1.

    Example: taylor = fntlr(csapi([0, 1, 2], [0, 1, 4]), 3, [0.5, 1.5])
    """
    spline = _piecewise(f)
    order = _integer(dorder, 1, "Derivative count")
    points = _vector(x, "Evaluation sites")
    active = min(order, spline.c.shape[0])
    values = np.stack([fnval(f if i == 0 else fnder(spline, i), points) for i in range(active)])
    values = np.pad(values, ((0, order - active), (0, 0)))
    from scipy.interpolate import BSpline

    if isinstance(f, BSpline):
        values[:, (points < spline.x[0]) | (points > spline.x[-1])] = 0.
    return values


def fnmin(f, interv=None, *, return_site=False):
    """Find a scalar spline's minimum by checking breakpoints and stationary points.

    The default interval is the spline's basic interval. With return_site,
    also return the leftmost candidate attaining the minimum.

    Example: value, site = fnmin(ppmak([0, 2], [[1, -2, 3]]), return_site=True)
    """
    spline = _piecewise(f)
    endpoints = spline.x[[0, -1]] if interv is None else _vector(interv, "Search interval")
    if endpoints.size != 2 or endpoints[1] < endpoints[0]:
        raise ValueError("Supply two ordered interval endpoints")
    lo, hi = endpoints
    if lo == hi:
        result = float(fnval(f, lo))
        return (result, float(lo)) if return_site else result
    internal = spline.x[(spline.x > lo) & (spline.x < hi)]
    stationary = fnzeros(fnder(spline), [lo, hi]).ravel()
    sites = np.unique(np.r_[lo, hi, internal, stationary])
    values = fnval(f, sites)
    selected = values.argmin()
    result = float(values[selected])
    return (result, float(sites[selected])) if return_site else result


def spaps(x, y, tol, w=None, m=2, *, nargout=1):
    """Fit a natural cubic smoothing spline at the specified weighted error.

    Supply distinct scalar sites. The default weights use trapezoidal
    integration. Negative tol fixes rho=-tol. A tolerance of zero gives
    natural interpolation. nargout up to 3 also returns fitted values and rho.

    Example: spline, fitted = spaps([0, 1, 2], [0, 1, 0], 0.1, nargout=2)
    """
    from scipy.optimize import brentq

    tolerance = _finite_scalar(tol, "Error tolerance")
    outputs = _integer(nargout, 1, "Number of outputs")
    if outputs > 3 or _integer(m, 1, "Roughness derivative order") != 2:
        raise ValueError("Cubic smoothing uses m=2 and nargout from 1 to 3")
    original = _vector(x, "Data sites")
    indices = np.argsort(original)
    spacing = np.diff(original[indices])
    if original.size < 2 or np.any(spacing <= 0):
        raise ValueError("Supply at least two distinct data sites")
    if w is None or np.size(w) == 0:
        w = np.empty_like(original)
        w[indices] = (np.r_[spacing, 0] + np.r_[0, spacing]) / 2
    sites, values, weights = _data(original, y, w)

    def residual(p):
        fitted, _ = _smoothing_spline(sites, values, weights, p)
        return np.dot(weights, (fitted(sites) - values)**2)

    if tolerance <= 0:
        rho = -tolerance if tolerance < 0 else np.inf
        p = rho / (rho + 1) if tolerance < 0 else 1.
    elif residual(0.) <= tolerance:
        p, rho = 0., 0.
    else:
        p = brentq(lambda value: residual(value) - tolerance, 0., 1.,
                   xtol=np.finfo(float).tiny, maxiter=256)
        rho = p / (1 - p) if p < 1 else np.inf
    fitted, _ = _smoothing_spline(sites, values, weights, p)
    if outputs == 1:
        return fitted
    estimates = fnval(fitted, original).reshape(np.shape(x))
    return (fitted, estimates) if outputs == 2 else (fitted, estimates, rho)
