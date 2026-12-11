"""Knots, fits and arithmetic for real univariate splines."""

from math import factorial

import numpy as np

from .catalog import _integer
from .curve_fitting import _data, _piecewise, _real_array, _vector


def _knots(values, *, minimum=0):
    x = _vector(values, "Knots")
    if x.size < minimum or np.any(np.diff(x) < 0):
        raise ValueError("Supply a nondecreasing sequence of knots")
    return x


def brk2knt(breaks, mults):
    """Expand each break by its nonnegative integer multiplicity.

    A single multiplicity applies to every break.

    Example: t = brk2knt([0, 1, 2], [2, 1, 2])
    """
    x = _knots(breaks)
    multiplicities = _vector(mults, "Multiplicities")
    if multiplicities.size not in (1, x.size):
        raise ValueError("Supply one multiplicity per break or a scalar")
    counts = [_integer(v, 0, "Multiplicity") for v in multiplicities]
    return np.repeat(x, counts)


def knt2brk(knots, *, return_multiplicities=False):
    """Extract sorted distinct knots and optionally their multiplicities.

    Example: breaks, counts = knt2brk([0, 0, 1, 2, 2], return_multiplicities=True)
    """
    result = np.unique(_vector(knots, "Knots"), return_counts=return_multiplicities)
    return result


def augknt(knots, k, mults=None):
    """Set both endpoint multiplicities to spline order k.

    Interior multiplicities are preserved unless mults is given. Use a
    scalar to change all of them or a vector to set each one.

    Example: knots = augknt([0, 1, 2], 3)
    """
    degree_order = _integer(k, 1, "Spline order")
    values = _knots(knots, minimum=2)
    if values[0] == values[-1]:
        raise ValueError("Supply knots on a nonempty interval")
    breaks, counts = np.unique(values, return_counts=True)
    repeats = counts[1:-1] if mults is None else _vector(mults, "Interior multiplicities")
    return np.r_[np.repeat(breaks[0], degree_order), brk2knt(breaks[1:-1], repeats),
                 np.repeat(breaks[-1], degree_order)]


def aveknt(t, k):
    """Compute the Greville averages associated with the knot sequence t.

    For order one use midpoints of adjacent knots. For higher orders,
    average the k-1 interior knots of each basis function.

    Example: x = aveknt([1, 2, 3, 3, 3], 3)
    """
    values = _knots(t)
    order = _integer(k, 1, "Spline order")
    if values.size <= order:
        return np.empty(0)
    if order == 1:
        return values[:-1] / 2 + values[1:] / 2
    return np.lib.stride_tricks.sliding_window_view(values[1:-1], order - 1).mean(axis=1)


def aptknt(tau, k, *, return_order=False):
    """Construct an open interpolation knot vector from ordered sample sites.

    The actual order is capped at the number of sites. Endpoint knots have
    that multiplicity and interior knots are averages of consecutive sites.

    Example: knots, k = aptknt([0, 1, 2, 3, 4], 4, return_order=True)
    """
    x = _knots(tau, minimum=2)
    order = min(_integer(k, 1, "Spline order"), x.size)
    if x[0] == x[-1] or (order == 1 and np.any(np.diff(x) <= 0)) or (
        order > 1 and np.any(x[order-1:] <= x[:x.size-order+1])
    ):
        raise ValueError("Interpolation sites repeat too often for this order")
    middle = aveknt(x, order)
    knots = np.r_[np.repeat(x[0], order), middle, np.repeat(x[-1], order)]
    return (knots, order) if return_order else knots


def _basis_description(knots, order):
    count = knots.size - order
    if count < order or knots[order - 1] >= knots[count]:
        raise ValueError("The knot sequence must have a nonempty basic interval and at least k coefficients")
    return count


def spcol(knots, k, tau, *, no_derivatives=False):
    """Construct a dense B-spline collocation matrix for order k.

    Consecutive repetitions of a site represent successive derivatives.
    Set no_derivatives=True to use function values at every row.

    Example: matrix = spcol(augknt([0, 1, 2], 2), 2, [0, 1, 2])
    """
    from scipy.interpolate import BSpline

    t, x = _knots(knots), _knots(tau)
    order = _integer(k, 1, "Spline order")
    count = _basis_description(t, order)
    if not x.size:
        return np.empty((0, count))
    if x[0] < t[order - 1] or x[-1] > t[count]:
        raise ValueError("Sites must lie in the basic interval of the knot sequence")
    first = np.r_[True, x[1:] != x[:-1]]
    if no_derivatives or np.all(first):
        return BSpline.design_matrix(x, t, order - 1).toarray()
    i = np.arange(x.size)
    derivatives = i - np.maximum.accumulate(np.where(first, i, 0))
    basis = BSpline(t, np.eye(count), order - 1)
    matrix = np.zeros((x.size, count))
    for degree in np.unique(derivatives[derivatives < order]):
        mask = derivatives == degree
        matrix[mask] = basis(x[mask], nu=int(degree))
    return matrix


def _piecewise_basis(basis):
    from scipy.interpolate import PPoly

    spline = PPoly.from_spline(basis)
    knots = spline.x
    lo, hi = basis.t[basis.k], basis.t[len(basis.t) - basis.k - 1]
    pieces = (knots[1:] > knots[:-1]) & (knots[:-1] >= lo) & (knots[1:] <= hi)
    return PPoly(spline.c[:, pieces], np.r_[knots[:-1][pieces], hi])


def spmak(knots, coefs):
    """Construct a real scalar spline from B-spline coefficients.

    The order is inferred as len(knots)-len(coefs). Returns a piecewise
    polynomial on the nonempty basic interval for use with fnval.

    Example: spline = spmak(augknt([0, 1, 2], 2), [0, 1, 4])
    """
    from scipy.interpolate import BSpline

    t, c = _knots(knots), _vector(coefs, "Coefficients")
    order = t.size - c.size
    if order < 1:
        raise ValueError("Supply more knots than coefficients")
    _basis_description(t, order)
    return _piecewise_basis(BSpline(t, c, order - 1))


def ppmak(breaks, coefs):
    """Build a scalar piecewise polynomial with one coefficient row per piece.

    Coefficients use descending powers relative to the left break of each
    piece. Breaks must be strictly increasing.

    Example: spline = ppmak([0, 1, 2], [[1, 0], [3, 1]])
    """
    from scipy.interpolate import PPoly

    x = _knots(breaks, minimum=2)
    c = np.atleast_2d(_real_array(coefs, "Coefficients"))
    if c.ndim != 2 or not c.size or c.shape[0] != x.size - 1 or np.any(np.diff(x) <= 0):
        raise ValueError("Supply one coefficient row per interval between strictly increasing breaks")
    return PPoly(c.T, x)


def spap2(knots_or_pieces, k, x, y, w=None):
    """Fit a real univariate spline of order k by weighted least squares.

    Supply an open knot sequence or a number of pieces, which places the
    breaks at quantiles of the sites. Weights are nonnegative and repeated
    sites are pooled. Returns a scalar piecewise polynomial.

    Example: spline = spap2(2, 2, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    """
    from scipy.interpolate import make_lsq_spline

    order = _integer(k, 1, "Spline order")
    sites, values, weights = _data(x, y, w)
    knots = _knots(knots_or_pieces, minimum=1)
    if knots.size == 1:
        count = _integer(knots.item(), 1, "Number of pieces")
        if count + order - 1 > sites.size:
            raise ValueError("The requested spline needs more distinct observations")
        knots = augknt(np.quantile(sites, np.linspace(0, 1, count + 1)), order)
    _basis_description(knots, order)
    return _piecewise_basis(make_lsq_spline(sites, values, knots, k=order-1, w=np.sqrt(weights)))


def spcrv(c, k=4, maxpnt=100):
    """Sample a uniform B-spline curve with control points down the columns.

    Uses the basic parameter interval with a uniform grid refined by
    halving the step until at least maxpnt points are available.

    Example: points = spcrv([[0, 1, 2, 3], [0, 1, 1, 0]], 3)
    """
    from scipy.interpolate import BSpline

    points = np.atleast_2d(_real_array(c, "Control points"))
    order, minimum = _integer(k, 1, "Spline order"), _integer(maxpnt, 2, "Point count")
    if points.ndim != 2 or points.shape[1] < order:
        raise ValueError("Supply at least k control point columns")
    count = points.shape[1]
    begin, end = order - 1, count
    steps = end - begin
    while steps + 1 < minimum:
        steps *= 2
    return BSpline(np.arange(count + order), points.T, order - 1)(np.linspace(begin, end, steps + 1)).T


def _coefficients_at(spline, x, order=None):
    count = spline.c.shape[0] if order is None else order
    return np.asarray([spline.derivative(k)(x) / factorial(k) for k in range(count-1, -1, -1)])


def fnrfn(f, addpts=None):
    """Refine a piecewise polynomial by inserting breaks.

    With no points, insert every interval midpoint. Supplied points must
    lie within the basic interval. The represented values are preserved.

    Example: refined = fnrfn(csapi([0, 1, 2], [0, 1, 4]), [0.5, 1.5])
    """
    from scipy.interpolate import PPoly

    spline = _piecewise(f)
    x = spline.x
    points = x[:-1] / 2 + x[1:] / 2 if addpts is None else _vector(addpts, "Additional breaks")
    if np.any((points < x[0]) | (points > x[-1])):
        raise ValueError("Additional breaks must lie in the basic interval")
    knots = np.union1d(x, points)
    coefficients = _coefficients_at(spline, knots[:-1])
    if x[0] == x[1]:
        coefficients = np.column_stack((spline.c[:, 0], coefficients))
        knots = np.r_[knots[0], knots]
    if x[-1] == x[-2]:
        coefficients = np.column_stack((coefficients, spline.c[:, -1]))
        knots = np.r_[knots, knots[-1]]
    return PPoly(coefficients, knots)


def fnzeros(f, interval=None):
    """Find scalar spline zeros as a 2-by-N array of closed intervals.

    Isolated roots repeat their location in both rows. Identically zero
    pieces return intervals. The default search covers the basic interval.

    Example: intervals = fnzeros(ppmak([0, 2], [[1, -1]]))
    """
    from scipy.interpolate import PPoly

    spline = _piecewise(f)
    limits = spline.x[[0, -1]] if interval is None else _vector(interval, "Search interval")
    if limits.size != 2 or limits[0] >= limits[1]:
        raise ValueError("Supply a strictly increasing search interval")
    x = np.r_[limits[0], np.unique(spline.x[(spline.x > limits[0]) & (spline.x < limits[1])]), limits[1]]
    local = PPoly(_coefficients_at(spline, x[:-1]), x)
    intervals = [(float(root), float(root)) for root in local.roots(discontinuity=False, extrapolate=False)
                 if np.isfinite(root)]
    for a, b, zero in zip(x[:-1], x[1:], np.all(local.c == 0, axis=0)):
        if zero:
            intervals.append((a, b))
    merged = []
    tolerance = np.finfo(float).eps * 32 * max(1, abs(x[0]), abs(x[-1]))
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + tolerance:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return np.asarray(merged).reshape(-1, 2).T


def fnxtr(f, order=2):
    """Continue a scalar spline outside its ends by Taylor polynomials.

    The extrapolants match derivatives through order-1 at both endpoints.
    Inside the original interval the polynomial pieces are preserved.

    Example: y = fnval(fnxtr(csapi([0, 1, 2], [0, 1, 4])), [1, 3])
    """
    from scipy.interpolate import PPoly

    spline = _piecewise(f)
    count = min(_integer(order, 1, "Extrapolation order"), spline.c.shape[0])
    edge = _coefficients_at(spline, spline.x[[0, -1]], count)
    edge = np.pad(edge, ((spline.c.shape[0] - count, 0), (0, 0)))
    c = np.column_stack((edge[:, 0], spline.c, edge[:, 1]))
    return PPoly(c, np.r_[spline.x[0], spline.x, spline.x[-1]])


def fncmb(f, operation, other=None, other_weight=1):
    """Combine real scalar splines over a shared set of polynomial breaks.

    fncmb(f, scalar) scales f. fncmb(f, g) adds splines. Explicit '+' ,
    '-' and '*' combine f with another spline or a constant. For a weighted
    sum use (f, scale, g[, other_weight]).

    Example: product = fncmb(ppmak([0, 1], [[1, 0]]), '*', ppmak([0, 1], [[1, 1]]))
    """
    from scipy.interpolate import PPoly

    a = _piecewise(f)
    if isinstance(operation, PPoly) and other is None:
        return fncmb(a, "+", operation)
    if not isinstance(operation, str):
        factor = _real_array(operation, "Scale")
        if factor.size != 1:
            raise ValueError("Supply a scalar scale")
        scaled = PPoly(factor.item() * a.c, a.x.copy())
        return scaled if other is None else fncmb(scaled, "+", fncmb(other, other_weight))
    if operation not in ("+", "-", "*") or other is None:
        raise ValueError("Supply an operation '+', '-' or '*' and a second operand")
    if isinstance(other, PPoly):
        b = _piecewise(other)
        x = np.union1d(a.x, b.x)
        right = _coefficients_at(b, x[:-1])
    else:
        value = _real_array(other, "Constant")
        if value.size != 1:
            raise ValueError("Supply a scalar constant")
        x = np.unique(a.x)
        right = np.full((1, x.size - 1), value.item())
    left = _coefficients_at(a, x[:-1])
    if operation == "*":
        result = np.column_stack([np.convolve(first, second) for first, second in zip(left.T, right.T)])
    else:
        rows = max(len(left), len(right))
        pad = lambda c: np.pad(c, ((rows - len(c), 0), (0, 0)))
        result = pad(left) + (1 if operation == "+" else -1) * pad(right)
    return PPoly(result, x)
