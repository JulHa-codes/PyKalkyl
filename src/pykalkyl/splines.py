"""Additional scalar piecewise polynomial spline workflows."""

from math import factorial

import numpy as np

from .catalog import _integer
from .curve_fitting import _data, _piecewise, _vector


def _lagrange_slope(x, y, left):
    from scipy.interpolate import KroghInterpolator

    selection = slice(None, 4) if left else slice(-4, None)
    edge = 0 if left else -1
    return float(KroghInterpolator(x[selection] - x[edge], y[selection]).derivative(0))


def csape(x, y, conds=None, *, end_values=None):
    """Interpolate real scalar data with a cubic spline and chosen end conditions.

    Sites are sorted and duplicate values averaged. The default and 'clamped'
    use endpoint slopes of local cubic interpolants. Choose 'not-a-knot',
    'periodic' with matching endpoints, 'second', or 'variational' for a
    natural spline. Use end_values=[left, right] for clamped slopes or
    prescribed second derivatives. A pair [1, 2] can mix derivative orders.

    Example: s = csape([0, 1, 2], [0, 1, 0], 'variational')
    """
    from scipy.interpolate import CubicSpline

    x, y, _ = _data(x, y)
    if conds is None:
        conds = "clamped"
    values = None if end_values is None else _vector(end_values, "End values")
    if values is not None and values.size != 2:
        raise ValueError("Supply one end condition value per endpoint")
    if isinstance(conds, str):
        choice = conds.lower()
        options = {"clamped": (1, 1), "complete": (1, 1), "second": (2, 2)}
        if choice in ("not-a-knot", "periodic", "variational"):
            boundary = "natural" if choice == "variational" else choice
            spline = CubicSpline(x, y, bc_type=boundary, extrapolate=True)
            return spline
        if choice not in options:
            raise ValueError("Unknown cubic spline end condition")
        orders = options[choice]
    else:
        orders = tuple(_vector(conds, "End derivative orders"))
        if orders == (0, 0):
            return CubicSpline(x, y, bc_type="periodic", extrapolate=True)
        if len(orders) != 2 or any(order not in (1, 2) for order in orders):
            raise ValueError("Supply two derivative orders from 1 or 2, or [0, 0] for periodic")
    if values is None:
        values = [_lagrange_slope(x, y, index == 0) if order == 1 else 0
                  for index, order in enumerate(orders)]
    boundary = tuple((int(order), value) for order, value in zip(orders, values))
    return CubicSpline(x, y, bc_type=boundary, extrapolate=True)


def spapi(knots, x, y, option=None):
    """Interpolate scalar data with a spline of the given order or knot vector.

    Accepts one value per site or successive derivative constraints at
    repeated sites. Use option='noderiv' to average repeated observations.
    Automatic knots use moving means of the interior sites. Returns a
    piecewise polynomial compatible with fnval, fnder and fnint.

    Example: spline = spapi(3, [0, 1, 2, 3], [0, 1, 4, 9])
    """
    from scipy.interpolate import BSpline, PPoly
    from scipy.sparse.linalg import MatrixRankWarning, spsolve
    from warnings import catch_warnings, simplefilter

    sites, values = _vector(x, "Sites"), _vector(y, "Values")
    if sites.size != values.size or sites.size < 2:
        raise ValueError("Supply at least two sites with one value per site")
    if option not in (None, "noderiv"):
        raise ValueError("The optional fourth argument must be 'noderiv'")
    if option == "noderiv":
        sites, values, _ = _data(sites, values)
    else:
        sort = np.argsort(sites, kind="stable")
        sites, values = sites[sort], values[sort]
    knot_values = _vector(knots, "Knots or order")
    count = sites.size
    first = np.r_[True, sites[1:] != sites[:-1]]
    repetitions = np.arange(count) - np.maximum.accumulate(np.where(first, np.arange(count), 0))
    if knot_values.size == 1:
        order = min(_integer(knot_values.item(), 1, "Spline order"), count)
        if order == 1:
            middle = (sites[:-1] / 2) + (sites[1:] / 2)
        else:
            middle = np.lib.stride_tricks.sliding_window_view(sites[1:-1], order - 1) if count > order else None
            middle = np.mean(middle, axis=1) if middle is not None else []
        knot_values = np.r_[np.full(order, sites[0]), middle, np.full(order, sites[-1])]
    else:
        order = knot_values.size - count
    if (not 1 <= order <= count or np.any(np.diff(knot_values) < 0)
            or knot_values[order - 1] >= knot_values[count]
            or np.any(repetitions >= order)
            or sites[0] < knot_values[order - 1] or sites[-1] > knot_values[count]):
        raise ValueError("Knots, spline order and sites must admit the requested interpolation")
    degree = order - 1
    if repetitions.max():
        basis = BSpline(knot_values, np.eye(count), degree, extrapolate=False)
        matrix = np.empty((count, count))
        for derivative in np.unique(repetitions):
            rows = repetitions == derivative
            matrix[rows] = basis(sites[rows], nu=int(derivative))
        try:
            weights = np.linalg.solve(matrix, values)
        except np.linalg.LinAlgError as error:
            raise ValueError("Spline interpolation constraints are singular") from error
    else:
        matrix = BSpline.design_matrix(sites, knot_values, degree).tocsc()
        with catch_warnings():
            simplefilter("error", MatrixRankWarning)
            try:
                weights = spsolve(matrix, values)
            except MatrixRankWarning as error:
                raise ValueError("Spline interpolation constraints are singular") from error
    if not np.isfinite(weights).all():
        raise ValueError("Spline interpolation did not produce finite coefficients")
    polynomial = PPoly.from_spline((knot_values, weights, degree))
    breaks = polynomial.x
    nonempty = (breaks[:-1] < breaks[1:]) & (breaks[:-1] >= breaks[degree]) & (breaks[1:] <= breaks[count])
    return PPoly(polynomial.c[:, nonempty], np.r_[breaks[:-1][nonempty], breaks[count]])


def fnbrk(f, *parts):
    """Extract parts of a real univariate piecewise polynomial.

    Ask for 'form', 'variables', 'dimension', 'interval', 'breaks',
    'coefficients', 'pieces', or 'order', with unambiguous prefixes.
    Multiple names give a tuple. With no parts, return a dictionary.
    A positive index selects a 1-based piece. A pair changes the interval.

    Example: breaks, coefs = fnbrk(csapi([0, 1, 2], [0, 1, 4]), 'b', 'c')
    """
    from scipy.interpolate import PPoly

    spline = _piecewise(f)
    if len(parts) == 1 and not isinstance(parts[0], str):
        item = _vector(parts[0], "Piece index or interval")
        if not item.size:
            return spline
        if item.size == 1:
            piece = _integer(item.item(), 1, "Piece index") - 1
            if piece >= spline.c.shape[1]:
                raise ValueError("Piece index exceeds the number of polynomial pieces")
            return PPoly(spline.c[:, piece:piece + 1].copy(), spline.x[piece:piece + 2].copy())
        if item.size != 2 or item[0] >= item[1]:
            raise ValueError("Supply an increasing two-element interval")
        interior = spline.x[(spline.x > item[0]) & (spline.x < item[1])]
        edges = np.r_[item[0], interior, item[1]]
        coefficients = [spline.derivative(power)(edges[:-1]) / factorial(power)
                        for power in range(spline.c.shape[0] - 1, -1, -1)]
        return PPoly(np.asarray(coefficients), edges)

    values = {
        "form": "pp", "variables": 1, "dimension": 1,
        "interval": spline.x[[0, -1]].reshape(1, 2),
        "breaks": spline.x.reshape(1, -1).copy(), "coefficients": spline.c.T.copy(),
        "pieces": spline.c.shape[1], "order": spline.c.shape[0],
    }
    if not parts:
        return values
    selected = []
    for part in parts:
        names = [name for name in values if isinstance(part, str) and part and name.startswith(part.lower())]
        if len(names) != 1:
            raise ValueError(f"Unknown or ambiguous piecewise polynomial part: {part!r}")
        selected.append(values[names[0]])
    return selected[0] if len(selected) == 1 else tuple(selected)
