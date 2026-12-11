"""Local minimization and scalar root finding."""

from math import isfinite, sqrt, ulp
from sys import float_info

import numpy as np

from .catalog import _integer


def _finite_scalar(value, label):
    array = np.asarray(value)
    if array.size == 1 and array.dtype.kind in "fiu":
        number = float(array.item())
        if isfinite(number):
            return number
    raise ValueError(f"{label} must be a finite real scalar")


def _positive_scalar(value, label):
    number = _finite_scalar(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be positive")
    return number


def _check_callable(fun):
    if not callable(fun):
        raise ValueError("fun must be a callable that returns a finite real scalar")


def fminbnd(fun, x1, x2, *, tol=1e-4, max_evaluations=500):
    """Find a scalar local minimum between two ordered, finite bounds.

    Pass a Python callable returning a finite real scalar. The keyword arguments
    set the position tolerance and evaluation budget. Return the location and
    raise RuntimeError if the solver runs out of evaluations.

    Example: x = fminbnd(lambda t: (t - 2)**2, 0, 5)
    """
    from scipy.optimize import minimize_scalar

    _check_callable(fun)
    lower = _finite_scalar(x1, "x1")
    upper = _finite_scalar(x2, "x2")
    if lower >= upper:
        raise ValueError("x1 must be less than x2")
    tolerance = _positive_scalar(tol, "tol")
    budget = _integer(max_evaluations, 1, "max_evaluations")

    evaluations = 0

    def evaluate(point):
        nonlocal evaluations
        if evaluations >= budget:
            raise RuntimeError("fminbnd reached its function evaluation limit")
        evaluations += 1
        return _finite_scalar(fun(float(point)), "fun(x)")

    result = minimize_scalar(evaluate, bounds=(lower, upper), method="bounded",
                             options={"xatol": tolerance, "maxiter": budget})
    if not result.success:
        raise RuntimeError(f"fminbnd failed ({result.message})")
    return float(result.x)


def fminsearch(fun, x0, *, x_tol=1e-4, f_tol=1e-4, max_iterations=None,
               max_evaluations=None):
    """Find an unconstrained local minimum with the Nelder–Mead method.

    The Python callable receives a scalar or array with the shape of x0 and
    returns a finite real scalar. Return the location in the same shape. The
    limits default to 200 times the number of variables. Failure to converge
    raises RuntimeError.

    Example: x = fminsearch(lambda v: (v[0] - 2)**2 + (v[1] + 1)**2, [0, 0])
    """
    from scipy.optimize import minimize

    _check_callable(fun)
    initial = np.asarray(x0)
    if not initial.size or initial.dtype.kind not in "fiu":
        raise ValueError("x0 must be a nonempty array or scalar of finite real values")
    with np.errstate(over="ignore"):
        initial = initial.astype(float, copy=False)
    if not np.isfinite(initial).all():
        raise ValueError("x0 must be a nonempty array or scalar of finite real values")

    default_limit = 200 * initial.size
    iterations = (default_limit if max_iterations is None
                  else _integer(max_iterations, 1, "max_iterations"))
    evaluations = (default_limit if max_evaluations is None
                   else _integer(max_evaluations, 1, "max_evaluations"))
    options = {"xatol": _positive_scalar(x_tol, "x_tol"),
               "fatol": _positive_scalar(f_tol, "f_tol"),
               "maxiter": iterations, "maxfev": evaluations}

    def restore_shape(point):
        return point.reshape(initial.shape, order="F") if initial.ndim else float(point[0])

    def evaluate(point):
        return _finite_scalar(fun(restore_shape(point)), "fun(x)")

    result = minimize(evaluate, initial.ravel(order="F"), method="Nelder-Mead", options=options)
    if not result.success:
        raise RuntimeError(f"fminsearch failed ({result.message})")
    return restore_shape(result.x)


def _bracket_root(evaluate, center):
    initial_value = evaluate(center)
    if initial_value == 0:
        return center, center

    radius = max(abs(center) / 50, ulp(center)) if center else 0.02
    for _ in range(64):
        for point in (center - radius, center + radius):
            if not isfinite(point) or point == center:
                continue
            value = evaluate(point)
            if value == 0:
                return point, point
            if (value < 0) != (initial_value < 0):
                return min(point, center), max(point, center)
        radius *= sqrt(2)
    raise ValueError("fzero could not find a sign change near x0. Supply a two-element bracket.")


def fzero(fun, x0, *, tol=None, max_iterations=100):
    """Find a zero of a continuous real scalar function using Brent's method.

    Pass a two-element sign-changing interval or a scalar starting point for a
    bounded search for such an interval. The Python callable must return a
    finite real scalar. The result is a double-precision scalar. The position
    tolerance defaults to double-precision machine epsilon and failure to find
    a bracket raises ValueError.

    Example: x = fzero(lambda t: t**2 - 2, [1, 2])
    """
    from scipy.optimize import brentq

    _check_callable(fun)
    tolerance = float_info.epsilon if tol is None else _positive_scalar(tol, "tol")
    iterations = _integer(max_iterations, 1, "max_iterations")

    def evaluate(point):
        return _finite_scalar(fun(point), "fun(x)")

    initial = np.asarray(x0)
    if initial.size == 1:
        lower, upper = _bracket_root(evaluate, _finite_scalar(initial, "x0"))
        if lower == upper:
            return lower
    elif initial.size == 2 and initial.ndim <= 2:
        lower, upper = sorted(_finite_scalar(point, "x0") for point in initial.ravel())
    else:
        raise ValueError("x0 must be a finite real scalar or a two-element real vector")
    return float(brentq(evaluate, lower, upper, xtol=tolerance, maxiter=iterations))
