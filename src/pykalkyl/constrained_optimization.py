"""Linear programming and linear or nonlinear least-squares solvers."""

import numpy as np

from .catalog import _integer


def _real(value, label, *, infinite=False):
    values = np.asarray(value)
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{label} must contain real numbers")
    values = values.astype(float, copy=False)
    valid = ~np.isnan(values) if infinite else np.isfinite(values)
    if not np.all(valid):
        raise ValueError(f"{label} contains an invalid numeric value")
    return values


def _vector(value, label, *, infinite=False):
    values = _real(value, label, infinite=infinite)
    if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape and values.size):
        raise ValueError(f"{label} must be a scalar or vector")
    return values.reshape(-1)


def _matrix(value, label):
    values = _real(value, label)
    if values.ndim > 2:
        raise ValueError(f"{label} must be a matrix")
    return np.atleast_2d(values)


def _constraints(matrix, limits, columns, label):
    if (matrix is None or not np.size(matrix)) and (limits is None or not np.size(limits)):
        return None, None
    matrix = _matrix(matrix, label)
    limits = _vector(limits, f"{label} right-hand side")
    if matrix.shape != (limits.size, columns):
        raise ValueError(f"{label} constraints require one column per variable and one limit per row")
    return matrix, limits


def _bounds(lb, ub, size):
    def side(value, label, default):
        if value is None or not np.size(value):
            return np.full(size, default)
        values = _vector(value, label, infinite=True)
        if values.size != size or np.any(values == -default):
            raise ValueError(f"{label} requires one valid bound per variable")
        return values

    lower = side(lb, "lb", -np.inf)
    upper = side(ub, "ub", np.inf)
    if np.any(lower > upper):
        raise ValueError("Lower bounds must be at most the upper bounds")
    return lower, upper


def _count(nargout, maximum):
    nargout = _integer(nargout, 1, "nargout")
    if nargout > maximum:
        raise ValueError(f"nargout must be between 1 and {maximum}")
    return nargout


def _outputs(nargout, *values):
    return values[0] if nargout == 1 else values[:nargout]


def linprog(f, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, *,
            nargout=1, max_iterations=None):
    """Minimize f @ x with optional A @ x <= b, Aeq @ x = beq and bounds.

    Use dense real inputs and [] or None to omit constraints or bounds.
    Variables are unbounded by default. With nargout up to 5, return x as
    a column, objective value, exit flag, solver details and multipliers
    in order. Infeasible or unbounded problems return an empty x.

    Example: x, value = linprog([-1, -2], [[1, 1]], [3], lb=[0, 0], nargout=2)
    """
    from scipy.optimize import linprog as solve

    count = _count(nargout, 5)
    cost = _vector(f, "f")
    if not cost.size:
        raise ValueError("f must contain at least one coefficient")
    a, b = _constraints(A, b, cost.size, "Inequality")
    aeq, beq = _constraints(Aeq, beq, cost.size, "Equality")
    lower, upper = _bounds(lb, ub, cost.size)
    options = {} if max_iterations is None else {"maxiter": _integer(max_iterations, 1, "max_iterations")}
    result = solve(cost, A_ub=a, b_ub=b, A_eq=aeq, b_eq=beq,
                   bounds=np.column_stack((lower, upper)), method="highs", options=options)
    flag = {0: 1, 1: 0, 2: -2, 3: -3, 4: -7}.get(result.status, -7)
    x = result.x.reshape(-1, 1) if result.x is not None else np.empty((0, 1))
    output = {"algorithm": "HiGHS", "iterations": result.nit, "message": result.message}
    multipliers = {}
    if result.success and count >= 5:
        multipliers = {"ineqlin": -result.ineqlin.marginals.reshape(-1, 1),
                       "eqlin": -result.eqlin.marginals.reshape(-1, 1),
                       "lower": result.lower.marginals.reshape(-1, 1),
                       "upper": -result.upper.marginals.reshape(-1, 1)}
    return _outputs(count, x, result.fun, flag, output, multipliers)


def lsqlin(C, d, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, x0=None, *,
           nargout=1, max_iterations=None):
    """Minimize the squared residual of C @ x - d under optional linear constraints.

    Dense real matrices, inequalities, equalities, and component bounds are
    supported. Use [] or None for absent constraints. The default result is
    a column x. nargout up to 5 adds the squared norm, residual column, exit
    flag and solver details. A failed solve with only x requested raises ValueError.

    Example: x, rss = lsqlin([[1, 0], [0, 1]], [2, 3], [[1, 1]], [4], nargout=2)
    """
    from scipy.linalg import qr
    from scipy.optimize import Bounds, LinearConstraint, lsq_linear, minimize

    count = _count(nargout, 5)
    matrix, target = _matrix(C, "C"), _vector(d, "d")
    if not matrix.size or matrix.shape[0] != target.size:
        raise ValueError("C must have one row per observation in d and at least one column")
    columns = matrix.shape[1]
    a, b = _constraints(A, b, columns, "Inequality")
    aeq, beq = _constraints(Aeq, beq, columns, "Equality")
    lower, upper = _bounds(lb, ub, columns)
    initial = None if x0 is None or not np.size(x0) else _vector(x0, "x0")
    if initial is not None and initial.size != columns:
        raise ValueError("x0 must contain one value per variable")
    limit = None if max_iterations is None else _integer(max_iterations, 1, "max_iterations")

    # Eliminate coordinates fixed by equal bounds before calling the solvers.
    fixed = lower == upper
    free = ~fixed
    x = np.empty(columns)
    x[fixed] = lower[fixed]
    adjusted_target = target - matrix[:, fixed] @ x[fixed]
    reduced = matrix[:, free]
    constraints = []
    inconsistent = False
    for source, rhs, equality in ((a, b, False), (aeq, beq, True)):
        if source is not None:
            adjusted_rhs = rhs - source[:, fixed] @ x[fixed]
            reduced_source = source[:, free]
            active = np.any(reduced_source != 0, axis=1)
            unused = adjusted_rhs[~active]
            inconsistent |= np.any(unused != 0 if equality else unused < 0)
            reduced_source, adjusted_rhs = reduced_source[active], adjusted_rhs[active]
            if equality and reduced_source.size:
                candidate, _, rank, _ = np.linalg.lstsq(reduced_source, adjusted_rhs, rcond=None)
                inconsistent |= not np.allclose(reduced_source @ candidate, adjusted_rhs, rtol=1e-10, atol=1e-12)
                if rank < reduced_source.shape[0]:
                    _, _, order = qr(reduced_source.T, pivoting=True, mode="economic")
                    selected = order[:rank]
                    reduced_source, adjusted_rhs = reduced_source[selected], adjusted_rhs[selected]
            if reduced_source.size:
                constraints.append(LinearConstraint(reduced_source, adjusted_rhs if equality else -np.inf,
                                                    adjusted_rhs))
    flag, iterations = 1, 0
    if inconsistent:
        x[free] = np.nan
        flag, algorithm, message = -2, "presolve", "Linear constraints are inconsistent"
    elif not free.any():
        algorithm, message = "fixed bounds", "All variables are fixed"
    elif not constraints and np.all(np.isneginf(lower[free]) & np.isposinf(upper[free])):
        algorithm, message = "SVD least squares", "Unconstrained least-squares solution"
        x[free] = np.linalg.lstsq(reduced, adjusted_target, rcond=None)[0]
    elif not constraints:
        algorithm = "bounded linear least squares"
        result = lsq_linear(reduced, adjusted_target, bounds=(lower[free], upper[free]), max_iter=limit)
        x[free] = result.x
        flag = 1 if result.success else (0 if result.status == 0 else -7)
        iterations, message = result.nit, result.message
    else:
        algorithm = "SLSQP"
        start = np.linalg.lstsq(reduced, adjusted_target, rcond=None)[0] if initial is None else initial[free]
        start = np.clip(start, lower[free], upper[free])

        def objective(candidate):
            residual = reduced @ candidate - adjusted_target
            return 0.5 * (residual @ residual), reduced.T @ residual

        result = minimize(objective, start, jac=True, constraints=constraints,
                          bounds=Bounds(lower[free], upper[free]), method="SLSQP",
                          options={"maxiter": 1000 if limit is None else limit, "ftol": 1e-10})
        x[free] = result.x
        feasible = all(np.all(constraint.lb - 1e-7 <= constraint.A @ result.x)
                       and np.all(constraint.A @ result.x <= constraint.ub + 1e-7)
                       for constraint in constraints)
        flag = (0 if result.status == 9 else -2 if not feasible
                else 1 if result.success else -7)
        iterations, message = result.nit, result.message

    if flag <= 0 and count == 1:
        raise ValueError(f"lsqlin did not find a solution ({message})")
    output = {"algorithm": algorithm, "iterations": iterations, "message": message}
    residual = matrix @ x - target
    return _outputs(count, x.reshape(-1, 1), float(residual @ residual), residual.reshape(-1, 1),
                    flag, output)


def _nonlinear(fun, initial, lower, upper, count, limit, tol, name):
    from scipy.optimize import least_squares

    if np.any((initial.ravel(order="F") < lower) | (initial.ravel(order="F") > upper)):
        raise ValueError("x0 must be within the supplied bounds")
    max_nfev = None if limit is None else _integer(limit, 1, "max_evaluations")
    tolerance = _real(tol, "tol")
    if tolerance.ndim != 0 or tolerance <= np.finfo(float).eps:
        raise ValueError("tol must be a scalar greater than machine epsilon")
    flat = initial.ravel(order="F").copy()
    free = lower < upper
    shape = None

    def restore(point):
        flat[free] = point
        result = flat.reshape(initial.shape, order="F").copy()
        return result if initial.ndim else result.item()

    def evaluate(point):
        nonlocal shape
        values = _real(fun(restore(point)), "Residual")
        if shape is None:
            shape = values.shape
        if not values.size or values.shape != shape:
            raise ValueError("The residual must have a nonempty and consistent shape")
        return values.ravel(order="F")

    algorithm = "fixed bounds"
    if free.any():
        start, lo, hi = flat[free], lower[free], upper[free]
        on_bound = np.any((start == lo) | (start == hi))
        method = "dogbox" if on_bound else "trf"
        algorithm = "dogleg, rectangular trust region" if on_bound else "trust-region reflective"
        result = least_squares(evaluate, start, bounds=(lo, hi), method=method,
                               max_nfev=max_nfev, ftol=tolerance.item(),
                               xtol=tolerance.item(), gtol=tolerance.item())
        x, residual = restore(result.x), result.fun
        flag = {1: 1, 2: 3, 3: 2, 4: 3, 0: 0}.get(result.status, -7)
        evaluations, message = result.nfev, result.message
    else:
        x = restore([])
        residual = evaluate([])
        flag, evaluations, message = 1, 1, "All variables are fixed"
    if flag <= 0 and count == 1:
        raise ValueError(f"{name} did not converge ({message})")
    output = {"algorithm": algorithm, "funcCount": evaluations, "message": message}
    return _outputs(count, x, float(residual @ residual), residual.reshape(shape, order="F"), flag, output)


def _least_squares_inputs(x0, lb, ub, nargout):
    initial = _real(x0, "x0")
    if not initial.size:
        raise ValueError("x0 must be nonempty")
    sizes = []
    for bound in (lb, ub):
        bounds = None if bound is None else np.asarray(bound)
        if bounds is not None and bounds.shape == initial.shape:
            bounds = bounds.ravel(order="F")
        sizes.append(bounds)
    return initial, *_bounds(*sizes, initial.size), _count(nargout, 5)


def lsqnonlin(fun, x0, lb=None, ub=None, *, nargout=1, max_evaluations=None, tol=1e-8):
    """Minimize the sum of squared real residuals from a Python callable fun(x).

    Supply an initial scalar or array. The callback and result use its shape.
    Optional bounds are applied componentwise. nargout up to 5 adds the
    squared norm, residual array, exit flag and solver details.

    Example: x = lsqnonlin(lambda p: [p[0] + p[1] - 3, p[0] - p[1] - 1], [0, 0])
    """
    if not callable(fun):
        raise ValueError("fun must be a Python callable")
    initial, lower, upper, count = _least_squares_inputs(x0, lb, ub, nargout)
    return _nonlinear(fun, initial, lower, upper, count, max_evaluations, tol, "lsqnonlin")


def lsqcurvefit(fun, x0, xdata, ydata, lb=None, ub=None, *, nargout=1,
                max_evaluations=None, tol=1e-8):
    """Fit the parameters of a real Python prediction function fun(x, xdata).

    The callable must return data of the shape of ydata. Supply optional
    component bounds. nargout up to 5 returns the same outputs as lsqnonlin
    with residuals defined as predictions minus ydata.

    Example: x = lsqcurvefit(lambda p, t: p[0] * t + p[1], [0, 0], [0, 1, 2], [1, 3, 5])
    """
    if not callable(fun):
        raise ValueError("fun must be a Python callable")
    data, observed = _real(xdata, "xdata"), _real(ydata, "ydata")
    initial, lower, upper, count = _least_squares_inputs(x0, lb, ub, nargout)

    def residual(point):
        prediction = _real(fun(point, data), "Prediction")
        if prediction.shape != observed.shape:
            raise ValueError("fun(x, xdata) must return an array with the same shape as ydata")
        return prediction - observed

    return _nonlinear(residual, initial, lower, upper, count, max_evaluations, tol, "lsqcurvefit")
