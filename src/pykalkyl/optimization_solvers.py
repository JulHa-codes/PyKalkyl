"""Nonlinear equations and dense continuous or mixed-integer optimization."""

import numpy as np

from .catalog import _integer
from .constrained_optimization import _bounds, _constraints, _count, _matrix, _outputs, _real, _vector, linprog
from .optimization import _finite_scalar, _positive_scalar


def _parameters(x0):
    initial = _real(x0, "x0")
    if not initial.size:
        raise ValueError("x0 must be nonempty")

    def restore(vector):
        data = np.reshape(vector, initial.shape, order="F")
        return data.copy() if initial.ndim else data.item()

    return initial.ravel(order="F"), restore


def _objective(fun, restore):
    if not callable(fun):
        raise ValueError("fun must be a Python callable")

    def evaluate(vector):
        return _finite_scalar(fun(restore(vector)), "Objective value")

    return evaluate


def fsolve(fun, x0, *, nargout=1, tol=1e-8, max_evaluations=1000):
    """Find a zero of a real square system of nonlinear equations.

    fun receives x with the shape of x0 and returns one residual per variable.
    The residual must converge within tol. nargout up to 4 returns x, the
    residual with its original shape, exit flag and solver diagnostics in order.

    Example: x = fsolve(lambda v: [v[0] + v[1] - 3, v[0] ** 2 - v[1]], [1, 2])
    """
    from scipy.optimize import root

    if not callable(fun):
        raise ValueError("fun must be a Python callable")
    count = _count(nargout, 4)
    start, restore = _parameters(x0)
    tolerance = _positive_scalar(tol, "tol")
    budget = _integer(max_evaluations, 1, "max_evaluations")
    shape = None

    def residual(values):
        nonlocal shape
        result = _real(fun(restore(values)), "Residual")
        if shape is None:
            shape = result.shape
        if result.size != values.size or result.shape != shape:
            raise ValueError("The residual must have a fixed shape and one value per variable")
        return result.ravel(order="F")

    result = root(residual, start, method="hybr", options={"xtol": tolerance, "maxfev": budget})
    flag = 1 if np.max(np.abs(result.fun)) <= tolerance else (0 if result.status == 2 else -2)
    return _solver_outputs(count, restore, result, flag, "hybrid",
                           value=result.fun.reshape(shape, order="F"), function="fsolve")


def _solver_outputs(count, restore, result, flag, algorithm, *, value, function):
    if flag <= 0 and count == 1:
        raise ValueError(f"{function} did not converge ({result.message})")
    output = {"algorithm": algorithm, "message": str(result.message),
              "iterations": getattr(result, "nit", None), "funcCount": getattr(result, "nfev", None)}
    return _outputs(count, restore(result.x), value, flag, output)


def fminunc(fun, x0, *, nargout=1, tol=1e-6, max_iterations=1000):
    """Minimize a differentiable unconstrained real objective using BFGS.

    The Python callable receives a scalar or array shaped like x0 and
    returns a finite scalar. nargout up to 4 adds the value, exit flag
    and solver diagnostics. tol is the gradient convergence tolerance.

    Example: x = fminunc(lambda v: (v[0] - 3)**2 + (v[1] + 1)**2, [0, 0])
    """
    from scipy.optimize import minimize

    count = _count(nargout, 4)
    start, restore = _parameters(x0)
    result = minimize(_objective(fun, restore), start, method="BFGS",
                      options={"gtol": _positive_scalar(tol, "tol"),
                               "maxiter": _integer(max_iterations, 1, "max_iterations")})
    flag = 1 if result.success else (0 if result.status == 1 else -2)
    return _solver_outputs(count, restore, result, flag, "BFGS", value=float(result.fun),
                           function="fminunc")


def _linear_constraints(A, b, Aeq, beq, columns):
    from scipy.optimize import LinearConstraint

    inequalities, limits = _constraints(A, b, columns, "Inequality")
    equalities, targets = _constraints(Aeq, beq, columns, "Equality")
    result = []
    if inequalities is not None:
        result.append(LinearConstraint(inequalities, -np.inf, limits))
    if equalities is not None:
        result.append(LinearConstraint(equalities, targets, targets))
    return result


def _within(value, lo, hi, tol):
    return (np.all(np.isfinite(value)) and np.all(value >= lo - tol) and np.all(value <= hi + tol))


def _constrained_minimum(objective, start, bounds, constraints, *, tol, max_iterations, jac=None):
    from scipy.optimize import Bounds, LinearConstraint, minimize

    lower, upper = bounds
    initial = np.clip(start, lower, upper)
    result = minimize(objective, initial, jac=jac, method="SLSQP", bounds=Bounds(lower, upper),
                      constraints=constraints, options={"ftol": tol, "maxiter": max_iterations})
    threshold = max(1e-8, tol)
    feasible = _within(result.x, lower, upper, threshold) and all(
        _within(item.A @ result.x if isinstance(item, LinearConstraint) else item.fun(result.x),
                item.lb, item.ub, threshold)
        for item in constraints
    )
    if result.success and feasible:
        flag = 1
    elif getattr(result, "status", None) == 9:
        flag = 0
    else:
        flag = -2 if not feasible else -7
    return result, flag


def _nonlinear_constraints(nonlcon, restore, start):
    from scipy.optimize import NonlinearConstraint

    if not callable(nonlcon):
        raise ValueError("nonlcon must return the pair (inequalities, equalities)")

    def evaluate(vector):
        inequality, equality = nonlcon(restore(vector))
        return _vector(inequality, "Nonlinear inequalities"), _vector(equality, "Nonlinear equalities")

    limits = tuple(item.size for item in evaluate(start))
    result = []
    for position, size in enumerate(limits):
        if not size:
            continue

        def constraint(vector, component=position):
            values = evaluate(vector)
            if tuple(item.size for item in values) != limits:
                raise ValueError("The number of nonlinear constraints must stay constant")
            return values[component]

        result.append(NonlinearConstraint(constraint, -np.inf if position == 0 else 0, 0))
    return result


def _shape_bounds(lb, ub, x0_shape, size):
    bounds = []
    for value in (lb, ub):
        if value is not None and np.shape(value) == x0_shape:
            value = np.ravel(value, order="F")
        bounds.append(value)
    return _bounds(*bounds, size)


def fmincon(fun, x0, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, nonlcon=None, *,
            nargout=1, tol=1e-8, max_iterations=1000):
    """Find a local real minimum under bounds and linear or nonlinear constraints.

    Dense linear constraints use A @ x <= b and Aeq @ x = beq, with x
    flattened by columns. A Python nonlcon(x) returns (c, ceq), requiring
    c <= 0 and ceq = 0. The SLSQP solver preserves the shape of x0 for
    callbacks and output. nargout in 1..4 selects solution, value, flag and info.

    Example: x = fmincon(lambda v: (v[0]-2)**2 + (v[1]-2)**2, [0, 0], [[1, 1]], [2])
    """
    count = _count(nargout, 4)
    start, restore = _parameters(x0)
    objective = _objective(fun, restore)
    bounds = _shape_bounds(lb, ub, np.shape(x0), start.size)
    constraints = _linear_constraints(A, b, Aeq, beq, start.size)
    if nonlcon is not None:
        constraints.extend(_nonlinear_constraints(nonlcon, restore, np.clip(start, *bounds)))
    result, flag = _constrained_minimum(
        objective, start, bounds, constraints, tol=_positive_scalar(tol, "tol"),
        max_iterations=_integer(max_iterations, 1, "max_iterations"),
    )
    return _solver_outputs(count, restore, result, flag, "SLSQP", value=float(result.fun),
                           function="fmincon")


def quadprog(H, f=None, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, x0=None, *,
             nargout=1, tol=1e-8, max_iterations=1000):
    """Minimize 0.5 * x.T @ H @ x + f.T @ x under linear constraints.

    Supports dense real convex quadratic programs. H is symmetrized and must
    be positive semidefinite. Optional bounds and inequalities use the same
    conventions as linprog. nargout in 1..4 selects x, value, flag and info.

    Example: x, value = quadprog(2 * eye(2), [-4, -6], [[1, 1]], [4], nargout=2)
    """
    count = _count(nargout, 4)
    h = _matrix(H, "H")
    if not h.size or h.shape[0] != h.shape[1]:
        raise ValueError("H must be a nonempty square matrix")
    n = h.shape[0]
    linear = np.zeros(n) if f is None or not np.size(f) else _vector(f, "f")
    start = np.zeros(n) if x0 is None or not np.size(x0) else _vector(x0, "x0")
    if linear.size != n or start.size != n:
        raise ValueError("f and x0 must contain one entry per variable")
    h = 0.5 * h + 0.5 * h.T
    eigenvalues = np.linalg.eigvalsh(h)
    if eigenvalues[0] < -100 * np.finfo(float).eps * np.max(np.abs(eigenvalues)):
        raise ValueError("H must be positive semidefinite for convex quadratic programming")
    tolerance = _positive_scalar(tol, "tol")
    limit = _integer(max_iterations, 1, "max_iterations")
    if not np.any(h):
        return linprog(linear, A, b, Aeq, beq, lb, ub, nargout=count, max_iterations=limit)

    def objective(x):
        product = h @ x
        return 0.5 * (x @ product) + linear @ x, product + linear

    result, flag = _constrained_minimum(objective, start, _bounds(lb, ub, n),
                                        _linear_constraints(A, b, Aeq, beq, n),
                                        tol=tolerance, max_iterations=limit, jac=True)
    return _solver_outputs(count, lambda x: x.reshape(-1, 1), result, flag, "SLSQP",
                           value=float(result.fun), function="quadprog")


def intlinprog(f, intcon, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, *,
               nargout=1, max_nodes=None, time_limit=None, relative_gap=None):
    """Minimize a real linear cost with a 1-based selection of integer variables.

    Optional dense constraints and variable bounds use the linprog conventions.
    Omitted bounds are infinite. Use a node limit, time limit in seconds or
    relative gap to stop HiGHS early. nargout in 1..4 selects x, value, flag
    and info. If no feasible point is returned, x is an empty column.

    Example: x, value = intlinprog([-1, -1], [1, 2], [[2, 2]], [5], lb=[0, 0], nargout=2)
    """
    from scipy.optimize import Bounds, milp

    count = _count(nargout, 4)
    cost = _vector(f, "f")
    if not cost.size:
        raise ValueError("f must contain at least one coefficient")
    indices = _vector(intcon, "Integer indices")
    if np.any((indices < 1) | (indices > cost.size) | (indices != np.floor(indices))):
        raise ValueError("intcon must contain 1-based indices into f")
    integer = np.zeros(cost.size, dtype=np.uint8)
    integer[indices.astype(np.intp) - 1] = 1
    constraints = _linear_constraints(A, b, Aeq, beq, cost.size)
    bounds = Bounds(*_bounds(lb, ub, cost.size))
    options = {}
    if max_nodes is not None:
        options["node_limit"] = _integer(max_nodes, 0, "max_nodes")
    if time_limit is not None:
        options["time_limit"] = _positive_scalar(time_limit, "time_limit")
    if relative_gap is not None:
        options["mip_rel_gap"] = _finite_scalar(relative_gap, "relative_gap")
        if options["mip_rel_gap"] < 0:
            raise ValueError("relative_gap must be nonnegative")
    result = milp(cost, integrality=integer, bounds=bounds, constraints=constraints, options=options)
    flag = {0: 1, 1: 2 if result.x is not None else 0, 2: -2, 3: -3}.get(result.status, -9)
    output = {"message": str(result.message), "numnodes": getattr(result, "mip_node_count", None),
              "relativegap": getattr(result, "mip_gap", None), "bestbound": getattr(result, "mip_dual_bound", None)}
    solution = result.x.reshape(-1, 1) if result.x is not None else np.empty((0, 1))
    return _outputs(count, solution, result.fun, flag, output)
