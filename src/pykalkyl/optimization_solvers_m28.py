"""Option structures, derivative checks, cone programs and MPS import (M28)."""

import numpy as np

from .catalog import _integer
from .constrained_optimization import _bounds, _count, _outputs, _real, _vector
from .optimization_global_m28 import SCALAR_OBJECTIVES
from .optimization_solvers import _constrained_minimum, _linear_constraints, fmincon

_OPTSET_NAMES = ("Algorithm", "DiffMaxChange", "DiffMinChange", "Display", "FunValCheck", "GradConstr",
                 "GradObj", "Hessian", "Jacobian", "LargeScale", "MaxFunEvals", "MaxIter",
                 "MaxPCGIter", "OutputFcn", "PlotFcns", "TolCon", "TolFun", "TolPCG", "TolX", "TypicalX")
_OPTSET_DEFAULTS = {
    "fminsearch": {"Display": "notify", "MaxFunEvals": "200*numberOfVariables",
                   "MaxIter": "200*numberOfVariables", "TolFun": 1e-4, "TolX": 1e-4},
    "fminbnd": {"Display": "notify", "MaxFunEvals": 500, "MaxIter": 500, "TolX": 1e-4},
    "fzero": {"Display": "notify", "FunValCheck": "off", "MaxFunEvals": np.inf,
              "MaxIter": np.inf, "TolX": float(np.finfo(float).eps)},
    "lsqnonneg": {"Display": "notify", "TolX": "10*eps*norm(c,1)*length(c)"},
}


def _match(name, names, label):
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label} names must be nonempty text")
    lowered = {item.lower(): item for item in names}
    if name.lower() in lowered:
        return lowered[name.lower()]
    prefixed = [item for item in names if item.lower().startswith(name.lower())]
    if len(prefixed) == 1:
        return prefixed[0]
    raise ValueError(f"'{name}' is not a recognized {label} name" if not prefixed
                     else f"'{name}' is ambiguous: " + ", ".join(prefixed))


def _pairs(args, named):
    if len(args) % 2:
        raise ValueError("Option names and values must come in pairs")
    return list(zip(args[0::2], args[1::2])) + list(named.items())


def optimset(*args, **named):
    """Create or update an optimization options structure.

    optimset() returns every field as None (empty); optimset('fminsearch') returns that
    solver's defaults; optimset(old, 'Name', value, ...) and optimset(old, new) update a copy.
    Names are case-insensitive and may be unique prefixes. Fields: Algorithm, DiffMaxChange,
    DiffMinChange, Display, FunValCheck, GradConstr, GradObj, Hessian, Jacobian, LargeScale,
    MaxFunEvals, MaxIter, MaxPCGIter, OutputFcn, PlotFcns, TolCon, TolFun, TolPCG, TolX, TypicalX.

    Example: options = optimset("Display", "off", "TolX", 1e-8)
    """
    args = list(args)
    options = {name: None for name in _OPTSET_NAMES}
    if args and isinstance(args[0], str) and len(args) == 1 and not named:
        solver = args[0].lower()
        if solver in _OPTSET_DEFAULTS:
            return {**options, **_OPTSET_DEFAULTS[solver]}
    if args and isinstance(args[0], dict):
        for key, value in args.pop(0).items():
            options[_match(key, _OPTSET_NAMES, "option")] = value
        if args and isinstance(args[0], dict):
            for key, value in args.pop(0).items():
                if value is not None:
                    options[_match(key, _OPTSET_NAMES, "option")] = value
    for name, value in _pairs(args, named):
        options[_match(name, _OPTSET_NAMES, "option")] = value
    return options


_N = "100*numberOfVariables"
_SOLVER_OPTIONS = {
    "fmincon": {"Algorithm": "interior-point", "ConstraintTolerance": 1e-6, "Display": "final",
                "FiniteDifferenceType": "forward", "MaxFunctionEvaluations": 3000,
                "MaxIterations": 1000, "OptimalityTolerance": 1e-6, "StepTolerance": 1e-10,
                "SpecifyObjectiveGradient": False, "SpecifyConstraintGradient": False,
                "UseParallel": False},
    "fminunc": {"Algorithm": "quasi-newton", "Display": "final", "FiniteDifferenceType": "forward",
                "MaxFunctionEvaluations": _N, "MaxIterations": 400, "OptimalityTolerance": 1e-6,
                "StepTolerance": 1e-6, "SpecifyObjectiveGradient": False, "UseParallel": False},
    "fsolve": {"Algorithm": "trust-region-dogleg", "Display": "final", "FunctionTolerance": 1e-6,
               "MaxFunctionEvaluations": _N, "MaxIterations": 400, "OptimalityTolerance": 1e-6,
               "StepTolerance": 1e-6, "SpecifyObjectiveGradient": False, "UseParallel": False},
    "lsqnonlin": {"Algorithm": "trust-region-reflective", "Display": "final", "FunctionTolerance": 1e-6,
                  "MaxFunctionEvaluations": _N, "MaxIterations": 400, "OptimalityTolerance": 1e-6,
                  "StepTolerance": 1e-6, "SpecifyObjectiveGradient": False, "UseParallel": False},
    "lsqcurvefit": {"Algorithm": "trust-region-reflective", "Display": "final", "FunctionTolerance": 1e-6,
                    "MaxFunctionEvaluations": _N, "MaxIterations": 400, "OptimalityTolerance": 1e-6,
                    "StepTolerance": 1e-6, "SpecifyObjectiveGradient": False, "UseParallel": False},
    "quadprog": {"Algorithm": "interior-point-convex", "ConstraintTolerance": 1e-8, "Display": "final",
                 "MaxIterations": 200, "OptimalityTolerance": 1e-8, "StepTolerance": 1e-12},
    "linprog": {"Algorithm": "dual-simplex-highs", "ConstraintTolerance": 1e-4, "Display": "final",
                "OptimalityTolerance": 1e-7},
    "intlinprog": {"Display": "final", "ConstraintTolerance": 1e-4, "IntegerTolerance": 1e-5,
                   "MaxNodes": 1e7, "MaxTime": 7200, "RelativeGapTolerance": 1e-4},
    "ga": {"ConstraintTolerance": 1e-3, "CrossoverFraction": 0.8, "Display": "final",
           "FunctionTolerance": 1e-6, "MaxGenerations": _N, "MaxStallGenerations": 50,
           "PopulationSize": "50 if numberOfVariables <= 5, else 200", "UseParallel": False},
    "gamultiobj": {"ConstraintTolerance": 1e-3, "CrossoverFraction": 0.8, "Display": "final",
                   "FunctionTolerance": 1e-4, "MaxGenerations": "200*numberOfVariables",
                   "MaxStallGenerations": 100,
                   "PopulationSize": "min(max(10*numberOfVariables,40),100)", "UseParallel": False},
    "particleswarm": {"Display": "final", "FunctionTolerance": 1e-6, "InertiaRange": [0.1, 1.1],
                      "MaxIterations": "200*numberOfVariables", "MaxStallIterations": 20,
                      "MinNeighborsFraction": 0.25, "SelfAdjustmentWeight": 1.49,
                      "SocialAdjustmentWeight": 1.49, "SwarmSize": "min(100,10*numberOfVariables)",
                      "UseParallel": False},
    "patternsearch": {"Display": "final", "FunctionTolerance": 1e-6, "InitialMeshSize": 1,
                      "MaxFunctionEvaluations": "2000*numberOfVariables",
                      "MaxIterations": "100*numberOfVariables", "MeshContractionFactor": 0.5,
                      "MeshExpansionFactor": 2, "MeshTolerance": 1e-6, "StepTolerance": 1e-6,
                      "UseParallel": False},
    "simulannealbnd": {"Display": "final", "FunctionTolerance": 1e-6, "InitialTemperature": 100,
                       "MaxFunctionEvaluations": "3000*numberOfVariables", "MaxIterations": np.inf,
                       "ReannealInterval": 100, "TemperatureFcn": "temperatureexp"},
    "surrogateopt": {"BatchUpdateInterval": 1, "Display": "iter",
                     "MaxFunctionEvaluations": "max(200,50*numberOfVariables)",
                     "MinSampleDistance": 1e-3, "MinSurrogatePoints": "max(20,2*numberOfVariables)",
                     "ObjectiveLimit": -np.inf, "UseParallel": False},
}


def _solver(name):
    if not isinstance(name, str) or name.lower() not in _SOLVER_OPTIONS:
        raise ValueError("The solver must be one of: " + ", ".join(sorted(_SOLVER_OPTIONS)))
    return name.lower()


def optimoptions(solver, *args, **named):
    """Create or update solver-specific options (a dict with SolverName and option fields).

    optimoptions('fmincon', 'Display', 'off') starts from that solver's defaults;
    optimoptions(options, 'Name', value) updates a copy. Supported solvers: fmincon, fminunc,
    fsolve, lsqnonlin, lsqcurvefit, quadprog, linprog, intlinprog, ga, gamultiobj,
    particleswarm, patternsearch, simulannealbnd, surrogateopt. Names are case-insensitive;
    defaults documented as expressions are kept as text. This command only builds the structure.

    Example: options = optimoptions("fmincon", "Display", "off", "MaxIterations", 50)
    """
    if isinstance(solver, dict):
        options = dict(solver)
        name = _solver(options.get("SolverName"))
    else:
        name = _solver(solver)
        options = {"SolverName": name, **_SOLVER_OPTIONS[name]}
    for key, value in _pairs(args, named):
        options[_match(key, _SOLVER_OPTIONS[name], f"{name} option")] = value
    return options


def resetoptions(options, names):
    """Reset named options of an optimoptions structure to the solver defaults.

    names is one option name or a list of names (case-insensitive).

    Example: options = resetoptions(optimoptions("ga", "Display", "off"), "Display")
    """
    if not isinstance(options, dict) or "SolverName" not in options:
        raise ValueError("options must come from optimoptions")
    name = _solver(options["SolverName"])
    selected = [names] if isinstance(names, str) else list(np.ravel(names))
    if not selected:
        raise ValueError("Supply at least one option name")
    result = dict(options)
    for item in selected:
        key = _match(str(item), _SOLVER_OPTIONS[name], f"{name} option")
        result[key] = _SOLVER_OPTIONS[name][key]
    return result


def _sphere_with_gradient(x):
    return float(np.sum(x ** 2)), 2 * x


def _rosenbrock_with_gradient(x):
    value = float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
    gradient = np.zeros_like(x)
    gradient[:-1] = -400 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (1 - x[:-1])
    gradient[1:] += 200 * (x[1:] - x[:-1] ** 2)
    return value, gradient


_GRADIENT_OBJECTIVES = {"sphere": _sphere_with_gradient, "rosenbrock": _rosenbrock_with_gradient}


def _jacobian_fd(evaluate, x, kind, step):
    columns = []
    for i in range(x.size):
        h = (np.sqrt(np.finfo(float).eps) if kind == "forward" else np.finfo(float).eps ** (1 / 3))
        h = step if step is not None else h * max(abs(x[i]), 1.0)
        up = x.copy()
        up[i] += h
        if kind == "forward":
            columns.append((evaluate(up) - evaluate(x)) / h)
        else:
            down = x.copy()
            down[i] -= h
            columns.append((evaluate(up) - evaluate(down)) / (2 * h))
    return np.column_stack(columns)


def checkGradients(fun, x0, *, Tolerance=1e-6, Display="off", IsConstrained=False,
                   FiniteDifferenceType="forward", FiniteDifferenceStepSize=None, nargout=1):
    """Compare user-supplied gradients with finite-difference gradients at x0.

    fun returns (f, g) for an objective; with IsConstrained=True it is a nonlinear constraint
    function returning (c, ceq, gc, gceq) with gradients as columns. The error is the largest
    elementwise |g - gfd| / max(1, |g|, |gfd|); valid means all errors are below Tolerance.
    nargout=2 also returns a dict of errors (Objective, or IneqNonlin and EqNonlin).
    Named objectives with gradients: sphere, rosenbrock.

    Example: valid = checkGradients("rosenbrock", [-1, 2])
    """
    count = _count(nargout, 2)
    x = _vector(x0, "x0").astype(float)
    if not x.size:
        raise ValueError("x0 must be nonempty")
    operation = _GRADIENT_OBJECTIVES.get(fun) if isinstance(fun, str) else fun
    if not callable(operation):
        raise ValueError("fun must be a callable or a named objective: " + ", ".join(_GRADIENT_OBJECTIVES))
    if FiniteDifferenceType not in ("forward", "central"):
        raise ValueError("FiniteDifferenceType must be 'forward' or 'central'")
    if Display not in ("off", "on"):
        raise ValueError("Display must be 'off' or 'on'")
    tolerance = float(_real(Tolerance, "Tolerance"))
    step = None if FiniteDifferenceStepSize is None else float(_real(FiniteDifferenceStepSize, "Step size"))
    if tolerance <= 0 or (step is not None and step <= 0):
        raise ValueError("Tolerance and the step size must be positive")

    def error(supplied, estimated):
        supplied = np.asarray(supplied, dtype=float).reshape(estimated.shape, order="F")
        return float(np.max(np.abs(supplied - estimated) / np.maximum(1, np.maximum(np.abs(supplied), np.abs(estimated)))))

    if not IsConstrained:
        def objective(point):
            return np.atleast_1d(float(np.asarray(operation(point.copy())[0]).item()))

        fd = _jacobian_fd(objective, x, FiniteDifferenceType, step)
        gradient = np.asarray(operation(x.copy())[1], dtype=float).reshape(-1)
        if gradient.size != x.size:
            raise ValueError("The gradient must have one entry per variable")
        errors = {"Objective": error(gradient, fd.reshape(-1))}
    else:
        c, ceq, gc, gceq = operation(x.copy())
        errors = {}
        for label, index, grad in (("IneqNonlin", 0, gc), ("EqNonlin", 1, gceq)):
            values = np.asarray(operation(x.copy())[index], dtype=float).reshape(-1)
            if not values.size:
                errors[label] = 0.0
                continue
            fd = _jacobian_fd(lambda p, i=index: np.asarray(operation(p.copy())[i], dtype=float).reshape(-1),
                              x, FiniteDifferenceType, step)
            errors[label] = error(np.asarray(grad, dtype=float).reshape(x.size, values.size), fd.T)
    valid = all(value < tolerance for value in errors.values())
    return _outputs(count, bool(valid), errors)


def _last_variable(x):
    return float(x[-1])


def _semi_chebyshev_exp(x, s):
    """Linear Chebyshev fit a + b*w of exp(w) on [0, 1] with x = [a, b, t]."""
    if np.isnan(s[0, 0]):
        s = np.array([[0.01, 0.0], [0.01, 0.0]])
    w1 = np.arange(0, 1 + s[0, 0] / 2, s[0, 0])
    w2 = np.arange(0, 1 + s[1, 0] / 2, s[1, 0])
    k1 = np.exp(w1) - x[0] - x[1] * w1 - x[2]
    k2 = -(np.exp(w2) - x[0] - x[1] * w2) - x[2]
    return [], [], k1, k2, s


_SEMI_OBJECTIVES = {**SCALAR_OBJECTIVES, "last_variable": _last_variable}
_SEMI_CONSTRAINTS = {"chebyshev_exp": _semi_chebyshev_exp}


def fseminf(fun, x0, ntheta, seminfcon, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, *,
            nargout=1, tol=1e-8, max_iterations=1000):
    """Minimize a scalar objective under semi-infinite constraints sampled on a grid.

    seminfcon(x, S) returns (c, ceq, K1, ..., Kntheta, S): ordinary constraints, then each
    semi-infinite constraint sampled on its own grid (K <= 0), and the sampling intervals.
    S is NaN on the first call; the S returned then is reused. Solved with SLSQP (fmincon) over the
    sampled constraints, so the answer is local and only as exact as the grid. nargout up to 4
    returns x, fval, exitflag, output. Named built-ins: fun 'last_variable' with seminfcon
    'chebyshev_exp' (best linear Chebyshev fit of exp(w) on [0, 1], x = [a, b, t]).

    Example: x = fseminf("last_variable", [1, 1, 1], 2, "chebyshev_exp")
    """
    count = _count(nargout, 4)
    theta = _integer(ntheta, 1, "ntheta")
    objective = fun if callable(fun) else _SEMI_OBJECTIVES.get(fun)
    constraint = seminfcon if callable(seminfcon) else _SEMI_CONSTRAINTS.get(seminfcon)
    if not callable(objective) or not callable(constraint):
        raise ValueError("fun and seminfcon must be callables or named built-ins")
    state = {"S": np.full((theta, 2), np.nan)}

    def parts(x):
        result = constraint(x.copy(), state["S"])
        if len(result) != theta + 3:
            raise ValueError("seminfcon must return (c, ceq, K1, ..., Kntheta, S)")
        state["S"] = np.asarray(result[-1], dtype=float).reshape(theta, -1)
        return (np.asarray(result[0], dtype=float).reshape(-1), np.asarray(result[1], dtype=float).reshape(-1),
                [np.asarray(k, dtype=float).reshape(-1) for k in result[2:-1]])

    start = _vector(x0, "x0").astype(float)
    parts(start)

    def nonlcon(x):
        c, ceq, ks = parts(x)
        return np.concatenate([c, *ks]), ceq

    x, value, flag, info = fmincon(lambda x: objective(np.asarray(x)), start, A, b, Aeq, beq, lb, ub, nonlcon,
                                   nargout=4, tol=tol, max_iterations=max_iterations)
    if flag <= 0 and count == 1:
        raise ValueError(f"fseminf did not converge ({info['message']})")
    return _outputs(count, x, value, flag, info)


def secondordercone(A, b, d, gamma):
    """Define the second-order cone constraint norm(A*x - b) <= d'*x - gamma.

    Returns a dict with the matrix A, vector b, vector d and scalar gamma, for coneprog.

    Example: cone = secondordercone([[1, 0], [0, 1]], [0, 0], [0, 0], -1)
    """
    matrix = np.atleast_2d(_real(A, "A"))
    offset, direction = _vector(b, "b"), _vector(d, "d")
    if matrix.ndim != 2 or offset.size != matrix.shape[0] or direction.size != matrix.shape[1]:
        raise ValueError("A must be m-by-n with b of length m and d of length n")
    return {"A": matrix, "b": offset, "d": direction, "gamma": float(_real(gamma, "gamma"))}


def coneprog(f, socConstraints, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, *, nargout=1,
             tol=1e-10, max_iterations=1000):
    """Minimize f'*x subject to second-order cone and linear constraints.

    socConstraints is one or a list of secondordercone dicts. Linear constraints and bounds
    follow linprog. Solved locally with SLSQP on norm(A*x-b) <= d'*x-gamma (squared form as a
    fallback); the problems are convex, so a converged point is global up to solver tolerance. nargout up to 4 returns x (column),
    fval, exitflag (1 solved) and output.

    Example: x = coneprog([1, 1], [secondordercone([[1, 0], [0, 1]], [0, 0], [0, 0], -1)])
    """
    from scipy.optimize import NonlinearConstraint

    count = _count(nargout, 4)
    cost = _vector(f, "f").astype(float)
    n = cost.size
    cones = [socConstraints] if isinstance(socConstraints, dict) else list(socConstraints)
    if not cones:
        raise ValueError("Supply at least one second-order cone constraint")
    linear = list(_linear_constraints(A, b, Aeq, beq, n))
    cones = [secondordercone(c["A"], c["b"], c["d"], c["gamma"]) for c in cones]
    if any(c["d"].size != n for c in cones):
        raise ValueError("Cone constraints must have one column per variable")

    def direct(cone):
        def value(x):
            return cone["d"] @ x - cone["gamma"] - np.linalg.norm(cone["A"] @ x - cone["b"])

        def gradient(x):
            r = cone["A"] @ x - cone["b"]
            length = np.linalg.norm(r)
            return cone["d"] - (cone["A"].T @ r / length if length > 0 else 0.0)

        return NonlinearConstraint(value, 0, np.inf, jac=gradient)

    def squared(cone):
        def inside(x):
            slack = cone["d"] @ x - cone["gamma"]
            return np.array([slack, slack * slack - np.sum((cone["A"] @ x - cone["b"]) ** 2)])

        return NonlinearConstraint(inside, np.zeros(2), np.full(2, np.inf))

    bounds = _bounds(lb, ub, n)
    best, rng = None, np.random.default_rng(0)
    for build in (direct, squared):
        constraints = linear + [build(cone) for cone in cones]
        for attempt in range(4):
            start = np.zeros(n) if attempt == 0 else rng.normal(size=n)
            result, flag = _constrained_minimum(lambda x: (cost @ x, cost), start, bounds, constraints,
                                                tol=tol, max_iterations=max_iterations, jac=True)
            if flag == 1:
                best = result, flag
                break
        if best:
            break
    if best is None:
        if count == 1:
            raise ValueError("coneprog did not find a feasible optimum")
        flag = -2
    else:
        result, flag = best
    info = {"iterations": getattr(result, "nit", None), "message": str(result.message)}
    return _outputs(count, result.x.reshape(-1, 1), float(cost @ result.x), flag, info)


def mpsread(filename):
    r"""Read a free-format MPS file (or MPS text containing newlines) into a problem dict.

    Handles ROWS (N, L, G, E), COLUMNS with INTORG/INTEND markers, RHS, RANGES and BOUNDS
    (UP, LO, FX, FR, MI, PL, BV, LI, UI). Names must not contain spaces. The objective
    constant is ignored, and maximization files (OBJSENSE MAX) are rejected. Returns dict
    f, intcon (1-based), Aineq, bineq, Aeq, beq, lb, ub and solver.

    Example: problem = mpsread("NAME T\nROWS\n N COST\n L LIM\nCOLUMNS\n X COST -1 LIM 1\nRHS\n RHS LIM 4\nENDATA")
    """
    if isinstance(filename, str) and "\n" in filename:
        lines = filename.splitlines()
    else:
        with open(filename, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    section, sense_next = None, False
    row_type, order, columns, column_index = {}, [], [], {}
    entries, rhs, ranges, bounds, integer_markers = [], {}, {}, [], False
    integers = set()
    objective_row = None
    for raw in lines:
        if not raw.strip() or raw.startswith("*"):
            continue
        tokens = raw.split()
        if not raw[0].isspace():
            section = tokens[0].upper()
            if section == "OBJSENSE" and len(tokens) > 1:
                if tokens[1].upper().startswith("MAX"):
                    raise ValueError("Maximization MPS files are not supported")
            if section == "ENDATA":
                break
            continue
        if section == "OBJSENSE":
            if tokens[0].upper().startswith("MAX"):
                raise ValueError("Maximization MPS files are not supported")
        elif section == "ROWS":
            kind, name = tokens[0].upper(), tokens[1]
            if kind not in ("N", "L", "G", "E"):
                raise ValueError(f"Unknown row type '{kind}'")
            if kind == "N":
                if objective_row is None:
                    objective_row = name
                continue
            row_type[name] = kind
            order.append(name)
        elif section == "COLUMNS":
            if len(tokens) >= 3 and tokens[1] == "'MARKER'":
                integer_markers = tokens[2] == "'INTORG'"
                continue
            name = tokens[0]
            if name not in column_index:
                column_index[name] = len(columns)
                columns.append(name)
                if integer_markers:
                    integers.add(name)
            for row, value in zip(tokens[1::2], tokens[2::2]):
                entries.append((row, column_index[name], float(value)))
        elif section in ("RHS", "RANGES"):
            body = tokens[1:] if len(tokens) % 2 else tokens
            target = rhs if section == "RHS" else ranges
            for row, value in zip(body[0::2], body[1::2]):
                target[row] = float(value)
        elif section == "BOUNDS":
            kind = tokens[0].upper()
            valueless = kind in ("FR", "MI", "PL", "BV")
            body = tokens[1:]
            if len(body) == (1 if valueless else 2):
                name, value = body[0], (None if valueless else float(body[1]))
            else:
                name, value = body[1], (None if valueless or len(body) < 3 else float(body[2]))
            if name not in column_index:
                raise ValueError(f"Bound refers to unknown column '{name}'")
            bounds.append((kind, column_index[name], name, value))
        else:
            raise ValueError(f"Unsupported MPS section '{section}'")
    if objective_row is None or not columns:
        raise ValueError("The MPS file must define an objective row and columns")
    n = len(columns)
    f = np.zeros(n)
    dense = {name: np.zeros(n) for name in order}
    for row, j, value in entries:
        if row == objective_row:
            f[j] += value
        elif row in dense:
            dense[row][j] += value
    lb, ub = np.zeros(n), np.full(n, np.inf)
    for kind, j, name, value in bounds:
        if kind == "UP":
            ub[j] = value
            if value < 0 and lb[j] == 0:
                lb[j] = -np.inf
        elif kind == "LO":
            lb[j] = value
        elif kind == "FX":
            lb[j] = ub[j] = value
        elif kind == "FR":
            lb[j], ub[j] = -np.inf, np.inf
        elif kind == "MI":
            lb[j] = -np.inf
        elif kind == "PL":
            ub[j] = np.inf
        elif kind == "BV":
            lb[j], ub[j] = 0.0, 1.0
            integers.add(name)
        elif kind in ("LI", "UI"):
            (lb if kind == "LI" else ub)[j] = value
            integers.add(name)
        else:
            raise ValueError(f"Unsupported bound type '{kind}'")
    ineq, ineq_b, eq, eq_b = [], [], [], []
    for name in order:
        kind, a = row_type[name], dense[name]
        right, span = rhs.get(name, 0.0), ranges.get(name)
        if kind == "L":
            ineq.append(a), ineq_b.append(right)
            if span is not None:
                ineq.append(-a), ineq_b.append(-(right - abs(span)))
        elif kind == "G":
            ineq.append(-a), ineq_b.append(-right)
            if span is not None:
                ineq.append(a), ineq_b.append(right + abs(span))
        elif span is None:
            eq.append(a), eq_b.append(right)
        else:
            low, high = (right, right + span) if span > 0 else (right + span, right)
            ineq.extend((a, -a)), ineq_b.extend((high, -low))
    intcon = np.array([column_index[name] + 1 for name in columns if name in integers], dtype=float)
    return {"f": f.reshape(-1, 1), "intcon": intcon.reshape(-1, 1) if intcon.size else np.empty((0, 1)),
            "Aineq": np.array(ineq).reshape(-1, n), "bineq": np.array(ineq_b).reshape(-1, 1),
            "Aeq": np.array(eq).reshape(-1, n), "beq": np.array(eq_b).reshape(-1, 1),
            "lb": lb.reshape(-1, 1), "ub": ub.reshape(-1, 1),
            "solver": "intlinprog" if intcon.size else "linprog"}
