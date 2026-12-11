"""Global and multiobjective optimization commands added in M28."""

import numpy as np

from .catalog import _integer
from .constrained_optimization import _constraints, _count, _outputs, _real, _vector
from .optimization_search import _generator, _search_bounds


def _sphere(x):
    return float(np.sum(x ** 2))


def _rosenbrock(x):
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def _rastrigin(x):
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def _ackley(x):
    n = x.size
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / n))
                 - np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e)


def _himmelblau(x):
    return float((x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2)


def _zdt1(x):
    g = 1 + 9 * np.mean(x[1:]) if x.size > 1 else 1.0
    return [float(x[0]), float(g * (1 - np.sqrt(x[0] / g)))]


SCALAR_OBJECTIVES = {"sphere": _sphere, "rosenbrock": _rosenbrock, "rastrigin": _rastrigin,
                     "ackley": _ackley, "himmelblau": _himmelblau}
VECTOR_OBJECTIVES = {"schaffer": lambda x: [float(x[0] ** 2), float((x[0] - 2) ** 2)],
                     "zdt1": _zdt1}


def _resolve(fun, table, label):
    operation = table.get(fun) if isinstance(fun, str) else fun
    if not callable(operation):
        raise ValueError(f"{label} must be a callable or one of the named objectives: "
                         + ", ".join(sorted(table)))
    return operation


def _scalar_value(value):
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("The objective must return a finite real scalar")
    return float(array.item())


def _vector_value(value, count=None):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not array.size or not np.isfinite(array).all():
        raise ValueError("The objective must return finite real values")
    array = array.astype(float).reshape(-1)
    if count is not None and array.size != count:
        raise ValueError("The number of objectives must stay constant")
    return array


def _linear_inequalities(A, b, Aeq, beq, n):
    if (Aeq is not None and np.size(Aeq)) or (beq is not None and np.size(beq)):
        raise ValueError("Linear equality constraints are not supported by this solver; "
                         "eliminate them or use fmincon")
    matrix, limit = _constraints(A, b, n, "Inequality")
    return matrix, limit


def _violation(points, matrix, limit):
    if matrix is None:
        return np.zeros(len(points))
    return np.sum(np.maximum(points @ matrix.T - limit, 0), axis=1)


def _nondominated(values):
    keep = np.ones(len(values), dtype=bool)
    for i, row in enumerate(values):
        dominated = np.all(values <= row, axis=1) & np.any(values < row, axis=1)
        keep[i] = not dominated.any()
    return keep


def _constrained_ranks(values, violation):
    count = len(values)
    leq = np.all(values[:, None, :] <= values[None, :, :], axis=2)
    lt = np.any(values[:, None, :] < values[None, :, :], axis=2)
    pareto = leq & lt
    feasible = violation <= 0
    both = feasible[:, None] & feasible[None, :]
    dominates = np.where(both, pareto, violation[:, None] < violation[None, :])
    np.fill_diagonal(dominates, False)
    ranks = np.full(count, -1)
    counts = dominates.sum(axis=0)
    front = np.flatnonzero(counts == 0)
    level = 0
    while front.size:
        ranks[front] = level
        counts = counts - dominates[front].sum(axis=0)
        counts[ranks >= 0] = -1
        front = np.flatnonzero(counts == 0)
        level += 1
    return ranks


def _crowding(values, ranks):
    distance = np.zeros(len(values))
    for level in np.unique(ranks):
        members = np.flatnonzero(ranks == level)
        if members.size <= 2:
            distance[members] = np.inf
            continue
        for column in range(values.shape[1]):
            order = members[np.argsort(values[members, column], kind="stable")]
            span = values[order[-1], column] - values[order[0], column]
            distance[order[[0, -1]]] = np.inf
            if span > 0:
                distance[order[1:-1]] += (values[order[2:], column] - values[order[:-2], column]) / span
    return distance


def gamultiobj(fun, nvars, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, *, seed=None,
               population_size=None, max_generations=None, nargout=1):
    """Find a Pareto set of a vector objective with an NSGA-II genetic algorithm.

    fun maps a row of nvars values to two or more objectives. Supports bounds
    (default [-10, 10]) and linear inequalities A*x <= b through constrained
    domination; equality constraints are not supported. seed makes runs
    repeatable. nargout up to 6 returns x, fval, exitflag, output, population, scores.
    Named objectives: schaffer, zdt1.

    Example: x, fval = gamultiobj("schaffer", 1, lb=[-5], ub=[5], seed=1, nargout=2)
    """
    count = _count(nargout, 6)
    n = _integer(nvars, 1, "Variable count")
    objective = _resolve(fun, VECTOR_OBJECTIVES, "fun")
    size = (min(max(10 * n, 40), 100) if population_size is None
            else _integer(population_size, 4, "Population size"))
    size += size % 2
    generations = (200 * n if max_generations is None else _integer(max_generations, 1, "Generations"))
    lo, hi = _search_bounds(lb, ub, n, (-10.0, 10.0))
    matrix, limit = _linear_inequalities(A, b, Aeq, beq, n)
    rng = _generator(seed)
    evaluations = 0
    objectives = None

    def evaluate(points):
        nonlocal evaluations, objectives
        rows = []
        for point in points:
            row = _vector_value(objective(point.copy()), objectives)
            objectives = row.size
            rows.append(row)
        evaluations += len(points)
        if objectives < 2:
            raise ValueError("A multiobjective problem needs at least two objective values")
        return np.asarray(rows)

    population = rng.uniform(lo, hi, size=(size, n))
    scores = evaluate(population)
    violation = _violation(population, matrix, limit)
    span = np.where(hi > lo, hi - lo, 1.0)
    eta = 20.0
    for _ in range(generations):
        ranks = _constrained_ranks(scores, violation)
        crowd = _crowding(scores, ranks)
        pairs = rng.integers(size, size=(2, size))
        better = (ranks[pairs[0]] < ranks[pairs[1]]) | (
            (ranks[pairs[0]] == ranks[pairs[1]]) & (crowd[pairs[0]] >= crowd[pairs[1]]))
        parents = population[np.where(better, pairs[0], pairs[1])]
        mother, father = parents[0::2], parents[1::2]
        u = rng.random(mother.shape)
        beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
        swap = rng.random(mother.shape) < 0.5
        first = np.where(swap, 0.5 * ((1 + beta) * mother + (1 - beta) * father), mother)
        second = np.where(swap, 0.5 * ((1 - beta) * mother + (1 + beta) * father), father)
        children = np.clip(np.vstack((first, second)), lo, hi)
        mutate = rng.random(children.shape) < 1 / n
        u = rng.random(children.shape)
        delta = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta + 1)))
        children = np.clip(np.where(mutate, children + delta * span, children), lo, hi)
        child_scores = evaluate(children)
        everyone = np.vstack((population, children))
        all_scores = np.vstack((scores, child_scores))
        all_violation = np.r_[violation, _violation(children, matrix, limit)]
        ranks = _constrained_ranks(all_scores, all_violation)
        crowd = _crowding(all_scores, ranks)
        order = np.lexsort((-crowd, ranks))[:size]
        population, scores, violation = everyone[order], all_scores[order], all_violation[order]
    feasible = violation <= 1e-12
    front_ranks = _constrained_ranks(scores[feasible] if feasible.any() else scores,
                                     violation[feasible] if feasible.any() else violation)
    pool = population[feasible] if feasible.any() else population
    pool_scores = scores[feasible] if feasible.any() else scores
    selected = front_ranks == 0
    x, fval = pool[selected], pool_scores[selected]
    _, unique = np.unique(np.round(fval, 12), axis=0, return_index=True)
    x, fval = x[np.sort(unique)], fval[np.sort(unique)]
    flag = 0 if feasible.any() else -2
    if flag < 0 and count == 1:
        raise ValueError("gamultiobj found no feasible point")
    info = {"generations": generations, "funccount": evaluations,
            "maxconstraint": float(violation.max()),
            "message": "Optimization terminated: maximum number of generations exceeded."}
    return _outputs(count, x, fval, flag, info, population, scores)


def paretosearch(fun, nvars, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, *, seed=None,
                 max_evaluations=None, nargout=1):
    """Approximate a Pareto front by weighted-Chebyshev scalarization with local Powell search.

    This is not a pattern search: random feasible samples fix an ideal point,
    then each weight vector is polished with Powell's method. Supports bounds
    (default [-10, 10]) and linear inequalities. nargout up to 4 returns x, fval, exitflag, output.

    Example: x, fval = paretosearch("schaffer", 1, lb=[-5], ub=[5], seed=1, nargout=2)
    """
    from scipy.optimize import Bounds, minimize

    count = _count(nargout, 4)
    n = _integer(nvars, 1, "Variable count")
    objective = _resolve(fun, VECTOR_OBJECTIVES, "fun")
    lo, hi = _search_bounds(lb, ub, n, (-10.0, 10.0))
    matrix, limit = _linear_inequalities(A, b, Aeq, beq, n)
    budget = 40000 if max_evaluations is None else _integer(max_evaluations, 100, "Max evaluations")
    rng = _generator(seed)
    seen_points, seen_values = [], []
    objectives = None

    def evaluate(point):
        nonlocal objectives
        row = _vector_value(objective(np.array(point, dtype=float)), objectives)
        objectives = row.size
        seen_points.append(np.array(point, dtype=float))
        seen_values.append(row)
        return row

    samples = rng.uniform(lo, hi, size=(max(40, 20 * n), n))
    samples = samples[_violation(samples, matrix, limit) <= 0]
    if not len(samples):
        raise ValueError("No feasible sample was found in the bounds and linear constraints")
    sampled = np.asarray([evaluate(point) for point in samples])
    if objectives < 2:
        raise ValueError("A multiobjective problem needs at least two objective values")
    ideal = sampled.min(axis=0)
    scale = np.where(np.ptp(sampled, axis=0) > 0, np.ptp(sampled, axis=0), 1.0)
    if objectives == 2:
        t = np.linspace(0.02, 0.98, 25)
        weights = np.column_stack((t, 1 - t))
    else:
        weights = rng.dirichlet(np.ones(objectives), size=12 * objectives)
    per_run = max(50, min(200 * n, budget // (len(weights) + 1)))
    for weight in weights:
        def scalar(point, weight=weight):
            p = np.clip(point, lo, hi)
            penalty = 0.0 if matrix is None else float(_violation(p[None], matrix, limit)[0])
            row = _vector_value(objective(p.copy()), objectives)
            seen_points.append(p.copy())
            seen_values.append(row)
            return float(np.max(weight * (row - ideal) / scale)) + 1e3 * penalty

        cost = np.max(weight * (sampled - ideal) / scale, axis=1)
        start = samples[int(np.argmin(cost))]
        minimize(scalar, start, method="Powell", bounds=Bounds(lo, hi),
                 options={"maxfev": per_run, "xtol": 1e-8, "ftol": 1e-10})
    points, values = np.asarray(seen_points), np.asarray(seen_values)
    ok = _violation(points, matrix, limit) <= 1e-12
    points, values = points[ok], values[ok]
    keep = _nondominated(values)
    points, values = points[keep], values[keep]
    _, unique = np.unique(np.round(values, 10), axis=0, return_index=True)
    unique = np.sort(unique)
    info = {"funccount": len(seen_points), "message": "Weighted-Chebyshev scalarization finished."}
    return _outputs(count, points[unique], values[unique], 1, info)


def surrogateopt(fun, lb, ub, intcon=None, A=None, b=None, Aeq=None, beq=None, *, seed=None,
                 max_evaluations=None, min_surrogate_points=None, nargout=1):
    """Minimize an expensive bounded objective with a cubic radial-basis surrogate.

    This is a compact surrogate search (Latin hypercube start, cubic RBF model, candidate
    scoring by surrogate value and distance), not an exact reference algorithm. Bounds must
    be finite; intcon lists 1-based integer variables; A*x <= b is enforced by
    rejection. Default budget is max(200, 50*nvars). nargout up to 4 returns
    x, fval, exitflag (0 at the evaluation limit), output and trials.

    Example: x, fval = surrogateopt("rosenbrock", [-2, -2], [2, 2], seed=3, nargout=2)
    """
    from scipy.interpolate import RBFInterpolator

    count = _count(nargout, 5)
    lo, hi = _vector(lb, "lb"), _vector(ub, "ub")
    if lo.size != hi.size or not lo.size or np.any(lo >= hi):
        raise ValueError("lb and ub must be finite vectors with lb < ub")
    n = lo.size
    objective = _resolve(fun, SCALAR_OBJECTIVES, "fun")
    integer = np.zeros(n, dtype=bool)
    if intcon is not None and np.size(intcon):
        for k in _vector(intcon, "intcon"):
            integer[_integer(k, 1, "Integer index") - 1] = True
        if np.any(np.flatnonzero(integer) >= n):
            raise ValueError("Integer index exceeds the variable count")
        lo, hi = np.where(integer, np.ceil(lo), lo), np.where(integer, np.floor(hi), hi)
        if np.any(lo > hi):
            raise ValueError("An integer variable has no feasible value")
    matrix, limit = _linear_inequalities(A, b, Aeq, beq, n)
    budget = max(200, 50 * n) if max_evaluations is None else _integer(max_evaluations, 2, "Max evaluations")
    initial = max(20, 2 * n) if min_surrogate_points is None else _integer(min_surrogate_points, n + 2, "Min surrogate points")
    initial = min(initial, budget)
    rng = _generator(seed)
    span = np.where(hi > lo, hi - lo, 1.0)

    def finish(points):
        points = np.clip(points, lo, hi)
        points[:, integer] = np.rint(points[:, integer])
        return points

    def feasible(points):
        return points[_violation(points, matrix, limit) <= 1e-12]

    unit = (np.argsort(rng.random((initial, n)), axis=0) + rng.random((initial, n))) / initial
    start = feasible(finish(lo + unit * span))
    for _ in range(200):
        if len(start) >= initial:
            break
        start = np.vstack((start, feasible(finish(rng.uniform(lo, hi, size=(initial, n))))))
    if not len(start):
        raise ValueError("No feasible point was found for the linear constraints")
    points = list(start[:initial])
    values = [_scalar_value(objective(p.copy())) for p in points]
    weights = (0.3, 0.5, 0.8, 0.95)
    sigmas = (0.2, 0.1, 0.05, 0.01)
    step = 0
    while len(points) < budget:
        x, y = np.asarray(points), np.asarray(values)
        best = x[int(np.argmin(y))]
        pool = []
        for _ in range(20):
            sigma = sigmas[step % 4] * span
            local = best + rng.normal(size=(500, n)) * sigma
            wide = rng.uniform(lo, hi, size=(500, n))
            pool = feasible(finish(np.vstack((local, wide))))
            if len(pool):
                break
        if not len(pool):
            break
        pool = np.unique(pool, axis=0)
        distance = np.min(np.linalg.norm(((pool[:, None, :] - x[None, :, :]) / span), axis=2), axis=1)
        keep = distance > 1e-3 * np.sqrt(n)
        pool, distance = pool[keep], distance[keep]
        if not len(pool):
            step += 1
            if step > 1000:
                break
            continue
        try:
            model = RBFInterpolator((x - lo) / span, y, kernel="cubic", degree=1)
            predicted = model((pool - lo) / span)
        except (np.linalg.LinAlgError, ValueError):
            predicted = rng.random(len(pool))
        vs = (predicted - predicted.min()) / max(np.ptp(predicted), 1e-300)
        vd = (distance.max() - distance) / max(np.ptp(distance), 1e-300)
        w = weights[step % 4]
        choice = pool[int(np.argmin(w * vs + (1 - w) * vd))]
        points.append(choice)
        values.append(_scalar_value(objective(choice.copy())))
        step += 1
    x, y = np.asarray(points), np.asarray(values)
    index = int(np.argmin(y))
    info = {"funccount": len(values), "elapsedtime": 0.0,
            "message": "surrogateopt stopped because it exceeded the function evaluation limit."}
    return _outputs(count, x[index], float(y[index]), 0, info, {"Locations": x, "Fvals": y.reshape(-1, 1)})


_PROBLEM_FIELDS = {
    "fmincon": ("objective", "x0", "Aineq", "bineq", "Aeq", "beq", "lb", "ub", "nonlcon", "options"),
    "fminunc": ("objective", "x0", "options"),
    "lsqnonlin": ("objective", "x0", "lb", "ub", "options"),
    "lsqcurvefit": ("objective", "x0", "xdata", "ydata", "lb", "ub", "options"),
}
_REQUIRED = {"fmincon": ("objective", "x0"), "fminunc": ("objective", "x0"),
             "lsqnonlin": ("objective", "x0"), "lsqcurvefit": ("objective", "x0", "xdata", "ydata")}


def createOptimProblem(solverName, *pairs, **named):
    """Create a local-solver problem structure for global search workflows.

    Pass the solver ('fmincon', 'fminunc', 'lsqnonlin' or 'lsqcurvefit') and name/value
    pairs, either positionally or as keywords. Field names are matched case-insensitively.
    objective and x0 are required (lsqcurvefit also needs xdata and ydata). The result
    is a dict holding the solver, the supplied fields and default options.

    Example: problem = createOptimProblem("fmincon", "objective", "rosenbrock", "x0", [0, 0])
    """
    solver = solverName.lower() if isinstance(solverName, str) else None
    if solver not in _PROBLEM_FIELDS:
        raise ValueError("solverName must be one of: " + ", ".join(_PROBLEM_FIELDS))
    if len(pairs) % 2:
        raise ValueError("Supply name/value pairs")
    items = list(zip(pairs[0::2], pairs[1::2])) + list(named.items())
    allowed = {name.lower(): name for name in _PROBLEM_FIELDS[solver]}
    problem = {"solver": solver}
    for name, value in items:
        key = allowed.get(name.lower() if isinstance(name, str) else None)
        if key is None:
            raise ValueError(f"'{name}' is not a field of a {solver} problem")
        problem[key] = value
    for name in _REQUIRED[solver]:
        if name not in problem:
            raise ValueError(f"A {solver} problem requires the field '{name}'")
    problem["x0"] = np.asarray(_real(problem["x0"], "x0"))
    if "options" not in problem:
        from .optimization_solvers_m28 import optimoptions

        problem["options"] = optimoptions(solver)
    return problem
