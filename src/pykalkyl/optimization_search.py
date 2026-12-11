"""Multiobjective and derivative-free optimization."""

import numpy as np

from .catalog import _integer
from .constrained_optimization import _constraints, _count, _outputs, _real, _vector
from .optimization import _positive_scalar
from .optimization_solvers import _objective, _parameters, _shape_bounds, fmincon


def _epigraph(fun, x0, goal, weight, A, b, Aeq, beq, lb, ub, nonlcon, nargout, tol, max_iterations):
    count = _count(nargout, 5)
    initial, restore = _parameters(x0)
    if not callable(fun) or (nonlcon is not None and not callable(nonlcon)):
        raise ValueError("Supply Python callables for fun and any nonlinear constraints")
    lower, upper = _shape_bounds(lb, ub, np.shape(x0), len(initial))
    initial = np.clip(initial, lower, upper)
    f0 = _real(fun(restore(initial)), "Objective values")
    if not f0.size:
        raise ValueError("fun must return at least one objective value")
    target = np.zeros(f0.size) if goal is None else _vector(goal, "Goal")
    weights = np.ones(f0.size) if weight is None else _vector(weight, "Weight")
    if weights.size != f0.size or target.size != f0.size or not np.any(weights > 0):
        raise ValueError("Supply one goal and weight per objective, with at least one positive weight")
    gamma = np.max((f0.ravel(order="F")[weights > 0] - target[weights > 0]) / weights[weights > 0])
    a, rhs = _constraints(A, b, initial.size, "Inequality")
    ae, re = _constraints(Aeq, beq, initial.size, "Equality")
    am, aem = (None if m is None else np.pad(m, ((0, 0), (0, 1))) for m in (a, ae))

    def objectives(vector):
        values = _real(fun(restore(vector)), "Objective values")
        if values.shape != f0.shape:
            raise ValueError("Objective values must retain their shape")
        return values

    def constraints(extended):
        vector = extended[:-1]
        violation = objectives(vector).ravel(order="F") - target - extended[-1] * weights
        if nonlcon is None:
            return violation, []
        inequalities, equalities = nonlcon(restore(vector))
        return np.r_[violation, _vector(inequalities, "Nonlinear inequalities")], equalities

    solution, _, flag, info = fmincon(
        lambda vector: vector[-1], np.r_[initial, gamma], am, rhs, aem, re,
        np.r_[lower, -np.inf], np.r_[upper, np.inf], constraints, nargout=4,
        tol=tol, max_iterations=max_iterations,
    )
    if flag <= 0 and count == 1:
        raise ValueError(f"Multiobjective optimization stopped ({info['message']})")
    values = objectives(solution[:-1])
    factor = float(np.max(values)) if goal is None else float(solution[-1])
    return _outputs(count, restore(solution[:-1]), values, factor, flag, info)


def fgoalattain(fun, x0, goal, weight, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None,
                nonlcon=None, *, nargout=1, tol=1e-8, max_iterations=1000):
    """Minimize gamma subject to fun(x) <= goal + weight * gamma.

    Dense linear constraints and variable bounds follow fmincon. Additional
    nonlinear constraints use a Python callback returning (c, ceq).
    nargout selects solution, objective values, attainment factor, flag and info.

    Example: x = fgoalattain(lambda t: [(t-1)**2, (t+1)**2], 0.2, [0, 0], [1, 1])
    """
    return _epigraph(fun, x0, goal, weight, A, b, Aeq, beq, lb, ub, nonlcon, nargout, tol, max_iterations)


def fminimax(fun, x0, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, nonlcon=None, *,
             nargout=1, tol=1e-8, max_iterations=1000):
    """Minimize the largest component of a Python vector objective.

    Supports dense bounds and linear or nonlinear constraints through SLSQP.
    nargout selects solution, objective array, maximum value, flag and info.

    Example: x = fminimax(lambda t: [(t-1)**2, (t+1)**2], 0.2)
    """
    return _epigraph(fun, x0, None, None, A, b, Aeq, beq, lb, ub, nonlcon, nargout, tol, max_iterations)


def patternsearch(fun, x0, *, lb=None, ub=None, mesh_size=1, mesh_tolerance=1e-6,
                  max_evaluations=2000, nargout=1):
    """Search the coordinate directions around a point on an adaptive mesh.

    Supports optional component bounds and a finite real scalar objective.
    nargout up to four adds the best value, flag and search statistics.

    Example: x = patternsearch(lambda v: abs(v[0]-1) + abs(v[1]+2), [0, 0])
    """
    count = _count(nargout, 4)
    start, restore = _parameters(x0)
    bounds = _shape_bounds(lb, ub, np.shape(x0), len(start))
    evaluate = _objective(fun, restore)
    budget = _integer(max_evaluations, 1, "Max evaluations")
    step = _positive_scalar(mesh_size, "Mesh size")
    tolerance = _positive_scalar(mesh_tolerance, "Mesh tolerance")
    x = np.clip(start, *bounds)
    value, calls, iterations = evaluate(x), 1, 0
    while step > tolerance and calls < budget:
        improved = False
        iterations += 1
        for coordinate in range(len(x)):
            if improved or calls >= budget:
                break
            for direction in (1, -1):
                candidate = x.copy()
                candidate[coordinate] += direction * step
                candidate = np.clip(candidate, *bounds)
                if candidate[coordinate] == x[coordinate]:
                    continue
                trial = evaluate(candidate)
                calls += 1
                if trial < value:
                    x, value, improved = candidate, trial, True
                    break
                if calls >= budget:
                    break
        step *= 2 if improved and step < np.finfo(float).max / 2 else 0.5
    return _outputs(count, restore(x), value, int(step <= tolerance),
                    {"iterations": iterations, "funcCount": calls, "meshsize": step})


def _search_bounds(lb, ub, n, defaults):
    lower, upper = _shape_bounds(lb, ub, (n,), n)
    width = defaults[1] - defaults[0]
    lo = np.where(np.isneginf(lower), np.minimum(defaults[0], upper - width), lower)
    hi = np.where(np.isposinf(upper), np.maximum(defaults[1], lower + width), upper)
    if np.any(lo > hi) or not np.isfinite(hi - lo).all():
        raise ValueError("Supply finite ordered bounds of representable width")
    return lo, hi


def _generator(seed):
    return np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))


def ga(fun, nvars, *, lb=None, ub=None, intcon=(), seed=None, population_size=64,
       max_generations=150, nargout=1):
    """Minimize a scalar Python objective with a genetic algorithm.

    Uses tournament selection, arithmetic crossover, mutation and elitism.
    Supports box bounds (default [-10, 10]) and 1-based integer indices.
    Outputs up to six include final population and scores.

    Example: x = ga(lambda v: (v[0]-2)**2, 1, lb=[-3], ub=[5], seed=9)
    """
    count = _count(nargout, 6)
    n = _integer(nvars, 1, "Variable count")
    size = _integer(population_size, 4, "Population size")
    generations = _integer(max_generations, 1, "Generations")
    lo, hi = _search_bounds(lb, ub, n, (-10.0, 10.0))
    indices = np.array([_integer(k, 1, "Integer index") - 1 for k in _vector(intcon, "Integer indices")],
                       dtype=np.intp)
    if np.any(indices >= n):
        raise ValueError("Integer index exceeds the variable count")
    lo[indices], hi[indices] = np.ceil(lo[indices]), np.floor(hi[indices])
    if np.any(lo > hi):
        raise ValueError("An integer variable has no feasible value")
    rng = _generator(seed)
    evaluate = _objective(fun, np.copy)

    def round_integers(population):
        population[:, indices] = np.rint(population[:, indices])
        return population

    population = round_integers(rng.uniform(lo, hi, size=(size, n)))
    scores = np.asarray([evaluate(x) for x in population])
    best = float(scores.min())
    stagnant = 0
    for generation in range(1, generations + 1):
        elite = population[np.argmin(scores)].copy()
        tournaments = rng.integers(size, size=(2, size-1, 3))
        winners = np.take_along_axis(tournaments, np.argmin(scores[tournaments], axis=-1)[..., None], axis=-1)
        mother, father = population[winners[..., 0]]
        fractions = rng.random((size - 1, n))
        offspring = fractions * mother + (1 - fractions) * father
        mutation = rng.random((size-1, n)) < max(1 / n, 0.05)
        scale = (hi - lo) * max(0.003, 0.2 * (1 - generation / generations))
        offspring += rng.normal(size=offspring.shape) * scale * mutation
        offspring = round_integers(np.clip(offspring, lo, hi))
        population = np.vstack((elite, offspring))
        scores = np.r_[best, [evaluate(x) for x in offspring]]
        value = float(scores.min())
        stagnant = stagnant + 1 if abs(value - best) <= 1e-12 * max(1, abs(best)) else 0
        best = value
        if stagnant >= 40:
            break
    info = {"generations": generation, "funccount": size + generation * (size - 1)}
    return _outputs(count, population[np.argmin(scores)].copy(), best, int(stagnant >= 40),
                    info, population, scores.reshape(-1, 1))


def particleswarm(fun, nvars, lb=None, ub=None, *, seed=None, swarm_size=40,
                  max_iterations=150, nargout=1):
    """Search a real box with a reproducible global-best particle swarm.

    The bounds default to [-1000, 1000] per variable. Outputs up to five
    include best objective, termination flag, statistics and final points.

    Example: x = particleswarm(lambda v: (v[0]-1)**2, 1, [-5], [5], seed=11)
    """
    count = _count(nargout, 5)
    n = _integer(nvars, 1, "Variable count")
    size = _integer(swarm_size, 2, "Swarm size")
    limit = _integer(max_iterations, 1, "Iterations")
    lo, hi = _search_bounds(lb, ub, n, (-1000.0, 1000.0))
    evaluate = _objective(fun, np.copy)
    rng = _generator(seed)
    points = rng.uniform(lo, hi, size=(size, n))
    velocity = rng.uniform(-1, 1, size=(size, n)) * (hi - lo) * 0.1
    personal = points.copy()
    fitness = np.asarray([evaluate(v) for v in points])
    best, value = personal[np.argmin(fitness)].copy(), float(fitness.min())
    for k in range(limit):
        local, global_attraction = rng.random((2, size, n))
        velocity = 0.7 * velocity + 1.49 * (local * (personal - points) + global_attraction * (best - points))
        proposal = points + velocity
        points = np.clip(proposal, lo, hi)
        velocity[points != proposal] = 0
        scores = np.asarray([evaluate(v) for v in points])
        improved = scores < fitness
        personal[improved], fitness[improved] = points[improved], scores[improved]
        best, value = personal[np.argmin(fitness)].copy(), float(fitness.min())
        if np.max(np.abs(velocity)) <= 1e-7 and np.max(np.abs(points - best)) <= 1e-6:
            break
    info = {"iterations": k + 1, "funccount": size * (k + 2)}
    return _outputs(count, best, value, int(k + 1 < limit), info, {"X": points, "Fval": scores})


def simulannealbnd(fun, x0, lb=None, ub=None, *, seed=None, max_iterations=150, nargout=1):
    """Minimize a finite scalar objective by bounded dual annealing.

    Omitted bounds are derived from x0. Equal bounds fix that component.
    The initial shape is preserved and seed selects the NumPy random stream.
    nargout up to four adds objective, flag and termination statistics.

    Example: x = simulannealbnd(lambda t: (t-1)**2, 0, -5, 5, seed=10)
    """
    from scipy.optimize import dual_annealing

    count = _count(nargout, 4)
    start, restore = _parameters(x0)
    limit = _integer(max_iterations, 1, "Iterations")
    half_width = 10 * np.maximum(1, abs(start))
    raw_lo, raw_hi = _shape_bounds(lb, ub, np.shape(x0), start.size)
    lo = np.where(np.isneginf(raw_lo), np.minimum(start - half_width, raw_hi - half_width), raw_lo)
    hi = np.where(np.isposinf(raw_hi), np.maximum(start + half_width, raw_lo + half_width), raw_hi)
    if np.any(lo > hi) or not np.isfinite(hi - lo).all():
        raise ValueError("Supply finite ordered bounds or an initial point compatible with the supplied bounds")
    start = np.clip(start, lo, hi)
    active = lo < hi
    evaluate = _objective(fun, restore)

    def expand(vector):
        point = start.copy()
        point[active] = vector
        return point

    rng = _generator(seed)
    if not active.any():
        return _outputs(count, restore(start), evaluate(start), 1, {"iterations": 0, "funccount": 1})
    result = dual_annealing(lambda x: evaluate(expand(x)), list(zip(lo[active], hi[active])),
                            maxiter=limit, x0=start[active], rng=rng)
    info = {"iterations": result.nit, "funccount": result.nfev, "message": str(result.message)}
    return _outputs(count, restore(expand(result.x)), float(result.fun), int(result.success), info)
