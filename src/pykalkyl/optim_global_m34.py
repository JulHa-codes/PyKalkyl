"""Multi-start global search helpers (M34): start point sets, solver settings and solution records."""

import time

import numpy as np

from .optim_util_m34 import integer, positive, real_array, vector
from .optimization_global_m28 import SCALAR_OBJECTIVES, _resolve


def CustomStartPointSet(points):
    """Wrap a matrix of start points (one point per row) as a start point set dict.

    Example: s = CustomStartPointSet([[0, 0], [1, 2], [-1, 3]])
    """
    pts = real_array(points, "points")
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2 or not pts.size:
        raise ValueError("points must be a nonempty matrix with one point per row")
    return {"form": "CustomStartPointSet", "StartPoints": pts, "NumStartPoints": pts.shape[0],
            "DimStartPoints": pts.shape[1]}


def RandomStartPointSet(NumStartPoints=10, ArtificialBound=1000, *, seed=None):
    """Describe uniformly random start points.

    Points are drawn uniformly between a problem's finite bounds; an unbounded side is replaced by
    the starting point plus or minus ArtificialBound. seed makes the draw reproducible.

    Example: s = RandomStartPointSet(NumStartPoints=20, ArtificialBound=50, seed=1)
    """
    return {"form": "RandomStartPointSet", "NumStartPoints": integer(NumStartPoints, 1, "NumStartPoints"),
            "ArtificialBound": positive(ArtificialBound, "ArtificialBound"), "Seed": seed}


def GlobalOptimSolution(X, Fval, Exitflag=1, X0=None):
    """Create a record of one local solution: point, value, exit flag and start point.

    Example: sol = GlobalOptimSolution([1, 1], 0.0, 1, [0, 0])
    """
    return {"form": "GlobalOptimSolution", "X": vector(X, "X"), "Fval": float(vector(Fval, "Fval", size=1)[0]),
            "Exitflag": int(Exitflag), "X0": None if X0 is None else vector(X0, "X0")}


def _objective(problem):
    solver = problem.get("solver")
    if solver in ("fmincon", "fminunc"):
        fun = _resolve(problem["objective"], SCALAR_OBJECTIVES, "objective")
        return lambda x: float(fun(np.asarray(x, float)))
    if solver in ("lsqnonlin", "lsqcurvefit"):
        fun = problem["objective"]
        if not callable(fun):
            raise ValueError("A least-squares objective must be a callable")
        if solver == "lsqnonlin":
            return lambda x: float(np.sum(np.asarray(fun(np.asarray(x, float)), float) ** 2))
        xdata, ydata = np.asarray(problem["xdata"], float), np.asarray(problem["ydata"], float)
        return lambda x: float(np.sum((np.asarray(fun(np.asarray(x, float), xdata), float) - ydata) ** 2))
    raise ValueError("problem must come from createOptimProblem (fmincon, fminunc, lsqnonlin or lsqcurvefit)")


def _bounds(problem, x0):
    n = x0.size
    lo = np.full(n, -np.inf) if problem.get("lb") is None else vector(problem["lb"], "lb", size=n, allow_inf=True)
    hi = np.full(n, np.inf) if problem.get("ub") is None else vector(problem["ub"], "ub", size=n, allow_inf=True)
    return lo, hi


def _local_solver(problem, objective, x0, lo, hi):
    from scipy.optimize import minimize

    constraints = []
    if problem.get("Aineq") is not None and np.size(problem["Aineq"]):
        a, b = real_array(problem["Aineq"], "Aineq"), vector(problem.get("bineq"), "bineq")
        constraints.append({"type": "ineq", "fun": lambda x, a=a, b=b: b - a @ x})
    if problem.get("Aeq") is not None and np.size(problem["Aeq"]):
        a, b = real_array(problem["Aeq"], "Aeq"), vector(problem.get("beq"), "beq")
        constraints.append({"type": "eq", "fun": lambda x, a=a, b=b: a @ x - b})
    if callable(problem.get("nonlcon")):
        nonl = problem["nonlcon"]

        def split(x):
            c, ceq = nonl(x)
            return np.atleast_1d(np.asarray(c, float)), np.atleast_1d(np.asarray(ceq, float))

        constraints.append({"type": "ineq", "fun": lambda x: -split(x)[0]})
        constraints.append({"type": "eq", "fun": lambda x: split(x)[1]})
    bounds = [(None if np.isinf(l) else l, None if np.isinf(h) else h) for l, h in zip(lo, hi)]
    start = np.clip(x0, lo, hi)

    def run(point):
        res = minimize(objective, np.clip(point, lo, hi), method="SLSQP", bounds=bounds,
                       constraints=constraints, options={"maxiter": 500, "ftol": 1e-12})
        return res
    return run, start


def _start_points(starts, x0, lo, hi, seed):
    n = x0.size
    if starts is None:
        starts = 10
    spec = starts
    bound = 1000.0
    if isinstance(spec, dict):
        form = spec.get("form")
        if form == "CustomStartPointSet":
            pts = real_array(spec["StartPoints"], "StartPoints")
            if pts.shape[1] != n:
                raise ValueError("Start points must have one column per variable")
            return pts
        if form != "RandomStartPointSet":
            raise ValueError("starts must be a count, a matrix or a start point set")
        count, bound = spec["NumStartPoints"], float(spec["ArtificialBound"])
        seed = spec.get("Seed") if seed is None else seed
    elif np.ndim(spec) == 0:
        count = integer(spec, 1, "starts")
    else:
        pts = real_array(spec, "starts")
        if pts.ndim != 2 or pts.shape[1] != n:
            raise ValueError("Start points must have one column per variable")
        return pts
    low = np.where(np.isinf(lo), x0 - bound, lo)
    high = np.where(np.isinf(hi), x0 + bound, hi)
    return low + np.random.default_rng(seed).random((count, n)) * (high - low)


def _collect(runs, ftol, xtol):
    runs = sorted(runs, key=lambda r: r[1])
    good = [r for r in runs if r[2] > 0] or runs
    unique = []
    for x, f, flag, x0 in good:
        if not any(np.linalg.norm(x - u[0]) <= xtol * max(1.0, np.linalg.norm(u[0]))
                   and abs(f - u[1]) <= ftol * max(1.0, abs(u[1])) for u in unique):
            unique.append((x, f, flag, x0))
    return [GlobalOptimSolution(x, f, flag, x0) for x, f, flag, x0 in unique]


def _run(kind, problem, starts, seed, ftol, xtol, max_time, trial=None):
    objective = _objective(problem)
    x0 = vector(problem["x0"], "x0")
    lo, hi = _bounds(problem, x0)
    solve, first = _local_solver(problem, objective, x0, lo, hi)
    begin = time.perf_counter()
    runs, count = [], [0]

    def launch(point):
        res = solve(point)
        count[0] += int(res.nfev)
        runs.append((np.asarray(res.x, float), float(res.fun), 1 if res.success else 0,
                     np.asarray(point, float)))
        return res

    def out_of_time():
        return time.perf_counter() - begin > max_time

    if trial is None:
        for point in [first] + list(_start_points(starts, x0, lo, hi, seed)):
            if out_of_time():
                break
            launch(point)
    else:
        res = launch(first)
        accepted = [(res.x, np.linalg.norm(first - res.x))]
        low = np.where(np.isinf(lo), x0 - 1000.0, lo)
        high = np.where(np.isinf(hi), x0 + 1000.0, hi)
        pool = low + np.random.default_rng(seed).random((trial["trials"], x0.size)) * (high - low)
        for index in np.argsort([objective(p) for p in pool]):
            if len(runs) >= trial["stage_one"] or out_of_time():
                break
            point = pool[index]
            if any(np.linalg.norm(point - xs) < r for xs, r in accepted):
                continue
            res = launch(point)
            accepted.append((res.x, np.linalg.norm(point - res.x)))
    if not runs:
        raise ValueError("MaxTime expired before any local solve finished")
    solutions = _collect(runs, ftol, xtol)
    best = solutions[0]
    succeeded = int(sum(r[2] for r in runs))
    output = {"funcCount": count[0], "localSolverTotal": len(runs), "localSolverSuccess": succeeded,
              "localSolverIncomplete": len(runs) - succeeded,
              "message": f"{kind} completed {len(runs)} local solves"}
    return best["X"], best["Fval"], int(succeeded > 0), output, solutions


def MultiStart(problem=None, starts=None, *, seed=None, UseParallel=False, Display="final",
               FunctionTolerance=1e-6, XTolerance=1e-6, MaxTime=np.inf, StartPointsToRun="all", nargout=1):
    """Create multi-start settings, or run local solves from many start points on a problem.

    Without problem, returns a settings dict. With a problem dict (as built by createOptimProblem,
    fmincon/fminunc/lsqnonlin/lsqcurvefit; objective may be a built-in test name or a callable) the
    local solver (SLSQP) runs from the problem's x0 and from starts: a count of uniform random
    points, a matrix with one point per row, or a CustomStartPointSet/RandomStartPointSet dict.
    Returns the best point, its value, an exit flag (1 when any local solve converged), an output
    dict and the list of distinct local solutions (GlobalOptimSolution dicts, best first);
    nargout selects how many.

    Example: x, fval = MultiStart(createOptimProblem('fmincon', 'objective', 'rastrigin', 'x0', [2, 2], 'lb', [-5, -5], 'ub', [5, 5]), 30, seed=2, nargout=2)
    """
    if problem is None:
        return {"form": "MultiStart", "UseParallel": bool(UseParallel), "Display": Display,
                "FunctionTolerance": positive(FunctionTolerance, "FunctionTolerance"),
                "XTolerance": positive(XTolerance, "XTolerance"), "MaxTime": MaxTime,
                "StartPointsToRun": StartPointsToRun, "Seed": seed}
    result = _run("MultiStart", problem, starts, seed, positive(FunctionTolerance, "FunctionTolerance"),
                  positive(XTolerance, "XTolerance"), MaxTime)
    return _pick(nargout, result)


def _pick(nargout, result):
    nargout = integer(nargout, 1, "nargout")
    if nargout > 5:
        raise ValueError("nargout must be between 1 and 5")
    return result[0] if nargout == 1 else result[:nargout]


def GlobalSearch(problem=None, *, seed=None, NumTrialPoints=1000, NumStageOnePoints=200, Display="final",
                 FunctionTolerance=1e-6, XTolerance=1e-6, MaxTime=np.inf, nargout=1):
    """Create scatter-search settings, or run the search on a problem.

    Without problem, returns a settings dict. With a problem dict (see MultiStart) it solves from
    x0, scatters NumTrialPoints random points, ranks them by objective value and starts local
    solves from the best ones, skipping points that lie closer to an earlier solution than that
    solve's own start point did, until NumStageOnePoints solves are used. A simplified
    scatter strategy. Returns the same outputs as MultiStart.

    Example: x, fval = GlobalSearch(createOptimProblem('fmincon', 'objective', 'rastrigin', 'x0', [2, 2], 'lb', [-5, -5], 'ub', [5, 5]), seed=1, NumTrialPoints=200, NumStageOnePoints=20, nargout=2)
    """
    if problem is None:
        return {"form": "GlobalSearch", "NumTrialPoints": integer(NumTrialPoints, 1, "NumTrialPoints"),
                "NumStageOnePoints": integer(NumStageOnePoints, 1, "NumStageOnePoints"), "Display": Display,
                "FunctionTolerance": positive(FunctionTolerance, "FunctionTolerance"),
                "XTolerance": positive(XTolerance, "XTolerance"), "MaxTime": MaxTime, "Seed": seed}
    trial = {"trials": integer(NumTrialPoints, 1, "NumTrialPoints"),
             "stage_one": integer(NumStageOnePoints, 1, "NumStageOnePoints")}
    result = _run("GlobalSearch", problem, None, seed, positive(FunctionTolerance, "FunctionTolerance"),
                  positive(XTolerance, "XTolerance"), MaxTime, trial)
    return _pick(nargout, result)
