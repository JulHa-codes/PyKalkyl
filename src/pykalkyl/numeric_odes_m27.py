"""Portable numerical solutions for initial, delay and boundary value problems."""

from bisect import bisect_left
from threading import Lock

import numpy as np
from scipy import integrate, interpolate, optimize

from .array_tools import _entries
from .catalog import _integer
from .numeric_sets_m27 import _real_scalar
from .solvers import _vector
from .statistical_learning import _outputs


_ODE = frozenset(("RelTol", "AbsTol", "MaxStep", "InitialStep"))
_DDE = _ODE | {"Jumps"}
_BVP = frozenset(("RelTol", "AbsTol", "NMax", "FJacobian", "BCJacobian"))
_VODE = Lock()


def _name(name, allowed):
    if not isinstance(name, str) or not name:
        raise ValueError("Option name is required")
    found = [key for key in sorted(allowed) if key.casefold().startswith(name.casefold())]
    precise = [key for key in found if key.casefold() == name.casefold()]
    if precise:
        return precise[0]
    if len(found) != 1:
        raise ValueError(f"Unknown or ambiguous solver option: {name}")
    return found[0]


def _setopts(allowed, args, kw):
    output = {}
    while args and isinstance(args[0], dict):
        for key, value in args[0].items():
            if value is not None:
                output[_name(key, allowed)] = value
        args = args[1:]
    if len(args) % 2:
        raise ValueError("Positional options must be name/value pairs")
    output.update({_name(key, allowed): value for key, value in zip(args[::2], args[1::2])})
    output.update({_name(key, allowed): value for key, value in kw.items()})
    return output


def _getopt(allowed, options, name, default):
    if not isinstance(options, dict):
        raise ValueError("Solver options structure is required")
    name = _name(name, allowed)
    value = options.get(name)
    return default if value is None else value


def odeset(*args, **options):
    """Create or merge supported explicit ODE options, including tolerances and maximum step.

    Example: odeset("RelTol", 1e-5, AbsTol=1e-8)
    """
    return _setopts(_ODE, args, options)


def odeget(options, name, default=None):
    """Read a named option from the supported ODE options structure.

    Example: odeget(odeset(RelTol=1e-4), "RelTol")
    """
    return _getopt(_ODE, options, name, default)


def ddeset(*args, **options):
    """Create or merge supported constant-delay solver options and optional jump times.

    Example: ddeset(RelTol=1e-4, Jumps=[1, 2])
    """
    return _setopts(_DDE, args, options)


def ddeget(options, name, default=None):
    """Get a named delay differential equation solver option with an optional default.

    Example: ddeget(ddeset(MaxStep=0.05), "MaxStep")
    """
    return _getopt(_DDE, options, name, default)


def bvpset(*args, **options):
    """Set relative/absolute tolerances, maximum nodes, and optional Python Jacobians.

    Example: bvpset(RelTol=1e-5, NMax=300)
    """
    return _setopts(_BVP, args, options)


def bvpget(options, name, default=None):
    """Get an option value from a boundary-value solver configuration.

    Example: bvpget(bvpset(NMax=300), "NMax")
    """
    return _getopt(_BVP, options, name, default)


def _state(value, label, *, complex_ok=False):
    arr = _vector(value, label, complex_allowed=complex_ok)
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} must contain finite values")
    return arr


def _matching(value, sample, label):
    result = _state(value, label, complex_ok=np.iscomplexobj(sample))
    if sample.shape != result.shape:
        raise ValueError(f"{label} has the wrong state dimension")
    return result


def _times(span, message="Times", *, ascending=False):
    result = _state(span, message)
    differences = np.diff(result)
    if result.size < 2 or not (np.all(differences > 0) or (not ascending and np.all(differences < 0))):
        raise ValueError("Supply at least two strictly monotone times" + (" in increasing order" if ascending else ""))
    return result


def _tolerances(options, count):
    rtol = _real_scalar(options.get("RelTol") if options.get("RelTol") is not None else 1e-3, "RelTol")
    atol = np.asarray(options.get("AbsTol") if options.get("AbsTol") is not None else 1e-6, dtype=float).ravel()
    if not 0 < rtol < 1 or atol.size not in (1, count) or not np.all((atol > 0) & np.isfinite(atol)):
        raise ValueError("Tolerances must be positive and have one or one-per-state absolute value")
    return rtol, atol[0] if atol.size == 1 else atol


def _ivp_options(options, shape, span):
    rel, absolute = _tolerances(options, shape)
    max_step = options.get("MaxStep")
    first = options.get("InitialStep")
    if max_step is None:
        max_step = span / 10
    maximum = _real_scalar(max_step, "MaxStep")
    initial = None if first is None else _real_scalar(first, "InitialStep")
    if maximum <= 0 or (initial is not None and initial <= 0):
        raise ValueError("Step settings must be positive")
    return {"rtol": rel, "atol": absolute, "max_step": maximum,
            "first_step": None if initial is None else min(initial, span, maximum)}


def _ode_callback(function):
    if callable(function):
        return function
    if isinstance(function, str):
        actions = {
            "decay": lambda t, y, *p: -(p[0][0] if p else 1) * y,
            "growth": lambda t, y, *p: (p[0][0] if p else 1) * y,
            "zero": lambda t, y, *p: np.zeros_like(y),
            "constant": lambda t, y, *p: np.ones_like(y),
            "harmonic": lambda t, y, *p: np.array([y[1], -y[0]]),
            "second-derivative-zero": lambda t, y, *p: np.array([y[1], 0]),
        }
        if function in actions:
            return actions[function]
    if isinstance(function, dict) and function.keys() <= {"matrix", "offset"} and "matrix" in function:
        matrix = np.asarray(function["matrix"])
        offset = np.asarray(function.get("offset", 0)).ravel()
        if matrix.ndim != 2 or matrix.dtype.kind not in "iufc" or not np.isfinite(matrix).all():
            raise ValueError("A linear model requires a finite numeric coefficient matrix")
        return lambda time, y, *p: matrix @ y + offset
    raise ValueError("Supply a callable, a named model or linear coefficients")


def _solution(solver, x, y, derivative, **extra):
    return {"type": "differentialSolution", "solver": solver, "x": np.asarray(x).ravel(),
            "y": np.asarray(y), "yp": np.asarray(derivative), **extra}


def _solve_ivp(name, fun, tspan, y0, options, nargout):
    settings = odeset({} if options is None else options)
    times = _times(tspan)
    initial = _state(y0, "initial state", complex_ok=True)
    if nargout not in (1, 2):
        raise ValueError("Use one solution structure or two timestamp/state outputs")
    callback = _ode_callback(fun)
    def derivative(t, y):
        return _matching(callback(t, y), initial, "derivative")
    t0, tf = times[[0, -1]]
    config = _ivp_options(settings, len(initial), abs(tf-t0))
    if name == "ode23":
        result = integrate.solve_ivp(derivative, (t0, tf), initial, method="RK23",
                                     dense_output=True, **config)
        if not result.success:
            raise ValueError(result.message)
        x, y = result.t, result.y
        if nargout == 2 and times.size > 2:
            return times[:, None], result.sol(times).T
    else:
        # VODE's Adams predictor-corrector implementation is non-reentrant.
        span = abs(tf - t0)
        steps = max(10, int(np.ceil(span / config["max_step"])))
        x = times if nargout == 2 and times.size > 2 else np.linspace(t0, tf, steps + 1)
        if not _VODE.acquire(blocking=False):
            raise RuntimeError("Concurrent or nested VODE calls are not supported")
        try:
            ode = integrate.ode(derivative).set_integrator(
                "zvode" if np.iscomplexobj(initial) else "vode", method="adams", order=12,
                rtol=config["rtol"], atol=config["atol"], max_step=config["max_step"],
                first_step=config["first_step"] or 0, nsteps=10000,
            ).set_initial_value(initial, t0)
            samples = [initial]
            for time in x[1:]:
                samples.append(ode.integrate(time).copy())
                if not ode.successful():
                    raise ValueError("Adams integration did not meet the solver tolerances")
            y = np.column_stack(samples)
        finally:
            _VODE.release()
    if nargout == 2:
        return x[:, None], y.T
    yp = np.column_stack([derivative(t, value) for t, value in zip(x, y.T)])
    return _solution(name, x, y, yp)


def ode23(odefun, tspan, y0, options=None, *, nargout=2):
    """Solve nonstiff equations by the Bogacki–Shampine RK23 pair.

    With one output return a portable dense solution. With two return time and
    state rows. Accepts a callback, linear model, or named model such as decay.

    Example: ode23("decay", [0, 0.5, 1], 1)
    """
    return _solve_ivp("ode23", odefun, tspan, y0, options, nargout)


def ode113(odefun, tspan, y0, options=None, *, nargout=2):
    """Solve a nonstiff equation with VODE's variable-order Adams predictor–corrector.

    VODE uses orders through 12. Two tspan endpoints select a regular stored
    output grid and longer vectors select explicit output times.

    Example: ode113("decay", [0, 0.5, 1], 1)
    """
    return _solve_ivp("ode113", odefun, tspan, y0, options, nargout)


def _spline(sol, *, extrapolate=False):
    if not isinstance(sol, dict) or sol.get("type") != "differentialSolution":
        raise ValueError("Returned differential solution is required")
    x = _times(sol["x"])
    y, yp = np.asarray(sol["y"]), np.asarray(sol["yp"])
    if y.ndim != 2 or yp.shape != y.shape or y.shape[1] != len(x) or not np.isfinite(y).all() or not np.isfinite(yp).all():
        raise ValueError("Invalid solution samples or derivatives")
    if x[-1] < x[0]:
        x, y, yp = x[::-1], y[:, ::-1], yp[:, ::-1]
    return interpolate.CubicHermiteSpline(x, y, yp, axis=1, extrapolate=extrapolate)


def deval(sol, x, idx=None, *, nargout=1):
    """Evaluate a returned IVP, DDE or BVP solution and optionally its first derivative.

    Use a 1-based vector of component indices to select states.

    Example: deval(ode23("decay", [0, 1], 1, nargout=1), [0.2, 0.9], nargout=2)
    """
    if not isinstance(sol, dict) and isinstance(x, dict):
        sol, x = x, sol
    pp = _spline(sol)
    query = _entries(x, "evaluation time").astype(float)
    if not np.all(np.isfinite(query) & (query >= pp.x[0]) & (query <= pp.x[-1])):
        raise ValueError("Evaluate within the time interval of the solution")
    ids = slice(None) if idx is None else np.array([_integer(i, 1, "state index") - 1 for i in _entries(idx, "state indices")], dtype=int)
    if idx is not None and np.any(ids >= pp.c.shape[-1]):
        raise ValueError("State index exceeds the number of states")
    return _outputs(nargout, pp(query)[ids], pp(query, 1)[ids])


def decic(odefun, t0, y0, fixed_y0, yp0, fixed_yp0, options=None, *, nargout=2):
    """Find consistent starting states and slopes for a real implicit residual.

    Preserve fixed components and solve for the remaining ones. Use a Python
    residual of (t, y, yp) or the JSON name 'decay' for yp+y.

    Example: decic("decay", 0, [2.0], [True], [0.0], [False], nargout=3)
    """
    settings = odeset({} if options is None else options)
    y, yp = _state(y0, "state"), _state(yp0, "slope")
    t0 = _real_scalar(t0, "initial time")
    yf, ypf = (np.asarray(x).ravel() for x in (fixed_y0, fixed_yp0))
    if y.shape != yp.shape or any(a.shape != y.shape or not np.isin(a, [0, 1]).all() for a in (yf, ypf)):
        raise ValueError("Fixed-state and slope masks must match the real state vector")
    if odefun == "decay":
        fn = lambda time, a, b: a + b
    elif callable(odefun):
        fn = odefun
    elif isinstance(odefun, dict) and {"matrix", "derivativeMatrix"} <= odefun.keys():
        matrix, derivative = (np.asarray(odefun[key], dtype=float) for key in ("matrix", "derivativeMatrix"))
        offset = np.asarray(odefun.get("offset", 0))
        fn = lambda time, a, b: matrix @ a + derivative @ b + offset
    else:
        raise ValueError("Specify a callable, a linear implicit model or the decay residual")
    free_y, free_yp = ~yf.astype(bool), ~ypf.astype(bool)
    guess = np.r_[y[free_y], yp[free_yp]]
    split = np.count_nonzero(free_y)
    def full(values):
        first, second = y.copy(), yp.copy()
        first[free_y], second[free_yp] = values[:split], values[split:]
        return first, second
    def residual(values):
        return _matching(fn(t0, *full(values)), y, "residual")
    result = guess
    rel, absolute = _tolerances(settings, len(y))
    if guess.size:
        tolerance = max(5 * np.finfo(float).eps, rel**2)
        result = optimize.least_squares(residual, guess, ftol=tolerance, gtol=tolerance, xtol=tolerance).x
    error = float(np.linalg.norm(residual(result)))
    first, second = full(result)
    return _outputs(nargout, first.reshape(np.shape(y0)), second.reshape(np.shape(yp0)), error)


def _guess(x, y, p):
    return {"type": "bvpInitialGuess", "x": np.asarray(x), "y": np.asarray(y), "parameters": np.asarray(p)}


def bvpinit(x, yinit, parameters=None):
    """Prepare a BVP guess from a strictly increasing mesh and state vector or callback.

    A previous solution can be extrapolated over a larger two-endpoint interval.

    Example: bvpinit([0, 0.5, 1], [0, 1])
    """
    if isinstance(x, dict):
        pp = _spline(x, extrapolate=True)
        times = _times(yinit, ascending=True)
        if times.size != 2 or times[0] > pp.x[0] or times[-1] < pp.x[-1]:
            raise ValueError("A new interval must contain the previous solution interval")
        mesh = np.unique(np.r_[times, pp.x])
        p = x.get("parameters", []) if parameters is None else parameters
        return _guess(mesh, pp(mesh), p)
    mesh = _times(x, ascending=True)
    if callable(yinit):
        values = np.column_stack([_state(yinit(point), "state guess", complex_ok=True) for point in mesh])
    else:
        values = np.repeat(_state(yinit, "state guess", complex_ok=True)[:, None], len(mesh), axis=1)
    p = [] if parameters is None else _state(parameters, "parameter guess")
    return _guess(mesh, values, p)


def bvpxtend(sol, xnew, ynew="solution", pnew=None):
    """Extend a BVP solution mesh with a constant, linear, solution, or explicit state guess.

    Example: bvpxtend(bvp4c("second-derivative-zero", {"left": [0], "right": [1]}, bvpinit([0, 0.5, 1], [0, 1])), 2, "linear")
    """
    pp = _spline(sol, extrapolate=True)
    p = sol.get("parameters", []) if pnew is None else pnew
    if not np.asarray(xnew).size:
        return _guess(pp.x, pp(pp.x), p)
    extension = _real_scalar(xnew, "extension time")
    if pp.x[0] <= extension <= pp.x[-1]:
        raise ValueError("Extension must lie outside the current interval")
    endpoint = pp.x[0] if extension < pp.x[0] else pp.x[-1]
    if isinstance(ynew, str):
        if ynew == "solution":
            value = pp(extension)
        elif ynew == "constant":
            value = pp(endpoint)
        elif ynew == "linear":
            value = pp(endpoint) + (extension - endpoint) * pp(endpoint, 1)
        else:
            raise ValueError("Choose solution, constant, linear or a state vector")
    else:
        value = _matching(ynew, pp(endpoint), "extension state")
    mesh = np.r_[pp.x, extension]
    values = np.column_stack((pp(pp.x), value))
    order = np.argsort(mesh)
    return _guess(mesh[order], values[:, order], p)


def _boundary(function):
    if callable(function):
        return function
    if not isinstance(function, dict) or not {"left", "right"} <= function.keys():
        raise ValueError("Supply a boundary callback or left and right values")
    targets = tuple(np.asarray(function[key]).ravel() for key in ("left", "right"))
    indices = []
    for side, target in zip(("left", "right"), targets):
        supplied = function.get(f"{side}Index", np.arange(1, target.size + 1))
        ix = np.array([_integer(k, 1, "boundary index") - 1 for k in _entries(supplied, "boundary indices")], dtype=int)
        if ix.size != target.size:
            raise ValueError("Boundary indices must match targets")
        indices.append(ix)
    return lambda ya, yb, *p: np.r_[ya[indices[0]] - targets[0], yb[indices[1]] - targets[1]]


def bvp4c(odefun, bcfun, solinit, options=None):
    """Solve a boundary value problem with fourth-order collocation.

    Use a callback and boundary function or a documented named model and
    left/right boundary data. A bvpinit structure supplies mesh and guesses.

    Example: bvp4c("second-derivative-zero", {"left": [0], "right": [1]}, bvpinit([0, 0.5, 1], [0, 1]))
    """
    if not isinstance(solinit, dict) or solinit.get("type") != "bvpInitialGuess":
        raise ValueError("Supply a mesh and state guess from bvpinit")
    config = bvpset({} if options is None else options)
    mesh = _times(solinit["x"], ascending=True)
    y = np.asarray(solinit["y"])
    if y.ndim != 2 or y.shape[1] != mesh.size or not np.isfinite(y).all():
        raise ValueError("State guesses must match the mesh")
    p = np.asarray(solinit.get("parameters", []), dtype=float).ravel()
    rel, absolute = _tolerances(config, 1)
    rate, condition = _ode_callback(odefun), _boundary(bcfun)
    max_nodes = config.get("NMax")
    maximum = 1000 if max_nodes is None else _integer(max_nodes, len(mesh), "NMax")
    def vectorized(times, state, *par):
        return np.column_stack([_matching(rate(t, v, *par), v, "ODE rate")
                                for t, v in zip(times, state.T)])
    f_jac, bc_jac = config.get("FJacobian"), config.get("BCJacobian")
    if any(j is not None and not callable(j) for j in (f_jac, bc_jac)):
        raise ValueError("Jacobian options must be Python callbacks")
    result = integrate.solve_bvp(vectorized, condition, mesh, y, p=p if p.size else None,
                                 tol=rel, bc_tol=absolute, max_nodes=maximum,
                                 fun_jac=f_jac, bc_jac=bc_jac)
    if not result.success:
        raise ValueError(f"Collocation did not converge: {result.message}")
    par = [] if result.p is None else result.p
    return _solution("bvp4c", result.x, result.y, result.yp, parameters=par)


def dde23(ddefun, delays, history, tspan, options=None):
    """Integrate a positive constant-delay system by the RK23 method of steps.

    Supply constant/callable history, a callback f(t,y,Z), or a named model
    'delay' or 'negative-delay' using the first delayed state column.

    Example: dde23("negative-delay", 0.5, 1, [0, 1.25])
    """
    config = ddeset({} if options is None else options)
    times = _times(tspan, ascending=True)
    tau = _state(delays, "delays")
    if times.size != 2 or np.any(tau <= 0):
        raise ValueError("Choose two increasing times and positive delays")
    t0, tf = times
    initial = _state(history(t0) if callable(history) else history, "history", complex_ok=True)
    hist = history if callable(history) else lambda t: initial
    if callable(ddefun):
        callback = ddefun
    elif ddefun == "delay":
        callback = lambda t, y, z: z[:, 0]
    elif ddefun == "negative-delay":
        callback = lambda t, y, z: -z[:, 0]
    else:
        raise ValueError("DDE callback or a supported named model is required")
    jumps = np.asarray([] if config.get("Jumps") is None else _entries(config["Jumps"], "jumps"), dtype=float)
    if not np.isfinite(jumps).all():
        raise ValueError("Jump points must be finite")
    size = float(tau.min())
    # Split at possible future discontinuities driven by the initial time and
    # any supplied history jumps, keeping every step no longer than min(delay).
    stops = np.unique(np.r_[np.arange(t0 + size, tf, size), jumps[(jumps > t0) & (jumps < tf)],
                            [j + delay for j in np.r_[t0, jumps] for delay in tau if t0 < j + delay < tf],
                            tf])
    right_ends, interpolants = [], []
    def get(t):
        if t <= t0:
            return _matching(hist(t), initial, "history")
        k = min(bisect_left(right_ends, t), len(right_ends) - 1)
        if k < 0:
            # A step endpoint equals the first lag to within floating-point roundoff.
            return initial
        return interpolants[k](min(t, right_ends[k]))
    def derivative(t, y):
        delayed = np.column_stack([get(t - lag) for lag in tau])
        return _matching(callback(t, y, delayed), initial, "DDE rate")
    x, y = [t0], [initial]
    for end in stops:
        start = x[-1]
        if end <= start:
            continue
        block = _ivp_options(config, len(initial), end - start)
        result = integrate.solve_ivp(derivative, (start, end), y[-1], method="RK23", dense_output=True, **block)
        if not result.success:
            raise ValueError(f"Delay integration failed: {result.message}")
        right_ends.append(end)
        interpolants.append(result.sol)
        x.extend(result.t[1:])
        y.extend(result.y.T[1:])
    slopes = np.column_stack([derivative(t, state) for t, state in zip(x, y)])
    return _solution("dde23", x, np.column_stack(y), slopes)
