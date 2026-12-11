"""Initial-value solvers for systems of ordinary differential equations."""

import numpy as np


def _vector(value, name, *, complex_allowed=False):
    values = np.asarray(value)
    kinds = "iufc" if complex_allowed else "iuf"
    if (values.dtype.kind not in kinds or values.size == 0 or values.ndim > 2
            or (values.ndim == 2 and 1 not in values.shape)):
        kind = "numeric" if complex_allowed else "real"
        raise ValueError(f"{name} must be a nonempty {kind} scalar or vector")
    dtype = complex if np.iscomplexobj(values) else float
    return values.astype(dtype, copy=False).reshape(-1)


def _positive_scalar(value, name):
    values = np.asarray(value)
    if values.ndim != 0 or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite positive scalar")
    scalar = float(values)
    if not np.isfinite(scalar) or scalar <= 0:
        raise ValueError(f"{name} must be a finite positive scalar")
    return scalar


def _solve_ode(method, odefun, tspan, y0, rtol, atol, max_step):
    from scipy.integrate import solve_ivp

    if not callable(odefun):
        raise TypeError("odefun must be callable")
    times = _vector(tspan, "tspan")
    if times.size < 2 or not np.all(np.isfinite(times)):
        raise ValueError("tspan must contain at least two finite times")
    if not (np.all(times[1:] > times[:-1]) or np.all(times[1:] < times[:-1])):
        raise ValueError("tspan must be strictly increasing or strictly decreasing")
    start, stop = float(times[0]), float(times[-1])
    if not np.isfinite(stop - start):
        raise ValueError("The integration interval must have finite length")

    initial = _vector(y0, "y0", complex_allowed=True)
    if not np.all(np.isfinite(initial)):
        raise ValueError("y0 must be finite")
    absolute = _vector(atol, "atol")
    if absolute.size not in (1, initial.size) or not np.all(np.isfinite(absolute) & (absolute > 0)):
        raise ValueError("atol must be positive and finite, with one value or one per state")
    relative = _positive_scalar(rtol, "rtol")
    step = abs(stop - start) / 10 if max_step is None else _positive_scalar(max_step, "max_step")

    def derivative(t, y):
        rate = _vector(odefun(t, y), "odefun result", complex_allowed=np.iscomplexobj(initial))
        if rate.shape != initial.shape or not np.all(np.isfinite(rate)):
            raise ValueError("odefun must return one finite derivative per state")
        return rate

    result = solve_ivp(
        derivative, (start, stop), initial, method=method,
        t_eval=times if times.size > 2 else None, rtol=relative,
        atol=absolute[0] if absolute.size == 1 else absolute, max_step=step,
    )
    if not result.success:
        raise RuntimeError(f"ODE integration failed: {result.message}")
    return result.t.reshape(-1, 1), result.y.T


def ode45(odefun, tspan, y0, *, rtol=1e-3, atol=1e-6, max_step=None):
    """Solve a nonstiff ODE with Dormand–Prince RK45. Return column times and one solution row per time.

    The callback receives time and a 1-D state. Two times select adaptive output.
    Longer time vectors specify evaluation times. Use complex y0 for complex states.
    The default maximum step is one tenth of the interval.

    Example: t, y = ode45(lambda t, y: -y, [0, 1, 2], 1)
    """
    return _solve_ode("RK45", odefun, tspan, y0, rtol, atol, max_step)


def ode15s(odefun, tspan, y0, *, rtol=1e-3, atol=1e-6, max_step=None):
    """Solve a stiff ODE with variable-order BDF/NDF. Return column times and one solution row per time.

    Time vectors, callbacks and tolerances work as in ode45. Supports explicit
    right-hand sides y' = f(t, y). Differential-algebraic equations require a different solver.

    Example: t, y = ode15s(lambda t, y: -1000 * y, [0, 0.01, 1], 1)
    """
    return _solve_ode("BDF", odefun, tspan, y0, rtol, atol, max_step)
