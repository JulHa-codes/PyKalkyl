"""State-space realization transformations, test plants and input signals."""

import numpy as np

from .catalog import _integer
from .control import _vector
from .control_design_extensions import _indices, xelim
from .control_models import balreal, minreal
from .linear_systems import _state, isstable, ss
from .optimization import _finite_scalar, _positive_scalar


def augstate(sys):
    """Append the states to the output vector of a dense state-space model.

    Example: expanded = augstate(ss(-1, 1, 2, 0))
    """
    model = _state(sys)
    n, m = model.B.shape
    return ss(model.A, model.B, np.vstack((model.C, np.eye(n))),
              np.vstack((model.D, np.zeros((n, m)))), model.Ts)


def xperm(sys, P):
    """Reorder state coordinates using a complete 1-based permutation.

    Example: reordered = xperm(ss([[-1, 0], [0, -2]], [1, 2], [3, 4], 0), [2, 1])
    """
    model = _state(sys)
    order = _indices(P, len(model.A), "Permutation", False)
    if len(order) != len(model.A):
        raise ValueError("Supply all state indices in the new order")
    return ss(model.A[np.ix_(order, order)], model.B[order], model.C[:, order], model.D, model.Ts)


def _connected(pattern, frontier):
    reached = frontier.copy()
    while frontier.any():
        frontier = pattern[:, frontier].any(axis=1) & ~reached
        reached |= frontier
    return reached


def sminreal(sys):
    """Remove states structurally disconnected from all input-output paths.

    Exact nonzero entries of A, B and C define structural reachability.
    Transfer functions are converted to explicit state-space.

    Example: minimal = sminreal(ss([[-1, 0], [0, -2]], [1, 0], [1, 1], 0))
    """
    model = _state(sys)
    transition = model.A != 0
    reachable = _connected(transition, np.any(model.B != 0, axis=1))
    observed = _connected(transition.T, np.any(model.C != 0, axis=0))
    return xelim(model, ~(reachable & observed), "Truncate")


def modred(sys, elim, method="MatchDC"):
    """Apply legacy state elimination with MatchDC or Truncate.

    Supply 1-based state indices or a logical mask.

    Example: reduced = modred(ss([[-1, 0], [0, -10]], [1, 1], [1, 1], 0), [2])
    """
    methods = {"matchdc": "MatchDC", "truncate": "Truncate"}
    if not isinstance(method, str) or method.lower() not in methods:
        raise ValueError("Use 'MatchDC' or 'Truncate'")
    return xelim(sys, elim, methods[method.lower()])


def balred(sys, order, method="MatchDC", *, return_info=False):
    """Reduce a stable dense model by balanced truncation or DC matching.

    Accept a scalar order or a vector of orders. Optional diagnostics contain
    the Hankel singular values and a per-order tail sum error bound.

    Example: reduced, info = balred(ss([[-1, 0], [0, -10]], [1, 1], [1, 1], 0), 1, return_info=True)
    """
    original = _state(sys)
    if not isstable(original):
        raise ValueError("This balanced reduction supports stable models")
    requests = _vector(order, "Requested model order", kinds="iuf")
    orders = [_integer(n, 0, "Requested model order") for n in requests]
    if any(n > len(original.A) for n in orders):
        raise ValueError("Reduced orders cannot exceed the plant's order")
    balanced, hsv = balreal(minreal(original))
    hsv = hsv.ravel()
    tail = [float(2 * hsv[n:].sum()) for n in orders]
    results = [modred(balanced, np.arange(n + 1, len(balanced.A) + 1), method) for n in orders]
    model = results[0] if len(results) == 1 else results
    diagnostics = {"HSV": hsv[:, None], "ErrorBound": tail[0] if len(tail) == 1 else np.array(tail)}
    return (model, diagnostics) if return_info else model


def _random_model(n, p, m, sample_time, seed):
    n = _integer(n, 0, "Number of states")
    p = _integer(p, 1, "Number of outputs")
    m = _integer(m, 1, "Number of inputs")
    random = np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))
    if sample_time:
        poles = random.uniform(-0.95, 0.95, n)
    else:
        poles = -random.lognormal(0, 1, n)
    q, _ = np.linalg.qr(random.standard_normal((n, n)))
    a = (q * poles) @ q.T
    return ss(a, random.standard_normal((n, m)), random.standard_normal((p, n)),
              random.standard_normal((p, m)), sample_time)


def rss(n, p=1, m=1, *, seed=None):
    """Generate one stable continuous-time dense test model with optional seed.

    Example: plant = rss(3, 2, 1, seed=42)
    """
    return _random_model(n, p, m, 0., seed)


def drss(n, p=1, m=1, *, seed=None, Ts=1):
    """Generate one stable discrete-time dense test model with optional seed.

    Example: plant = drss(3, 2, 1, seed=42)
    """
    return _random_model(n, p, m, _positive_scalar(Ts, "Sample time"), seed)


def gensig(type, tau, Tf=None, Ts=None):
    """Generate (signal, time) columns for a sine, square wave or unit pulse train.

    Defaults are five periods and a sample time of period/64. Square-wave
    levels are zero and one. Pulses are sampled at each period's first grid point.

    Example: u, t = gensig('sine', 2, 4, 0.1)
    """
    period = _positive_scalar(tau, "Period")
    stop = 5 * period if Tf is None else _finite_scalar(Tf, "Duration")
    step = period / 64 if Ts is None else _positive_scalar(Ts, "Sample time")
    ratio = stop / step
    if not np.isfinite(ratio) or ratio < 0:
        raise ValueError("Duration must specify a finite, nonnegative sample count")
    samples = step * np.arange(int(np.nextafter(ratio, np.inf)) + 1)
    periods = samples / period
    adjusted = np.nextafter(periods, np.inf)
    if type == "sine":
        values = np.sin(2 * np.pi * periods)
    elif type == "square":
        values = (adjusted % 1 >= 0.5).astype(float)
    elif type == "pulse":
        values = (np.diff(np.floor(adjusted), prepend=-1) > 0).astype(float)
    else:
        raise ValueError("Signal type must be 'sine', 'square' or 'pulse'")
    return values[:, None], samples[:, None]
