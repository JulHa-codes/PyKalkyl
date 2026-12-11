"""Shared numerical helpers for the M28 control commands."""

import numpy as np

from .control import TransferFunction
from .linear_systems import StateSpace, _state, freqresp, ss
from .system_design import tfdata


def _siso_coefficients(model):
    state = _state(model)
    if state.D.shape != (1, 1):
        raise ValueError("Supply a single-input, single-output model")
    b, a = (np.asarray(v).ravel() for v in tfdata(model, "v"))
    if np.iscomplexobj(b) or np.iscomplexobj(a):
        raise ValueError("Complex coefficients are not supported")
    return np.trim_zeros(b.astype(float), "f") if b.any() else np.zeros(1), a.astype(float), \
        (model.Ts if isinstance(model, StateSpace) else 0.0)


class _Gain:
    def __init__(self, b, a, dt):
        self.b, self.a, self.dt = b, a, dt

    def values(self, w):
        w = np.asarray(w, dtype=float)
        point = np.exp(1j * w * self.dt) if self.dt else 1j * w
        with np.errstate(all="ignore"):
            return np.polyval(self.b, point) / np.polyval(self.a, point)

    def value(self, w):
        return complex(self.values(np.asarray([w]))[0])


def _is_stable_loop(b, a, dt):
    size = max(len(a), len(b))
    char = np.pad(a, (size - len(a), 0)) + np.pad(b, (size - len(b), 0))
    char = np.trim_zeros(char, "f")
    roots = np.roots(char) if char.size > 1 else np.empty(0)
    return bool(np.all(np.abs(roots) < 1) if dt else np.all(roots.real < 0))


def _flip(c):
    powers = np.arange(len(c) - 1, -1, -1)
    return c * (-1.0) ** powers


def _clean(poly):
    poly = np.asarray(poly, dtype=float)
    scale = np.max(np.abs(poly)) if poly.size else 0
    if scale == 0:
        return np.zeros(1)
    poly = np.where(np.abs(poly) < 1e-13 * scale, 0.0, poly)
    return np.trim_zeros(poly, "f")


def _crossings(b, a, dt, kind, level=1.0):
    """Frequencies where |L| = level ('gain') or Im L = 0 ('phase')."""
    if dt:
        m, n = len(b) - 1, len(a) - 1
        big = max(m, n)

        def pad(poly, low, high):
            return np.r_[np.zeros(high), poly, np.zeros(low)]

        bb, aa = b[::-1], a[::-1]
        if kind == "gain":
            poly = pad(np.convolve(b, bb), big - m, big - m) - level ** 2 * pad(
                np.convolve(a, aa), big - n, big - n)
        else:
            poly = pad(np.convolve(b, aa), big - n, big - m) - pad(np.convolve(bb, a), big - m, big - n)
    else:
        if kind == "gain":
            poly = np.polysub(np.convolve(b, _flip(b)), level ** 2 * np.convolve(a, _flip(a)))
        else:
            poly = np.polysub(np.convolve(b, _flip(a)), np.convolve(_flip(b), a))
    poly = _clean(poly)
    if poly.size < 2:
        return []
    roots = np.roots(poly)
    found = []
    for r in roots:
        if dt:
            if abs(abs(r) - 1) > 1e-6:
                continue
            w = np.angle(r) / dt
            if w <= 1e-12 or w > np.pi / dt * (1 + 1e-9):
                continue
        else:
            if abs(r.real) > 1e-6 * (1 + abs(r)) or r.imag <= 1e-12 * (1 + abs(r)):
                continue
            w = r.imag
        if not any(abs(w - x) <= 1e-7 * max(w, 1e-12) for x in found):
            found.append(float(w))
    return sorted(found)


def _extremum(f, grid, sign=1):
    """Return (extremum, argument) of f over a grid with local refinement; sign=-1 finds a minimum."""
    from scipy.optimize import minimize_scalar

    grid = np.unique(np.asarray(grid, dtype=float))
    values = np.asarray(f(grid), dtype=float)
    values = np.where(np.isnan(values), -np.inf * sign if sign > 0 else np.inf, values)
    signed = sign * values
    if np.isposinf(signed).any():
        return sign * np.inf, float(grid[np.argmax(signed)])
    order = np.argsort(-signed)
    n = len(grid)
    candidates = [i for i in order[:50] if (i == 0 or signed[i] >= signed[i - 1])
                  and (i == n - 1 or signed[i] >= signed[i + 1])][:6] or [int(order[0])]
    best_value, best_arg = signed[candidates[0]], grid[candidates[0]]
    for i in candidates:
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n - 1)]
        if hi > lo:
            result = minimize_scalar(lambda w: -sign * float(f(np.asarray([w]))[0]), bounds=(lo, hi),
                                     method="bounded", options={"xatol": 1e-13 * max(hi, 1e-300)})
            if -result.fun > best_value:
                best_value, best_arg = -result.fun, float(result.x)
    return float(sign * best_value), float(best_arg)


def _scales(models):
    values = []
    for model in models:
        state = _state(model)
        poles = np.linalg.eigvals(state.A) if state.A.size else np.empty(0)
        values.append(poles)
        if isinstance(model, TransferFunction):
            values.append(np.roots(model.numerator) if len(model.numerator) > 1 else np.empty(0))
    return np.concatenate(values) if values else np.empty(0)


def _mimo_grid(*models):
    states = [_state(m) for m in models]
    dt = states[0].Ts
    points = _scales(states)
    if dt:
        upper = np.pi / dt
        angles = np.abs(np.angle(points[np.abs(points) > 0])) / dt
        return np.unique(np.r_[np.linspace(0, upper, 4000), angles[angles <= upper]])
    magnitude = np.abs(points[np.abs(points) > 0]) if points.size else np.empty(0)
    low = magnitude.min() * 1e-3 if magnitude.size else 1e-3
    high = magnitude.max() * 1e3 if magnitude.size else 1e3
    extra = np.r_[magnitude, np.abs(points.imag)] if points.size else np.empty(0)
    return np.unique(np.r_[0.0, np.geomspace(max(low, 1e-12), high, 3000), extra[extra > 0]])


def _hinf(model):
    poles = np.linalg.eigvals(model.A) if model.A.size else np.empty(0)
    if poles.size:
        if model.Ts and np.any(np.abs(poles) >= 1 - 1e-12):
            return np.inf, float(np.abs(np.angle(poles[np.argmax(np.abs(poles))])) / model.Ts)
        if not model.Ts and np.any(poles.real >= -1e-12 * np.maximum(1, np.abs(poles))):
            idx = np.argmax(poles.real)
            return np.inf, float(abs(poles[idx].imag))

    def evaluate(w):
        response = np.moveaxis(freqresp(model, w)[0], -1, 0)
        return np.linalg.svd(response, compute_uv=False)[:, 0]

    peak, freq = _extremum(evaluate, _mimo_grid(model), 1)
    if not model.Ts:
        edge = np.linalg.svd(model.D, compute_uv=False)[0]
        if edge > peak:
            return float(edge), np.inf
    return peak, freq


def _split_model(model, keep, feedthrough_first):
    from scipy.linalg import schur, solve_sylvester

    n = model.A.shape[0]
    p, m = model.D.shape
    zero = np.zeros((p, m))
    if n == 0:
        empty = ss([], [], [], model.D, model.Ts)
        other = ss([], [], [], zero, model.Ts)
        return (empty, other) if feedthrough_first else (other, empty)
    t, z, k = schur(model.A, output="real", sort=keep)
    b, c = z.T @ model.B, model.C @ z
    if 0 < k < n:
        x = solve_sylvester(t[:k, :k], -t[k:, k:], -t[:k, k:])
    else:
        x = np.zeros((k, n - k))
    parts = []
    if k:
        parts.append((t[:k, :k], b[:k] - x @ b[k:], c[:, :k]))
    if n - k:
        parts.append((t[k:, k:], b[k:], c[:, k:] + (c[:, :k] @ x if k else 0)))
    first = parts[0] if k else None
    second = parts[-1] if n - k else None
    d_first, d_second = (model.D, zero) if feedthrough_first else (zero, model.D)

    def build(part, d):
        if part is None:
            return ss([], [], [], d, model.Ts)
        return ss(*part, d, model.Ts)

    return build(first, d_first), build(second, d_second)
