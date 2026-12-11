"""Analysis, reduction and observer design for dense linear systems."""

import numpy as np

from .catalog import _integer
from .control import TransferFunction, _vector, zero
from .control_equations import dlyap, lyap
from .control_models import d2c, gram
from .linear_systems import _matrix, _state, c2d, isstable, ss
from .optimization import _finite_scalar


def d2d(sys, Ts, method="zoh"):
    """Resample a discrete PyKalkyl model with a zero-order hold or bilinear transform.

    Example: slow = d2d(c2d(tf(1, [1, 1]), 0.1), 0.2)
    """
    model = _state(sys)
    dt = _finite_scalar(Ts, "Ts")
    if not model.Ts or dt <= 0 or method not in ("zoh", "tustin"):
        raise ValueError("Supply a discrete model, positive Ts and method 'zoh' or 'tustin'")
    if dt == model.Ts:
        return model
    if method == "zoh" and (ratio := dt / model.Ts).is_integer() and ratio <= 2**53:
        n, m = model.B.shape
        block = np.block([[model.A, model.B], [np.zeros((m, n)), np.eye(m)]])
        sampled = np.linalg.matrix_power(block, int(ratio))
        return ss(sampled[:n, :n], sampled[:n, n:], model.C, model.D, dt)
    return c2d(d2c(model, method), dt, method)


def hsvd(sys):
    """Return the Hankel singular values of a stable explicit system as a column.

    Example: spectrum = hsvd(ss(-2, 3, 4, 0))
    """
    model = _state(sys)
    reach = gram(model, "c")
    observe = gram(model, "o")
    eigenvalues, vectors = np.linalg.eigh(reach)
    root = vectors * np.sqrt(np.maximum(eigenvalues, 0))
    spectrum = np.linalg.eigvalsh(root.conj().T @ observe @ root)
    return np.sqrt(np.maximum(spectrum[::-1], 0)).reshape(-1, 1)


def covar(sys, W, *, return_state=False):
    """Compute stationary output and optionally state covariance under white noise.

    W is a positive semidefinite input covariance. A scalar scales identity.
    Continuous direct feedthrough with nonzero noise power yields infinite
    output covariance. Unstable systems yield infinite covariances.

    Example: P, Q = covar(ss(-2, 3, 4, 0), 1, return_state=True)
    """
    model = _state(sys)
    w = _matrix(W, "Input noise covariance")
    m = model.B.shape[1]
    if w.size == 1:
        w = w.item() * np.eye(m)
    if (w.shape != (m, m) or not np.allclose(w, w.conj().T, rtol=1e-12, atol=0)
            or np.linalg.eigvalsh(w).min() < -1e-12 * np.max(np.abs(w))):
        raise ValueError("W must be a positive semidefinite input-by-input covariance")
    a, b, c, d = model.A, model.B, model.C, model.D
    has_state = a.size > 0
    if isstable(model):
        solve = dlyap if model.Ts else lyap
        q = solve(a, b @ w @ b.conj().T) if has_state else a.copy()
        q = (q + q.conj().T) / 2
        power = d @ w @ d.conj().T
        p = c @ q @ c.conj().T + power
        if not model.Ts and np.any(power):
            p = np.full(p.shape, np.inf)
    else:
        p = np.full((d.shape[0], d.shape[0]), np.inf)
        q = np.full(a.shape, np.inf)
    return (p, q) if return_state else p


def _sorted_poles(p, key, return_indices):
    original = np.asarray(p)
    poles = _vector(p, "Poles", allow_empty=True)
    if not np.all(np.isfinite(poles)):
        raise ValueError("Poles must be finite")
    indices = np.argsort(-key(poles.astype(np.result_type(poles, float))), kind="stable")
    shape = original.shape if original.ndim else (1,)
    values = poles[indices].reshape(shape)
    return (values, (indices + 1).reshape(shape)) if return_indices else values


def esort(p, *, return_indices=False):
    """Sort continuous poles by descending real part. Optional indices start at 1.

    Example: poles = esort([-3, -1, -2])
    """
    return _sorted_poles(p, np.real, return_indices)


def dsort(p, *, return_indices=False):
    """Sort discrete poles by descending magnitude. Optional indices start at 1.

    Example: poles, indices = dsort([0.1, -0.8, 0.25], return_indices=True)
    """
    return _sorted_poles(p, np.abs, return_indices)


def _indices(values, size, label, default):
    if values is None:
        return np.arange(size) if default else np.empty(0, dtype=int)
    v = _vector(values, label, kinds="biuf", allow_empty=True)
    if v.dtype.kind == "b":
        if len(v) != size:
            raise ValueError(f"{label} mask must match the corresponding dimension")
        return np.flatnonzero(v)
    indices = [_integer(i, 1, label) - 1 for i in v]
    if len(set(indices)) != len(indices) or any(i >= size for i in indices):
        raise ValueError(f"{label} indices must be distinct and within 1..{size}")
    return np.array(indices, dtype=int)


def estim(sys, L, sensors=None, known=None):
    """Form a continuous or prediction-form discrete state/output estimator.

    Optional 1-based sensor and known-input indices select channels. Estimator
    inputs are ordered as known inputs, then measurements. Outputs are the
    estimated sensor outputs followed by the estimated states.

    Example: observer = estim(ss(-2, 1, 3, 0), 0.25)
    """
    model = _state(sys)
    a, b, c, d = model.A, model.B, model.C, model.D
    y = _indices(sensors, d.shape[0], "Sensors", True)
    u = _indices(known, d.shape[1], "Known inputs", False)
    l = _matrix(L, "Estimator gain", column=len(y) == 1)
    n = len(a)
    if not n or not len(y) or l.shape != (n, len(y)):
        raise ValueError("Estimator gain must have one row per state and one column per sensor")
    cy, dyu = c[y], d[np.ix_(y, u)]
    return ss(a - l @ cy, np.hstack((b[:, u] - l @ dyu, l)),
              np.vstack((cy, np.eye(n))),
              np.block([[dyu, np.zeros((len(y), len(y)))],
                        [np.zeros((n, len(u) + len(y)))]]), model.Ts)


def reg(sys, K, L, sensors=None, known=None, controls=None):
    """Connect an estimator and a negative state-feedback gain in a regulator.

    Optional channel selections use 1-based indices. The regulator accepts
    known disturbances followed by sensor readings, and outputs the controls.

    Example: controller = reg(ss(-2, 1, 1, 0), 2, 3)
    """
    model = _state(sys)
    y = _indices(sensors, model.D.shape[0], "Sensors", True)
    ud = _indices(known, model.D.shape[1], "Known inputs", False)
    u = (np.setdiff1d(np.arange(model.D.shape[1]), ud) if controls is None
         else _indices(controls, model.D.shape[1], "Controls", True))
    k = _matrix(K, "Feedback gain", column=len(model.A) == 1)
    if not len(u) or k.shape != (len(u), len(model.A)) or np.intersect1d(u, ud).size:
        raise ValueError("K must match the control and state dimensions and controls must be distinct from known inputs")
    estimate = estim(model, L, y + 1, ud + 1)
    l = estimate.B[:, len(ud):]
    effective_input = model.B[:, u] - l @ model.D[np.ix_(y, u)]
    return ss(estimate.A - effective_input @ k, estimate.B, -k,
              np.zeros((len(u), estimate.B.shape[1])), model.Ts)


def xelim(sys, elim, method="MatchDC"):
    """Eliminate 1-based states by matching DC gain or by truncating them.

    Example: reduced = xelim(ss([[-2, 0], [0, -10]], [1, 1], [1, 2], 0), [2])
    """
    model = _state(sys)
    if method not in ("MatchDC", "Truncate"):
        raise ValueError("Use 'MatchDC' or 'Truncate'")
    removed = _indices(elim, len(model.A), "Eliminated states", False)
    if not removed.size:
        return model
    retained = np.setdiff1d(np.arange(len(model.A)), removed)
    a, b, c, d = model.A, model.B, model.C, model.D
    ar, br, cr, dr = a[np.ix_(retained, retained)], b[retained], c[:, retained], d
    if method == "MatchDC":
        block = a[np.ix_(removed, removed)]
        if model.Ts:
            block = block - np.eye(len(removed))
        eliminate = np.linalg.solve(block, np.hstack((a[np.ix_(removed, retained)], b[removed])))
        dy, du = np.split(eliminate, [len(retained)], axis=1)
        ax, cx = a[np.ix_(retained, removed)], c[:, removed]
        ar, br = ar - ax @ dy, br - ax @ du
        cr, dr = cr - cx @ dy, dr - cx @ du
    return ss(ar, br, cr, dr, model.Ts)


def tzero(A, B=None, C=None, D=None, E=None, *, return_rank=False):
    """Compute finite invariant zeros of a square full-normal-rank dense system.

    Accept a tf/ss model or explicit A, B, C, D and optional nonsingular E.
    The optional second result is the transfer function's normal rank.

    Example: zeros = tzero([[-1]], [[1]], [[-3]], [[1]])
    """
    from scipy.linalg import eigvals

    if B is C is D is E is None and isinstance(A, TransferFunction):
        if not np.any(A.numerator):
            result, rank = np.empty((0, 1)), 0
        else:
            result, rank = zero(A), 1
        return (result, rank) if return_rank else result
    if B is C is D is E is None:
        model = _state(A)
    elif B is None or C is None or D is None:
        raise ValueError("Supply a model or all four state-space matrices")
    else:
        model = ss(A, B, C, D)
    a, b, c, d = model.A, model.B, model.C, model.D
    n, m = b.shape
    e = np.eye(n) if E is None or np.size(E) == 0 else _matrix(E, "E")
    if d.shape[0] != m or e.shape != a.shape or (n and np.linalg.matrix_rank(e) < n):
        raise ValueError("Supply a square system and a nonsingular descriptor matrix E")
    if not n:
        rank = int(np.linalg.matrix_rank(d))
        result = np.empty((0, 1))
        return (result, rank) if return_rank else result
    system = np.block([[a, b], [-c, -d]])
    descriptor = np.zeros_like(system, dtype=np.result_type(e, system))
    descriptor[:n, :n] = e
    alpha, beta = eigvals(system, descriptor, homogeneous_eigvals=True)
    if np.any((alpha == 0) & (beta == 0)):
        raise ValueError("The system must have full normal rank")
    result = np.real_if_close(alpha[beta != 0] / beta[beta != 0]).reshape(-1, 1)
    return (result, m) if return_rank else result
