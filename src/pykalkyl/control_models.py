"""Coordinate changes, realizations and controller models."""

import numpy as np

from .constrained_optimization import _count, _outputs
from .control import TransferFunction, tf
from .control_equations import dlyap, lyap
from .linear_systems import StateSpace, _matrix, _state, isstable, ss
from .optimization import _finite_scalar, _positive_scalar
from .system_design import parallel, tf2ss, tf2zp, zp2tf


def _model(sys):
    if not isinstance(sys, (TransferFunction, StateSpace)):
        raise TypeError("Supply a model created by tf or ss")
    return sys


def isproper(sys):
    """Test whether a dense model has a finite instantaneous feedthrough.

    A SISO transfer function is proper when its numerator degree is at most
    its denominator degree.

    Example: isproper(tf([1, 0], [1, 2]))
    """
    model = _model(sys)
    return isinstance(model, StateSpace) or len(model.numerator) <= len(model.denominator)


def issiso(sys):
    """Test whether a dense model has one input and one output.

    Example: issiso(tf(2, [1, 3]))
    """
    model = _model(sys)
    return isinstance(model, TransferFunction) or model.D.shape == (1, 1)


def isct(sys):
    """Test whether the sample time of a dense model is zero.

    Example: isct(tf(1, [1, 1]))
    """
    model = _model(sys)
    return isinstance(model, TransferFunction) or model.Ts == 0


def isdt(sys):
    """Test whether a dense model has a positive discrete sample time.

    Example: isdt(c2d(tf(1, [1, 1]), 0.1))
    """
    return not isct(sys)


def isstatic(sys):
    """Test whether a model represents a constant gain without internal states.

    Example: isstatic(ss([[1, 0], [0, 2]]))
    """
    model = _model(sys)
    if isinstance(model, TransferFunction):
        return len(model.numerator) == len(model.denominator) == 1
    return model.A.shape == (0, 0)


def order(sys):
    """Return the state count, or the degree of a proper SISO denominator.

    An improper SISO transfer function uses the numerator degree plus one
    when an equivalent descriptor realization needs states for the polynomial.

    Example: order(tf(1, [1, 2, 1]))
    """
    model = _model(sys)
    if isinstance(model, StateSpace):
        return model.A.shape[0]
    if isproper(model):
        return len(model.denominator) - 1
    return len(model.numerator)


def ss2ss(sys, T):
    """Change the state coordinates to x_new = T @ x.

    Accepts an invertible square T, preserving input-output behavior and sample time.

    Example: transformed = ss2ss(ss(-2, 3, 4, 0), 5)
    """
    model = _state(sys)
    matrix = _matrix(T, "T")
    if matrix.shape != model.A.shape:
        raise ValueError("T must have the shape of A")
    if not matrix.size:
        return model
    a = np.linalg.solve(matrix.T, (matrix @ model.A).T).T
    c = np.linalg.solve(matrix.T, model.C.T).T
    return ss(a, matrix @ model.B, c, model.D, model.Ts)


def _staircase(a, b, c, tol):
    from scipy.linalg import null_space

    n = len(a)
    tolerance = float(10 * n * np.finfo(float).eps * np.linalg.norm(a, 1)) if tol is None else _finite_scalar(tol, "tol")
    if tolerance < 0:
        raise ValueError("tol must be nonnegative")
    increment = np.zeros(n, dtype=np.intp)
    subspace = np.empty((n, 0), dtype=np.result_type(a, b))
    residual = b
    blocks = []
    for k in range(n):
        for _ in range(2):
            residual = residual - subspace @ (subspace.conj().T @ residual)
        vectors, magnitudes, _ = np.linalg.svd(residual, full_matrices=False)
        rank = min(np.count_nonzero(magnitudes > tolerance), n - subspace.shape[1])
        if rank == 0:
            break
        block = vectors[:, :rank]
        blocks.append(block)
        subspace = np.hstack((subspace, block))
        increment[k] = rank
        if subspace.shape[1] == n:
            break
        residual = a @ block
    complement = null_space(subspace.conj().T)
    transform = np.hstack((complement, *reversed(blocks))).conj().T
    return transform @ a @ transform.conj().T, transform @ b, c @ transform.conj().T, transform, increment.reshape(1, -1)


def ctrbf(A, B, C, tol=None):
    """Compute a dense controllability staircase by orthogonal block projections.

    Returns (abar, bbar, cbar, T, k), placing uncontrollable states first.
    k contains the number of new controllable states found at each step.

    Example: Abar, Bbar, Cbar, T, k = ctrbf([[-1, 0], [0, -2]], [0, 1], [1, 1])
    """
    model = ss(A, B, C, np.zeros((_matrix(C, "C").shape[0], _matrix(B, "B", column=True).shape[1])))
    if not model.A.size:
        raise ValueError("Supply at least one state")
    return _staircase(model.A, model.B, model.C, tol)


def obsvf(A, B, C, tol=None):
    """Compute the dual observability staircase of a dense state-space system.

    Returns (abar, bbar, cbar, T, k), placing unobservable states first.

    Example: Abar, Bbar, Cbar, T, k = obsvf([[-1, 0], [0, -2]], [1, 1], [0, 1])
    """
    a, b, c = _matrix(A, "A"), _matrix(B, "B", column=True), _matrix(C, "C")
    aa, cc, bb, transform, ranks = ctrbf(a.conj().T, c.conj().T, b.conj().T, tol)
    return aa.conj().T, bb.conj().T, cc.conj().T, transform, ranks


def gram(sys, kind="c"):
    """Compute the infinite-horizon Gramian of a stable dense model.

    Use 'c' for controllability, 'o' for observability, or 'cf'/'of' for
    an upper Cholesky factor of a positive definite Gramian.

    Example: W = gram(ss(-2, 3, 4, 0), 'c')
    """
    from scipy.linalg import cholesky

    model = _state(sys)
    if kind not in ("c", "o", "cf", "of") or not isstable(model):
        raise ValueError("Supply a stable model and Gramian type 'c', 'o', 'cf' or 'of'")
    if not model.A.size:
        return model.A.copy()
    a = model.A if kind[0] == "c" else model.A.conj().T
    b = model.B if kind[0] == "c" else model.C.conj().T
    solve = dlyap if model.Ts else lyap
    w = solve(a, b @ b.conj().T)
    w = (w + w.conj().T) / 2
    if len(kind) == 1:
        return w
    eigenvalues = np.linalg.eigvalsh(w)
    if eigenvalues[0] <= np.finfo(float).eps * len(w) * max(0, eigenvalues[-1]):
        raise ValueError("The Gramian is singular or not positive definite")
    return cholesky(w)


def balreal(sys, *, nargout=2):
    """Balance a stable dense system with positive definite Gramians.

    Return the realization and Hankel singular values. nargout up to four
    includes the left and right coordinate transformation matrices.

    Example: balanced, spectrum = balreal(ss(-2, 3, 4, 0))
    """
    count = _count(nargout, 4)
    model = _state(sys)
    if model.A.size:
        rc = gram(model, "cf").conj().T
        ro_h = gram(model, "of")
        u, values, vh = np.linalg.svd(ro_h @ rc)
        scales = np.sqrt(values)
        right = (rc @ vh.conj().T) / scales
        left = (u.conj().T @ ro_h) / scales[:, None]
        balanced = ss(left @ model.A @ right, left @ model.B, model.C @ right, model.D, model.Ts)
    else:
        balanced, values, left, right = model, np.empty(0), model.A.copy(), model.A.copy()
    return _outputs(count, balanced, values.reshape(-1, 1), left, right)


def minreal(sys, tol=None):
    """Reduce a dense realization by removing unreachable and unobservable states.

    For SISO transfer functions, cancel nearest matching pole-zero pairs
    with relative tolerance sqrt(eps) by default. For state space, use two
    staircase decompositions and a rank tolerance.

    Example: reduced = minreal(tf([1, 1], [1, 3, 2]))
    """
    model = _model(sys)
    threshold = None if tol is None else _finite_scalar(tol, "tol")
    if threshold is not None and threshold < 0:
        raise ValueError("tol must be nonnegative")
    if isinstance(model, TransferFunction):
        if model.numerator == (0.0,):
            return tf(0)
        z, p, gain = tf2zp(model.numerator, model.denominator)
        remaining = list(p.ravel())
        zeros = []
        tolerance = np.sqrt(np.finfo(float).eps) if threshold is None else threshold
        for root in z.ravel():
            if remaining:
                distances = abs(np.asarray(remaining) - root)
                nearest = np.argmin(distances)
                if distances[nearest] <= tolerance * max(1, abs(root), abs(remaining[nearest])):
                    remaining.pop(nearest)
                    continue
            zeros.append(root)
        if len(remaining) == len(p):
            return model
        b, a = zp2tf(zeros, remaining, gain)
        return tf(np.real_if_close(b), np.real_if_close(a))
    if not model.A.size:
        return model
    a, b, c, _, k = ctrbf(model.A, model.B, model.C, threshold)
    n = int(k.sum())
    if n == 0:
        return ss([], [], [], model.D, model.Ts)
    a, b, c, _, k = obsvf(a[-n:, -n:], b[-n:], c[:, -n:], threshold)
    n = int(k.sum())
    return ss(a[-n:, -n:], b[-n:], c[:, -n:], model.D, model.Ts) if n else ss([], [], [], model.D, model.Ts)


def pid(Kp=0, Ki=0, Kd=0, Tf=0, Ts=0):
    """Create a parallel PID controller as a transfer function or sampled model.

    The derivative term is Kd*s/(1+Tf*s) in continuous time. The sampled
    variant uses forward Euler, with positive Tf required for a derivative.

    Example: controller = pid(2, 1, 0.5, 0.1)
    """
    kp, ki, kd, tfilt, dt = (_finite_scalar(v, name)
                             for v, name in zip((Kp, Ki, Kd, Tf, Ts), ("Kp", "Ki", "Kd", "Tf", "Ts")))
    if tfilt < 0 or dt < 0 or (dt and kd and tfilt == 0):
        raise ValueError("Tf and Ts must be nonnegative and sampled derivative action requires Tf > 0")
    model = tf(kp)
    if ki:
        model = parallel(model, tf(ki * dt, [1, -1]) if dt else tf(ki, [1, 0]))
    if kd:
        derivative = tf([kd, -kd], [tfilt, dt - tfilt]) if dt else tf([kd, 0], [tfilt, 1])
        model = parallel(model, derivative)
    if dt:
        return ss(*tf2ss(model.numerator, model.denominator), dt)
    return model


def pidstd(Kp=0, Ti=np.inf, Td=0, N=np.inf, Ts=0):
    """Create a standard PID controller through its equivalent parallel form.

    Ti is integral time, Td derivative time, and N derivative filter divisor.
    Infinite Ti disables integration. Infinite N gives an ideal derivative
    for continuous models.

    Example: controller = pidstd(2, 4, 0.3, 10)
    """
    kp = _finite_scalar(Kp, "Kp")
    td = _finite_scalar(Td, "Td")
    ti = np.inf if np.size(Ti) == 1 and np.asarray(Ti).item() == np.inf else _positive_scalar(Ti, "Ti")
    n = np.inf if np.size(N) == 1 and np.asarray(N).item() == np.inf else _positive_scalar(N, "N")
    if td < 0:
        raise ValueError("Td must be nonnegative")
    return pid(kp, kp / ti, kp * td, td / n, Ts)


def d2c(sys, method="zoh"):
    """Convert a sampled dense state-space model back to continuous time.

    Use 'zoh' for a principal matrix-logarithm solution or 'tustin' for
    inverse bilinear conversion. ZOH can yield a complex realization.

    Example: continuous = d2c(c2d(tf(1, [1, 2]), 0.1))
    """
    from scipy.linalg import logm

    model = _state(sys)
    dt = model.Ts
    if not dt or method not in ("zoh", "tustin"):
        raise ValueError("Supply a sampled model and method 'zoh' or 'tustin'")
    a, b, c, d = model.A, model.B, model.C, model.D
    n, m = b.shape
    if n == 0:
        return ss(d)
    eye = np.eye(n)
    if method == "zoh":
        if np.linalg.matrix_rank(a) != n:
            raise ValueError("ZOH inversion requires a nonsingular sampled A matrix")
        block = np.block([[a, b], [np.zeros((m, n)), np.eye(m)]])
        continuous = logm(block) / dt
        return ss(np.real_if_close(continuous[:n, :n]), np.real_if_close(continuous[:n, n:]), c, d)
    ac = (2 / dt) * np.linalg.solve((a + eye).T, (a - eye).T).T
    scale = eye - (dt / 2) * ac
    cc = c @ scale
    return ss(ac, scale @ b / dt, cc, d - (cc @ b) / 2)
