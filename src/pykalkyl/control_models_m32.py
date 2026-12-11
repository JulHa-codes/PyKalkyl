"""State-space model operations for the M32 control commands (realizations, interconnection, frequency data)."""

import re

import numpy as np

from .constrained_optimization import _count, _outputs
from .control import TransferFunction, tf
from .linear_systems import StateSpace, _matrix, _state, c2d, freqresp, ss
from .optimization import _finite_scalar, _positive_scalar
from .system_design import tfdata


def _ssmodel(sys, name="sys"):
    if not isinstance(sys, (TransferFunction, StateSpace)):
        raise TypeError(f"{name} must be a model created by tf, zpk or ss")
    return _state(sys)


def _real_model(sys, name="sys"):
    m = _ssmodel(sys, name)
    if np.iscomplexobj(m.A) or np.iscomplexobj(m.B) or np.iscomplexobj(m.C) or np.iscomplexobj(m.D):
        raise ValueError("Complex models are not supported")
    return m


def _siso_ba(sys):
    m = _real_model(sys)
    if m.D.shape != (1, 1):
        raise ValueError("Supply a single-input, single-output model")
    b, a = (np.asarray(v, dtype=float).ravel() for v in tfdata(sys, "v"))
    return b / a[0], a / a[0], m.Ts


def _companion(b, a):
    """Controller-form matrices (A, B, C, D) of a proper monic-denominator transfer function."""
    n = a.size - 1
    if b.size > a.size:
        raise ValueError("The model must be proper")
    coef = np.pad(b, (a.size - b.size, 0))
    d = coef[0]
    if n == 0:
        return np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), np.array([[d]])
    ac = np.eye(n, k=-1)
    ac[0] = -a[1:]
    return ac, np.eye(n, 1), (coef[1:] - d * a[1:]).reshape(1, -1), np.array([[d]])


def modalreal(sys):
    """Convert a diagonalizable model to real modal form.

    Real eigenvalues give 1-by-1 blocks and each conjugate pair gives a block
    [[s, w], [-w, s]] with positive w. Eigenvalues are ordered by increasing
    real part. Returns the new model and the matrix T with x = T*xm.

    Example: msys, T = modalreal(ss([[0, 1], [-4, -1]], [[0], [1]], [[1, 0]], 0))
    """
    m = _real_model(sys)
    n = m.A.shape[0]
    if n == 0:
        return m, np.zeros((0, 0))
    values, vectors = np.linalg.eig(m.A)
    if np.linalg.cond(vectors) > 1e10:
        raise ValueError("The state matrix is defective or nearly defective")
    order = np.lexsort((values.imag, values.real))
    values, vectors = values[order], vectors[:, order]
    scale = max(1.0, np.abs(values).max())
    columns, blocks, used = [], [], np.zeros(n, dtype=bool)
    for i in range(n):
        if used[i]:
            continue
        lam, v = values[i], vectors[:, i]
        used[i] = True
        if abs(lam.imag) <= 1e-9 * scale:
            columns.append(v.real / np.linalg.norm(v.real))
            blocks.append(np.array([[lam.real]]))
        else:
            partner = next(j for j in range(n) if not used[j] and abs(values[j] - lam.conjugate()) <= 1e-7 * scale)
            used[partner] = True
            if lam.imag < 0:
                lam, v = lam.conjugate(), v.conjugate()
            columns.extend([v.real, v.imag])
            blocks.append(np.array([[lam.real, lam.imag], [-lam.imag, lam.real]]))
    t = np.column_stack(columns)
    am = np.zeros((n, n))
    pos = 0
    for blk in blocks:
        k = blk.shape[0]
        am[pos:pos + k, pos:pos + k] = blk
        pos += k
    return ss(am, np.linalg.solve(t, m.B), m.C @ t, m.D, m.Ts), t


def compreal(sys, form="c"):
    """Convert a controllable (form 'c') or observable (form 'o') SISO model to companion form.

    The controller form has the denominator coefficients in the first row of A
    and B = e1; the observer form is its transpose. Returns the new model and
    the matrix T with x = T*xc. Requires a minimal state-space description.

    Example: csys, T = compreal(ss([[-1, 2], [0, -3]], [[0], [1]], [[1, 1]], 0), 'c')
    """
    m = _real_model(sys)
    if form not in ("c", "o"):
        raise ValueError("form must be 'c' or 'o'")
    b, a, ts = _siso_ba(sys)
    n = m.A.shape[0]
    if a.size - 1 != n:
        raise ValueError("The model must be minimal (denominator degree must equal the state count)")
    ac, bc, cc, dc = _companion(b, a)
    if form == "c":
        new = ss(ac, bc, cc, dc, ts)
        wc_old = np.column_stack([np.linalg.matrix_power(m.A, k) @ m.B for k in range(n)])
        wc_new = np.column_stack([np.linalg.matrix_power(ac, k) @ bc for k in range(n)])
        if np.linalg.matrix_rank(wc_old) < n:
            raise ValueError("The model is not controllable")
        t = wc_old @ np.linalg.inv(wc_new)
    else:
        new = ss(ac.T, cc.T, bc.T, dc, ts)
        wo_old = np.vstack([m.C @ np.linalg.matrix_power(m.A, k) for k in range(n)])
        wo_new = np.vstack([bc.T @ np.linalg.matrix_power(ac.T, k) for k in range(n)])
        if np.linalg.matrix_rank(wo_old) < n:
            raise ValueError("The model is not observable")
        t = np.linalg.solve(wo_old, wo_new)
    return new, t


def dss2ss(A, B, C, D, E, Ts=0):
    """Return the explicit state-space model of a descriptor system E x' = A x + B u.

    Only a nonsingular E is supported; the result is ss(E\\A, E\\B, C, D). Models in
    this program carry no E matrix, so the descriptor matrices are passed separately.

    Example: sys = dss2ss([[-1, 0], [0, -4]], [[1], [1]], [[1, 1]], 0, [[1, 0], [0, 2]])
    """
    a, b, e = _matrix(A, "A"), _matrix(B, "B", column=True), _matrix(E, "E")
    if e.shape != a.shape or a.shape[0] != a.shape[1]:
        raise ValueError("A and E must be square matrices of the same size")
    if np.linalg.cond(e) > 1e12:
        raise ValueError("E is singular; only regular explicit systems are supported")
    return ss(np.linalg.solve(e, a), np.linalg.solve(e, b), C, D, Ts)


def dss(A, B, C, D, E, Ts=0):
    """Build a descriptor model; with a nonsingular E it is stored in explicit state-space form.

    Example: sys = dss([[-1, 0], [0, -4]], [[1], [1]], [[1, 1]], 0, [[1, 0], [0, 2]])
    """
    return dss2ss(A, B, C, D, E, Ts)


def dssdata(sys):
    """Return A, B, C, D and E of a model; E is the identity because models are explicit.

    Example: A, B, C, D, E = dssdata(ss([[-1, 0], [0, -2]], [[1], [1]], [[1, 1]], 0))
    """
    m = _ssmodel(sys)
    return m.A.copy(), m.B.copy(), m.C.copy(), m.D.copy(), np.eye(m.A.shape[0])


def prescale(sys):
    """Rescale the states of a model by a diagonal similarity so that A, B and C are balanced.

    Returns the equivalent model and the scaling vector t, with x = diag(t)*xs. The
    scaling uses a norm-equalizing iteration on the matrix [[A, B], [C, 0]]; it does not
    reproduce any specific vendor result.

    Example: ps, t = prescale(ss([[-1, 1e4], [1e-4, -2]], [[1], [1e-3]], [[1, 1]], 0))
    """
    from scipy.linalg import matrix_balance

    m = _real_model(sys)
    n = m.A.shape[0]
    if n == 0:
        return m, np.zeros(0)
    big = np.block([[m.A, m.B], [m.C, np.zeros((m.C.shape[0], m.B.shape[1]))]])
    _, (scale, _perm) = matrix_balance(big, permute=False, separate=True)
    t = np.asarray(scale[:n], dtype=float)
    ti = 1.0 / t
    return ss(ti[:, None] * m.A * t[None, :], ti[:, None] * m.B, m.C * t[None, :], m.D, m.Ts), t


def kalmd(sys, Qn, Rn, Ts, *, nargout=5):
    """Design a discrete Kalman estimator for a continuous plant with sampled measurements.

    The last len(Qn) inputs of sys are white process noise (the rest are known
    inputs); no noise feedthrough to the outputs is allowed. The plant and Qn are
    discretized exactly (zero-order hold, Van Loan integral) and Rn/Ts is the sampled
    sensor covariance. Returns kest (prediction-form estimator with outputs [y; x]),
    the predictor gain L, prior covariance P, innovation gain M and posterior covariance Z.

    Example: kest, L, P, M, Z = kalmd(ss(-1, [[1, 1]], 1, [[0, 0]]), 0.5, 0.1, 0.1, nargout=5)
    """
    from scipy.linalg import expm, solve_discrete_are

    from .control_design_extensions import estim

    count = _count(nargout, 5)
    m = _real_model(sys)
    if m.Ts:
        raise ValueError("The plant must be continuous")
    dt = _positive_scalar(Ts, "Ts")
    q = _matrix(Qn, "Qn")
    r = _matrix(Rn, "Rn")
    nw, nu = q.shape[0], m.B.shape[1] - q.shape[0]
    n, ny = m.A.shape[0], m.C.shape[0]
    if q.shape != (nw, nw) or nw < 1 or nu < 0 or r.shape != (ny, ny):
        raise ValueError("Qn must be square with at most as many rows as inputs; Rn must match the outputs")
    if np.any(m.D[:, nu:]):
        raise ValueError("Noise inputs must not feed through to the outputs")
    if np.linalg.eigvalsh(r)[0] <= 0:
        raise ValueError("Rn must be positive definite")
    g = m.B[:, nu:]
    van = expm(np.block([[-m.A, g @ q @ g.T], [np.zeros((n, n)), m.A.T]]) * dt)
    ad = van[n:, n:].T
    qd = ad @ van[:n, n:]
    qd = (qd + qd.T) / 2
    rd = r / dt
    prior = solve_discrete_are(ad.T, m.C.T, qd, rd)
    prior = (prior + prior.T) / 2
    gain_m = prior @ m.C.T @ np.linalg.inv(m.C @ prior @ m.C.T + rd)
    post = (np.eye(n) - gain_m @ m.C) @ prior
    post = (post + post.T) / 2
    gain_l = ad @ gain_m
    if nu:
        kest = estim(c2d(ss(m.A, m.B[:, :nu], m.C, m.D[:, :nu]), dt), gain_l)
    else:
        kest = ss(ad - gain_l @ m.C, gain_l, np.vstack((m.C, np.eye(n))), np.zeros((ny + n, ny)), dt)
    return _outputs(count, kest, gain_l, prior, gain_m, post)


def repsys(sys, m, n=None):
    """Tile a model m-by-n times: outputs are stacked m times, inputs n times, and each tile is sys.

    Every tile owns separate states, so the order is m*n times the original. Also
    accepts repsys(sys, [m, n]).

    Example: big = repsys(ss(-1, 1, 1, 0), 2, 3)
    """
    mod = _real_model(sys)
    if n is None:
        counts = np.asarray(m).ravel()
        if counts.size != 2:
            raise ValueError("Supply the tile counts as repsys(sys, m, n) or repsys(sys, [m, n])")
        m, n = counts
    rows, cols = (int(v) for v in (m, n))
    if rows != m or cols != n or rows < 1 or cols < 1:
        raise ValueError("Tile counts must be positive integers")
    k = mod.A.shape[0]
    p, q = mod.D.shape
    tiles = rows * cols
    a = np.kron(np.eye(tiles), mod.A)
    b = np.zeros((k * tiles, q * cols))
    c = np.zeros((p * rows, k * tiles))
    for i in range(rows):
        for j in range(cols):
            t = i * cols + j
            b[t * k:(t + 1) * k, j * q:(j + 1) * q] = mod.B
            c[i * p:(i + 1) * p, t * k:(t + 1) * k] = mod.C
    return ss(a, b, c, np.kron(np.ones((rows, cols)), mod.D), mod.Ts)


def lft(sys1, sys2, nu=None, ny=None):
    """Close the lower linear fractional transformation of two models.

    The last nu inputs of sys1 are driven by the outputs of sys2 and the last ny
    outputs of sys1 drive the inputs of sys2, so sys2 must have exactly ny inputs
    and nu outputs. Defaults use as many channels as the sizes allow.
    The loop must be well posed (I - D2*D22 invertible).

    Example: cl = lft(ss([[-1, 0], [0, -2]], [[1, 1], [0, 1]], [[1, 0], [0, 1]], [[0, 0], [0, 0]]), ss(0.5), 1, 1)
    """
    p, k = _real_model(sys1, "sys1"), _real_model(sys2, "sys2")
    if p.Ts != k.Ts:
        raise ValueError("Both models need the same sample time")
    nz, nw = p.D.shape
    ky, ku = k.D.shape
    nu = min(nw, ky) if nu is None else int(nu)
    ny = min(nz, ku) if ny is None else int(ny)
    if nu != ky or ny != ku or nu > nw or ny > nz or nu < 0 or ny < 0:
        raise ValueError("sys2 must have exactly ny inputs and nu outputs, matching the last channels of sys1")
    w1, z1 = nw - nu, nz - ny
    b1, b2 = p.B[:, :w1], p.B[:, w1:]
    c1, c2 = p.C[:z1], p.C[z1:]
    d11, d12 = p.D[:z1, :w1], p.D[:z1, w1:]
    d21, d22 = p.D[z1:, :w1], p.D[z1:, w1:]
    dk = k.D
    gap = np.eye(nu) - dk @ d22
    if nu and np.linalg.cond(gap) > 1e12:
        raise ValueError("The interconnection is not well posed")
    r = np.linalg.inv(gap) if nu else np.zeros((0, 0))
    # u = r (ck xk + dk c2 x + dk d21 w); y = c2 x + d21 w + d22 u
    u_x, u_k, u_w = r @ dk @ c2, r @ k.C, r @ dk @ d21
    y_x, y_k, y_w = c2 + d22 @ u_x, d22 @ u_k, d21 + d22 @ u_w
    a = np.block([[p.A + b2 @ u_x, b2 @ u_k], [k.B @ y_x, k.A + k.B @ y_k]])
    b = np.vstack((b1 + b2 @ u_w, k.B @ y_w))
    c = np.hstack((c1 + d12 @ u_x, d12 @ u_k))
    d = d11 + d12 @ u_w
    return ss(a, b, c, d, p.Ts)


def sumblk(formula, n=1):
    """Build the static summing junction of a signal formula such as 'e = r - y'.

    Inputs follow the order of the right-hand side terms, each n signals wide
    and signed by the operator in front. The result is a static gain model.
    Signal names are only checked syntactically; they are not stored.

    Example: S = sumblk('e = r - y', 2)
    """
    if not isinstance(formula, str) or formula.count("=") != 1:
        raise ValueError("The formula must be a string of the form 'out = a + b - c'")
    size = int(n)
    if size != n or size < 1:
        raise ValueError("n must be a positive integer")
    left, right = (s.strip() for s in formula.split("="))
    name = r"[A-Za-z_][A-Za-z_0-9]*"
    if not re.fullmatch(name, left) or not re.fullmatch(rf"[+-]?\s*{name}(\s*[+-]\s*{name})*", right):
        raise ValueError("The formula must be a string of the form 'out = a + b - c'")
    signs = [-1.0 if t == "-" else 1.0 for t in re.findall(r"([+-])?\s*" + name, right)]
    return ss(np.hstack([s * np.eye(size) for s in signs]))


def bdschur(A, condmax=None):
    """Block-diagonalize a real matrix by a similarity built from an ordered real Schur form.

    Eigenvalues closer than 1e-6 (relative) share a block; conjugate pairs stay together.
    Returns T and the block-diagonal matrix B with B = T\\A*T. condmax is accepted
    for compatibility but unused: clusters are fixed by that eigenvalue tolerance.

    Example: T, B = bdschur([[1, 1, 0], [0, 1, 0], [0, 0, 3]])
    """
    from scipy.linalg import schur, solve_sylvester

    a = _matrix(A, "A")
    if np.iscomplexobj(a) or a.shape[0] != a.shape[1]:
        raise ValueError("A must be a real square matrix")
    n = a.shape[0]
    t_total = np.eye(n)
    work = a.copy()
    start = 0
    while start < n:
        sub = work[start:, start:]
        if sub.shape[0] == 1:
            break
        lam = np.linalg.eigvals(sub)[0]
        tol = 1e-6 * max(1.0, abs(lam))
        ts, z, k = schur(sub, output="real",
                         sort=lambda re_, im_: abs(complex(re_, im_) - lam) <= tol
                         or abs(complex(re_, im_) - lam.conjugate()) <= tol)
        # schur with a callable sorts the selected eigenvalues to the top-left
        m = sub.shape[0]
        if k < m:
            x = solve_sylvester(ts[:k, :k], -ts[k:, k:], -ts[:k, k:])
            shear = np.block([[np.eye(k), x], [np.zeros((m - k, k)), np.eye(m - k)]])
        else:
            shear = np.eye(m)
        full = np.eye(n)
        full[start:, start:] = z @ shear
        t_total = t_total @ full
        work = np.linalg.solve(full, work @ full)
        start += k
    work = np.where(np.abs(work) < 1e-12 * max(1.0, np.abs(a).max()), 0.0, work)
    return t_total, work


def spectralfact(G):
    """Factor an even-symmetric continuous transfer function G(s) = G(-s) into F(s)F(-s).

    F is the stable, minimum-phase factor with positive gain. Zeros or poles on the
    imaginary axis are not allowed, and G must be positive on the axis.

    Example: F = spectralfact(tf([-1, 0, 4], [-1, 0, 1]))
    """
    if not isinstance(G, TransferFunction):
        raise TypeError("Supply a continuous tf model")
    num = np.asarray(G.numerator, dtype=complex)
    den = np.asarray(G.denominator, dtype=complex)
    if np.any(np.abs(num.imag) > 0) or np.any(np.abs(den.imag) > 0):
        raise ValueError("Complex coefficients are not supported")
    num, den = num.real, den.real

    def parity(poly):
        powers = np.arange(poly.size - 1, -1, -1)
        return np.allclose(poly * (-1.0) ** powers, poly, atol=1e-12 * max(1.0, np.abs(poly).max()))

    if not (parity(num) and parity(den)):
        raise ValueError("G must satisfy G(s) = G(-s)")

    def half(poly):
        if poly.size < 2:
            return np.empty(0)
        roots = np.roots(poly)
        if np.any(np.abs(roots.real) <= 1e-9 * (1 + np.abs(roots))):
            raise ValueError("Roots on the imaginary axis are not supported")
        left = roots[roots.real < 0]
        if left.size * 2 != roots.size:
            raise ValueError("G must satisfy G(s) = G(-s)")
        return left

    zeros, poles = half(num), half(den)
    shape = lambda s: np.prod(s - zeros) / np.prod(s - poles)  # noqa: E731
    value = np.polyval(num, 0.37) / np.polyval(den, 0.37)
    gain_sq = value / (shape(0.37) * shape(-0.37)).real
    if gain_sq <= 0:
        raise ValueError("G must be positive on the imaginary axis")
    return tf(np.sqrt(gain_sq) * np.real(np.poly(zeros)), np.real(np.poly(poles)))


def _frd_dict(resp, w, ts):
    r = np.asarray(resp)
    freq = np.asarray(w, dtype=float).ravel()
    if r.dtype.kind not in "iufc":
        raise ValueError("Response data must be numeric")
    r = r.astype(complex)
    if r.ndim == 1:
        r = r.reshape(1, 1, -1)
    elif r.ndim == 2 and freq.size == 1:
        r = r.reshape(r.shape[0], r.shape[1], 1)
    if r.ndim != 3 or r.shape[2] != freq.size or not np.isfinite(r).all():
        raise ValueError("Response data must be outputs-by-inputs-by-frequencies and match the frequency vector")
    if not np.isfinite(freq).all() or np.any(freq < 0) or np.any(np.diff(freq) <= 0):
        raise ValueError("Frequencies must be finite, nonnegative and strictly increasing")
    return {"ResponseData": r, "Frequency": freq.copy(), "Ts": _finite_scalar(ts, "Ts")}


def frd(response, frequency, Ts=0):
    """Create frequency-response data from samples, or by sampling a tf/ss model.

    The result is a dictionary with ResponseData (outputs by inputs by frequencies,
    complex), Frequency in rad/s (strictly increasing) and Ts. When response is a model,
    it is evaluated at the given frequencies.

    Example: d = frd(tf(1, [1, 1]), [0.1, 1, 10])
    """
    if isinstance(response, (TransferFunction, StateSpace)):
        w = np.asarray(frequency, dtype=float).ravel()
        return _frd_dict(freqresp(response, w)[0], w, _state(response).Ts)
    return _frd_dict(response, frequency, Ts)


def frdata(data):
    """Return the response array and the frequency vector of frequency-response data.

    Example: resp, w = frdata(frd([1, 0.5, 0.2], [0.1, 1, 10]))
    """
    if not isinstance(data, dict) or not {"ResponseData", "Frequency"} <= data.keys():
        raise TypeError("Supply a dictionary created by frd or idfrd")
    return data["ResponseData"].copy(), data["Frequency"].copy()


def fnorm(data):
    """Compute the Frobenius norm of the response at every frequency.

    Accepts frequency-response data or a raw response array (outputs by inputs by
    frequencies, or a vector of scalar responses).

    Example: n = fnorm(frd([[[1, 2]], [[2, 1]]], [1, 2]))
    """
    r = data["ResponseData"] if isinstance(data, dict) else np.asarray(data, dtype=complex)
    if r.ndim == 1:
        return np.abs(r)
    if r.ndim != 3:
        raise ValueError("Supply an outputs-by-inputs-by-frequencies array")
    return np.sqrt((np.abs(r) ** 2).sum(axis=(0, 1)))


def acker(A, B, p):
    """Compute the single-input pole-placement gain K by Ackermann's formula so that eig(A - B*K) = p.

    Needs a controllable pair; numerically reliable only for small orders.

    Example: K = acker([[0, 1], [0, 0]], [[0], [1]], [-1, -2])
    """
    a, b = _matrix(A, "A"), _matrix(B, "B", column=True)
    n = a.shape[0]
    poles = np.asarray(p, dtype=complex).ravel()
    if a.shape != (n, n) or b.shape != (n, 1) or poles.size != n:
        raise ValueError("Supply square A, a single-input column B and one pole per state")
    ctrb = np.column_stack([np.linalg.matrix_power(a, k) @ b for k in range(n)])
    if np.linalg.matrix_rank(ctrb) < n:
        raise ValueError("The pair (A, B) is not controllable")
    coeffs = np.real(np.poly(poles))
    phi = sum(c * np.linalg.matrix_power(a, n - i) for i, c in enumerate(coeffs))
    return (np.eye(n)[-1:] @ np.linalg.solve(ctrb, phi)).reshape(1, n)


def lqe(A, G, C, Q, R, N=None, *, nargout=3):
    """Design the continuous steady-state Kalman gain L for x' = Ax + Gw, y = Cx + v.

    Q and R are the covariances of w and v (N is the optional cross covariance).
    Returns L, the error covariance P and the estimator poles eig(A - L*C).

    Example: L, P, E = lqe([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], 1, 1, nargout=3)
    """
    from scipy.linalg import solve_continuous_are

    count = _count(nargout, 3)
    a, g, c = _matrix(A, "A"), _matrix(G, "G", column=True), _matrix(C, "C")
    q, r = _matrix(Q, "Q"), _matrix(R, "R")
    n = a.shape[0]
    if g.shape[0] != n or c.shape[1] != n or q.shape != (g.shape[1],) * 2 or r.shape != (c.shape[0],) * 2:
        raise ValueError("Dimensions of A, G, C, Q and R are inconsistent")
    cross = np.zeros((g.shape[1], c.shape[0])) if N is None else _matrix(N, "N")
    # Dual regulator on (A', C'): shift to remove the cross term.
    qn = g @ q @ g.T
    sn = g @ cross
    p = solve_continuous_are(a.T, c.T, qn, r, s=sn)
    p = (p + p.T) / 2
    gain = (p @ c.T + sn) @ np.linalg.inv(r)
    return _outputs(count, gain, p, np.linalg.eigvals(a - gain @ c))


def canon(sys, form="modal"):
    """Return a canonical realization: 'modal' (real block-diagonal) or 'companion' (controller form).

    The second output is the state transformation T with x = T*xc.

    Example: csys, T = canon(ss([[0, 1], [-2, -3]], [[0], [1]], [[1, 0]], 0), 'modal')
    """
    if form == "modal":
        return modalreal(sys)
    if form == "companion":
        return compreal(sys, "c")
    raise ValueError("form must be 'modal' or 'companion'")


MODEL_COMMANDS = (modalreal, compreal, dss2ss, dss, dssdata, prescale, kalmd, repsys, lft, sumblk,
                  bdschur, spectralfact, frd, frdata, fnorm, acker, lqe, canon)
