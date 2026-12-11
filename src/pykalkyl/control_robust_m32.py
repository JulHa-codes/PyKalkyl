"""Robust-control style synthesis and analysis helpers for the M32 control commands."""

import numpy as np

from .constrained_optimization import _count, _outputs
from .control import TransferFunction
from .control_models_m32 import _real_model, lft
from .linear_systems import StateSpace, _matrix, _state, freqresp, ss
from .optimization import _finite_scalar, _positive_scalar


def _ss_add(a, b):
    return ss(np.block([[a.A, np.zeros((a.A.shape[0], b.A.shape[0]))],
                        [np.zeros((b.A.shape[0], a.A.shape[0])), b.A]]),
              np.vstack((a.B, b.B)), np.hstack((a.C, b.C)), a.D + b.D, a.Ts)


def _ss_mul(a, b):
    """Series connection a*b (b acts first)."""
    na, nb = a.A.shape[0], b.A.shape[0]
    return ss(np.block([[b.A, np.zeros((nb, na))], [a.B @ b.C, a.A]]), np.vstack((b.B, a.B @ b.D)),
              np.hstack((a.D @ b.C, a.C)), a.D @ b.D, a.Ts)


def _ss_eye_minus(a):
    return ss(a.A, a.B, -a.C, np.eye(a.D.shape[0]) - a.D, a.Ts)


def _sens(loop):
    """(I + L)^-1 for a square model L."""
    if loop.D.shape[0] != loop.D.shape[1]:
        raise ValueError("The loop transfer function must be square")
    gap = np.eye(loop.D.shape[0]) + loop.D
    if np.linalg.cond(gap) > 1e12:
        raise ValueError("The feedback loop is not well posed")
    r = np.linalg.inv(gap)
    return ss(loop.A - loop.B @ r @ loop.C, loop.B @ r, -r @ loop.C, r, loop.Ts)


def loopsens(P, C):
    """Compute the closed-loop sensitivity functions of a plant P and controller C in negative feedback.

    Returns a dictionary of state-space models: Li = C*P with Si = inv(I + Li) and Ti = I - Si
    (loop broken at the plant input), Lo = P*C with So and To (broken at the output), PSi = P*Si
    and CSo = C*So. Models must be real tf or ss models of compatible size and sample time.

    Example: S = loopsens(tf(1, [1, 2, 1]), tf(5, [1, 0]))
    """
    p, c = _real_model(P, "P"), _real_model(C, "C")
    if p.Ts != c.Ts:
        raise ValueError("P and C need the same sample time")
    if p.D.shape != c.D.shape[::-1]:
        raise ValueError("C must have as many inputs as P has outputs and the reverse")
    li = _ss_mul(c, p)
    lo = _ss_mul(p, c)
    si, so = _sens(li), _sens(lo)
    return {"Si": si, "Ti": _ss_eye_minus(si), "Li": li, "So": so, "To": _ss_eye_minus(so),
            "Lo": lo, "PSi": _ss_mul(p, si), "CSo": _ss_mul(c, so)}


def _weight(w, rows, name):
    """Return a state-space weight of size rows-by-rows, expanding scalars and SISO models."""
    if w is None or (np.ndim(w) and np.size(w) == 0 and not isinstance(w, (TransferFunction, StateSpace))):
        return None
    if isinstance(w, (TransferFunction, StateSpace)):
        m = _real_model(w, name)
    else:
        m = ss(np.asarray(w, dtype=float))
    if m.D.shape == (1, 1) and rows > 1:
        m = ss(np.kron(np.eye(rows), m.A), np.kron(np.eye(rows), m.B), np.kron(np.eye(rows), m.C),
               np.kron(np.eye(rows), m.D), m.Ts)
    if m.D.shape != (rows, rows):
        raise ValueError(f"{name} must be a scalar or a {rows}-by-{rows} model")
    return m


def augw(G, W1=None, W2=None, W3=None):
    """Build the generalized plant for mixed-sensitivity design: P = [W1 -W1*G; 0 W2; 0 W3*G; I -G].

    G is a continuous or sampled model; each weight is a model, a scalar, or [] to omit it.
    Inputs of the result are [w; u], outputs [z1; z2; z3; e] (omitted weights remove their
    channel). Scalar and SISO weights are expanded to the plant dimensions.

    Example: P = augw(tf(1, [1, 1]), tf([1, 1], [10, 1]), 0.1, [])
    """
    g = _real_model(G, "G")
    ny, nu = g.D.shape
    ws = [_weight(W1, ny, "W1"), _weight(W2, nu, "W2"), _weight(W3, ny, "W3")]
    if all(w is None for w in ws):
        raise ValueError("Supply at least one weight")
    for w in ws:
        if w is not None and w.Ts != g.Ts:
            raise ValueError("All models need the same sample time")
    dims = [g.A.shape[0]] + [0 if w is None else w.A.shape[0] for w in ws]
    off = np.cumsum([0] + dims)
    n = off[-1]
    nw = ny
    nin = nw + nu
    zrows = [0 if w is None else w.D.shape[0] for w in ws]
    nz = sum(zrows) + ny
    a, b, c, d = (np.zeros(s) for s in ((n, n), (n, nin), (nz, n), (nz, nin)))
    # plant: x' = A x + B u, y = C x + D u
    a[:dims[0], :dims[0]] = g.A
    b[:dims[0], nw:] = g.B
    y_state = np.zeros((ny, n))
    y_state[:, :dims[0]] = g.C
    y_in = np.zeros((ny, nin))
    y_in[:, nw:] = g.D
    e_state, e_in = -y_state, np.hstack((np.eye(nw), np.zeros((ny, nu)))) - y_in
    u_state, u_in = np.zeros((nu, n)), np.hstack((np.zeros((nu, nw)), np.eye(nu)))
    sources = [(e_state, e_in), (u_state, u_in), (y_state, y_in)]
    row = 0
    for k, w in enumerate(ws):
        if w is None:
            continue
        s0, s1 = off[k + 1], off[k + 2]
        sx, si = sources[k]
        a[s0:s1, s0:s1] = w.A
        a[s0:s1, :] += w.B @ sx
        b[s0:s1, :] = w.B @ si
        c[row:row + zrows[k], s0:s1] = w.C
        c[row:row + zrows[k], :] += w.D @ sx
        d[row:row + zrows[k], :] = w.D @ si
        row += zrows[k]
    c[row:, :], d[row:, :] = e_state, e_in
    return ss(a, b, c, d, g.Ts)


def _split_plant(P, nmeas, ncon):
    p = _real_model(P, "P")
    if p.Ts:
        raise ValueError("Only continuous-time generalized plants are supported")
    nm, nc = int(nmeas), int(ncon)
    nz, nw = p.D.shape[0] - nm, p.D.shape[1] - nc
    if nm != nmeas or nc != ncon or nm < 1 or nc < 1 or nz < 1 or nw < 1:
        raise ValueError("nmeas and ncon must be positive integers that leave exogenous channels")
    a = p.A
    b1, b2 = p.B[:, :nw], p.B[:, nw:]
    c1, c2 = p.C[:nz], p.C[nz:]
    d11, d12, d21, d22 = p.D[:nz, :nw], p.D[:nz, nw:], p.D[nz:, :nw], p.D[nz:, nw:]
    if np.any(d22):
        raise ValueError("Nonzero D22 is not supported; remove the feedthrough first")
    r1, r2 = d12.T @ d12, d21 @ d21.T
    if np.linalg.matrix_rank(d12) < nc or np.linalg.matrix_rank(d21) < nm:
        raise ValueError("D12 must have full column rank and D21 full row rank")
    return p, a, b1, b2, c1, c2, d11, d12, d21, r1, r2


def h2syn(P, nmeas, ncon):
    """Design the H2-optimal output-feedback controller of a continuous generalized plant.

    P has inputs [w; u] and outputs [z; y] with ncon controls and nmeas measurements. Needs
    D11 = 0, D22 = 0, full-rank D12 and D21 and no imaginary-axis zeros. Returns the controller
    K (y to u, positive feedback), the closed loop lft(P, K) and its H2 norm.

    Example: K, CL, g = h2syn(augw(tf(1, [1, 1]), tf(1, [1, 1]), 0.1, []), 1, 1)
    """
    from scipy.linalg import solve_continuous_are

    p, a, b1, b2, c1, c2, d11, d12, d21, r1, r2 = _split_plant(P, nmeas, ncon)
    if np.any(d11):
        raise ValueError("D11 must be zero for H2 synthesis")
    x = solve_continuous_are(a, b2, c1.T @ c1, r1, s=c1.T @ d12)
    y = solve_continuous_are(a.T, c2.T, b1 @ b1.T, r2, s=b1 @ d21.T)
    f = -np.linalg.solve(r1, b2.T @ x + d12.T @ c1)
    l = (y @ c2.T + b1 @ d21.T) @ np.linalg.inv(r2)
    ctrl = ss(a + b2 @ f - l @ c2, l, f, np.zeros((b2.shape[1], c2.shape[0])))
    closed = lft(p, ctrl, b2.shape[1], c2.shape[0])
    return ctrl, closed, _h2norm(closed)


def _h2norm(m):
    from scipy.linalg import solve_continuous_lyapunov

    if np.any(np.linalg.eigvals(m.A).real >= 0):
        return float("inf")
    if np.any(m.D):
        return float("inf")
    wc = solve_continuous_lyapunov(m.A, -m.B @ m.B.T)
    return float(np.sqrt(max(np.trace(m.C @ wc @ m.C.T), 0.0)))


def _hinf_candidate(parts, gamma):
    from scipy.linalg import solve_continuous_are

    a, b1, b2, c1, c2, d12, d21, r1, r2 = parts
    nw, nc, nm = b1.shape[1], b2.shape[1], c2.shape[0]
    try:
        bx = np.hstack((b2, b1))
        rx = np.block([[r1, np.zeros((nc, nw))], [np.zeros((nw, nc)), -gamma ** 2 * np.eye(nw)]])
        x = solve_continuous_are(a, bx, c1.T @ c1, rx, s=np.hstack((c1.T @ d12, np.zeros((a.shape[0], nw)))))
        nz = c1.shape[0]
        cy = np.hstack((c2.T, c1.T))
        ry = np.block([[r2, np.zeros((nm, nz))], [np.zeros((nz, nm)), -gamma ** 2 * np.eye(nz)]])
        y = solve_continuous_are(a.T, cy, b1 @ b1.T, ry, s=np.hstack((b1 @ d21.T, np.zeros((a.shape[0], nz)))))
    except (np.linalg.LinAlgError, ValueError):
        return None
    x, y = (x + x.T) / 2, (y + y.T) / 2
    scale = 1 + max(np.abs(x).max(), np.abs(y).max())
    if np.linalg.eigvalsh(x)[0] < -1e-8 * scale or np.linalg.eigvalsh(y)[0] < -1e-8 * scale:
        return None
    if np.max(np.abs(np.linalg.eigvals(x @ y))) >= gamma ** 2 * (1 - 1e-9):
        return None
    n = a.shape[0]
    f = -np.linalg.solve(r1, b2.T @ x + d12.T @ c1)
    l = -(y @ c2.T + b1 @ d21.T) @ np.linalg.inv(r2)
    z = np.linalg.inv(np.eye(n) - y @ x / gamma ** 2)
    ak = a + b1 @ b1.T @ x / gamma ** 2 + b2 @ f + z @ l @ (c2 + d21 @ b1.T @ x / gamma ** 2)
    return ss(ak, -z @ l, f, np.zeros((nc, nm)))


def hinfsyn(P, nmeas, ncon, GMIN=None, GMAX=None, TOLGAM=0.01, *, nargout=3):
    """Design a suboptimal H-infinity output-feedback controller by two-Riccati bisection on gamma.

    P is a continuous generalized plant with inputs [w; u] and outputs [z; y]. Needs D11 = 0,
    D22 = 0, full-rank D12 and D21 and no imaginary-axis zeros. gamma is searched in [GMIN, GMAX]
    (default 0 and a growing bound) until the relative gap is below TOLGAM. Returns K, the closed
    loop lft(P, K) and the achieved gamma bound; the closed-loop norm does not exceed it.

    Example: K, CL, gam = hinfsyn(augw(tf(1, [1, 1]), tf(1, [10, 1]), 0.1, []), 1, 1, nargout=3)
    """
    count = _count(nargout, 3)
    p, a, b1, b2, c1, c2, d11, d12, d21, r1, r2 = _split_plant(P, nmeas, ncon)
    if np.any(d11):
        raise ValueError("D11 must be zero for H-infinity synthesis")
    lo = 0.0 if GMIN is None else _finite_scalar(GMIN, "GMIN")
    tol = _positive_scalar(TOLGAM, "TOLGAM")
    parts = (a, b1, b2, c1, c2, d12, d21, r1, r2)
    if GMAX is None:
        hi, best = max(lo, 1.0), None
        for _ in range(60):
            best = _hinf_candidate(parts, hi)
            if best is not None:
                break
            lo, hi = hi, hi * 2.0
        if best is None:
            raise ValueError("No stabilizing controller was found; the problem may violate the assumptions")
    else:
        hi = _positive_scalar(GMAX, "GMAX")
        best = _hinf_candidate(parts, hi)
        if best is None:
            raise ValueError("No controller achieves gamma <= GMAX")
    while hi - lo > tol * hi:
        mid = (lo + hi) / 2 if lo > 0 else hi / 2
        trial = _hinf_candidate(parts, mid)
        if trial is None:
            lo = mid
        else:
            hi, best = mid, trial
    closed = lft(p, best, ncon, nmeas)
    return _outputs(count, best, closed, hi)


def mixsyn(G, W1=None, W2=None, W3=None, *, nargout=3):
    """Mixed-sensitivity H-infinity design: minimize the norm of [W1*S; W2*K*S; W3*T] over controllers K.

    Builds the plant with augw and calls hinfsyn; weights follow the augw rules (model, scalar
    or [] to omit). The weighted outputs must leave D12 of full column rank, so W2 (or the
    plant) should provide direct feedthrough. Returns K, the closed loop and gamma.

    Example: K, CL, gam = mixsyn(tf(1, [1, 1]), tf(1, [10, 1]), 0.1, [], nargout=3)
    """
    g = _real_model(G, "G")
    return hinfsyn(augw(G, W1, W2, W3), g.D.shape[0], g.D.shape[1], nargout=_count(nargout, 3))


def _coprime(g, left):
    from scipy.linalg import solve_continuous_are

    n = g.A.shape[0]
    a, b, c, d = g.A, g.B, g.C, g.D
    s = np.eye(b.shape[1]) + d.T @ d
    x = solve_continuous_are(a, b, c.T @ c, s, s=c.T @ d)
    f = -np.linalg.solve(s, b.T @ x + d.T @ c)
    w, v = np.linalg.eigh(s)
    s_half = v @ np.diag(w ** -0.5) @ v.T
    am = a + b @ f
    nr = ss(am, b @ s_half, c + d @ f, d @ s_half, g.Ts)
    mr = ss(am, b @ s_half, f, s_half, g.Ts)
    return nr, mr


def rncf(G):
    """Compute a normalized right coprime factorization G = N*inv(M) with N~N + M~M = I.

    Uses the stabilizing solution of the LQR-type Riccati equation, so G must be
    stabilizable and detectable without poles on the imaginary axis for the factors to be stable.
    Returns the factors (N, M) as state-space models.

    Example: N, M = rncf(tf(1, [1, -1]))
    """
    return _coprime(_real_model(G), False)


def lncf(G):
    """Compute a normalized left coprime factorization G = inv(M)*N with N*N~ + M*M~ = I.

    Computed by transposing the right factorization of the transposed system. Returns (N, M).

    Example: N, M = lncf(tf(1, [1, -1]))
    """
    g = _real_model(G)
    dual = ss(g.A.T, g.C.T, g.B.T, g.D.T, g.Ts)
    nr, mr = _coprime(dual, True)
    tr = lambda m: ss(m.A.T, m.C.T, m.B.T, m.D.T, m.Ts)  # noqa: E731
    return tr(nr), tr(mr)


def dm2gm(alpha, sigma=0):
    """Convert a disk margin alpha with skew sigma to a gain-margin interval (lower, upper).

    Uses lower = (2 - alpha*(1 - sigma))/(2 + alpha*(1 + sigma)) and
    upper = (2 + alpha*(1 - sigma))/(2 - alpha*(1 + sigma)); upper is Inf when the
    denominator reaches zero. alpha must be in [0, 2/(1+sigma)] for sigma >= 0.

    Example: lower, upper = dm2gm(0.5)
    """
    al, sg = _finite_scalar(alpha, "alpha"), _finite_scalar(sigma, "sigma")
    if al < 0:
        raise ValueError("alpha must be nonnegative")
    if abs(sg) > 2 or al * (1 + sg) > 2 + 1e-12 or al * (1 - sg) > 2 + 1e-12:
        raise ValueError("alpha and sigma describe a disk that is outside the supported range")
    low = (2 - al * (1 - sg)) / (2 + al * (1 + sg))
    den = 2 - al * (1 + sg)
    return float(low), (float("inf") if den <= 1e-14 else float((2 + al * (1 - sg)) / den))


def gm2dm(lower, upper=None):
    """Convert a gain-margin interval to the disk margin alpha and skew sigma (inverse of dm2gm).

    Provide lower < 1 < upper; a single value g < 1 means the symmetric interval [g, 1/g].
    Returns (alpha, sigma).

    Example: alpha, sigma = gm2dm(0.6, 2.0)
    """
    gmin = _positive_scalar(lower, "lower")
    gmax = (1.0 / gmin) if upper is None else (np.inf if np.asarray(upper).item() == np.inf
                                                else _positive_scalar(upper, "upper"))
    if not gmin < 1 < gmax:
        raise ValueError("The interval must satisfy lower < 1 < upper")
    if gmax == np.inf:
        # limit of the upper formula: alpha*(1+sigma) = 2
        q = 2.0
        p = 2 - 2 * gmin - gmin * q
    else:
        q = (2 * gmax + 2 * gmin - 4) / (gmax - gmin)
        p = 2 * gmax - 2 - gmax * q
    alpha = (p + q) / 2
    sigma = (q - p) / (p + q) if p + q else 0.0
    return float(alpha), float(sigma)


def mkfilter(Fc, N, TYPE="butterw", Rp=1.0):
    """Create an analog low-pass filter with cutoff Fc in Hz as a state-space model.

    TYPE is 'butterw', 'cheby' (Rp dB passband ripple), 'bessel' (-3 dB at Fc) or 'rc'
    (N identical first-order sections with corner at Fc). N is the order.

    Example: F = mkfilter(2.0, 3, 'butterw')
    """
    from scipy import signal

    fc = _positive_scalar(Fc, "Fc")
    order = int(N)
    if order != N or not 1 <= order <= 20:
        raise ValueError("N must be an integer between 1 and 20")
    wc = 2 * np.pi * fc
    kind = str(TYPE).lower()
    if kind == "butterw":
        b, a = signal.butter(order, wc, analog=True)
    elif kind == "cheby":
        b, a = signal.cheby1(order, _positive_scalar(Rp, "Rp"), wc, analog=True)
    elif kind == "bessel":
        b, a = signal.bessel(order, wc, analog=True, norm="mag")
    elif kind == "rc":
        a = np.poly(-wc * np.ones(order))
        b = np.array([a[-1]])
    else:
        raise ValueError("TYPE must be 'butterw', 'cheby', 'bessel' or 'rc'")
    from .control import tf

    return ss(tf(b, a))


def mpcInteriorPointSolver(H, f, A, b, Aeq=None, beq=None, *, nargout=2):
    """Solve the convex QP min 0.5 x'Hx + f'x s.t. A x <= b, Aeq x = beq by a primal-dual interior-point method.

    H must be symmetric positive semidefinite with H plus the equality block making the
    problem strictly convex. Returns x, exitflag (iteration count, 0 at the iteration
    limit, -1 when infeasibility is suspected) and a dictionary of multipliers {'ineqlin', 'eqlin'}.

    Example: x, flag = mpcInteriorPointSolver([[1, 0], [0, 1]], [-1, -1], [[1, 1]], [1], nargout=2)
    """
    count = _count(nargout, 3)
    h = _matrix(H, "H")
    n = h.shape[0]
    g = np.asarray(f, dtype=float).reshape(-1)
    if h.shape != (n, n) or g.size != n or not np.allclose(h, h.T) or np.linalg.eigvalsh(h)[0] < -1e-10:
        raise ValueError("H must be symmetric positive semidefinite and f must match its size")
    a = _matrix(A, "A").reshape(-1, n) if A is not None and np.size(A) else np.zeros((0, n))
    bb = np.asarray(b if b is not None else [], dtype=float).reshape(-1)
    ae = _matrix(Aeq, "Aeq").reshape(-1, n) if Aeq is not None and np.size(Aeq) else np.zeros((0, n))
    be = np.asarray(beq if beq is not None else [], dtype=float).reshape(-1)
    if a.shape[0] != bb.size or ae.shape[0] != be.size:
        raise ValueError("A/b and Aeq/beq must have matching row counts")
    m, me = a.shape[0], ae.shape[0]
    x = np.zeros(n)
    s = np.maximum(bb - a @ x, 1.0) if m else np.zeros(0)
    lam = np.ones(m)
    nu = np.zeros(me)
    flag = 0
    for it in range(1, 201):
        rd = h @ x + g + a.T @ lam + ae.T @ nu
        rp = a @ x + s - bb
        re = ae @ x - be
        mu = float(lam @ s / m) if m else 0.0
        res = max(np.abs(rd).max(initial=0), np.abs(rp).max(initial=0), np.abs(re).max(initial=0), mu)
        if res < 1e-9 * (1 + max(np.abs(g).max(initial=0), np.abs(bb).max(initial=0))):
            flag = it
            break
        sigma = 0.1
        rc = lam * s - sigma * mu
        w = lam / s if m else np.zeros(0)
        kkt = np.block([[h + a.T @ (w[:, None] * a) + 1e-12 * np.eye(n), ae.T],
                        [ae, np.zeros((me, me))]])
        rhs = np.r_[-rd + a.T @ (rc / s - w * rp), -re] if m else np.r_[-rd, -re]
        try:
            sol = np.linalg.solve(kkt, rhs)
        except np.linalg.LinAlgError:
            flag = -1
            break
        dx, dnu = sol[:n], sol[n:]
        ds = -rp - a @ dx
        dlam = -(rc + lam * ds) / s if m else np.zeros(0)
        step = 1.0
        if m:
            for var, d in ((s, ds), (lam, dlam)):
                neg = d < 0
                if neg.any():
                    step = min(step, 0.99 * float(np.min(-var[neg] / d[neg])))
        x, s, lam, nu = x + step * dx, s + step * ds, lam + step * dlam, nu + step * dnu
        if np.abs(x).max() > 1e12:
            flag = -1
            break
    return _outputs(count, x.reshape(-1, 1), flag, {"ineqlin": lam.reshape(-1, 1), "eqlin": nu.reshape(-1, 1)})


ROBUST_COMMANDS = (augw, h2syn, hinfsyn, mixsyn, loopsens, lncf, rncf, dm2gm, gm2dm, mkfilter,
                   mpcInteriorPointSolver)
