"""Model reduction, interconnection and conversion commands (M34)."""

import numpy as np

from .control import TransferFunction, tf
from .control_models import balreal, minreal
from .control_models_m32 import modalreal
from .control_util_m34 import (as_float, as_int, as_matrix, as_positive, as_vector, block_diag_models,
                               real_state)
from .control_m28 import stabsep
from .linear_systems import StateSpace, freqresp, ss

_SECONDS = {"nanoseconds": 1e-9, "microseconds": 1e-6, "milliseconds": 1e-3, "seconds": 1.0,
            "minutes": 60.0, "hours": 3600.0, "days": 86400.0, "weeks": 604800.0,
            "months": 2629800.0, "years": 31557600.0}


_ALIASES = {"ns": "nanoseconds", "us": "microseconds", "ms": "milliseconds", "s": "seconds", "sec": "seconds",
            "min": "minutes", "h": "hours", "hr": "hours", "d": "days", "wk": "weeks"}


def _unit(name, label):
    if not isinstance(name, str):
        raise ValueError(f"{label} must be a text value")
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    key = key if key.endswith("s") else key + "s"
    if key not in _SECONDS:
        raise ValueError(f"{label} is not a known time unit")
    return key


def chgTimeUnit(sys, newunit, TimeUnit="seconds"):
    """Re-express a model in a different unit of time.

    The model is assumed to be written in TimeUnit (default seconds). Poles scale by the
    ratio of the two unit lengths while the DC gain is kept, so a pole at -1 per second
    becomes -60 per minute. Sample times are converted to the new unit. Months count 30.4375 days
    and years 365.25 days.

    Example: slow = chgTimeUnit(tf(1, [1, 1]), 'minutes')
    """
    new, old = _unit(newunit, "newunit"), _unit(TimeUnit, "TimeUnit")
    r = _SECONDS[new] / _SECONDS[old]
    if isinstance(sys, TransferFunction):
        num, den = np.asarray(sys.numerator), np.asarray(sys.denominator)
        # H'(s') = H(s'/r): the coefficient of s^k is divided by r^k.
        num = num / r ** np.arange(num.size - 1, -1, -1)
        den = den / r ** np.arange(den.size - 1, -1, -1)
        return tf(num, den)
    model = real_state(sys)
    return ss(model.A * r, model.B * r, model.C, model.D, model.Ts / r)


def bodemag(sys, w=None, units="abs"):
    """Return the magnitude of the frequency response and the frequency grid.

    The magnitude array has shape (outputs, inputs, frequencies); units is 'abs' or 'dB'.
    Omit w for an automatic logarithmic grid (rad/s). Returns (mag, w).

    Example: mag, w = bodemag(tf(1, [1, 1]), [0.1, 1, 10], 'dB')
    """
    if units not in ("abs", "dB"):
        raise ValueError("units must be 'abs' or 'dB'")
    h, freq = freqresp(sys, w)
    mag = np.abs(h)
    if units == "dB":
        with np.errstate(divide="ignore"):
            mag = 20 * np.log10(mag)
    return mag, freq


# ---------------------------------------------------------------- reduction helpers

def _reduce_states(model, keep, matchdc):
    """Remove the states outside keep, either by truncation or by matching the DC gain."""
    n = model.A.shape[0]
    keep = np.asarray(sorted(set(int(i) for i in keep)), dtype=int)
    drop = np.setdiff1d(np.arange(n), keep)
    a11, b1, c1 = model.A[np.ix_(keep, keep)], model.B[keep], model.C[:, keep]
    if not drop.size:
        return ss(a11, b1, c1, model.D, model.Ts)
    if not keep.size and not matchdc:
        return ss([], [], [], model.D, model.Ts)
    if not matchdc:
        return ss(a11, b1, c1, model.D, model.Ts)
    a12, a21, a22 = model.A[np.ix_(keep, drop)], model.A[np.ix_(drop, keep)], model.A[np.ix_(drop, drop)]
    b2, c2 = model.B[drop], model.C[:, drop]
    shift = np.eye(drop.size) if model.Ts else np.zeros((drop.size, drop.size))
    try:
        t = np.linalg.inv(shift - a22)
    except np.linalg.LinAlgError:
        raise ValueError("The removed states have a singular DC path; use Method='truncate'") from None
    if not keep.size:
        return ss([], [], [], model.D + c2 @ t @ b2, model.Ts)
    return ss(a11 + a12 @ t @ a21, b1 + a12 @ t @ b2, c1 + c2 @ t @ a21, model.D + c2 @ t @ b2, model.Ts)


def _method(method, allowed):
    if not isinstance(method, str) or method.lower() not in allowed:
        raise ValueError("Method must be one of " + ", ".join(repr(m) for m in allowed))
    return method.lower()


def _hankel_form(model):
    """Minimal balanced realization and its Hankel singular values of a stable model."""
    reduced = minreal(model)
    if reduced.A.shape[0] == 0:
        return reduced, np.zeros(0)
    balanced, hsv = balreal(reduced)
    return balanced, np.asarray(hsv).ravel()


def _stable_split(model):
    if not model.A.size:
        return model, None
    stable, unstable = stabsep(model)
    if unstable.A.size == 0:
        return model, None
    return stable, unstable


def _check_reducer(reducer, method):
    if not isinstance(reducer, dict) or reducer.get("Method") != method:
        raise TypeError("Supply a reducer created by reducespec for this method")


def BalancedTruncation(sys):
    """Prepare a balanced-truncation reducer for a model.

    The stable part (a minimal balanced realization with Hankel singular values) is computed once;
    unstable modes, if any, are kept untouched by getrom. Returns a dictionary with the fields Method,
    System, Balanced (the balanced stable part), Unstable and HSV (a column of Hankel singular values).

    Example: R = BalancedTruncation(ss([[-1, 0], [0, -10]], [1, 1], [1, 1], 0))
    """
    model = real_state(sys)
    stable, unstable = _stable_split(model)
    balanced, hsv = _hankel_form(stable)
    return {"Method": "balanced", "System": model, "Balanced": balanced, "Unstable": unstable,
            "HSV": hsv.reshape(-1, 1)}


def _modal_blocks(model):
    """Real modal form with a dominance index per block of size one or two."""
    modal, _ = modalreal(model)
    n = modal.A.shape[0]
    blocks, i = [], 0
    while i < n:
        size = 2 if i + 1 < n and abs(modal.A[i, i + 1]) > 0 and abs(modal.A[i + 1, i]) > 0 else 1
        idx = np.arange(i, i + size)
        lam = np.linalg.eigvals(modal.A[np.ix_(idx, idx)])
        strength = np.linalg.norm(modal.B[idx]) * np.linalg.norm(modal.C[:, idx])
        decay = abs(lam[0].real) if not model.Ts else 1 - abs(lam[0])
        decay = abs(decay)
        dominance = np.inf if decay < 1e-12 else strength / decay
        blocks.append({"Indices": idx, "Eigenvalue": complex(lam[np.argmax(lam.imag)]),
                       "Dominance": float(dominance)})
        i += size
    return modal, blocks


def ModalTruncation(sys):
    """Prepare a modal reducer that ranks the modes of a diagonalizable model by dominance.

    Each real mode or complex pair is scored by ||B_k|| ||C_k|| divided by its distance to the stability
    boundary, so slow, strongly coupled modes rank first. Returns a dictionary with Method, System, Modal
    (the real modal realization), Eigenvalues and Dominance (one entry per mode block) and BlockSizes.

    Example: R = ModalTruncation(ss([[-1, 0], [0, -10]], [1, 1], [1, 1], 0))
    """
    model = real_state(sys)
    modal, blocks = _modal_blocks(model)
    return {"Method": "modal", "System": model, "Modal": modal,
            "Eigenvalues": np.array([b["Eigenvalue"] for b in blocks]).reshape(-1, 1),
            "Dominance": np.array([b["Dominance"] for b in blocks]).reshape(-1, 1),
            "BlockSizes": np.array([b["Indices"].size for b in blocks]).reshape(-1, 1)}


def NCFBalancedTruncation(sys):
    """Prepare a reducer based on balanced truncation of the normalized coprime factors.

    Works for continuous models without poles on the imaginary axis (stable or unstable).
    The joint realization of the normalized factors [N; M] is balanced; its Hankel singular values
    bound the factor error by 2*sum of the discarded values. Returns a dictionary with
    Method, System, Joint (balanced factors), Outputs, Inputs and HSV.

    Example: R = NCFBalancedTruncation(ss([[1, 0], [0, -2]], [1, 1], [1, 1], 0))
    """
    from scipy.linalg import solve_continuous_are

    g = real_state(sys)
    if g.Ts:
        raise ValueError("This reducer is available for continuous-time models only")
    p, m = g.D.shape
    a, b, c, d = g.A, g.B, g.C, g.D
    s = np.eye(m) + d.T @ d
    x = solve_continuous_are(a, b, c.T @ c, s, s=c.T @ d)
    f = -np.linalg.solve(s, b.T @ x + d.T @ c)
    w, v = np.linalg.eigh(s)
    s_half = v @ np.diag(w ** -0.5) @ v.T
    am = a + b @ f
    joint = ss(am, b @ s_half, np.vstack((c + d @ f, f)), np.vstack((d @ s_half, s_half)), 0)
    balanced, hsv = _hankel_form(joint)
    return {"Method": "ncf", "System": g, "Joint": balanced, "Outputs": p, "Inputs": m,
            "HSV": hsv.reshape(-1, 1)}


def reducespec(sys, method="balanced"):
    """Create a model-reduction specification for the chosen method.

    method is 'balanced', 'modal' or 'ncf' and selects BalancedTruncation, ModalTruncation or
    NCFBalancedTruncation. Pass the result to getrom.

    Example: R = reducespec(ss([[-1, 0], [0, -10]], [1, 1], [1, 1], 0), 'modal')
    """
    key = _method(method, ("balanced", "modal", "ncf"))
    return {"balanced": BalancedTruncation, "modal": ModalTruncation, "ncf": NCFBalancedTruncation}[key](sys)


def _orders(order, limit):
    values = np.atleast_1d(np.asarray(order))
    if values.dtype.kind not in "iuf" or values.ndim != 1 or not values.size:
        raise ValueError("Order must be an integer or a vector of integers")
    result = [as_int(v, 0, "Order") for v in values]
    if any(v > limit for v in result):
        raise ValueError("Order exceeds the number of available states")
    return result


def getrom(R, Order=None, MaxError=None, Method="truncate", FreqRange=None, return_info=False):
    """Compute reduced models from a reducer created by reducespec, BalancedTruncation, ModalTruncation or NCFBalancedTruncation.

    Select the size with Order (a scalar or a vector, giving a list of models), with MaxError (smallest
    order whose Hankel error bound 2*sum(tail) stays below the value; balanced and ncf reducers) or, for
    modal reducers, with FreqRange=[wlow whigh] to keep every mode whose natural frequency lies in the range.
    Method is 'truncate' or 'matchdc' (DC-gain preserving; not available for ncf).
    The modal order counts whole blocks. With return_info=True the second output holds HSV, ErrorBound and Order.

    Example: rom = getrom(reducespec(ss([[-1, 0], [0, -10]], [1, 1], [1, 1], 0)), Order=1)
    """
    if not isinstance(R, dict) or R.get("Method") not in ("balanced", "modal", "ncf"):
        raise TypeError("R must be a reducer created by reducespec")
    method = _method(Method, ("truncate", "matchdc"))
    matchdc = method == "matchdc"
    kind = R["Method"]
    if FreqRange is not None and kind != "modal":
        raise ValueError("FreqRange is only available for modal reducers")
    if sum(v is not None for v in (Order, MaxError, FreqRange)) != 1:
        raise ValueError("Specify exactly one of Order, MaxError or FreqRange")
    if kind == "modal":
        return _getrom_modal(R, Order, MaxError, FreqRange, matchdc, return_info)
    hsv = R["HSV"].ravel()
    if MaxError is not None:
        err = as_float(MaxError, "MaxError")
        if err < 0:
            raise ValueError("MaxError must be nonnegative")
        tails = [2 * hsv[k:].sum() for k in range(hsv.size + 1)]
        orders = [next(k for k in range(hsv.size + 1) if tails[k] <= err)]
    else:
        orders = _orders(Order, hsv.size)
    roms = []
    for k in orders:
        if kind == "balanced":
            reduced = _reduce_states(R["Balanced"], range(k), matchdc)
            if R["Unstable"] is not None:
                reduced = _join_unstable(reduced, R["Unstable"])
        else:
            if matchdc:
                raise ValueError("Method='matchdc' is not available for ncf reducers")
            reduced = _ncf_rom(R, k)
        roms.append(reduced)
    info = {"HSV": R["HSV"], "ErrorBound": float(2 * hsv[orders[0]:].sum()), "Order": orders[0]
            if len(orders) == 1 else np.array(orders)}
    model = roms[0] if len(roms) == 1 else roms
    return (model, info) if return_info else model


def _join_unstable(stable, unstable):
    """Parallel connection of a reduced stable part (with the feedthrough) and the unstable part."""
    both = block_diag_models([stable, unstable]) if stable.A.size or unstable.A.size else stable
    c = np.hstack((stable.C, unstable.C))
    return ss(both.A, np.vstack((stable.B, unstable.B)), c, stable.D + unstable.D, stable.Ts)


def _ncf_rom(R, k):
    j = R["Joint"]
    p = R["Outputs"]
    red = _reduce_states(j, range(k), False)
    cn, cm = red.C[:p], red.C[p:]
    dn, dm = red.D[:p], red.D[p:]
    dmi = np.linalg.inv(dm)
    return ss(red.A - red.B @ dmi @ cm, red.B @ dmi, cn - dn @ dmi @ cm, dn @ dmi, 0) if k else \
        ss([], [], [], dn @ dmi, 0)


def _getrom_modal(R, order, max_error, freq_range, matchdc, return_info):
    if max_error is not None:
        raise ValueError("MaxError is not available for modal reducers")
    modal = R["Modal"]
    sizes = R["BlockSizes"].ravel().astype(int)
    dom = R["Dominance"].ravel()
    eig = R["Eigenvalues"].ravel()
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    if freq_range is not None:
        lim = as_vector(freq_range, "FreqRange", size=2)
        if lim[0] < 0 or lim[1] < lim[0]:
            raise ValueError("FreqRange must be [low high] with 0 <= low <= high")
        chosen = [[i for i in range(sizes.size) if lim[0] <= abs(eig[i]) <= lim[1]]]
    else:
        chosen = []
        for k in _orders(order, int(sizes.sum())):
            picked, total = [], 0
            for i in np.argsort(-dom, kind="stable"):
                if total + sizes[i] <= k:
                    picked.append(int(i))
                    total += int(sizes[i])
            chosen.append(picked)
    roms = []
    for picked in chosen:
        keep = np.concatenate([np.arange(starts[i], starts[i] + sizes[i]) for i in sorted(picked)]) \
            if picked else np.zeros(0, dtype=int)
        roms.append(_reduce_states(modal, keep, matchdc))
    info = {"Dominance": R["Dominance"], "Order": roms[0].A.shape[0] if len(roms) == 1
            else np.array([r.A.shape[0] for r in roms])}
    model = roms[0] if len(roms) == 1 else roms
    return (model, info) if return_info else model


# ---------------------------------------------------------------- interconnection

def connect(sys, Q, inputs, outputs):
    """Interconnect the channels of a model with a signed connection table.

    sys is one model or a list of models (appended block-diagonally). Each row of Q reads
    [i j1 j2 ...]: input i receives the sum of the outputs |j| of sys, subtracted when j is negative;
    zeros end a row early. inputs lists the inputs that stay external (they add to the connected signal)
    and outputs lists the outputs that are kept. All indices are 1-based.

    Example: loop = connect(tf(1, [1, 1]), [[1, -1]], [1], [1])
    """
    models = [real_state(m) for m in (sys if isinstance(sys, (list, tuple)) else [sys])]
    full = block_diag_models(models)
    p, m = full.D.shape
    table = as_matrix(Q, "Q") if np.size(Q) else np.zeros((0, 2))
    if table.shape[1] < 2 and table.size:
        raise ValueError("Each row of Q needs an input index and at least one output index")
    qm = np.zeros((m, p))
    for row in table:
        i = int(round(row[0]))
        if row[0] != i or not 1 <= i <= m:
            raise ValueError("Input indices in Q are out of range")
        for entry in row[1:]:
            j = int(round(entry))
            if entry != j or abs(j) > p:
                raise ValueError("Output indices in Q are out of range")
            if j:
                qm[i - 1, abs(j) - 1] += 1.0 if j > 0 else -1.0
    ext = np.atleast_1d(np.asarray(inputs, dtype=float)).ravel() if np.size(inputs) else np.zeros(0)
    outs = np.atleast_1d(np.asarray(outputs, dtype=float)).ravel() if np.size(outputs) else np.zeros(0)
    if not outs.size:
        raise ValueError("outputs must name at least one output")
    if np.any(ext != np.round(ext)) or np.any(ext < 1) or np.any(ext > m):
        raise ValueError("inputs contain an index outside the available inputs")
    if np.any(outs != np.round(outs)) or np.any(outs < 1) or np.any(outs > p):
        raise ValueError("outputs contain an index outside the available outputs")
    e = np.zeros((m, ext.size))
    for col, i in enumerate(ext.astype(int)):
        e[i - 1, col] = 1.0
    s = np.zeros((outs.size, p))
    for row, j in enumerate(outs.astype(int)):
        s[row, j - 1] = 1.0
    loop = np.eye(m) - qm @ full.D
    if abs(np.linalg.det(loop)) < 1e-12 * max(1.0, np.linalg.norm(loop)) ** m:
        raise ValueError("The interconnection has an algebraic loop that cannot be resolved")
    w = np.linalg.inv(loop)
    a = full.A + full.B @ w @ qm @ full.C
    b = full.B @ w @ e
    c = s @ (full.C + full.D @ w @ qm @ full.C)
    d = s @ full.D @ w @ e
    return ss(a, b, c, d, full.Ts)


def lqgtrack(kest, K):
    """Assemble a tracking LQG controller with integral action.

    kest is an estimator with inputs [u; y] and outputs [yhat; xhat] (as built by estim) and K = [Kx Ki]
    is a gain for the states and the integrated tracking error, with u = -Kx*xhat - Ki*xi and xi' = r - y.
    The controller has inputs [r; y] and output u; discrete models use xi+ = xi + Ts*(r - y).

    Example: ctrl = lqgtrack(estim(ss(-1, 1, 1, 0), 2, 1, 1), [[1.5, 1.0]])
    """
    est = real_state(kest, "kest")
    k = as_matrix(K, "K")
    nu = k.shape[0]
    n = est.A.shape[0]
    ny = k.shape[1] - n
    if ny < 1 or est.B.shape[1] != nu + ny or est.C.shape[0] != ny + n:
        raise ValueError("kest must have inputs [u; y] and outputs [yhat; xhat] matching K = [Kx Ki]")
    kx, ki = k[:, :n], k[:, n:]
    cx, dxu, dxy = est.C[ny:], est.D[ny:, :nu], est.D[ny:, nu:]
    if np.abs(dxu).max(initial=0.0) > 1e-12:
        raise ValueError("The state estimate must not depend directly on the control input")
    be_u, be_y = est.B[:, :nu], est.B[:, nu:]
    dt = est.Ts if est.Ts else 1.0
    a = np.block([[est.A - be_u @ kx @ cx, -be_u @ ki],
                  [np.zeros((ny, n)), np.eye(ny) if est.Ts else np.zeros((ny, ny))]])
    b = np.block([[np.zeros((n, ny)), be_y - be_u @ kx @ dxy],
                  [dt * np.eye(ny), -dt * np.eye(ny)]])
    c = np.hstack((-kx @ cx, -ki))
    d = np.hstack((np.zeros((nu, ny)), -kx @ dxy))
    return ss(a, b, c, d, est.Ts)
