"""Robust-control analysis and synthesis helpers (M34): structured singular value, loop shaping, uncertain atoms."""

import numpy as np

from .control_util_m34 import as_float, as_int, as_matrix, as_positive, as_vector, real_state
from .linear_systems import ss


# ---------------------------------------------------------------- structured singular value

def _blocks(structure, n):
    table = as_matrix(structure, "BlockStructure")
    if table.shape[1] != 2 or np.any(table != np.round(table)):
        raise ValueError("BlockStructure needs integer rows [r c]")
    blocks = []
    for r, c in table.astype(int):
        if r < 0:
            raise ValueError("Real uncertainty blocks are not supported; use positive entries")
        if c == 0:
            blocks.append(("scalar", r))
        elif c == r:
            blocks.append(("full", r))
        else:
            raise ValueError("Only square complex blocks ([r r]) and repeated scalars ([r 0]) are supported")
        if r == 0:
            raise ValueError("Block sizes must be positive")
    if sum(b[1] for b in blocks) != n:
        raise ValueError("The block sizes must add up to the size of M")
    return blocks


def _scaling(blocks, logd):
    d = []
    for (kind, size), v in zip(blocks, logd):
        d.extend([np.exp(v)] * size)
    return np.array(d)


def _upper_bound(m, blocks):
    from scipy.optimize import minimize

    def cost(logd):
        full = np.r_[logd, 0.0]
        d = _scaling(blocks, full)
        return np.linalg.svd(m * d[:, None] / d[None, :], compute_uv=False)[0]

    if len(blocks) == 1:
        return float(np.linalg.svd(m, compute_uv=False)[0]), np.zeros(1)
    best = None
    for start in (np.zeros(len(blocks) - 1),):
        res = minimize(cost, start, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000})
        res = minimize(cost, res.x, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-14, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    return float(best.fun), np.r_[best.x, 0.0]


def _unitary(blocks, params):
    pos, mats = 0, []
    for kind, size in blocks:
        if kind == "scalar":
            mats.append(np.exp(1j * params[pos]) * np.eye(size))
            pos += 1
        else:
            k = size * size
            vals = params[pos:pos + k]
            h = np.zeros((size, size), dtype=complex)
            upper = np.triu_indices(size)
            off = np.triu_indices(size, 1)
            h[upper] = vals[:upper[0].size]
            h[off] += 1j * vals[upper[0].size:upper[0].size + off[0].size]
            h = h + np.conj(np.triu(h, 1)).T
            w, v = np.linalg.eigh(h)
            mats.append((v * np.exp(1j * w)) @ v.conj().T)
            pos += k
    out = np.zeros((sum(b[1] for b in blocks),) * 2, dtype=complex)
    p0 = 0
    for mat in mats:
        s = mat.shape[0]
        out[p0:p0 + s, p0:p0 + s] = mat
        p0 += s
    return out


def _lower_bound(m, blocks, seed, starts=12):
    from scipy.optimize import minimize

    npar = sum(1 if k == "scalar" else s * s for k, s in blocks)
    rng = np.random.default_rng(seed)
    best = 0.0
    if len(blocks) == 1 and blocks[0][0] == "full":
        return float(np.linalg.svd(m, compute_uv=False)[0])

    def neg(params):
        return -np.abs(np.linalg.eigvals(m @ _unitary(blocks, params))).max()

    for _ in range(starts):
        res = minimize(neg, rng.uniform(-np.pi, np.pi, npar), method="Nelder-Mead",
                       options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 3000})
        best = max(best, -res.fun)
    return float(best)


def mussv(M, BlockStructure, seed=0):
    """Bound the structured singular value of a complex matrix for complex uncertainty blocks.

    BlockStructure has rows [r c]: [r r] is a full complex r-by-r block and [r 0] a complex scalar repeated r times
    (real blocks are not supported). The upper bound minimizes the largest singular value of D*M*inv(D) over positive
    block scalings D; it is exact for up to three blocks. The lower bound maximizes the spectral radius of M*Delta
    over unitary block-structured Delta (multi-start search seeded by seed). M may be n-by-n or n-by-n-by-nf. Returns
    (bounds, info): bounds has one row [upper lower] per matrix and info['D'] holds the block scalings of the upper bound.

    Example: bounds, info = mussv([[1, 2], [0.5, 1]], [[1, 0], [1, 0]])
    """
    arr = np.asarray(M)
    if arr.dtype.kind not in "biufc" or arr.ndim not in (2, 3) or arr.shape[0] != arr.shape[1] or not arr.size:
        raise ValueError("M must be a square matrix or an n-by-n-by-nf array")
    arr = arr.astype(complex)
    if not np.all(np.isfinite(arr)):
        raise ValueError("M must be finite")
    seed = as_int(seed, 0, "seed")
    mats = [arr] if arr.ndim == 2 else [arr[:, :, k] for k in range(arr.shape[2])]
    blocks = _blocks(BlockStructure, arr.shape[0])
    rows, scalings = [], []
    for m in mats:
        ub, logd = _upper_bound(m, blocks)
        lb = min(_lower_bound(m, blocks, seed), ub)
        rows.append([ub, lb])
        scalings.append(_scaling(blocks, logd) if len(blocks) > 1 else np.ones(arr.shape[0]))
    return np.array(rows), {"D": np.array(scalings).T if len(scalings) > 1 else scalings[0].reshape(-1, 1)}


# ---------------------------------------------------------------- loop shaping

def _series(first, second):
    """Model second*first (first acts on the input)."""
    n1, n2 = first.A.shape[0], second.A.shape[0]
    a = np.block([[first.A, np.zeros((n1, n2))], [second.B @ first.C, second.A]])
    b = np.vstack((first.B, second.B @ first.D))
    c = np.hstack((second.D @ first.C, second.C))
    return ss(a, b, c, second.D @ first.D, first.Ts)


def ncfsyn(G, W1=None, W2=None, factor=1.1):
    """Design a loop-shaping controller by robust stabilization of normalized coprime factors.

    The shaped plant is Gs = W2*G*W1 (weights default to identity; continuous models). The stability margin
    emax = 1/sqrt(1 + rho(X*Z)) follows from the two Riccati solutions; the central controller for gamma =
    factor*gammin (factor > 1) is returned as K = W1*Ks*W2 for negative feedback. Returns (K, gam, emax) where gam is
    the design level gamma and emax the best attainable margin.

    Example: K, gam, emax = ncfsyn(tf(1, [1, 1, 0]), tf([1, 1], [1, 0]))
    """
    from scipy.linalg import solve_continuous_are

    g = real_state(G, "G")
    if g.Ts:
        raise ValueError("ncfsyn supports continuous-time plants only")
    p, m = g.D.shape
    w1 = ss(np.eye(m)) if W1 is None else real_state(W1, "W1")
    w2 = ss(np.eye(p)) if W2 is None else real_state(W2, "W2")
    if w1.D.shape[0] != m or w2.D.shape[1] != p or w1.Ts or w2.Ts:
        raise ValueError("The weights must be continuous models with compatible dimensions")
    fac = as_float(factor, "factor")
    if fac <= 1:
        raise ValueError("factor must exceed 1")
    gs = _series(_series(w1, g), w2)
    a, b, c, d = gs.A, gs.B, gs.C, gs.D
    r = np.eye(gs.D.shape[1]) + d.T @ d
    s = np.eye(gs.D.shape[0]) + d @ d.T
    rinv, sinv = np.linalg.inv(r), np.linalg.inv(s)
    a0 = a - b @ rinv @ d.T @ c
    x = solve_continuous_are(a0, b, c.T @ sinv @ c, r)
    z = solve_continuous_are(a0.T, c.T, b @ rinv @ b.T, s)
    gam_min = float(np.sqrt(1 + np.max(np.abs(np.linalg.eigvals(x @ z)))))
    gam = fac * gam_min
    f = -rinv @ (d.T @ c + b.T @ x)
    n = a.shape[0]
    lmat = (1 - gam ** 2) * np.eye(n) + x @ z
    lt_inv = np.linalg.inv(lmat.T)
    ak = a + b @ f + gam ** 2 * lt_inv @ z @ c.T @ (c + d @ f)
    bk = gam ** 2 * lt_inv @ z @ c.T
    ck = b.T @ x
    dk = -d.T
    ks = ss(ak, bk, -ck, -dk, 0)  # the formulas assume positive feedback; flip for negative feedback
    return _series(_series(w2, ks), w1), float(gam), float(1 / gam_min)


# ---------------------------------------------------------------- disk-margin conversion

def getDPM(alpha, sigma=0):
    """Return the phase margin in degrees implied by a disk margin alpha with skew sigma.

    The disk of admissible loop-gain perturbations F has its real-axis crossings at the gain-margin bounds lower and
    upper; the phase margin is the largest angle theta with exp(j*theta) inside it, cos(theta) = (1 + lower*upper) /
    (lower + upper). Disks that contain the whole unit circle give 180.

    Example: pm = getDPM(0.5)
    """
    al, sg = as_float(alpha, "alpha"), as_float(sigma, "sigma")
    if al < 0:
        raise ValueError("alpha must be nonnegative")
    if abs(sg) > 2 or al * (1 + sg) > 2 + 1e-12 or al * (1 - sg) > 2 + 1e-12:
        raise ValueError("alpha and sigma describe a disk that is outside the supported range")
    low = (2 - al * (1 - sg)) / (2 + al * (1 + sg))
    den = 2 - al * (1 + sg)
    if den <= 1e-14:
        cos = low
    else:
        up = (2 + al * (1 - sg)) / den
        cos = (1 + low * up) / (low + up)
    if cos <= -1:
        return 180.0
    return float(np.degrees(np.arccos(min(cos, 1.0))))


# ---------------------------------------------------------------- uncertain atoms

def _atom_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a nonempty text value")
    return name


def ureal(name, nominal, PlusMinus=None, Range=None, Percentage=None):
    """Create an uncertain real parameter as a dictionary.

    Give exactly one of PlusMinus ([-a b] or a single value for a symmetric deviation), Range ([low high]) or
    Percentage ([-p q] or p; percent of |nominal|); the default is PlusMinus = [-1 1]. The normalized variable
    n in [-1, 1] maps piecewise linearly to nominal + b*n (n >= 0) and nominal + a*n (n < 0).

    Example: p = ureal('k', 2, PlusMinus=[-0.5, 1])
    """
    nom = as_float(nominal, "nominal")
    given = [v is not None for v in (PlusMinus, Range, Percentage)]
    if sum(given) > 1:
        raise ValueError("Give only one of PlusMinus, Range and Percentage")
    if Range is not None:
        lo, hi = np.sort(as_vector(Range, "Range", size=2))
        down, up = nom - lo, hi - nom
    else:
        spec = np.atleast_1d(as_vector(PlusMinus if Percentage is None else Percentage, "spec")) \
            if (PlusMinus is not None or Percentage is not None) else np.array([-1.0, 1.0])
        if spec.size == 1:
            spec = np.array([-abs(spec[0]), abs(spec[0])])
        if spec.size != 2:
            raise ValueError("The deviation must have one or two entries")
        if Percentage is not None:
            spec = spec * abs(nom) / 100.0
        down, up = -spec[0], spec[1]
    if down < 0 or up < 0 or down + up == 0:
        raise ValueError("The range must contain the nominal value and have positive width")
    return {"Type": "ureal", "Name": _atom_name(name), "Nominal": nom, "Down": float(down), "Up": float(up)}


def ucomplex(name, nominal, Radius=1.0, Percentage=None):
    """Create an uncertain complex parameter (a disk around the nominal value) as a dictionary.

    Radius is the absolute radius; with Percentage the radius is that percent of |nominal|. The normalized variable
    is any complex n with |n| <= 1 and the value is nominal + radius*n.

    Example: p = ucomplex('z', 1 + 1j, Radius=0.2)
    """
    nom = complex(np.asarray(nominal).item()) if np.size(nominal) == 1 else None
    if nom is None or not np.isfinite(nom):
        raise ValueError("nominal must be a finite scalar")
    radius = as_positive(Radius, "Radius") if Percentage is None else abs(nom) * as_positive(Percentage, "Percentage") / 100
    if radius <= 0:
        raise ValueError("The radius must be positive")
    return {"Type": "ucomplex", "Name": _atom_name(name), "Nominal": nom, "Radius": float(radius)}


def _atom(a):
    if not isinstance(a, dict) or a.get("Type") not in ("ureal", "ucomplex"):
        raise TypeError("Supply an uncertain parameter created by ureal or ucomplex")
    return a


def getNominal(atom):
    """Return the nominal value of an uncertain parameter.

    Example: v = getNominal(ureal('k', 2))
    """
    return _atom(atom)["Nominal"]


def getLimits(atom):
    """Return the (lower, upper) limits of an uncertain real parameter.

    Example: lo, hi = getLimits(ureal('k', 2, PlusMinus=[-0.5, 1]))
    """
    a = _atom(atom)
    if a["Type"] != "ureal":
        raise ValueError("Limits are defined for uncertain real parameters only")
    return a["Nominal"] - a["Down"], a["Nominal"] + a["Up"]


def normalized2actual(atom, n):
    """Map normalized uncertainty values to actual parameter values.

    For ureal, n is real (values outside [-1, 1] extrapolate along the same line); for ucomplex n may be complex.
    n can be a scalar or an array.

    Example: v = normalized2actual(ureal('k', 2, PlusMinus=[-0.5, 1]), [-1, 0, 1])
    """
    a = _atom(atom)
    arr = np.asarray(n)
    if arr.dtype.kind not in "biufc" or not np.all(np.isfinite(arr)):
        raise ValueError("n must be finite numbers")
    if a["Type"] == "ucomplex":
        return a["Nominal"] + a["Radius"] * arr
    if np.iscomplexobj(arr):
        raise ValueError("n must be real for uncertain real parameters")
    arr = arr.astype(float)
    return a["Nominal"] + np.where(arr >= 0, a["Up"], a["Down"]) * arr


def actual2normalized(atom, value):
    """Map actual parameter values to normalized uncertainty values (inverse of normalized2actual).

    Example: n = actual2normalized(ureal('k', 2, PlusMinus=[-0.5, 1]), [1.5, 2, 3])
    """
    a = _atom(atom)
    arr = np.asarray(value)
    if arr.dtype.kind not in "biufc" or not np.all(np.isfinite(arr)):
        raise ValueError("value must contain finite numbers")
    if a["Type"] == "ucomplex":
        return (arr - a["Nominal"]) / a["Radius"]
    if np.iscomplexobj(arr):
        raise ValueError("value must be real for uncertain real parameters")
    delta = arr.astype(float) - a["Nominal"]
    scale = np.where(delta >= 0, a["Up"], a["Down"])
    if np.any(scale == 0) and np.any(delta[scale == 0] != 0):
        raise ValueError("value lies on the side of the nominal where the parameter has no uncertainty")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(scale == 0, 0.0, delta / np.where(scale == 0, 1.0, scale))


ROBUST_COMMANDS = (mussv, ncfsyn, getDPM, ureal, ucomplex, getNominal, getLimits, normalized2actual,
                   actual2normalized)
