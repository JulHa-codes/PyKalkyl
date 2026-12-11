"""System identification commands for sampled data (M34): regularized estimation, spectra, structure selection."""

import numpy as np
from scipy.signal import lfilter

from .control import tf
from .control_models_m32 import _companion
from .control_sysid_m28 import _model, _pair, _vec, era
from .control_util_m34 import as_float, as_int, as_matrix, as_positive, as_vector, real_state
from .linear_systems import StateSpace, c2d, ss


def _check_poly_model(model):
    if not isinstance(model, dict) or not {"A", "B", "C", "D", "F", "Ts"} <= model.keys():
        raise TypeError("Supply a polynomial model dictionary such as the result of arx or idpoly")
    return model


def _rows(model):
    return [np.asarray(model[k], dtype=float).ravel() for k in "ABCDF"]


# ---------------------------------------------------------------- structure selection

def selstruc(V, criterion="aic", N=None):
    """Pick the best ARX structure from a table of validation losses.

    V has one row [loss na nb nk] per structure (as produced by arxstruc). criterion is 'aic'
    (N*log(loss) + 2*d), 'mdl' (N*log(loss) + d*log(N)), 'loss' (smallest loss) or a positive number c giving
    N*log(loss) + c*d, where d = na + nb and N is the number of samples behind the losses (needed except
    for 'loss'). Returns the chosen row [na nb nk] and the column of criterion values.

    Example: nn, crit = selstruc([[0.5, 1, 1, 0], [0.1, 2, 2, 0], [0.09, 3, 3, 0]], 'aic', 100)
    """
    table = as_matrix(V, "V")
    if table.shape[1] != 4 or np.any(table[:, 0] <= 0):
        raise ValueError("V must have rows [loss na nb nk] with positive losses")
    loss, d = table[:, 0], table[:, 1] + table[:, 2]
    if isinstance(criterion, str):
        key = criterion.lower()
        if key not in ("aic", "mdl", "loss"):
            raise ValueError("criterion must be 'aic', 'mdl', 'loss' or a positive number")
        penalty = None if key == "loss" else (2.0 if key == "aic" else "mdl")
    else:
        penalty = as_positive(criterion, "criterion")
    if penalty is None:
        values = loss
    else:
        if N is None:
            raise ValueError("N (the number of samples) is required for this criterion")
        n = as_positive(N, "N")
        values = n * np.log(loss) + (np.log(n) if penalty == "mdl" else penalty) * d
    best = int(np.argmin(values))
    return table[best, 1:].copy(), values.reshape(-1, 1)


# ---------------------------------------------------------------- regularized estimation

def _kernel(kind, size, alpha, rho):
    i = np.arange(1, size + 1)
    if kind == "ridge":
        return np.eye(size)
    if kind == "tc":
        return alpha ** np.maximum.outer(i, i)
    if kind == "dc":
        return alpha ** ((i[:, None] + i[None, :]) / 2) * rho ** np.abs(np.subtract.outer(i, i))
    raise ValueError("Kernel must be 'ridge', 'TC' or 'DC'")


def _prior_factor(k):
    w, v = np.linalg.eigh((k + k.T) / 2)
    return v * np.sqrt(np.maximum(w, 0.0))


def _ridge_solution(phi, target, factors, lam):
    """Regularized least squares with prior covariance blockdiag(K_i); returns theta, fitted values, dof."""
    sizes = [f.shape[0] for f in factors]
    L = np.zeros((sum(sizes), sum(f.shape[1] for f in factors)))
    r = c = 0
    for f in factors:
        L[r:r + f.shape[0], c:c + f.shape[1]] = f
        r, c = r + f.shape[0], c + f.shape[1]
    pl = phi @ L
    u, s, vt = np.linalg.svd(pl, full_matrices=False)
    proj = u.T @ target
    n = target.size

    def solve(lmb):
        shrink = s / (s ** 2 + lmb)
        z = vt.T @ (shrink * proj)
        fitted = u @ (s * shrink * proj)
        dof = float(np.sum(s ** 2 / (s ** 2 + lmb)))
        return L @ z, fitted, dof

    if lam is None:
        scale = max(s[0] ** 2, 1e-300)
        best = None
        for lmb in scale * np.logspace(-10, 1, 56):
            theta, fitted, dof = solve(lmb)
            if n - dof <= 1e-8:
                continue
            gcv = n * np.sum((target - fitted) ** 2) / (n - dof) ** 2
            if best is None or gcv < best[0]:
                best = (gcv, lmb)
        lam = best[1] if best else scale
    theta, fitted, dof = solve(lam)
    return theta, fitted, dof, lam


def _regularized_arx(y, u, na, nb, nk, kernel, alpha, rho, lam):
    n = y.size
    start = max(na, nb + nk - 1) if nb else na
    rows = np.arange(start, n)
    if rows.size < 3:
        raise ValueError("Not enough data samples for the requested orders")
    cols = [-y[rows - i] for i in range(1, na + 1)] + [u[rows - nk - j] for j in range(nb)]
    phi, target = np.column_stack(cols), y[rows]
    factors = [_prior_factor(_kernel(kernel, s, alpha, rho)) for s in (na, nb) if s]
    theta, fitted, dof, used = _ridge_solution(phi, target, factors, lam)
    residual = target - fitted
    return theta, float(residual @ residual / residual.size), rows.size, dof, used


def _kernel_options(Kernel, Alpha, Rho):
    if not isinstance(Kernel, str) or Kernel.lower() not in ("ridge", "tc", "dc"):
        raise ValueError("Kernel must be 'ridge', 'TC' or 'DC'")
    alpha, rho = as_float(Alpha, "Alpha"), as_float(Rho, "Rho")
    if not 0 < alpha < 1 or not -1 < rho < 1:
        raise ValueError("Alpha must lie in (0, 1) and Rho in (-1, 1)")
    return Kernel.lower(), alpha, rho


def arxRegul(y, u, orders, Kernel="TC", Lambda=None, Alpha=0.8, Rho=0.5, Ts=1):
    """Estimate an ARX model with a smoothness prior on its coefficients.

    orders = [na nb nk]. The coefficient blocks of A and B get independent priors: 'ridge' (identity),
    'TC' (tuned/correlated, variance Alpha^max(i,j)) or 'DC' (diagonal/correlated with decay Alpha and correlation
    Rho). The penalty weight Lambda is chosen by generalized cross-validation when omitted. Returns a model
    dictionary like arx, extended with Lambda, Kernel and DegreesOfFreedom.

    Example: m = arxRegul([0, 1, 1.5, 1.75, 1.9, 1.95, 1.98, 2, 2, 2, 2, 2], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 2, 0])
    """
    yv, uv = _pair(y, u)
    o = np.asarray(orders)
    if o.dtype.kind not in "iuf" or o.size != 3 or np.any(o < 0) or np.any(o != np.round(o)):
        raise ValueError("orders must be a vector of three nonnegative integers")
    na, nb, nk = (int(v) for v in o.ravel())
    if nb < 1:
        raise ValueError("nb must be at least one")
    kind, alpha, rho = _kernel_options(Kernel, Alpha, Rho)
    if Lambda is not None and as_float(Lambda, "Lambda") < 0:
        raise ValueError("Lambda must be nonnegative")
    theta, var, count, dof, used = _regularized_arx(yv, uv, na, nb, nk, kind, alpha, rho,
                                                    None if Lambda is None else float(Lambda))
    return _model(np.r_[1, theta[:na]], np.r_[np.zeros(nk), theta[na:]], 1, 1, 1, as_positive(Ts, "Ts"), var,
                  count, na + nb, "arx", nk=nk, Lambda=float(used), Kernel=kind, DegreesOfFreedom=float(dof))


def ssregest(y, u, nx, Ts=1, Kernel="TC", Alpha=0.8, FIRLength=None):
    """Estimate a sampled SISO state-space model from a regularized impulse-response fit.

    A finite impulse response of length FIRLength (default min(N/4, 60)) is estimated with the prior given by
    Kernel ('ridge', 'TC' or 'DC') and a cross-validated penalty; a Ho-Kalman (Kung) realization with nx states
    then produces the model. Approximation: the noise model is not estimated.

    Example: sys = ssregest([0, 1, 1.5, 1.75, 1.9, 1.95, 1.98, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1], 1)
    """
    yv, uv = _pair(y, u)
    order = as_int(nx, 1, "nx")
    length = max(2 * order + 2, min(yv.size // 4, 60)) if FIRLength is None else as_int(FIRLength, 2, "FIRLength")
    if yv.size < length + 5:
        raise ValueError("Not enough data samples for the requested FIR length")
    kind, alpha, rho = _kernel_options(Kernel, Alpha, 0.5)
    theta = _regularized_arx(yv, uv, 0, length, 0, kind, alpha, rho, None)[0]
    return era(theta, order, as_positive(Ts, "Ts"))


# ---------------------------------------------------------------- spectra

def _hamming_lags(m):
    taus = np.arange(-m, m + 1)
    return taus, 0.54 + 0.46 * np.cos(np.pi * taus / m)


def _covariance(a, b, taus):
    n = a.size
    return np.array([a[max(0, -t): n - max(0, t)] @ b[max(0, t): n - max(0, -t)] / n for t in taus])


def spectrumest(y, u=None, M=None, w=None, Ts=1):
    """Estimate a power spectrum by the Blackman-Tukey method with a Hamming lag window.

    For one signal y the result is a dictionary like idfrd with the spectrum Phi(w) = Ts*sum_k R(k) win(k)
    exp(-j w Ts k) (response shape 1-by-1-by-nw). With a second signal u the response is the 2-by-2
    spectral matrix [[Phi_yy, Phi_yu], [Phi_uy, Phi_uu]]. M is the window half-width (default min(N/10, 30));
    w holds rad/s frequencies (default 128 points up to pi/Ts). Means are removed.

    Example: d = spectrumest([0.3, -0.1, 0.4, 0.2, -0.5, 0.1, 0.0, 0.6, -0.2, 0.1, -0.3, 0.2, 0.4, -0.1, 0.0, 0.2, -0.4, 0.3, 0.1, -0.2])
    """
    ts = as_positive(Ts, "Ts")
    if u is None:
        signals = [_vec(y, "y")]
    else:
        yv, uv = _pair(y, u)
        signals = [yv, uv]
    n = signals[0].size
    m = max(1, min(n // 10, 30)) if M is None else as_int(M, 1, "M")
    if m >= n:
        raise ValueError("M must be smaller than the number of samples")
    freq = np.arange(1, 129) * np.pi / 128 / ts if w is None else as_vector(w, "w")
    if np.any(freq < 0):
        raise ValueError("w must be nonnegative")
    taus, window = _hamming_lags(m)
    kernel = np.exp(-1j * np.outer(freq * ts, taus)) * window
    centered = [s - s.mean() for s in signals]
    k = len(centered)
    response = np.empty((k, k, freq.size), dtype=complex)
    for i in range(k):
        for j in range(k):
            response[i, j] = ts * (kernel @ _covariance(centered[i], centered[j], taus))
    if k == 1:
        response = response.real.astype(complex)
    return {"ResponseData": response, "Frequency": freq.reshape(-1, 1), "Ts": ts}


def spectrum(model, w=None):
    """Return the noise spectrum Ts*NoiseVariance*|H|^2 of a polynomial model with H = C/(A*D).

    model is a dictionary from arx, armax, bj, polyest or idpoly. w holds rad/s frequencies (default 128 points up
    to pi/Ts). Returns the spectrum as a column and the frequency column.

    Example: Phi, w = spectrum(arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]), [0.1, 1, 2])
    """
    m = _check_poly_model(model)
    a, _, c, d, _ = _rows(m)
    ts = float(m["Ts"])
    freq = np.arange(1, 129) * np.pi / 128 / ts if w is None else as_vector(w, "w")
    z = np.exp(-1j * freq * ts)

    def poly(p):
        return np.polyval(p[::-1], z)

    h = poly(c) / (poly(a) * poly(d))
    spec = ts * float(m.get("NoiseVariance", 1.0)) * np.abs(h) ** 2
    return spec.reshape(-1, 1), freq.reshape(-1, 1)


# ---------------------------------------------------------------- model conversions and parameters

def _pad_pair(num, den):
    size = max(num.size, den.size)
    return np.r_[num, np.zeros(size - num.size)], np.r_[den, np.zeros(size - den.size)]


def _realize(num, den):
    num, den = _pad_pair(num, den)
    a, b, c, d = _companion(num / den[0], den / den[0])
    return a, b, c, d


def noise2meas(model):
    """Convert the noise channel of a polynomial model into a measured input.

    For A y = (B/F) u + (C/D) e the result is a sampled state-space model with inputs [u; v] where v = e is
    scaled to the noise standard deviation (v has unit variance), i.e. y = B/(A F) u + sqrt(lambda) C/(A D) v.
    Models without an input produce a single-input noise model.

    Example: sys = noise2meas(arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]))
    """
    m = _check_poly_model(model)
    a, b, c, d, f = _rows(m)
    ts = float(m["Ts"])
    sigma = np.sqrt(float(m.get("NoiseVariance", 1.0)))
    parts = []
    if np.any(b):
        parts.append(_realize(b, np.convolve(a, f)))
    parts.append(_realize(sigma * c, np.convolve(a, d)))
    n = sum(p[0].shape[0] for p in parts)
    amat, bmat = np.zeros((n, n)), np.zeros((n, len(parts)))
    cmat, dmat = np.zeros((1, n)), np.zeros((1, len(parts)))
    pos = 0
    for k, (ai, bi, ci, di) in enumerate(parts):
        s = ai.shape[0]
        amat[pos:pos + s, pos:pos + s] = ai
        bmat[pos:pos + s, k] = bi.ravel()
        cmat[0, pos:pos + s] = ci.ravel()
        dmat[0, k] = float(np.asarray(di).ravel()[0])
        pos += s
    return ss(amat, bmat, cmat, dmat, ts)


def idtf(num, den, Ts=0):
    """Create a rational transfer-function model from numerator and denominator coefficients.

    With Ts = 0 the result is a continuous tf model (descending powers of s). With Ts > 0 the coefficients are
    descending powers of z and the result is a sampled state-space model in controller form (proper models only).

    Example: sys = idtf([1], [1, 2, 1])
    """
    t = as_float(Ts, "Ts")
    if t < 0:
        raise ValueError("Ts must be nonnegative")
    b, a = as_vector(num, "num"), as_vector(den, "den")
    if a[0] == 0:
        raise ValueError("den must have a nonzero leading coefficient")
    if t == 0:
        return tf(b, a)
    if b.size > a.size:
        raise ValueError("The model must be proper")
    ac, bc, cc, dc = _companion(b / a[0], a / a[0])
    return ss(ac, bc, cc, dc, t)


def _structure(model):
    m = _check_poly_model(model)
    a, b, c, d, f = _rows(m)
    nk = int(m["nk"]) if "nk" in m else int(np.argmax(b != 0)) if np.any(b) else 0
    nb = b.size - nk
    return a, b, c, d, f, nk, nb


def getpvec(model):
    """Return the free parameters of a polynomial model as a column.

    Order: A(2:end), B(nk+1:end), C(2:end), D(2:end), F(2:end). The delay nk is read from the model (field nk) or
    counted from the leading zeros of B.

    Example: p = getpvec(arx([0, 1, 2.1, 3.9, 8.2, 15.8, 32.5, 63.9], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1]))
    """
    a, b, c, d, f, nk, _ = _structure(model)
    return np.concatenate([a[1:], b[nk:], c[1:], d[1:], f[1:]]).reshape(-1, 1)


def setpvec(model, pvec):
    """Return a copy of a polynomial model with its free parameters replaced.

    pvec follows the ordering of getpvec and must have the same length as the current parameter vector.

    Example: m = setpvec(idpoly([1, -0.5], [0, 1]), [-0.8, 2.0])
    """
    a, b, c, d, f, nk, _ = _structure(model)
    p = as_vector(pvec, "pvec")
    sizes = [a.size - 1, b.size - nk, c.size - 1, d.size - 1, f.size - 1]
    if p.size != sum(sizes):
        raise ValueError(f"pvec must have {sum(sizes)} elements")
    parts = np.split(p, np.cumsum(sizes)[:-1])
    new = dict(model)
    new["A"] = np.r_[1.0, parts[0]].reshape(1, -1)
    new["B"] = np.r_[np.zeros(nk), parts[1]].reshape(1, -1)
    new["C"] = np.r_[1.0, parts[2]].reshape(1, -1)
    new["D"] = np.r_[1.0, parts[3]].reshape(1, -1)
    new["F"] = np.r_[1.0, parts[4]].reshape(1, -1)
    return new


def findstates(sys, y, u, Ts=None):
    """Estimate the initial state of a state-space model from input-output data by least squares.

    sys is a sampled model, or a continuous model that is discretized by zero-order hold with the sample time Ts.
    y and u have one row per sample. Returns the initial state (column) and the root-mean-square output error.

    Example: x0, err = findstates(ss([[0.5, 0], [0, 0.2]], [[1], [1]], [[1, 1]], 0, 1), [3.0, 0.5, 0.3, 0.1], [0, 0, 0, 0])
    """
    model = real_state(sys)
    if not model.Ts:
        if Ts is None:
            raise ValueError("A continuous model needs the sample time Ts")
        model = c2d(model, as_positive(Ts, "Ts"))
    yv = np.asarray(y, dtype=float)
    uv = np.asarray(u, dtype=float)
    yv = yv.reshape(-1, 1) if yv.ndim == 1 else yv
    uv = uv.reshape(-1, 1) if uv.ndim == 1 else uv
    count = yv.shape[0]
    p, q = model.D.shape
    if yv.shape[1] != p or uv.shape[1] != q or uv.shape[0] != count or count < 1:
        raise ValueError("y and u must have one row per sample and match the model outputs and inputs")
    n = model.A.shape[0]
    free = np.zeros((count, p))
    x = np.zeros(n)
    for k in range(count):
        free[k] = model.C @ x + model.D @ uv[k]
        x = model.A @ x + model.B @ uv[k]
    obs = np.zeros((count * p, n))
    power = np.eye(n)
    for k in range(count):
        obs[k * p:(k + 1) * p] = model.C @ power
        power = model.A @ power
    target = (yv - free).reshape(-1)
    x0 = np.linalg.lstsq(obs, target, rcond=None)[0] if n else np.zeros(0)
    err = target - obs @ x0
    return x0.reshape(-1, 1), float(np.sqrt(np.mean(err ** 2)))
