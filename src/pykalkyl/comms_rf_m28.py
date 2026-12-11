"""RF two-port analysis helpers operating on S-parameter matrices or stacks on the third axis."""

import numpy as np

from .comms_util_m28 import number, positive, real, ret, scalar


def _stack(s, ports=None, label="S-parameters"):
    a = number(s, label)
    if a.ndim not in (2, 3) or a.shape[0] != a.shape[1] or (ports and a.shape[0] != ports):
        raise ValueError(f"{label} must be a square matrix or stack on the third axis"
                         + (f" of {ports}-port data" if ports else ""))
    return (a[None], True) if a.ndim == 2 else (np.moveaxis(a, 2, 0), False)


def _unstack(a, single):
    return a[0] if single else np.moveaxis(a, 0, 2)


def _gamma_load(z, z0):
    return (z - z0) / (z + z0)


def _two_port(s):
    a, single = _stack(s, 2)
    return a[:, 0, 0], a[:, 0, 1], a[:, 1, 0], a[:, 1, 1], single


def gammain(s_params, z0, zl):
    """Return the input reflection coefficient of a two-port terminated by load impedance zl.

    Reference impedance z0 is real and positive; zl may be complex.

    Example: gammain([[0.1, 0.2], [0.4, 0.1]], 50, 75)
    """
    s11, s12, s21, s22, single = _two_port(s_params)
    gl = _gamma_load(number(zl, "Load impedance"), scalar(positive(z0, "z0")))
    out = s11 + s12 * s21 * gl / (1 - s22 * gl)
    return out.reshape(-1)[0] if out.size == 1 else out


def gammaout(s_params, z0, zs):
    """Return the output reflection coefficient of a two-port driven from source impedance zs.

    Example: gammaout([[0.1, 0.2], [0.4, 0.1]], 50, 75)
    """
    s11, s12, s21, s22, single = _two_port(s_params)
    gs = _gamma_load(number(zs, "Source impedance"), scalar(positive(z0, "z0")))
    out = s22 + s12 * s21 * gs / (1 - s11 * gs)
    return out.reshape(-1)[0] if out.size == 1 else out


def _match(s11, s12, s21, s22, swap):
    delta = s11 * s22 - s12 * s21
    if swap:
        s11, s22 = s22, s11
    b = 1 + abs(s11) ** 2 - abs(s22) ** 2 - abs(delta) ** 2
    c = s11 - delta * np.conj(s22)
    k = (1 - abs(s11) ** 2 - abs(s22) ** 2 + abs(delta) ** 2) / (2 * abs(s12 * s21))
    out = np.full(s11.shape, np.nan, complex)
    ok = (k > 1) & (abs(delta) < 1)
    root = np.sqrt(b[ok] ** 2 - 4 * abs(c[ok]) ** 2 + 0j)
    out[ok] = (b[ok] - np.sign(b[ok]) * root) / (2 * c[ok])
    return out


def gammams(s_params):
    """Return the source reflection coefficient for a simultaneous conjugate match (NaN if not unconditionally stable).

    Example: gammams([[0.2, 0.01], [3, 0.3]])
    """
    s11, s12, s21, s22, single = _two_port(s_params)
    out = _match(s11, s12, s21, s22, False)
    return out[0] if single else out


def gammaml(s_params):
    """Return the load reflection coefficient for a simultaneous conjugate match (NaN if not unconditionally stable).

    Example: gammaml([[0.2, 0.01], [3, 0.3]])
    """
    s11, s12, s21, s22, single = _two_port(s_params)
    out = _match(s11, s12, s21, s22, True)
    return out[0] if single else out


def _to_t(s11, s12, s21, s22):
    delta = s11 * s22 - s12 * s21
    return np.stack([np.stack([-delta, s11], -1), np.stack([-s22, np.ones_like(s21)], -1)], -2) / s21[:, None, None]


def _from_t(t):
    t22 = t[:, 1, 1]
    s21 = 1 / t22
    s11, s22 = t[:, 0, 1] / t22, -t[:, 1, 0] / t22
    s12 = (s11 * s22 + t[:, 0, 0] * s21) / s21
    return np.stack([np.stack([s11, s12], -1), np.stack([s21, s22], -1)], -2)


def cascadesparams(*s_params):
    """Cascade two-port S-parameter sets that share one reference impedance and frequency grid.

    Example: cascadesparams([[0, 0.9], [0.9, 0]], [[0.1, 0.2], [0.4, 0.1]])
    """
    if len(s_params) < 2:
        raise ValueError("Supply at least two S-parameter sets")
    total, single = None, True
    for item in s_params:
        s11, s12, s21, s22, one = _two_port(item)
        if np.any(s21 == 0):
            raise ValueError("Cascading requires nonzero S21")
        t = _to_t(s11, s12, s21, s22)
        if total is not None and len(t) != len(total):
            raise ValueError("All S-parameter sets must have the same number of frequencies")
        total = t if total is None else total @ t
        single = single and one
    return _unstack(_from_t(total), single)


def deembedsparams(s_params, s_left, s_right):
    """Remove known left and right two-port fixtures from measured two-port S-parameters.

    Example: deembedsparams(cascadesparams([[0, 0.9], [0.9, 0]], [[0.1, 0.2], [0.4, 0.1]], [[0, 0.8], [0.8, 0]]), [[0, 0.9], [0.9, 0]], [[0, 0.8], [0.8, 0]])
    """
    parts = []
    for item in (s_params, s_left, s_right):
        s11, s12, s21, s22, one = _two_port(item)
        parts.append((_to_t(s11, s12, s21, s22), one))
    t, left, right = parts[0][0], parts[1][0], parts[2][0]
    return _unstack(_from_t(np.linalg.inv(left) @ t @ np.linalg.inv(right)), parts[0][1])


def passivity(s_params):
    """Return true when the largest singular value of the S-matrix is at most 1 at every frequency.

    Example: passivity([[0.1, 0.2], [0.4, 0.1]])
    """
    a, _ = _stack(s_params)
    return bool(np.all(np.linalg.svd(a, compute_uv=False)[:, 0] <= 1 + 1e-12))


def rlgc2s(R, L, G, C, length, freq, z0=50):
    """Return two-port S-parameters (2-by-2-by-F) of a uniform RLGC transmission line.

    R, L, G, C are per-unit-length scalars, length in metres, freq a vector in hertz, z0 real.

    Example: rlgc2s(0.1, 2.5e-7, 1e-5, 1e-10, 0.05, [1e8, 1e9], 50)
    """
    r, l, g, c = (scalar(v, n) for v, n in ((R, "R"), (L, "L"), (G, "G"), (C, "C")))
    d, ref = scalar(length, "length"), scalar(positive(z0, "z0"))
    w = 2 * np.pi * positive(freq, "Frequency").ravel()
    z, y = r + 1j * w * l, g + 1j * w * c
    zc, gam = np.sqrt(z / y), np.sqrt(z * y)
    a = d_ = np.cosh(gam * d)
    b, cc = zc * np.sinh(gam * d), np.sinh(gam * d) / zc
    den = a + b / ref + cc * ref + d_
    s = np.empty((2, 2, w.size), complex)
    s[0, 0] = (a + b / ref - cc * ref - d_) / den
    s[0, 1] = 2 * (a * d_ - b * cc) / den
    s[1, 0] = 2 / den
    s[1, 1] = (-a + b / ref - cc * ref + d_) / den
    return s
