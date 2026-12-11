"""M32 RF network commands: mixed-mode conversion, terminated transfer function and group delay."""

import numpy as np

from .comms_util_m28 import number, positive, real, ret, scalar


def _sparams(s, label="S-parameters"):
    a = number(s, label)
    if a.ndim not in (2, 3) or a.shape[0] != a.shape[1]:
        raise ValueError(f"{label} must be a square matrix or a stack along the third axis")
    return (a[:, :, None], True) if a.ndim == 2 else (a, False)


def _pairing(ports, rfflag):
    if ports % 2:
        raise ValueError("Only even port counts are supported")
    flag = int(scalar(rfflag, "rfflag"))
    h = ports // 2
    if flag == 1:
        seq = list(range(0, ports, 2)) + list(range(1, ports, 2))
    elif flag == 2:
        seq = list(range(ports))
    elif flag == 3:
        seq = list(range(h)) + list(range(ports - 1, h - 1, -1))
    else:
        raise ValueError("rfflag must be 1, 2 or 3")
    return seq


def _transform(ports, rfflag):
    seq = _pairing(ports, rfflag)
    h = ports // 2
    t = np.zeros((ports, ports))
    for i in range(h):
        a, b = seq[2 * i], seq[2 * i + 1]
        t[i, a], t[i, b] = 1, -1
        t[h + i, a], t[h + i, b] = 1, 1
    return t / np.sqrt(2)


def _to_mm(s, rfflag):
    a, single = _sparams(s)
    t = _transform(a.shape[0], rfflag)
    out = np.einsum("ij,jkf,lk->ilf", t, a, t)
    return out[:, :, 0] if single else out


def _block(s, rfflag, rows, cols):
    mm = _to_mm(s, rfflag)
    h = mm.shape[0] // 2
    r = slice(0, h) if rows == "d" else slice(h, None)
    c = slice(0, h) if cols == "d" else slice(h, None)
    return mm[r, c]


def s2smm(s_params, rfflag=1, *, nargout=1):
    """Mixed-mode S-matrix of a 2N-port (differential pairs first, then common pairs); nargout=4 gives the dd, dc, cd, cc blocks.

    rfflag picks the port pairing: 1 odd-then-even, 2 adjacent, 3 outer-in.

    Example: s2smm([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3], [0.3, 0.4, 0.1, 0.2], [0.4, 0.3, 0.2, 0.1]], 2)
    """
    mm = _to_mm(s_params, rfflag)
    if nargout == 1:
        return mm
    if nargout != 4:
        raise ValueError("nargout must be 1 or 4")
    h = mm.shape[0] // 2
    return mm[:h, :h], mm[:h, h:], mm[h:, :h], mm[h:, h:]


def smm2s(smm, rfflag=1):
    """Single-ended S-matrix from a full mixed-mode matrix (inverse of s2smm for the same rfflag).

    Example: smm2s(s2smm([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3], [0.3, 0.4, 0.1, 0.2], [0.4, 0.3, 0.2, 0.1]], 2), 2)
    """
    a, single = _sparams(smm, "Mixed-mode matrix")
    t = _transform(a.shape[0], rfflag)
    out = np.einsum("ji,jlf,lk->ikf", t, a, t)
    return out[:, :, 0] if single else out


def s2sdd(s_params, rfflag=1):
    """Differential-to-differential block of the mixed-mode matrix.

    Example: s2sdd([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3], [0.3, 0.4, 0.1, 0.2], [0.4, 0.3, 0.2, 0.1]], 2)
    """
    return _block(s_params, rfflag, "d", "d")


def s2sdc(s_params, rfflag=1):
    """Common-to-differential block (rows differential, columns common) of the mixed-mode matrix.

    Example: s2sdc([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3], [0.3, 0.4, 0.1, 0.2], [0.4, 0.3, 0.2, 0.1]], 2)
    """
    return _block(s_params, rfflag, "d", "c")


def s2scd(s_params, rfflag=1):
    """Differential-to-common block (rows common, columns differential) of the mixed-mode matrix.

    Example: s2scd([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3], [0.3, 0.4, 0.1, 0.2], [0.4, 0.3, 0.2, 0.1]], 2)
    """
    return _block(s_params, rfflag, "c", "d")


def s2scc(s_params, rfflag=1):
    """Common-to-common block of the mixed-mode matrix.

    Example: s2scc([[0.1, 0.2, 0.3, 0.4], [0.2, 0.1, 0.4, 0.3], [0.3, 0.4, 0.1, 0.2], [0.4, 0.3, 0.2, 0.1]], 2)
    """
    return _block(s_params, rfflag, "c", "c")


def s2tf(s_params, z0=50, zs=50, zl=50, option=1):
    """Voltage transfer function of a terminated two-port; option 1 refers to the incident wave, 2 to the source voltage.

    s_params is 2x2 or 2x2xM; zs and zl may be scalars or length-M vectors.

    Example: s2tf([[0.1, 0.05], [2, 0.2]], 50, 75, 100, 2)
    """
    a, single = _sparams(s_params)
    if a.shape[:2] != (2, 2):
        raise ValueError("s_params must describe a two-port")
    m = a.shape[2]
    z0 = scalar(positive(z0, "z0"), "z0")
    zs_ = np.broadcast_to(number(zs, "zs").reshape(-1), (m,)) if np.size(zs) in (1, m) else None
    zl_ = np.broadcast_to(number(zl, "zl").reshape(-1), (m,)) if np.size(zl) in (1, m) else None
    if zs_ is None or zl_ is None:
        raise ValueError("zs and zl must be scalars or have one entry per frequency")
    gs, gl = (zs_ - z0) / (zs_ + z0), (zl_ - z0) / (zl_ + z0)
    s11, s12, s21, s22 = a[0, 0], a[0, 1], a[1, 0], a[1, 1]
    gin = s11 + s12 * s21 * gl / (1 - s22 * gl)
    tf = s21 * (1 + gl) * (1 - gs) / (2 * (1 - s22 * gl) * (1 - gin * gs))
    opt = int(scalar(option, "option"))
    if opt == 1:
        tf = tf * (zs_ + np.conj(zs_)) / np.conj(zs_)
    elif opt != 2:
        raise ValueError("option must be 1 or 2")
    return ret(tf[0]) if single else tf


def groupdelay(s_params, freq, i=2, j=1):
    """Group delay in seconds, -d(phase)/d(omega), of S(i,j) sampled at the given frequencies (central differences).

    Example: groupdelay([1, 0.5403 - 0.8415j, -0.4161 - 0.9093j], [1, 2, 3])
    """
    f = real(freq, "freq").reshape(-1)
    if f.size < 2 or np.any(np.diff(f) <= 0):
        raise ValueError("freq must be strictly increasing with at least two points")
    a = number(s_params, "S-parameters")
    if a.ndim == 1:
        resp = a
    else:
        a, _ = _sparams(a)
        ii, jj = int(i) - 1, int(j) - 1
        if not (0 <= ii < a.shape[0] and 0 <= jj < a.shape[0]):
            raise ValueError("Port indices out of range")
        resp = a[ii, jj, :]
    if resp.size != f.size:
        raise ValueError("S-parameters and freq must have the same number of points")
    return -np.gradient(np.unwrap(np.angle(resp)), 2 * np.pi * f)


def numeric_rf_m32_groups():
    return {"RF": (s2smm, smm2s, s2sdd, s2sdc, s2scd, s2scc, s2tf, groupdelay)}
