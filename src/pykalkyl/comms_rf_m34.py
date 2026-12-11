"""M34 RF network helpers: parameter conversions, transmission line data, interpolation, passivity and budgets."""

import math

import numpy as np

from .comms_util_m28 import number, positive, real, scalar
from .rf_networks import _convert

_C = 299792458.0
_MU0 = 4e-7 * math.pi
_EPS0 = 1.0 / (_MU0 * _C ** 2)
_ETA0 = _MU0 * _C


# ---------------------------------------------------------------- parameter conversions

def zparameters(s_params, z0=50):
    """Impedance (Z) parameters of a network given by S-parameters (matrix or stack on the third axis).

    z0 is the real reference impedance of the S data (scalar or one value per port).

    Example: zparameters([[0.1, 0.2], [0.4, 0.1]], 50)
    """
    return _convert(s_params, "s", "z", z0)


def yparameters(s_params, z0=50):
    """Admittance (Y) parameters of a network given by S-parameters (matrix or stack on the third axis).

    Example: yparameters([[0.1, 0.2], [0.4, 0.1]], 50)
    """
    return _convert(s_params, "s", "y", z0)


def hparameters(s_params, z0=50):
    """Hybrid (h) parameters of a two-port given by S-parameters.

    Example: hparameters([[0.1, 0.2], [0.4, 0.1]], 50)
    """
    return _convert(s_params, "s", "h", z0)


def abcdparameters(s_params, z0=50):
    """Chain (ABCD) parameters of a two-port given by S-parameters.

    Example: abcdparameters([[0.1, 0.2], [0.4, 0.1]], 50)
    """
    return _convert(s_params, "s", "abcd", z0)


def tparameters(s_params, z0=50):
    """Chain scattering (T) parameters of an even-port network given by S-parameters.

    Example: tparameters([[0.1, 0.2], [0.4, 0.1]], 50)
    """
    return _convert(s_params, "s", "t", z0)


def _two_port_stack(s_params, z0):
    a = number(s_params, "S-parameters")
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[:2] != (2, 2):
        raise ValueError("S-parameters must describe a two-port (2x2 or 2x2xN)")
    return a


def s2rlgc(s_params, length, freq, z0=50):
    """Per-unit-length R, L, G, C of a uniform line from its two-port S-parameters sampled at freq.

    The line is described by ABCD data: gamma = acosh(A)/length, Zc = sqrt(B/C), series Z = gamma*Zc and shunt Y = gamma/Zc.
    Returns the tuple (R, L, G, C). The phase of one sample must stay below 180 degrees for the result to be unique.

    Example: s2rlgc(rlgc2s(0.1, 2.5e-7, 1e-5, 1e-10, 0.05, [1e8, 1e9], 50), 0.05, [1e8, 1e9], 50)
    """
    a = _two_port_stack(s_params, z0)
    d = scalar(positive(length, "length"), "length")
    f = positive(freq, "freq").reshape(-1)
    if f.size != a.shape[2]:
        raise ValueError("freq must have one entry per S-parameter sample")
    abcd = _convert(a, "s", "abcd", z0)
    if abcd.ndim == 2:
        abcd = abcd[:, :, None]
    ca, cb, cc = abcd[0, 0], abcd[0, 1], abcd[1, 0]
    zc = np.sqrt(cb / cc)
    gamma = np.arccosh(ca.astype(complex)) / d
    flip = np.real(gamma) < 0
    gamma = np.where(flip, -gamma, gamma)
    zc = np.where(np.real(zc) < 0, -zc, zc)
    z, y = gamma * zc, gamma / zc
    w = 2 * np.pi * f
    return z.real, z.imag / w, y.real, y.imag / w


def snp2smp(s_params, z0=50, ports=None, newz0=None):
    """Reduce an N-port to the listed ports (one-based, in the given order); dropped ports are terminated with z0.

    newz0 renormalizes the reduced S-parameters to a new real reference impedance.

    Example: snp2smp([[0.1, 0.2, 0.3], [0.2, 0.1, 0.4], [0.3, 0.4, 0.1]], 50, [1, 3])
    """
    a = number(s_params, "S-parameters")
    if a.ndim not in (2, 3) or a.shape[0] != a.shape[1]:
        raise ValueError("S-parameters must be a square matrix or a stack on the third axis")
    n = a.shape[0]
    idx = list(range(n)) if ports is None else [int(p) - 1 for p in real(ports, "ports").reshape(-1)]
    if len(set(idx)) != len(idx) or not idx or any(i < 0 or i >= n for i in idx):
        raise ValueError("ports must be distinct one-based port numbers within the network")
    out = a[np.ix_(idx, idx)]
    ref = scalar(positive(z0, "z0"), "z0")
    if newz0 is not None:
        new = scalar(positive(newz0, "newz0"), "newz0")
        if new != ref:
            out = _convert(out, "s", "s", ref, new)
    return out


def rfinterp1(freq, data, newfreq, method="linear"):
    """Interpolate sampled network data (vector, or matrix stack on the last axis) at new frequencies.

    method is 'linear' (real and imaginary parts separately) or 'nearest'. New frequencies must lie inside the sampled range.

    Example: rfinterp1([1e9, 2e9, 3e9], [1, 0.5 + 0.5j, 0], [1.5e9, 2.5e9])
    """
    f = real(freq, "freq").reshape(-1)
    if f.size < 2 or np.any(np.diff(f) <= 0):
        raise ValueError("freq must be strictly increasing with at least two samples")
    x = number(data, "data")
    if x.shape[-1] != f.size:
        raise ValueError("data must have one sample per frequency along its last axis")
    nf = real(newfreq, "newfreq").reshape(-1)
    if nf.size == 0 or nf.min() < f[0] or nf.max() > f[-1]:
        raise ValueError("newfreq must lie within the sampled frequency range")
    key = str(method).lower()
    if key not in ("linear", "nearest"):
        raise ValueError("method must be 'linear' or 'nearest'")
    flat = x.reshape(-1, f.size)
    out = np.empty((flat.shape[0], nf.size), dtype=complex)
    for i, row in enumerate(flat):
        if key == "linear":
            out[i] = np.interp(nf, f, row.real) + 1j * np.interp(nf, f, row.imag)
        else:
            out[i] = row[np.abs(nf[:, None] - f[None, :]).argmin(axis=1)]
    out = out.reshape(x.shape[:-1] + (nf.size,))
    return out if np.iscomplexobj(x) else out.real


# ---------------------------------------------------------------- cascade budget

def rfbudget(gain, nf=None, oip3=None, inputpower=-30, bandwidth=1e6, temperature=290):
    """Cascade budget of RF stages: cumulative gain, noise figure, output IP3, power levels and output SNR.

    gain, nf and oip3 are per-stage vectors in dB (nf and oip3 optional; missing oip3 means ideal); inputpower in dBm,
    bandwidth in Hz, temperature in kelvin. Returns a dict with per-stage cumulative values and the final summary.

    Example: rfbudget([20, -3, 15], [2, 3, 5], [30, 100, 25], -60, 1e6)
    """
    g = real(gain, "gain").reshape(-1)
    n = g.size
    if n == 0:
        raise ValueError("gain must contain at least one stage")
    f_db = np.zeros(n) if nf is None else real(nf, "nf").reshape(-1)
    if f_db.size != n or np.any(f_db < 0):
        raise ValueError("nf must be nonnegative with one entry per stage")
    ip3 = np.full(n, np.inf) if oip3 is None else real(oip3, "oip3").reshape(-1)
    if ip3.size != n:
        raise ValueError("oip3 must have one entry per stage")
    bw = scalar(positive(bandwidth, "bandwidth"), "bandwidth")
    temp = scalar(positive(temperature, "temperature"), "temperature")
    pin = scalar(inputpower, "inputpower")
    glin = 10 ** (g / 10)
    flin = 10 ** (f_db / 10)
    cum_g = np.cumprod(glin)
    pre = np.concatenate(([1.0], cum_g[:-1]))
    cum_f = np.cumsum((flin - 1) / pre) + 1
    cum_ip3 = np.empty(n)
    lin_ip3 = 10 ** (ip3 / 10)  # inf for an ideal stage
    for k in range(n):
        gain_after = cum_g[k] / cum_g[: k + 1]
        total = np.sum(1.0 / (lin_ip3[: k + 1] * gain_after))
        cum_ip3[k] = np.inf if total == 0 else 1.0 / total
    k_b = 1.380649e-23
    noise_dbm = 10 * np.log10(k_b * temp * bw * 1e3)
    out_power = pin + 10 * np.log10(cum_g)
    cum_nf = 10 * np.log10(cum_f)
    snr_out = pin - (noise_dbm + cum_nf)
    with np.errstate(divide="ignore"):
        cum_oip3 = 10 * np.log10(cum_ip3)
    return {
        "OutputPower": out_power, "CumulativeGain": 10 * np.log10(cum_g), "CumulativeNoiseFigure": cum_nf,
        "CumulativeOIP3": cum_oip3, "NoiseFloor": noise_dbm + cum_nf + 10 * np.log10(cum_g),
        "SNR": snr_out, "OutputPowerFinal": float(out_power[-1]), "GainFinal": float(10 * np.log10(cum_g[-1])),
        "NoiseFigureFinal": float(cum_nf[-1]), "SNRFinal": float(snr_out[-1]),
    }


# ---------------------------------------------------------------- transmission line geometry

def _line(z0, vp, eps_eff, l_pul, c_pul, freq, length, extra=None):
    out = {"Z0": float(z0), "PhaseVelocity": float(vp), "EffectivePermittivity": float(eps_eff),
           "InductancePerMetre": float(l_pul), "CapacitancePerMetre": float(c_pul)}
    if extra:
        out.update({k: float(v) for k, v in extra.items()})
    if length is not None:
        d = scalar(positive(length, "length"), "length")
        out["Delay"] = d / vp
        if freq is not None:
            out["ElectricalLengthDegrees"] = 360.0 * scalar(positive(freq, "freq"), "freq") * d / vp
    return out


def txlineCoaxial(innerradius, outerradius, epsilonr=1.0, losstangent=0.0, freq=None, length=None):
    """Lossless-conductor data of an air or dielectric filled coaxial line (radii in metres).

    Returns a dict with Z0, PhaseVelocity, per-metre L and C, and (if length is given) Delay and, with freq,
    ElectricalLengthDegrees. A nonzero losstangent together with freq adds DielectricLossPerMetre in nepers per metre.

    Example: txlineCoaxial(0.455e-3, 1.5e-3, 2.1, 0.0, 1e9, 0.1)
    """
    a = scalar(positive(innerradius, "innerradius"), "innerradius")
    b = scalar(positive(outerradius, "outerradius"), "outerradius")
    er = scalar(positive(epsilonr, "epsilonr"), "epsilonr")
    tand = scalar(losstangent, "losstangent")
    if b <= a:
        raise ValueError("outerradius must exceed innerradius")
    if tand < 0:
        raise ValueError("losstangent must be nonnegative")
    ln = math.log(b / a)
    l_pul, c_pul = _MU0 / (2 * math.pi) * ln, 2 * math.pi * _EPS0 * er / ln
    z0 = _ETA0 / (2 * math.pi * math.sqrt(er)) * ln
    vp = _C / math.sqrt(er)
    extra = None
    if freq is not None and tand:
        w = 2 * math.pi * scalar(positive(freq, "freq"), "freq")
        extra = {"DielectricLossPerMetre": 0.5 * w * c_pul * tand * z0}
    return _line(z0, vp, er, l_pul, c_pul, freq, length, extra)


def txlineMicrostrip(width, height, epsilonr, freq=None, length=None):
    """Quasi-static microstrip data (zero thickness) with the Hammerstad closed forms; width and substrate height in metres.

    Returns a dict with Z0, EffectivePermittivity, PhaseVelocity, per-metre L and C and optional Delay / ElectricalLengthDegrees.

    Example: txlineMicrostrip(3.0e-3, 1.6e-3, 4.4, 2.4e9, 0.05)
    """
    u = scalar(positive(width, "width"), "width") / scalar(positive(height, "height"), "height")
    er = scalar(epsilonr, "epsilonr")
    if er < 1:
        raise ValueError("epsilonr must be at least 1")
    eff = (er + 1) / 2 + (er - 1) / 2 / math.sqrt(1 + 12 / u)
    if u <= 1:
        z0 = _ETA0 / (2 * math.pi * math.sqrt(eff)) * math.log(8 / u + u / 4)
    else:
        z0 = _ETA0 / (math.sqrt(eff) * (u + 1.393 + 0.667 * math.log(u + 1.444)))
    vp = _C / math.sqrt(eff)
    return _line(z0, vp, eff, z0 / vp, 1 / (z0 * vp), freq, length)


def numeric_rf_m34_groups():
    return {
        "RF network parameters (M34)": (zparameters, yparameters, hparameters, abcdparameters, tparameters,
                                        s2rlgc, snp2smp, rfinterp1, rfbudget),
        "Transmission lines (M34)": (txlineCoaxial, txlineMicrostrip),
    }
