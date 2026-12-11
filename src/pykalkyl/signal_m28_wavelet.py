"""M28 wavelet commands: biorthogonal spline filters, denoising and compression helpers."""

from math import comb
import re

import numpy as np

from .signal_m28_util import _outputs, _real_vector, _scalar, _whole
from .wavelet import wavedec, waverec, wfilters, wmaxlev, wthresh
from .wavelet_coefficient_tools_m22 import thselect
from .wavelet_image import dwt2


def _bior_pair(name, label):
    match = re.fullmatch(r"(?:bior|rbio)(\d)\.(\d)", name.lower()) if isinstance(name, str) else None
    if match is None:
        raise ValueError(f"{label} needs a name such as 'bior2.2'")
    nr, nd = int(match.group(1)), int(match.group(2))
    if nr not in (1, 2, 3) or nd < 1 or (nr + nd) % 2:
        raise ValueError("Supported spline biorthogonal wavelets: bior1.1/1.3/1.5, 2.2/2.4/2.6/2.8, 3.1/3.3/3.5/3.7/3.9")
    k = (nr + nd) // 2
    spline = np.array([comb(nr, i) for i in range(nr + 1)], dtype=float) / 2**nr
    dual = np.array([comb(nd, i) for i in range(nd + 1)], dtype=float) / 2**nd
    q = np.zeros(2 * k - 1)
    for j in range(k):  # Q(z) = sum_j C(k-1+j, j) y^j with y = (2 - z - 1/z)/4
        term = np.array([1.0])
        for _ in range(j):
            term = np.convolve(term, [-.25, .5, -.25])
        q[k - 1 - j:k + j] += comb(k - 1 + j, j) * term
    dual = np.convolve(dual, q)
    length = max(spline.size, dual.size)
    length += length % 2

    def pad(v, ceil_lead):
        extra = length - v.size
        lead = (extra + 1) // 2 if ceil_lead else extra // 2
        out = np.zeros(length)
        out[lead:lead + v.size] = v
        return out

    return pad(spline, False), pad(dual, True)  # reconstruction (sum 1), decomposition (sum 1)


def biorwavf(wname):
    """Biorthogonal spline scaling filters [Rf, Df] (reconstruction, decomposition), sum one.

    Supports the spline families bior1.1/1.3/1.5, 2.2/2.4/2.6/2.8 and 3.1/3.3/3.5/3.7/3.9.

    Example: biorwavf('bior2.2')
    """
    rec, dec = _bior_pair(wname, "biorwavf")
    return rec.reshape(1, -1), dec.reshape(1, -1)


def rbiowavf(wname):
    """Reversed biorthogonal spline scaling filters [Rf, Df], sum one.

    rbioNr.Nd swaps the reconstruction and decomposition roles of biorNr.Nd.

    Example: rbiowavf('rbio2.2')
    """
    if not isinstance(wname, str) or not wname.lower().startswith("rbio"):
        raise ValueError("rbiowavf needs a name such as 'rbio2.2'")
    rec, dec = _bior_pair(wname, "rbiowavf")
    return dec.reshape(1, -1), rec.reshape(1, -1)


def ddencmp(in1, in2, x, *, nargout=3):
    """Default denoising threshold, soft/hard flag and keep-approximation flag.

    Supports ddencmp('den', 'wv', x) for 1-D or 2-D x: universal threshold from a level-1 Haar
    noise estimate, hard thresholding, approximation kept. Returns [thr, sorh, keepapp].

    Example: ddencmp('den', 'wv', [1, 2, 8, 3, 1, 2, 7, 2, 0, 1, 4, 2], nargout=3)
    """
    if in1 != "den" or in2 != "wv":
        raise ValueError("Only ddencmp('den', 'wv', x) is supported")
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 2 and 1 not in arr.shape:
        detail = np.asarray(dwt2(arr, "haar")[3])
    else:
        c, l = wavedec(arr.ravel(), 1, "haar")
        detail = c[l[0]:l[0] + l[1]]
    sigma = np.median(np.abs(detail - np.median(detail))) / 0.6745
    thr = float(sigma * np.sqrt(2 * np.log(arr.size)))
    return _outputs(nargout, thr, "h", 1)


def wdencmp(o, x, wname, n, thr, sorh, keepapp=0, *, nargout=1):
    """Wavelet denoising/compression of a vector with global or level-dependent thresholds.

    o is 'gbl' (scalar thr) or 'lvd' (thr(i) for the level-i detail, i=1 finest); sorh 's'/'h';
    keepapp=1 leaves approximations unthresholded ('lvd' never thresholds them). Returns
    [xc, cxc, lxc, perf0, perfl2].

    Example: wdencmp('gbl', [1, 2, 8, 3, 1, 2, 7, 2], 'haar', 2, 1.5, 's', 1, nargout=5)
    """
    data = _real_vector(x, "x")
    level = _whole(n, 1, "n")
    c, l = wavedec(data, level, wname)
    sizes = [int(v) for v in l]
    parts = np.split(c, np.cumsum(sizes[:-2]))
    if o == "gbl":
        t = [_scalar(thr, "thr")] * level
    elif o == "lvd":
        t = np.atleast_1d(np.asarray(thr, dtype=float)).ravel()
        if t.size != level:
            raise ValueError("thr must have one entry per level for 'lvd'")
    else:
        raise ValueError("o must be 'gbl' or 'lvd'")
    out = [parts[0] if (o == "lvd" or keepapp) else wthresh(parts[0], sorh, t[0])]
    for i in range(1, level + 1):
        out.append(wthresh(parts[i], sorh, t[level - i]))
    cxc = np.concatenate(out)
    xc = np.asarray(waverec(cxc, l, wname)).ravel()
    perf0 = 100 * np.sum(cxc == 0) / cxc.size
    perfl2 = 100 * np.sum(cxc**2) / np.sum(c**2) if np.sum(c**2) else 100.0
    return _outputs(nargout, xc, cxc, l, float(perf0), float(perfl2))


def wdenoise(x, level=None, *, Wavelet="sym4", DenoisingMethod="UniversalThreshold",
             ThresholdRule="Soft", NoiseEstimate="LevelIndependent"):
    """Denoise a vector by thresholding decimated DWT details (periodized extension).

    DenoisingMethod: UniversalThreshold (default; Bayes is not implemented), SURE
    or Minimax. ThresholdRule Soft/Hard; NoiseEstimate LevelIndependent/LevelDependent.

    Example: wdenoise([1, 2, 8, 3, 1, 2, 7, 2, 0, 1, 4, 2, 3, 1, 2, 2], 2, Wavelet='haar')
    """
    data = _real_vector(x, "x")
    maximum = wmaxlev(data.size, Wavelet)
    lev = maximum if level is None else _whole(level, 1, "level")
    if lev > maximum or maximum < 1:
        raise ValueError(f"level must be between 1 and {maximum}")
    method = str(DenoisingMethod).lower()
    if method not in ("universalthreshold", "sure", "minimax"):
        raise ValueError("DenoisingMethod must be UniversalThreshold, SURE or Minimax")
    rule = {"soft": "s", "hard": "h"}.get(str(ThresholdRule).lower())
    estimate = str(NoiseEstimate).lower()
    if rule is None or estimate not in ("levelindependent", "leveldependent"):
        raise ValueError("ThresholdRule must be Soft or Hard; NoiseEstimate LevelIndependent or LevelDependent")
    c, l = wavedec(data, lev, Wavelet, mode="per")
    sizes = [int(v) for v in l]
    parts = np.split(c, np.cumsum(sizes[:-2]))
    mad = lambda v: np.median(np.abs(v)) / 0.6745
    finest = mad(parts[lev])
    out = [parts[0]]
    for i in range(1, lev + 1):
        d = parts[i]
        sigma = finest if estimate == "levelindependent" else mad(d)
        if sigma == 0:
            out.append(d)
            continue
        if method == "universalthreshold":
            t = sigma * np.sqrt(2 * np.log(data.size))
        elif method == "sure":
            t = sigma * thselect(d / sigma, "rigrsure")
        else:
            t = sigma * thselect(d / sigma, "minimaxi")
        out.append(wthresh(d, rule, t))
    return np.asarray(waverec(np.concatenate(out), l, Wavelet, mode="per")).ravel()


def modwtvar(wtcfs, wfilter="sym4", *args):
    """Wavelet variance per scale from MODWT coefficient rows (detail levels only).

    Options: 'biased' (default, mean of squares) or 'unbiased' (boundary coefficients removed).
    wtcfs is the (levels+1)-by-N array from modwt; the last (scaling) row is ignored.

    Example: modwtvar(modwt(sin(linspace(0, 20, 64)), 'haar', 3), 'haar')
    """
    w = np.asarray(wtcfs, dtype=float)
    if w.ndim != 2 or w.shape[0] < 2:
        raise ValueError("wtcfs must be a (levels+1)-by-N matrix from modwt")
    kind = "biased"
    for option in args:
        if str(option).lower() not in ("biased", "unbiased"):
            raise ValueError("Option must be 'biased' or 'unbiased'")
        kind = str(option).lower()
    length = len(wfilters(wfilter, "d")[0])
    n = w.shape[1]
    result = []
    for j, row in enumerate(w[:-1], start=1):
        if kind == "biased":
            result.append(np.mean(row**2))
        else:
            lj = (2**j - 1) * (length - 1) + 1
            if n - lj + 1 <= 0:
                raise ValueError("Signal too short for the unbiased estimator at this level")
            result.append(np.mean(row[lj - 1:] ** 2))
    return np.array(result)


def measerr(x, xapp, bps=8, *, nargout=4):
    """Approximation quality metrics [PSNR, MSE, MAXERR, L2RAT].

    PSNR = 20*log10((2^bps-1)/sqrt(MSE)) with bps defaulting to 8; MAXERR is the largest squared
    deviation and L2RAT the squared-norm ratio of xapp to x.

    Example: measerr([1, 2, 3, 4], [1, 2, 3, 5], nargout=4)
    """
    a, b = np.asarray(x, dtype=float), np.asarray(xapp, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("x and xapp must have the same nonempty size")
    bits = _whole(bps, 1, "bps")
    d = np.abs(a - b) ** 2
    mse = float(np.sum(d) / a.size)
    psnr = float("inf") if mse == 0 else float(20 * np.log10((2**bits - 1) / np.sqrt(mse)))
    denom = float(np.sum(a**2))
    return _outputs(nargout, psnr, mse, float(d.max()), float(np.sum(b**2) / denom) if denom else float("inf"))


def depo2ind(order, depo):
    """Convert [depth position] tree node pairs to node indices (root = 0).

    Index = (order^depth - 1)/(order - 1) + position for a full tree of the given order.

    Example: depo2ind(2, [[0, 0], [1, 1], [2, 3]])
    """
    q = _whole(order, 2, "order")
    d = np.atleast_2d(np.asarray(depo))
    if d.ndim != 2 or d.shape[1] != 2 or d.dtype.kind not in "iuf" or np.any(d != np.floor(d)) or np.any(d < 0):
        raise ValueError("depo must be an N-by-2 array of nonnegative [depth position] pairs")
    d = d.astype(int)
    if np.any(d[:, 1] >= q ** d[:, 0]):
        raise ValueError("position out of range for its depth")
    return ((q ** d[:, 0] - 1) // (q - 1) + d[:, 1]).reshape(-1, 1)


def ind2depo(order, ind):
    """Convert tree node indices (root = 0) to [depth position] pairs.

    Inverse of depo2ind.

    Example: ind2depo(2, [0, 1, 2, 3, 6])
    """
    q = _whole(order, 2, "order")
    idx = np.asarray(ind)
    if idx.dtype.kind not in "iuf" or np.any(idx != np.floor(idx)) or np.any(idx < 0):
        raise ValueError("ind must contain nonnegative integers")
    rows = []
    for i in idx.astype(int).ravel():
        depth = 0
        while (q ** (depth + 1) - 1) // (q - 1) <= i:
            depth += 1
        rows.append((depth, i - (q ** depth - 1) // (q - 1)))
    return np.array(rows, dtype=int).reshape(-1, 2)
