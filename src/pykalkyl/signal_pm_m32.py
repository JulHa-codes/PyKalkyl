"""Predictive-maintenance helpers: fault frequency bands, vibration units, distribution distances."""

import numpy as np

from .signal_m28_util import _real_vector, _scalar


def _bands(centres, labels, groups, width, harmonics, domain, fr):
    centres = np.asarray(centres, float)
    half = width / 2
    fb = np.column_stack((centres - half, centres + half))
    if domain == "order":
        fb, centres = fb / fr, centres / fr
    return fb, {"Centers": centres, "Labels": labels, "FaultGroups": np.asarray(groups, dtype=float)}


def _opts(FR, Harmonics, Sidebands, Width, Domain):
    fr = _scalar(FR, "FR")
    if fr <= 0:
        raise ValueError("FR must be positive")
    harm = _real_vector(Harmonics, "Harmonics")
    side = _real_vector(Sidebands, "Sidebands")
    if np.any(harm < 1) or np.any(harm != np.round(harm)) or np.any(side < 0) or np.any(side != np.round(side)):
        raise ValueError("Harmonics must be positive integers and Sidebands nonnegative integers")
    width = 0.1 * fr if Width is None else _scalar(Width, "Width")
    if width <= 0:
        raise ValueError("Width must be positive")
    dom = str(Domain).lower()
    if dom not in ("frequency", "order"):
        raise ValueError("Domain must be 'frequency' or 'order'")
    return fr, harm.astype(int), side.astype(int), width, dom


def bearingFaultBands(FR, NB, DB, DP, beta, *, Harmonics=(1,), Sidebands=(0,), Width=None, Domain="frequency"):
    """Bearing defect bands; returns (FB, info) with FB an n-by-2 [low, high] matrix.

    FR is the shaft rate, NB the rolling-element count, DB ball and DP pitch diameter, beta the
    contact angle (degrees). Order: BPFO, BPFI, FTF, BSF harmonics; Sidebands (multiples of FR)
    apply to BPFI and BSF. Width defaults to 0.1*FR; Domain='order' divides by FR.

    Example: fb, info = bearingFaultBands(25, 8, 0.02, 0.12, 0, Harmonics=(1, 2))
    """
    fr, harm, side, width, dom = _opts(FR, Harmonics, Sidebands, Width, Domain)
    nb, db, dp = _scalar(NB, "NB"), _scalar(DB, "DB"), _scalar(DP, "DP")
    ang = _scalar(beta, "beta")
    if nb < 1 or db <= 0 or dp <= db:
        raise ValueError("Need NB >= 1 and 0 < DB < DP")
    ratio = db / dp * np.cos(np.deg2rad(ang))
    base = {"BPFO": nb * fr / 2 * (1 - ratio), "BPFI": nb * fr / 2 * (1 + ratio), "FTF": fr / 2 * (1 - ratio),
            "BSF": dp * fr / (2 * db) * (1 - ratio ** 2)}
    centres, labels, groups = [], [], []
    for g, (name, freq) in enumerate(base.items(), 1):
        offsets = [0] if name in ("BPFO", "FTF") else sorted({0} | {int(s) * sg for s in side for sg in (1, -1)})
        for h in harm:
            for o in offsets:
                centres.append(h * freq + o * fr)
                labels.append(f"{h}x{name}" + (f"{o:+d}FR" if o else ""))
                groups.append(g)
    return _bands(centres, labels, groups, width, harm, dom, fr)


def gearMeshFaultBands(FR, NP, NG, *, Harmonics=(1,), Sidebands=(0,), Width=None, Domain="frequency"):
    """Gear mesh bands for a pinion/gear pair; returns (FB, info).

    FR is the pinion shaft rate, NP and NG the tooth counts. Bands: pinion shaft, gear shaft
    (FR*NP/NG) and the mesh frequency FR*NP with its harmonics; sidebands are spaced by the pinion
    rate around the mesh harmonics. Width defaults to 0.1*FR.

    Example: fb, info = gearMeshFaultBands(30, 20, 40, Harmonics=(1, 2), Sidebands=(1,))
    """
    fr, harm, side, width, dom = _opts(FR, Harmonics, Sidebands, Width, Domain)
    npn, ngn = _scalar(NP, "NP"), _scalar(NG, "NG")
    if npn < 1 or ngn < 1:
        raise ValueError("NP and NG must be at least 1")
    centres, labels, groups = [fr, fr * npn / ngn], ["PinionShaft", "GearShaft"], [1, 2]
    offsets = sorted({0} | {int(s) * sg for s in side for sg in (1, -1)})
    for h in harm:
        for o in offsets:
            centres.append(h * fr * npn + o * fr)
            labels.append(f"{h}xGMF" + (f"{o:+d}FR" if o else ""))
            groups.append(3)
    return _bands(centres, labels, groups, width, harm, dom, fr)


def faultBandMetrics(spectrum, f, FB):
    """Per-band spectrum metrics; returns a dict of arrays PeakAmplitude, PeakFrequency, BandPower, TotalBandPower.

    spectrum is a (power) spectrum on frequency grid f; FB is n-by-2 [low, high]. BandPower is the
    trapezoid integral inside a band, TotalBandPower the sum over bands. Empty bands give NaN
    peaks (as JSON null is not allowed, they are reported as 0).

    Example: m = faultBandMetrics(ones(1, 11), linspace(0, 10, 11), [[2, 4], [6, 8]])
    """
    s, freq = _real_vector(spectrum, "spectrum"), _real_vector(f, "f")
    bands = np.atleast_2d(np.asarray(FB, dtype=float))
    if s.size != freq.size or bands.ndim != 2 or bands.shape[1] != 2 or not np.isfinite(bands).all():
        raise ValueError("spectrum and f must match and FB must be n-by-2")
    if np.any(bands[:, 0] >= bands[:, 1]):
        raise ValueError("Each band needs low < high")
    peak, where, power = [], [], []
    for lo, hi in bands:
        mask = (freq >= lo) & (freq <= hi)
        if mask.sum() == 0:
            peak.append(0.0); where.append(0.0); power.append(0.0); continue
        seg, fseg = s[mask], freq[mask]
        peak.append(float(seg.max())); where.append(float(fseg[seg.argmax()]))
        power.append(float(np.trapezoid(seg, fseg)) if seg.size > 1 else 0.0)
    return {"PeakAmplitude": np.array(peak), "PeakFrequency": np.array(where), "BandPower": np.array(power),
            "TotalBandPower": float(np.sum(power))}


_UNITS = {
    "g": ("acc", 9.80665), "m/s^2": ("acc", 1.0), "mm/s^2": ("acc", 1e-3), "in/s^2": ("acc", 0.0254),
    "ft/s^2": ("acc", 0.3048),
    "m/s": ("vel", 1.0), "mm/s": ("vel", 1e-3), "in/s": ("vel", 0.0254), "ft/s": ("vel", 0.3048),
    "m": ("dis", 1.0), "mm": ("dis", 1e-3), "um": ("dis", 1e-6), "in": ("dis", 0.0254), "mil": ("dis", 2.54e-5),
}


def convertVibration(x, from_units, to_units):
    """Scale vibration data between units of the same kind (acceleration, velocity or displacement).

    Units: g, m/s^2, mm/s^2, in/s^2, ft/s^2 | m/s, mm/s, in/s, ft/s | m, mm, um, in, mil.
    Converting between kinds (integration) is not supported.

    Example: convertVibration([1, 2], 'g', 'm/s^2')
    """
    a = np.asarray(x)
    if a.dtype.kind not in "biuf" or not np.isfinite(a).all():
        raise ValueError("x must be finite real numbers")
    try:
        (k1, s1), (k2, s2) = _UNITS[str(from_units)], _UNITS[str(to_units)]
    except KeyError as err:
        raise ValueError(f"Unknown unit {err.args[0]!r}") from None
    if k1 != k2:
        raise ValueError("Units must describe the same quantity")
    out = a.astype(float) * s1 / s2
    return out.item() if out.ndim == 0 else out


def _moments(x, y):
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.ndim > 2 or b.ndim > 2 or a.size < 2 or b.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("x and y need at least two finite samples")
    a, b = (v.reshape(-1, 1) if v.ndim == 1 else v for v in (a, b))
    if a.shape[1] != b.shape[1]:
        raise ValueError("x and y need the same number of columns")
    va, vb = a.var(axis=0, ddof=1), b.var(axis=0, ddof=1)
    if np.any(va <= 0) or np.any(vb <= 0):
        raise ValueError("x and y must not be constant")
    return a.mean(0), b.mean(0), va, vb


def bhattacharyyaDistance(x, y):
    """Bhattacharyya distance between Gaussian fits of x and y (per column; sample variances).

    Example: bhattacharyyaDistance([0, 1, 2, 3], [5, 6, 7, 9])
    """
    ma, mb, va, vb = _moments(x, y)
    d = 0.25 * np.log(0.25 * (va / vb + vb / va + 2)) + 0.25 * (ma - mb) ** 2 / (va + vb)
    return d.item() if d.size == 1 else d


def relativeEntropy(x, y):
    """Kullback-Leibler divergence KL(x || y) between Gaussian fits (per column, in nats).

    Example: relativeEntropy([0, 1, 2, 3], [5, 6, 7, 9])
    """
    ma, mb, va, vb = _moments(x, y)
    d = 0.5 * np.log(vb / va) + (va + (ma - mb) ** 2) / (2 * vb) - 0.5
    return d.item() if d.size == 1 else d


def mcc(T, P):
    """Matthews correlation coefficient of true labels T and predictions P (binary or multiclass); 0 if undefined.

    Example: mcc([1, 1, 0, 0, 1], [1, 0, 0, 0, 1])
    """
    t, p = np.asarray(T).ravel(), np.asarray(P).ravel()
    if t.size == 0 or t.size != p.size:
        raise ValueError("T and P must be nonempty and equally long")
    classes = np.unique(np.concatenate((t, p)))
    conf = np.array([[np.sum((t == a) & (p == b)) for b in classes] for a in classes], dtype=float)
    s, c = conf.sum(), np.trace(conf)
    tk, pk = conf.sum(1), conf.sum(0)
    den = np.sqrt((s ** 2 - pk @ pk) * (s ** 2 - tk @ tk))
    return 0.0 if den == 0 else float((c * s - tk @ pk) / den)
