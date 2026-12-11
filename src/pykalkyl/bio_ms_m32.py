"""Mass-spectrum processing and expression-array helpers (bioinformatics, M32)."""

import numpy as np
from scipy import interpolate, signal, stats


def _finite(value, label, ndim=None):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must contain finite real numbers")
    a = a.astype(float)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{label} must be a {'vector' if ndim == 1 else 'matrix'}")
    return a


def _spectrum(mz, y):
    x = _finite(mz, "m/z", 1)
    v = _finite(y, "Intensities")
    if v.ndim not in (1, 2) or v.shape[0] != x.size:
        raise ValueError("Intensities must have one row per m/z value")
    if x.size < 3 or np.any(np.diff(x) <= 0):
        raise ValueError("m/z must be strictly increasing with at least three points")
    return x, v


def _auc(x, y, lo_q, hi_q, limits):
    keep = (x >= limits[0]) & (x <= limits[1])
    xs, ys = x[keep], y[keep]
    if xs.size < 2:
        raise ValueError("Limits leave fewer than two points")
    lo, hi = np.quantile(ys, lo_q), np.quantile(ys, hi_q)
    mask = (ys >= lo) & (ys <= hi)
    dx = np.gradient(xs)
    return float(np.sum(ys[mask] * dx[mask]))


def msnorm(mz, intensities, *, Quantile=(0, 1), Limits=None, Max=None):
    """Rescale each spectrum so its area under the curve equals the mean area across spectra; returns (matrix, params).

    Quantile selects the intensity band used for the area, Limits the m/z range, Max rescales the global peak.
    Approximation of the reference algorithm.

    Example: msnorm([1, 2, 3, 4, 5], [[1, 2], [2, 4], [3, 6], [2, 4], [1, 2]])
    """
    x, y = _spectrum(mz, intensities)
    two = y.ndim == 2
    y2 = y if two else y[:, None]
    q = np.atleast_1d(np.asarray(Quantile, dtype=float))
    q = np.array([q[0], 1.0]) if q.size == 1 else q
    if q.size != 2 or not (0 <= q[0] <= q[1] <= 1):
        raise ValueError("Quantile must be a scalar or [low high] within [0, 1]")
    lim = (x[0], x[-1]) if Limits is None else tuple(float(v) for v in Limits)
    if len(lim) != 2 or lim[0] >= lim[1]:
        raise ValueError("Limits must be [low high] with low < high")
    areas = np.array([_auc(x, y2[:, k], q[0], q[1], lim) for k in range(y2.shape[1])])
    if np.any(areas <= 0):
        raise ValueError("A spectrum has zero area in the selected band")
    ref = float(np.mean(areas))
    out = y2 * (ref / areas)
    if Max is not None:
        out = out * (float(Max) / out.max())
    return (out if two else out[:, 0]), {"Scale": ref / areas, "Reference": ref}


def msresample(mz, intensities, n, *, Range=None, Uniform=False):
    """Linear resampling of a spectrum to n points over Range; Uniform=False spaces points evenly in sqrt(m/z).

    Returns (new m/z, new intensities).

    Example: msresample([1, 2, 3, 4], [0, 1, 0, 1], 7, Uniform=True)
    """
    x, y = _spectrum(mz, intensities) if np.asarray(mz).size >= 3 else (None, None)
    if x is None:
        raise ValueError("m/z must be strictly increasing with at least three points")
    if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 2:
        raise ValueError("n must be an integer of at least 2")
    lo, hi = (x[0], x[-1]) if Range is None else (float(Range[0]), float(Range[1]))
    if not lo < hi or lo < x[0] - 1e-12 or hi > x[-1] + 1e-12:
        raise ValueError("Range must lie inside the m/z span")
    if Uniform:
        grid = np.linspace(lo, hi, int(n))
    else:
        if lo < 0:
            raise ValueError("Non-uniform grid needs non-negative m/z")
        grid = np.linspace(np.sqrt(lo), np.sqrt(hi), int(n)) ** 2
    if y.ndim == 1:
        return grid, np.interp(grid, x, y)
    return grid, np.column_stack([np.interp(grid, x, y[:, k]) for k in range(y.shape[1])])


def msbackadj(mz, intensities, *, WindowSize=200, StepSize=200, QuantileValue=0.1):
    """Subtract a baseline made from a low quantile of windowed intensities, joined by a monotone cubic curve.

    Windows are in m/z units. Approximation.

    Example: msbackadj([1, 2, 3, 4, 5, 6], [2, 3, 2, 3, 2, 3], WindowSize=3, StepSize=3)
    """
    x, y = _spectrum(mz, intensities)
    if WindowSize <= 0 or StepSize <= 0 or not 0 <= QuantileValue <= 1:
        raise ValueError("WindowSize and StepSize must be positive and QuantileValue within [0, 1]")
    two = y.ndim == 2
    y2 = y if two else y[:, None]
    centres = np.arange(x[0], x[-1] + StepSize, StepSize)
    out = np.empty_like(y2)
    for k in range(y2.shape[1]):
        cs, bs = [], []
        for c in centres:
            m = (x >= c - WindowSize / 2) & (x <= c + WindowSize / 2)
            if m.any():
                cs.append(c)
                bs.append(np.quantile(y2[m, k], QuantileValue))
        if len(cs) == 1:
            base = np.full(x.size, bs[0])
        else:
            base = interpolate.PchipInterpolator(cs, bs, extrapolate=True)(x)
        out[:, k] = y2[:, k] - base
    return out if two else out[:, 0]


def mspeaks(mz, intensities, *, HeightFilter=0.0, Smooth=0):
    """Local maxima of a spectrum as an n x 2 array [m/z, height], filtered by minimum height.

    Smooth applies a moving average of that many points first. Approximation (no noise model).

    Example: mspeaks([1, 2, 3, 4, 5], [0, 3, 1, 4, 0])
    """
    x, y = _spectrum(mz, intensities)
    if y.ndim != 1:
        raise ValueError("Intensities must be a vector")
    s = y
    if Smooth and int(Smooth) > 1:
        s = np.convolve(y, np.ones(int(Smooth)) / int(Smooth), mode="same")
    idx, _ = signal.find_peaks(s, height=float(HeightFilter))
    return np.column_stack([x[idx], y[idx]]) if idx.size else np.zeros((0, 2))


def _local_fit(x, y, span, degree, weights=None):
    n = x.size
    half = span // 2
    out = np.empty(n)
    for i in range(n):
        lo = min(max(i - half, 0), n - span)
        xs, ys = x[lo:lo + span], y[lo:lo + span]
        scale = max(np.abs(xs - x[i]).max(), 1e-300)
        w = np.ones(span) if weights is None else (1 - np.minimum(np.abs(xs - x[i]) / (scale * 1.0000001), 1) ** 3) ** 3
        out[i] = np.polyval(np.polyfit(xs - x[i], ys, degree, w=np.sqrt(w)), 0.0)
    return out


def _smoothing(mz, y, span, degree, label, weighted):
    x, v = _spectrum(mz, y)
    if v.ndim != 1:
        raise ValueError("Intensities must be a vector")
    if isinstance(span, (bool, np.bool_)) or int(span) != span or span <= degree or span > x.size:
        raise ValueError(f"{label} must be an integer greater than the degree and at most the number of points")
    return _local_fit(x, v, int(span), degree, True if weighted else None)


def mslowess(mz, intensities, *, Span=10):
    """Locally weighted linear smoothing (tricube weights) over a window of Span points.

    Single pass, no robust iterations.

    Example: mslowess([1, 2, 3, 4, 5, 6], [1, 3, 2, 5, 4, 6], Span=4)
    """
    return _smoothing(mz, intensities, Span, 1, "Span", True)


def mssgolay(mz, intensities, *, Span=15, Degree=2):
    """Savitzky-Golay style smoothing: unweighted local polynomial fit of the given degree over Span points.

    Uses actual m/z spacing; edge windows are shifted inward.

    Example: mssgolay([1, 2, 3, 4, 5, 6, 7], [1, 3, 2, 5, 4, 6, 5], Span=5, Degree=2)
    """
    if isinstance(Degree, (bool, np.bool_)) or int(Degree) != Degree or Degree < 0:
        raise ValueError("Degree must be a non-negative integer")
    return _smoothing(mz, intensities, Span, int(Degree), "Span", False)


def quantilenorm(data):
    """Force every column of a matrix to the same distribution (mean of sorted columns); ties share an averaged value.

    Example: quantilenorm([[5, 4, 3], [2, 1, 4], [3, 4, 6], [4, 2, 8]])
    """
    a = _finite(data, "Data", 2)
    ref = np.sort(a, axis=0).mean(axis=1)
    out = np.empty_like(a)
    for k in range(a.shape[1]):
        ranks = stats.rankdata(a[:, k], method="average")
        pos = ranks - 1
        lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
        out[:, k] = 0.5 * (ref[lo] + ref[hi])
    return out


def knnimpute(data, k=1):
    """Fill NaN entries of a matrix (rows are genes) with the inverse-distance weighted mean of the k closest rows.

    Distance is the root mean square difference over jointly observed columns.

    Example: knnimpute([[1, 2, 3], [1, float("nan"), 3], [9, 9, 9]], 1)
    """
    a = np.asarray(data, dtype=float)
    if a.ndim != 2 or np.any(np.isinf(a)):
        raise ValueError("Data must be a numeric matrix without infinities")
    if isinstance(k, (bool, np.bool_)) or int(k) != k or k < 1:
        raise ValueError("k must be a positive integer")
    out = a.copy()
    obs = ~np.isnan(a)
    for i in np.where(~obs.all(axis=1))[0]:
        dist = np.full(a.shape[0], np.inf)
        for j in range(a.shape[0]):
            if j == i:
                continue
            both = obs[i] & obs[j]
            if both.any():
                dist[j] = np.sqrt(np.mean((a[i, both] - a[j, both]) ** 2))
        for c in np.where(~obs[i])[0]:
            cand = np.where(obs[:, c] & np.isfinite(dist))[0]
            if cand.size == 0:
                raise ValueError("No donor row available to impute a missing value")
            near = cand[np.argsort(dist[cand], kind="stable")[:int(k)]]
            w = 1.0 / np.maximum(dist[near], 1e-12)
            out[i, c] = float(np.sum(w * a[near, c]) / w.sum())
    return out


def _filter(data, stat, Percentile, AbsValue):
    a = _finite(data, "Data", 2)
    s = stat(a)
    if AbsValue is not None:
        thr = float(AbsValue)
    else:
        if not 0 <= Percentile <= 100:
            raise ValueError("Percentile must lie in [0, 100]")
        thr = np.percentile(s, Percentile)
    mask = s > thr
    return mask, a[mask]


def genevarfilter(data, *, Percentile=10, AbsValue=None):
    """Keep rows whose variance across columns exceeds the percentile (or absolute) threshold: returns (mask, filtered).

    Example: genevarfilter([[1, 1, 1], [1, 5, 9], [2, 3, 4]], Percentile=40)
    """
    return _filter(data, lambda a: np.var(a, axis=1, ddof=1), Percentile, AbsValue)


def genelowvalfilter(data, *, Percentile=10, AbsValue=None):
    """Keep rows whose maximum across columns exceeds the percentile (or absolute) threshold: returns (mask, filtered).

    Example: genelowvalfilter([[1, 1, 1], [1, 5, 9], [2, 3, 4]], AbsValue=2)
    """
    return _filter(data, lambda a: a.max(axis=1), Percentile, AbsValue)


def generangefilter(data, *, Percentile=10, AbsValue=None):
    """Keep rows whose range (max minus min) exceeds the percentile (or absolute) threshold: returns (mask, filtered).

    Example: generangefilter([[1, 1, 1], [1, 5, 9], [2, 3, 4]], AbsValue=1.5)
    """
    return _filter(data, lambda a: a.max(axis=1) - a.min(axis=1), Percentile, AbsValue)


def mafdr(pvalues, *, BHFDR=False, Lambda=0.5):
    """False discovery rate adjustment of p-values: returns (FDR, q-values, pi0).

    BHFDR uses Benjamini-Hochberg; otherwise Storey's estimate with a single lambda (approximation).

    Example: mafdr([0.01, 0.02, 0.03, 0.5], BHFDR=True)
    """
    p = _finite(pvalues, "P-values", 1)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("P-values must lie in [0, 1]")
    n = p.size
    pi0 = 1.0 if BHFDR else float(min(1.0, np.mean(p > Lambda) / (1 - Lambda)))
    if not 0 <= Lambda < 1:
        raise ValueError("Lambda must lie in [0, 1)")
    order = np.argsort(p, kind="stable")
    raw = pi0 * n * p[order] / np.arange(1, n + 1)
    q = np.minimum.accumulate(raw[::-1])[::-1].clip(max=1.0)
    out = np.empty(n)
    out[order] = q
    return out, out.copy(), pi0


def numeric_bio_ms_functions():
    return (msnorm, msresample, msbackadj, mspeaks, mslowess, mssgolay, quantilenorm, knnimpute, genevarfilter,
            genelowvalfilter, generangefilter, mafdr)
