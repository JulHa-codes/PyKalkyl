"""Predictive-maintenance features: embeddings, entropy, Lyapunov exponent, trends, matrix profile (M28)."""

import numpy as np

from .statistical_learning import _outputs


def _vector(x, name="X"):
    arr = np.asarray(x)
    if arr.dtype.kind not in "biuf" or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite numeric vector")
    arr = arr.astype(float)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a vector")
    return arr


def _int(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer, float, np.floating)) \
            or value != int(value) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def _embed(x, lag, dim):
    rows = len(x) - (dim - 1) * lag
    if rows < 1:
        raise ValueError("The signal is too short for this lag and dimension")
    index = np.arange(rows)[:, None] + lag * np.arange(dim)[None, :]
    return x[index]


def phaseSpaceReconstruction(xv, lag, dim, *, nargout=1):
    """Reconstruct a phase space by time-delay embedding of a signal.

    Row i of XR is [x(i), x(i+lag), ..., x(i+(dim-1)lag)]. Automatic lag and dimension selection is
    not supported. nargout=3 also returns the lag and dimension.

    Example: phaseSpaceReconstruction([1, 2, 3, 4, 5, 6], 1, 3, nargout=3)
    """
    x = _vector(xv, "xv")
    lag, dim = _int(lag, "lag"), _int(dim, "dim")
    return _outputs(nargout, _embed(x, lag, dim), float(lag), float(dim))


def _phi(vectors, radius):
    count = len(vectors)
    total = 0.0
    for i in range(count):
        close = np.max(np.abs(vectors - vectors[i]), axis=1) <= radius
        total += np.log(close.sum() / count)
    return total / count


def approximateEntropy(X, lag, dim, *, Radius=None):
    """Estimate the approximate entropy of a signal for an explicit embedding.

    ApEn = Phi(dim) - Phi(dim+1) with Chebyshev distances and Radius defaulting to 0.2 std(X).
    lag and dim are required (no automatic estimation).

    Example: approximateEntropy([0.1, 0.9, 0.2, 0.8, 0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9], 1, 2)
    """
    x = _vector(X)
    lag, dim = _int(lag, "lag"), _int(dim, "dim")
    radius = 0.2 * float(np.std(x, ddof=1)) if Radius is None else float(np.asarray(Radius).item())
    if radius <= 0:
        raise ValueError("Radius must be positive (the signal may be constant)")
    rows = len(x) - dim * lag
    if rows < 2:
        raise ValueError("The signal is too short for this lag and dimension")
    low = _embed(x, lag, dim)[:rows]
    high = _embed(x, lag, dim + 1)
    return float(_phi(low, radius) - _phi(high, radius))


def _mean_period(x):
    spectrum = np.abs(np.fft.rfft(x - x.mean())) ** 2
    freqs = np.fft.rfftfreq(len(x))
    if spectrum.sum() <= 0:
        return len(x)
    centroid = float((freqs * spectrum).sum() / spectrum.sum())
    return int(np.ceil(1 / centroid)) if centroid > 0 else len(x)


def lyapunovExponent(X, Fs, lag, dim, *, MinSeparation=None, ExpansionRange=(1, 5)):
    """Estimate the largest Lyapunov exponent with Rosenstein's algorithm.

    Nearest neighbors (beyond MinSeparation samples, default the mean period from the spectral
    centroid) are tracked and the slope of the mean log divergence over ExpansionRange steps is
    scaled by Fs. lag and dim are required.

    Example: lyapunovExponent([0.819, 0.5781, 0.9512, 0.1811, 0.5783, 0.9511, 0.1814, 0.5791, 0.9506, 0.1831, 0.5834, 0.9479, 0.1927, 0.6067, 0.9306, 0.2519, 0.7349, 0.7599, 0.7117, 0.8003, 0.6234, 0.9157, 0.3012, 0.8209, 0.5735, 0.954, 0.1713, 0.5537, 0.9638, 0.1362, 0.4588, 0.9684, 0.1194, 0.41, 0.9434, 0.2082, 0.6429, 0.8953, 0.3654, 0.9044, 0.3373, 0.8717, 0.4361, 0.9591, 0.1531, 0.5058, 0.9749, 0.0955, 0.337, 0.8714, 0.437, 0.9595, 0.1515, 0.5013, 0.975, 0.0951, 0.3356, 0.8696, 0.4424, 0.962, 0.1424, 0.4764, 0.9728, 0.1031, 0.3607, 0.8993, 0.3531, 0.8908, 0.3793, 0.9182, 0.2929, 0.8078, 0.6056, 0.9315, 0.2489, 0.7291, 0.7704, 0.6899, 0.8343, 0.5392], 1, 1, 2, MinSeparation=1, ExpansionRange=[1, 3])
    """
    x = _vector(X)
    fs = float(np.asarray(Fs).item())
    lag, dim = _int(lag, "lag"), _int(dim, "dim")
    low, high = (int(v) for v in np.asarray(ExpansionRange).ravel())
    if fs <= 0 or not 0 <= low < high:
        raise ValueError("Fs must be positive and ExpansionRange an increasing pair of steps")
    separation = _mean_period(x) if MinSeparation is None else _int(MinSeparation, "MinSeparation", 0)
    y = _embed(x, lag, dim)
    n = len(y)
    if n <= high + 2:
        raise ValueError("The signal is too short for this expansion range")
    steps = np.arange(high + 1)
    divergence = np.zeros(high + 1)
    counts = np.zeros(high + 1)
    limit = n - high
    for i in range(limit):
        dist = np.linalg.norm(y[:limit] - y[i], axis=1)
        lo, hi = max(0, i - separation), min(limit, i + separation + 1)
        dist[lo:hi] = np.inf
        j = int(np.argmin(dist))
        if not np.isfinite(dist[j]):
            continue
        for k in steps:
            d = np.linalg.norm(y[i + k] - y[j + k])
            if d > 0:
                divergence[k] += np.log(d)
                counts[k] += 1
    if np.any(counts[low:high + 1] == 0):
        raise ValueError("No usable neighbor pairs; reduce MinSeparation")
    mean_log = divergence / np.maximum(counts, 1)
    slope = np.polyfit(steps[low:high + 1], mean_log[low:high + 1], 1)[0]
    return float(slope * fs)


def _lifetimes(data, name):
    probe = np.asarray(data) if not isinstance(data, (list, tuple)) or all(
        np.ndim(item) == 0 for item in data) else None
    if probe is not None and probe.dtype.kind in "biuf" and probe.ndim == 1:
        data = [probe]
    lifetimes = []
    for item in data:
        arr = np.asarray(item)
        if arr.dtype.kind not in "biuf" or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain finite numeric lifetimes")
        arr = arr.astype(float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or len(arr) < 2:
            raise ValueError("Each lifetime needs at least two samples (vector or samples-by-features)")
        lifetimes.append(arr)
    if not lifetimes:
        raise ValueError(f"Supply at least one lifetime in {name}")
    if len({lt.shape[1] for lt in lifetimes}) != 1:
        raise ValueError("All lifetimes must have the same number of features")
    return lifetimes


def monotonicity(X):
    """Measure how monotonic degradation features are across lifetimes (0 to 1 per feature).

    Each element of X is one lifetime (a vector, or samples-by-features matrix); a single numeric
    vector is one lifetime. Per lifetime |#increases - #decreases| / (N-1), averaged over lifetimes.

    Example: monotonicity([[1, 2, 3, 5, 4], [1, 3, 2, 4, 6]])
    """
    lifetimes = _lifetimes(X, "X")
    scores = [np.abs(np.sum(np.sign(np.diff(lt, axis=0)), axis=0)) / (len(lt) - 1) for lt in lifetimes]
    result = np.mean(scores, axis=0)
    return float(result[0]) if result.size == 1 else result[None, :]


def prognosability(X):
    """Measure how consistently lifetimes converge to the same failure value (0 to 1 per feature).

    Each element of X is one lifetime (vector or samples-by-features). Score is
    exp(-std(final values) / mean(|first - final|)).

    Example: prognosability([[1, 2, 3, 5], [1, 3, 4, 5.2], [0.9, 2, 3.5, 4.9]])
    """
    lifetimes = _lifetimes(X, "X")
    if len(lifetimes) < 2:
        raise ValueError("Prognosability needs at least two lifetimes")
    first = np.array([lt[0] for lt in lifetimes])
    last = np.array([lt[-1] for lt in lifetimes])
    spread = np.std(last, axis=0, ddof=0)
    scale = np.mean(np.abs(first - last), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.exp(-spread / scale)
    return float(result[0]) if result.size == 1 else result[None, :]


def trendability(X):
    """Measure how similar degradation trends are across lifetimes of equal length.

    Each element of X is one equal-length lifetime (vector or samples-by-features). Score is the minimum
    absolute pairwise correlation per feature.

    Example: trendability([[1, 2, 3, 5, 4], [1, 3, 2, 4, 6], [2, 3, 5, 6, 8]])
    """
    lifetimes = _lifetimes(X, "X")
    if len(lifetimes) < 2:
        raise ValueError("Trendability needs at least two lifetimes")
    if len({len(lt) for lt in lifetimes}) != 1:
        raise ValueError("Lifetimes must have equal length")
    features = lifetimes[0].shape[1]
    result = np.empty(features)
    for f in range(features):
        corr = np.corrcoef(np.array([lt[:, f] for lt in lifetimes]))
        result[f] = np.min(np.abs(corr[np.triu_indices(len(lifetimes), 1)]))
    return float(result[0]) if features == 1 else result[None, :]


def _windows(x, m):
    index = np.arange(len(x) - m + 1)[:, None] + np.arange(m)[None, :]
    w = x[index]
    mean = w.mean(axis=1, keepdims=True)
    std = w.std(axis=1, keepdims=True)
    normal = np.zeros_like(w)
    np.divide(w - mean, std, out=normal, where=std > 1e-12)
    return normal


def distanceProfile(X, query):
    """Return z-normalized Euclidean distances from a query subsequence to every window of X.

    Example: distanceProfile([1, 2, 3, 2, 1, 2, 3, 2, 1], [1, 2, 3])
    """
    x, q = _vector(X), _vector(query, "query")
    m = len(q)
    if m < 2 or m > len(x):
        raise ValueError("query must have between 2 and len(X) samples")
    nq = _windows(q, m)[0]
    dist = np.linalg.norm(_windows(x, m) - nq, axis=1)
    return dist[:, None]


def matrixProfile(X, m, *, nargout=1):
    """Compute the self-join matrix profile of a series with window length m.

    Distances are z-normalized Euclidean; trivial matches within ceil(m/4) samples are excluded.
    nargout=2 also returns one-based nearest-neighbor indices.

    Example: matrixProfile([1, 2, 3, 2, 1, 2, 3, 2, 1, 5, 1, 2, 3], 3, nargout=2)
    """
    x = _vector(X)
    m = _int(m, "m", 3)
    if m > len(x) // 2:
        raise ValueError("m must not exceed half the signal length")
    w = _windows(x, m)
    n = len(w)
    zone = int(np.ceil(m / 4))
    profile = np.empty(n)
    neighbor = np.empty(n)
    for start in range(0, n, 512):
        block = w[start:start + 512]
        d2 = (block ** 2).sum(1)[:, None] + (w ** 2).sum(1)[None, :] - 2 * block @ w.T
        for row in range(len(block)):
            i = start + row
            d2[row, max(0, i - zone + 1):i + zone] = np.inf
        best = np.argmin(d2, axis=1)
        profile[start:start + len(block)] = np.sqrt(np.maximum(d2[np.arange(len(block)), best], 0))
        neighbor[start:start + len(block)] = best + 1
    return _outputs(nargout, profile[:, None], neighbor[:, None])
