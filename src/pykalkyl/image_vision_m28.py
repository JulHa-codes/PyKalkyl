"""M28 computer vision, spectral imaging, legacy transform and point-cloud commands."""

from itertools import product

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment, nnls
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import ndtri

from .catalog import _integer
from .image import _FLOAT_TYPES, _INTENSITY_TYPES, _image_array, _intensity_limits, _normalized_intensities
from .image_registration import _map_points, _transform, fitgeotform2d
from .point_cloud import _attributes, _cloud_data, pctransform, pointCloud, select
from .statistical_learning import _outputs


def _gray(image, label="I"):
    data = np.atleast_2d(_image_array(image, _INTENSITY_TYPES))
    if data.ndim != 2:
        raise ValueError(f"{label} must be a 2-D grayscale image")
    if data.size and not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must contain finite values")
    return _normalized_intensities(data), data.dtype


def _number(value, label, minimum=None, maximum=None, integer=False):
    arr = np.asarray(value)
    if arr.size != 1 or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be a finite real scalar")
    v = float(arr.reshape(()))
    if integer and v != int(v):
        raise ValueError(f"{label} must be an integer")
    if (minimum is not None and v < minimum) or (maximum is not None and v > maximum):
        raise ValueError(f"{label} is outside its valid range")
    return v


# ---------------------------------------------------------------- spectral imaging
def _spectra(value, label):
    data = np.asarray(value, dtype=np.float64)
    if data.ndim not in (1, 2, 3) or not data.size or not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must be a finite C-vector, P-by-C matrix or M-by-N-by-C array")
    return data


def _reference(value, bands):
    ref = np.atleast_2d(np.asarray(value, dtype=np.float64))
    if ref.ndim != 2 or ref.shape[1] != bands or not np.all(np.isfinite(ref)):
        raise ValueError("refSpectra must be a C-vector or K-by-C matrix with C matching the input bands")
    return ref


def _pairwise(inputs, reference, score):
    data, ref = _spectra(inputs, "inputSpectra"), _reference(reference, np.asarray(inputs).shape[-1])
    flat = data.reshape(-1, data.shape[-1])
    result = score(flat, ref)
    if data.ndim == 1:
        return float(result[0, 0]) if ref.shape[0] == 1 else result[0]
    return result.reshape(*data.shape[:-1], ref.shape[0])


def _sam_score(x, y):
    cos = (x @ y.T) / np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1))
    return np.arccos(np.clip(cos, -1, 1))


def sam(inputSpectra, refSpectra):
    """Compute the spectral angle mapper (radians) between pixel spectra and references.

    inputSpectra is a C-vector, P-by-C matrix or M-by-N-by-C cube; refSpectra a C-vector or
    K-by-C matrix. The result has one angle per input spectrum and reference.

    Example: sam([[1, 0], [1, 1]], [1, 0])
    """
    return _pairwise(inputSpectra, refSpectra, _sam_score)


def _sid_score(x, y):
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("Spectra must be strictly positive for the spectral information divergence")
    p, q = x / x.sum(axis=1, keepdims=True), y / y.sum(axis=1, keepdims=True)
    result = np.empty((len(p), len(q)))
    for j, ref in enumerate(q):
        result[:, j] = np.sum(p * np.log(p / ref) + ref * np.log(ref / p), axis=1)
    return result


def sid(inputSpectra, refSpectra):
    """Compute the spectral information divergence between pixel spectra and references.

    Spectra are normalized to probability vectors p, q; the score is KL(p||q)+KL(q||p).
    Inputs must be strictly positive; input forms follow sam.

    Example: sid([[1, 2, 3]], [3, 2, 1])
    """
    return _pairwise(inputSpectra, refSpectra, _sid_score)


def sidsam(inputSpectra, refSpectra):
    """Compute the hybrid SID-SAM score SID * tan(SAM) between spectra and references.

    Input forms and positivity requirements follow sid.

    Example: sidsam([[1, 2, 3]], [3, 2, 1])
    """
    return _pairwise(inputSpectra, refSpectra, lambda x, y: _sid_score(x, y) * np.tan(_sam_score(x, y)))


def estimateAbundanceLS(inputData, endmembers, *, Method="ucls"):
    """Estimate endmember abundances by least squares.

    inputData is P-by-C or M-by-N-by-C; endmembers is C-by-K. Method is 'ucls' (unconstrained),
    'ncls' (non-negative), 'scls' (sum-to-one) or 'fcls' (both; solved with a heavily weighted
    sum-to-one row). Returns P-by-K or M-by-N-by-K abundances.

    Example: estimateAbundanceLS([[0.3, 0.7], [1.0, 0.0]], [[1, 0], [0, 1]], Method="fcls")
    """
    data = np.asarray(inputData, dtype=np.float64)
    M = np.asarray(endmembers, dtype=np.float64)
    if data.ndim not in (2, 3) or M.ndim != 2 or data.shape[-1] != M.shape[0] or not np.all(np.isfinite(data)):
        raise ValueError("inputData must be P-by-C or M-by-N-by-C and endmembers C-by-K")
    if not isinstance(Method, str) or Method.lower() not in ("ucls", "ncls", "scls", "fcls"):
        raise ValueError("Method must be 'ucls', 'ncls', 'scls' or 'fcls'")
    method = Method.lower()
    flat = data.reshape(-1, data.shape[-1])
    k = M.shape[1]
    if method in ("ucls", "scls"):
        coeff = np.linalg.pinv(M) @ flat.T
        if method == "scls":
            inverse = np.linalg.inv(M.T @ M)
            ones = np.ones((k, 1))
            gain = inverse @ ones / (ones.T @ inverse @ ones)
            coeff = coeff - gain @ (ones.T @ coeff - 1)
        result = coeff.T
    else:
        delta = 1e4 * max(np.abs(M).max(), 1e-12)
        aug = np.vstack([M, delta * np.ones((1, k))]) if method == "fcls" else M
        result = np.empty((len(flat), k))
        for i, pixel in enumerate(flat):
            target = np.append(pixel, delta) if method == "fcls" else pixel
            result[i] = nnls(aug, target)[0]
    return result.reshape(*data.shape[:-1], k)


def countEndmembersHFC(data, *, PFA=1e-3):
    """Estimate the number of endmembers with the Harsanyi-Farrand-Chang (HFC) method.

    data is P-by-C or M-by-N-by-C. Eigenvalues of the sample correlation and covariance
    matrices are compared with a Neyman-Pearson test at false-alarm probability PFA.

    Example: countEndmembersHFC(mod(magic(8), 7) + 1, PFA=0.001)
    """
    values = np.asarray(data, dtype=np.float64)
    if values.ndim not in (2, 3) or not np.all(np.isfinite(values)):
        raise ValueError("data must be a finite P-by-C matrix or M-by-N-by-C cube")
    pfa = _number(PFA, "PFA", 0, 1)
    if not 0 < pfa < 1:
        raise ValueError("PFA must be between 0 and 1")
    flat = values.reshape(-1, values.shape[-1])
    n = len(flat)
    if n < 2:
        raise ValueError("At least two spectra are required")
    correlation = flat.T @ flat / n
    covariance = np.cov(flat, rowvar=False).reshape(flat.shape[1], flat.shape[1])
    lam_r = np.sort(np.linalg.eigvalsh(correlation))[::-1]
    lam_k = np.sort(np.linalg.eigvalsh(covariance))[::-1]
    sigma = np.sqrt(2 * (lam_r**2 + lam_k**2) / n)
    threshold = sigma * ndtri(1 - pfa)
    return float(np.count_nonzero(lam_r - lam_k > threshold))


def removeContinuum(spectra, wavelength):
    """Remove the convex-hull continuum from spectra by dividing by the upper hull.

    spectra is a C-vector or P-by-C matrix; wavelength is the strictly increasing C-vector
    of band centers. The result has the shape of spectra with values at most 1 for positive input.

    Example: removeContinuum([2, 1, 2, 3], [400, 500, 600, 700])
    """
    x = np.asarray(wavelength, dtype=np.float64).ravel()
    data = np.asarray(spectra, dtype=np.float64)
    if data.ndim not in (1, 2) or data.shape[-1] != x.size or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("wavelength must be strictly increasing and match the spectral length")
    if not np.all(np.isfinite(data)):
        raise ValueError("spectra must be finite")

    def hull(y):
        keep = []
        for i in range(x.size):
            while len(keep) >= 2:
                a, b = keep[-2], keep[-1]
                if (y[b] - y[a]) * (x[i] - x[a]) <= (y[i] - y[a]) * (x[b] - x[a]):
                    keep.pop()
                else:
                    break
            keep.append(i)
        return np.interp(x, x[keep], y[keep])

    flat = data.reshape(-1, x.size)
    continuum = np.vstack([hull(row) for row in flat])
    with np.errstate(divide="ignore", invalid="ignore"):
        return (flat / continuum).reshape(data.shape)


# ---------------------------------------------------------------- corner and feature detectors
def _tensor_metric(I, FilterSize, kind):
    data, _ = _gray(I)
    size = _integer(FilterSize, 3, "FilterSize")
    if size % 2 == 0 or size > min(data.shape):
        raise ValueError("FilterSize must be an odd integer between 3 and the smaller image dimension")
    ix = ndimage.correlate1d(data, [-1, 0, 1], axis=1, mode="nearest")
    iy = ndimage.correlate1d(data, [-1, 0, 1], axis=0, mode="nearest")
    sigma = size / 3.0
    truncate = ((size - 1) / 2) / sigma
    smooth = lambda a: ndimage.gaussian_filter(a, sigma, mode="nearest", truncate=truncate)
    a, b, c = smooth(ix * ix), smooth(iy * iy), smooth(ix * iy)
    if kind == "harris":
        return (a * b - c * c) - 0.04 * (a + b) ** 2
    return ((a + b) - np.sqrt((a - b) ** 2 + 4 * c * c)) / 2


def _peaks(metric, quality, margin=1):
    top = metric.max() if metric.size else 0.0
    if top <= 0:
        return np.zeros((0, 2)), np.zeros((0, 1))
    mask = (metric == ndimage.maximum_filter(metric, size=3, mode="constant", cval=-np.inf)) & (metric >= quality * top)
    mask[:margin, :] = mask[-margin:, :] = False
    mask[:, :margin] = mask[:, -margin:] = False
    mask &= metric > 0
    rows, cols = np.nonzero(mask)
    order = np.argsort(-metric[rows, cols], kind="stable")
    rows, cols = rows[order], cols[order]
    return np.column_stack((cols + 1.0, rows + 1.0)), metric[rows, cols].reshape(-1, 1)


def detectHarrisFeatures(I, *, MinQuality=0.01, FilterSize=5, nargout=1):
    """Detect corners with the Harris-Stephens measure and return their locations.

    Returns an N-by-2 array of one-based [x, y] positions sorted by corner strength (and the
    N-by-1 metric as the second output). MinQuality is a fraction of the strongest response;
    FilterSize the odd Gaussian window length (sigma = FilterSize/3). No cornerPoints object.

    Example: detectHarrisFeatures(padarray(ones(6,6),[5,5]), nargout=2)
    """
    quality = _number(MinQuality, "MinQuality", 0, 1)
    return _outputs(nargout, *_peaks(_tensor_metric(I, FilterSize, "harris"), quality))


def detectMinEigenFeatures(I, *, MinQuality=0.01, FilterSize=5, nargout=1):
    """Detect corners with the Shi-Tomasi minimum eigenvalue measure and return locations.

    Same inputs and outputs as detectHarrisFeatures; the metric is the smaller eigenvalue of the
    smoothed gradient structure tensor.

    Example: detectMinEigenFeatures(padarray(ones(6,6),[5,5]), nargout=2)
    """
    quality = _number(MinQuality, "MinQuality", 0, 1)
    return _outputs(nargout, *_peaks(_tensor_metric(I, FilterSize, "mineig"), quality))


_FAST_CIRCLE = [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
                (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)]


def detectFASTFeatures(I, *, MinContrast=0.2, MinQuality=0.1, nargout=1):
    """Detect corners with the FAST-9 segment test and return their locations.

    A pixel is a corner if nine contiguous circle pixels (radius 3) are all brighter or all darker
    than it by more than MinContrast (fraction of the class range). The metric is the largest
    contrast satisfying the test; MinQuality is a fraction of the strongest metric. Outputs match
    detectHarrisFeatures.

    Example: detectFASTFeatures(padarray(ones(6,6),[5,5]), nargout=2)
    """
    data, dtype = _gray(I)
    contrast = _number(MinContrast, "MinContrast", 0, 1)
    quality = _number(MinQuality, "MinQuality", 0, 1)
    rows, cols = data.shape
    score = np.zeros(data.shape)
    if rows > 6 and cols > 6:
        center = data[3:-3, 3:-3]
        diffs = np.stack([data[3 + dy:rows - 3 + dy, 3 + dx:cols - 3 + dx] - center for dx, dy in _FAST_CIRCLE])
        best = np.zeros(center.shape)
        for sign in (1, -1):
            signed = sign * diffs
            for start in range(16):
                arc = signed[[(start + k) % 16 for k in range(9)]].min(axis=0)
                best = np.maximum(best, arc)
        best[best <= contrast] = 0
        score[3:-3, 3:-3] = best
    return _outputs(nargout, *_peaks(score, quality))


# ---------------------------------------------------------------- descriptors
def extractHOGFeatures(I, *, CellSize=(8, 8), BlockSize=(2, 2), BlockOverlap=None, NumBins=9,
                       UseSignedOrientation=False):
    """Extract histogram of oriented gradients (HOG) features as a 1-by-N row vector.

    Centered [-1 0 1] gradients with linear orientation-bin interpolation; cells hold summed
    gradient magnitude, blocks of BlockSize cells (overlap default ceil(BlockSize/2)) are
    L2-normalized. Cells/blocks/bins are concatenated in column-major order. The value ordering
    and normalization details may differ from other implementations.

    Example: extractHOGFeatures(mod(magic(16), 7) / 7, CellSize=[8, 8])
    """
    data, _ = _gray(I)
    cell = np.asarray(CellSize).ravel()
    block = np.asarray(BlockSize).ravel()
    if cell.size != 2 or block.size != 2:
        raise ValueError("CellSize and BlockSize must be two-element vectors")
    ch, cw = (_integer(v, 2, "CellSize") for v in cell)
    bh, bw = (_integer(v, 1, "BlockSize") for v in block)
    overlap = (-(-bh // 2), -(-bw // 2)) if BlockOverlap is None else tuple(_integer(v, 0, "BlockOverlap") for v in np.asarray(BlockOverlap).ravel())
    if len(overlap) != 2 or overlap[0] >= bh or overlap[1] >= bw:
        raise ValueError("BlockOverlap must be smaller than BlockSize")
    bins = _integer(NumBins, 1, "NumBins")
    cy, cx = data.shape[0] // ch, data.shape[1] // cw
    if cy < bh or cx < bw:
        raise ValueError("The image is too small for the chosen CellSize and BlockSize")
    padded = np.pad(data, 1, mode="edge")
    gx, gy = padded[1:-1, 2:] - padded[1:-1, :-2], padded[2:, 1:-1] - padded[:-2, 1:-1]
    magnitude = np.hypot(gx, gy)
    period = 360.0 if UseSignedOrientation else 180.0
    angle = np.degrees(np.arctan2(gy, gx)) % period
    position = angle / (period / bins) - 0.5
    lower = np.floor(position).astype(int)
    frac = position - lower
    hist = np.zeros((cy, cx, bins))
    cell_row = (np.arange(data.shape[0]) // ch)[:, None].repeat(data.shape[1], 1)
    cell_col = (np.arange(data.shape[1]) // cw)[None, :].repeat(data.shape[0], 0)
    inside = (cell_row < cy) & (cell_col < cx)
    for offset, weight in ((0, 1 - frac), (1, frac)):
        np.add.at(hist, (cell_row[inside], cell_col[inside], (lower[inside] + offset) % bins), (magnitude * weight)[inside])
    step_y, step_x = bh - overlap[0], bw - overlap[1]
    features = []
    for bx in range((cx - bw) // step_x + 1):
        for by in range((cy - bh) // step_y + 1):
            vector = np.concatenate([hist[by * step_y + i, bx * step_x + j] for j in range(bw) for i in range(bh)])
            features.append(vector / np.sqrt(vector @ vector + 1e-10))
    return np.concatenate(features).reshape(1, -1)


def extractLBPFeatures(I, *, NumNeighbors=8, Radius=1, Upright=True, Interpolation="Linear", CellSize=None,
                       Normalization="L2"):
    """Extract uniform local binary pattern (LBP) histograms as a 1-by-N row vector.

    Neighbors sit on a circle (linear or nearest sampling) and are compared with >=. With Upright
    true the histogram has P(P-1)+3 bins (uniform patterns in code order, then one for all others);
    otherwise P+2 rotation-invariant bins. CellSize defaults to the whole image; partial edge cells
    count. Normalization is 'L2' or 'None'. Bit and bin ordering may differ from other implementations.

    Example: extractLBPFeatures(mod(magic(12), 5) / 5)
    """
    data, _ = _gray(I)
    p = _integer(NumNeighbors, 1, "NumNeighbors")
    radius = _number(Radius, "Radius", 1)
    if p > 16 or p < 3:
        raise ValueError("NumNeighbors must be between 3 and 16")
    interp = {"linear": 1, "nearest": 0}.get(str(Interpolation).lower())
    if interp is None:
        raise ValueError("Interpolation must be 'Linear' or 'Nearest'")
    if str(Normalization).lower() not in ("l2", "none"):
        raise ValueError("Normalization must be 'L2' or 'None'")
    margin = int(np.ceil(radius))
    rows, cols = data.shape
    if rows <= 2 * margin or cols <= 2 * margin:
        raise ValueError("The image is too small for this Radius")
    yy, xx = np.mgrid[margin:rows - margin, margin:cols - margin]
    center = data[margin:rows - margin, margin:cols - margin]
    code = np.zeros(center.shape, dtype=np.int64)
    for k in range(p):
        theta = 2 * np.pi * k / p
        neighbor = ndimage.map_coordinates(data, [yy - radius * np.sin(theta), xx + radius * np.cos(theta)],
                                           order=interp, mode="nearest")
        code |= (neighbor >= center - 1e-12).astype(np.int64) << k
    bits = ((code[..., None] >> np.arange(p)) & 1)
    transitions = np.sum(bits != np.roll(bits, 1, axis=-1), axis=-1)
    uniform = transitions <= 2
    if Upright:
        table = sorted({c for c in range(2**p) if np.sum([(c >> i & 1) != (c >> ((i - 1) % p) & 1) for i in range(p)]) <= 2})
        lookup = {c: i for i, c in enumerate(table)}
        labels = np.vectorize(lambda c, u: lookup[c] if u else len(table))(code, uniform)
        nbins = len(table) + 1
    else:
        labels = np.where(uniform, bits.sum(axis=-1), p + 1)
        nbins = p + 2
    if CellSize is None:
        ch, cw = labels.shape
    else:
        cell = np.atleast_1d(CellSize).ravel()
        if cell.size == 1:
            cell = np.repeat(cell, 2)
        if cell.size != 2:
            raise ValueError("CellSize must be a scalar or two-element vector")
        ch, cw = (_integer(v, 1, "CellSize") for v in cell)
    parts = []
    for r in range(0, labels.shape[0], ch):
        for c in range(0, labels.shape[1], cw):
            hist = np.bincount(labels[r:r + ch, c:c + cw].ravel(), minlength=nbins).astype(np.float64)
            if str(Normalization).lower() == "l2":
                norm = np.linalg.norm(hist)
                hist = hist / norm if norm else hist
            parts.append(hist)
    return np.concatenate(parts).reshape(1, -1)


def matchFeatures(features1, features2, *, MatchThreshold=10.0, MaxRatio=0.6, Metric="SSD", Unique=False,
                  nargout=1):
    """Match feature vectors between two sets (exhaustive search).

    Rows are features. Features are scaled to unit length; Metric is 'SSD' or 'SAD'. Matches whose
    distance exceeds MatchThreshold percent of the largest possible distance (4 for SSD,
    2*sqrt(dim) for SAD) or whose best/second-best ratio exceeds MaxRatio are rejected. With
    Unique true each second-set feature is used once. Returns one-based index pairs and the
    distances as the second output.

    Example: matchFeatures([[1, 0], [0, 1]], [[0, 1], [1, 0.05]])
    """
    f1, f2 = (np.atleast_2d(np.asarray(f, dtype=np.float64)) for f in (features1, features2))
    if f1.ndim != 2 or f2.ndim != 2 or f1.shape[1] != f2.shape[1] or not f1.size or not f2.size:
        raise ValueError("Feature sets must be nonempty matrices with equal numbers of columns")
    if not isinstance(Metric, str) or Metric.upper() not in ("SSD", "SAD"):
        raise ValueError("Metric must be 'SSD' or 'SAD'")
    threshold = _number(MatchThreshold, "MatchThreshold", 0, 100)
    ratio = _number(MaxRatio, "MaxRatio", 0, 1)

    def unit(f):
        norm = np.linalg.norm(f, axis=1, keepdims=True)
        return np.divide(f, norm, out=np.zeros_like(f), where=norm > 0)

    u1, u2 = unit(f1), unit(f2)
    if Metric.upper() == "SSD":
        dist = ((u1**2).sum(1)[:, None] + (u2**2).sum(1)[None, :] - 2 * u1 @ u2.T).clip(min=0)
        limit = 4.0
    else:
        dist = np.abs(u1[:, None, :] - u2[None, :, :]).sum(axis=2)
        limit = 2 * np.sqrt(f1.shape[1])
    order = np.argsort(dist, axis=1, kind="stable")
    best = order[:, 0]
    first = dist[np.arange(len(f1)), best]
    keep = first <= threshold / 100.0 * limit
    if f2.shape[0] > 1:
        second = dist[np.arange(len(f1)), order[:, 1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            keep &= np.where(second > 0, first / second, np.inf) <= ratio
    pairs = np.column_stack((np.flatnonzero(keep), best[keep]))
    metric = first[keep]
    if Unique and len(pairs):
        winners = {}
        for (i, j), d in zip(pairs, metric):
            if j not in winners or d < winners[j][1]:
                winners[j] = (i, d)
        selected = sorted((i, j, d) for j, (i, d) in winners.items())
        pairs = np.array([[i, j] for i, j, _ in selected], dtype=int).reshape(-1, 2)
        metric = np.array([d for _, _, d in selected])
    return _outputs(nargout, (pairs + 1).astype(np.float64).reshape(-1, 2), metric.reshape(-1, 1))


# ---------------------------------------------------------------- tracking, metrics, geometry
def assignDetectionsToTracks(costMatrix, costOfNonAssignment, costOfUnassignedDetections=None, *, nargout=1):
    """Assign detections to tracks by minimizing total cost (Munkres).

    costMatrix is T-by-D. With one extra cost it applies to both unassigned tracks and detections;
    with two the second is for detections. Entries that are Inf are never assigned. Returns the
    one-based [track, detection] assignments, unassigned tracks and unassigned detections.

    Example: assignDetectionsToTracks([[1, 9], [8, 2]], 5, nargout=3)
    """
    cost = np.asarray(costMatrix, dtype=np.float64)
    if cost.ndim != 2 or np.any(np.isnan(cost)) or np.any(cost < 0):
        raise ValueError("costMatrix must be a T-by-D matrix of nonnegative costs")
    unassigned_track = _number(costOfNonAssignment, "costOfNonAssignment", 0)
    unassigned_detection = unassigned_track if costOfUnassignedDetections is None else \
        _number(costOfUnassignedDetections, "costOfUnassignedDetections", 0)
    tracks, detections = cost.shape
    big = 1e12
    full = np.full((tracks + detections, tracks + detections), big)
    full[:tracks, :detections] = np.where(np.isfinite(cost), cost, big)
    full[np.arange(tracks), detections + np.arange(tracks)] = unassigned_track
    full[tracks + np.arange(detections), np.arange(detections)] = unassigned_detection
    full[tracks:, detections:] = 0
    rows, cols = linear_sum_assignment(full)
    pairs = [(r, c) for r, c in zip(rows, cols) if r < tracks and c < detections and cost[r, c] < np.inf]
    assigned_t = {r for r, _ in pairs}
    assigned_d = {c for _, c in pairs}
    pairs.sort()
    return _outputs(nargout, np.array(pairs, dtype=float).reshape(-1, 2) + 1,
                    np.array([t + 1 for t in range(tracks) if t not in assigned_t], dtype=float).reshape(-1, 1),
                    np.array([d + 1 for d in range(detections) if d not in assigned_d], dtype=float).reshape(-1, 1))


def generalizedDice(X, Y):
    """Compute the generalized Dice similarity between two label arrays.

    X and Y hold integer class labels of equal size. Each class weighs 1/(target pixels)^2 using Y
    (at least one pixel). Returns a scalar in [0, 1].

    Example: generalizedDice([[1, 1, 2, 2]], [[1, 2, 2, 2]])
    """
    x, y = np.asarray(X), np.asarray(Y)
    if x.shape != y.shape or not x.size or x.dtype.kind not in "iub" or y.dtype.kind not in "iub":
        raise ValueError("X and Y must be same-sized integer label arrays")
    classes = np.union1d(np.unique(x), np.unique(y))
    numerator = denominator = 0.0
    for c in classes:
        xc, yc = x == c, y == c
        weight = 1.0 / max(int(yc.sum()), 1) ** 2
        numerator += weight * np.count_nonzero(xc & yc)
        denominator += weight * (np.count_nonzero(xc) + np.count_nonzero(yc))
    return float(2 * numerator / denominator)


def _check_rotation(R):
    matrix = np.asarray(R, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("R must be a finite 3-by-3 matrix")
    if not (np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(matrix), 1, atol=1e-6)):
        raise ValueError("R must be a proper rotation matrix")
    return matrix


def rotmat2vec3d(R):
    """Convert a 3-D rotation matrix to a rotation vector (axis times angle in radians).

    Uses the column-vector convention x' = R*x. Returns a 1-by-3 row vector.

    Example: rotmat2vec3d([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    """
    return Rotation.from_matrix(_check_rotation(R)).as_rotvec().reshape(1, 3)


def rotvec2mat3d(rotationVector):
    """Convert a rotation vector (axis times angle in radians) to a 3-by-3 rotation matrix.

    Uses the column-vector convention x' = R*x (inverse of rotmat2vec3d).

    Example: rotvec2mat3d([0, 0, 1.5707963267948966])
    """
    vector = np.asarray(rotationVector, dtype=np.float64).ravel()
    if vector.size != 3 or not np.all(np.isfinite(vector)):
        raise ValueError("rotationVector must be a finite 3-element vector")
    return Rotation.from_rotvec(vector).as_matrix()


def estgeotform2d(matchedPoints1, matchedPoints2, transformType, *, MaxNumTrials=1000, Confidence=99,
                  MaxDistance=1.5, Seed=0, nargout=1):
    """Estimate a 2-D geometric transform from matched points with RANSAC.

    Points are N-by-2 [x, y]; transformType is 'similarity', 'affine' or 'projective'. The transform
    maps matchedPoints1 onto matchedPoints2 and is refit on all inliers (distance <= MaxDistance).
    Returns the transform dictionary and a logical inlier column. Seed fixes the random subsets.

    Example: estgeotform2d([[0, 0], [1, 0], [0, 1], [1, 1]], [[1, 1], [2, 1], [1, 2], [2, 2]], "affine")
    """
    p1, p2 = (np.asarray(p, dtype=np.float64) for p in (matchedPoints1, matchedPoints2))
    if p1.ndim != 2 or p1.shape != p2.shape or p1.shape[1] != 2:
        raise ValueError("Matched points must be N-by-2 arrays of equal size")
    kind = str(transformType).lower()
    sample = {"similarity": 2, "affine": 3, "projective": 4}.get(kind)
    if sample is None:
        raise ValueError("transformType must be 'similarity', 'affine' or 'projective'")
    if len(p1) < sample:
        raise ValueError(f"At least {sample} point pairs are required")
    trials = _integer(MaxNumTrials, 1, "MaxNumTrials")
    confidence = _number(Confidence, "Confidence", 0, 100)
    limit = _number(MaxDistance, "MaxDistance", 0)

    def residual(tform):
        return np.linalg.norm(_map_points(p1, tform["A"]) - p2, axis=1)

    try:
        full = fitgeotform2d(p1, p2, kind)
        inliers = residual(full) <= limit
    except ValueError:
        full, inliers = None, np.zeros(len(p1), dtype=bool)
    best, best_count = (full, inliers), inliers.sum()
    if inliers.all():
        return _outputs(nargout, full, inliers.reshape(-1, 1))
    rng = np.random.default_rng(Seed)
    needed = trials
    done = 0
    while done < min(trials, needed):
        done += 1
        try:
            candidate = fitgeotform2d(*(p[rng.choice(len(p1), sample, replace=False)] for p in (p1, p2)), kind)
            mask = residual(candidate) <= limit
        except ValueError:
            continue
        if mask.sum() > best_count:
            best, best_count = (candidate, mask), mask.sum()
            frac = best_count / len(p1)
            if frac >= 1:
                break
            needed = np.log(1 - confidence / 100) / np.log(1 - frac**sample) if confidence < 100 else trials
    tform, mask = best
    if tform is None or best_count < sample:
        raise ValueError("Not enough inliers were found to estimate the transform")
    try:
        tform = fitgeotform2d(p1[mask], p2[mask], kind)
        mask = residual(tform) <= limit
    except ValueError:
        pass
    return _outputs(nargout, tform, mask.reshape(-1, 1))


# ---------------------------------------------------------------- legacy spatial transforms
def maketform(transformtype, T):
    """Create a legacy 2-D spatial transformation structure.

    transformtype is 'affine' (T 3-by-3 with last column [0 0 1]) or 'projective' (T 3-by-3
    nonsingular). Points are row vectors: [u v 1]*T.

    Example: maketform("affine", [[1, 0, 0], [0, 1, 0], [10, 20, 1]])
    """
    kind = str(transformtype).lower()
    matrix = np.asarray(T, dtype=np.float64)
    if kind not in ("affine", "projective"):
        raise ValueError("transformtype must be 'affine' or 'projective'")
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("T must be a finite 3-by-3 matrix")
    if kind == "affine" and not np.allclose(matrix[:, 2], [0, 0, 1]):
        raise ValueError("An affine T must have the last column [0; 0; 1]")
    if abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("T must be nonsingular")
    return {"Type": kind, "ndims_in": 2, "ndims_out": 2, "T": matrix, "Tinv": np.linalg.inv(matrix)}


def _apply_tform(tform, points, matrix):
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("Points must be an M-by-2 array")
    out = np.column_stack((pts, np.ones(len(pts)))) @ matrix
    with np.errstate(divide="ignore", invalid="ignore"):
        return out[:, :2] / out[:, 2:3]


def _split(first, second):
    if isinstance(first, dict):
        tform, points = first, second
    elif isinstance(second, dict):
        tform, points = second, first
    else:
        raise ValueError("Supply a transformation made by maketform")
    if tform.get("Type") not in ("affine", "projective") or "T" not in tform:
        raise ValueError("Supply a transformation made by maketform")
    return tform, points


def tformfwd(U, T):
    """Apply the forward transform of a maketform structure to M-by-2 points.

    The arguments may be given as (U, T) or (T, U).

    Example: tformfwd([[1, 2]], maketform("affine", [[1, 0, 0], [0, 1, 0], [10, 20, 1]]))
    """
    tform, points = _split(U, T)
    return _apply_tform(tform, points, tform["T"])


def tforminv(X, T):
    """Apply the inverse transform of a maketform structure to M-by-2 points.

    The arguments may be given as (X, T) or (T, X).

    Example: tforminv([[11, 22]], maketform("affine", [[1, 0, 0], [0, 1, 0], [10, 20, 1]]))
    """
    tform, points = _split(X, T)
    return _apply_tform(tform, points, tform["Tinv"])


def fliptform(T):
    """Swap the forward and inverse mappings of a maketform structure.

    Example: fliptform(maketform("affine", [[2, 0, 0], [0, 2, 0], [0, 0, 1]]))
    """
    tform, _ = _split(T, [[0, 0]])
    return {**tform, "T": tform["Tinv"], "Tinv": tform["T"]}


def findbounds(T, inbounds):
    """Find output bounds of a maketform transform applied to input bounds.

    inbounds is [xmin ymin; xmax ymax]; the result has the same layout and is computed from points
    sampled on the boundary of the input rectangle (exact for affine transforms).

    Example: findbounds(maketform("affine", [[1, 0, 0], [0, 1, 0], [10, 20, 1]]), [[0, 0], [4, 3]])
    """
    tform, _ = _split(T, [[0, 0]])
    bounds = np.asarray(inbounds, dtype=np.float64)
    if bounds.shape != (2, 2) or np.any(bounds[1] < bounds[0]) or not np.all(np.isfinite(bounds)):
        raise ValueError("inbounds must be [xmin ymin; xmax ymax]")
    xs, ys = np.linspace(bounds[0, 0], bounds[1, 0], 21), np.linspace(bounds[0, 1], bounds[1, 1], 21)
    edge = [(x, y) for x, y in product(xs, ys) if x in (xs[0], xs[-1]) or y in (ys[0], ys[-1])]
    mapped = _apply_tform(tform, edge, tform["T"])
    return np.vstack((mapped.min(axis=0), mapped.max(axis=0)))


# ---------------------------------------------------------------- point clouds
def _valid_points(cloud):
    _, flat, valid = _cloud_data(cloud)
    return flat[valid].astype(np.float64)


def pcregistericp(moving, fixed, *, Metric="pointToPoint", MaxIterations=20, Tolerance=(0.01, 0.009),
                  InlierRatio=1.0, InitialTransform=None, nargout=1):
    """Register two point clouds with point-to-point iterative closest point (ICP).

    Returns the rigid transform that maps moving onto fixed (use with pctransform), the
    transformed moving cloud, and the inlier RMSE. Tolerance is [translation, rotation in degrees]
    for the change between iterations, InlierRatio the fraction of closest pairs used. Only
    Metric 'pointToPoint' is supported.

    Example: pcregistericp(pointCloud([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]), pointCloud([[0.1, 0, 0], [1.1, 0, 0], [0.1, 1, 0], [0.1, 0, 1]]), nargout=3)
    """
    if not isinstance(Metric, str) or Metric.lower() != "pointtopoint":
        raise ValueError("Only the 'pointToPoint' metric is supported")
    source, target = _valid_points(moving), _valid_points(fixed)
    if len(source) < 3 or len(target) < 3:
        raise ValueError("Each point cloud needs at least three valid points")
    iterations = _integer(MaxIterations, 1, "MaxIterations")
    tolerance = np.asarray(Tolerance, dtype=np.float64).ravel()
    if tolerance.size != 2 or np.any(tolerance < 0):
        raise ValueError("Tolerance must be two nonnegative values")
    ratio = _number(InlierRatio, "InlierRatio", 0, 1)
    if ratio <= 0:
        raise ValueError("InlierRatio must be positive")
    total = np.eye(4)
    if InitialTransform is not None:
        from .image_registration import _transform_matrix
        total = np.array(_transform_matrix(InitialTransform), dtype=np.float64)
        if total.shape != (4, 4):
            raise ValueError("InitialTransform must be a 3-D transform")
    tree = cKDTree(target)
    count = max(3, int(np.ceil(ratio * len(source))))
    for _ in range(iterations):
        current = source @ total[:3, :3].T + total[:3, 3]
        distance, index = tree.query(current)
        chosen = np.argsort(distance, kind="stable")[:count]
        a, b = current[chosen], target[index[chosen]]
        ca, cb = a.mean(axis=0), b.mean(axis=0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, cb - R @ ca
        total = step @ total
        angle = np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))
        if np.linalg.norm(step[:3, 3]) < tolerance[0] and angle < tolerance[1]:
            break
    final = source @ total[:3, :3].T + total[:3, 3]
    distance, _ = tree.query(final)
    rmse = float(np.sqrt(np.mean(np.sort(distance)[:count] ** 2)))
    tform = _transform(total, "rigid")
    return _outputs(nargout, tform, pctransform(moving, tform), rmse)


def pccat(ptClouds):
    """Concatenate a list of point clouds into one unorganized point cloud.

    Color, Normal and Intensity are kept only when every input has them.

    Example: pccat([pointCloud([[0, 0, 0]]), pointCloud([[1, 1, 1]])])
    """
    clouds = list(ptClouds) if isinstance(ptClouds, (list, tuple)) else [ptClouds]
    if not clouds:
        raise ValueError("Supply at least one point cloud")
    points = [_cloud_data(c)[1] for c in clouds]
    extras = {}
    for key, name, width in (("Color", "color", 3), ("Normal", "normal", 3), ("Intensity", "intensity", 1)):
        if all(c.get(key) is not None for c in clouds):
            parts = []
            for c, pts in zip(clouds, points):
                values = _attributes(c[key], key, _cloud_data(c)[0].shape)
                parts.append(np.asarray(values).reshape(len(pts), width, order="F"))
            stacked = np.vstack(parts)
            extras[name] = stacked[:, 0] if width == 1 else stacked
    return pointCloud(np.vstack(points), **extras)


def scanContextDistance(scDescriptor1, scDescriptor2, *, nargout=1):
    """Compute the scan context distance between two descriptors with column shifts.

    Descriptors are rings-by-sectors matrices. The distance is the minimum over circular column
    shifts of the mean cosine distance between columns that are nonzero in both. The second output
    is the best shift in degrees.

    Example: scanContextDistance([[1, 2, 3, 4], [4, 3, 2, 1]], [[2, 3, 4, 1], [3, 2, 1, 4]], nargout=2)
    """
    a, b = (np.asarray(d, dtype=np.float64) for d in (scDescriptor1, scDescriptor2))
    if a.ndim != 2 or a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Descriptors must be finite matrices of equal size")
    sectors = a.shape[1]
    best, best_shift = np.inf, 0
    for shift in range(sectors):
        rolled = np.roll(b, shift, axis=1)
        na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(rolled, axis=0)
        ok = (na > 0) & (nb > 0)
        value = np.mean(1 - np.sum(a[:, ok] * rolled[:, ok], axis=0) / (na[ok] * nb[ok])) if ok.any() else 1.0
        if value < best - 1e-15:
            best, best_shift = float(value), shift
    return _outputs(nargout, best, best_shift * 360.0 / sectors)


def removeHiddenPoints(ptCloud, viewPoint, *, Radius=None, nargout=1):
    """Remove points hidden from a viewpoint using the Katz hidden point removal operator.

    Points are spherically flipped about viewPoint ([x y z]) and the convex hull vertices are the
    visible points. Radius is the flip radius (default 100 times the largest distance). Returns the
    visible cloud and, as the second output, their one-based indices.

    Example: removeHiddenPoints(pointCloud([[1, 0, 0], [2, 0.1, 0], [0, 1, 0.2], [0.5, 0.5, 1], [-1, 0, 0.1], [-2, 0.5, 0.5], [0, -1, 0], [0.3, 0.3, -1]]), [5, 0, 0])
    """
    points, flat, valid = _cloud_data(ptCloud)
    view = np.asarray(viewPoint, dtype=np.float64).ravel()
    if view.size != 3 or not np.all(np.isfinite(view)):
        raise ValueError("viewPoint must be a finite [x y z] vector")
    index = np.flatnonzero(valid)
    shifted = flat[index].astype(np.float64) - view
    norm = np.linalg.norm(shifted, axis=1)
    if np.any(norm == 0):
        raise ValueError("No point may coincide with the viewpoint")
    radius = 100 * norm.max() if Radius is None else _number(Radius, "Radius", 0)
    if radius <= norm.max():
        raise ValueError("Radius must exceed the largest distance from the viewpoint")
    flipped = shifted + 2 * (radius - norm)[:, None] * shifted / norm[:, None]
    hull = ConvexHull(np.vstack((flipped, np.zeros(3))))
    visible = np.sort([v for v in hull.vertices if v < len(index)])
    chosen = index[visible] + 1
    return _outputs(nargout, select(ptCloud, chosen), chosen.astype(np.float64).reshape(-1, 1))
