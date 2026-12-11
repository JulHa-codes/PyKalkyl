"""M34 volume statistics, texture and shape features, and industrial-inspection measurement commands."""

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize
from scipy.spatial import ConvexHull

from .image_registration import _transform
from .image_util_m34 import choice, outputs, real, rng_for, scalar, vector


def _volume(value, label="volume", ndims=(2, 3)):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or a.ndim not in ndims or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must be a finite numeric array with {' or '.join(map(str, ndims))} dimensions")
    return a.astype(float)


def _mask(mask, shape):
    if mask is None:
        return np.ones(shape, bool)
    m = np.asarray(mask)
    if m.shape != shape or m.dtype.kind not in "biuf":
        raise ValueError("mask must have the same size as the volume")
    m = m != 0
    if not m.any():
        raise ValueError("mask must contain at least one voxel")
    return m


# ----------------------------------------------------------------------------- radiomics-style features

def intensityFeatures(volume, mask=None, *, NumBins=64):
    """First-order statistics of the intensities inside a region of an image or volume.

    mask (same size, optional) selects the voxels. Returns a dictionary with Mean, Median, Minimum, Maximum, Range,
    Variance, StandardDeviation (population), Skewness, Kurtosis (not excess; 3 for a normal distribution),
    Energy (sum of squares), RootMeanSquare, MeanAbsoluteDeviation, Percentile10, Percentile90,
    InterquartileRange, Entropy (base 2, NumBins equal-width bins) and Uniformity (sum of squared bin
    probabilities).

    Example: intensityFeatures([1, 2, 3, 4, 10])
    """
    v = _volume(volume, ndims=(1, 2, 3))
    x = v[_mask(mask, v.shape)]
    bins = scalar(NumBins, "NumBins", 2, integer=True)
    mean = x.mean()
    var = x.var()
    sd = np.sqrt(var)
    p10, p25, p50, p75, p90 = np.percentile(x, [10, 25, 50, 75, 90])
    with np.errstate(divide="ignore", invalid="ignore"):
        skew = float(np.mean((x - mean) ** 3) / sd ** 3) if sd > 0 else 0.0
        kurt = float(np.mean((x - mean) ** 4) / var ** 2) if var > 0 else 0.0
    if x.max() > x.min():
        h, _ = np.histogram(x, bins=bins)
    else:
        h = np.array([x.size])
    p = h[h > 0] / x.size
    return {"Mean": float(mean), "Median": float(p50), "Minimum": float(x.min()), "Maximum": float(x.max()),
            "Range": float(x.max() - x.min()), "Variance": float(var), "StandardDeviation": float(sd),
            "Skewness": skew, "Kurtosis": kurt, "Energy": float((x ** 2).sum()),
            "RootMeanSquare": float(np.sqrt(np.mean(x ** 2))), "MeanAbsoluteDeviation": float(np.mean(np.abs(x - mean))),
            "Percentile10": float(p10), "Percentile90": float(p90), "InterquartileRange": float(p75 - p25),
            "Entropy": float(-(p * np.log2(p)).sum()), "Uniformity": float((p ** 2).sum())}


def shapeFeatures(mask, *, VoxelSpacing=(1, 1, 1)):
    """Geometric descriptors of a 3-D binary region.

    VoxelSpacing is the voxel size per array dimension (rows, columns, planes). Volume is the voxel count times
    the voxel volume; SurfaceArea is estimated as the total variation of the Gaussian-smoothed (0.8 voxel) mask,
    which avoids the staircase overestimate of face counting but is an estimate (a few percent). Also
    returned: SurfaceVolumeRatio, Sphericity (pi^(1/3)(6V)^(2/3)/A), Centroid (in spacing units, array order),
    MajorAxisLength, MinorAxisLength, LeastAxisLength (4*sqrt of the covariance eigenvalues), Elongation,
    Flatness and MaximumDiameter (largest distance between voxel centers on the hull).

    Example: shapeFeatures(padarray(ones(4, 4, 4), [2, 2, 2]))
    """
    m = np.asarray(mask)
    if m.ndim != 3 or m.dtype.kind not in "biuf" or not np.all(np.isfinite(m)):
        raise ValueError("mask must be a finite 3-D array")
    m = m != 0
    if not m.any():
        raise ValueError("mask must contain at least one voxel")
    sp = vector(VoxelSpacing, 3, "VoxelSpacing")
    if np.any(sp <= 0):
        raise ValueError("VoxelSpacing must be positive")
    vox = float(np.prod(sp))
    count = int(m.sum())
    volume = count * vox
    sm = ndi.gaussian_filter(np.pad(m.astype(float), 4), 0.8 / (sp / sp.min()), mode="constant")
    grads = np.gradient(sm, *sp)
    area = float(np.sqrt(sum(g ** 2 for g in grads)).sum() * vox)
    idx = np.argwhere(m) * sp
    cen = idx.mean(axis=0)
    cov = np.cov((idx - cen).T, bias=True) if count > 1 else np.zeros((3, 3))
    lam = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0))[::-1]
    # voxels are cubes: add the within-voxel variance so that single-voxel-thin regions keep a finite extent
    lam = lam + sp.mean() ** 2 / 12
    pts = np.vstack([idx + d * sp / 2 for d in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T])
    try:
        hp = pts[ConvexHull(pts).vertices]
    except Exception:
        hp = pts
    diff = hp[:, None, :] - hp[None, :, :]
    diam = float(np.sqrt((diff ** 2).sum(axis=2)).max())
    return {"Volume": volume, "SurfaceArea": area, "SurfaceVolumeRatio": area / volume,
            "Sphericity": float(np.pi ** (1 / 3) * (6 * volume) ** (2 / 3) / area), "Centroid": cen,
            "MajorAxisLength": float(4 * np.sqrt(lam[0])), "MinorAxisLength": float(4 * np.sqrt(lam[1])),
            "LeastAxisLength": float(4 * np.sqrt(lam[2])), "Elongation": float(np.sqrt(lam[1] / lam[0])),
            "Flatness": float(np.sqrt(lam[2] / lam[0])), "MaximumDiameter": diam}


def _offsets(ndim):
    if ndim == 2:
        return [(0, 1), (1, 0), (1, 1), (1, -1)]
    offs = []
    for o in np.ndindex(3, 3, 3):
        d = tuple(np.array(o) - 1)
        if d > (0, 0, 0):
            offs.append(d)
    return offs


def textureFeatures(volume, mask=None, *, NumLevels=32):
    """Gray-level co-occurrence texture features of an image or volume, averaged over all neighbor directions.

    Intensities inside the (optional) mask are quantized to NumLevels equal-width levels; co-occurrences at
    distance 1 are counted for 4 directions in 2-D and 13 in 3-D, only for voxel pairs that are both in the mask,
    and symmetrized. Returns a dictionary with Contrast, Dissimilarity, Homogeneity (1/(1+(i-j)^2)), Energy
    (sum p^2), Entropy (base 2), Correlation, MaxProbability and Autocorrelation, each averaged across
    directions.

    Example: textureFeatures(mod(magic(8), 4), NumLevels=4)
    """
    v = _volume(volume)
    msk = _mask(mask, v.shape)
    nl = scalar(NumLevels, "NumLevels", 2, integer=True)
    lo, hi = v[msk].min(), v[msk].max()
    q = np.zeros(v.shape, int) if hi == lo else np.minimum(((v - lo) / (hi - lo) * nl).astype(int), nl - 1)
    i, j = np.meshgrid(np.arange(nl), np.arange(nl), indexing="ij")
    acc = {k: [] for k in ("Contrast", "Dissimilarity", "Homogeneity", "Energy", "Entropy", "Correlation",
                           "MaxProbability", "Autocorrelation")}
    for off in _offsets(v.ndim):
        src = tuple(slice(max(0, -o), v.shape[a] - max(0, o)) for a, o in enumerate(off))
        dst = tuple(slice(max(0, o), v.shape[a] - max(0, -o)) for a, o in enumerate(off))
        both = msk[src] & msk[dst]
        if not both.any():
            continue
        g = np.bincount(q[src][both] * nl + q[dst][both], minlength=nl * nl).reshape(nl, nl).astype(float)
        g = g + g.T
        p = g / g.sum()
        mi, mj = (p * i).sum(), (p * j).sum()
        si, sj = np.sqrt((p * (i - mi) ** 2).sum()), np.sqrt((p * (j - mj) ** 2).sum())
        acc["Contrast"].append((p * (i - j) ** 2).sum())
        acc["Dissimilarity"].append((p * np.abs(i - j)).sum())
        acc["Homogeneity"].append((p / (1 + (i - j) ** 2)).sum())
        acc["Energy"].append((p ** 2).sum())
        nz = p > 0
        acc["Entropy"].append(-(p[nz] * np.log2(p[nz])).sum())
        acc["Correlation"].append((p * (i - mi) * (j - mj)).sum() / (si * sj) if si > 0 and sj > 0 else 1.0)
        acc["MaxProbability"].append(p.max())
        acc["Autocorrelation"].append((p * (i + 1) * (j + 1)).sum())
    if not acc["Contrast"]:
        raise ValueError("The mask contains no neighboring voxel pairs")
    return {k: float(np.mean(v_)) for k, v_ in acc.items()}


def radiomics(volume, mask, *, VoxelSpacing=(1, 1, 1), NumLevels=32):
    """Combined first-order, shape and texture features of a region.

    Returns a dictionary with Intensity (intensityFeatures), Texture (textureFeatures) and, for 3-D masks,
    Shape (shapeFeatures with VoxelSpacing). mask is required and must have the volume's size.

    Example: radiomics(mod(magic(6), 5), padarray(ones(4, 4), [1, 1]))
    """
    v = _volume(volume)
    m = _mask(mask, v.shape)
    out = {"Intensity": intensityFeatures(v, m), "Texture": textureFeatures(v, m, NumLevels=NumLevels)}
    if v.ndim == 3:
        out["Shape"] = shapeFeatures(m, VoxelSpacing=VoxelSpacing)
    return out


def jitterIntensity(volume, *, Brightness=(-0.1, 0.1), Contrast=(0.9, 1.1), seed=None, nargout=1):
    """Random brightness and contrast change of an image or volume (for data augmentation).

    A brightness offset b (a fraction of the data range, drawn uniformly from the Brightness range) and a
    contrast factor c (drawn from Contrast, positive) give out = (x - mean)*c + mean + b*range. seed fixes the
    draw. Returns the jittered array; with nargout=2 also a dictionary with the drawn Brightness and Contrast.

    Example: jitterIntensity([[1, 2], [3, 4]], seed=2, nargout=2)
    """
    v = _volume(volume, ndims=(2, 3))
    rng = rng_for(seed)
    b = vector(Brightness, 2, "Brightness")
    c = vector(Contrast, 2, "Contrast")
    if b[0] > b[1] or c[0] > c[1] or c[0] <= 0:
        raise ValueError("Brightness and Contrast must be increasing ranges and Contrast positive")
    bd, cd = float(rng.uniform(b[0], b[1])), float(rng.uniform(c[0], c[1]))
    span = float(v.max() - v.min())
    out = (v - v.mean()) * cd + v.mean() + bd * span
    return outputs(nargout, out, {"Brightness": bd, "Contrast": cd})


# ----------------------------------------------------------------------------- inspection measurements

def fitcircle(points, *, Method="geometric", nargout=2):
    """Least-squares circle through 2-D points.

    points is N-by-2 (N >= 3). Method "algebraic" minimizes the algebraic distance (closed form,
    Kasa), "geometric" (default) refines it by minimizing the true radial distances. Returns (center [x y],
    radius); with nargout=3 also the RMS radial residual.

    Example: fitcircle([[3, 0], [0, 3], [-3, 0], [0, -3.05], [2.1, 2.1]])
    """
    p = np.atleast_2d(real(points, "points"))
    if p.shape[1] != 2 or len(p) < 3:
        raise ValueError("points must be an N-by-2 array with at least three rows")
    method = choice(Method, ("algebraic", "geometric"), "Method")
    c0 = p.mean(axis=0)
    q = p - c0
    a = np.column_stack([2 * q, np.ones(len(q))])
    sol, *_ = np.linalg.lstsq(a, (q ** 2).sum(axis=1), rcond=None)
    center = sol[:2]
    rad2 = sol[2] + center @ center
    if not np.isfinite(rad2) or rad2 <= 0 or np.linalg.matrix_rank(a) < 3:
        raise ValueError("The points are collinear or degenerate; no circle can be fitted")
    radius = np.sqrt(rad2)
    if method == "geometric":
        res = optimize.least_squares(lambda t: np.hypot(q[:, 0] - t[0], q[:, 1] - t[1]) - t[2],
                                     np.array([center[0], center[1], radius]))
        center, radius = res.x[:2], res.x[2]
    resid = float(np.sqrt(np.mean((np.hypot(q[:, 0] - center[0], q[:, 1] - center[1]) - radius) ** 2)))
    return outputs(nargout, center + c0, float(radius), resid)


def _fit_line(points, label):
    p = np.atleast_2d(real(points, label))
    if p.shape[1] != 2 or len(p) < 2:
        raise ValueError(f"{label} must be an N-by-2 array with at least two rows")
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c)
    return c, vt[0]


def fitangle(points1, points2, *, nargout=1):
    """Angle between two lines fitted (total least squares) to two 2-D point sets.

    Returns the acute angle in degrees, 0 to 90; with nargout=2 also the intersection point [x y] of the fitted
    lines (NaN for parallel lines).

    Example: fitangle([[0, 0], [1, 0.01], [2, 0], [3, -0.01]], [[0, 0], [0.01, 1], [-0.01, 2], [0, 3]], nargout=2)
    """
    c1, d1 = _fit_line(points1, "points1")
    c2, d2 = _fit_line(points2, "points2")
    cosang = min(1.0, abs(float(d1 @ d2)))
    ang = float(np.degrees(np.arccos(cosang)))
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-12:
        inter = np.array([np.nan, np.nan])
    else:
        t = ((c2[0] - c1[0]) * d2[1] - (c2[1] - c1[1]) * d2[0]) / cross
        inter = c1 + t * d1
    return outputs(nargout, ang, inter)


def caliper(I, startPoint, endPoint, *, Polarity="any", Sigma=1.0, MinStrength=0.2):
    """Edge positions along a measurement line in a gray image (one-dimensional caliper).

    The intensity profile along the segment from startPoint to endPoint ([x y], one-based) is sampled at
    one-pixel spacing with bilinear interpolation, smoothed with a Gaussian of width Sigma samples and
    differentiated. Local extrema of the derivative whose magnitude is at least MinStrength times the
    maximum are edges; Polarity is "any", "positive" (dark to bright along the line) or "negative". Returns
    a dictionary with EdgePositions (distances from the start), EdgePoints (N-by-2 [x y]), Polarity (+1 or -1),
    Strength, and Width: the distance between the first two edges (NaN with fewer than two).

    Example: caliper(padarray(ones(8, 6), [4, 4]), [1, 8], [20, 8])
    """
    from .image_util_m34 import gray, sample_xy
    img, _ = gray(I, "I")
    p0, p1 = vector(startPoint, 2, "startPoint"), vector(endPoint, 2, "endPoint")
    length = float(np.hypot(*(p1 - p0)))
    if length < 2:
        raise ValueError("startPoint and endPoint must be at least two pixels apart")
    pol = choice(Polarity, ("any", "positive", "negative"), "Polarity")
    sg = scalar(Sigma, "Sigma", 0, exclusive_min=True)
    ms = scalar(MinStrength, "MinStrength", 0, 1)
    n = int(np.floor(length)) + 1
    t = np.linspace(0, n - 1, n)
    u = (p1 - p0) / length
    xs, ys = p0[0] + t * u[0], p0[1] + t * u[1]
    prof = sample_xy(img, xs, ys, cval=np.nan)
    prof = np.where(np.isnan(prof), np.nanmean(prof) if np.any(np.isfinite(prof)) else 0, prof)
    der = ndi.gaussian_filter1d(prof, sg, order=1, mode="nearest")
    mag = np.abs(der)
    top = mag.max()
    pos = []
    if top > 0:
        for k in range(1, n - 1):
            if mag[k] >= ms * top and mag[k] >= mag[k - 1] and mag[k] > mag[k + 1]:
                sign = 1 if der[k] > 0 else -1
                if pol == "any" or (pol == "positive") == (sign > 0):
                    den = mag[k - 1] - 2 * mag[k] + mag[k + 1]
                    off = 0.5 * (mag[k - 1] - mag[k + 1]) / den if den != 0 else 0.0
                    pos.append((k + off, sign, mag[k]))
    arr = np.array(pos).reshape(-1, 3)
    d = arr[:, 0]
    return {"EdgePositions": d, "EdgePoints": np.column_stack([p0[0] + d * u[0], p0[1] + d * u[1]]),
            "Polarity": arr[:, 1], "Strength": arr[:, 2],
            "Width": float(d[1] - d[0]) if len(d) >= 2 else float("nan")}


def _resample_closed(shape, n):
    p = np.atleast_2d(real(shape, "shape"))
    if p.shape[1] != 2 or len(p) < 3:
        raise ValueError("Shapes must be N-by-2 contours with at least three points")
    closed = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        raise ValueError("A shape has zero length")
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])


def matchshape(shapeA, shapeB, *, NumPoints=100, AllowReflection=False):
    """Dissimilarity of two closed contours after the best similarity alignment.

    Both N-by-2 contours are resampled to NumPoints equally spaced points, centered and scaled to unit RMS
    radius; the starting point (cyclic shift) and, with AllowReflection, the mirror image are searched, with
    the optimal rotation per candidate. Returns (distance, tform): the RMS point distance of the normalized
    shapes (0 for identical shapes up to similarity) and the transform dictionary mapping shapeB onto shapeA
    (similarity, or affine if a reflection is used). The contour direction must agree.

    Example: matchshape([[0, 0], [2, 0], [2, 1], [0, 1]], [[5, 5], [5, 9], [7, 9], [7, 5]])
    """
    n = scalar(NumPoints, "NumPoints", 8, integer=True)
    a, b = _resample_closed(shapeA, n), _resample_closed(shapeB, n)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    a0, b0 = a - ca, b - cb
    sa, sb = np.sqrt((a0 ** 2).sum(axis=1).mean()), np.sqrt((b0 ** 2).sum(axis=1).mean())
    if sa == 0 or sb == 0:
        raise ValueError("A shape has zero extent")
    an, bn = a0 / sa, b0 / sb
    best = None
    flips = [np.eye(2)] + ([np.diag([1.0, -1.0])] if AllowReflection else [])
    for f in flips:
        bf = bn @ f.T
        for shift in range(n):
            bs = np.roll(bf, shift, axis=0)
            u, _, vt = np.linalg.svd(bs.T @ an)
            r = u @ vt
            if np.linalg.det(r) < 0:
                u[:, -1] *= -1
                r = u @ vt
            err = float(np.sqrt(np.mean(((bs @ r) - an) ** 2) * 2))
            if best is None or err < best[0]:
                best = (err, r, f)
    err, r, f = best
    # a = ca + sa * r^T f (b - cb) / sb for column vectors
    lin = (sa / sb) * (r.T @ f)
    mat = np.eye(3)
    mat[:2, :2] = lin
    mat[:2, 2] = ca - lin @ cb
    kind = "similarity" if np.linalg.det(lin) > 0 else "affine"
    return err, _transform(mat, kind)


def percentileNormalizer(data, *, Percentiles=(1, 99)):
    """Rescale an array so that two percentiles map to 0 and 1, clipping outside values.

    Percentiles = [low high] (0 <= low < high <= 100). Returns (normalized, lowValue, highValue); a constant
    array raises an error.

    Example: percentileNormalizer([1, 2, 3, 4, 5, 100], Percentiles=[0, 80])
    """
    x = _volume(data, "data", ndims=(1, 2, 3, 4))
    lo, hi = vector(Percentiles, 2, "Percentiles")
    if not 0 <= lo < hi <= 100:
        raise ValueError("Percentiles must satisfy 0 <= low < high <= 100")
    a, b = np.percentile(x, [lo, hi])
    if b <= a:
        raise ValueError("The chosen percentiles coincide; the data cannot be normalized")
    return np.clip((x - a) / (b - a), 0, 1), float(a), float(b)


def extractpatches(I, patchSize, *, Stride=None):
    """Cut a gray or multichannel image into equally sized patches on a regular grid.

    patchSize is [rows cols] (or one value); Stride defaults to patchSize (no overlap) and may be a scalar or
    [rows cols]. Only complete patches are returned. Returns (patches, positions): patches is H-by-W-by-N
    (gray) or H-by-W-by-C-by-N, positions an N-by-2 array of one-based [row col] of the top-left corners,
    in row-major order.

    Example: extractpatches(magic(6), [3, 3])
    """
    a = np.asarray(I)
    if a.dtype.kind not in "biuf" or a.ndim not in (2, 3) or a.size == 0:
        raise ValueError("I must be a nonempty gray or multichannel image")
    ps = real(patchSize, "patchSize").reshape(-1)
    ps = np.repeat(ps, 2) if ps.size == 1 else ps
    if ps.size != 2 or np.any(ps < 1) or np.any(ps != np.floor(ps)):
        raise ValueError("patchSize must hold positive integers")
    ph, pw = int(ps[0]), int(ps[1])
    if ph > a.shape[0] or pw > a.shape[1]:
        raise ValueError("patchSize exceeds the image size")
    if Stride is None:
        sh, sw = ph, pw
    else:
        st = real(Stride, "Stride").reshape(-1)
        st = np.repeat(st, 2) if st.size == 1 else st
        if st.size != 2 or np.any(st < 1) or np.any(st != np.floor(st)):
            raise ValueError("Stride must hold positive integers")
        sh, sw = int(st[0]), int(st[1])
    rows = range(0, a.shape[0] - ph + 1, sh)
    cols = range(0, a.shape[1] - pw + 1, sw)
    pos = [(r, c) for r in rows for c in cols]
    patches = np.stack([a[r:r + ph, c:c + pw] for r, c in pos], axis=-1)
    return patches, np.array(pos, int) + 1


def densityMap(points, imageSize, *, Sigma=4):
    """Gaussian density map of point annotations (each point contributes one unit of mass).

    points is N-by-2 one-based [x y]; imageSize is [rows cols]. Each point adds a Gaussian of width Sigma,
    renormalized inside the image so that it contributes exactly 1 even near the border; the map therefore
    sums to the number of points inside the image. Returns the rows-by-cols map.

    Example: densityMap([[5, 5], [12, 8]], [16, 20], Sigma=2)
    """
    size = vector(imageSize, 2, "imageSize")
    if np.any(size < 1) or np.any(size != np.floor(size)):
        raise ValueError("imageSize must be positive integers [rows cols]")
    sg = scalar(Sigma, "Sigma", 0, exclusive_min=True)
    p = np.zeros((0, 2)) if np.asarray(points).size == 0 else np.atleast_2d(real(points, "points"))
    if p.size and p.shape[1] != 2:
        raise ValueError("points must be an N-by-2 array")
    rows, cols = int(size[0]), int(size[1])
    yy, xx = np.mgrid[1:rows + 1, 1:cols + 1].astype(float)
    out = np.zeros((rows, cols))
    for x, y in p:
        if not (1 <= x <= cols and 1 <= y <= rows):
            continue
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sg ** 2))
        out += g / g.sum()
    return out


def anomalyDetectionMetrics(scores, labels):
    """Threshold-free and best-threshold quality measures of anomaly scores.

    scores are real anomaly scores (higher = more anomalous) and labels the true classes (1 anomalous, 0
    normal), both vectors of equal length with both classes present. Returns a dictionary with AUC (ROC area,
    ties counted half), AveragePrecision, the ROC curve (FPR, TPR, Thresholds), OptimalThreshold (maximum
    Youden index), and at that threshold Precision, Recall, F1, Accuracy and ConfusionMatrix [[TN FP], [FN TP]].

    Example: anomalyDetectionMetrics([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    """
    s = real(scores, "scores").reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if y.size != s.size or y.dtype.kind not in "biuf" or not np.all(np.isin(y, (0, 1))):
        raise ValueError("labels must be a 0/1 vector with one entry per score")
    y = y.astype(int)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        raise ValueError("Both normal and anomalous samples are required")
    thr = np.unique(s)[::-1]
    tp = np.array([((s >= t) & (y == 1)).sum() for t in thr], float)
    fp = np.array([((s >= t) & (y == 0)).sum() for t in thr], float)
    tpr = np.concatenate([[0], tp / pos])
    fpr = np.concatenate([[0], fp / neg])
    auc = float(np.trapezoid(tpr, fpr))
    prec = tp / (tp + fp)
    rec = tp / pos
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))
    k = int(np.argmax(tpr[1:] - fpr[1:]))
    t_opt = float(thr[k])
    pred = s >= t_opt
    tn_, fp_ = int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum())
    fn_, tp_ = int((~pred & (y == 1)).sum()), int((pred & (y == 1)).sum())
    p_, r_ = tp_ / (tp_ + fp_), tp_ / pos
    return {"AUC": auc, "AveragePrecision": ap, "FPR": fpr, "TPR": tpr, "Thresholds": thr,
            "OptimalThreshold": t_opt, "Precision": float(p_), "Recall": float(r_),
            "F1": float(2 * p_ * r_ / (p_ + r_)) if p_ + r_ > 0 else 0.0,
            "Accuracy": float((tp_ + tn_) / len(y)), "ConfusionMatrix": np.array([[tn_, fp_], [fn_, tp_]])}
