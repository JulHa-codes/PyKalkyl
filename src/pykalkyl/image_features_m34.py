"""M34 local-feature detectors, descriptors and feature-point containers (pure NumPy/SciPy)."""

import numpy as np
from scipy import ndimage as ndi

from .image_util_m34 import choice, gray, real, scalar, vector


def _gray(I):
    img, _ = gray(I, "I")
    return img


def _point_set(kind, loc, scale=None, metric=None, orientation=None, extra=None):
    loc = np.asarray(loc, float).reshape(-1, 2)
    n = len(loc)
    out = {"Type": kind, "Location": loc, "Count": n,
           "Scale": np.ones(n) if scale is None else np.asarray(scale, float).reshape(-1),
           "Metric": np.zeros(n) if metric is None else np.asarray(metric, float).reshape(-1),
           "Orientation": np.zeros(n) if orientation is None else np.asarray(orientation, float).reshape(-1)}
    if extra:
        out.update(extra)
    return out


def _sorted(points):
    order = np.argsort(-points["Metric"], kind="stable")
    for key in ("Location", "Scale", "Metric", "Orientation"):
        points[key] = points[key][order]
    return points


def _local_max_mask(stack, threshold):
    """3-D (scale, row, column) non-maximum suppression with a minimum value."""
    mx = ndi.maximum_filter(stack, size=3, mode="constant", cval=-np.inf)
    return (stack == mx) & (stack > threshold)


# ----------------------------------------------------------------------------- SURF

def _box_sum(padded, pad, top, left, h, w, shape):
    """Sum over the h-by-w window whose top-left corner is offset (top, left) from each pixel."""
    ii = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1))
    ii[1:, 1:] = padded.cumsum(0).cumsum(1)
    r0 = pad + top
    c0 = pad + left
    r1, c1 = r0 + h, c0 + w
    return (ii[r1:r1 + shape[0], c1:c1 + shape[1]] - ii[r0:r0 + shape[0], c1:c1 + shape[1]]
            - ii[r1:r1 + shape[0], c0:c0 + shape[1]] + ii[r0:r0 + shape[0], c0:c0 + shape[1]])


def detectSURFFeatures(I, *, MetricThreshold=1000, NumOctaves=3, NumScaleLevels=4):
    """Blob detector using box-filter determinant-of-Hessian responses over several filter sizes.

    Box filters of growing size (9, 15, 21, 27 for the first octave, doubling step per octave) approximate
    second Gaussian derivatives on an integral image; the response is the normalized determinant for an image
    scaled to 0..255. Points are local maxima in position and scale above MetricThreshold. Returns a
    dictionary with Location ([x y], one-based), Scale (1.2*size/9), Metric, Orientation (always 0 here, the
    dominant-orientation step is omitted), Count and SignOfLaplacian; strongest first.

    Example: detectSURFFeatures(padarray(ones(9, 9), [20, 20]) * 0.8, MetricThreshold=100)
    """
    img = _gray(I) * 255.0
    thr = scalar(MetricThreshold, "MetricThreshold", 0)
    octaves = scalar(NumOctaves, "NumOctaves", 1, 6, integer=True)
    levels = scalar(NumScaleLevels, "NumScaleLevels", 3, 8, integer=True)
    pad = 6 * 2 ** (octaves - 1) * levels // 2 + 12
    padded = np.pad(img, pad, mode="edge")
    shape = img.shape
    found = []
    base = 9
    for o in range(octaves):
        step = 6 * 2 ** o
        sizes = [base + k * step for k in range(levels)]
        base = sizes[1]
        resp, lap = [], []
        for size in sizes:
            ell = size // 3
            half = (3 * ell) // 2
            # second-derivative lobes: rows split into three bands of height ell, columns 2*ell-1 wide
            w = 2 * ell - 1
            cl = -(w // 2)
            top = _box_sum(padded, pad, -half, cl, ell, w, shape)
            mid = _box_sum(padded, pad, -half + ell, cl, ell, w, shape)
            bot = _box_sum(padded, pad, -half + 2 * ell, cl, ell, w, shape)
            dyy = top - 2 * mid + bot
            left = _box_sum(padded, pad, cl, -half, w, ell, shape)
            cen = _box_sum(padded, pad, cl, -half + ell, w, ell, shape)
            right = _box_sum(padded, pad, cl, -half + 2 * ell, w, ell, shape)
            dxx = left - 2 * cen + right
            a = _box_sum(padded, pad, -ell, -ell, ell, ell, shape)
            b = _box_sum(padded, pad, -ell, 1, ell, ell, shape)
            c = _box_sum(padded, pad, 1, -ell, ell, ell, shape)
            d = _box_sum(padded, pad, 1, 1, ell, ell, shape)
            dxy = a + d - b - c
            area = float(size * size)
            det = (dxx * dyy - (0.9 * dxy) ** 2) / area ** 2
            margin = size // 2 + 1
            det[:margin], det[-margin:], det[:, :margin], det[:, -margin:] = 0, 0, 0, 0
            resp.append(det)
            lap.append(np.sign(dxx + dyy))
        stack = np.stack(resp)
        mask = _local_max_mask(stack, thr)
        mask[0] = mask[-1] = False
        for k, y, x in zip(*np.nonzero(mask)):
            found.append((x + 1, y + 1, 1.2 * sizes[k] / 9, stack[k, y, x], lap[k][y, x]))
    if not found:
        pts = _point_set("SURFPoints", np.zeros((0, 2)), extra={"SignOfLaplacian": np.zeros(0)})
        return pts
    arr = np.array(found)
    pts = _point_set("SURFPoints", arr[:, :2], arr[:, 2], arr[:, 3], extra={"SignOfLaplacian": arr[:, 4]})
    order = np.argsort(-pts["Metric"], kind="stable")
    kept = []
    for i in order:
        if all(np.hypot(*(pts["Location"][i] - pts["Location"][j])) > 0.5 * max(pts["Scale"][i], pts["Scale"][j])
               for j in kept):
            kept.append(i)
    order = np.array(kept)
    for key in ("Location", "Scale", "Metric", "Orientation", "SignOfLaplacian"):
        pts[key] = pts[key][order]
    pts["Count"] = len(order)
    return pts


# ----------------------------------------------------------------------------- SIFT

def detectSIFTFeatures(I, *, ContrastThreshold=0.0133, EdgeThreshold=10, NumLayersInOctave=3, Sigma=1.6, NumOctaves=None):
    """Scale-invariant keypoints from extrema of a difference-of-Gaussians scale space.

    A Gaussian pyramid with NumLayersInOctave layers per octave starts at Sigma; keypoints are 3-D extrema
    of the difference images whose magnitude exceeds ContrastThreshold/2 and whose principal-curvature ratio
    is below EdgeThreshold. Locations have integer pixel precision (no sub-pixel refinement). Each keypoint
    receives the dominant gradient orientation of its neighborhood (additional peaks above 80 percent
    give extra keypoints). Returns a dictionary with Location ([x y], one-based), Scale (sigma), Metric
    (|DoG|), Orientation (radians) and Count, strongest first.

    Example: detectSIFTFeatures(padarray(ones(11, 11), [25, 25]) * 0.8)
    """
    img = _gray(I)
    ct = scalar(ContrastThreshold, "ContrastThreshold", 0)
    edge = scalar(EdgeThreshold, "EdgeThreshold", 1, exclusive_min=True)
    s = scalar(NumLayersInOctave, "NumLayersInOctave", 1, 6, integer=True)
    sigma0 = scalar(Sigma, "Sigma", 0, exclusive_min=True)
    max_oct = int(np.floor(np.log2(min(img.shape)))) - 3
    octaves = max_oct if NumOctaves is None else min(scalar(NumOctaves, "NumOctaves", 1, integer=True), max_oct)
    octaves = max(octaves, 1)
    k = 2.0 ** (1.0 / s)
    found = []
    base = img
    for o in range(octaves):
        sigmas = [sigma0 * k ** i for i in range(s + 3)]
        gs = [ndi.gaussian_filter(base, sigmas[0], mode="nearest")]
        for i in range(1, s + 3):
            inc = np.sqrt(sigmas[i] ** 2 - sigmas[i - 1] ** 2)
            gs.append(ndi.gaussian_filter(gs[-1], inc, mode="nearest"))
        dog = np.stack([gs[i + 1] - gs[i] for i in range(s + 2)])
        mx = ndi.maximum_filter(dog, size=3, mode="nearest")
        mn = ndi.minimum_filter(dog, size=3, mode="nearest")
        cand = ((dog == mx) | (dog == mn)) & (np.abs(dog) > 0.5 * ct)
        cand[0] = cand[-1] = False
        cand[:, :2] = cand[:, -2:] = False
        cand[:, :, :2] = cand[:, :, -2:] = False
        for li, y, x in zip(*np.nonzero(cand)):
            d = dog[li]
            dxx = d[y, x + 1] + d[y, x - 1] - 2 * d[y, x]
            dyy = d[y + 1, x] + d[y - 1, x] - 2 * d[y, x]
            dxy = (d[y + 1, x + 1] - d[y + 1, x - 1] - d[y - 1, x + 1] + d[y - 1, x - 1]) / 4
            det = dxx * dyy - dxy ** 2
            tr = dxx + dyy
            if det <= 0 or tr ** 2 * edge >= (edge + 1) ** 2 * det:
                continue
            sig_oct = sigmas[li]
            g = gs[li]
            gy, gx = np.gradient(g)
            rad = int(round(3 * 1.5 * sig_oct))
            y0, y1, x0, x1 = max(1, y - rad), min(g.shape[0] - 1, y + rad + 1), max(1, x - rad), min(g.shape[1] - 1, x + rad + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            wgt = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * (1.5 * sig_oct) ** 2))
            mag = np.hypot(gx[y0:y1, x0:x1], gy[y0:y1, x0:x1]) * wgt
            ang = np.arctan2(gy[y0:y1, x0:x1], gx[y0:y1, x0:x1]) % (2 * np.pi)
            hist = np.bincount((ang / (2 * np.pi) * 36).astype(int).ravel() % 36, weights=mag.ravel(), minlength=36)
            hist = (np.roll(hist, 1) + 2 * hist + np.roll(hist, -1)) / 4
            peak = hist.max()
            if peak <= 0:
                continue
            for b in np.nonzero((hist >= 0.8 * peak) & (hist > np.roll(hist, 1)) & (hist > np.roll(hist, -1)))[0]:
                theta = (b + 0.5) / 36 * 2 * np.pi
                found.append(((x * 2 ** o) + 1, (y * 2 ** o) + 1, sig_oct * 2 ** o, abs(dog[li, y, x]), theta))
        base = gs[s][::2, ::2]
    if not found:
        return _point_set("SIFTPoints", np.zeros((0, 2)))
    arr = np.array(found)
    return _sorted(_point_set("SIFTPoints", arr[:, :2], arr[:, 2], arr[:, 3], arr[:, 4]))


# ----------------------------------------------------------------------------- FAST-based (ORB, BRISK)

def _fast_levels(img, scales, min_contrast, min_quality):
    from .image_vision_m28 import detectFASTFeatures
    out = []
    for sc in scales:
        lev = img if sc == 1 else ndi.zoom(ndi.gaussian_filter(img, 0.5 * sc), 1 / sc, order=1)
        if min(lev.shape) < 16:
            continue
        loc, met = detectFASTFeatures(lev, MinContrast=min_contrast, MinQuality=min_quality, nargout=2)
        loc = np.asarray(loc, float).reshape(-1, 2)
        met = np.asarray(met, float).reshape(-1)
        for p, m in zip(loc, met):
            out.append((p[0], p[1], sc, m, lev))
    return out


def _harris_at(lev, x, y):
    gy, gx = np.gradient(ndi.gaussian_filter(lev, 1.0))
    sxx = ndi.gaussian_filter(gx * gx, 1.5)
    syy = ndi.gaussian_filter(gy * gy, 1.5)
    sxy = ndi.gaussian_filter(gx * gy, 1.5)
    r = sxx * syy - sxy ** 2 - 0.04 * (sxx + syy) ** 2
    return r[int(y) - 1, int(x) - 1]


def detectORBFeatures(I, *, ScaleFactor=1.2, NumLevels=4, MinContrast=0.2, MinQuality=0.1, NumPoints=500):
    """Oriented FAST corners over an image pyramid, ranked by their Harris response.

    FAST-9 corners are found on NumLevels pyramid levels (each ScaleFactor smaller than the last), ranked
    per level by the Harris measure, and the best NumPoints in total are kept. Every corner gets an orientation
    from the intensity centroid of its circular neighborhood (radius 15 at that level; corners closer to the
    border are dropped). Returns a dictionary with Location ([x y] in the original image, one-based),
    Scale (pyramid scale), Metric (Harris response), Orientation (radians) and Count.

    Example: detectORBFeatures(padarray(ones(24, 24), [30, 30]), NumLevels=2)
    """
    img = _gray(I)
    sf = scalar(ScaleFactor, "ScaleFactor", 1, exclusive_min=True)
    nl = scalar(NumLevels, "NumLevels", 1, 8, integer=True)
    n_keep = scalar(NumPoints, "NumPoints", 1, integer=True)
    scales = [sf ** k for k in range(nl)]
    cands = _fast_levels(img, scales, scalar(MinContrast, "MinContrast", 0), scalar(MinQuality, "MinQuality", 0, 1))
    rows = []
    r = 15
    cache = {}
    for x, y, sc, _m, lev in cands:
        if x - 1 < r or y - 1 < r or x - 1 >= lev.shape[1] - r or y - 1 >= lev.shape[0] - r:
            continue
        if id(lev) not in cache:
            gy, gx = np.gradient(ndi.gaussian_filter(lev, 1.0))
            sxx, syy, sxy = (ndi.gaussian_filter(v, 1.5) for v in (gx * gx, gy * gy, gx * gy))
            cache[id(lev)] = sxx * syy - sxy ** 2 - 0.04 * (sxx + syy) ** 2
        score = cache[id(lev)][int(y) - 1, int(x) - 1]
        patch = lev[int(y) - 1 - r:int(y) + r, int(x) - 1 - r:int(x) + r]
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = xx ** 2 + yy ** 2 <= r * r
        m10, m01 = (patch * xx * disk).sum(), (patch * yy * disk).sum()
        rows.append(((x - 0.5) * sc + 0.5, (y - 0.5) * sc + 0.5, sc, score, np.arctan2(m01, m10)))
    if not rows:
        return _point_set("ORBPoints", np.zeros((0, 2)))
    arr = np.array(rows)
    arr = arr[np.argsort(-arr[:, 3], kind="stable")][:n_keep]
    return _point_set("ORBPoints", arr[:, :2], arr[:, 2], arr[:, 3], arr[:, 4])


def detectBRISKFeatures(I, *, MinContrast=0.2, MinQuality=0.1, NumOctaves=4):
    """Scale-space FAST corners with suppression of nearby weaker detections.

    FAST-9 detection runs on octaves and intra-octaves (scale factors 1, 1.5, 2, 3, ...; NumOctaves octaves)
    and detections within one scale-radius of a stronger one are removed. Positions are at integer
    precision of their level (no sub-pixel or scale interpolation). Returns a dictionary with Location
    ([x y], one-based), Scale, Metric (FAST contrast), Orientation (0) and Count, strongest first.

    Example: detectBRISKFeatures(padarray(ones(24, 24), [20, 20]), NumOctaves=2)
    """
    img = _gray(I)
    no = scalar(NumOctaves, "NumOctaves", 1, 6, integer=True)
    scales = []
    for o in range(no):
        scales += [2.0 ** o, 1.5 * 2.0 ** o]
    cands = _fast_levels(img, scales, scalar(MinContrast, "MinContrast", 0), scalar(MinQuality, "MinQuality", 0, 1))
    if not cands:
        return _point_set("BRISKPoints", np.zeros((0, 2)))
    arr = np.array([((x - 0.5) * sc + 0.5, (y - 0.5) * sc + 0.5, sc, m) for x, y, sc, m, _ in cands])
    arr = arr[np.argsort(-arr[:, 3], kind="stable")]
    kept = []
    for row in arr:
        if all(np.hypot(row[0] - k[0], row[1] - k[1]) > max(row[2], k[2]) for k in kept):
            kept.append(row)
    kept = np.array(kept)
    return _point_set("BRISKPoints", kept[:, :2], kept[:, 2], kept[:, 3])


# ----------------------------------------------------------------------------- KAZE

def detectKAZEFeatures(I, *, Threshold=0.0001, NumOctaves=3, NumScaleLevels=4):
    """Blob detector on a nonlinear (edge-preserving) diffusion scale space.

    The image is evolved by explicit Perona-Malik diffusion to the times t = sigma^2/2 for
    sigma = 1.6*2^(o + s/NumScaleLevels); the scale-normalized determinant of the Hessian is evaluated at each
    level and 3-D maxima above Threshold are kept. All levels are computed at full resolution. Returns a
    dictionary with Location ([x y], one-based), Scale (sigma), Metric, Orientation (0) and Count, strongest
    first.

    Example: detectKAZEFeatures(padarray(ones(11, 11), [20, 20]) * 0.8, NumOctaves=1, NumScaleLevels=3)
    """
    img = _gray(I)
    thr = scalar(Threshold, "Threshold", 0)
    octaves = scalar(NumOctaves, "NumOctaves", 1, 5, integer=True)
    levels = scalar(NumScaleLevels, "NumScaleLevels", 2, 8, integer=True)
    smooth = ndi.gaussian_filter(img, 1.0, mode="nearest")
    gy, gx = np.gradient(smooth)
    mag = np.hypot(gx, gy)
    kcon = np.percentile(mag, 70) if mag.max() > 0 else 1.0
    kcon = kcon if kcon > 1e-6 else 1e-6
    sigmas = [1.6 * 2 ** (o + s / levels) for o in range(octaves) for s in range(levels)]
    cur = ndi.gaussian_filter(img, 1.6, mode="nearest")
    t_now = 1.6 ** 2 / 2
    resp = []
    for sg in sigmas:
        t_target = sg ** 2 / 2
        while t_now < t_target - 1e-9:
            dt = min(0.2, t_target - t_now)
            gyy, gxx = np.gradient(ndi.gaussian_filter(cur, 1.0, mode="nearest"))
            cond = 1.0 / (1.0 + (np.hypot(gxx, gyy) / kcon) ** 2)
            fy, fx = np.gradient(cur)
            div = np.gradient(cond * fy, axis=0) + np.gradient(cond * fx, axis=1)
            cur = cur + dt * div
            t_now += dt
        lx = ndi.gaussian_filter(cur, 1.0, order=(0, 1), mode="nearest")
        ly = ndi.gaussian_filter(cur, 1.0, order=(1, 0), mode="nearest")
        lxx = np.gradient(lx, axis=1)
        lyy = np.gradient(ly, axis=0)
        lxy = np.gradient(lx, axis=0)
        det = sg ** 4 * (lxx * lyy - lxy ** 2)
        m = int(2 * sg)
        det[:m], det[-m:], det[:, :m], det[:, -m:] = 0, 0, 0, 0
        resp.append(det)
    stack = np.stack(resp)
    mask = _local_max_mask(stack, thr)
    rows = [(x + 1, y + 1, sigmas[k], stack[k, y, x]) for k, y, x in zip(*np.nonzero(mask))]
    if not rows:
        return _point_set("KAZEPoints", np.zeros((0, 2)))
    arr = np.array(rows)
    return _sorted(_point_set("KAZEPoints", arr[:, :2], arr[:, 2], arr[:, 3]))


# ----------------------------------------------------------------------------- MSER

def detectMSERFeatures(I, *, ThresholdDelta=2, RegionAreaRange=(30, 14000), MaxAreaVariation=0.25):
    """Maximally stable extremal regions (dark and bright) of a gray image.

    The image is quantized to 256 levels. For every threshold the 4-connected components of the
    sub-level and super-level sets are labeled; a component's area change over +-delta levels
    (delta = ThresholdDelta percent of the range, at least 1), relative to its area, is its instability.
    For each branch the threshold with the smallest instability below MaxAreaVariation and an area in
    RegionAreaRange is kept. Returns a dictionary with PixelList (list of [x y] arrays, one-based),
    Location (centroids), Axes (major and minor axis length of the equivalent ellipse), Orientation
    (radians), Area and Count.

    Example: detectMSERFeatures(padarray(ones(12, 12), [10, 10]) * 0.8, RegionAreaRange=[20, 400])
    """
    img = _gray(I)
    delta = max(1, int(round(scalar(ThresholdDelta, "ThresholdDelta", 0, 100) / 100 * 255)))
    lo, hi = vector(RegionAreaRange, 2, "RegionAreaRange")
    if lo < 1 or hi < lo:
        raise ValueError("RegionAreaRange must be [min max] with 1 <= min <= max")
    maxvar = scalar(MaxAreaVariation, "MaxAreaVariation", 0, exclusive_min=True)
    span = img.max() - img.min()
    q = np.zeros(img.shape, int) if span == 0 else np.round((img - img.min()) / span * 255).astype(int)
    regions = {}
    for polarity in (0, 1):
        lev = q if polarity == 0 else 255 - q
        labels, areas = {}, {}
        for t in range(256):
            lab, n = ndi.label(lev <= t)
            labels[t] = lab
            areas[t] = np.bincount(lab.ravel(), minlength=n + 1)
        best = {}
        for t in range(delta, 256 - delta):
            lab = labels[t]
            n = lab.max()
            if n == 0:
                continue
            idx = np.arange(1, n + 1)
            mins = ndi.minimum_position(lev, lab, idx)
            for comp, pos in zip(idx, mins):
                a0 = areas[t][comp]
                if a0 < lo or a0 > hi:
                    continue
                a_hi = areas[t + delta][labels[t + delta][pos]]
                a_lo = areas[t - delta][labels[t - delta][pos]] if lev[pos] <= t - delta else 0
                var = (a_hi - a_lo) / a0
                key = (polarity, pos)
                if var < maxvar and (key not in best or var < best[key][0]):
                    best[key] = (var, t, comp)
        for key, (var, t, comp) in best.items():
            ys, xs = np.nonzero(labels[t] == comp)
            sig = (frozenset(zip(ys.tolist(), xs.tolist())))
            regions[sig] = (ys, xs)
    pix, loc, axes, orient, area = [], [], [], [], []
    for sig, (ys, xs) in regions.items():
        pts = np.column_stack([xs + 1, ys + 1])
        pix.append(pts)
        c = pts.mean(axis=0)
        cov = np.cov((pts - c).T) if len(pts) > 1 else np.zeros((2, 2))
        vals, vecs = np.linalg.eigh(cov + 1e-12 * np.eye(2))
        axes.append([4 * np.sqrt(vals[1]), 4 * np.sqrt(vals[0])])
        orient.append(np.arctan2(vecs[1, 1], vecs[0, 1]))
        loc.append(c)
        area.append(len(pts))
    n = len(pix)
    return {"Type": "MSERRegions", "PixelList": pix, "Location": np.array(loc).reshape(-1, 2),
            "Axes": np.array(axes).reshape(-1, 2), "Orientation": np.array(orient), "Area": np.array(area, float),
            "Count": n}


# ----------------------------------------------------------------------------- descriptors

def _unpack_points(points, label="points"):
    if isinstance(points, dict):
        if "Location" not in points:
            raise ValueError(f"{label} must be a feature-point dictionary or an N-by-2 array")
        loc = np.asarray(points["Location"], float).reshape(-1, 2)
        n = len(loc)
        scale = np.asarray(points.get("Scale", np.ones(n)), float).reshape(-1)
        ori = np.asarray(points.get("Orientation", np.zeros(n)), float).reshape(-1)
        return loc, scale, ori, True
    loc = np.atleast_2d(real(points, label))
    if loc.shape[1] != 2:
        raise ValueError(f"{label} must be a feature-point dictionary or an N-by-2 array")
    return loc, np.ones(len(loc)), np.zeros(len(loc)), False


def _grid_descriptor(gx, gy, x, y, sigma, theta, cells, samples, spacing_factor, bins, gauss):
    """Rotated, scaled grid descriptor; returns the cells*cells*bins histogram."""
    n = cells * samples
    offs = (np.arange(n) - (n - 1) / 2) * spacing_factor * sigma
    uu, vv = np.meshgrid(offs, offs)
    c, s = np.cos(theta), np.sin(theta)
    px = x - 1 + c * uu - s * vv
    py = y - 1 + s * uu + c * vv
    dx = ndi.map_coordinates(gx, [py, px], order=1, mode="nearest")
    dy = ndi.map_coordinates(gy, [py, px], order=1, mode="nearest")
    rx, ry = c * dx + s * dy, -s * dx + c * dy
    w = np.exp(-(uu ** 2 + vv ** 2) / (2 * (gauss * n * spacing_factor * sigma / 2) ** 2))
    return rx * w, ry * w, w


def extractFeatures(I, points, *, Method="Auto", BlockSize=11):
    """Compute descriptors around feature points of a gray image.

    points is an N-by-2 array of one-based [x y] positions or a detector dictionary (its Scale and
    Orientation are used). Method "Block"/"Auto": the BlockSize-by-BlockSize patch (odd) as a row of N-by-
    BlockSize^2 values; "SIFT": 128 gradient-orientation histogram values (4x4 cells, 8 bins, sampled at
    spacing 0.75*Scale and rotated by Orientation, normalized, clipped at 0.2 and renormalized); "SURF": 64
    values (sums of dx, dy, |dx|, |dy| over 4x4 subregions of 5x5 samples at spacing Scale, normalized).
    Points whose support leaves the image are dropped. Returns (features, validPoints) with validPoints in
    the same form as the input.

    Example: extractFeatures(magic(32) / 1024, [[10, 10], [16, 16]], Method="Block", BlockSize=5)
    """
    img = _gray(I)
    method = choice(Method, ("auto", "block", "sift", "surf"), "Method")
    loc, scale, ori, is_dict = _unpack_points(points)
    h, w = img.shape
    feats, keep = [], []
    if method in ("auto", "block"):
        bs = scalar(BlockSize, "BlockSize", 3, integer=True)
        if bs % 2 == 0:
            raise ValueError("BlockSize must be odd")
        r = bs // 2
        for k, (x, y) in enumerate(loc):
            xi, yi = int(round(x)) - 1, int(round(y)) - 1
            if xi - r < 0 or yi - r < 0 or xi + r >= w or yi + r >= h:
                continue
            feats.append(img[yi - r:yi + r + 1, xi - r:xi + r + 1].reshape(-1))
            keep.append(k)
    else:
        sm = ndi.gaussian_filter(img, 1.0, mode="nearest")
        gy, gx = np.gradient(sm)
        for k, (x, y) in enumerate(loc):
            sg = scale[k] if is_dict else 1.6
            extent = (6.0 if method == "sift" else 10.0) * sg * np.sqrt(2.0)
            if x - 1 - extent < 0 or y - 1 - extent < 0 or x - 1 + extent >= w or y - 1 + extent >= h:
                continue
            if method == "sift":
                rx, ry, wt = _grid_descriptor(gx, gy, x, y, sg, ori[k], 4, 4, 0.75, 8, 1.0)
                mag = np.hypot(rx, ry)
                ang = np.arctan2(ry, rx) % (2 * np.pi)
                pos = ang / (2 * np.pi) * 8
                b0 = np.floor(pos).astype(int) % 8
                f1 = pos - np.floor(pos)
                desc = np.zeros((4, 4, 8))
                cell = np.arange(16) // 4
                ci, cj = np.meshgrid(cell, cell, indexing="ij")
                np.add.at(desc, (ci, cj, b0), mag * (1 - f1))
                np.add.at(desc, (ci, cj, (b0 + 1) % 8), mag * f1)
                d = desc.reshape(-1)
                d = d / max(np.linalg.norm(d), 1e-12)
                d = np.minimum(d, 0.2)
                d = d / max(np.linalg.norm(d), 1e-12)
            else:
                rx, ry, wt = _grid_descriptor(gx, gy, x, y, sg, ori[k], 4, 5, 1.0, 4, 1.0)
                desc = np.zeros((4, 4, 4))
                cell = np.arange(20) // 5
                ci, cj = np.meshgrid(cell, cell, indexing="ij")
                for ch, v in enumerate((rx, ry, np.abs(rx), np.abs(ry))):
                    np.add.at(desc[..., ch], (ci, cj), v)
                d = desc.reshape(-1)
                d = d / max(np.linalg.norm(d), 1e-12)
            feats.append(d)
            keep.append(k)
    dim = len(feats[0]) if feats else (bs * bs if method in ("auto", "block") else (128 if method == "sift" else 64))
    features = np.array(feats).reshape(len(feats), dim)
    if is_dict:
        valid = dict(points)
        for key in ("Location", "Scale", "Metric", "Orientation", "SignOfLaplacian"):
            if key in valid:
                valid[key] = np.asarray(valid[key])[keep]
        valid["Count"] = len(keep)
    else:
        valid = loc[keep]
    return features, valid


# ----------------------------------------------------------------------------- point containers

def _constructor(kind, Location, Scale=1, Metric=0, Orientation=0, extra=None):
    loc = np.atleast_2d(real(Location, "Location"))
    if loc.shape[1] != 2:
        raise ValueError("Location must be an N-by-2 array of [x y] positions")
    n = len(loc)

    def per_point(v, name, positive=False):
        a = np.broadcast_to(real(v, name).reshape(-1), (n,)) if np.asarray(v).size in (1, n) else None
        if a is None:
            raise ValueError(f"{name} must be a scalar or have one value per point")
        if positive and np.any(a <= 0):
            raise ValueError(f"{name} must be positive")
        return a.copy()

    return _point_set(kind, loc, per_point(Scale, "Scale", True), per_point(Metric, "Metric"),
                      per_point(Orientation, "Orientation"), extra)


def cornerPoints(Location, *, Metric=0):
    """Container for corner locations (N-by-2 [x y]) with a strength value per point.

    Metric is a scalar or one value per point. Returns a dictionary with Location, Metric, Count and
    unit Scale.

    Example: cornerPoints([[5, 7], [9, 2]], Metric=[0.4, 0.9])
    """
    return _constructor("cornerPoints", Location, 1, Metric)


def SURFPoints(Location, *, Scale=6, Metric=0, Orientation=0, SignOfLaplacian=0):
    """Container for blob locations with scale, metric, orientation (radians) and sign of the Laplacian.

    Location is N-by-2 [x y]; Scale (>= 1.6 in typical use), Metric, Orientation and SignOfLaplacian are
    scalars or per-point vectors. Returns a dictionary usable with extractFeatures.

    Example: SURFPoints([[10, 12]], Scale=3.6, Metric=900)
    """
    return _constructor("SURFPoints", Location, Scale, Metric, Orientation,
                        {"SignOfLaplacian": np.broadcast_to(real(SignOfLaplacian, "SignOfLaplacian").reshape(-1),
                                                            (max(1, len(np.atleast_2d(Location))),)).copy()})


def SIFTPoints(Location, *, Scale=1.6, Metric=0, Orientation=0):
    """Container for scale-invariant keypoints: locations, scales, metric and orientation (radians).

    Example: SIFTPoints([[10, 12], [3, 4]], Scale=[1.6, 3.2])
    """
    return _constructor("SIFTPoints", Location, Scale, Metric, Orientation)


def BRISKPoints(Location, *, Scale=12, Metric=0, Orientation=0):
    """Container for BRISK-style keypoints: locations, scale, metric and orientation (radians).

    Example: BRISKPoints([[10, 12]], Scale=12, Metric=0.5)
    """
    return _constructor("BRISKPoints", Location, Scale, Metric, Orientation)


def KAZEPoints(Location, *, Scale=1.6, Metric=0, Orientation=0):
    """Container for KAZE-style keypoints: locations, scale, metric and orientation (radians).

    Example: KAZEPoints([[10, 12]], Scale=3.2, Metric=0.01)
    """
    return _constructor("KAZEPoints", Location, Scale, Metric, Orientation)


def ORBPoints(Location, *, Scale=1, Metric=0, Orientation=0):
    """Container for ORB-style keypoints: locations, pyramid scale, metric and orientation (radians).

    Example: ORBPoints([[10, 12]], Scale=1.2, Orientation=0.5)
    """
    return _constructor("ORBPoints", Location, Scale, Metric, Orientation)


def binaryFeatures(featureVectors):
    """Container for binary descriptors stored as bytes (N-by-B uint8 array, 8 bits per byte).

    Returns a dictionary with Features, NumBits and NumFeatures, plus unpacked Bits (N-by-8B logical)
    for convenient Hamming-distance computations.

    Example: binaryFeatures([[255, 0], [15, 1]])
    """
    a = np.atleast_2d(np.asarray(featureVectors))
    if a.dtype.kind not in "biu" or a.size == 0 or (a.dtype.kind in "iu" and (a.min() < 0 or a.max() > 255)):
        raise ValueError("featureVectors must be a nonempty array of byte values 0..255")
    a = a.astype(np.uint8)
    return {"Features": a, "NumBits": int(a.shape[1] * 8), "NumFeatures": int(a.shape[0]),
            "Bits": np.unpackbits(a, axis=1).astype(bool)}
