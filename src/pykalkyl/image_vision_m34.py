"""M34 computer-vision commands: circle detection, optical flow, stereo, trajectory and detection metrics."""

import numpy as np
from scipy import ndimage as ndi

from .image_registration import _transform
from .image_util_m34 import choice, gray, outputs, real, rng_for, scalar, vector


def _frames(prev, nxt):
    a, _ = gray(prev, "prev")
    b, _ = gray(nxt, "next")
    if a.shape != b.shape:
        raise ValueError("The two frames must have the same size")
    return a, b


def _flow_dict(vx, vy):
    return {"Vx": vx, "Vy": vy, "Magnitude": np.hypot(vx, vy), "Orientation": np.arctan2(vy, vx)}


# ----------------------------------------------------------------------------- circles

def imfindcircles(A, radiusRange, *, ObjectPolarity="bright", Sensitivity=0.85, EdgeThreshold=None, nargout=3):
    """Find circles in a gray image with a gradient-voting circular Hough transform.

    radiusRange is [rmin rmax] (or a single radius) in pixels, ObjectPolarity "bright" or "dark" tells
    whether circles are lighter or darker than the background. Edge pixels (gradient magnitude above
    EdgeThreshold times the maximum, default 0.25) vote for centers at every integer radius along their
    gradient direction. Accumulators are smoothed and normalized by the circumference; maxima above
    1 - Sensitivity (Sensitivity in [0, 1]) are kept, and overlapping circles (centers closer than
    the smaller radius) are removed. Returns (centers [x y] one-based, radii, metric), strongest first.

    Example: imfindcircles(1 - padarray(ones(20, 20), [10, 10]), [5, 12], ObjectPolarity="dark", nargout=3)
    """
    img, _ = gray(A, "A")
    rr = real(radiusRange, "radiusRange").reshape(-1)
    if rr.size == 1:
        rr = np.repeat(rr, 2)
    if rr.size != 2 or rr[0] < 1 or rr[1] < rr[0]:
        raise ValueError("radiusRange must be [rmin rmax] with 1 <= rmin <= rmax")
    pol = choice(ObjectPolarity, ("bright", "dark"), "ObjectPolarity")
    sens = scalar(Sensitivity, "Sensitivity", 0, 1)
    sm = ndi.gaussian_filter(img, 1.0, mode="nearest")
    gy, gx = np.gradient(sm)
    mag = np.hypot(gx, gy)
    et = 0.25 if EdgeThreshold is None else scalar(EdgeThreshold, "EdgeThreshold", 0, 1)
    edge = mag > et * mag.max() if mag.max() > 0 else np.zeros(mag.shape, bool)
    ys, xs = np.nonzero(edge)
    sign = 1.0 if pol == "bright" else -1.0
    ux, uy = sign * gx[ys, xs] / mag[ys, xs], sign * gy[ys, xs] / mag[ys, xs]
    radii = np.arange(int(np.ceil(rr[0])), int(np.floor(rr[1])) + 1)
    if radii.size == 0:
        radii = np.array([int(round(rr[0]))])
    h, w = img.shape
    accs = []
    for r in radii:
        cx = np.round(xs + r * ux).astype(int)
        cy = np.round(ys + r * uy).astype(int)
        ok = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
        acc = np.zeros((h, w))
        np.add.at(acc, (cy[ok], cx[ok]), 1.0)
        accs.append(ndi.gaussian_filter(acc, 1.0) / (2.0 * r))
    stack = np.stack(accs)
    metric = stack.max(axis=0)
    best_r = radii[stack.argmax(axis=0)]
    peaks = (metric == ndi.maximum_filter(metric, size=3, mode="constant")) & (metric > 0.175 + 0.5 * (1 - sens))
    py, px = np.nonzero(peaks)
    order = np.argsort(-metric[py, px], kind="stable")
    kept = []
    for i in order:
        c = (px[i], py[i], best_r[py[i], px[i]], metric[py[i], px[i]])
        if all(np.hypot(c[0] - k[0], c[1] - k[1]) >= max(c[2], k[2]) for k in kept):
            kept.append(c)
    arr = np.array(kept).reshape(-1, 4)
    centers = np.column_stack([arr[:, 0] + 1, arr[:, 1] + 1])
    return outputs(nargout, centers, arr[:, 2].astype(float), arr[:, 3])


# ----------------------------------------------------------------------------- optical flow

def opticalFlowHS(prev, next, *, Smoothness=1, MaxIteration=100, VelocityDifference=0):
    """Dense optical flow between two gray frames with the Horn-Schunck global smoothness model.

    Smoothness is the weight alpha^2 of the smoothness term, MaxIteration the number of Jacobi iterations
    and VelocityDifference an optional stopping tolerance on the change of the mean flow. Flow is in
    pixels per frame; positive Vx points right and positive Vy down. The function takes both frames
    at once. Returns a dictionary with Vx, Vy, Magnitude and Orientation.

    Example: opticalFlowHS(magic(16) / 256, magic(16) / 256)
    """
    a, b = _frames(prev, next)
    alpha2 = scalar(Smoothness, "Smoothness", 0, exclusive_min=True)
    iters = scalar(MaxIteration, "MaxIteration", 1, integer=True)
    tol = scalar(VelocityDifference, "VelocityDifference", 0)
    k = np.array([[-1, 1], [-1, 1]]) * 0.25
    ix = ndi.correlate(a, k, mode="nearest") + ndi.correlate(b, k, mode="nearest")
    iy = ndi.correlate(a, k.T, mode="nearest") + ndi.correlate(b, k.T, mode="nearest")
    it = ndi.correlate(b - a, np.full((2, 2), 0.25), mode="nearest")
    avg = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]]) / 12.0
    u = np.zeros(a.shape)
    v = np.zeros(a.shape)
    den = alpha2 + ix ** 2 + iy ** 2
    for _ in range(iters):
        ub, vb = ndi.correlate(u, avg, mode="nearest"), ndi.correlate(v, avg, mode="nearest")
        t = (ix * ub + iy * vb + it) / den
        un, vn = ub - ix * t, vb - iy * t
        change = max(np.abs(un - u).max(), np.abs(vn - v).max())
        u, v = un, vn
        if tol > 0 and change < tol:
            break
    return _flow_dict(u, v)


def opticalFlowLK(prev, next, *, NoiseThreshold=0.0001, NeighborhoodSigma=2.0):
    """Dense optical flow between two gray frames by Lucas-Kanade least squares on Gaussian windows.

    Image derivatives of the (slightly smoothed) frames are accumulated over a Gaussian window of width
    NeighborhoodSigma; the 2-by-2 normal equations are solved where their smaller eigenvalue exceeds
    NoiseThreshold, elsewhere the flow is zero. Flow is in pixels per frame (positive Vx right, positive
    Vy down). Valid for displacements of about one pixel or less. Returns a dictionary with Vx, Vy,
    Magnitude and Orientation.

    Example: opticalFlowLK(magic(16) / 256, magic(16) / 256)
    """
    a, b = _frames(prev, next)
    thr = scalar(NoiseThreshold, "NoiseThreshold", 0)
    sg = scalar(NeighborhoodSigma, "NeighborhoodSigma", 0, exclusive_min=True)
    avg = (ndi.gaussian_filter(a, 1.0, mode="nearest") + ndi.gaussian_filter(b, 1.0, mode="nearest")) / 2
    gy, gx = np.gradient(avg)
    gt = ndi.gaussian_filter(b - a, 1.0, mode="nearest")
    win = lambda z: ndi.gaussian_filter(z, sg, mode="nearest")  # noqa: E731
    sxx, syy, sxy = win(gx * gx), win(gy * gy), win(gx * gy)
    sxt, syt = win(gx * gt), win(gy * gt)
    det = sxx * syy - sxy ** 2
    tr = sxx + syy
    lam_min = tr / 2 - np.sqrt(np.maximum((tr / 2) ** 2 - det, 0))
    ok = (lam_min > thr) & (det > 1e-18)
    safe = np.where(ok, det, 1.0)
    u = np.where(ok, (-syy * sxt + sxy * syt) / safe, 0.0)
    v = np.where(ok, (sxy * sxt - sxx * syt) / safe, 0.0)
    return _flow_dict(u, v)


def _poly_exp(img, n, sigma):
    """Quadratic polynomial expansion coefficients: (A as 3 planes [xx, xy, yy], b as 2 planes [x, y])."""
    r = n // 2
    ax = np.arange(-r, r + 1, dtype=float)
    xx, yy = np.meshgrid(ax, ax)
    wgt = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    basis = np.stack([np.ones_like(xx), xx, yy, xx ** 2, yy ** 2, xx * yy]).reshape(6, -1)
    gram = (basis * wgt.reshape(1, -1)) @ basis.T
    inv = np.linalg.inv(gram)
    resp = np.stack([ndi.correlate(img, (basis[k].reshape(xx.shape) * wgt), mode="nearest") for k in range(6)])
    coef = np.tensordot(inv, resp, axes=1)
    return np.stack([coef[3], coef[5] / 2, coef[4]]), np.stack([coef[1], coef[2]])


def opticalFlowFarneback(prev, next, *, NumPyramidLevels=3, PyramidScale=0.5, NumIterations=3, NeighborhoodSize=5,
                         FilterSize=15):
    """Dense optical flow by polynomial expansion (Farneback) over an image pyramid.

    Each frame is approximated locally by a quadratic polynomial (Gaussian weighted over a
    NeighborhoodSize window); the displacement follows from the change of the linear coefficients, with
    the constraints averaged over a Gaussian window of width FilterSize. NumPyramidLevels levels with ratio
    PyramidScale (0 to 1) are processed coarse to fine, NumIterations refinements each. Positive Vx
    points right, positive Vy down; the function takes both frames. Returns a dictionary with Vx, Vy,
    Magnitude and Orientation.

    Example: opticalFlowFarneback(magic(24) / 576, magic(24) / 576, NumPyramidLevels=2)
    """
    a, b = _frames(prev, next)
    levels = scalar(NumPyramidLevels, "NumPyramidLevels", 1, integer=True)
    ps = scalar(PyramidScale, "PyramidScale", 0, 1, exclusive_min=True)
    if ps >= 1:
        raise ValueError("PyramidScale must be below 1")
    iters = scalar(NumIterations, "NumIterations", 1, integer=True)
    n = scalar(NeighborhoodSize, "NeighborhoodSize", 3, integer=True)
    fs = scalar(FilterSize, "FilterSize", 1)
    flow = None
    for lev in range(levels - 1, -1, -1):
        s = ps ** lev
        if lev > 0 and min(a.shape) * s < 16:
            continue
        la = ndi.zoom(ndi.gaussian_filter(a, 0.5 / s), s, order=1) if s < 1 else a
        lb = ndi.zoom(ndi.gaussian_filter(b, 0.5 / s), s, order=1) if s < 1 else b
        if flow is None:
            flow = np.zeros((2,) + la.shape)
        else:
            zoom = np.array(la.shape) / np.array(flow.shape[1:])
            flow = np.stack([ndi.zoom(flow[k], zoom, order=1, mode="nearest") * zoom[1 - k] for k in range(2)])
        sig = 0.3 * n
        a1, b1 = _poly_exp(la, n, sig)
        a2, b2 = _poly_exp(lb, n, sig)
        yy, xx = np.mgrid[0:la.shape[0], 0:la.shape[1]].astype(float)
        for _ in range(iters):
            coords = [np.clip(yy + flow[1], 0, la.shape[0] - 1), np.clip(xx + flow[0], 0, la.shape[1] - 1)]
            w2 = np.stack([ndi.map_coordinates(p, coords, order=1) for p in a2])
            wb2 = np.stack([ndi.map_coordinates(p, coords, order=1) for p in b2])
            am = (a1 + w2) / 2
            db = -(wb2 - b1) / 2
            db = db + np.stack([am[0] * flow[0] + am[1] * flow[1], am[1] * flow[0] + am[2] * flow[1]])
            g11, g12, g22 = am[0] ** 2 + am[1] ** 2, am[0] * am[1] + am[1] * am[2], am[1] ** 2 + am[2] ** 2
            h1 = am[0] * db[0] + am[1] * db[1]
            h2 = am[1] * db[0] + am[2] * db[1]
            sw = fs / 6
            g11, g12, g22, h1, h2 = (ndi.gaussian_filter(z, sw, mode="nearest") for z in (g11, g12, g22, h1, h2))
            det = g11 * g22 - g12 ** 2 + 1e-9
            flow = np.stack([(g22 * h1 - g12 * h2) / det, (g11 * h2 - g12 * h1) / det])
    return _flow_dict(flow[0], flow[1])


# ----------------------------------------------------------------------------- stereo

def disparitySGM(I1, I2, *, DisparityRange=(0, 64), UniquenessThreshold=15, P1=8, P2=32, BlockSize=5):
    """Disparity map of a rectified stereo pair by semi-global matching.

    I1 (left) and I2 (right) are gray images of equal size. The matching cost is the absolute
    intensity difference (class range scaled to 0..255) averaged over a BlockSize window; costs are
    aggregated along eight directions with the smoothness penalties P1 (change by one level) and P2 (larger
    changes). The disparity d means left(x) matches right(x - d) within DisparityRange = [dmin dmax]. Pixels
    whose best cost is not at least UniquenessThreshold percent below the best non-neighboring
    alternative are NaN. Sub-pixel values come from parabolic interpolation.

    Example: disparitySGM(magic(24) / 576, magic(24) / 576, DisparityRange=[0, 8])
    """
    a, _ = gray(I1, "I1")
    b, _ = gray(I2, "I2")
    if a.shape != b.shape:
        raise ValueError("I1 and I2 must have the same size")
    lo, hi = (int(v) for v in vector(DisparityRange, 2, "DisparityRange"))
    if hi <= lo:
        raise ValueError("DisparityRange must be [min max] with max > min")
    uniq = scalar(UniquenessThreshold, "UniquenessThreshold", 0)
    p1, p2 = scalar(P1, "P1", 0), scalar(P2, "P2", 0)
    bs = scalar(BlockSize, "BlockSize", 1, integer=True)
    h, w = a.shape
    nd = hi - lo + 1
    cost = np.empty((h, w, nd), np.float64)
    for k, d in enumerate(range(lo, hi + 1)):
        shifted = np.full(b.shape, np.nan)
        if d >= 0:
            shifted[:, d:] = b[:, :w - d] if d < w else shifted[:, d:]
        else:
            shifted[:, :w + d] = b[:, -d:]
        diff = np.abs(a - shifted) * 255.0
        diff = np.where(np.isnan(diff), 255.0, diff)
        cost[:, :, k] = ndi.uniform_filter(diff, bs, mode="nearest")
    total = np.zeros_like(cost)

    def sweep(c):
        """Aggregate along the first axis of c (shape P x Q x D)."""
        out = np.empty_like(c)
        out[0] = c[0]
        for i in range(1, c.shape[0]):
            prev = out[i - 1]
            pmin = prev.min(axis=-1, keepdims=True)
            up = np.full_like(prev, np.inf)
            up[..., 1:] = prev[..., :-1] + p1
            dn = np.full_like(prev, np.inf)
            dn[..., :-1] = prev[..., 1:] + p1
            best = np.minimum(np.minimum(prev, np.minimum(up, dn)), pmin + p2)
            out[i] = c[i] + best - pmin
        return out

    total += sweep(cost)
    total += sweep(cost[::-1])[::-1]
    total += sweep(cost.transpose(1, 0, 2)).transpose(1, 0, 2)
    total += sweep(cost[:, ::-1].transpose(1, 0, 2)).transpose(1, 0, 2)[:, ::-1]

    def diag(c, flip_x, flip_y):
        cc = c[::-1] if flip_y else c
        cc = cc[:, ::-1] if flip_x else cc
        out = np.empty_like(cc)
        out[0] = cc[0]
        for i in range(1, cc.shape[0]):
            prev = np.roll(out[i - 1], 1, axis=0)
            prev[0] = out[i - 1][0]
            pmin = prev.min(axis=-1, keepdims=True)
            up = np.full_like(prev, np.inf)
            up[..., 1:] = prev[..., :-1] + p1
            dn = np.full_like(prev, np.inf)
            dn[..., :-1] = prev[..., 1:] + p1
            best = np.minimum(np.minimum(prev, np.minimum(up, dn)), pmin + p2)
            out[i] = cc[i] + best - pmin
        out = out[:, ::-1] if flip_x else out
        return out[::-1] if flip_y else out

    for fx in (False, True):
        for fy in (False, True):
            total += diag(cost, fx, fy)
    idx = total.argmin(axis=2)
    best = np.take_along_axis(total, idx[..., None], axis=2)[..., 0]
    disp = (idx + lo).astype(float)
    masked = total.copy()
    rows, cols = np.indices(idx.shape)
    for off in (-1, 0, 1):
        masked[rows, cols, np.clip(idx + off, 0, nd - 1)] = np.inf
    second = masked.min(axis=2)
    valid = np.isfinite(second) & ((second - best) * 100 >= uniq * np.maximum(best, 1e-9))
    if nd < 3:
        valid = np.ones_like(valid)
    interior = (idx > 0) & (idx < nd - 1)
    lft = np.take_along_axis(total, np.clip(idx - 1, 0, nd - 1)[..., None], axis=2)[..., 0]
    rgt = np.take_along_axis(total, np.clip(idx + 1, 0, nd - 1)[..., None], axis=2)[..., 0]
    den = lft - 2 * best + rgt
    with np.errstate(divide="ignore", invalid="ignore"):
        sub = np.where(interior & (den > 1e-12), 0.5 * (lft - rgt) / den, 0.0)
    disp = disp + sub
    disp[~valid] = np.nan
    return disp


def estimateStereoRectification(F, inlierPoints1, inlierPoints2, imageSize):
    """Projective rectifying transforms for an uncalibrated stereo pair (Hartley's method).

    F is the 3-by-3 fundamental matrix with x2' F x1 = 0, inlierPoints1/2 matching N-by-2 [x y]
    points and imageSize the [rows cols] of image 2. The second transform sends its epipole to infinity along x,
    the first is the matching transform minimizing the vertical disparity of the points. Returns
    (tform1, tform2) as projective transform dictionaries acting on one-based [x y] points; corresponding
    points then share (nearly) the same y coordinate.

    Example: estimateStereoRectification([[0, -0.1, 0.5], [0.1, 0, -1], [-0.5, 1, 0]], [[1, 1], [5, 3], [2, 6], [7, 4]], [[2, 1], [9, 3], [5, 6], [11, 4]], [10, 12])
    """
    f = real(F, "F")
    if f.shape != (3, 3):
        raise ValueError("F must be a 3-by-3 matrix")
    p1 = np.atleast_2d(real(inlierPoints1, "inlierPoints1"))
    p2 = np.atleast_2d(real(inlierPoints2, "inlierPoints2"))
    if p1.shape[1] != 2 or p1.shape != p2.shape or len(p1) < 3:
        raise ValueError("inlierPoints1 and inlierPoints2 must be matching N-by-2 arrays with N >= 3")
    size = real(imageSize, "imageSize").reshape(-1)
    if size.size < 2 or np.any(size[:2] < 1):
        raise ValueError("imageSize must be [rows cols]")
    u, _, vt = np.linalg.svd(f)
    e2 = u[:, 2]
    if abs(e2[2]) < 1e-12 * np.linalg.norm(e2):
        raise ValueError("The epipole lies at infinity; the images are already rectified")
    cx, cy = (size[1] + 1) / 2, (size[0] + 1) / 2
    t = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    e = t @ e2
    e = e / e[2]
    ang = np.arctan2(e[1], e[0])
    r = np.array([[np.cos(ang), np.sin(ang), 0], [-np.sin(ang), np.cos(ang), 0], [0, 0, 1.0]])
    ex = np.hypot(e[0], e[1])
    g = np.array([[1, 0, 0], [0, 1, 0], [-1 / ex, 0, 1.0]])
    h2 = g @ r @ t
    ex2 = np.array([[0, -e2[2], e2[1]], [e2[2], 0, -e2[0]], [-e2[1], e2[0], 0]])
    m = ex2 @ f + np.outer(e2, np.ones(3))
    h0 = h2 @ m

    def apply(h, p):
        q = (h @ np.column_stack([p, np.ones(len(p))]).T).T
        return q[:, :2] / q[:, 2:3]

    q1, q2 = apply(h0, p1), apply(h2, p2)
    design = np.column_stack([q1[:, 0], q1[:, 1], np.ones(len(q1))])
    abc, *_ = np.linalg.lstsq(design, q2[:, 0], rcond=None)
    ha = np.array([[abc[0], abc[1], abc[2]], [0, 1, 0], [0, 0, 1.0]])
    h1 = ha @ h0
    return _transform(h1 / h1[2, 2], "projective"), _transform(h2 / h2[2, 2], "projective")


def randrot(n=1, *, seed=None):
    """Draw uniformly distributed random 3-D rotation matrices from random unit quaternions.

    n is the number of matrices; seed fixes the random stream. Returns a 3-by-3 array for n = 1, otherwise a
    3-by-3-by-n array.

    Example: randrot(2, seed=7)
    """
    count = scalar(n, "n", 1, integer=True)
    rng = rng_for(seed)
    q = rng.normal(size=(count, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    r = np.empty((count, 3, 3))
    r[:, 0, 0] = 1 - 2 * (y * y + z * z)
    r[:, 0, 1] = 2 * (x * y - z * w)
    r[:, 0, 2] = 2 * (x * z + y * w)
    r[:, 1, 0] = 2 * (x * y + z * w)
    r[:, 1, 1] = 1 - 2 * (x * x + z * z)
    r[:, 1, 2] = 2 * (y * z - x * w)
    r[:, 2, 0] = 2 * (x * z - y * w)
    r[:, 2, 1] = 2 * (y * z + x * w)
    r[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return r[0] if count == 1 else np.moveaxis(r, 0, 2)


# ----------------------------------------------------------------------------- evaluation metrics

def compareTrajectories(estimated, groundTruth, *, Alignment="rigid"):
    """Compare an estimated camera path with a reference path (positions only).

    estimated and groundTruth are N-by-3 position sequences of equal length. Alignment "rigid" (default),
    "similarity" or "none" first fits that transform (least squares, Umeyama) of the estimate to the reference.
    Absolute error is the distance per pose; relative error compares consecutive displacements of the aligned
    estimate and the reference. Returns a dictionary with AbsoluteRMSE, AbsoluteError, RelativeRMSE,
    RelativeError and AlignmentTransform (4-by-4).

    Example: compareTrajectories([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 0, 0], [1, 0.1, 0], [2, 0, 0]], Alignment="none")
    """
    est = np.atleast_2d(real(estimated, "estimated"))
    ref = np.atleast_2d(real(groundTruth, "groundTruth"))
    if est.shape[1] != 3 or est.shape != ref.shape or len(est) < 2:
        raise ValueError("estimated and groundTruth must be N-by-3 arrays of equal size with N >= 2")
    mode = choice(Alignment, ("rigid", "similarity", "none"), "Alignment")
    tf = np.eye(4)
    if mode != "none":
        me, mr = est.mean(axis=0), ref.mean(axis=0)
        ec, rc = est - me, ref - mr
        u, s, vt = np.linalg.svd(rc.T @ ec)
        d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
        rot = u @ d @ vt
        scale = (s * np.diag(d)).sum() / (ec ** 2).sum() if mode == "similarity" and (ec ** 2).sum() > 0 else 1.0
        tf[:3, :3] = scale * rot
        tf[:3, 3] = mr - scale * rot @ me
    aligned = est @ tf[:3, :3].T + tf[:3, 3]
    abs_err = np.linalg.norm(aligned - ref, axis=1)
    rel_err = np.linalg.norm(np.diff(aligned, axis=0) - np.diff(ref, axis=0), axis=1)
    return {"AbsoluteRMSE": float(np.sqrt(np.mean(abs_err ** 2))), "AbsoluteError": abs_err,
            "RelativeRMSE": float(np.sqrt(np.mean(rel_err ** 2))), "RelativeError": rel_err, "AlignmentTransform": tf}


def semanticSegmentationMetrics(predicted, truth, *, NumClasses=None):
    """Accuracy and intersection-over-union metrics from predicted and true label images.

    predicted and truth are integer arrays of equal size with classes 1..K; label 0 marks undefined pixels
    that are ignored. Returns a dictionary with ConfusionMatrix (rows = truth), GlobalAccuracy, MeanAccuracy,
    MeanIoU, WeightedIoU and per-class Accuracy and IoU arrays (NaN for classes absent from the truth).

    Example: semanticSegmentationMetrics([[1, 1], [2, 2]], [[1, 2], [2, 2]])
    """
    p = np.asarray(predicted)
    t = np.asarray(truth)
    if p.shape != t.shape or p.dtype.kind not in "biuf" or t.dtype.kind not in "biuf" \
            or not np.all(np.mod(p, 1) == 0) or not np.all(np.mod(t, 1) == 0):
        raise ValueError("predicted and truth must be integer label arrays of equal size")
    p, t = p.astype(int).ravel(), t.astype(int).ravel()
    if p.min(initial=0) < 0 or t.min(initial=0) < 0:
        raise ValueError("Labels must be nonnegative integers")
    k = int(max(p.max(initial=0), t.max(initial=0))) if NumClasses is None else scalar(NumClasses, "NumClasses", 1, integer=True)
    keep = (p > 0) & (t > 0)
    if keep.any() and max(p[keep].max(), t[keep].max()) > k:
        raise ValueError("A label exceeds NumClasses")
    cm = np.zeros((k, k))
    np.add.at(cm, (t[keep] - 1, p[keep] - 1), 1)
    diag = np.diag(cm)
    rows, cols = cm.sum(axis=1), cm.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = np.where(rows > 0, diag / rows, np.nan)
        union = rows + cols - diag
        iou = np.where(union > 0, diag / union, np.nan)
    present = rows > 0
    total = cm.sum()
    return {"ConfusionMatrix": cm, "GlobalAccuracy": float(diag.sum() / total) if total else float("nan"),
            "MeanAccuracy": float(np.nanmean(acc)) if present.any() else float("nan"),
            "MeanIoU": float(np.nanmean(iou)) if present.any() else float("nan"),
            "WeightedIoU": float(np.nansum(np.where(present, iou * rows, 0)) / total) if total else float("nan"),
            "Accuracy": acc, "IoU": iou}


def _iou(a, b):
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.maximum(0, np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]))
    ih = np.maximum(0, np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]))
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-12)


def _images(value, width, label):
    if isinstance(value, (list, tuple)) and len(value) and all(np.ndim(v) == 2 or np.size(v) == 0 for v in value):
        return [np.asarray(v, float).reshape(-1, width) for v in value]
    return [np.asarray(value, float).reshape(-1, width)]


def mAPObjectDetectionMetric(predBoxes, predScores, predLabels, gtBoxes, gtLabels, *, IoUThreshold=0.5):
    """Average precision per class and mean average precision of box detections.

    Boxes are N-by-4 [x y w h]; scores and labels are per-box vectors. For several images pass lists with one
    entry per image. Detections are matched greedily by decreasing score to unmatched reference boxes of
    the same class with IoU >= IoUThreshold; AP is the area under the precision-recall curve with the
    monotone envelope, sampled at 101 recall points. Returns a dictionary with Classes, AP (per class
    present in the reference) and mAP.

    Example: mAPObjectDetectionMetric([[0, 0, 10, 10], [50, 50, 10, 10]], [0.9, 0.8], [1, 1], [[0, 0, 10, 10]], [1])
    """
    thr = scalar(IoUThreshold, "IoUThreshold", 0, 1, exclusive_min=True)
    pb = _images(predBoxes, 4, "predBoxes")
    gb = _images(gtBoxes, 4, "gtBoxes")
    ps = predScores if isinstance(predScores, (list, tuple)) and len(pb) > 1 else [predScores]
    pl = predLabels if isinstance(predLabels, (list, tuple)) and len(pb) > 1 else [predLabels]
    gl = gtLabels if isinstance(gtLabels, (list, tuple)) and len(gb) > 1 else [gtLabels]
    if not (len(pb) == len(ps) == len(pl) and len(gb) == len(gl)) or len(pb) != len(gb):
        raise ValueError("Predictions and references must cover the same number of images")
    ps = [np.asarray(s, float).reshape(-1) for s in ps]
    pl = [np.asarray(s).reshape(-1) for s in pl]
    gl = [np.asarray(s).reshape(-1) for s in gl]
    for i in range(len(pb)):
        if len(ps[i]) != len(pb[i]) or len(pl[i]) != len(pb[i]) or len(gl[i]) != len(gb[i]):
            raise ValueError("Scores and labels must have one entry per box")
    classes = np.unique(np.concatenate([g for g in gl if g.size])) if any(g.size for g in gl) else np.array([])
    aps = []
    for c in classes:
        records = []
        npos = 0
        for i in range(len(pb)):
            gi = gb[i][gl[i] == c]
            npos += len(gi)
            di = pb[i][pl[i] == c]
            si = ps[i][pl[i] == c]
            used = np.zeros(len(gi), bool)
            ious = _iou(di, gi) if len(di) and len(gi) else np.zeros((len(di), len(gi)))
            for j in np.argsort(-si, kind="stable"):
                hit = False
                if len(gi):
                    cand = np.where(used, -1, ious[j])
                    m = int(np.argmax(cand))
                    if cand[m] >= thr:
                        used[m] = True
                        hit = True
                records.append((si[j], hit))
        records.sort(key=lambda r: -r[0])
        tp = np.cumsum([r[1] for r in records]) if records else np.zeros(0)
        fp = np.cumsum([not r[1] for r in records]) if records else np.zeros(0)
        rec = tp / npos if npos else tp
        prec = tp / np.maximum(tp + fp, 1e-12) if records else tp
        prec = np.maximum.accumulate(prec[::-1])[::-1] if records else prec
        ap = 0.0
        for rt in np.linspace(0, 1, 101):
            idx = np.searchsorted(rec, rt, side="left")
            ap += prec[idx] if idx < len(prec) else 0.0
        aps.append(ap / 101)
    return {"Classes": classes, "AP": np.array(aps), "mAP": float(np.mean(aps)) if aps else float("nan")}


def roialign(features, boxes, outputSize=(7, 7), *, SamplingRatio=2, SpatialScale=1):
    """Region-of-interest align pooling of a feature map with bilinear sampling.

    features is H-by-W-by-C; boxes are R-by-4 [x y w h] in input-image pixels (x, y the one-based column and row of
    the first covered pixel, so the box spans pixel edges) and SpatialScale converts them to feature-map units. Each box is split into outputSize = [rows cols] bins;
    a bin is the mean of SamplingRatio^2 bilinear samples. Returns outH-by-outW-by-C for one box or
    outH-by-outW-by-C-by-R.

    Example: roialign(reshape(linspace(1, 16, 16), 4, 4), [[1, 1, 4, 4]], [2, 2], SamplingRatio=1)
    """
    f = np.asarray(features, float)
    if f.ndim == 2:
        f = f[..., None]
    if f.ndim != 3 or not np.all(np.isfinite(f)):
        raise ValueError("features must be a finite H-by-W-by-C array")
    bx = np.atleast_2d(real(boxes, "boxes"))
    if bx.shape[1] != 4 or np.any(bx[:, 2:] <= 0):
        raise ValueError("boxes must be R-by-4 [x y w h] with positive width and height")
    oh, ow = (int(v) for v in vector(outputSize, 2, "outputSize"))
    if oh < 1 or ow < 1:
        raise ValueError("outputSize must be positive")
    sr = scalar(SamplingRatio, "SamplingRatio", 1, integer=True)
    sc = scalar(SpatialScale, "SpatialScale", 0, exclusive_min=True)
    out = np.empty((oh, ow, f.shape[2], len(bx)))
    for r, (x, y, w, h) in enumerate(bx):
        x0, y0 = (x - 1) * sc - 0.5, (y - 1) * sc - 0.5
        bw, bh = w * sc / ow, h * sc / oh
        sy = y0 + (np.arange(oh)[:, None] + (np.arange(sr)[None] + 0.5) / sr) * bh
        sx = x0 + (np.arange(ow)[:, None] + (np.arange(sr)[None] + 0.5) / sr) * bw
        yy, xx = np.meshgrid(sy.reshape(-1), sx.reshape(-1), indexing="ij")
        for c in range(f.shape[2]):
            v = ndi.map_coordinates(f[..., c], [yy, xx], order=1, mode="nearest")
            out[:, :, c, r] = v.reshape(oh, sr, ow, sr).mean(axis=(1, 3))
    return out[..., 0] if len(bx) == 1 else out


# ----------------------------------------------------------------------------- fisheye cameras

def fisheyeIntrinsics(mappingCoefficients, imageSize, distortionCenter, *, StretchMatrix=((1, 0), (0, 1))):
    """Fisheye camera description with a polynomial image-to-ray mapping.

    mappingCoefficients = [a0 a2 a3 a4] defines f(rho) = a0 + a2*rho^2 + a3*rho^3 + a4*rho^4 where rho is the radial
    distance (pixels) from the distortion center after undoing StretchMatrix (2-by-2 sensor stretch); the ray
    of a pixel is (u, v, f(rho)) up to scale. imageSize is [rows cols], distortionCenter [x y]. Returns a
    dictionary of these fields.

    Example: fisheyeIntrinsics([300, 0, -1e-5, 0], [480, 640], [320, 240])
    """
    mc = vector(mappingCoefficients, 4, "mappingCoefficients")
    size = vector(imageSize, 2, "imageSize")
    center = vector(distortionCenter, 2, "distortionCenter")
    st = real(StretchMatrix, "StretchMatrix")
    if st.shape != (2, 2) or abs(np.linalg.det(st)) < 1e-12:
        raise ValueError("StretchMatrix must be an invertible 2-by-2 matrix")
    if mc[0] <= 0:
        raise ValueError("The first mapping coefficient must be positive")
    return {"MappingCoefficients": mc, "ImageSize": (int(size[0]), int(size[1])), "DistortionCenter": center,
            "StretchMatrix": st}


def undistortFisheyePoints(points, intrinsics, scaleFactor=1):
    """Map fisheye image points to the equivalent perspective (pinhole) image points.

    points is N-by-2 [x y]; intrinsics comes from fisheyeIntrinsics. A point with center-relative offset
    (u, v) is mapped to scaleFactor * a0 * (u, v) / f(rho) (relative to the distortion center), which
    leaves the neighborhood of the center unchanged for scaleFactor = 1. Points at or beyond a viewing angle of 90
    degrees (f(rho) <= 0) give NaN. Returns the N-by-2 undistorted points.

    Example: undistortFisheyePoints([[400, 300], [320, 240]], fisheyeIntrinsics([300, 0, -1e-5, 0], [480, 640], [320, 240]))
    """
    if not isinstance(intrinsics, dict) or "MappingCoefficients" not in intrinsics:
        raise ValueError("intrinsics must come from fisheyeIntrinsics")
    p = np.atleast_2d(real(points, "points"))
    if p.shape[1] != 2:
        raise ValueError("points must be an N-by-2 array")
    sf = scalar(scaleFactor, "scaleFactor", 0, exclusive_min=True)
    a0, a2, a3, a4 = intrinsics["MappingCoefficients"]
    center = np.asarray(intrinsics["DistortionCenter"], float)
    st = np.asarray(intrinsics["StretchMatrix"], float)
    uv = np.linalg.solve(st, (p - center).T).T
    rho = np.hypot(uv[:, 0], uv[:, 1])
    fr = a0 + a2 * rho ** 2 + a3 * rho ** 3 + a4 * rho ** 4
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((fr > 0)[:, None], sf * a0 * uv / fr[:, None], np.nan)
    return center + out
