"""M32 computer-vision commands: epipolar geometry, pose recovery, triangulation, 3-D alignment, stereo, detection metrics."""

import numpy as np
from scipy import ndimage

from .image_registration import _transform, rigidtform3d
from .image_util_m32 import (choice, gray, intrinsic_matrix, outputs, points, real, scalar, vector, xyz_points)


def _homog(p):
    return np.column_stack((p, np.ones(len(p))))


def _normalize_points(p):
    center = p.mean(axis=0)
    scale = np.sqrt(2) / max(np.mean(np.linalg.norm(p - center, axis=1)), 1e-12)
    t = np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]])
    return t, (_homog(p) @ t.T)[:, :2]


def _eight_point(n1, n2):
    t1, a = _normalize_points(n1)
    t2, b = _normalize_points(n2)
    design = np.column_stack([b[:, 0] * a[:, 0], b[:, 0] * a[:, 1], b[:, 0], b[:, 1] * a[:, 0], b[:, 1] * a[:, 1],
                              b[:, 1], a[:, 0], a[:, 1], np.ones(len(a))])
    _, _, vt = np.linalg.svd(design)
    e = vt[-1].reshape(3, 3)
    return t2.T @ e @ t1


def _essential_from(e):
    u, _, vt = np.linalg.svd(e)
    if np.linalg.det(u) < 0:
        u[:, -1] *= -1
    if np.linalg.det(vt) < 0:
        vt[-1] *= -1
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def _sampson(f, p1, p2):
    x1, x2 = _homog(p1), _homog(p2)
    fx1, ftx2 = x1 @ f.T, x2 @ f
    num = np.sum(x2 * fx1, axis=1) ** 2
    den = fx1[:, 0] ** 2 + fx1[:, 1] ** 2 + ftx2[:, 0] ** 2 + ftx2[:, 1] ** 2
    return np.divide(num, den, out=np.full(len(p1), np.inf), where=den > 0)


def estimateEssentialMatrix(matchedPoints1, matchedPoints2, intrinsics, intrinsics2=None, *, MaxNumTrials=500,
                            Confidence=99, MaxDistance=0.1, Seed=0, nargout=1):
    """Estimate the essential matrix E (x2' E x1 = 0 in normalized coordinates) by 8-point RANSAC.

    Points are N-by-2 [x y] pixels (N >= 8; the five-point solver is not implemented); intrinsics (and optionally a second
    camera) are cameraIntrinsics dictionaries or 3-by-3 K. Inliers are judged by Sampson distance (pixels^2,
    MaxDistance). Outputs: E (singular values 1,1,0), logical inlier column, status (0 ok, 2 too few inliers).

    Example: estimateEssentialMatrix([[0,0],[1,0],[0,1],[1,1],[2,0],[0,2],[2,2],[3,1]], [[0,0],[1,0],[0,1],[1,1],[2,0],[0,2],[2,2],[3,1]], [[100,0,0],[0,100,0],[0,0,1]])
    """
    p1, p2 = points(matchedPoints1, 2, "matchedPoints1", 8), points(matchedPoints2, 2, "matchedPoints2", 8)
    if len(p1) != len(p2):
        raise ValueError("The point sets must have equal size")
    k1 = intrinsic_matrix(intrinsics)
    k2 = k1 if intrinsics2 is None else intrinsic_matrix(intrinsics2)
    trials = scalar(MaxNumTrials, "MaxNumTrials", 1, integer=True)
    conf = scalar(Confidence, "Confidence", 0, 100, exclusive_min=True) / 100
    limit = scalar(MaxDistance, "MaxDistance", 0)
    n1 = (_homog(p1) @ np.linalg.inv(k1).T)[:, :2]
    n2 = (_homog(p2) @ np.linalg.inv(k2).T)[:, :2]
    rng = np.random.default_rng(int(Seed))
    best_e, best_in = None, np.zeros(len(p1), bool)
    t = 0
    while t < trials:
        t += 1
        pick = rng.choice(len(p1), 8, replace=False) if len(p1) > 8 else np.arange(8)
        e = _essential_from(_eight_point(n1[pick], n2[pick]))
        f = np.linalg.inv(k2).T @ e @ np.linalg.inv(k1)
        inl = _sampson(f, p1, p2) <= limit
        if inl.sum() > best_in.sum():
            best_e, best_in = e, inl
            frac = inl.mean()
            if frac >= 1:
                break
            trials = min(trials, int(np.ceil(np.log(1 - conf) / np.log(1 - frac ** 8)))) if frac > 0 else trials
        if len(p1) == 8 and best_e is not None:
            break
    status = 0
    if best_in.sum() >= 8:
        e = _essential_from(_eight_point(n1[best_in], n2[best_in]))
        f = np.linalg.inv(k2).T @ e @ np.linalg.inv(k1)
        refit = _sampson(f, p1, p2) <= limit
        if refit.sum() >= best_in.sum():
            best_e, best_in = e, refit
    else:
        status = 2
    if best_e is None:
        raise ValueError("Could not estimate an essential matrix")
    return outputs(nargout, best_e / np.linalg.norm(best_e), best_in.reshape(-1, 1), status)


def _triangulate_dlt(proj, pts):
    rows = []
    for m, (x, y) in zip(proj, pts):
        rows.append(x * m[2] - m[0])
        rows.append(y * m[2] - m[1])
    _, _, vt = np.linalg.svd(np.array(rows))
    h = vt[-1]
    return h[:3] / h[3] if abs(h[3]) > 1e-15 else np.full(3, np.inf)


def estrelpose(M, *args, nargout=1):
    """Relative camera pose from an essential matrix: estrelpose(E, K, points1, points2) or estrelpose(E, K1, K2, points1, points2).

    Among the four decompositions of E the one with most points in front of both cameras wins; the translation has unit length.
    Returns the rigid transform dictionary (maps camera-2 coordinates into camera-1 coordinates, i.e. the pose of camera 2
    in the first camera frame) and the fraction of valid points.

    Example: estrelpose([[0, 0, 0], [0, 0, -1], [0, 1, 0]], [[100, 0, 50], [0, 100, 50], [0, 0, 1]], [[60, 50], [70, 55], [55, 65], [80, 70]], [[40, 50], [51, 55], [38, 65], [60, 70]])
    """
    e = real(M, "E")
    if e.shape != (3, 3):
        raise ValueError("E must be a 3-by-3 essential matrix")
    if len(args) == 3:
        k1 = k2 = intrinsic_matrix(args[0])
        p1, p2 = args[1], args[2]
    elif len(args) == 4:
        k1, k2 = intrinsic_matrix(args[0]), intrinsic_matrix(args[1])
        p1, p2 = args[2], args[3]
    else:
        raise ValueError("Supply (E, intrinsics, points1, points2) or (E, intrinsics1, intrinsics2, points1, points2)")
    p1, p2 = points(p1, 2, "inlierPoints1"), points(p2, 2, "inlierPoints2")
    if len(p1) != len(p2):
        raise ValueError("The point sets must have equal size")
    u, _, vt = np.linalg.svd(e)
    if np.linalg.det(u) < 0:
        u[:, -1] *= -1
    if np.linalg.det(vt) < 0:
        vt[-1] *= -1
    w = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    n1 = (_homog(p1) @ np.linalg.inv(k1).T)[:, :2]
    n2 = (_homog(p2) @ np.linalg.inv(k2).T)[:, :2]
    best = (-1, None)
    for r in (u @ w @ vt, u @ w.T @ vt):
        for t in (u[:, 2], -u[:, 2]):
            proj = [np.hstack([np.eye(3), np.zeros((3, 1))]), np.hstack([r, t.reshape(3, 1)])]
            ok = 0
            for a, b in zip(n1, n2):
                x = _triangulate_dlt(proj, [a, b])
                if np.all(np.isfinite(x)) and x[2] > 0 and (r @ x + t)[2] > 0:
                    ok += 1
            if ok > best[0]:
                best = (ok, (r, t))
    r, t = best[1]
    pose = np.eye(4)
    pose[:3, :3] = r.T
    pose[:3, 3] = -r.T @ t
    return outputs(nargout, rigidtform3d(pose), best[0] / len(p1))


def _pose_matrix(value):
    m = np.asarray(value["A"] if isinstance(value, dict) and "A" in value else value, dtype=float)
    if m.shape != (4, 4) or not np.all(np.isfinite(m)):
        raise ValueError("Camera poses must be 4-by-4 rigid transforms")
    return m


def triangulateMultiview(pointTracks, cameraPoses, intrinsics, *, nargout=1):
    """Triangulate world points from tracks seen in several views by linear DLT.

    pointTracks is a list of {'ViewIds': [...], 'Points': [[x y], ...]} dictionaries. cameraPoses lists the 4-by-4
    camera-to-world poses (or rigid dictionaries), view id k referring to entry k (or a dict keyed by view id);
    intrinsics is one cameraIntrinsics/K or a list. Returns N-by-3 points, mean reprojection errors and a logical mask
    for points with positive depth in every view.

    Example: triangulateMultiview([{"ViewIds": [1, 2], "Points": [[50, 50], [40, 50]]}], [eye(4), [[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]], [[100,0,50],[0,100,50],[0,0,1]], nargout=3)
    """
    if not isinstance(pointTracks, (list, tuple)) or not pointTracks:
        raise ValueError("pointTracks must be a non-empty list of track dictionaries")
    poses = cameraPoses if isinstance(cameraPoses, dict) else dict(enumerate(cameraPoses, start=1))
    per_camera = isinstance(intrinsics, (list, tuple)) and len(intrinsics) > 0 and all(
        isinstance(e, dict) or np.ndim(e) == 2 for e in intrinsics)
    if per_camera:
        if len(intrinsics) != len(poses):
            raise ValueError("Supply one intrinsics entry or one per camera pose")
        ks, k_single = {key: intrinsic_matrix(v) for key, v in zip(poses.keys(), intrinsics)}, None
    else:
        ks, k_single = None, intrinsic_matrix(intrinsics)
    world, errors, valid = [], [], []
    for track in pointTracks:
        if not isinstance(track, dict) or "ViewIds" not in track or "Points" not in track:
            raise ValueError("Each track needs ViewIds and Points")
        ids = np.atleast_1d(real(track["ViewIds"], "ViewIds")).astype(int)
        pts = points(track["Points"], 2, "Points", 2)
        if len(ids) != len(pts):
            raise ValueError("ViewIds and Points must have equal length")
        projs, cams = [], []
        for vid in ids:
            if int(vid) not in poses:
                raise ValueError(f"No camera pose for view {int(vid)}")
            ext = np.linalg.inv(_pose_matrix(poses[int(vid)]))
            k = k_single if ks is None else ks[int(vid)]
            projs.append(k @ ext[:3])
            cams.append(ext)
        x = _triangulate_dlt(projs, pts)
        if not np.all(np.isfinite(x)):
            world.append(np.full(3, np.nan))
            errors.append(np.nan)
            valid.append(False)
            continue
        err, front = [], True
        for pr, ext, pt in zip(projs, cams, pts):
            h = pr @ np.append(x, 1)
            err.append(np.hypot(*(h[:2] / h[2] - pt)) if h[2] != 0 else np.inf)
            front &= (ext @ np.append(x, 1))[2] > 0
        world.append(x)
        errors.append(float(np.mean(err)))
        valid.append(bool(front))
    return outputs(nargout, np.array(world), np.array(errors), np.array(valid))


# ---------------------------------------------------------------- planar / PnP pose
def _rotation_from(a):
    u, _, vt = np.linalg.svd(a)
    r = u @ vt
    return u @ np.diag([1, 1, np.linalg.det(r)]) @ vt


def estimateExtrinsics(imagePoints, worldPoints, intrinsics):
    """Camera extrinsics (world-to-camera rigid transform dictionary) from at least four coplanar world points on z = 0.

    imagePoints and worldPoints are N-by-2; the homography is decomposed with the intrinsics (lens distortion is ignored) and
    the rotation is re-orthogonalized.

    Example: estimateExtrinsics([[50, 50], [150, 50], [150, 150], [50, 150]], [[0, 0], [1, 0], [1, 1], [0, 1]], [[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    """
    from .image_registration import fitgeotform2d

    ip, wp = points(imagePoints, 2, "imagePoints", 4), points(worldPoints, 2, "worldPoints", 4)
    if len(ip) != len(wp):
        raise ValueError("imagePoints and worldPoints must have equal size")
    k = intrinsic_matrix(intrinsics)
    h = np.asarray(fitgeotform2d(wp, ip, "projective")["A"], dtype=float)
    a = np.linalg.inv(k) @ h
    lam = 1 / np.linalg.norm(a[:, 0])
    if a[2, 2] * lam < 0:
        lam = -lam
    r1, r2, t = a[:, 0] * lam, a[:, 1] * lam, a[:, 2] * lam
    r = _rotation_from(np.column_stack((r1, r2, np.cross(r1, r2))))
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return rigidtform3d(m)


def estworldpose(imagePoints, worldPoints, intrinsics, *, MaxReprojectionError=1, MaxNumTrials=1000, Seed=0, nargout=1):
    """Camera pose in the world from 3-D/2-D correspondences (at least 6 points) by DLT with RANSAC.

    imagePoints is N-by-2, worldPoints N-by-3. Returns the pose dictionary (camera-to-world, premultiply) and the logical
    inlier column; points with reprojection error above MaxReprojectionError pixels are outliers. Lens distortion is ignored.

    Example: estworldpose([[50, 50], [150, 50], [150, 150], [50, 150], [100, 100], [60, 140]], [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1], [0.5, 0.5, 0.5], [0.1, 0.9, 0.2]], [[100, 0, 50], [0, 100, 50], [0, 0, 1]], MaxReprojectionError=1000)
    """
    ip, wp = points(imagePoints, 2, "imagePoints", 6), points(worldPoints, 3, "worldPoints", 6)
    if len(ip) != len(wp):
        raise ValueError("imagePoints and worldPoints must have equal size")
    k = intrinsic_matrix(intrinsics)
    limit = scalar(MaxReprojectionError, "MaxReprojectionError", 0)
    trials = scalar(MaxNumTrials, "MaxNumTrials", 1, integer=True)
    norm = (_homog(ip) @ np.linalg.inv(k).T)[:, :2]

    def fit(idx):
        rows = []
        for (x, y), w in zip(norm[idx], wp[idx]):
            hw = np.append(w, 1.0)
            rows.append(np.concatenate([hw, np.zeros(4), -x * hw]))
            rows.append(np.concatenate([np.zeros(4), hw, -y * hw]))
        _, s, vt = np.linalg.svd(np.array(rows))
        if s[-2] < 1e-12 * s[0]:
            return None
        p = vt[-1].reshape(3, 4)
        scale = np.cbrt(np.linalg.det(p[:, :3]))
        if scale == 0:
            return None
        p = p / scale
        r = _rotation_from(p[:, :3])
        t = p[:, 3] / np.mean(np.linalg.svd(p[:, :3])[1])
        if (r @ wp[idx].mean(axis=0) + t)[2] < 0:
            t = -t
            r = _rotation_from(-p[:, :3])
        return r, t

    def residual(model):
        r, t = model
        cam = wp @ r.T + t
        with np.errstate(divide="ignore", invalid="ignore"):
            proj = (cam @ k.T)
            pix = proj[:, :2] / proj[:, 2:3]
        err = np.linalg.norm(pix - ip, axis=1)
        return np.where((cam[:, 2] > 0) & np.isfinite(err), err, np.inf)

    rng = np.random.default_rng(int(Seed))
    best, best_in = None, np.zeros(len(ip), bool)
    for _ in range(trials):
        model = fit(np.arange(len(ip)) if len(ip) == 6 else rng.choice(len(ip), 6, replace=False))
        if model is None:
            continue
        inl = residual(model) <= limit
        if inl.sum() > best_in.sum():
            best, best_in = model, inl
        if len(ip) == 6 or best_in.all():
            break
    if best is None or best_in.sum() < 6:
        raise ValueError("Could not find a pose supported by at least six correspondences")
    refit = fit(np.flatnonzero(best_in))
    if refit is not None and (residual(refit) <= limit).sum() >= best_in.sum():
        best = refit
        best_in = residual(refit) <= limit
    r, t = best
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = r.T, -r.T @ t
    return outputs(nargout, rigidtform3d(pose), best_in.reshape(-1, 1))


# ---------------------------------------------------------------- 3-D point alignment
def fitgeotform3d(movingPoints, fixedPoints, transformType):
    """Least-squares 3-D transform mapping movingPoints onto fixedPoints (N-by-3 each).

    transformType is 'rigid' (Kabsch, >= 3 points), 'similarity' (Umeyama, >= 3) or 'affine' (>= 4 non-coplanar). Returns a transform
    dictionary with the 4-by-4 premultiplying matrix A.

    Example: fitgeotform3d([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 2, 3], [2, 2, 3], [1, 3, 3], [1, 2, 4]], "rigid")
    """
    kind = choice(transformType, ("rigid", "similarity", "affine"), "transformType")
    a, b = points(movingPoints, 3, "movingPoints", 3), points(fixedPoints, 3, "fixedPoints", 3)
    if len(a) != len(b):
        raise ValueError("The point sets must have equal size")
    ca, cb = a.mean(0), b.mean(0)
    if kind in ("rigid", "similarity"):
        a0, b0 = a - ca, b - cb
        if np.linalg.matrix_rank(a0, tol=1e-10) < 2:
            raise ValueError("The points are degenerate (collinear)")
        u, s, vt = np.linalg.svd(b0.T @ a0)
        d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt)) or 1])
        r = u @ d @ vt
        scale = 1.0 if kind == "rigid" else float(np.sum(s * np.diag(d)) / np.sum(a0 ** 2))
        m = np.eye(4)
        m[:3, :3] = scale * r
        m[:3, 3] = cb - scale * r @ ca
    else:
        if len(a) < 4 or np.linalg.matrix_rank(a - ca, tol=1e-10) < 3:
            raise ValueError("An affine fit needs at least four non-coplanar points")
        sol, *_ = np.linalg.lstsq(_homog(a), b, rcond=None)
        m = np.eye(4)
        m[:3, :] = sol.T
    return _transform(m, kind)


def estgeotform3d(matchedPoints1, matchedPoints2, transformType, *, MaxNumTrials=1000, Confidence=99, MaxDistance=1,
                  Seed=0, nargout=1):
    """Robust 3-D transform between matched points by RANSAC (rigid, similarity or affine), mapping points 1 onto points 2.

    Returns the transform dictionary and a logical inlier column; the model is refit on all inliers within MaxDistance.

    Example: estgeotform3d([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]], [[1,2,3],[2,2,3],[1,3,3],[1,2,4],[2,3,4]], "rigid")
    """
    kind = choice(transformType, ("rigid", "similarity", "affine"), "transformType")
    p1, p2 = points(matchedPoints1, 3, "matchedPoints1", 3), points(matchedPoints2, 3, "matchedPoints2", 3)
    if len(p1) != len(p2):
        raise ValueError("The point sets must have equal size")
    sample = 4 if kind == "affine" else 3
    if len(p1) < sample:
        raise ValueError(f"At least {sample} point pairs are required")
    trials = scalar(MaxNumTrials, "MaxNumTrials", 1, integer=True)
    conf = scalar(Confidence, "Confidence", 0, 100, exclusive_min=True) / 100
    limit = scalar(MaxDistance, "MaxDistance", 0)
    rng = np.random.default_rng(int(Seed))
    best, best_in = None, np.zeros(len(p1), bool)
    t = 0
    while t < trials:
        t += 1
        idx = rng.choice(len(p1), sample, replace=False)
        try:
            tf = fitgeotform3d(p1[idx], p2[idx], kind)
        except ValueError:
            continue
        inl = np.linalg.norm(_homog(p1) @ tf["A"][:3].T - p2, axis=1) <= limit
        if inl.sum() > best_in.sum():
            best, best_in = tf, inl
            frac = inl.mean()
            if frac >= 1:
                break
            if frac > 0:
                trials = min(trials, int(np.ceil(np.log(1 - conf) / np.log(1 - frac ** sample))))
    if best is None or best_in.sum() < sample:
        raise ValueError("Could not fit a transform with enough inliers")
    refit = fitgeotform3d(p1[best_in], p2[best_in], kind)
    return outputs(nargout, refit, (np.linalg.norm(_homog(p1) @ refit["A"][:3].T - p2, axis=1) <= limit).reshape(-1, 1))


# ---------------------------------------------------------------- stereo and epipolar utilities
def disparityBM(I1, I2, *, DisparityRange=(0, 64), BlockSize=15, ContrastThreshold=0.5, UniquenessThreshold=15,
                DistanceThreshold=None):
    """Block-matching disparity (sum of absolute differences) for rectified grayscale images; unreliable pixels are NaN.

    Left pixel x matches right pixel x - d, d in DisparityRange (span divisible by 16, below the width). Checks: contrast
    (local standard deviation relative to its image maximum >= ContrastThreshold), uniqueness (second-best cost, excluding
    +-1, must exceed best by UniquenessThreshold percent; [] disables), and an optional left-right DistanceThreshold.
    Results get parabolic sub-pixel refinement and are float32.

    Example: disparityBM(repmat([0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0], 8, 1), repmat([0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0], 8, 1), DisparityRange=[0, 16], BlockSize=5)
    """
    a, _ = gray(I1, "I1")
    b, _ = gray(I2, "I2")
    if a.shape != b.shape:
        raise ValueError("I1 and I2 must have the same size")
    lo, hi = (int(v) for v in vector(DisparityRange, 2, "DisparityRange"))
    span = hi - lo
    if span <= 0 or span % 16 or span >= a.shape[1] or abs(lo) >= a.shape[1] or abs(hi) >= a.shape[1]:
        raise ValueError("DisparityRange must be integer limits with a span divisible by 16 and below the image width")
    block = scalar(BlockSize, "BlockSize", 5, 255, integer=True)
    if block % 2 == 0:
        raise ValueError("BlockSize must be odd")
    contrast = scalar(ContrastThreshold, "ContrastThreshold", 0, 1, exclusive_min=True)
    uniq = None if UniquenessThreshold is None or (isinstance(UniquenessThreshold, (list, tuple, np.ndarray))
                                                  and len(UniquenessThreshold) == 0) \
        else scalar(UniquenessThreshold, "UniquenessThreshold", 0, integer=True)
    dist = None if DistanceThreshold is None or (isinstance(DistanceThreshold, (list, tuple, np.ndarray))
                                                 and len(DistanceThreshold) == 0) \
        else scalar(DistanceThreshold, "DistanceThreshold", 0, integer=True)
    rows, cols = a.shape
    ds = np.arange(lo, hi + 1)
    cost = np.full((len(ds), rows, cols), np.inf)
    for i, d in enumerate(ds):
        shifted = np.full_like(b, np.nan)
        if d >= 0:
            shifted[:, d:] = b[:, :cols - d] if d else b
        else:
            shifted[:, :cols + d] = b[:, -d:]
        diff = np.abs(a - shifted)
        valid = np.isfinite(diff)
        sums = ndimage.uniform_filter(np.where(valid, diff, 0.0), block, mode="constant") * block * block
        counts = ndimage.uniform_filter(valid.astype(float), block, mode="constant") * block * block
        cost[i] = np.where(counts > 0.999 * block * block, sums, np.inf)
    best = cost.argmin(axis=0)
    best_cost = np.take_along_axis(cost, best[None], 0)[0]
    out = ds[best].astype(float)
    ok = np.isfinite(best_cost)
    mean = ndimage.uniform_filter(a, block, mode="nearest")
    local_std = np.sqrt(np.maximum(ndimage.uniform_filter(a * a, block, mode="nearest") - mean ** 2, 0))
    peak = local_std.max()
    ok &= (local_std >= contrast * peak) if peak > 0 else False
    if uniq is not None:
        masked = cost.copy()
        for off in (-1, 0, 1):
            idx = np.clip(best + off, 0, len(ds) - 1)
            np.put_along_axis(masked, idx[None], np.inf, 0)
        second = masked.min(axis=0)
        with np.errstate(invalid="ignore"):
            ok &= ~(second < best_cost * (1 + 0.01 * uniq))
    interior = (best > 0) & (best < len(ds) - 1) & ok
    if interior.any():
        r, c = np.nonzero(interior)
        cm, c0, cp = cost[best[r, c] - 1, r, c], cost[best[r, c], r, c], cost[best[r, c] + 1, r, c]
        den = cm - 2 * c0 + cp
        shift = np.where(np.isfinite(den) & (den > 0), 0.5 * (cm - cp) / np.where(den > 0, den, 1), 0.0)
        out[r, c] += np.clip(shift, -0.5, 0.5)
    if dist is not None:
        xs = np.arange(cols)[None, :].repeat(rows, 0)
        target = np.rint(xs - out).astype(int)
        inside = (target >= 0) & (target < cols)
        right_best = np.full((rows, cols), np.nan)
        for y in range(rows):
            for x in range(cols):
                best_c, best_d = np.inf, np.nan
                for i, d in enumerate(ds):
                    xl = x + d
                    if 0 <= xl < cols and cost[i, y, xl] < best_c:
                        best_c, best_d = cost[i, y, xl], d
                right_best[y, x] = best_d
        back = np.where(inside, right_best[np.arange(rows)[:, None], np.clip(target, 0, cols - 1)], np.nan)
        with np.errstate(invalid="ignore"):
            ok &= np.abs(back - np.rint(out)) <= dist
    out[~ok] = np.nan
    return out.astype(np.float32)


def isEpipoleInImage(F, imageSize, *, nargout=1):
    """Test whether the epipole of the first image of a fundamental matrix lies inside the image.

    F satisfies x2' F x1 = 0, so the first-image epipole is the right null vector of F (pass F' for the second image). imageSize is
    [rows cols]. Returns the logical result and the epipole [x y] (a point at infinity gives isIn false and NaN coordinates).

    Example: isEpipoleInImage([[0, 0, 0], [0, 0, -1], [0, 1, 0]], [100, 100])
    """
    f = real(F, "F")
    if f.shape != (3, 3):
        raise ValueError("F must be a 3-by-3 matrix")
    size = vector(imageSize, 2, "imageSize")
    _, _, vt = np.linalg.svd(f)
    e = vt[-1]
    if abs(e[2]) < 1e-12 * np.linalg.norm(e):
        ep, inside = np.array([np.nan, np.nan]), False
    else:
        ep = e[:2] / e[2]
        inside = bool(0.5 <= ep[0] <= size[1] + 0.5 and 0.5 <= ep[1] <= size[0] + 0.5)
    return outputs(nargout, inside, ep.reshape(1, 2))


def matchFeaturesInRadius(features1, features2, points2, centerPoints, radius, *, MatchThreshold=1.0, MaxRatio=0.6,
                          Metric="SSD", Unique=False, nargout=1):
    """Match features, restricting candidates for each features1 row to second-image points within a radius of its expected position.

    Rows of features are descriptors scaled to unit length; points2 (M2-by-2) locate features2 rows, centerPoints (M1-by-2) give the
    expected positions, radius is a scalar or per-row vector. Threshold in percent of the maximal distance (4 for SSD), ratio test
    MaxRatio against the second-best candidate, Metric SSD or SAD. Returns one-based index pairs and distances.

    Example: matchFeaturesInRadius([[1, 0], [0, 1]], [[0, 1], [1, 0.05]], [[10, 10], [50, 50]], [[50, 52], [11, 9]], 5)
    """
    f1, f2 = (np.atleast_2d(real(f, "features")) for f in (features1, features2))
    p2, c1 = points(points2, 2, "points2"), points(centerPoints, 2, "centerPoints")
    if f1.shape[1] != f2.shape[1] or len(p2) != len(f2) or len(c1) != len(f1):
        raise ValueError("Feature and point counts or descriptor lengths do not match")
    rad = np.broadcast_to(real(radius, "radius").ravel(), (len(f1),)) if np.size(radius) in (1, len(f1)) else None
    if rad is None or np.any(rad <= 0):
        raise ValueError("radius must be positive: a scalar or one value per feature")
    metric = choice(Metric, ("ssd", "sad"), "Metric")
    thr = scalar(MatchThreshold, "MatchThreshold", 0, 100, exclusive_min=True)
    ratio = scalar(MaxRatio, "MaxRatio", 0, 1, exclusive_min=True)

    def unit(f):
        n = np.linalg.norm(f, axis=1, keepdims=True)
        return np.divide(f, n, out=np.zeros_like(f), where=n > 0)

    u1, u2 = unit(f1), unit(f2)
    limit = 4.0 if metric == "ssd" else 2 * np.sqrt(f1.shape[1])
    pairs, dists = [], []
    for i in range(len(f1)):
        cand = np.flatnonzero(np.linalg.norm(p2 - c1[i], axis=1) <= rad[i])
        if not len(cand):
            continue
        d = ((u2[cand] - u1[i]) ** 2).sum(1) if metric == "ssd" else np.abs(u2[cand] - u1[i]).sum(1)
        order = np.argsort(d, kind="stable")
        first = d[order[0]]
        if first > thr / 100 * limit:
            continue
        if len(cand) > 1 and d[order[1]] > 0 and first / d[order[1]] > ratio:
            continue
        pairs.append((i, cand[order[0]]))
        dists.append(first)
    if Unique and pairs:
        win = {}
        for (i, j), d in zip(pairs, dists):
            if j not in win or d < win[j][1]:
                win[j] = (i, d)
        chosen = sorted((i, j, d) for j, (i, d) in win.items())
        pairs, dists = [(i, j) for i, j, _ in chosen], [d for _, _, d in chosen]
    arr = (np.array(pairs, dtype=float).reshape(-1, 2) + 1)
    return outputs(nargout, arr, np.array(dists).reshape(-1, 1))


# ---------------------------------------------------------------- detection and segmentation metrics
def _iou_matrix(a, b):
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.maximum(0, np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]))
    ih = np.maximum(0, np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]))
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _boxes(value, label):
    a = np.atleast_2d(real(value, label)) if np.size(value) else np.zeros((0, 4))
    if a.ndim != 2 or a.shape[1] != 4 or np.any(a[:, 2:] <= 0):
        raise ValueError(f"{label} must be an M-by-4 array of [x y width height] with positive sizes")
    return a


def bboxPrecisionRecall(bboxes, groundTruthBboxes, threshold=0.5, *, nargout=1):
    """Precision and recall of detected boxes ([x y w h] rows) against ground-truth boxes.

    Pairs are assigned greedily by descending overlap; a pair is a true positive when its intersection-over-union reaches
    threshold (default 0.5), each box used once. precision = TP / detections, recall = TP / ground truths (0 when the denominator is 0).

    Example: bboxPrecisionRecall([[0, 0, 10, 10], [50, 50, 10, 10]], [[1, 1, 10, 10]], nargout=2)
    """
    d, g = _boxes(bboxes, "bboxes"), _boxes(groundTruthBboxes, "groundTruthBboxes")
    thr = scalar(threshold, "threshold", 0, 1, exclusive_min=True)
    iou = _iou_matrix(d, g) if len(d) and len(g) else np.zeros((len(d), len(g)))
    tp, used_d, used_g = 0, set(), set()
    for flat in np.argsort(-iou, axis=None, kind="stable"):
        i, j = np.unravel_index(flat, iou.shape)
        if iou[i, j] < thr:
            break
        if i in used_d or j in used_g:
            continue
        used_d.add(i)
        used_g.add(j)
        tp += 1
    precision = tp / len(d) if len(d) else 0.0
    recall = tp / len(g) if len(g) else 0.0
    return outputs(nargout, precision, recall)


def estimateAnchorBoxes(boxes, numAnchors, *, nargout=1):
    """Anchor box sizes [height width] from training boxes ([x y w h] rows) by IoU-distance k-means.

    Distance is 1 - IoU of origin-aligned boxes; seeds are chosen deterministically (k-means++-style, fixed seed) and refined by
    medians until stable. Anchors are sorted by area, descending. Second output: mean IoU of boxes with their cluster anchor.

    Example: estimateAnchorBoxes([[0, 0, 10, 20], [0, 0, 11, 19], [0, 0, 50, 40], [0, 0, 52, 38]], 2, nargout=2)
    """
    b = _boxes(boxes, "boxes")
    k = scalar(numAnchors, "numAnchors", 1, integer=True)
    wh = b[:, 2:4]
    if len(wh) < k:
        raise ValueError("There must be at least numAnchors boxes")

    def iou(w, c):
        inter = np.minimum(w[:, None, 0], c[None, :, 0]) * np.minimum(w[:, None, 1], c[None, :, 1])
        return inter / ((w[:, 0] * w[:, 1])[:, None] + (c[:, 0] * c[:, 1])[None] - inter)

    rng = np.random.default_rng(0)
    centers = wh[[rng.integers(len(wh))]]
    while len(centers) < k:
        d = 1 - iou(wh, centers).max(axis=1)
        centers = np.vstack([centers, wh[rng.choice(len(wh), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(wh))]])
    for _ in range(100):
        lab = iou(wh, centers).argmax(axis=1)
        new = np.array([np.median(wh[lab == c], axis=0) if np.any(lab == c) else centers[c] for c in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    sims = iou(wh, centers)
    lab = sims.argmax(axis=1)
    mean_iou = float(np.mean(sims[np.arange(len(wh)), lab]))
    order = np.argsort(-(centers[:, 0] * centers[:, 1]), kind="stable")
    anchors = centers[order][:, ::-1]
    return outputs(nargout, np.round(anchors), mean_iou)


def segmentationConfusionMatrix(LPred, LTruth):
    """Pixel confusion matrix between predicted and true label images (2-D or 3-D, numeric or logical).

    Element (i, j) counts pixels whose true class is the i-th and predicted class the j-th distinct label value (union of both
    images, ascending); rows are ground truth, columns predictions.

    Example: segmentationConfusionMatrix([[1, 1, 2], [2, 2, 1]], [[1, 2, 2], [2, 1, 1]])
    """
    p, t = np.asarray(LPred), np.asarray(LTruth)
    if p.shape != t.shape or p.ndim not in (2, 3) or p.dtype.kind not in "biuf" or t.dtype.kind not in "biuf":
        raise ValueError("LPred and LTruth must be numeric or logical label arrays of equal 2-D or 3-D size")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(t))):
        raise ValueError("Labels must be finite")
    classes = np.unique(np.concatenate([p.ravel(), t.ravel()]))
    ip = np.searchsorted(classes, p.ravel())
    it = np.searchsorted(classes, t.ravel())
    out = np.zeros((len(classes), len(classes)))
    np.add.at(out, (it, ip), 1)
    return out


def projectLidarPointsOnImage(worldPoints, intrinsics, tform, *, Indices=None, ImageSize=None, nargout=1):
    """Project 3-D lidar points into the image through a lidar-to-camera rigid transform and pinhole intrinsics.

    worldPoints is a pointCloud dictionary, N-by-3 or M-by-N-by-3 array; tform a rigid dictionary or 4-by-4 premultiplying matrix.
    Points behind the camera or outside ImageSize ([width height], default the intrinsics size) are dropped. Returns [x y]
    pixel rows and the one-based column-major indices of the projected points. Distortion is ignored.

    Example: projectLidarPointsOnImage([[0, 0, 5], [10, 0, 5], [0, 0, -1]], cameraIntrinsics([100, 100], [50, 50], [100, 100]), eye(4), nargout=2)
    """
    flat, finite = xyz_points(worldPoints, "worldPoints")
    k = intrinsic_matrix(intrinsics)
    t = np.asarray(tform["A"] if isinstance(tform, dict) and "A" in tform else tform, dtype=float)
    if t.shape != (4, 4) or not np.all(np.isfinite(t)):
        raise ValueError("tform must be a 4-by-4 rigid transform")
    if ImageSize is None:
        if not (isinstance(intrinsics, dict) and "ImageSize" in intrinsics):
            raise ValueError("ImageSize is required when intrinsics is a plain matrix")
        rows, cols = (float(v) for v in np.asarray(intrinsics["ImageSize"]).ravel()[:2])
    else:
        cols, rows = (float(v) for v in vector(ImageSize, 2, "ImageSize"))
    idx = np.arange(len(flat))
    if Indices is not None:
        sel = real(Indices, "Indices").astype(int).ravel() - 1
        if np.any(sel < 0) or np.any(sel >= len(flat)):
            raise ValueError("Indices are out of range")
        idx = sel
    cam = np.column_stack((flat[idx], np.ones(len(idx)))) @ t.T
    keep = finite[idx] & (cam[:, 2] > 0)
    proj = cam[:, :3] @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pix = proj[:, :2] / proj[:, 2:3]
    keep &= np.all(np.isfinite(pix), axis=1) & (pix[:, 0] >= 0.5) & (pix[:, 0] <= cols + 0.5) \
        & (pix[:, 1] >= 0.5) & (pix[:, 1] <= rows + 0.5)
    return outputs(nargout, pix[keep], (idx[keep] + 1).astype(float).reshape(-1, 1))


def patternWorldPoints(patternType, patternDims, squareSize):
    """World coordinates [x y] of the inner corners of a checkerboard (z = 0 plane), ordered down each column first.

    patternType must be 'checkerboard'; patternDims is [rows cols] of squares (at least 2 each); squareSize is the edge length.
    The result has (rows-1)*(cols-1) rows, starting at [squareSize squareSize].

    Example: patternWorldPoints("checkerboard", [3, 4], 10)
    """
    choice(patternType, ("checkerboard",), "patternType")
    dims = vector(patternDims, 2, "patternDims")
    if np.any(dims < 2) or np.any(dims != np.round(dims)):
        raise ValueError("patternDims must be integers of at least 2")
    size = scalar(squareSize, "squareSize", 0, exclusive_min=True)
    rows, cols = int(dims[0]), int(dims[1])
    xs, ys = np.meshgrid(np.arange(1, cols), np.arange(1, rows))
    return np.column_stack((xs.ravel(order="F"), ys.ravel(order="F"))) * size


def cameraIntrinsicsToOpenCV(intrinsics, *, nargout=1):
    """Convert a cameraIntrinsics dictionary to OpenCV conventions: 3-by-3 camera matrix (zero-based principal point) and distortion vector.

    Distortion order is [k1 k2 p1 p2 k3] (radial terms beyond three are appended after k3). Outputs: cameraMatrix, distCoeffs, imageSize.

    Example: cameraIntrinsicsToOpenCV(cameraIntrinsics([100, 100], [51, 41], [80, 100]), nargout=2)
    """
    if not isinstance(intrinsics, dict) or not {"K", "ImageSize"} <= intrinsics.keys():
        raise ValueError("Supply a cameraIntrinsics dictionary")
    k = intrinsic_matrix(intrinsics).copy()
    k[:2, 2] -= 1
    radial = np.zeros(3) if "RadialDistortion" not in intrinsics else np.pad(
        np.asarray(intrinsics["RadialDistortion"], float).ravel(), (0, 3))[:3]
    tang = np.zeros(2) if "TangentialDistortion" not in intrinsics else np.asarray(
        intrinsics["TangentialDistortion"], float).ravel()[:2]
    dist = np.array([radial[0], radial[1], tang[0], tang[1], radial[2]])
    return outputs(nargout, k, dist, np.asarray(intrinsics["ImageSize"], float).ravel())
