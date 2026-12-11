"""M34 point-cloud commands: local geometry features, keypoints, global registration, segmentation and meshes."""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree

from .image_cloud_m32 import cuboidModel
from .image_registration import _transform
from .image_util_m34 import choice, outputs, real, rng_for, scalar, vector, xyz_points


def _valid_points(ptCloud, minimum=1, label="ptCloud"):
    flat, ok = xyz_points(ptCloud, label)
    pts = flat[ok]
    if len(pts) < minimum:
        raise ValueError(f"{label} needs at least {minimum} valid points")
    return pts, np.nonzero(ok)[0]


def _mean_spacing(tree, pts):
    if len(pts) < 2:
        return 1.0
    d, _ = tree.query(pts, k=2)
    return float(d[:, 1].mean())


def _pca_neighborhood(pts, tree, k, radius):
    """Eigen-decomposition of local covariances: eigenvalues (descending), eigenvectors, neighbor counts."""
    n = len(pts)
    vals = np.full((n, 3), np.nan)
    vecs = np.full((n, 3, 3), np.nan)
    counts = np.zeros(n, int)
    if radius is None:
        _, idx = tree.query(pts, k=min(k, n))
        idx = np.atleast_2d(idx)
        neigh = [row for row in idx]
    else:
        neigh = tree.query_ball_point(pts, radius)
    for i, nb in enumerate(neigh):
        nb = np.asarray(nb, int)
        counts[i] = len(nb)
        if len(nb) < 3:
            continue
        q = pts[nb] - pts[nb].mean(axis=0)
        w, v = np.linalg.eigh(q.T @ q / len(nb))
        vals[i], vecs[i] = w[::-1], v[:, ::-1]
    return vals, vecs, counts


def _eig_features(lam):
    l1, l2, l3 = (np.maximum(lam[:, k], 0) for k in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        total = l1 + l2 + l3
        e = np.stack([l1, l2, l3], axis=1) / total[:, None]
        ent = -np.nansum(np.where(e > 0, e * np.log(np.where(e > 0, e, 1)), 0), axis=1)
        out = {"Linearity": (l1 - l2) / l1, "Planarity": (l2 - l3) / l1, "Sphericity": l3 / l1,
               "Omnivariance": np.cbrt(l1 * l2 * l3), "Anisotropy": (l1 - l3) / l1, "Eigenentropy": ent,
               "SumEigenvalues": total, "SurfaceVariation": l3 / total}
    bad = ~np.isfinite(lam).all(axis=1)
    for v in out.values():
        v[bad] = np.nan
    return out


def eigenFeature(eigenvalues):
    """Shape descriptors from sorted local covariance eigenvalues.

    eigenvalues is N-by-3 (or a length-3 vector) with lambda1 >= lambda2 >= lambda3 >= 0. Returns a dictionary of
    N-by-1 arrays: Linearity (l1-l2)/l1, Planarity (l2-l3)/l1, Sphericity l3/l1, Omnivariance (l1 l2 l3)^(1/3),
    Anisotropy (l1-l3)/l1, Eigenentropy of the normalized eigenvalues, SumEigenvalues and SurfaceVariation
    l3/(l1+l2+l3).

    Example: eigenFeature([[4, 1, 0.25], [1, 1, 1]])
    """
    lam = np.atleast_2d(real(eigenvalues, "eigenvalues"))
    if lam.shape[1] != 3 or np.any(np.diff(lam, axis=1) > 1e-12) or np.any(lam < 0) or np.any(lam[:, 0] == 0):
        raise ValueError("eigenvalues must be N-by-3, nonnegative, in descending order and not all zero per row")
    return _eig_features(lam)


def extractEigenFeatures(ptCloud, *, NumNeighbors=10, Radius=None):
    """Per-point geometric features from the eigenvalues of the local covariance matrix.

    Neighborhoods are the NumNeighbors nearest points (default 10) or, with Radius, all points within that
    distance. Returns a dictionary of N-by-1 arrays (NaN where fewer than three neighbors exist or the
    point is invalid): the eigenFeature descriptors plus Verticality (1 - |n_z| of the local normal) and the
    N-by-3 Eigenvalues and Normals (unit smallest-variance directions).

    Example: extractEigenFeatures(pointCloud([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 0.01], [2, 0, 0]]), NumNeighbors=5)
    """
    flat, ok = xyz_points(ptCloud)
    pts = flat[ok]
    if len(pts) < 3:
        raise ValueError("ptCloud needs at least three valid points")
    k = scalar(NumNeighbors, "NumNeighbors", 3, integer=True)
    rad = None if Radius is None else scalar(Radius, "Radius", 0, exclusive_min=True)
    tree = cKDTree(pts)
    lam, vec, _ = _pca_neighborhood(pts, tree, k, rad)
    feats = _eig_features(lam)
    normals = vec[:, :, 2]
    feats["Verticality"] = 1 - np.abs(normals[:, 2])
    full = {}
    for key, v in feats.items():
        arr = np.full((len(flat),) + v.shape[1:], np.nan)
        arr[ok] = v
        full[key] = arr
    ev = np.full((len(flat), 3), np.nan)
    ev[ok] = lam
    nm = np.full((len(flat), 3), np.nan)
    nm[ok] = normals
    full["Eigenvalues"], full["Normals"] = ev, nm
    return full


def detectISSFeatures(ptCloud, *, SalientRadius=None, NonMaxRadius=None, Gamma21=0.975, Gamma32=0.975, MinNeighbors=5):
    """Intrinsic shape signature keypoints of a point cloud.

    For every point the density-weighted covariance of its neighbors within SalientRadius is decomposed
    (default radius: six times the mean nearest-neighbor spacing). Candidates need lambda2/lambda1 < Gamma21,
    lambda3/lambda2 < Gamma32, a nonzero lambda3 (locally flat points never qualify) and at least MinNeighbors neighbors; among candidates only those with the
    largest lambda3 within NonMaxRadius (default four times the spacing) survive. Returns (indices, saliency):
    one-based indices into the cloud and the smallest eigenvalue, strongest first.

    Example: detectISSFeatures(pointCloud([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 1], [2, 2, 0.2], [0.2, 0.7, 0.3], [0.9, 0.1, 0.6]]), SalientRadius=2, NonMaxRadius=1, MinNeighbors=3)
    """
    pts, idx = _valid_points(ptCloud, 4)
    tree = cKDTree(pts)
    sp = _mean_spacing(tree, pts)
    sr = 6 * sp if SalientRadius is None else scalar(SalientRadius, "SalientRadius", 0, exclusive_min=True)
    nr = 4 * sp if NonMaxRadius is None else scalar(NonMaxRadius, "NonMaxRadius", 0, exclusive_min=True)
    g21 = scalar(Gamma21, "Gamma21", 0, 1)
    g32 = scalar(Gamma32, "Gamma32", 0, 1)
    mn = scalar(MinNeighbors, "MinNeighbors", 3, integer=True)
    counts = np.array([len(v) for v in tree.query_ball_point(pts, sr)])
    sal = np.zeros(len(pts))
    cand = np.zeros(len(pts), bool)
    for i, nb in enumerate(tree.query_ball_point(pts, sr)):
        if len(nb) < mn:
            continue
        nb = np.asarray(nb)
        w = 1.0 / counts[nb]
        q = pts[nb] - pts[i]
        cov = (q * w[:, None]).T @ q / w.sum()
        lam = np.sort(np.linalg.eigvalsh(cov))[::-1]
        if lam[2] > 1e-9 * lam[0] and lam[1] / lam[0] < g21 and lam[2] / lam[1] < g32:
            cand[i] = True
            sal[i] = lam[2]
    keep = []
    cidx = np.nonzero(cand)[0]
    for i in cidx[np.argsort(-sal[cidx], kind="stable")]:
        if all(np.linalg.norm(pts[i] - pts[j]) > nr for j in keep):
            keep.append(i)
    keep = np.array(keep, int)
    return idx[keep] + 1, sal[keep]


def _oriented_normals(pts, tree, k, viewpoint, given=None):
    if given is not None:
        n = np.asarray(given, float)
    else:
        _, vec, _ = _pca_neighborhood(pts, tree, max(k, 5), None)
        n = vec[:, :, 2]
    flip = np.einsum("ij,ij->i", n, viewpoint - pts) < 0
    n = np.where(flip[:, None], -n, n)
    return n


def _spfh(pts, normals, nbr, nbins):
    n, k = nbr.shape
    out = np.zeros((n, 3 * nbins))
    for i in range(n):
        q = nbr[i][nbr[i] != i]
        if not len(q):
            continue
        d = pts[q] - pts[i]
        dist = np.linalg.norm(d, axis=1)
        good = dist > 0
        q, d, dist = q[good], d[good], dist[good]
        if not len(q):
            continue
        dn = d / dist[:, None]
        ns, nt = np.repeat(normals[i][None], len(q), 0), normals[q]
        swap = np.abs(np.einsum("ij,ij->i", ns, dn)) < np.abs(np.einsum("ij,ij->i", nt, -dn))
        src_n = np.where(swap[:, None], nt, ns)
        tgt_n = np.where(swap[:, None], ns, nt)
        dd = np.where(swap[:, None], -dn, dn)
        u = src_n
        v = np.cross(u, dd)
        vn = np.linalg.norm(v, axis=1, keepdims=True)
        v = v / np.where(vn == 0, 1, vn)
        w = np.cross(u, v)
        alpha = np.einsum("ij,ij->i", v, tgt_n)
        phi = np.einsum("ij,ij->i", u, dd)
        theta = np.arctan2(np.einsum("ij,ij->i", w, tgt_n), np.einsum("ij,ij->i", u, tgt_n))
        for c, (val, lo, hi) in enumerate(((alpha, -1, 1), (phi, -1, 1), (theta, -np.pi, np.pi))):
            b = np.clip(((val - lo) / (hi - lo) * nbins).astype(int), 0, nbins - 1)
            out[i, c * nbins:(c + 1) * nbins] = np.bincount(b, minlength=nbins) * (100.0 / len(q))
    return out


def extractFPFHFeatures(ptCloud, *, NumNeighbors=20, Radius=None, NumBins=11, ViewPoint=(0, 0, 0)):
    """Fast point feature histograms (33 values per point by default) of a point cloud.

    Normals come from the cloud's Normal field or from local plane fits, and are oriented toward ViewPoint
    (default the origin, the sensor). Simplified point feature histograms of angle triples (alpha, phi, theta)
    are built over the NumNeighbors nearest points (limited to Radius if given) and combined with
    distance-weighted neighbor histograms. Each of the three NumBins-bin blocks is normalized to unit sum.
    Returns an N-by-3*NumBins array for the valid points (rows of invalid points are NaN).

    Example: extractFPFHFeatures(pointCloud([[0, 0, 1], [1, 0, 1.1], [0, 1, 1.2], [1, 1, 1], [0.5, 0.5, 1.3], [2, 0, 1], [0, 2, 1.1], [2, 2, 1.4]]), NumNeighbors=4)
    """
    flat, ok = xyz_points(ptCloud)
    pts = flat[ok]
    if len(pts) < 4:
        raise ValueError("ptCloud needs at least four valid points")
    k = scalar(NumNeighbors, "NumNeighbors", 3, integer=True)
    nb = scalar(NumBins, "NumBins", 2, integer=True)
    vp = vector(ViewPoint, 3, "ViewPoint")
    tree = cKDTree(pts)
    given = None
    if isinstance(ptCloud, dict) and ptCloud.get("Normal") is not None:
        given = np.asarray(ptCloud["Normal"], float).reshape(-1, 3)[ok]
    normals = _oriented_normals(pts, tree, k, vp, given)
    kk = min(k + 1, len(pts))
    dist, nbr = tree.query(pts, k=kk)
    if Radius is not None:
        rad = scalar(Radius, "Radius", 0, exclusive_min=True)
        nbr = np.where(dist <= rad, nbr, np.arange(len(pts))[:, None])
    sp = _spfh(pts, normals, nbr, nb)
    fp = sp.copy()
    for i in range(len(pts)):
        q = nbr[i][nbr[i] != i]
        if not len(q):
            continue
        w = 1.0 / np.maximum(np.linalg.norm(pts[q] - pts[i], axis=1), 1e-12)
        fp[i] += (sp[q] * w[:, None]).sum(axis=0) / len(q)
    for c in range(3):
        blk = fp[:, c * nb:(c + 1) * nb]
        s = blk.sum(axis=1, keepdims=True)
        fp[:, c * nb:(c + 1) * nb] = blk / np.where(s == 0, 1, s)
    out = np.full((len(flat), 3 * nb), np.nan)
    out[ok] = fp
    return out


def pcmatchfeatures(features1, features2, ptCloud1=None, ptCloud2=None, *, RejectRatio=0.95, Unique=False):
    """Match point-cloud feature descriptors by nearest neighbor in feature space.

    features1 (N1-by-D) and features2 (N2-by-D) are descriptor rows (e.g. from extractFPFHFeatures); ptCloud1
    and ptCloud2 are optional and only checked for matching row counts. A pair is kept when the nearest
    distance divided by the second-nearest is at most RejectRatio; with Unique true each second-cloud
    descriptor is used once (the closest claim wins). Rows with NaN are ignored. Returns (indexPairs
    [i1 i2] one-based, distances).

    Example: pcmatchfeatures([[1, 0], [0, 1]], [[0.9, 0.1], [0.1, 1], [5, 5]])
    """
    f1 = np.atleast_2d(real_nan(features1, "features1"))
    f2 = np.atleast_2d(real_nan(features2, "features2"))
    if f1.shape[1] != f2.shape[1]:
        raise ValueError("features1 and features2 must have the same number of columns")
    for pc, f, name in ((ptCloud1, f1, "ptCloud1"), (ptCloud2, f2, "ptCloud2")):
        if pc is not None and len(xyz_points(pc, name)[0]) != len(f):
            raise ValueError(f"{name} must have one point per feature row")
    ratio = scalar(RejectRatio, "RejectRatio", 0, 1)
    good2 = np.nonzero(np.isfinite(f2).all(axis=1))[0]
    if len(good2) < 2:
        raise ValueError("features2 needs at least two valid rows")
    tree = cKDTree(f2[good2])
    pairs, dists = [], []
    for i in np.nonzero(np.isfinite(f1).all(axis=1))[0]:
        d, j = tree.query(f1[i], k=2)
        if d[1] == 0 or d[0] / d[1] <= ratio:
            pairs.append((i + 1, good2[j[0]] + 1))
            dists.append(d[0])
    pairs = np.array(pairs, int).reshape(-1, 2)
    dists = np.array(dists)
    if Unique and len(pairs):
        order = np.argsort(dists, kind="stable")
        seen, keep = set(), []
        for o in order:
            if pairs[o, 1] not in seen:
                seen.add(pairs[o, 1])
                keep.append(o)
        keep = np.sort(keep)
        pairs, dists = pairs[keep], dists[keep]
    return pairs, dists


def real_nan(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or np.any(np.isinf(a)):
        raise ValueError(f"{label} must be a numeric array without infinite values")
    return a.astype(float)


def pcregisterfgr(moving, fixed, *, NumNeighbors=20, MaxIterations=64, Features=None):
    """Global rigid registration of two point clouds by fast global registration.

    FPFH descriptors (extractFPFHFeatures; or Features = (features1, features2)) give mutual
    nearest-neighbor correspondences. A graduated-nonconvexity (Geman-McClure) cost over the correspondences
    is minimized by weighted linearized updates, annealing the scale from the cloud diameter down to a few
    percent of it over MaxIterations iterations. Both clouds are assumed to be in sensor coordinates (normals
    point toward the origin). Returns (tform, rmse): a rigid transform dictionary mapping moving onto fixed
    and the RMSE of the correspondences.

    Example: pcregisterfgr(pointCloud([[0, 0, 1], [1, 0, 1.2], [0, 1, 1.1], [1, 1, 1.4], [0.5, 0.5, 1.6], [2, 0, 1], [0, 2, 1.3], [2, 2, 1.1]]), pointCloud([[0, 0, 1], [1, 0, 1.2], [0, 1, 1.1], [1, 1, 1.4], [0.5, 0.5, 1.6], [2, 0, 1], [0, 2, 1.3], [2, 2, 1.1]]), NumNeighbors=4)
    """
    pm, _ = _valid_points(moving, 4, "moving")
    pf, _ = _valid_points(fixed, 4, "fixed")
    iters = scalar(MaxIterations, "MaxIterations", 1, integer=True)
    if Features is None:
        f1 = extractFPFHFeatures(moving, NumNeighbors=NumNeighbors)
        f2 = extractFPFHFeatures(fixed, NumNeighbors=NumNeighbors)
        f1 = f1[np.isfinite(f1).all(axis=1)]
        f2 = f2[np.isfinite(f2).all(axis=1)]
    else:
        f1, f2 = (np.atleast_2d(real(v, "Features")) for v in Features)
    if len(f1) != len(pm) or len(f2) != len(pf):
        raise ValueError("Feature rows must correspond to the valid points of the clouds")
    t1, t2 = cKDTree(f1), cKDTree(f2)
    _, a2b = t2.query(f1)
    _, b2a = t1.query(f2)
    ia = np.array([i for i in range(len(pm)) if b2a[a2b[i]] == i], int)
    if len(ia) < 3:
        raise ValueError("Too few mutual feature correspondences; the clouds do not share enough structure")
    p, q = pf[a2b[ia]], pm[ia]
    diam = max(np.linalg.norm(pf.max(axis=0) - pf.min(axis=0)), np.linalg.norm(pm.max(axis=0) - pm.min(axis=0)))
    mu = diam ** 2
    floor = (0.01 * diam) ** 2
    rot, tr = np.eye(3), np.zeros(3)
    for it in range(iters):
        qt = q @ rot.T + tr
        w = (mu / (mu + ((p - qt) ** 2).sum(axis=1))) ** 2
        # linearized small-motion step: minimize sum w |p - (qt + omega x qt + dt)|^2
        a = np.zeros((6, 6))
        b = np.zeros(6)
        for wi, pi, qi in zip(w, p, qt):
            jac = np.hstack([-skew(qi), np.eye(3)])
            a += wi * jac.T @ jac
            b += wi * jac.T @ (pi - qi)
        xi = np.linalg.solve(a + 1e-9 * np.eye(6), b)
        om, dt = xi[:3], xi[3:]
        th = np.linalg.norm(om)
        dr = np.eye(3) if th < 1e-12 else _rodrigues(om / th, th)
        rot, tr = dr @ rot, dr @ tr + dt
        if (it + 1) % 4 == 0 and mu > floor:
            mu = max(mu / 1.4, floor)
    resid = np.sqrt(np.mean(((q @ rot.T + tr) - p) ** 2) * 3)
    a = np.eye(4)
    a[:3, :3], a[:3, 3] = rot, tr
    return _transform(a, "rigid"), float(resid)


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _rodrigues(axis, angle):
    k = skew(axis)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


# ----------------------------------------------------------------------------- selection and segmentation

def findPointsInCylinder(ptCloud, cylinder):
    """One-based indices of the points inside a finite cylinder.

    cylinder is a cylinderModel dictionary or the vector [x1 y1 z1 x2 y2 z2 r] of end-cap centers and radius.
    A point is inside when its distance to the axis is at most r and its projection lies between the caps.
    Invalid points are never selected.

    Example: findPointsInCylinder([[0, 0, 0.5], [0.5, 0, 0.5], [2, 0, 0.5], [0, 0, 3]], [0, 0, 0, 0, 0, 1, 1])
    """
    pts, idx = _valid_points(ptCloud, 0)
    if isinstance(cylinder, dict):
        par = cylinder.get("Parameters")
        if par is None:
            raise ValueError("cylinder must be a cylinderModel dictionary or a 7-element vector")
        cyl = vector(par, 7, "cylinder")
    else:
        cyl = vector(cylinder, 7, "cylinder")
    p1, p2, r = cyl[:3], cyl[3:6], cyl[6]
    axis = p2 - p1
    h = np.linalg.norm(axis)
    if h == 0 or r <= 0:
        raise ValueError("The cylinder needs distinct end caps and a positive radius")
    axis = axis / h
    rel = pts - p1
    along = rel @ axis
    radial = np.linalg.norm(rel - np.outer(along, axis), axis=1)
    inside = (along >= 0) & (along <= h) & (radial <= r)
    return idx[inside] + 1


def pcsegplanes(ptCloud, maxDistance, *, MaxPlanes=3, MinPoints=10, MaxNumTrials=500, seed=None):
    """Extract several planes from a point cloud by sequential RANSAC.

    Planes are fitted repeatedly to the not yet labeled points; a plane is accepted when it has at least
    MinPoints inliers within maxDistance, until MaxPlanes planes are found or no plane qualifies. Every
    plane is refined by a least-squares fit to its inliers. seed fixes the sampling. Returns (labels,
    planes): labels has one entry per cloud point (0 = unassigned, k = plane k) and planes is K-by-4
    [a b c d] with unit normals and a*x + b*y + c*z + d = 0.

    Example: pcsegplanes(pointCloud([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 0], [0, 0, 1], [0, 1, 1], [0, 0.5, 2], [0, 1, 2], [0, 0.2, 1.5]]), 0.01, MaxPlanes=2, MinPoints=4, seed=1)
    """
    flat, ok = xyz_points(ptCloud)
    pts = flat[ok]
    ids = np.nonzero(ok)[0]
    md = scalar(maxDistance, "maxDistance", 0, exclusive_min=True)
    mp = scalar(MaxPlanes, "MaxPlanes", 1, integer=True)
    mpts = scalar(MinPoints, "MinPoints", 3, integer=True)
    trials = scalar(MaxNumTrials, "MaxNumTrials", 1, integer=True)
    rng = rng_for(seed)
    labels = np.zeros(len(flat), int)
    remaining = np.arange(len(pts))
    planes = []
    for plane_id in range(1, mp + 1):
        if len(remaining) < max(mpts, 3):
            break
        best, best_count = None, 0
        for _ in range(trials):
            s = pts[rng.choice(remaining, 3, replace=False)]
            nrm = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(nrm) < 1e-12:
                continue
            nrm /= np.linalg.norm(nrm)
            dist = np.abs((pts[remaining] - s[0]) @ nrm)
            count = int((dist <= md).sum())
            if count > best_count:
                best, best_count = (nrm, s[0]), count
        if best is None or best_count < mpts:
            break
        nrm, p0 = best
        inl = remaining[np.abs((pts[remaining] - p0) @ nrm) <= md]
        c = pts[inl].mean(axis=0)
        _, vec = np.linalg.eigh((pts[inl] - c).T @ (pts[inl] - c))
        nrm = vec[:, 0]
        inl = remaining[np.abs((pts[remaining] - c) @ nrm) <= md]
        labels[ids[inl]] = plane_id
        planes.append(np.append(nrm, -nrm @ c))
        remaining = np.setdiff1d(remaining, inl)
    return labels, np.array(planes).reshape(-1, 4)


def pcclusterprops(ptCloud, labels):
    """Summary properties of labeled point clusters.

    labels has one nonnegative integer per cloud point (0 = background, as from pcsegdist). Returns a
    dictionary with Labels (the cluster ids present), Count, Centroid (K-by-3), Limits (K-by-6
    [xmin xmax ymin ymax zmin zmax]), Extent (K-by-3 side lengths) and Spread (K-by-3 standard deviations).

    Example: pcclusterprops([[0, 0, 0], [1, 0, 0], [5, 5, 5], [6, 5, 5]], [1, 1, 2, 2])
    """
    flat, ok = xyz_points(ptCloud)
    lab = np.asarray(labels).reshape(-1)
    if lab.size != len(flat) or lab.dtype.kind not in "biuf" or np.any(lab < 0) or np.any(np.mod(lab, 1) != 0):
        raise ValueError("labels must hold one nonnegative integer per point")
    lab = lab.astype(int)
    ids = np.unique(lab[(lab > 0) & ok])
    cnt, cen, lim, ext, spr = [], [], [], [], []
    for k in ids:
        p = flat[(lab == k) & ok]
        cnt.append(len(p))
        cen.append(p.mean(axis=0))
        lim.append(np.column_stack([p.min(axis=0), p.max(axis=0)]).reshape(-1))
        ext.append(p.max(axis=0) - p.min(axis=0))
        spr.append(p.std(axis=0))
    return {"Labels": ids, "Count": np.array(cnt, int), "Centroid": np.array(cen).reshape(-1, 3),
            "Limits": np.array(lim).reshape(-1, 6), "Extent": np.array(ext).reshape(-1, 3),
            "Spread": np.array(spr).reshape(-1, 3)}


def pcfitcuboid(ptCloud):
    """Smallest-footprint upright cuboid enclosing a point cloud.

    The footprint is the minimum-area rectangle of the convex hull in the x-y plane (rotating-edge search);
    the height spans the z range. Returns a cuboidModel dictionary [xc yc zc xlen ylen zlen 0 0 zrot] with the
    rotation about z in degrees.

    Example: pcfitcuboid([[0, 0, 0], [4, 0, 1], [4, 2, 0], [0, 2, 1], [2, 1, 2]])
    """
    pts, _ = _valid_points(ptCloud, 3)
    xy = pts[:, :2]
    if np.ptp(xy[:, 0]) == 0 and np.ptp(xy[:, 1]) == 0:
        raise ValueError("The points need a nonzero extent in the x-y plane")
    try:
        hull = xy[ConvexHull(xy).vertices]
    except Exception:
        hull = xy
    best = None
    edges = np.roll(hull, -1, axis=0) - hull
    for e in edges:
        n = np.linalg.norm(e)
        if n == 0:
            continue
        c, s = e / n
        rot = np.array([[c, s], [-s, c]])
        q = xy @ rot.T
        mn, mx = q.min(axis=0), q.max(axis=0)
        area = (mx - mn).prod()
        if best is None or area < best[0] - 1e-12:
            best = (area, np.degrees(np.arctan2(s, c)), mn, mx, rot)
    _, yaw, mn, mx, rot = best
    center_local = (mn + mx) / 2
    center = rot.T @ center_local
    zmin, zmax = pts[:, 2].min(), pts[:, 2].max()
    dims = mx - mn
    return cuboidModel([center[0], center[1], (zmin + zmax) / 2, dims[0], dims[1], max(zmax - zmin, 0.0), 0, 0, yaw])


def segmentGroundSMRF(ptCloud, *, CellSize=1, MaxWindowRadius=18, SlopeThreshold=0.15, ElevationThreshold=0.5,
                      nargout=2):
    """Separate ground from objects with a simple progressive morphological filter on a height raster.

    The lowest point per CellSize cell forms a surface (gaps filled from the nearest cell) that is opened
    with growing windows up to MaxWindowRadius cells; cells that drop by more than min(SlopeThreshold *
    window growth * CellSize, ElevationThreshold) are replaced by the opened value. A point is ground
    when it lies at most ElevationThreshold above the filtered surface. Returns (groundIdx, nonGroundIdx),
    one-based and ascending.

    Example: segmentGroundSMRF([[0, 0, 0], [1, 0, 0.05], [2, 0, 0], [3, 0, 0.02], [1, 1, 3], [2, 1, 3.1], [0, 2, 0], [3, 3, 0]], CellSize=1, MaxWindowRadius=2)
    """
    pts, idx = _valid_points(ptCloud, 1)
    cs = scalar(CellSize, "CellSize", 0, exclusive_min=True)
    mw = scalar(MaxWindowRadius, "MaxWindowRadius", 1, integer=True)
    slope = scalar(SlopeThreshold, "SlopeThreshold", 0)
    et = scalar(ElevationThreshold, "ElevationThreshold", 0, exclusive_min=True)
    mn = pts[:, :2].min(axis=0)
    cell = np.floor((pts[:, :2] - mn) / cs).astype(int)
    shape = tuple(cell.max(axis=0) + 1)
    surf = np.full(shape, np.inf)
    np.minimum.at(surf, (cell[:, 0], cell[:, 1]), pts[:, 2])
    empty = ~np.isfinite(surf)
    if empty.any():
        near = ndi.distance_transform_edt(empty, return_distances=False, return_indices=True)
        surf = surf[tuple(near)]
    cur = surf.copy()
    prev = 0
    for w in range(1, mw + 1):
        size = 2 * w + 1
        opened = ndi.grey_opening(cur, size=(size, size), mode="nearest")
        thr = min(slope * (w - prev) * cs * w, et)
        cur = np.where(cur - opened > thr, opened, cur)
        prev = w
    height = pts[:, 2] - cur[cell[:, 0], cell[:, 1]]
    ground = height <= et
    return outputs(nargout, idx[ground] + 1, idx[~ground] + 1)


# ----------------------------------------------------------------------------- triangle meshes

def _mesh(mesh, label="mesh"):
    if not isinstance(mesh, dict) or "Vertices" not in mesh or "Faces" not in mesh:
        raise ValueError(f"{label} must be a surfaceMesh dictionary")
    v = np.asarray(mesh["Vertices"], float)
    f = np.asarray(mesh["Faces"]).astype(int)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or f.min() < 1 or f.max() > len(v):
        raise ValueError(f"{label} must hold N-by-3 vertices and M-by-3 one-based faces")
    return v, f


def surfaceMesh(vertices, faces):
    """Triangle mesh container from N-by-3 vertices and M-by-3 one-based vertex indices per face.

    Returns a dictionary with Vertices, Faces, NumVertices, NumFaces, FaceNormals (unit), FaceAreas and
    SurfaceArea.

    Example: surfaceMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], [[1, 2, 3], [2, 4, 3]])
    """
    v = np.atleast_2d(real(vertices, "vertices"))
    f = np.atleast_2d(np.asarray(faces))
    if v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iuf" or np.any(np.mod(f, 1) != 0):
        raise ValueError("vertices must be N-by-3 and faces M-by-3 integers")
    f = f.astype(int)
    if f.min() < 1 or f.max() > len(v):
        raise ValueError("faces must index vertices with one-based integers")
    cr = np.cross(v[f[:, 1] - 1] - v[f[:, 0] - 1], v[f[:, 2] - 1] - v[f[:, 0] - 1])
    area = np.linalg.norm(cr, axis=1) / 2
    nrm = cr / np.where(area[:, None] == 0, 1, 2 * area[:, None])
    return {"Vertices": v, "Faces": f, "NumVertices": len(v), "NumFaces": len(f), "FaceNormals": nrm,
            "FaceAreas": area, "SurfaceArea": float(area.sum())}


def smoothSurfaceMesh(mesh, iterations=1, *, Weight=0.5, FixBoundary=True):
    """Laplacian smoothing of a triangle mesh.

    Each iteration moves a vertex toward the mean of its edge neighbors by the fraction Weight (0 to 1).
    With FixBoundary true, vertices on open edges stay in place. Returns a new surfaceMesh dictionary.

    Example: smoothSurfaceMesh(surfaceMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1], [0.5, 0.5, 2]], [[1, 2, 3], [2, 4, 3], [3, 4, 5]]), 2)
    """
    v, f = _mesh(mesh)
    it = scalar(iterations, "iterations", 0, integer=True)
    w = scalar(Weight, "Weight", 0, 1)
    n = len(v)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]) - 1
    und = np.sort(edges, axis=1)
    uniq, counts = np.unique(und, axis=0, return_counts=True)
    boundary = np.zeros(n, bool)
    for a, b in uniq[counts == 1]:
        boundary[a] = boundary[b] = True
    nbrs = [set() for _ in range(n)]
    for a, b in uniq:
        nbrs[a].add(b)
        nbrs[b].add(a)
    cur = v.copy()
    for _ in range(it):
        new = cur.copy()
        for i in range(n):
            if not nbrs[i] or (FixBoundary and boundary[i]):
                continue
            new[i] = cur[i] + w * (cur[list(nbrs[i])].mean(axis=0) - cur[i])
        cur = new
    return surfaceMesh(cur, f)


def clusterConnectedFaces(mesh):
    """Label the connected components of a triangle mesh (faces joined through shared vertices).

    Returns a vector with one component label (1..K) per face, numbered by first appearance.

    Example: clusterConnectedFaces(surfaceMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5], [6, 5, 5], [5, 6, 5]], [[1, 2, 3], [4, 5, 6]]))
    """
    v, f = _mesh(mesh)
    parent = np.arange(len(v))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for tri in f - 1:
        r0 = find(tri[0])
        for x in tri[1:]:
            rx = find(x)
            if rx != r0:
                parent[rx] = r0
    roots = np.array([find(t[0]) for t in f - 1])
    _, first = np.unique(roots, return_index=True)
    order = {roots[i]: k + 1 for k, i in enumerate(np.sort(first))}
    return np.array([order[r] for r in roots], int)
