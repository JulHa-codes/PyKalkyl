"""M32 point-cloud and lidar geometry commands: scan-context descriptors, cylinder fitting, elevation rasters, shape models."""

import numpy as np
from scipy.spatial import cKDTree

from .image_util_m32 import outputs, real, scalar, vector, xyz_points


def scanContextDescriptor(ptCloud, *, NumBins=(20, 60), MinPointsPerBin=5, SensorOrigin=(0, 0), RadialRange=None):
    """Scan-context matrix: maximum z of the points in each polar (ring, sector) bin around the sensor.

    ptCloud is a pointCloud dictionary or N-by-3 array. NumBins = [rings sectors]; bins with fewer than MinPointsPerBin points are
    NaN; SensorOrigin = [x y]; RadialRange = [rmin rmax] (default 0 to the farthest point). Rows run from the inner ring
    outwards, columns counterclockwise from +x.

    Example: scanContextDescriptor([[1, 0, 1], [1.1, 0.1, 2], [0.9, -0.1, 3]], NumBins=[2, 4], MinPointsPerBin=1, RadialRange=[0, 2])
    """
    flat, ok = xyz_points(ptCloud)
    pts = flat[ok]
    if not len(pts):
        raise ValueError("The point cloud has no valid points")
    nr, ns = (int(v) for v in vector(NumBins, 2, "NumBins"))
    if nr < 1 or ns < 1:
        raise ValueError("NumBins must be positive integers")
    minpts = scalar(MinPointsPerBin, "MinPointsPerBin", 1, integer=True)
    origin = vector(SensorOrigin, 2, "SensorOrigin")
    dx, dy = pts[:, 0] - origin[0], pts[:, 1] - origin[1]
    radius = np.hypot(dx, dy)
    if RadialRange is None:
        rmin, rmax = 0.0, float(radius.max())
    else:
        rmin, rmax = vector(RadialRange, 2, "RadialRange")
        if rmin < 0 or rmax <= rmin:
            raise ValueError("RadialRange must be [rmin rmax] with 0 <= rmin < rmax")
    if rmax <= rmin:
        raise ValueError("The point cloud has no radial extent")
    keep = (radius >= rmin) & (radius <= rmax)
    ring = np.minimum(((radius[keep] - rmin) / (rmax - rmin) * nr).astype(int), nr - 1)
    angle = np.mod(np.arctan2(dy[keep], dx[keep]), 2 * np.pi)
    sector = np.minimum((angle / (2 * np.pi) * ns).astype(int), ns - 1)
    height = pts[keep, 2]
    top = np.full((nr, ns), -np.inf)
    count = np.zeros((nr, ns), int)
    np.maximum.at(top, (ring, sector), height)
    np.add.at(count, (ring, sector), 1)
    return np.where(count >= minpts, top, np.nan)


def _cylinder_fit(p):
    """Algebraic-geometric cylinder fit: axis from normals-free PCA seed, refined by a few Gauss-Newton steps."""
    center = p.mean(axis=0)
    q = p - center
    cov = q.T @ q
    vals, vecs = np.linalg.eigh(cov)
    best = None
    for axis0 in vecs.T:
        axis = axis0
        a = np.cross(axis, [1, 0, 0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0, 1, 0])
        a /= np.linalg.norm(a)
        b = np.cross(axis, a)
        for _ in range(30):
            # fit circle in the plane orthogonal to the axis
            uv = np.column_stack((q @ a, q @ b))
            design = np.column_stack((2 * uv, np.ones(len(uv))))
            sol, *_ = np.linalg.lstsq(design, (uv ** 2).sum(1), rcond=None)
            c2 = sol[:2]
            r2 = sol[2] + c2 @ c2
            if r2 <= 0:
                break
            res = np.hypot(*(uv - c2).T) - np.sqrt(r2)
            # rotate axis slightly to reduce residual (numerical gradient)
            base = np.sum(res ** 2)
            improved = False
            for da in (a, b):
                for step in (0.05, -0.05, 0.01, -0.01, 0.002, -0.002):
                    cand = axis + step * da
                    cand /= np.linalg.norm(cand)
                    ca = np.cross(cand, a)
                    if np.linalg.norm(ca) < 1e-9:
                        continue
                    a2 = np.cross(cand, [1, 0, 0]) if abs(cand[0]) < 0.9 else np.cross(cand, [0, 1, 0])
                    a2 /= np.linalg.norm(a2)
                    b2 = np.cross(cand, a2)
                    uv2 = np.column_stack((q @ a2, q @ b2))
                    d2 = np.column_stack((2 * uv2, np.ones(len(uv2))))
                    s2, *_ = np.linalg.lstsq(d2, (uv2 ** 2).sum(1), rcond=None)
                    rr = s2[2] + s2[:2] @ s2[:2]
                    if rr <= 0:
                        continue
                    cost = np.sum((np.hypot(*(uv2 - s2[:2]).T) - np.sqrt(rr)) ** 2)
                    if cost < base - 1e-14:
                        axis, a, b, base, improved = cand, a2, b2, cost, True
                        break
                if improved:
                    break
            if not improved:
                break
        uv = np.column_stack((q @ a, q @ b))
        design = np.column_stack((2 * uv, np.ones(len(uv))))
        sol, *_ = np.linalg.lstsq(design, (uv ** 2).sum(1), rcond=None)
        r2 = sol[2] + sol[:2] @ sol[:2]
        if r2 <= 0:
            continue
        radius = np.sqrt(r2)
        cost = np.sum((np.hypot(*(uv - sol[:2]).T) - radius) ** 2)
        if best is None or cost < best[0]:
            best = (cost, axis.copy(), center + sol[0] * a + sol[1] * b, radius)
    if best is None:
        return None
    return best[1], best[2], best[3]


def _cylinder_params(axis, point, radius, p):
    t = (p - point) @ axis
    lo, hi = t.min(), t.max()
    return np.concatenate([point + lo * axis, point + hi * axis, [radius]])


def _cyl_residual(values, params):
    a, b, r = params[:3], params[3:6], params[6]
    axis = b - a
    length = np.linalg.norm(axis)
    axis = axis / length
    w = values - a
    along = w @ axis
    radial = np.linalg.norm(w - np.outer(along, axis), axis=1)
    return np.abs(radial - r)


def pcfitcylinder(ptCloud, maxDistance, referenceVector=None, maxAngularDistance=5, *, MaxNumTrials=200, Seed=0, nargout=1):
    """Fit a cylinder to a cloud with RANSAC over 12-point samples refined by a least-squares axis/circle fit.

    Inliers lie within maxDistance of the surface (radial distance), optionally with the axis within maxAngularDistance degrees
    of referenceVector. Returns the model dictionary (Parameters = [x1 y1 z1 x2 y2 z2 r], Center, Orientation, Height, Radius), one-based
    inlier indices and outlier indices as further outputs.

    Example: pcfitcylinder([[1, 0, 0], [0, 1, 0], [-1, 0, 1], [0, -1, 2], [1, 0, 3], [0, 1, 4], [-1, 0, 5], [0, -1, 6]], 0.01, nargout=1)
    """
    flat, ok = xyz_points(ptCloud)
    keep = np.flatnonzero(ok)
    pts = flat[keep]
    tol = scalar(maxDistance, "maxDistance", 0, exclusive_min=True)
    trials = scalar(MaxNumTrials, "MaxNumTrials", 1, integer=True)
    ref = None
    if referenceVector is not None:
        ref = vector(referenceVector, 3, "referenceVector")
        if not ref.any():
            raise ValueError("referenceVector must be nonzero")
        ref = ref / np.linalg.norm(ref)
        angle = scalar(maxAngularDistance, "maxAngularDistance", 0, 90)
    if len(pts) < 6:
        raise ValueError("At least six valid points are required")
    rng = np.random.default_rng(int(Seed))
    best, best_in = None, np.zeros(len(pts), bool)
    sample_size = min(12, len(pts))
    for t in range(trials):
        idx = np.arange(len(pts)) if len(pts) <= sample_size else rng.choice(len(pts), sample_size, replace=False)
        fit = _cylinder_fit(pts[idx])
        if fit is None:
            continue
        axis, point, radius = fit
        if ref is not None and abs(axis @ ref) < np.cos(np.deg2rad(angle)):
            continue
        params = _cylinder_params(axis, point, radius, pts[idx])
        if np.linalg.norm(params[3:6] - params[:3]) == 0:
            continue
        inl = _cyl_residual(pts, params) <= tol
        if inl.sum() > best_in.sum():
            best, best_in = (axis, point, radius), inl
        if len(pts) <= sample_size or best_in.all():
            break
    if best is None or best_in.sum() < 6:
        raise ValueError("Could not fit a cylinder with enough inliers")
    fit = _cylinder_fit(pts[best_in])
    axis, point, radius = fit if fit is not None else best
    if ref is not None and abs(axis @ ref) < np.cos(np.deg2rad(angle)):
        axis, point, radius = best
    if ref is not None and axis @ ref < 0:
        axis = -axis
    params = _cylinder_params(axis, point, radius, pts[best_in])
    inl = _cyl_residual(pts, params) <= tol
    model = cylinderModel(params)
    inliers = (keep[inl] + 1).astype(float).reshape(-1, 1)
    outliers = np.setdiff1d(np.arange(len(flat)), keep[inl]).astype(float).reshape(-1, 1) + 1
    return outputs(nargout, model, inliers, outliers)


def cylinderModel(parameters):
    """Describe a cylinder from [x1 y1 z1 x2 y2 z2 r] (end-cap centers and radius) as a dictionary.

    Fields: Parameters, Center (mid axis), Height, Radius and Orientation (unit axis from the first to the second cap).

    Example: cylinderModel([0, 0, 0, 0, 0, 4, 1.5])
    """
    p = vector(parameters, 7, "parameters")
    axis = p[3:6] - p[:3]
    height = float(np.linalg.norm(axis))
    if height == 0 or p[6] <= 0:
        raise ValueError("The end caps must differ and the radius must be positive")
    return {"Parameters": p.reshape(1, 7), "Center": ((p[:3] + p[3:6]) / 2).reshape(1, 3), "Height": height,
            "Radius": float(p[6]), "Orientation": (axis / height).reshape(1, 3)}


def planeModel(parameters):
    """Describe a plane a*x + b*y + c*z + d = 0 from [a b c d] as a dictionary with the unit Normal.

    The normal is scaled to unit length together with d (Parameters keep the scaled values).

    Example: planeModel([0, 0, 2, -4])
    """
    p = vector(parameters, 4, "parameters")
    n = np.linalg.norm(p[:3])
    if n == 0:
        raise ValueError("The plane normal must be nonzero")
    return {"Parameters": (p / n).reshape(1, 4), "Normal": (p[:3] / n).reshape(1, 3)}


def sphereModel(parameters):
    """Describe a sphere from [x y z r] as a dictionary with Center, Radius and Parameters.

    Example: sphereModel([1, 2, 3, 0.5])
    """
    p = vector(parameters, 4, "parameters")
    if p[3] <= 0:
        raise ValueError("The radius must be positive")
    return {"Parameters": p.reshape(1, 4), "Center": p[:3].reshape(1, 3), "Radius": float(p[3])}


def cuboidModel(parameters):
    """Describe a cuboid from [xc yc zc xlen ylen zlen xrot yrot zrot] (angles in degrees) as a dictionary.

    Fields: Parameters, Center, Dimensions and Orientation (the three angles).

    Example: cuboidModel([0, 0, 0, 2, 3, 4, 0, 0, 30])
    """
    p = vector(parameters, 9, "parameters")
    if np.any(p[3:6] <= 0):
        raise ValueError("The cuboid dimensions must be positive")
    return {"Parameters": p.reshape(1, 9), "Center": p[:3].reshape(1, 3), "Dimensions": p[3:6].reshape(1, 3),
            "Orientation": p[6:9].reshape(1, 3)}


def pc2dem(ptCloud, gridResolution=(1, 1), *, CornerFillMethod="mean", SearchRadius=None, nargout=1):
    """Rasterize a cloud to an elevation grid evaluated at grid corners (x along columns, y along rows).

    gridResolution is a scalar or [dx dy]; each corner takes the mean, min or max z of points within SearchRadius (default
    sqrt(2)*dx); corners without points are NaN. Second and third outputs are the x and y limits.

    Example: pc2dem([[0, 0, 1], [1, 0, 2], [0, 1, 3], [1, 1, 4]], 1)
    """
    flat, ok = xyz_points(ptCloud)
    pts = flat[ok]
    if not len(pts):
        raise ValueError("The point cloud has no valid points")
    res = np.atleast_1d(real(gridResolution, "gridResolution")).ravel()
    if res.size == 1:
        res = np.repeat(res, 2)
    if res.size != 2 or np.any(res <= 0):
        raise ValueError("gridResolution must be a positive scalar or [dx dy]")
    mode = str(CornerFillMethod).lower()
    if mode not in ("mean", "min", "max"):
        raise ValueError("CornerFillMethod must be 'mean', 'min' or 'max'")
    radius = np.sqrt(2) * res[0] if SearchRadius is None else scalar(SearchRadius, "SearchRadius", 0, exclusive_min=True)
    xlim = (pts[:, 0].min(), pts[:, 0].max())
    ylim = (pts[:, 1].min(), pts[:, 1].max())
    xs = np.arange(xlim[0], xlim[1] + res[0] * 0.5 + 1e-9, res[0])
    ys = np.arange(ylim[0], ylim[1] + res[1] * 0.5 + 1e-9, res[1])
    gx, gy = np.meshgrid(xs, ys)
    tree = cKDTree(pts[:, :2])
    hits = tree.query_ball_point(np.column_stack((gx.ravel(), gy.ravel())), r=radius)
    reduce = {"mean": np.mean, "min": np.min, "max": np.max}[mode]
    out = np.array([reduce(pts[h, 2]) if h else np.nan for h in hits]).reshape(gx.shape)
    return outputs(nargout, out, np.array(xlim, float), np.array(ylim, float))


def transformScan(scan, relPose):
    """Rigidly transform 2-D scan points (N-by-2 [x y]) by a pose [dx dy theta] (theta in radians): rotate, then translate.

    Example: transformScan([[1, 0], [0, 1]], [1, 2, 1.5707963267948966])
    """
    a = np.atleast_2d(real(scan, "scan"))
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("scan must be an N-by-2 array of Cartesian points")
    p = vector(relPose, 3, "relPose")
    c, s = np.cos(p[2]), np.sin(p[2])
    return a @ np.array([[c, s], [-s, c]]) + p[:2]


def _cloud_shape(ptCloud):
    raw = ptCloud["Location"] if isinstance(ptCloud, dict) and "Location" in ptCloud else ptCloud
    a = np.asarray(raw)
    return a.shape[:2] if a.ndim == 3 else None


def pcdistance(targetPtCloud, referencePtCloud, method="pointToPoint", *, NumNeighbors=6, nargout=1):
    """Distance from every target point to a reference cloud: point-to-point (nearest neighbour) or pointToPlane.

    pointToPlane finds the nearest reference point, fits a plane to the NumNeighbors (>= 3, default 6) reference points nearest to the
    target, and measures the perpendicular distance. Invalid target points give NaN. Returns distances and one-based nearest-point
    indices; organized targets keep their M-by-N shape.

    Example: pcdistance([[0, 0, 0], [1, 1, 1]], [[0, 0, 1], [1, 1, 3], [0, 1, 1]], nargout=2)
    """
    t, t_ok = xyz_points(targetPtCloud, "targetPtCloud")
    r, r_ok = xyz_points(referencePtCloud, "referencePtCloud")
    kind = str(method).lower()
    if kind not in ("pointtopoint", "pointtoplane"):
        raise ValueError("method must be 'pointToPoint' or 'pointToPlane'")
    ref = r[r_ok]
    if not len(ref):
        raise ValueError("The reference cloud has no valid points")
    k = scalar(NumNeighbors, "NumNeighbors", 3, integer=True)
    tree = cKDTree(ref)
    ref_index = np.flatnonzero(r_ok)
    dist = np.full(len(t), np.nan)
    idx = np.full(len(t), np.nan)
    d0, i0 = tree.query(t[t_ok])
    dist[t_ok] = d0
    idx[t_ok] = ref_index[i0] + 1
    if kind == "pointtoplane":
        if len(ref) < k:
            raise ValueError("The reference cloud has fewer than NumNeighbors valid points")
        _, near = tree.query(t[t_ok], k=k)
        values = []
        for point, nb in zip(t[t_ok], near):
            pts = ref[nb]
            c = pts.mean(axis=0)
            normal = np.linalg.svd(pts - c)[2][-1]
            values.append(abs((point - c) @ normal))
        dist[t_ok] = values
    shape = _cloud_shape(targetPtCloud)
    if shape is not None:
        return outputs(nargout, dist.reshape(shape, order="F"), idx.reshape(shape, order="F"))
    return outputs(nargout, dist.reshape(-1, 1), idx.reshape(-1, 1))


def pcbin(ptCloud, numBins, spatialLimits=None, *, BinOutput=False, nargout=1):
    """Assign each point to a cell of a regular 3-D grid.

    numBins = [nx ny nz]; spatialLimits = [xmin xmax; ymin ymax; zmin zmax] (default: the cloud bounds), points outside are
    excluded. Bins include their lower edge, the last bin both edges. Returns, per point, the one-based column-major bin number
    (NaN when invalid/outside) and a P-by-6 matrix of bin bounds [xmin xmax ymin ymax zmin zmax]. The cell-array form (BinOutput=true)
    is not provided.

    Example: pcbin([[0, 0, 0], [1, 1, 1], [0.4, 0.6, 0.9]], [2, 2, 2], nargout=2)
    """
    if BinOutput:
        raise ValueError("The cell-array output form (BinOutput=true) is not supported")
    flat, ok = xyz_points(ptCloud)
    nb = real(numBins, "numBins").ravel()
    if nb.size != 3 or np.any(nb < 1) or np.any(nb != np.round(nb)):
        raise ValueError("numBins must be three positive integers")
    nb = nb.astype(int)
    if spatialLimits is None:
        if not ok.any():
            raise ValueError("The point cloud has no valid points")
        lim = np.column_stack((flat[ok].min(axis=0), flat[ok].max(axis=0)))
    else:
        lim = real(spatialLimits, "spatialLimits")
        if lim.shape != (3, 2) or np.any(lim[:, 1] < lim[:, 0]):
            raise ValueError("spatialLimits must be a 3-by-2 array of [min max] rows")
    width = np.where(lim[:, 1] > lim[:, 0], (lim[:, 1] - lim[:, 0]) / nb, 1.0)
    inside = ok & np.all((flat >= lim[:, 0]) & (flat <= lim[:, 1]), axis=1)
    cell = np.where(inside[:, None], np.minimum(np.floor((flat - lim[:, 0]) / width), nb - 1), 0).astype(int)
    number = np.where(inside, cell[:, 0] + nb[0] * (cell[:, 1] + nb[1] * cell[:, 2]) + 1, np.nan)
    lo = lim[:, 0] + cell * width
    bounds = np.column_stack((lo[:, 0], lo[:, 0] + width[0], lo[:, 1], lo[:, 1] + width[1], lo[:, 2], lo[:, 2] + width[2]))
    bounds[~inside] = np.nan
    shape = _cloud_shape(ptCloud)
    if shape is not None:
        return outputs(nargout, number.reshape(shape, order="F"), bounds.reshape(shape + (6,), order="F"))
    return outputs(nargout, number.reshape(-1, 1), bounds)


def pcmedian(ptCloud, *, Dimensions=(1, 2, 3), FilterSize=3, Radius=0.05):
    """Median-filter the coordinate channels of a cloud and return a pointCloud dictionary.

    Dimensions picks the axes (1 = x, 2 = y, 3 = z; ascending). Organized clouds use a FilterSize-by-FilterSize window (odd,
    at least 3) that shrinks at the borders; unorganized clouds use all points within Radius of each point. Invalid points stay NaN.

    Example: pcmedian([[0, 0, 0], [0.01, 0, 5], [0.02, 0, 1]], Radius=0.05)
    """
    from scipy import ndimage

    from .point_cloud import pointCloud

    raw = ptCloud["Location"] if isinstance(ptCloud, dict) and "Location" in ptCloud else ptCloud
    a = np.asarray(raw, dtype=float)
    dims = real(Dimensions, "Dimensions").ravel().astype(int)
    if dims.size == 0 or np.any(np.diff(dims) <= 0) or dims.min() < 1 or dims.max() > 3:
        raise ValueError("Dimensions must be ascending values from 1 to 3")
    if a.ndim == 3:
        size = scalar(FilterSize, "FilterSize", 3, integer=True)
        if size % 2 == 0 or size > min(a.shape[:2]):
            raise ValueError("FilterSize must be an odd integer between 3 and the smaller image dimension")
        out = a.copy()
        for d in dims - 1:
            out[..., d] = ndimage.generic_filter(a[..., d], np.nanmedian, size=size, mode="constant", cval=np.nan)
            out[..., d][~np.isfinite(a).all(axis=2)] = np.nan
        return pointCloud(out)
    flat, ok = xyz_points(a)
    rad = scalar(Radius, "Radius", 0, exclusive_min=True)
    out = flat.copy()
    good = flat[ok]
    tree = cKDTree(good)
    for row, hits in zip(np.flatnonzero(ok), tree.query_ball_point(good, r=rad)):
        for d in dims - 1:
            out[row, d] = np.median(good[hits, d])
    return pointCloud(out)
