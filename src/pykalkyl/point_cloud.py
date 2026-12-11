"""Organized point clouds, spatial queries, filtering, and geometric fitting."""

from math import ceil, log1p

import numpy as np

from .catalog import _integer
from .image_geometry import _cast_resampled, _real
from .image_intensity import _background
from .image_registration import _transform_matrix, _vector
from .vision_camera import _camera_matrix, _camera_size, _rows


def _locations(values):
    points = np.atleast_2d(np.asarray(values))
    if points.shape == (1, 0):
        points = points.reshape(0, 3)
    if points.dtype.kind not in "iuf" or points.ndim not in (2, 3) or points.shape[-1] != 3:
        raise ValueError("Point locations must be an M-by-3 or M-by-N-by-3 real array")
    return points.astype(np.float32 if points.dtype == np.float32 else np.float64, copy=False)


def _attributes(values, label, shape):
    if values is None:
        return None
    if label == "Color" and isinstance(values, str):
        values = _background(values)
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be real numeric data")
    if label == "Intensity" and len(shape) == 2 and array.shape == (shape[0], 1):
        array = array[:, 0]
    target = shape[:-1] if label == "Intensity" else shape
    if not array.size and 0 in target:
        array = array.reshape(target)
    if label == "Color":
        if array.shape in ((3,), (1, 3)):
            array = np.broadcast_to(array.ravel(), target)
        if array.dtype.kind in "iu" and array.dtype not in (np.uint8, np.uint16) and np.any(array > 1):
            if np.any((array < 0) | (array > 65535)):
                raise ValueError("Integer color values must fit uint16")
            array = array.astype(np.uint8 if array.max() <= 255 else np.uint16)
        if array.dtype not in (np.uint8, np.uint16):
            array = array.astype(np.float32 if array.dtype == np.float32 else float, copy=False)
            if not np.all((0 <= array) & (array <= 1)):
                raise ValueError("Floating color values must be in [0, 1]")
    if label == "Normal" and array.dtype not in (np.float32, np.float64):
        array = array.astype(float)
    if array.shape != target:
        raise ValueError(f"{label} size must match the point locations")
    return array.copy()


def pointCloud(locations, *, color=None, normal=None, intensity=None):
    """Store organized or unorganized XYZ points in a point-cloud dictionary.

    Location arrays have shape M-by-3 or M-by-N-by-3. RGB, normals and
    intensities are optional. Invalid coordinate rows are kept for later
    filtering. Bounds use only finite points.

    Example: cloud = pointCloud([[0, 0, 0], [1, 2, 3]], color=[1, 0, 0])
    """
    points = _locations(locations)
    flat = points.reshape(-1, 3, order="F")
    valid = flat[np.isfinite(flat).all(axis=1)]
    limits = np.column_stack((valid.min(axis=0), valid.max(axis=0))) if valid.size else np.full((3, 2), np.nan)
    metadata = {"Location": points.copy(), "Count": len(flat), "XLimits": limits[0], "YLimits": limits[1],
                "ZLimits": limits[2]}
    for key, value in zip(("Color", "Normal", "Intensity"), (color, normal, intensity)):
        metadata[key] = _attributes(value, key, points.shape)
    if metadata["Intensity"] is not None and points.ndim == 2:
        metadata["Intensity"] = metadata["Intensity"].reshape(-1, 1)
    return metadata


def _cloud_data(cloud):
    if not isinstance(cloud, dict) or "Location" not in cloud:
        raise ValueError("Supply a pointCloud dictionary")
    points = _locations(cloud["Location"])
    flat = points.reshape(-1, 3, order="F")
    return points, flat, np.isfinite(flat).all(axis=1)


def _column(values):
    return np.asarray(values).reshape(-1, 1)


def _indices(value, length):
    data = np.asarray(value)
    if data.dtype.kind == "b":
        if data.size != length:
            raise ValueError("The logical index mask must match the point count")
        return np.flatnonzero(data.ravel(order="F"))
    if (data.dtype.kind not in "iuf" or not np.isfinite(data).all() or np.any(data < 1)
            or np.any(data > length) or np.any(data != np.floor(data))):
        raise ValueError("Supply positive one-based point indices in range")
    return data.astype(np.intp).ravel(order="F") - 1


def _subset(cloud, indices, *, full=False):
    points, flat, _ = _cloud_data(cloud)
    active = np.zeros(len(flat), dtype=bool)
    active[indices] = True
    if full:
        location = np.where(active[:, None], flat, np.nan).reshape(points.shape, order="F")
    else:
        location = flat[indices]
    result = {}
    for key, width in (("Color", 3), ("Normal", 3), ("Intensity", 1)):
        values = cloud.get(key)
        if values is None:
            continue
        initial_shape = points.shape if width == 3 else points.shape[:-1]
        values = _attributes(values, key, points.shape).reshape(len(flat), width, order="F")
        if full:
            clear = np.nan if key == "Normal" else 0
            result[key.lower()] = np.where(active[:, None], values, clear).reshape(initial_shape, order="F")
        else:
            result[key.lower()] = values[indices]
    return pointCloud(location, **result)


def select(cloud, indices, columns=None, *, output_size="selected"):
    """Select point-cloud locations by logical mask or one-based indices.

    For organized clouds, separate row and column vectors select their
    Cartesian product. Use output_size='full' to retain organization
    and mark deselected locations with NaN.

    Example: select(pointCloud([[0, 0, 0], [1, 2, 3]]), [2])
    """
    points, flat, _ = _cloud_data(cloud)
    if not isinstance(output_size, str) or output_size.lower() not in ("selected", "full"):
        raise ValueError("Output size must be 'selected' or 'full'")
    if columns is None:
        indices = _indices(indices, len(flat))
    else:
        if points.ndim != 3:
            raise ValueError("Row and column selection requires an organized point cloud")
        row = _indices(indices, points.shape[0])
        column = _indices(columns, points.shape[1])
        indices = (row[:, None] + column[None, :] * points.shape[0]).ravel(order="F")
    return _subset(cloud, indices, full=output_size.lower() == "full")


def removeInvalidPoints(cloud, *, return_indices=False):
    """Return finite points as an unorganized cloud and optional source indices.

    Example: removeInvalidPoints(pointCloud([[1, 2, 3], [float('nan'), 0, 0]]), return_indices=True)
    """
    _, _, valid = _cloud_data(cloud)
    indices = np.flatnonzero(valid)
    result = _subset(cloud, indices)
    return (result, _column(indices + 1)) if return_indices else result


def _tree(cloud):
    from scipy.spatial import cKDTree

    _, flat, valid = _cloud_data(cloud)
    return cKDTree(flat[valid]), np.flatnonzero(valid)


def findNearestNeighbors(cloud, query_points, neighbors, *, sort=False):
    """Return one-based K-nearest indices and Euclidean distances.

    Each 3-D query row produces one output column. Exact KD-tree search
    omits nonfinite locations and caps K at the number of valid points.

    Example: findNearestNeighbors(pointCloud([[0, 0, 0], [2, 0, 0]]), [1.5, 0, 0], 1)
    """
    tree, source = _tree(cloud)
    query = _rows(query_points, 3, "Query points")
    count = min(_integer(neighbors, 1, "Neighbor count"), len(source))
    if not count:
        return np.empty((0, len(query)), dtype=np.intp), np.empty((0, len(query)))
    distances, indices = tree.query(query, k=list(range(1, count + 1)))
    indices = source[indices] + 1
    order = np.lexsort((indices, distances), axis=1) if sort else np.argsort(indices, axis=1)
    return tuple(np.take_along_axis(values, order, axis=1).T for values in (indices, distances))


def findNeighborsInRadius(cloud, query_points, radius, *, sort=False, return_counts=False):
    """Find one-based neighbors within a positive Euclidean search radius.

    A query row yields column vectors of indices and distances. Multiple
    queries yield tuples of these columns. Counts are optional.

    Example: findNeighborsInRadius(pointCloud([[0, 0, 0], [2, 0, 0]]), [0, 0, 0], 0.5)
    """
    tree, source = _tree(cloud)
    distance_limit = _real(radius, "Radius")
    if distance_limit <= 0:
        raise ValueError("Radius must be positive")
    queries = _rows(query_points, 3, "Query points")
    index_columns, distance_columns = [], []
    for query, nearby in zip(queries, tree.query_ball_point(queries, distance_limit, return_sorted=True)):
        indices = np.asarray(nearby, dtype=np.intp)
        distances = np.linalg.norm(tree.data[indices] - query, axis=1)
        order = np.argsort(distances, kind="stable") if sort else slice(None)
        index_columns.append(_column(source[indices[order]] + 1))
        distance_columns.append(_column(distances[order]))
    counts = _column([len(column) for column in index_columns])
    result = ((index_columns[0], distance_columns[0]) if len(queries) == 1
              else (tuple(index_columns), tuple(distance_columns)))
    return (*result, counts) if return_counts else result


def _range(value, width, label):
    data = np.asarray(value).squeeze()
    if data.dtype.kind not in "iuf" or data.shape != (width,) or np.isnan(data).any():
        raise ValueError(f"{label} must contain {width} numeric limits")
    ordered = data.astype(float).reshape(-1, 2)
    if np.any(ordered[:, 0] > ordered[:, 1]):
        raise ValueError(f"{label} bounds must be ordered")
    return ordered


def _inside(points, limits):
    return np.all((points >= limits[:, 0]) & (points <= limits[:, 1]), axis=1)


def findPointsInROI(cloud, roi):
    """Return one-based rows inside [xmin,xmax,ymin,ymax,zmin,zmax].

    Boundary points are included. Infinite interval bounds are supported.

    Example: findPointsInROI(pointCloud([[0, 0, 0], [2, 0, 0]]), [-1, 1, -1, 1, -1, 1])
    """
    bounds = _range(roi, 6, "Region of interest")
    _, flat, valid = _cloud_data(cloud)
    return _column(np.flatnonzero(valid & _inside(flat, bounds)) + 1)


def _grid_average(values, inverse, counts):
    columns = [np.bincount(inverse, column, minlength=len(counts)) / counts for column in values.T]
    return np.stack(columns, axis=1)


def _grid_subsample(cloud, step, averaging):
    points, flat, valid = _cloud_data(cloud)
    source = np.flatnonzero(valid)
    if not len(source):
        return _subset(cloud, source), source
    data = flat[source].astype(float)
    voxels = np.floor((data - data.min(axis=0)) / step)
    _, inverse, counts = np.unique(voxels, axis=0, return_inverse=True, return_counts=True)
    centroids = _grid_average(data, inverse, counts)
    error = np.sum((data - centroids[inverse]) ** 2, axis=1)
    order = np.lexsort((source, error, inverse))
    selected = source[order[np.r_[0, np.cumsum(counts)[:-1]]]]
    if not averaging:
        return _subset(cloud, selected), selected
    attributes = {}
    for key, width in (("Color", 3), ("Normal", 3), ("Intensity", 1)):
        if cloud.get(key) is not None:
            values = _attributes(cloud[key], key, points.shape).reshape(len(flat), width, order="F")[source]
            merged = _grid_average(values.astype(float), inverse, counts)
            attributes[key.lower()] = _cast_resampled(merged, values.dtype)
    return pointCloud(centroids.astype(flat.dtype), **attributes), selected


def pcdownsample(cloud, method, quantity, *, preserve_structure=False, return_indices=False, seed=None):
    """Downsample valid points by count fraction or voxel-grid filtering.

    'random' samples without replacement. 'gridAverage' uses voxel
    centroids and average attributes. 'gridNearest' selects a point
    nearest to each centroid. Optional indices apply to point selection.

    Example: pcdownsample(pointCloud([[0, 0, 0], [0.2, 0, 0]]), 'gridAverage', 1)
    """
    points, _, valid = _cloud_data(cloud)
    if not isinstance(method, str) or method.lower() not in ("random", "gridaverage", "gridnearest"):
        raise ValueError("Use 'random', 'gridAverage', or 'gridNearest'")
    name = method.lower()
    if preserve_structure and (points.ndim != 3 or name == "gridaverage"):
        raise ValueError("Preserving structure requires organized data and a point selection method")
    setting = _real(quantity, "Downsampling quantity")
    if setting <= 0 or name == "random" and setting > 1:
        raise ValueError("Use a positive voxel size or a random fraction in (0, 1]")
    if name == "random":
        indices = np.flatnonzero(valid)
        chosen = np.random.default_rng(seed).choice(indices, ceil(setting * len(indices)), replace=False)
        selected = np.sort(chosen)
        result = _subset(cloud, selected, full=preserve_structure)
    else:
        result, selected = _grid_subsample(cloud, setting, name == "gridaverage")
        if preserve_structure:
            result = _subset(cloud, selected, full=True)
    if return_indices:
        return result, _column(selected + 1 if name != "gridaverage" else np.empty(0, dtype=np.intp))
    return result


def pctransform(cloud, transform):
    """Apply a 3-D affine transform to locations and inverse-map normals.

    Transforms are premultiplying dictionaries from the geometric tools.
    Organization, RGB and intensity are preserved. Normals are normalized.

    Example: pctransform(pointCloud([[1, 2, 3]]), transltform3d([2, 0, 0]))
    """
    points, flat, valid = _cloud_data(cloud)
    matrix = _transform_matrix(transform)
    if matrix.shape != (4, 4):
        raise ValueError("Supply a 3-D affine transform")
    linear = matrix[:3, :3]
    moved = flat.copy()
    moved[valid] = flat[valid] @ linear.T + matrix[:3, 3]
    normals = cloud.get("Normal")
    if normals is not None:
        normals = _attributes(normals, "Normal", points.shape)
        rotated = normals @ np.linalg.inv(linear)
        sizes = np.linalg.norm(rotated, axis=-1, keepdims=True)
        normals = np.divide(rotated, sizes, out=rotated.copy(), where=sizes > 0).astype(normals.dtype)
    return pointCloud(moved.reshape(points.shape, order="F"), color=cloud.get("Color"),
                      normal=normals, intensity=cloud.get("Intensity"))


def _concatenated_cloud(first, second):
    a, b = (_cloud_data(cloud)[1] for cloud in (first, second))
    fields = {}
    for key, width in (("Color", 3), ("Normal", 3), ("Intensity", 1)):
        if first.get(key) is not None and second.get(key) is not None:
            values = [np.asarray(cloud[key]).reshape(-1, width, order="F") for cloud in (first, second)]
            if key == "Color" and values[0].dtype != values[1].dtype:
                values = [item.astype(float) / np.iinfo(item.dtype).max if item.dtype.kind == "u"
                          else item.astype(float) for item in values]
            fields[key.lower()] = np.concatenate(values)
    return pointCloud(np.concatenate((a, b)), **fields)


def pcmerge(first, second, grid_step, *, grid_filter="average"):
    """Merge two point clouds, voxel-filtering the intersection of their bounds.

    Use 'average' or 'nearest' voxel aggregation. Locations outside
    the overlap are kept. Attributes present in both clouds are carried.

    Example: pcmerge(pointCloud([[0, 0, 0]]), pointCloud([[0, 0, 0]]), 1)
    """
    step = _real(grid_step, "Grid step")
    if step <= 0 or not isinstance(grid_filter, str) or grid_filter.lower() not in ("average", "nearest"):
        raise ValueError("Use a positive grid step and 'average' or 'nearest' filtering")
    first, second = (removeInvalidPoints(cloud) for cloud in (first, second))
    if not first["Count"]:
        return second
    if not second["Count"]:
        return first
    joined = _concatenated_cloud(first, second)
    ranges = [np.array([cloud[key] for key in ("XLimits", "YLimits", "ZLimits")]) for cloud in (first, second)]
    bounds = np.column_stack((np.maximum(ranges[0][:, 0], ranges[1][:, 0]),
                              np.minimum(ranges[0][:, 1], ranges[1][:, 1])))
    overlap = _inside(joined["Location"], bounds)
    if not overlap.any():
        return joined
    filtered, _ = _grid_subsample(_subset(joined, np.flatnonzero(overlap)), step, grid_filter.lower() == "average")
    return _concatenated_cloud(_subset(joined, np.flatnonzero(~overlap)), filtered)


def pcnormals(cloud, neighbors=6):
    """Estimate unit normals by local least-squares plane fitting.

    Uses up to K nearest valid points, including the queried point.
    Normal signs are chosen by their strongest component. Degenerate
    or invalid neighborhoods yield NaN.

    Example: pcnormals(pointCloud([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), 3)
    """
    points, flat, valid = _cloud_data(cloud)
    tree, _ = _tree(cloud)
    count = min(_integer(neighbors, 3, "Neighborhood size"), tree.n)
    result = np.full(flat.shape, np.nan, dtype=flat.dtype)
    if count >= 3:
        _, neighbors_index = tree.query(tree.data, k=count)
        neighborhood = tree.data[neighbors_index]
        centered = neighborhood - neighborhood.mean(axis=1, keepdims=True)
        _, singular, right = np.linalg.svd(centered, full_matrices=False)
        normals = right[:, -1]
        signs = normals[np.arange(len(normals)), np.argmax(np.abs(normals), axis=1)]
        normals *= np.sign(signs[:, None])
        normals[singular[:, 1] <= singular[:, 0] * np.finfo(float).eps * count] = np.nan
        result[valid] = normals
    return result.reshape(points.shape, order="F")


def pcdenoise(cloud, *, neighbors=4, threshold=1.0, preserve_structure=False, return_indices=False):
    """Remove points with unusually large average nearest-neighbor distance.

    The cutoff is the population mean of per-point distances plus a
    specified multiple of their sample standard deviation. Optional
    indices identify retained and removed source points.

    Example: pcdenoise(pointCloud([[0, 0, 0], [1, 0, 0], [0, 1, 0], [20, 20, 20]]), neighbors=2)
    """
    locations, flat, _ = _cloud_data(cloud)
    if preserve_structure and locations.ndim != 3:
        raise ValueError("Preserving structure requires an organized cloud")
    tree, source = _tree(cloud)
    count = min(_integer(neighbors, 1, "Neighbor count"), max(0, tree.n - 1))
    multiplier = _real(threshold, "Threshold")
    if multiplier <= 0:
        raise ValueError("Threshold must be positive")
    retained = source
    if count:
        distances, _ = tree.query(tree.data, k=count + 1)
        averages = distances[:, 1:].mean(axis=1)
        retained = source[averages <= averages.mean() + multiplier * averages.std(ddof=1)]
    result = _subset(cloud, retained, full=preserve_structure)
    if return_indices:
        outliers = np.setdiff1d(np.arange(len(flat)), retained, assume_unique=True)
        return result, _column(retained + 1), _column(outliers + 1)
    return result


def pcsegdist(cloud, min_distance, *, cluster_points=(1, np.inf), return_count=False):
    """Label exact Euclidean connected components in an XYZ point cloud.

    Distances up to the threshold connect points. Invalid or size-filtered
    points have label zero. Positive labels follow first source occurrence.

    Example: pcsegdist(pointCloud([[0, 0, 0], [0.1, 0, 0], [2, 0, 0]]), 0.2, return_count=True)
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    points, flat, valid = _cloud_data(cloud)
    tree, _ = _tree(cloud)
    radius = _real(min_distance, "Minimum distance")
    if radius <= 0:
        raise ValueError("Minimum distance must be positive")
    minimum, maximum = (_range(cluster_points, 2, "Cluster size range")[0]
                        if np.ndim(cluster_points) else (cluster_points, np.inf))
    minimum = _integer(minimum, 1, "Minimum cluster size")
    if maximum != np.inf:
        maximum = _integer(maximum, minimum, "Maximum cluster size")
    pairs = tree.query_pairs(radius, output_type="ndarray")
    graph = csr_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(tree.n, tree.n))
    _, group = connected_components(graph, directed=False)
    counts = np.bincount(group)
    accepted = (counts >= minimum) & (counts <= maximum)
    mapping = np.where(accepted, np.cumsum(accepted), 0)
    labels = np.zeros(len(flat), dtype=np.intp)
    labels[valid] = mapping[group]
    result = labels.reshape(points.shape[:2] if points.ndim == 3 else (-1, 1), order="F")
    return (result, int(accepted.sum())) if return_count else result


def _plane_fit(points):
    center = points.mean(axis=0)
    _, singular, right = np.linalg.svd(points - center, full_matrices=False)
    if singular[1] <= singular[0] * np.finfo(float).eps * len(points):
        return None
    normal = right[-1]
    normal *= np.sign(normal[np.argmax(np.abs(normal))])
    return np.r_[normal, -normal @ center]


def _sphere_fit(points):
    center = points.mean(axis=0)
    shifted = points - center
    design = np.column_stack((2 * shifted, np.ones(len(points))))
    coefficients, _, rank, _ = np.linalg.lstsq(design, np.sum(shifted * shifted, axis=1), rcond=None)
    radius_square = np.sum(coefficients[:3] ** 2) + coefficients[-1]
    if rank < 4 or radius_square <= 0:
        return None
    return np.r_[coefficients[:3] + center, np.sqrt(radius_square)]


def _robust_model(cloud, distance, minimum, fit, residual, sample_indices, max_trials, confidence, seed):
    _, flat, valid = _cloud_data(cloud)
    keep = np.flatnonzero(valid)
    values = flat[keep].astype(float)
    cutoff = _real(distance, "Maximum distance")
    probability = _real(confidence, "Confidence") / 100
    trials = _integer(max_trials, 1, "Maximum trials")
    candidates = np.arange(len(keep)) if sample_indices is None or not np.size(sample_indices) else np.flatnonzero(
        np.isin(keep, _indices(sample_indices, len(flat))))
    if cutoff <= 0 or not 0 < probability < 1 or len(candidates) < minimum:
        raise ValueError("Positive distance, confidence in (0, 100), and enough valid sample points are required")
    random = np.random.default_rng(seed)
    best_model, best_cost, inliers = None, np.inf, None
    for trial in range(trials):
        if trial >= trials:
            break
        model = fit(values[random.choice(candidates, minimum, replace=False)])
        if model is None:
            continue
        errors = residual(values, model)
        accepted = errors <= cutoff
        cost = np.sum(np.minimum(errors, cutoff) ** 2)
        if accepted.sum() >= minimum and cost < best_cost:
            best_model, best_cost, inliers = model, cost, accepted
            chance = accepted[candidates].mean() ** minimum
            if chance >= 1:
                break
            if chance > 0:
                trials = min(trials, ceil(log1p(-probability) / log1p(-chance)))
    if best_model is None:
        raise ValueError("Could not fit a nondegenerate model with enough inliers")
    refined = fit(values[inliers])
    if refined is not None:
        error = residual(values, refined)
        if np.count_nonzero(error <= cutoff) >= minimum and np.sum(np.minimum(error, cutoff) ** 2) <= best_cost:
            best_model, inliers = refined, error <= cutoff
    retained = keep[inliers]
    rejected = np.setdiff1d(np.arange(len(flat)), retained, assume_unique=True)
    return best_model, _column(retained + 1), _column(rejected + 1), float(residual(values[inliers], best_model).mean())


def pcfitplane(cloud, max_distance, reference_vector=None, max_angular_distance=5, *, sample_indices=None,
               max_trials=1000, confidence=99, seed=0, return_details=False):
    """Fit a geometric plane robustly with a truncated squared-distance score.

    Optionally constrain the normal angle in degrees around a reference.
    Returns parameters [A,B,C,D], a unit normal and optional one-based
    inlier and outlier indices and mean absolute inlier distance.

    Example: pcfitplane(pointCloud([[0, 0, 1], [1, 0, 1], [0, 1, 1]]), 0.01)
    """
    reference = None if reference_vector is None else _vector(reference_vector, 3, "Reference normal")
    cosine = np.cos(np.deg2rad(_real(max_angular_distance, "Maximum angle")))
    if reference is not None:
        size = np.linalg.norm(reference)
        if size == 0 or not 0 <= max_angular_distance <= 90:
            raise ValueError("Use a nonzero reference and an angle in [0, 90] degrees")
        reference = reference / size

    def fit(points):
        plane = _plane_fit(points)
        if plane is not None and reference is not None:
            alignment = plane[:3] @ reference
            if abs(alignment) < cosine - 1e-12:
                return None
            if alignment < 0:
                plane = -plane
        return plane

    parameters, *details = _robust_model(cloud, max_distance, 3, fit,
                                         lambda values, plane: np.abs(values @ plane[:3] + plane[3]),
                                         sample_indices, max_trials, confidence, seed)
    model = {"Parameters": parameters, "Normal": parameters[:3].copy()}
    return (model, *details) if return_details else model


def pcfitsphere(cloud, max_distance, *, sample_indices=None, max_trials=1000, confidence=99,
                seed=0, return_details=False):
    """Fit a geometric sphere robustly using radial inlier distances.

    Returns a dictionary with center, radius and parameters. Optional
    outputs describe one-based inliers, outliers and mean inlier distance.

    Example: pcfitsphere(pointCloud([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]]), 0.01)
    """
    parameters, *details = _robust_model(cloud, max_distance, 4, _sphere_fit,
                                         lambda values, sphere: np.abs(np.linalg.norm(values - sphere[:3], axis=1) - sphere[3]),
                                         sample_indices, max_trials, confidence, seed)
    model = {"Parameters": parameters, "Center": parameters[:3].copy(), "Radius": float(parameters[3])}
    return (model, *details) if return_details else model


def pcfromdepth(depth_image, scale_factor, intrinsics, *, depth_range=(0, np.inf), color_image=None,
                image_points=None):
    """Back-project an undistorted depth map to an XYZ pinhole point cloud.

    Divide depth values by scale_factor, apply optional depth limits,
    and attach optional RGB colors. Giving integer one-based [x,y]
    image points returns an unorganized cloud of just those samples.

    Example: pcfromdepth([[1000, 1000]], 1000, cameraIntrinsics([100, 100], [1, 1], [1, 2]))
    """
    depth = np.atleast_2d(np.asarray(depth_image))
    matrix = _camera_matrix(intrinsics)
    if depth.dtype.kind not in "iuf" or depth.shape != _camera_size(intrinsics["ImageSize"]):
        raise ValueError("Depth image must match the camera image size")
    divisor = _real(scale_factor, "Depth scale")
    limits = _range(depth_range, 2, "Depth range")[0]
    if divisor <= 0 or limits[0] < 0:
        raise ValueError("Use a positive scale factor and nonnegative depth range")
    y, x = np.indices(depth.shape, dtype=float) + 1
    z = depth.astype(float) / divisor
    valid = np.isfinite(z) & (z > 0) & (z >= limits[0]) & (z <= limits[1])
    pixels = np.stack((x, y, np.ones_like(z)), axis=-1)
    rays = pixels @ np.linalg.inv(matrix).T
    points = rays * np.where(valid, z, np.nan)[..., None]
    cloud = pointCloud(points, color=color_image)
    if image_points is not None:
        samples = _rows(image_points, 2, "Image points")
        rows = _indices(samples[:, 1], depth.shape[0])
        columns = _indices(samples[:, 0], depth.shape[1])
        cloud = _subset(cloud, rows + columns * depth.shape[0])
    return cloud
