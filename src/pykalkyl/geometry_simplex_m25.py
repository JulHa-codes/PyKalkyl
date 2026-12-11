"""Convex hulls and numerical simplex search for core geometry."""

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree

from .geometry_coordinates_m25 import _real, _two_outputs


def _points(value, dim=None, *, label="Points"):
    matrix = np.atleast_2d(_real(value, label)).astype(float, copy=False)
    if matrix.shape == (1, 0) and dim is not None:
        matrix = matrix.reshape(0, dim)
    if (matrix.ndim != 2 or not matrix.shape[1] or (dim is not None and matrix.shape[1] != dim)
            or not np.isfinite(matrix).all()):
        raise ValueError(f"{label} must be a finite points-by-dimensions matrix")
    return matrix


def _point_arguments(args, *, dimensions, expect=None, label="Points"):
    if len(args) == 1:
        points = _points(args[0], expect, label=label)
    elif len(args) in dimensions and (expect is None or len(args) == expect):
        vectors = [_real(value, label) for value in args]
        if any(v.ndim > 2 or (v.ndim == 2 and 1 not in v.shape) for v in vectors):
            raise ValueError(f"{label} must be a matrix or coordinate vectors")
        points = _points(np.column_stack([v.ravel() for v in vectors]), expect, label=label)
    else:
        raise TypeError(f"Supply {label.lower()} as a point matrix or separate coordinate vectors")
    if points.shape[1] not in dimensions:
        raise ValueError(f"Unsupported number of coordinates in {label.lower()}")
    return points


def _indices(values, upper, label):
    array = np.asarray(values)
    if (array.dtype.kind not in "iuf" or not np.isfinite(array).all()
            or np.any((array < 1) | (array > upper)) or np.any(array != np.floor(array))):
        raise ValueError(f"{label} must be 1-based integer indices within range")
    return array.astype(np.intp) - 1


def _connectivity(values, vertices, widths):
    array = np.atleast_2d(values)
    if array.shape == (1, 0) and len(widths) == 1:
        array = array.reshape(0, next(iter(widths)))
    if array.ndim != 2 or array.shape[1] not in widths:
        raise ValueError("ConnectivityList must contain one row per simplex")
    indices = _indices(array, vertices, "Vertex IDs")
    if np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0):
        raise ValueError("An element cannot repeat the same vertex")
    return indices


def _qhull_options(opts):
    if opts is None:
        return None
    if isinstance(opts, str):
        return opts
    if isinstance(opts, (tuple, list, np.ndarray)) and all(isinstance(option, str) for option in opts):
        return " ".join(opts) if len(opts) else None
    raise ValueError("Qhull options must be a string or a sequence of strings")


def _convex_hull(points, opts=None):
    if points.shape[1] < 2 or len(points) <= points.shape[1]:
        raise ValueError("A convex hull requires at least dimension plus one spanning points")
    try:
        return ConvexHull(points, qhull_options=_qhull_options(opts))
    except QhullError:
        raise ValueError("The points must affinely span the requested hull dimension") from None


def convhull(*coordinates, nargout=1):
    """Find closed 2-D convex hull vertices or outward 3-D hull triangles, with 1-based IDs.

    Accepts a point matrix or coordinate vectors. Request nargout=2 for area or volume.

    Example: convhull([0, 3, 0, 0.5], [0, 0, 2, 0.5], nargout=2)
    """
    points = _point_arguments(coordinates, dimensions={2, 3})
    hull = _convex_hull(points)
    if points.shape[1] == 2:
        vertices = np.append(hull.vertices, hull.vertices[0]) + 1
    else:
        vertices = hull.simplices.copy()
        triangles = points[vertices]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        reverse = np.sum(cross * hull.equations[:, :3], axis=1) < 0
        vertices[reverse] = vertices[reverse][:, [0, 2, 1]]
        vertices += 1
    return _two_outputs(vertices, hull.volume, nargout)


def convhulln(p, opts=None, *, nargout=1):
    """Return simplicial facets of a convex hull in two or more dimensions.

    Optional Qhull switches are accepted. Request nargout=2 for the enclosed measure.

    Example: convhulln([[0, 0], [3, 0], [0, 2]], nargout=2)
    """
    hull = _convex_hull(_points(p), opts)
    return _two_outputs(hull.simplices + 1, hull.volume, nargout)


def _delaunay(points, opts=None):
    dim = points.shape[1]
    if dim < 2 or len(points) <= dim:
        raise ValueError("Delaunay triangulation requires at least dimension plus one spanning points")
    try:
        cells = Delaunay(points, qhull_options=_qhull_options(opts)).simplices.astype(np.intp, copy=True)
    except QhullError:
        raise ValueError("The data points must affinely span the requested triangulation dimension") from None
    if np.any((cells < 0) | (cells >= len(points))):
        raise ValueError("Qhull returned a simplex referring to a point at infinity")
    simplex = points[cells]
    signs = np.linalg.slogdet(simplex[:, 1:] - simplex[:, :1])[0]
    # Remove flat cells that can arise from degenerate input with certain Qhull switches.
    cells = cells[signs != 0]
    backwards = signs[signs != 0] < 0
    cells[backwards, :2] = cells[backwards, :2][:, ::-1]
    return cells


def _unique_points(points):
    _, first = np.unique(points, axis=0, return_index=True)
    first.sort()
    return points[first], first


def delaunay(*coordinates):
    """Form a 2-D or 3-D Delaunay triangulation with 1-based triangle or tetrahedron rows.

    Example: delaunay([0, 1, 1, 0], [0, 0, 1, 1])
    """
    points, first = _unique_points(_point_arguments(coordinates, dimensions={2, 3}))
    return first[_delaunay(points)] + 1


def delaunayn(x, opts=None):
    """Form an N-D Delaunay triangulation with 1-based simplex rows and optional Qhull options.

    Example: delaunayn([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    """
    points, first = _unique_points(_points(x))
    return first[_delaunay(points, opts)] + 1


def _simplex_coordinates(simplex, points):
    origin = simplex[..., 0, :]
    basis = (simplex[..., 1:, :] - origin[..., None, :]).swapaxes(-2, -1)
    delta = points - origin
    if basis.shape[-2] == basis.shape[-1]:
        weights = np.linalg.solve(basis, delta[..., None])[..., 0]
    else:
        # Reduced QR gives stable coordinates in a triangle embedded in 3-D.
        q, r = np.linalg.qr(basis)
        projected = np.matmul(q.swapaxes(-2, -1), delta[..., None])
        weights = np.linalg.solve(r, projected)[..., 0]
    return np.concatenate([1 - weights.sum(axis=-1, keepdims=True), weights], axis=-1)


def _locate(points, cells, queries):
    ids = np.full(len(queries), np.nan)
    weights = np.full((len(queries), cells.shape[1]), np.nan)
    if not len(cells) or not len(queries):
        return ids, weights
    simplex = points[cells]
    valid = np.linalg.matrix_rank(simplex[:, 1:] - simplex[:, :1]) == cells.shape[1] - 1
    elements = np.flatnonzero(valid)
    if not len(elements):
        return ids, weights
    simplex = simplex[valid]
    lo, hi = simplex.min(axis=1), simplex.max(axis=1)
    eps = 64 * np.finfo(float).eps
    pad = eps * np.maximum(np.maximum(np.abs(lo), np.abs(hi)), np.max(hi - lo, axis=1, keepdims=True))
    left, right = lo - pad, hi + pad
    embedded = simplex.shape[1] - 1 < simplex.shape[-1]
    # Batch the bounding-box filter without building a full element-by-query grid.
    candidate_limit = min(262_144, 4_194_304 // (simplex.shape[1] * simplex.shape[2]))
    batch = max(1, candidate_limit // len(elements))
    for start in range(0, len(queries), batch):
        sample = queries[start:start + batch]
        bounds = np.ones((len(elements), len(sample)), dtype=bool)
        for d in range(sample.shape[1]):
            bounds &= (sample[:, d] >= left[:, d, None]) & (sample[:, d] <= right[:, d, None])
        candidates, queries_in_bounds = np.nonzero(bounds)
        if not len(candidates):
            continue
        vertices = simplex[candidates]
        located = sample[queries_in_bounds]
        coordinates = _simplex_coordinates(vertices, located)
        inside = np.all((coordinates >= -eps) & (coordinates <= 1 + eps), axis=1)
        if embedded:
            shifts = vertices - vertices[:, :1]
            reconstruction = np.einsum("ni,nid->nd", coordinates, shifts)
            error = np.max(np.abs(reconstruction - (located - vertices[:, 0])), axis=1)
            inside &= error <= np.max(pad[candidates], axis=1)
        valid_elements = elements[candidates[inside]] + 1
        matched_queries = queries_in_bounds[inside]
        best_ids = np.zeros(len(sample), dtype=np.intp)
        np.maximum.at(best_ids, matched_queries, valid_elements)
        winners = best_ids[matched_queries] == valid_elements
        matches = start + matched_queries[winners]
        ids[matches] = valid_elements[winners]
        weights[matches] = coordinates[inside][winners]
    return ids, weights


def tsearchn(x, tri, xi, *, nargout=1):
    """Find the enclosing simplex of each query and optionally its barycentric coordinates.

    The largest 1-based simplex index wins on shared boundaries. Outside queries return NaN.

    Example: tsearchn([[0, 0], [1, 0], [0, 1]], [[1, 2, 3]], [[0.2, 0.3], [2, 2]], nargout=2)
    """
    points = _points(x)
    cells = _connectivity(tri, len(points), {points.shape[1] + 1})
    queries = _points(xi, points.shape[1], label="Query points")
    return _two_outputs(*_locate(points, cells, queries), nargout)


def _nearest(points, queries):
    if not len(points):
        raise ValueError("Nearest-point search requires at least one sample point")
    distance, index = cKDTree(points).query(queries)
    return index + 1, distance


def dsearchn(p, *query, nargout=1):
    """Find nearest points and optional distances, with optional triangulation and outside index.

    Use dsearchn(P,PQ), dsearchn(P,T,PQ), or dsearchn(P,T,PQ,outind).

    Example: dsearchn([[0, 0], [1, 0], [0, 1]], [[0.1, 0.2]], nargout=2)
    """
    if len(query) not in {1, 2, 3}:
        raise TypeError("Supply query points, optionally with a triangulation and outside index value")
    points = _points(p)
    queries = _points(query[min(1, len(query) - 1)], points.shape[1], label="Query points")
    if len(query) >= 2:
        cells = _connectivity(query[0], len(points), {points.shape[1] + 1})
    ids, distance = _nearest(points, queries)
    if len(query) == 3:
        exterior_id = _real(query[2], "Outside index")
        if exterior_id.ndim != 0:
            raise ValueError("Outside index must be a real scalar")
        containing, _ = _locate(points, cells, queries)
        ids = np.where(np.isnan(containing), exterior_id, ids)
    return _two_outputs(ids, distance, nargout)
