"""Boolean operations on planar polygon boundaries."""

from collections import defaultdict
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from .alpha_geometry_m27 import _area, _trace
from .polygon_m27 import _cross, _model, _poly_orient, _rings, _xy, _xy_contains
from .statistical_learning import _outputs


_EPS = 128 * np.finfo(float).eps
_BUCKET_OFFSETS = tuple(product((-1, 0, 1), repeat=2))


def _edges(rings):
    if not rings:
        return np.empty((0, 2)), np.empty((0, 2))
    first = np.concatenate(rings)
    last = np.concatenate([np.roll(ring, -1, axis=0) for ring in rings])
    return first, last


def _split_points(a, b):
    first, last = a
    start, end = b
    split = [[0.0, 1.0] for _ in first]
    other = [[0.0, 1.0] for _ in start]
    bb_min, bb_max = np.minimum(start, end) - _EPS, np.maximum(start, end) + _EPS
    delta_b = end - start
    lengths_b = np.linalg.norm(delta_b, axis=1)
    for i, (p, q) in enumerate(zip(first, last)):
        direction = q - p
        length = np.linalg.norm(direction)
        if length <= _EPS:
            continue
        minimum, maximum = np.minimum(p, q), np.maximum(p, q)
        candidates = np.flatnonzero(np.all((bb_min <= maximum) & (bb_max >= minimum), axis=1)
                                    & (lengths_b > _EPS))
        for j in candidates:
            delta = start[j] - p
            s = delta_b[j]
            norm = lengths_b[j]
            denominator = _cross(direction, s)
            if abs(denominator) > _EPS * length * norm:
                t = _cross(delta, s) / denominator
                u = _cross(delta, direction) / denominator
                if -_EPS <= t * length <= length + _EPS and -_EPS <= u * norm <= norm + _EPS:
                    split[i].append(min(1.0, max(0.0, t)))
                    other[j].append(min(1.0, max(0.0, u)))
            elif abs(_cross(delta, direction)) <= _EPS * length:
                # Collinear portions split at both segments' interior endpoints.
                projections = np.array([delta, end[j] - p]) @ direction / length**2
                values = np.array([p - start[j], q - start[j]]) @ s / norm**2
                split[i].extend(float(v) for v in projections if 0 < v < 1)
                other[j].extend(float(v) for v in values if 0 < v < 1)
    return split, other


def _fragments(edges, split):
    first, last = edges
    pairs = []
    for p, q, breaks in zip(first, last, split):
        direction = q - p
        length = np.linalg.norm(direction)
        if length <= _EPS:
            continue
        breaks.sort()
        previous = breaks[0]
        for value in breaks[1:]:
            if (value - previous) * length > _EPS:
                pairs.append((p + previous * direction, p + value * direction))
                previous = value
    return np.asarray(pairs).reshape(-1, 2, 2)


def _on_left(points, direction, edges):
    a, b = edges
    segments = b - a
    lengths = np.linalg.norm(segments, axis=1)
    result = np.zeros(len(points), dtype=bool)
    for i, (point, vector) in enumerate(zip(points, direction)):
        shift = point - a
        projs = np.sum(shift * segments, axis=1)
        on = (abs(_cross(shift, segments)) <= 2*_EPS * lengths) & (lengths > _EPS)
        on &= (projs >= -_EPS * lengths) & (projs <= lengths**2 + _EPS * lengths)
        hits = np.flatnonzero(on)
        if len(hits):
            result[i] = segments[hits[0]] @ vector > 0
        else:
            # The membership test can use a different tolerance near an endpoint.
            edge = np.argmin(abs(_cross(shift, segments)) / np.maximum(lengths, _EPS))
            result[i] = segments[edge] @ vector > 0
    return result


def _select(fragments, other, edges, first, operation):
    if not len(fragments):
        return fragments
    midpoints = fragments.mean(axis=1)
    inner, on = _xy_contains(other, *midpoints.T)
    left, right = inner.copy(), inner.copy()
    if np.any(on):
        left[on] = _on_left(midpoints[on], (fragments[:, 1] - fragments[:, 0])[on], edges)
        right[on] = ~left[on]
    if operation == "intersection":
        return fragments[left]
    # Interior is to the left of each fragment in its source polygon.
    return fragments[~left] if first else fragments[right, ::-1]


def _vertices(edges):
    points, bins, pairs = [], defaultdict(list), set()

    def index(point):
        bucket = tuple(np.floor(point / _EPS).astype(np.int64))
        for dy, dx in _BUCKET_OFFSETS:
            for idx in bins[bucket[0] + dy, bucket[1] + dx]:
                if np.max(np.abs(point - points[idx])) <= _EPS:
                    return idx
        i = len(points)
        points.append(point)
        bins[bucket].append(i)
        return i

    for start, end in edges:
        left, right = index(start), index(end)
        if left != right:
            if (right, left) in pairs:
                pairs.remove((right, left))
            else:
                pairs.add((left, right))
    return np.asarray(points).reshape(-1, 2), pairs


def _boolean(first, second, op):
    a, b = _rings(first), _rings(second)
    if not a or not b:
        return first if op == "difference" else _model([])
    vertices = np.concatenate((*a, *b))
    shift = vertices.min(axis=0)
    scale = np.max(vertices.max(axis=0) - shift)
    if scale == 0 or not np.isfinite(scale):
        raise ValueError("Polygon extents must be finite and nonzero")
    left, right = ([(ring - shift) / scale for ring in rings] for rings in (a, b))
    left_edges, right_edges = _edges(left), _edges(right)
    left_ids, right_ids = _split_points(left_edges, right_edges)
    chosen_a = _select(_fragments(left_edges, left_ids), right, right_edges, True, op)
    chosen_b = _select(_fragments(right_edges, right_ids), left, left_edges, False, op)
    points, edges = _vertices(np.concatenate((chosen_a, chosen_b)))
    result = [points[loop] for loop in _trace(edges, points)]
    return _poly_orient([p * scale + shift for p in result if abs(_area(p)) > _EPS**2], keep=False)


def subtract(poly1, poly2, *, nargout=1):
    """Subtract a scalar planar polygon from another and optionally map its vertices.

    Simple disjoint or nested boundaries may be concave. Source IDs 1 and 2
    identify matching vertices, zero identifies a new intersection.

    Example: subtract(polyshape([[0,0], [3,0], [3,3], [0,3]]), polyshape([[1,1], [2,1], [2,2], [1,2]]))
    """
    result = _boolean(poly1, poly2, "difference")
    if nargout == 1:
        return result
    points = _xy(_rings(result))
    valid = np.isfinite(points).all(axis=1)
    source = np.where(valid, 0.0, np.nan)
    index = source.copy()
    for shape_id, poly in enumerate((poly1, poly2), start=1):
        original = _xy(_rings(poly))
        usable = np.flatnonzero(np.isfinite(original).all(axis=1))
        candidates = np.flatnonzero(valid & (source == 0))
        if len(candidates) and len(usable):
            size = np.ptp(original[usable], axis=0).max()
            distances, ids = cKDTree(original[usable]).query(points[candidates])
            matched = distances <= _EPS * size
            source[candidates[matched]] = shape_id
            index[candidates[matched]] = usable[ids[matched]] + 1
    return _outputs(nargout, result, source, index)


def _intersects(a, b):
    return bool(_rings(_boolean(a, b, "intersection")))


def overlaps(poly1, poly2=None):
    """Test for positive-area overlap between polygons or all pairs in a polygon vector.

    Example: overlaps(polyshape([[0,0], [2,0], [2,2], [0,2]]), polyshape([[1,1], [3,1], [1,3]]))
    """
    array = np.asarray(poly1, dtype=object)
    if poly2 is None:
        polygons = array.ravel()
        result = np.zeros((len(polygons), len(polygons)), dtype=bool)
        for i, a in enumerate(polygons):
            for j, b in enumerate(polygons[:i+1]):
                result[i, j] = result[j, i] = _intersects(a, b)
        return result
    left, right = np.broadcast_arrays(array, np.asarray(poly2, dtype=object))
    result = np.fromiter((_intersects(a, b) for a, b in zip(left.flat, right.flat)), dtype=bool, count=left.size)
    return result.reshape(left.shape)[()]
