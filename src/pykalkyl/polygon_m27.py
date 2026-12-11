"""Planar polygonal regions, boundaries and affine transforms."""

import numpy as np
from scipy.spatial import cKDTree

from .alpha_geometry_m27 import _alpha_perimeter, _area, _number, _query
from .geometry_coordinates_m25 import _polygon_segments, _real, _two_outputs, inpolygon
from .geometry_simplex_m25 import _indices, _points
from .statistical_learning import _outputs


def _model(rings):
    return {"Type": "polyshape", "Boundaries": [ring.copy() for ring in rings]}


def _rings(value):
    if not isinstance(value, dict) or value.keys() != {"Type", "Boundaries"} or value["Type"] != "polyshape":
        raise TypeError("Polyshape value is required")
    if not isinstance(value["Boundaries"], (tuple, list)):
        raise TypeError("Boundaries must be a sequence of vertex arrays")
    rings = [_points(ring, 2, label="Polygon boundary") for ring in value["Boundaries"]]
    if any(len(ring) < 3 for ring in rings):
        raise ValueError("Each polygon boundary needs at least three separated vertices")
    return rings


def _parents(rings):
    sizes = np.asarray([abs(_area(ring)) for ring in rings])
    nesting = np.full(len(rings), -1, dtype=np.intp)
    for child, ring in enumerate(rings):
        candidates = np.flatnonzero(sizes > sizes[child])
        candidates = candidates[np.argsort(sizes[candidates])]
        for index in candidates:
            other = rings[index]
            if np.any(ring.min(axis=0) < other.min(axis=0)) or np.any(ring.max(axis=0) > other.max(axis=0)):
                continue
            inside, on = inpolygon(*ring.T, *other.T, nargout=2)
            if np.all(inside) and not np.all(on):
                nesting[child] = index
                break
    depth = np.zeros_like(nesting)
    for ring in np.argsort(-sizes):
        if nesting[ring] >= 0:
            depth[ring] = depth[nesting[ring]] + 1
    return nesting, depth


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _ring_points(points, keep_collinear):
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    points = points[np.any(points != np.roll(points, 1, axis=0), axis=1)]
    if len(points) < 3 or _area(points) == 0:
        raise ValueError("Each boundary must enclose a nonzero area")
    if keep_collinear:
        return points
    before, after = points - np.roll(points, 1, axis=0), np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    eps = 16 * np.finfo(float).eps
    straight = (abs(_cross(before, after)) <= eps * lengths) & (np.sum(before*after, axis=1) >= 0)
    return points[~straight]


def _poly_orient(rings, keep=True):
    values = [_ring_points(ring, keep) for ring in rings]
    _, depth = _parents(values)
    oriented = []
    for ring, parity in zip(values, depth % 2):
        oriented.append(ring if (_area(ring) > 0) != bool(parity)
                        else np.concatenate((ring[:1], ring[:0:-1])))
    return _model(oriented)


def _input_rings(args):
    if len(args) == 0:
        return []
    if len(args) == 1:
        p = _real(args[0], "Polygon vertices")
        if p.size == 0:
            return []
        if p.ndim != 2 or p.shape[1] != 2:
            raise ValueError("Supply a two-column vertex array")
        args = tuple(p.T)
    if len(args) != 2:
        raise TypeError("Supply a vertex matrix or paired coordinate vectors")
    x, y = args
    try:
        x = _real(x, "X coordinates")
        y = _real(y, "Y coordinates")
    except (TypeError, ValueError):
        if not isinstance(x, (tuple, list, np.ndarray)) or not isinstance(y, (tuple, list, np.ndarray)) or len(x) != len(y):
            raise ValueError("Supply matching coordinate vectors or corresponding collections of vectors") from None
        return [loop for pair in zip(x, y) for loop in _input_rings(pair)]
    if x.ndim == y.ndim == 2 and x.shape == y.shape and min(x.shape) > 1:
        return [loop for pair in zip(x, y) for loop in _input_rings(pair)]
    return [ring for ring, _ in _polygon_segments(x, y)]


def polyshape(*args, KeepCollinearPoints=False, Simplify=True, SolidBoundaryOrientation="auto"):
    """Create a planar polygon from simple boundaries, allowing nested holes.

    Supply two-column vertices or paired coordinates. Insert NaN separators
    between boundaries or pass separate equally sized rows of coordinates.
    Boundaries may be disjoint or nested. KeepCollinearPoints retains points
    along straight edges. The default orientation follows nesting parity.

    Example: polyshape([[0,0], [2,0], [2,1], [0,1]])
    """
    if KeepCollinearPoints not in (True, False) or Simplify not in (True, False):
        raise ValueError("KeepCollinearPoints and Simplify must be logical values")
    if SolidBoundaryOrientation not in ("auto", "ccw", "cw"):
        raise ValueError("SolidBoundaryOrientation must be auto, ccw, or cw")
    rings = _input_rings(args)
    if Simplify:
        rings = [ring for ring in rings if len(np.unique(ring, axis=0)) >= 3]
    if SolidBoundaryOrientation != "auto":
        _, depth = _parents(rings)
        solid_ccw = SolidBoundaryOrientation == "ccw"
        if any((_area(ring) > 0) != (solid_ccw ^ bool(d % 2)) for ring, d in zip(rings, depth)):
            raise ValueError("Explicit winding must agree with nesting and solid boundary orientation")
    return _poly_orient(rings, KeepCollinearPoints)


def _selection(rings, indices):
    if indices is None:
        return rings
    selected = _indices(indices, len(rings), "Boundary ID").ravel()
    return [rings[index] for index in selected]


def _xy(rings):
    if not rings:
        return np.empty((0, 2))
    pieces = [np.vstack((ring, [np.nan, np.nan])) for ring in rings]
    return np.concatenate(pieces)[:-1]


def _xy_contains(rings, x, y):
    return inpolygon(x, y, *_xy(rings).T, nargout=2)


def numboundaries(polyin):
    """Return the number of polygon boundaries, including holes.

    Example: numboundaries(polyshape([[0,0], [1,0], [0,1]]))
    """
    return len(_rings(polyin))


def numsides(polyin, I=None):
    """Count polygon boundary sides, or count the sides on selected 1-based boundaries.

    Example: numsides(polyshape([[0,0], [2,0], [2,1], [0,1]]), 1)
    """
    selected = _selection(_rings(polyin), I)
    return sum(map(len, selected)) if I is None else np.asarray([len(ring) for ring in selected]).reshape(np.shape(I))[()]


def ishole(polyin, I=None):
    """Test whether each boundary or selected 1-based boundary ID is a hole.

    Example: ishole(polyshape([[0,0], [3,0], [3,3], [0,3], [float('nan'),float('nan')], [1,1], [2,1], [1,2]]))
    """
    rings = _rings(polyin)
    _, depth = _parents(rings)
    result = depth % 2 == 1
    return result if I is None else result[_indices(I, len(rings), "Boundary ID")][()]


def isinterior(polyin, *args, nargout=1):
    """Test whether query points are inside a polygon or on any boundary.

    A second output identifies points exactly on a polygon boundary.

    Example: isinterior(polyshape([[0,0], [2,0], [0,2]]), [[1,0], [.5,.5], [2,2]], nargout=2)
    """
    query, original = _query(args, 2)
    inside, on = _xy_contains(_rings(polyin), *query.T)
    return _two_outputs(inside.reshape(original)[()], on.reshape(original)[()], nargout)


def boundingbox(polyin, I=None):
    """Return [xmin,xmax] and [ymin,ymax] for a polygon or selected boundary.

    Example: boundingbox(polyshape([[0,0], [2,0], [0,1]]))
    """
    selected = _selection(_rings(polyin), I)
    if not selected:
        return np.full(2, np.nan), np.full(2, np.nan)
    points = np.concatenate(selected)
    return tuple(np.stack((points.min(axis=0), points.max(axis=0)), axis=1))


def _center(ring):
    points = ring - ring[0]
    next_ = np.roll(points, -1, axis=0)
    multipliers = _cross(points, next_)
    return ring[0] + ((points + next_).T @ multipliers) / (3 * multipliers.sum())


def _moment(rings):
    if not rings:
        return np.full(2, np.nan)
    areas = np.asarray([_area(ring) for ring in rings])
    centers = np.stack([_center(ring) for ring in rings])
    return centers[0] + (areas @ (centers - centers[0])) / areas.sum()


def centroid(polyin, I=None):
    """Return x and y coordinates of the area centroid of a polygon or a boundary.

    Example: centroid(polyshape([[0,0], [2,0], [0,1]]))
    """
    rings = _rings(polyin)
    return tuple(_moment(rings) if I is None else _center(rings[_indices(I, len(rings), "Boundary ID").item()]))


def _length(ring):
    return float(np.linalg.norm(ring - np.roll(ring, -1, axis=0), axis=1).sum())


def perimeter(polyin, I=None):
    """Measure polygon boundaries or the boundary of a 2-D alpha shape.

    Supply a polygon boundary ID or alpha-shape region ID to measure only it.

    Example: perimeter(polyshape([[0,0], [2,0], [2,1], [0,1]]))
    """
    if isinstance(polyin, dict) and polyin.get("Type") == "alphaShape":
        return _alpha_perimeter(polyin, I)
    selected = _selection(_rings(polyin), I)
    lengths = [_length(ring) for ring in selected]
    return sum(lengths) if I is None else np.asarray(lengths).reshape(np.shape(I))[()]


def _region_groups(rings):
    parents, depth = _parents(rings)
    return [[ring, *np.flatnonzero(parents == ring)] for ring in np.flatnonzero(depth % 2 == 0)]


def regions(polyin):
    """Return each solid polygonal region with its direct hole boundaries.

    Example: regions(polyshape([[0,0], [1,0], [0,1], [float('nan'),float('nan')], [3,0], [4,0], [3,1]]))
    """
    rings = _rings(polyin)
    return [_model([rings[i] for i in group]) for group in _region_groups(rings)]


def rmboundary(polyin, I, *, Simplify=True):
    """Remove selected 1-based boundaries and reclassify the remaining rings.

    Example: rmboundary(polyshape([[0,0], [1,0], [0,1], [float('nan'),float('nan')], [3,0], [4,0], [3,1]]), 1)
    """
    if Simplify not in (True, False):
        raise ValueError("Simplify must be logical")
    rings = _rings(polyin)
    remove = set(_indices(I, len(rings), "Boundary ID").ravel())
    return _poly_orient([ring for i, ring in enumerate(rings) if i not in remove])


def rmholes(polyin):
    """Fill all holes in a polygon, retaining the exterior boundaries.

    Example: rmholes(polyshape([[0,0], [3,0], [3,3], [0,3], [float('nan'),float('nan')], [1,1], [2,1], [1,2]]))
    """
    rings = _rings(polyin)
    parents, _ = _parents(rings)
    return _model([ring for ring, parent in zip(rings, parents) if parent < 0])


def _pair(value, label, *, scalar=False):
    a = np.asarray(_real(value, label))
    if scalar and a.size == 1 and np.isfinite(a).all():
        return np.repeat(a.ravel(), 2)
    if a.size != 2 or a.ndim > 2 or not np.isfinite(a).all():
        raise ValueError(f"{label} must contain two finite coordinates")
    return a.reshape(2)


def _sorting(rings, groups, criterion, direction, point):
    if direction not in ("ascend", "descend"):
        raise ValueError("Direction must be 'ascend' or 'descend'")
    reference = _pair(point, "Reference point")
    if criterion == "area":
        key = lambda group: abs(sum(_area(rings[i]) for i in group))
    elif criterion == "perimeter":
        key = lambda group: sum(_length(rings[i]) for i in group)
    elif criterion == "numsides":
        key = lambda group: sum(len(rings[i]) for i in group)
    elif criterion == "centroid":
        key = lambda group: np.linalg.norm(_moment([rings[i] for i in group]) - reference)
    else:
        raise ValueError("Choose area, perimeter, numsides or centroid")
    ordered = sorted(groups, key=key, reverse=direction == "descend")
    return _model([rings[i] for group in ordered for i in group])


def sortboundaries(polyin, criterion, direction, *, ReferencePoint=(0, 0)):
    """Sort polygon boundaries by area, perimeter, sides, or distance from a point.

    Example: sortboundaries(polyshape([[0,0], [1,0], [0,1], [float('nan'),float('nan')], [3,0], [5,0], [3,1]]), 'area', 'descend')
    """
    rings = _rings(polyin)
    return _sorting(rings, [[i] for i in range(len(rings))], criterion, direction, ReferencePoint)


def sortregions(polyin, criterion, direction, *, ReferencePoint=(0, 0)):
    """Sort solid regions together with their holes by a selected geometric criterion.

    Example: sortregions(polyshape([[0,0], [1,0], [0,1], [float('nan'),float('nan')], [3,0], [5,0], [3,1]]), 'area', 'descend')
    """
    rings = _rings(polyin)
    return _sorting(rings, _region_groups(rings), criterion, direction, ReferencePoint)


def translate(polyin, v, y=None):
    """Translate polygon vertices by a vector or separate x and y offsets.

    Example: translate(polyshape([[0,0], [1,0], [0,1]]), [4,5])
    """
    offset = _pair(v if y is None else (v, y), "Translation")
    return _model([ring + offset for ring in _rings(polyin)])


def rotate(polyin, theta, refpoint=(0, 0)):
    """Rotate a polygon counterclockwise in degrees about an optional reference point.

    Example: rotate(polyshape([[0,0], [1,0], [0,1]]), 90)
    """
    angle = np.deg2rad(_number(theta, "angle") % 360)
    pivot = _pair(refpoint, "Reference point")
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c, s], [-s, c]])
    return _model([(ring - pivot) @ matrix + pivot for ring in _rings(polyin)])


def scale(polyin, s, refpoint=(0, 0)):
    """Scale a polygon by one factor or separate x and y factors about a reference point.

    Example: scale(polyshape([[0,0], [1,0], [0,1]]), [2,3])
    """
    factor = _pair(s, "Scale", scalar=True)
    if np.any(factor == 0):
        raise ValueError("Scale factors must be nonzero")
    pivot = _pair(refpoint, "Reference point")
    reverse = np.signbit(factor[0]) != np.signbit(factor[1])
    return _model([((ring[::-1] if reverse else ring) - pivot) * factor + pivot
                   for ring in _rings(polyin)])


def nearestvertex(polyin, *args, nargout=3):
    """Return nearest vertex and boundary IDs, and its row in the concatenated vertices.

    Vertex row IDs include separator rows between polygon boundaries.

    Example: nearestvertex(polyshape([[0,0], [2,0], [0,1]]), [[1.9,.1], [.1,.9]])
    """
    rings = _rings(polyin)
    query, shape = _query(args, 2)
    if not rings:
        missing = np.full(shape, np.nan)
        return _outputs(nargout, missing, missing.copy(), missing.copy())
    if not np.isfinite(query).all():
        raise ValueError("Query points must be finite")
    points = np.concatenate(rings)
    local = np.concatenate([np.arange(1, len(ring) + 1) for ring in rings])
    boundary = np.repeat(np.arange(1, len(rings) + 1), list(map(len, rings)))
    _, index = cKDTree(points).query(query)
    return _outputs(nargout, local[index].reshape(shape)[()], boundary[index].reshape(shape)[()],
                    (index + boundary[index]).reshape(shape)[()])
