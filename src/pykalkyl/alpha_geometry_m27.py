"""Delaunay alpha shapes, alpha thresholds and point-set boundaries."""

from collections import defaultdict
from math import factorial

import numpy as np

from .geometry_coordinates_m25 import _real, _two_outputs
from .geometry_mesh_m25 import _facet_incidence
from .geometry_simplex_m25 import _delaunay, _indices, _locate, _point_arguments, _points, _unique_points
from .graph_traversal_m26 import _Components


def _number(value, label, *, inf=False):
    raw = np.asarray(value)
    if raw.ndim or raw.dtype.kind not in "iuf" or np.isnan(raw) or (not inf and not np.isfinite(raw)):
        raise ValueError(f"Supply a real scalar {label}")
    return float(raw)


def _nonnegative(value, label):
    value = _number(value, label, inf=True)
    if value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return value


def _coordinates(args, option):
    # (P,a), (x,y,a), (x,y,z,a) use a trailing scalar radius or shrink factor.
    split = False
    if len(args) in (2, 3, 4) and np.ndim(args[-1]) == 0:
        first = np.asarray(args[0])
        split = len(args) >= 3 or (first.ndim == 2 and first.shape[1] in (2, 3))
    if split:
        if option is not None:
            raise TypeError("Specify the scalar option once")
        option, args = args[-1], args[:-1]
    points = _point_arguments(args, dimensions={2, 3}) if args else np.empty((0, 2))
    unique, first = _unique_points(points)
    return unique, first, option


def _base_cells(points):
    dim = points.shape[1]
    if len(points) <= dim or np.linalg.matrix_rank(points - points[0]) < dim:
        return np.empty((0, dim + 1), dtype=np.intp), np.empty(0)
    cells = _delaunay(points)
    tetra = points[cells]
    vectors = tetra[:, 1:] - tetra[:, :1]
    scale = np.max(np.abs(vectors), axis=(1, 2))
    normal = vectors / scale[:, None, None]
    centers = np.linalg.solve(normal, (.5 * np.sum(normal**2, axis=2))[..., None])[:, :, 0]
    radius = np.linalg.norm(centers, axis=1) * scale
    return cells, radius


def _measure(points, cells):
    vertices = points[cells]
    return abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])) / factorial(points.shape[1])


def _facet_groups(cells):
    facets, groups, counts = _facet_incidence(cells)
    width = cells.shape[1]
    neighbors = np.full((len(cells), width), -1, dtype=np.intp)
    matching = np.flatnonzero(counts[groups] == 2)
    paired = matching[np.argsort(groups[matching], kind="stable")].reshape(-1, 2)
    neighbors.ravel()[paired.ravel()] = paired[:, ::-1].ravel() // width
    return facets, groups, counts, neighbors


def _groups(neighbors, keep):
    indices = np.flatnonzero(keep)
    components = _Components(len(keep))
    for a in indices:
        for b in neighbors[a]:
            if b > a and keep[b]:
                components.join(a, b)
    result = defaultdict(list)
    for cell in indices:
        result[components.find(cell)].append(cell)
    return [np.asarray(group, dtype=np.intp) for group in result.values()]


def _selected(radius, alpha):
    return (radius <= alpha) | np.isclose(radius, alpha, rtol=16*np.finfo(float).eps, atol=0)


def _critical(points, cells, radii, one_region):
    if not len(cells):
        return np.inf
    smallest = np.full(len(points), np.inf)
    np.minimum.at(smallest, cells.ravel(), np.repeat(radii, cells.shape[1]))
    all_points = smallest.max()
    if not one_region or not np.isfinite(all_points):
        return all_points
    _, _, _, neighbors = _facet_groups(cells)
    ordered = np.argsort(radii, kind="stable")
    connectivity = _Components(len(cells))
    active = np.zeros(len(cells), dtype=bool)
    components = 0
    next_cell = 0
    while next_cell < len(cells):
        radius = radii[ordered[next_cell]]
        limit = radius * (1 + 16 * np.finfo(float).eps)
        while next_cell < len(cells) and radii[ordered[next_cell]] <= limit:
            i = ordered[next_cell]
            active[i] = True
            components += 1
            for j in neighbors[i]:
                if j >= 0 and active[j] and connectivity.join(i, j):
                    components -= 1
            next_cell += 1
        if limit >= all_points and components == 1:
            return float(radius)
    return float(radii.max())


def alphaShape(*args, alpha=None, HoleThreshold=0, RegionThreshold=0):
    """Construct a 2-D or 3-D alpha shape from point rows or coordinate vectors.

    Uses the smallest alpha radius enclosing all points by default. Positive
    hole and region thresholds fill small enclosed voids and omit small regions.

    Example: alphaShape([[0,0], [1,0], [0,1], [1,1]], 1)
    """
    points, _, specified = _coordinates(args, alpha)
    if specified is None:
        cells, radius = _base_cells(points)
        specified = _critical(points, cells, radius, False)
    return {"Type": "alphaShape", "Dimension": points.shape[1], "Points": points,
            "Alpha": _nonnegative(specified, "alpha radius"),
            "HoleThreshold": _nonnegative(HoleThreshold, "hole threshold"),
            "RegionThreshold": _nonnegative(RegionThreshold, "region threshold")}


def _shape(value):
    fields = {"Type", "Dimension", "Points", "Alpha", "HoleThreshold", "RegionThreshold"}
    if not isinstance(value, dict) or value.keys() != fields or value["Type"] != "alphaShape":
        raise TypeError("AlphaShape value is required")
    dim = value["Dimension"]
    if dim not in (2, 3):
        raise ValueError("Alpha shapes require two or three coordinate dimensions")
    points = _points(value["Points"], int(dim))
    return points, *(_nonnegative(value[key], key) for key in ("Alpha", "HoleThreshold", "RegionThreshold"))


def _mesh(value):
    points, alpha, holes, threshold = _shape(value)
    cells, radii = _base_cells(points)
    if not len(cells):
        return points, cells, []
    _, _, _, neighbors = _facet_groups(cells)
    keep = _selected(radii, alpha)
    sizes = _measure(points, cells)
    if holes > 0:
        for group in _groups(neighbors, ~keep):
            if not np.any(neighbors[group] < 0) and sizes[group].sum() <= holes:
                keep[group] = True
    groups = _groups(neighbors, keep)
    groups = sorted((group for group in groups if sizes[group].sum() > threshold),
                    key=lambda group: (-sizes[group].sum(), group[0]))
    return points, cells, groups


def _region_cells(value, region):
    points, cells, groups = _mesh(value)
    if region is None:
        index = np.sort(np.concatenate(groups)) if groups else np.empty(0, dtype=np.intp)
    else:
        index = groups[_indices(region, len(groups), "Region ID").item()]
    return points, cells[index]


def alphaSpectrum(shp):
    """Return distinct Delaunay alpha-shape transitions in descending radius order.

    Example: alphaSpectrum(alphaShape([[0,0], [2,0], [0,1], [3,1]]))
    """
    points, *_ = _shape(shp)
    _, radii = _base_cells(points)
    radii = np.sort(radii)
    unique = np.r_[True, ~np.isclose(radii[1:], radii[:-1], rtol=16*np.finfo(float).eps, atol=0)]
    return radii[unique][::-1] if len(radii) else radii


def criticalAlpha(shp, type):
    """Find the smallest radius enclosing all points, optionally in a single region.

    Specify all-points or one-region.

    Example: criticalAlpha(alphaShape([[0,0], [2,0], [0,1], [3,1]]), 'one-region')
    """
    if type not in ("all-points", "one-region"):
        raise ValueError("Use 'all-points' or 'one-region'")
    points, *_ = _shape(shp)
    cells, radii = _base_cells(points)
    return _critical(points, cells, radii, type == "one-region")


def numRegions(shp):
    """Count the regions of an alpha shape by shared simplex facets.

    Example: numRegions(alphaShape([[0,0], [2,0], [0,1], [3,1]]))
    """
    return len(_mesh(shp)[2])


def alphaTriangulation(shp, RegionID=None, *, nargout=1):
    """Return 1-based triangles or tetrahedra for the alpha shape or a selected region.

    A second output returns the point rows referenced by the element IDs.

    Example: alphaTriangulation(alphaShape([[0,0], [2,0], [0,1]]), nargout=2)
    """
    points, cells = _region_cells(shp, RegionID)
    return _two_outputs(cells + 1, points, nargout)


def _boundary_facets(cells):
    facets, groups, counts = _facet_incidence(cells)
    return facets[counts[groups] == 1]


def boundaryFacets(shp, RegionID=None, *, nargout=1):
    """Return oriented 1-based boundary edges or triangles, optionally with point rows.

    Example: boundaryFacets(alphaShape([[0,0], [2,0], [0,1]]), nargout=2)
    """
    points, cells = _region_cells(shp, RegionID)
    return _two_outputs(_boundary_facets(cells) + 1, points, nargout)


def _query(args, dim):
    if len(args) == 1:
        values = _points(args[0], dim, label="Query points")
        return values, (len(values),)
    if len(args) != dim:
        raise TypeError("Supply a query matrix or one array per coordinate")
    values = np.broadcast_arrays(*[_real(value, "Query coordinate") for value in args])
    return np.column_stack([a.ravel() for a in values]), values[0].shape


def inShape(shp, *args, RegionID=None, nargout=1):
    """Find points inside or on an alpha shape and optionally their 1-based region IDs.

    For outside points, the second output is NaN. Query columns may also
    be passed as separate coordinate arrays.

    Example: inShape(alphaShape([[0,0], [2,0], [0,1]]), [[.2,.2], [4,1]], nargout=2)
    """
    points, cells, groups = _mesh(shp)
    dim = points.shape[1]
    if RegionID is None and (len(args) == dim + 1 or len(args) == 2 and np.ndim(args[0]) == 2
                             and np.shape(args[0])[-1] == dim and np.ndim(args[1]) == 0):
        args, RegionID = args[:-1], args[-1]
    query, shape = _query(args, dim)
    region = np.full(query.shape[0], np.nan)
    if RegionID is None:
        selected = range(len(groups))
    else:
        selected = (_indices(RegionID, len(groups), "Region ID").item(),)
    finite = np.isfinite(query).all(axis=1)
    for i in selected:
        hits, _ = _locate(points, cells[groups[i]], query[finite])
        region[np.flatnonzero(finite)[np.isfinite(hits)]] = i + 1
    region = region.reshape(shape)
    return _two_outputs(np.isfinite(region)[()], region[()], nargout)


def _alpha_perimeter(shp, region):
    points, cells = _region_cells(shp, region)
    if points.shape[1] != 2:
        raise ValueError("Perimeter of an alpha shape requires 2-D points")
    segments = points[_boundary_facets(cells)]
    return float(np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum())


def surfaceArea(shp, RegionID=None):
    """Return the boundary surface area of a 3-D alpha shape or one of its regions.

    Example: surfaceArea(alphaShape([[0,0,0], [1,0,0], [0,1,0], [0,0,1]]))
    """
    points, cells = _region_cells(shp, RegionID)
    if points.shape[1] != 3:
        raise ValueError("Surface area requires a 3-D alpha shape")
    faces = points[_boundary_facets(cells)]
    cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    return float(.5 * np.linalg.norm(cross, axis=1).sum())


def volume(shp, RegionID=None):
    """Return the total tetrahedral volume of a 3-D alpha shape or a selected region.

    Example: volume(alphaShape([[0,0,0], [1,0,0], [0,1,0], [0,0,1]]))
    """
    points, cells = _region_cells(shp, RegionID)
    if points.shape[1] != 3:
        raise ValueError("Volume requires a 3-D alpha shape")
    return float(_measure(points, cells).sum())


def _trace(faces, points):
    unused = {tuple(edge) for edge in faces}
    edges = defaultdict(set)
    for a, b in unused:
        edges[a].add(b)
    loops = []
    while unused:
        begin, node = min(unused)
        prior, loop = begin, [begin]
        while True:
            unused.remove((prior, node))
            edges[prior].remove(node)
            if node == begin:
                break
            loop.append(node)
            exits = edges[node]
            if not exits:
                raise ValueError("Boundary edges do not form closed rings")
            if len(exits) == 1:
                target = next(iter(exits))
            else:
                back = points[prior] - points[node]
                angle = np.arctan2(back[1], back[0])
                target = min(exits, key=lambda k: ((angle - np.arctan2(*(points[k] - points[node])[::-1]))
                                                    % (2 * np.pi), k))
            prior, node = node, target
        if len(loop) >= 3:
            loops.append(np.asarray(loop, dtype=np.intp))
    return loops


def _area(verts):
    x, y = (verts - verts[0]).T
    return .5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def boundary(*args, s=None, nargout=1):
    """Return an alpha-based boundary of 2-D or 3-D points with a shrink factor.

    s=0 gives the convex hull and s=1 tightens to the critical one-region
    radius. Intermediate values interpolate alpha radii. Request two outputs
    for the area or volume. In 2-D the exterior loop is closed.

    Example: boundary([[0,0], [1,0], [1,1], [0,1], [.4,.6]], .5, nargout=2)
    """
    points, ids, shrink = _coordinates(args, s)
    shrink = .5 if shrink is None else _number(shrink, "shrink factor")
    if not 0 <= shrink <= 1:
        raise ValueError("Shrink factor must lie in [0,1]")
    cells, radii = _base_cells(points)
    if not len(cells):
        raise ValueError("Points must span the requested boundary dimension")
    tight = _critical(points, cells, radii, True)
    alpha = tight + (1 - shrink) * (radii.max() - tight)
    keep = _selected(radii, alpha)
    _, _, _, neighbors = _facet_groups(cells)
    for group in _groups(neighbors, ~keep):
        if not np.any(neighbors[group] < 0):
            keep[group] = True
    selected = cells[keep]
    facets = _boundary_facets(selected)
    if points.shape[1] == 2:
        loops = _trace(facets, points)
        loop = max(loops, key=lambda ring: abs(_area(points[ring])))
        result = ids[np.r_[loop, loop[0]]] + 1
        measure = abs(_area(points[loop]))
    else:
        result = ids[facets] + 1
        measure = float(_measure(points, selected).sum())
    return _two_outputs(result, measure, nargout)
