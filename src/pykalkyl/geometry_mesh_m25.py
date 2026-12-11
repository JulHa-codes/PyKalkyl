"""Mesh constructors, queries, and topology on 1-based simplex lists."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from .geometry_coordinates_m25 import _real, _two_outputs
from .geometry_simplex_m25 import (
    _connectivity, _delaunay, _indices, _locate, _nearest, _point_arguments, _points,
    _simplex_coordinates, _unique_points,
)


def _model(points, cells, constraints=None):
    mesh = {"Points": points.copy(), "ConnectivityList": cells + 1}
    if constraints is not None:
        mesh["Constraints"] = constraints + 1
    return mesh


def _mesh(tr):
    if not isinstance(tr, dict) or not {"Points", "ConnectivityList"} <= tr.keys():
        raise ValueError("Triangulation with Points and ConnectivityList is required")
    raw = tr["Points"]
    points = _points(raw, 2 if np.shape(raw) == (0,) else None)
    if points.shape[1] not in {2, 3}:
        raise ValueError("Mesh vertices must be in 2-D or 3-D")
    widths = {3} if points.shape[1] == 2 else {3, 4}
    cells = _connectivity(tr["ConnectivityList"], len(points), widths)
    return points, cells


def triangulation(t, *coordinates):
    """Create a triangle or tetrahedron mesh with Points and 1-based ConnectivityList fields.

    Provide a point matrix or separate x, y and optional z coordinate vectors.

    Example: triangulation([[1, 2, 3]], [[0, 0], [1, 0], [0, 1]])
    """
    points = _point_arguments(coordinates, dimensions={2, 3})
    cells = _connectivity(t, len(points), {3} if points.shape[1] == 2 else {3, 4})
    return _model(points, cells)


def _edges_by_element(cells):
    pairs = np.array(list(combinations(range(cells.shape[1]), 2)))
    return np.sort(cells[:, pairs], axis=-1)


def delaunayTriangulation(*coordinates, constraints=None):
    """Create a Delaunay mesh in 2-D or 3-D with unique Points and 1-based ConnectivityList.

    A 2-D mesh accepts constraints only when every segment is already an edge
    of the unconstrained Delaunay mesh. Optional constraints are stored on the result.

    Example: delaunayTriangulation([[0, 0], [1, 0], [0, 1], [1, 1]])
    """
    if not coordinates:
        if constraints is not None:
            raise ValueError("Supply point coordinates with constraints")
        return _model(np.empty((0, 2)), np.empty((0, 3), dtype=np.intp))
    first = np.asarray(coordinates[0])
    if len(coordinates) == 2 and first.ndim == 2 and first.shape[1] == 2:
        if constraints is not None:
            raise TypeError("Specify constraints only once")
        coordinates, constraints = coordinates[:1], coordinates[1]
    elif len(coordinates) == 3 and np.ndim(coordinates[-1]) == 2 and np.shape(coordinates[-1])[1] == 2:
        if constraints is not None:
            raise TypeError("Specify constraints only once")
        coordinates, constraints = coordinates[:2], coordinates[2]
    original = _point_arguments(coordinates, dimensions={2, 3})
    points, first_ids = _unique_points(original)
    cells = _delaunay(points)
    if constraints is None:
        return _model(points, cells)
    if points.shape[1] != 2:
        raise ValueError("Constrained edges are supported only in 2-D")
    segments = _connectivity(constraints, len(original), {2})
    if len(first_ids) != len(original):
        raise ValueError("Use unique vertices when supplying constraints")
    segments = np.unique(np.sort(segments, axis=1), axis=0)
    edge_set = set(map(tuple, _edges_by_element(cells).reshape(-1, 2)))
    if any(tuple(segment) not in edge_set for segment in segments):
        raise ValueError("Each constraint must already be an edge of the Delaunay mesh")
    return _model(points, cells, segments)


def _queries(coordinates, dim):
    return _point_arguments(coordinates, dimensions={2, 3}, expect=dim, label="Query points")


def pointLocation(tr, *coordinates, nargout=1):
    """Find each query's enclosing triangle or tetrahedron and optional barycentric coordinates.

    The largest 1-based ID wins on a shared boundary. Outside queries return NaN.

    Example: pointLocation(triangulation([[1, 2, 3]], [[0, 0], [1, 0], [0, 1]]), [[0.2, 0.3]], nargout=2)
    """
    points, cells = _mesh(tr)
    queries = _queries(coordinates, points.shape[1])
    return _two_outputs(*_locate(points, cells, queries), nargout)


def nearestNeighbor(tr, *coordinates, nargout=1):
    """Find the closest mesh vertex by 1-based ID and optionally its Euclidean distance.

    Example: nearestNeighbor(delaunayTriangulation([[0, 0], [1, 0], [0, 1]]), [0.8, 0.1], nargout=2)
    """
    points, _ = _mesh(tr)
    if np.size(tr.get("Constraints", [])):
        raise ValueError("Nearest neighbor is supported for unconstrained meshes")
    queries = _queries(coordinates, points.shape[1])
    return _two_outputs(*_nearest(points, queries), nargout)


def _select(ids, count, label):
    if ids is None:
        return np.arange(count)
    values = np.asarray(ids)
    if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape):
        raise ValueError(f"{label} must be a vector or a scalar")
    return _indices(values.ravel(), count, label)


def _cell_matches(points, cells, ids, samples, *, label, dimensions):
    ids = _select(ids, len(cells), "Element IDs")
    coordinates = _points(samples, dim=dimensions, label=label)
    if len(ids) != len(coordinates):
        raise ValueError("Specify one row of coordinates per element ID")
    return points[cells[ids]], coordinates


def cartesianToBarycentric(tr, ids, c):
    """Convert each Cartesian point to barycentric coordinates in its selected 1-based simplex.

    For embedded triangles, calculate barycentric coordinates on the triangle plane.

    Example: cartesianToBarycentric(triangulation([[1, 2, 3]], [[0, 0], [1, 0], [0, 1]]), 1, [0.1, 0.2])
    """
    points, cells = _mesh(tr)
    simplexes, coordinates = _cell_matches(points, cells, ids, c, label="Cartesian points",
                                          dimensions=points.shape[1])
    try:
        return _simplex_coordinates(simplexes, coordinates)
    except np.linalg.LinAlgError:
        raise ValueError("Barycentric coordinates require nondegenerate elements") from None


def barycentricToCartesian(tr, ids, b):
    """Convert rows of barycentric coordinates in selected 1-based simplexes to Cartesian points.

    Example: barycentricToCartesian(triangulation([[1, 2, 3]], [[0, 0], [1, 0], [0, 1]]), 1, [0.7, 0.1, 0.2])
    """
    points, cells = _mesh(tr)
    simplexes, coordinates = _cell_matches(points, cells, ids, b, label="Barycentric weights",
                                          dimensions=cells.shape[1])
    return np.einsum("ni,nid->nd", coordinates, simplexes)


def _facet_indices(width):
    return np.array([[vertex for vertex in range(width) if vertex != opposite]
                     for opposite in range(width)])


def _facet_incidence(cells):
    facets = cells[:, _facet_indices(cells.shape[1])].copy()
    # Boundary orientation follows the orientation of each input simplex.
    facets[:, 1::2, :2] = facets[:, 1::2, :2][..., ::-1]
    flattened = facets.reshape(-1, facets.shape[-1])
    _, groups, counts = np.unique(np.sort(flattened, axis=1), axis=0, return_inverse=True, return_counts=True)
    return flattened, groups, counts


def freeBoundary(tr, *, nargout=1):
    """Return oriented, unshared mesh facets, optionally with a compact set of boundary points.

    With two outputs, facet IDs index the returned points.

    Example: freeBoundary(delaunayTriangulation([[0, 0], [1, 0], [0, 1], [1, 1]]), nargout=2)
    """
    points, cells = _mesh(tr)
    facets, groups, counts = _facet_incidence(cells)
    boundary = facets[counts[groups] == 1]
    if nargout == 1:
        return boundary + 1
    selected, indices = np.unique(boundary.ravel(), return_inverse=True)
    return _two_outputs(indices.reshape(boundary.shape) + 1, points[selected], nargout)


def neighbors(tr, ids=None):
    """Return mesh element neighbors, or adjacent nodes of an undirected graph.

    With a graph, supply a node ID or name. For triangles and tetrahedra,
    exterior facets or facets with more than one possible neighbor return NaN.

    Example: neighbors(triangulation([[1, 2, 3], [2, 4, 3]], [[0, 0], [1, 0], [0, 1], [1, 1]]))
    """
    from .graphs_m26 import graph_neighbors, is_graph_model

    if is_graph_model(tr):
        return graph_neighbors(tr, ids)
    _, cells = _mesh(tr)
    selected = _select(ids, len(cells), "Element IDs")
    _, groups, counts = _facet_incidence(cells)
    slots = np.flatnonzero(counts[groups] == 2)
    linked = slots[np.argsort(groups[slots], kind="stable")].reshape(-1, 2)
    neighbors = np.full(cells.shape, np.nan)
    neighbors.ravel()[linked.ravel()] = linked[:, ::-1].ravel() // cells.shape[1] + 1
    return neighbors[selected]


def edges(tr):
    """Return unique unordered triangulation edges as 1-based pairs.

    Example: edges(triangulation([[1, 2, 3], [2, 4, 3]], [[0, 0], [1, 0], [0, 1], [1, 1]]))
    """
    _, cells = _mesh(tr)
    return np.unique(_edges_by_element(cells).reshape(-1, 2), axis=0) + 1


def _edge_incidence(cells):
    incident = defaultdict(list)
    for face_id, pairs in enumerate(_edges_by_element(cells), start=1):
        for pair in pairs:
            incident[tuple(pair)].append(face_id)
    return incident


def edgeAttachments(tr, start_id, end_id=None):
    """Return the list of 1-based elements attached to each specified edge.

    Supply an E-by-2 edge matrix or separate start and end vertex ID vectors.

    Example: edgeAttachments(triangulation([[1, 2, 3], [2, 4, 3]], [[0, 0], [1, 0], [0, 1], [1, 1]]), [[2, 3], [1, 4]])
    """
    points, cells = _mesh(tr)
    if end_id is None:
        query = _connectivity(start_id, len(points), {2})
    else:
        a, b = (_select(ids, len(points), "Vertex IDs") for ids in (start_id, end_id))
        if len(a) != len(b):
            raise ValueError("Supply paired edge endpoints")
        query = np.column_stack((a, b))
    attached = _edge_incidence(cells)
    return [attached.get(tuple(pair), []) for pair in np.sort(query, axis=1)]


def vertexAttachments(tr, ids=None):
    """Return the list of 1-based element IDs attached to each requested vertex.

    Example: vertexAttachments(triangulation([[1, 2, 3], [2, 4, 3]], [[0, 0], [1, 0], [0, 1], [1, 1]]), [1, 2])
    """
    points, cells = _mesh(tr)
    selected = _select(ids, len(points), "Vertex IDs")
    incident = [[] for _ in points]
    for face_id, cell in enumerate(cells, start=1):
        for vertex in cell:
            incident[vertex].append(face_id)
    return [incident[i] for i in selected]


def _selected_simplexes(tr, ids):
    points, cells = _mesh(tr)
    return points[cells[_select(ids, len(cells), "Element IDs")]]


def incenter(tr, ids=None, *, nargout=1):
    """Compute incenters and optional inradii for selected triangles or tetrahedra.

    Example: incenter(triangulation([[1, 2, 3]], [[0, 0], [3, 0], [0, 4]]), nargout=2)
    """
    simplexes = _selected_simplexes(tr, ids)
    facets = simplexes[:, _facet_indices(simplexes.shape[1])]
    if facets.shape[2] == 2:
        lengths = np.linalg.norm(facets[:, :, 1] - facets[:, :, 0], axis=-1)
        vectors = simplexes[:, 1:] - simplexes[:, :1]
        if vectors.shape[-1] == 2:
            scaled_measure = np.abs(np.linalg.det(vectors))
        else:
            scaled_measure = np.linalg.norm(np.cross(vectors[:, 0], vectors[:, 1]), axis=-1)
    else:
        lengths = 0.5 * np.linalg.norm(np.cross(facets[:, :, 1] - facets[:, :, 0],
                                                facets[:, :, 2] - facets[:, :, 0]), axis=-1)
        scaled_measure = 0.5 * np.abs(np.linalg.det(simplexes[:, 1:] - simplexes[:, :1]))
    totals = lengths.sum(axis=1)
    if np.any(scaled_measure == 0):
        raise ValueError("Incenters require nondegenerate elements")
    offsets = simplexes - simplexes[:, :1]
    center = simplexes[:, 0] + np.einsum("ni,nid->nd", lengths / totals[:, None], offsets)
    return _two_outputs(center, scaled_measure / totals, nargout)


def circumcenter(tr, ids=None, *, nargout=1):
    """Compute circumcenters and optional circumradii for selected triangles or tetrahedra.

    Example: circumcenter(triangulation([[1, 2, 3]], [[0, 0], [3, 0], [0, 4]]), nargout=2)
    """
    simplexes = _selected_simplexes(tr, ids)
    vectors = simplexes[:, 1:] - simplexes[:, :1]
    q, r = np.linalg.qr(vectors.swapaxes(-2, -1))
    right = 0.5 * np.sum(vectors**2, axis=-1)
    if np.any(np.linalg.matrix_rank(r) < r.shape[-1]):
        raise ValueError("Circumcenters require nondegenerate elements")
    coefficients = np.linalg.solve(r.swapaxes(-2, -1), right[..., None])
    center = simplexes[:, 0] + (q @ coefficients)[..., 0]
    return _two_outputs(center, np.linalg.norm(coefficients[..., 0], axis=-1), nargout)


def _surface(tr, *, plane=False):
    points, cells = _mesh(tr)
    if cells.shape[1] != 3 or (points.shape[1] != 3 and not plane):
        raise ValueError("Triangle surface embedded in 3-D is required")
    if points.shape[1] == 2:
        points = np.column_stack((points, np.zeros(len(points))))
    return points, cells


def _unit(values):
    lengths = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, lengths, out=np.full_like(values, np.nan), where=lengths != 0)


def _face_normals(triangles):
    return _unit(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]))


def faceNormal(tr, ids=None):
    """Return oriented unit normals for selected faces of a surface triangulation in 3-D.

    Example: faceNormal(triangulation([[1, 2, 3]], [[0, 0, 0], [1, 0, 0], [0, 1, 0]]))
    """
    points, cells = _surface(tr)
    return _face_normals(points[cells[_select(ids, len(cells), "Face IDs")]])


def vertexNormal(tr, ids=None):
    """Return unit vertex normals from angle-weighted attached faces in a 3-D surface mesh.

    Example: vertexNormal(triangulation([[1, 2, 3]], [[0, 0, 0], [1, 0, 0], [0, 1, 0]]))
    """
    points, cells = _surface(tr)
    selected = _select(ids, len(points), "Vertex IDs")
    triangles = points[cells]
    normals = _face_normals(triangles)
    ab = np.roll(triangles, -1, axis=1) - triangles
    ac = np.roll(triangles, 1, axis=1) - triangles
    angle = np.arctan2(np.linalg.norm(np.cross(ab, ac), axis=-1), np.sum(ab * ac, axis=-1))
    nondegenerate = np.isfinite(normals).all(axis=1)
    sums = np.zeros_like(points)
    np.add.at(sums, cells[nondegenerate], angle[nondegenerate, :, None] * normals[nondegenerate, None, :])
    return _unit(sums[selected])


def featureEdges(tr, theta):
    """Return boundary, nonmanifold, or crease edges above the specified angle in radians.

    Example: featureEdges(triangulation([[1, 2, 3]], [[0, 0, 0], [1, 0, 0], [0, 1, 0]]), 0.5)
    """
    points, cells = _surface(tr, plane=True)
    theta = _real(theta, "Filter angle")
    if theta.ndim or not 0 <= theta <= np.pi:
        raise ValueError("Filter angle must be a scalar in [0, pi]")
    normals = _face_normals(points[cells])
    incident = defaultdict(list)
    for face, (a, b, c) in enumerate(cells):
        for start, end in ((a, b), (b, c), (c, a)):
            incident[tuple(sorted((start, end)))].append((face, start < end))
    featured = []
    threshold = np.cos(theta) - 8 * np.finfo(float).eps
    for edge, attached in incident.items():
        if len(attached) != 2:
            featured.append(edge)
            continue
        (first, first_forward), (second, second_forward) = attached
        cosine = np.dot(normals[first], normals[second])
        if first_forward == second_forward:
            cosine = -cosine
        if cosine < threshold:
            featured.append(edge)
    return np.asarray(sorted(featured), dtype=np.intp).reshape(-1, 2) + 1


def isInterior(dt):
    """Test whether each 2-D Delaunay triangle is inside the bounded constraint loops.

    Constraints must form closed, nonintersecting polygon boundaries. An
    unconstrained mesh consists entirely of interior triangles.

    Example: isInterior(delaunayTriangulation([[0, 0], [1, 0], [0, 1]], [[1, 2], [2, 3], [1, 3]]))
    """
    points, cells = _mesh(dt)
    if points.shape[1] != 2:
        raise ValueError("Interior classification requires a 2-D triangulation")
    constraints = _connectivity(dt.get("Constraints", []), len(points), {2})
    if not len(constraints):
        return np.ones(len(cells), dtype=bool)
    edge_set = set(map(tuple, _edges_by_element(cells).reshape(-1, 2)))
    segments = np.unique(np.sort(constraints, axis=1), axis=0)
    if any(tuple(pair) not in edge_set for pair in segments):
        raise ValueError("Constraints must follow triangulation edges")
    degrees = np.bincount(segments.ravel(), minlength=len(points))
    if np.any((degrees != 0) & (degrees != 2)):
        raise ValueError("Constraints must form closed, nonintersecting boundary loops")
    centroids = points[cells].mean(axis=1)
    x, y = centroids.T
    interior = np.zeros(len(cells), dtype=bool)
    for (ax, ay), (bx, by) in points[segments]:
        if ay == by:
            continue
        crosses = (ay > y) != (by > y)
        intersection = ax + (y - ay) * (bx - ax) / (by - ay)
        interior ^= crosses & (x < intersection)
    return interior
