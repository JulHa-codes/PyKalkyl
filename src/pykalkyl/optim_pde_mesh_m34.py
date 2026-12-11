"""Planar geometry primitives and triangle meshes (M34); node and element numbers are one-based."""

import copy

import numpy as np

from .optim_util_m34 import choice, integer, positive, real_array, vector


def pderect(xy):
    """Describe an axis-parallel rectangle [xmin, xmax, ymin, ymax].

    Boundary sides are numbered 1..4 counterclockwise from the bottom side.

    Example: g = pderect([0, 1, 0, 1])
    """
    b = vector(xy, "xy", size=4)
    if not (b[0] < b[1] and b[2] < b[3]):
        raise ValueError("xy must be [xmin, xmax, ymin, ymax] with xmin < xmax and ymin < ymax")
    verts = np.array([[b[0], b[2]], [b[1], b[2]], [b[1], b[3]], [b[0], b[3]]])
    return {"form": "pdegeom", "Shape": "polygon", "Vertices": verts}


def pdepoly(x, y):
    """Describe a simple polygon from vertex coordinate vectors (reordered counterclockwise).

    Side i joins vertex i to vertex i+1 of the counterclockwise order.

    Example: g = pdepoly([0, 2, 2, 1, 1, 0], [0, 0, 1, 1, 2, 2])
    """
    xs, ys = vector(x, "x"), vector(y, "y")
    if xs.size != ys.size or xs.size < 3:
        raise ValueError("x and y need at least 3 matching vertices")
    verts = np.column_stack((xs, ys))
    area = 0.5 * np.sum(verts[:, 0] * np.roll(verts[:, 1], -1) - np.roll(verts[:, 0], -1) * verts[:, 1])
    if abs(area) < 1e-14:
        raise ValueError("The polygon has no area")
    if area < 0:
        verts = verts[::-1].copy()
    return {"form": "pdegeom", "Shape": "polygon", "Vertices": verts}


def pdecirc(xc, yc, radius):
    """Describe a circle by centre and radius; its boundary has 4 quarter arcs numbered ccw from angle 0.

    Example: g = pdecirc(0, 0, 1)
    """
    return pdeellip(xc, yc, radius, radius)


def pdeellip(xc, yc, a, b, phi=0.0):
    """Describe an ellipse with semi-axes a and b rotated by phi radians (4 arcs numbered ccw from the a-axis).

    Example: g = pdeellip(0, 0, 2, 1, 0.3)
    """
    c = vector([xc, yc], "centre", size=2)
    return {"form": "pdegeom", "Shape": "ellipse", "Center": c, "Semiaxes": [positive(a, "a"), positive(b, "b")],
            "Rotation": float(vector(phi, "phi", size=1)[0])}


def _geometry(g):
    if not isinstance(g, dict) or g.get("form") != "pdegeom":
        raise ValueError("geometry must come from pderect, pdepoly, pdecirc or pdeellip")
    return g


def _inside_polygon(points, verts):
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x1, y1 = verts[:, 0][None, :], verts[:, 1][None, :]
    x2, y2 = np.roll(verts[:, 0], -1)[None, :], np.roll(verts[:, 1], -1)[None, :]
    cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / np.where(y2 == y1, 1, y2 - y1) + x1)
    return cross.sum(axis=1) % 2 == 1


def _segment_distance(points, a, b):
    d = b - a
    length2 = np.maximum((d ** 2).sum(axis=1), 1e-300)
    t = np.clip(((points[:, None, :] - a[None]) * d[None]).sum(axis=2) / length2[None], 0, 1)
    nearest = a[None] + t[:, :, None] * d[None]
    return np.sqrt(((points[:, None, :] - nearest) ** 2).sum(axis=2)).min(axis=1)


def _boundary(g, h):
    """Boundary points (closed loop, no repeat), per-segment edge ids and a polygon for inside tests."""
    if g["Shape"] == "polygon":
        verts = np.asarray(g["Vertices"], float)
        pts, ids = [], []
        for i in range(verts.shape[0]):
            a, b = verts[i], verts[(i + 1) % verts.shape[0]]
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / h - 1e-9)))
            pts.extend(a + (b - a) * k / n for k in range(n))
            ids.extend([i + 1] * n)
        return np.array(pts), np.array(ids), verts
    a, b = g["Semiaxes"]
    perimeter = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))
    n = 4 * max(2, int(np.ceil(perimeter / (4 * h))))
    theta = 2 * np.pi * np.arange(n) / n
    local = np.column_stack((a * np.cos(theta), b * np.sin(theta)))
    c, s = np.cos(g["Rotation"]), np.sin(g["Rotation"])
    pts = local @ np.array([[c, s], [-s, c]]) + np.asarray(g["Center"], float)
    return pts, np.arange(n) // (n // 4) + 1, pts


def _orient(p, t):
    a = p[t[:, 1]] - p[t[:, 0]]
    b = p[t[:, 2]] - p[t[:, 0]]
    flip = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
    t = t.copy()
    t[flip] = t[flip][:, [0, 2, 1]]
    return t


def _bbox(g):
    if g["Shape"] == "polygon":
        v = np.asarray(g["Vertices"], float)
        return v.min(axis=0), v.max(axis=0)
    pts, _, _ = _boundary(g, 1e9)
    r = max(g["Semiaxes"])
    return np.asarray(g["Center"], float) - r, np.asarray(g["Center"], float) + r


def initmesh(geometry, *, Hmax=None):
    """Triangulate a planar region with target edge length Hmax.

    Boundary points are spaced at most Hmax apart, interior points follow a triangular lattice,
    and Delaunay triangles whose centroid is inside are kept (for polygons the boundary must be
    resolved by Delaunay edges, otherwise an error asks for a smaller Hmax). Returns p (2-by-N
    coordinates), e (7-by-ne boundary edges: node1, node2, 0, 1, edge id, 1, 0) and t (4-by-nt
    one-based nodes counterclockwise plus subdomain 1).

    Example: p, e, t = initmesh(pderect([0, 1, 0, 1]), Hmax=0.25)
    """
    from scipy.spatial import Delaunay

    g = _geometry(geometry)
    lo, hi = _bbox(g)
    h = (np.linalg.norm(hi - lo) / 10) if Hmax is None else positive(Hmax, "Hmax")
    bpts, bids, outline = _boundary(g, h)
    nb = bpts.shape[0]
    rows = np.arange(np.floor((hi[1] - lo[1]) / (h * np.sqrt(3) / 2)) + 2)
    lattice = []
    for r in rows:
        y = lo[1] + r * h * np.sqrt(3) / 2
        shift = 0.5 * h if int(r) % 2 else 0.0
        xs = np.arange(lo[0] + shift, hi[0] + h, h)
        lattice.extend((x, y) for x in xs)
    lattice = np.array(lattice)
    inside = _inside_polygon(lattice, outline)
    lattice = lattice[inside]
    segs_a, segs_b = bpts, np.roll(bpts, -1, axis=0)
    if lattice.size:
        lattice = lattice[_segment_distance(lattice, segs_a, segs_b) >= 0.5 * h]
    pts = np.vstack((bpts, lattice)) if lattice.size else bpts
    tri = Delaunay(pts).simplices
    centroid = pts[tri].mean(axis=1)
    tri = tri[_inside_polygon(centroid, outline)]
    tri = _orient(pts, tri)
    if g["Shape"] == "polygon":
        have = {tuple(sorted(edge)) for t in tri for edge in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        if any(tuple(sorted((i, (i + 1) % nb))) not in have for i in range(nb)):
            raise ValueError("The boundary is not resolved by the triangulation; use a smaller Hmax")
    nodes = np.arange(nb)
    e = np.vstack((nodes + 1, (nodes + 1) % nb + 1, np.zeros(nb), np.ones(nb), bids, np.ones(nb), np.zeros(nb)))
    return pts.T.copy(), e, np.vstack((tri.T + 1, np.ones(tri.shape[0]))).astype(float)


def _edge_split(p, e, t, project):
    p = np.asarray(p, float)
    tri = np.asarray(t, float)[:3].T.astype(int) - 1
    bnd = np.asarray(e, float)
    cache, new_pts = {}, []
    base = p.shape[1]
    bset = {tuple(sorted((int(c[0]) - 1, int(c[1]) - 1))) for c in bnd.T}

    def mid(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache:
            point = (p[:, i] + p[:, j]) / 2
            if key in bset and project is not None:
                point = project(point)
            cache[key] = base + len(new_pts)
            new_pts.append(point)
        return cache[key]

    out = []
    for a, b, c in tri:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out.extend(([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]))
    p1 = np.hstack((p, np.array(new_pts).T)) if new_pts else p.copy()
    e1 = []
    for col in bnd.T:
        i, j = int(col[0]) - 1, int(col[1]) - 1
        m = cache[(min(i, j), max(i, j))]
        for u, v in ((i, m), (m, j)):
            row = col.copy()
            row[0], row[1] = u + 1, v + 1
            e1.append(row)
    t1 = np.vstack((np.array(out).T + 1, np.repeat(np.asarray(t, float)[3], 4)))
    return p1, np.array(e1).T, t1


def refinemesh(geometry, p, e, t):
    """Split every triangle into four by its edge midpoints.

    Boundary midpoints of a circle or ellipse geometry are moved onto the curve; pass None (or a
    polygon) to keep straight boundaries. Boundary edges are split and keep their edge id.
    Returns (p, e, t) in the layout of initmesh.

    Example: p, e, t = refinemesh(None, *initmesh(pderect([0, 1, 0, 1]), Hmax=0.5))
    """
    project = None
    if geometry is not None:
        g = _geometry(geometry)
        if g["Shape"] == "ellipse":
            c = np.asarray(g["Center"], float)
            a, b = g["Semiaxes"]
            cs, sn = np.cos(g["Rotation"]), np.sin(g["Rotation"])
            rot = np.array([[cs, sn], [-sn, cs]])

            def project(point):
                q = (point - c) @ rot.T
                q = q / np.array([a, b])
                q = q / np.linalg.norm(q)
                return (q * np.array([a, b])) @ rot + c
    return _edge_split(real_array(p, "p"), real_array(e, "e"), real_array(t, "t"), project)


def jigglemesh(p, e, t, *, Opt="mean", Iter=1):
    """Smooth a mesh by moving each interior node to the mean of its neighbours.

    Boundary nodes stay fixed. Iter sweeps are applied (Jacobi style). Returns the new p.

    Example: q = jigglemesh(*initmesh(pderect([0, 1, 0, 1]), Hmax=0.3), Iter=3)
    """
    choice(Opt, ("mean",), "Opt")
    sweeps = integer(Iter, 1, "Iter")
    pts = real_array(p, "p").copy()
    tri = real_array(t, "t")[:3].T.astype(int) - 1
    fixed = np.zeros(pts.shape[1], bool)
    fixed[(real_array(e, "e")[:2].astype(int) - 1).ravel()] = True
    pairs = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    for _ in range(sweeps):
        total, count = np.zeros_like(pts), np.zeros(pts.shape[1])
        for a, b in ((0, 1), (1, 0)):
            np.add.at(total.T, pairs[:, a], pts[:, pairs[:, b]].T)
            np.add.at(count, pairs[:, a], 1)
        moved = total / np.maximum(count, 1)
        pts[:, ~fixed] = moved[:, ~fixed]
    return pts


def meshQuality(p, t):
    """Return the shape quality of each triangle: 4*sqrt(3)*area / (sum of squared edge lengths).

    The value is 1 for an equilateral triangle and tends to 0 for slivers.

    Example: q = meshQuality([[0, 1, 0], [0, 0, 1]], [[1], [2], [3]])
    """
    pts = real_array(p, "p")
    tri = real_array(t, "t")[:3].T.astype(int) - 1
    a, b, c = pts[:, tri[:, 0]], pts[:, tri[:, 1]], pts[:, tri[:, 2]]
    area = 0.5 * np.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    sq = ((a - b) ** 2).sum(0) + ((b - c) ** 2).sum(0) + ((c - a) ** 2).sum(0)
    return 4 * np.sqrt(3) * area / sq


def createpde():
    """Create an empty scalar PDE model dict.

    The model describes m u_tt + d u_t - div(c grad u) + a u = f. Fill it with geometryFromEdges,
    generateMesh, specifyCoefficients, applyBoundaryCondition and setInitialConditions; each returns
    an updated copy.

    Example: model = createpde()
    """
    return {"form": "pdemodel", "Geometry": None, "Mesh": None, "Coefficients": None,
            "BoundaryConditions": [], "InitialConditions": None}


def _model(model):
    if not isinstance(model, dict) or model.get("form") != "pdemodel":
        raise ValueError("model must come from createpde")
    return copy.deepcopy(model)


def geometryFromEdges(model, geometry):
    """Return a copy of the model with the geometry attached (and any old mesh dropped).

    Example: model = geometryFromEdges(createpde(), pderect([0, 1, 0, 1]))
    """
    result = _model(model)
    result["Geometry"] = copy.deepcopy(_geometry(geometry))
    result["Mesh"] = None
    return result


def generateMesh(model, *, Hmax=None):
    """Return a copy of the model with a triangle mesh (see initmesh) stored under Mesh.

    The mesh dict holds Nodes (2-by-N), Elements (3-by-nt, one-based), BoundaryEdges (2-by-ne),
    EdgeIds and Hmax.

    Example: model = generateMesh(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), Hmax=0.25)
    """
    result = _model(model)
    if result["Geometry"] is None:
        raise ValueError("Attach a geometry with geometryFromEdges first")
    p, e, t = initmesh(result["Geometry"], Hmax=Hmax)
    h = float(np.max(np.linalg.norm(p[:, t[0].astype(int) - 1] - p[:, t[1].astype(int) - 1], axis=0)))
    result["Mesh"] = {"Nodes": p, "Elements": t[:3].astype(int), "BoundaryEdges": e[:2].astype(int),
                      "EdgeIds": e[4].astype(int), "Hmax": h}
    return result
