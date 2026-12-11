"""Linear finite element solutions of scalar PDEs on triangle meshes (M34, first-order elements)."""

import ast

import numpy as np

from .optim_pde_mesh_m34 import _model
from .optim_util_m34 import choice, integer, real_array, vector

_FUNCS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
          "abs": np.abs, "tanh": np.tanh, "sinh": np.sinh, "cosh": np.cosh, "atan": np.arctan}
_BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}


def _expression(text, env):
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -walk(node.operand) if isinstance(node.op, ast.USub) else walk(node.operand)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
                and len(node.args) == 1 and not node.keywords):
            return _FUNCS[node.func.id](walk(node.args[0]))
        raise ValueError("Unsupported expression; use numbers, x, y, t, pi, + - * / ** and sin, cos, exp, ...")

    try:
        tree = ast.parse(text.strip().replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ValueError(f"Cannot parse the expression '{text}'") from None
    return walk(tree)


def _field(spec, x, y, t, label):
    """Evaluate a number, expression text or array at the points (x, y)."""
    if isinstance(spec, str):
        value = _expression(spec, {"x": x, "y": y, "t": t, "pi": np.pi, "e": np.e})
    else:
        value = real_array(spec, label)
    value = np.asarray(value, float)
    if value.ndim == 0:
        return np.full(x.shape, value.item())
    if value.shape != x.shape:
        raise ValueError(f"{label} must be a number, an expression or an array with one value per point")
    return value


def specifyCoefficients(model, *, m=0, d=0, c=1, a=0, f=0):
    """Return a copy of the model with the coefficients of m u_tt + d u_t - div(c grad u) + a u = f.

    Each coefficient is a number, an expression text in x and y (and t for f), or an array with one
    value per element (m, d, c, a) or per node (f). Expressions are evaluated at element
    centroids (nodes for f); c must be positive.

    Example: model = specifyCoefficients(createpde(), c=1, f='2*pi^2*sin(pi*x)*sin(pi*y)')
    """
    result = _model(model)
    for name, value in (("m", m), ("d", d), ("c", c), ("a", a), ("f", f)):
        if not isinstance(value, str):
            real_array(value, name)
    result["Coefficients"] = {"m": m, "d": d, "c": c, "a": a, "f": f}
    return result


def applyBoundaryCondition(model, type, *, Edge=None, u=None, g=0, q=0):
    """Return a copy of the model with a boundary condition on selected boundary edges.

    type 'dirichlet' fixes u (number, expression in x, y, t or per-node array) and needs u;
    type 'neumann' imposes n.(c grad u) + q u = g with numbers or expressions g and q. Edge is
    an edge id or list of ids (default: the whole boundary); later conditions override earlier
    ones on shared nodes.

    Example: model = applyBoundaryCondition(createpde(), 'dirichlet', Edge=[1, 3], u=0)
    """
    result = _model(model)
    kind = choice(type, ("dirichlet", "neumann"), "type")
    ids = None if Edge is None else [integer(i, 1, "Edge") for i in np.ravel(Edge)]
    if kind == "dirichlet":
        if u is None:
            raise ValueError("A Dirichlet condition needs u")
        entry = {"Type": kind, "Edge": ids, "u": u}
    else:
        entry = {"Type": kind, "Edge": ids, "g": g, "q": q}
    result["BoundaryConditions"].append(entry)
    return result


def setInitialConditions(model, u0, ut0=0):
    """Return a copy of the model with initial value u0 and initial rate ut0 (numbers, expressions or per-node arrays).

    Example: model = setInitialConditions(createpde(), 'sin(pi*x)*sin(pi*y)')
    """
    result = _model(model)
    for value in (u0, ut0):
        if not isinstance(value, str):
            real_array(value, "initial condition")
    result["InitialConditions"] = {"u0": u0, "ut0": ut0}
    return result


def _mesh_of(obj):
    if isinstance(obj, dict) and "Nodes" in obj:
        mesh = obj
    elif isinstance(obj, dict) and obj.get("Mesh") is not None:
        mesh = obj["Mesh"]
    else:
        raise ValueError("Supply a mesh, or a model or result that contains one")
    nodes = np.asarray(mesh["Nodes"], float).T
    tri = np.asarray(mesh["Elements"], int).T - 1
    return nodes, tri, np.asarray(mesh["BoundaryEdges"], int).T - 1, np.asarray(mesh["EdgeIds"], int)


def _geometry_terms(nodes, tri):
    p = nodes[tri]
    x, y = p[:, :, 0], p[:, :, 1]
    area = 0.5 * ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
    b = np.stack((y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]), axis=1)
    c = np.stack((x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]), axis=1)
    return area, b / (2 * area[:, None]), c / (2 * area[:, None]), x, y


def _assemble(model, t=0.0):
    import scipy.sparse as sp

    if model.get("Mesh") is None:
        raise ValueError("Generate a mesh with generateMesh first")
    if model.get("Coefficients") is None:
        raise ValueError("Specify coefficients with specifyCoefficients first")
    nodes, tri, bedges, bids = _mesh_of(model)
    n, nt = nodes.shape[0], tri.shape[0]
    area, gx, gy, ex, ey = _geometry_terms(nodes, tri)
    cx, cy = ex.mean(axis=1), ey.mean(axis=1)
    co = model["Coefficients"]
    vals = {k: _field(co[k], cx, cy, t, k) for k in ("m", "d", "c", "a")}
    if np.any(vals["c"] <= 0):
        raise ValueError("The coefficient c must be positive")
    grad = np.einsum("ei,ej->eij", gx, gx) + np.einsum("ei,ej->eij", gy, gy)
    kloc = grad * (vals["c"] * area)[:, None, None]
    mass = (np.ones((3, 3)) + np.eye(3))[None] / 12.0 * area[:, None, None]
    rows = np.repeat(tri[:, :, None], 3, axis=2).ravel()
    cols = np.repeat(tri[:, None, :], 3, axis=1).ravel()

    def matrix(local):
        return sp.csr_matrix((local.ravel(), (rows, cols)), shape=(n, n))

    mass_unit = matrix(mass)
    result = {"K": matrix(kloc), "A": matrix(mass * vals["a"][:, None, None]),
              "M": matrix(mass * vals["m"][:, None, None]), "D": matrix(mass * vals["d"][:, None, None]),
              "F": mass_unit @ _field(co["f"], nodes[:, 0], nodes[:, 1], t, "f")}
    q_mat, g_vec = sp.lil_matrix((n, n)), np.zeros(n)
    dirichlet = {}
    present = set(int(i) for i in bids)
    for bc in model["BoundaryConditions"]:
        ids = bc["Edge"]
        if ids is not None and not set(ids) <= present:
            raise ValueError("A boundary condition refers to an edge id that is not in the mesh")
        select = np.ones(bids.size, bool) if ids is None else np.isin(bids, ids)
        edge_nodes = bedges[select]
        if bc["Type"] == "dirichlet":
            idx = np.unique(edge_nodes)
            vals_u = _field(bc["u"], nodes[idx, 0], nodes[idx, 1], t, "u")
            dirichlet.update(zip(idx.tolist(), vals_u))
        else:
            p0, p1 = nodes[edge_nodes[:, 0]], nodes[edge_nodes[:, 1]]
            mid = (p0 + p1) / 2
            length = np.linalg.norm(p1 - p0, axis=1)
            qv = _field(bc["q"], mid[:, 0], mid[:, 1], t, "q")
            gv = _field(bc["g"], mid[:, 0], mid[:, 1], t, "g")
            for (i, j), ln, qq, gg in zip(edge_nodes, length, qv, gv):
                for a, b, w in ((i, i, 2), (j, j, 2), (i, j, 1), (j, i, 1)):
                    q_mat[a, b] += qq * ln * w / 6
                g_vec[i] += gg * ln / 2
                g_vec[j] += gg * ln / 2
    result["Q"], result["G"] = q_mat.tocsr(), g_vec
    result["dirichlet"] = dirichlet
    result["m"], result["d"], result["c"] = vals["m"], vals["d"], vals["c"]
    result["nodes"], result["tri"] = nodes, tri
    return result


def assembleFEMatrices(model, *, t=0.0):
    """Assemble the finite element matrices of the model at time t.

    Returns a dict of dense arrays K (stiffness from c), A (mass from a), M (from m), D (from d), Q
    (Robin part of Neumann conditions) and vectors F (load from f) and G (Neumann flux), plus
    DirichletNodes (one-based) and DirichletValues. Mass terms are consistent mass matrices.

    Example: mats = assembleFEMatrices(generateMesh(specifyCoefficients(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), f=1), Hmax=0.5))
    """
    s = _assemble(model, vector(t, "t", size=1)[0])
    keys = sorted(s["dirichlet"])
    return {"K": s["K"].toarray(), "A": s["A"].toarray(), "M": s["M"].toarray(), "D": s["D"].toarray(),
            "Q": s["Q"].toarray(), "F": s["F"], "G": s["G"],
            "DirichletNodes": [k + 1 for k in keys], "DirichletValues": np.array([s["dirichlet"][k] for k in keys])}


def _is_zero(spec):
    return not isinstance(spec, str) and np.all(np.asarray(spec, float) == 0)


def _reduce(s, n):
    fixed = np.array(sorted(s["dirichlet"]), dtype=int)
    values = np.array([s["dirichlet"][k] for k in fixed], float)
    free = np.setdiff1d(np.arange(n), fixed)
    return free, fixed, values


def solvepde(model, tlist=None):
    """Solve the model's PDE with linear finite elements.

    Without tlist the stationary problem (K+A+Q) u = F+G is solved (m and d must be zero). With tlist
    (increasing times, the first is the initial time) a parabolic problem (m = 0, d != 0) is
    integrated by Crank-Nicolson with two implicit-Euler start steps and 20 substeps per
    interval; a hyperbolic one (m != 0) uses the average-acceleration Newmark scheme. Dirichlet
    values, f and Neumann data may depend on x, y and t. Returns a dict with NodalSolution (N, or
    N-by-len(tlist)), SolutionTimes, Mesh and the per-element c.

    Example: res = solvepde(generateMesh(applyBoundaryCondition(specifyCoefficients(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), f=1), 'dirichlet', u=0), Hmax=0.25))
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    mdl = _model(model)
    spec = mdl.get("Coefficients")
    if spec is None:
        raise ValueError("Specify coefficients with specifyCoefficients first")
    static = _is_zero(spec["m"]) and _is_zero(spec["d"])
    if tlist is None:
        if not static:
            raise ValueError("A time-dependent model needs tlist")
        s = _assemble(mdl)
        n = s["nodes"].shape[0]
        free, fixed, values = _reduce(s, n)
        system = (s["K"] + s["A"] + s["Q"]).tocsr()
        u = np.zeros(n)
        u[fixed] = values
        rhs = s["F"] + s["G"] - system @ u
        if free.size:
            u[free] = splu(system[free][:, free].tocsc()).solve(rhs[free])
        return {"NodalSolution": u, "SolutionTimes": None, "Mesh": mdl["Mesh"], "c": s["c"]}
    if static:
        raise ValueError("tlist requires a nonzero m or d coefficient")
    times = vector(tlist, "tlist")
    if times.size < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("tlist must contain at least 2 increasing times")
    s = _assemble(mdl, times[0])
    nodes = s["nodes"]
    n = nodes.shape[0]
    ic = mdl.get("InitialConditions") or {"u0": 0, "ut0": 0}
    u = _field(ic["u0"], nodes[:, 0], nodes[:, 1], times[0], "u0")
    v = _field(ic["ut0"], nodes[:, 0], nodes[:, 1], times[0], "ut0")
    hyperbolic = not _is_zero(spec["m"])
    out = np.zeros((n, times.size))
    out[:, 0] = u
    sub = 20
    for step in range(1, times.size):
        grid = np.linspace(times[step - 1], times[step], sub + 1)
        for k in range(sub):
            t0, t1 = grid[k], grid[k + 1]
            dt = t1 - t0
            s1 = _assemble(mdl, t1)
            free, fixed, values = _reduce(s1, n)
            kk = (s1["K"] + s1["A"] + s1["Q"]).tocsr()
            load1 = s1["F"] + s1["G"]
            target = np.zeros(n)
            target[fixed] = values
            if not hyperbolic:
                s0 = _assemble(mdl, t0) if k else s
                load0 = s0["F"] + s0["G"]
                theta = 1.0 if (step == 1 and k < 2) else 0.5
                left = (s1["D"] / dt + theta * kk).tocsr()
                right = s1["D"] / dt - (1 - theta) * kk
                rhs = right @ u + theta * load1 + (1 - theta) * load0
                un = target.copy()
                rest = rhs - left @ target
                un[free] = splu(left[free][:, free].tocsc()).solve(rest[free])
                u = un
            else:
                if step == 1 and k == 0:
                    acc = np.zeros(n)
                    resid = load1 - kk @ u - s1["D"] @ v
                    acc[free] = splu(s1["M"][free][:, free].tocsc()).solve(resid[free])
                beta, gamma = 0.25, 0.5
                pred_u = u + dt * v + dt * dt * (0.5 - beta) * acc
                pred_v = v + dt * (1 - gamma) * acc
                # solve for the displacement increment on the free nodes
                du = np.zeros(n)
                du_fixed = target - pred_u
                lhs_all = s1["M"] / (beta * dt * dt) + gamma / (beta * dt) * s1["D"] + kk
                rhs_all = load1 - kk @ pred_u - s1["D"] @ pred_v
                rhs_all = rhs_all - lhs_all @ np.where(np.isin(np.arange(n), fixed), du_fixed, 0.0)
                du[fixed] = du_fixed[fixed]
                du[free] = splu(lhs_all.tocsr()[free][:, free].tocsc()).solve(rhs_all[free])
                un = pred_u + du
                acc_new = (un - pred_u) / (beta * dt * dt)
                v = pred_v + gamma * dt * acc_new
                u, acc = un, acc_new
        out[:, step] = u
    return {"NodalSolution": out, "SolutionTimes": times, "Mesh": mdl["Mesh"], "c": s["c"]}


def solvepdeeig(model, evrange):
    """Solve the eigenproblem -div(c grad u) + a u = lambda d u with u = 0 on the Dirichlet nodes.

    evrange is [low, high] (high may be inf); eigenvalues in that interval are returned in ascending
    order together with the nodal eigenvectors as columns (zero on the Dirichlet nodes, normalized so
    that v' D v = 1). The coefficient d must be positive; Neumann conditions with g = 0 are natural.
    Returns (eigenvalues, eigenvectors).

    Example: lam, vec = solvepdeeig(generateMesh(applyBoundaryCondition(specifyCoefficients(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), d=1), 'dirichlet', u=0), Hmax=0.25), [0, 100])
    """
    from scipy.linalg import eigh

    rng = vector(evrange, "evrange", size=2, allow_inf=True)
    if not rng[0] < rng[1]:
        raise ValueError("evrange must be increasing")
    mdl = _model(model)
    s = _assemble(mdl)
    n = s["nodes"].shape[0]
    free, fixed, values = _reduce(s, n)
    if values.size and np.any(values != 0):
        raise ValueError("Eigenproblems require homogeneous Dirichlet values")
    if not np.any(s["d"] > 0):
        raise ValueError("The coefficient d must be positive for an eigenproblem")
    system = (s["K"] + s["A"] + s["Q"]).toarray()[np.ix_(free, free)]
    mass = s["D"].toarray()[np.ix_(free, free)]
    if free.size > 1500:
        raise ValueError("The mesh is too fine for the dense eigensolver; use a larger Hmax")
    lam, vec = eigh(system, mass)
    keep = (lam >= rng[0]) & (lam <= rng[1])
    full = np.zeros((n, int(keep.sum())))
    full[free] = vec[:, keep]
    return lam[keep], full


def _locate(nodes, tri, xq, yq):
    """Return element index (-1 outside) and barycentric weights for each query point."""
    area, gx, gy, ex, ey = _geometry_terms(nodes, tri)
    pts = np.column_stack((xq.ravel(), yq.ravel()))
    elem = np.full(pts.shape[0], -1)
    weights = np.zeros((pts.shape[0], 3))
    tol = 1e-9
    for start in range(0, pts.shape[0], 200):
        chunk = pts[start:start + 200]
        lam = np.zeros((chunk.shape[0], area.size, 3))
        for j in range(3):
            k, l = (j + 1) % 3, (j + 2) % 3
            lam[:, :, j] = (((ex[None, :, k] - chunk[:, [0]]) * (ey[None, :, l] - chunk[:, [1]])
                             - (ex[None, :, l] - chunk[:, [0]]) * (ey[None, :, k] - chunk[:, [1]]))
                            / (2 * area[None, :]))
        inside = np.all(lam >= -tol, axis=2)
        has = inside.any(axis=1)
        first = inside.argmax(axis=1)
        rows = np.flatnonzero(has)
        elem[start + rows] = first[rows]
        weights[start + rows] = lam[rows, first[rows]]
    return elem, weights


def _query(results, xq, yq):
    if not isinstance(results, dict) or "NodalSolution" not in results:
        raise ValueError("results must come from solvepde")
    nodes, tri, _, _ = _mesh_of(results)
    xs, ys = np.broadcast_arrays(real_array(xq, "xq"), real_array(yq, "yq"))
    u = np.asarray(results["NodalSolution"], float)
    return nodes, tri, xs, ys, (u.reshape(-1, 1) if u.ndim == 1 else u)


def _shape(values, xs, nt_axis):
    return values.reshape(xs.shape) if nt_axis is None else values.reshape(xs.shape + (nt_axis,))


def interpolateSolution(results, xq, yq, iT=None):
    """Interpolate the nodal solution at query points (linear within each element).

    Points outside the mesh give NaN. For a transient result every time column is returned
    (shape of xq plus a trailing time axis) unless iT selects one one-based time index.

    Example: v = interpolateSolution(solvepde(generateMesh(applyBoundaryCondition(specifyCoefficients(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), f=1), 'dirichlet', u=0), Hmax=0.25)), [0.5], [0.5])
    """
    nodes, tri, xs, ys, u = _query(results, xq, yq)
    elem, w = _locate(nodes, tri, xs, ys)
    if iT is not None:
        u = u[:, [integer(iT, 1, "iT") - 1]]
    out = np.full((elem.size, u.shape[1]), np.nan)
    ok = elem >= 0
    out[ok] = np.einsum("pj,pjt->pt", w[ok], u[tri[elem[ok]]])
    single = np.asarray(results["NodalSolution"]).ndim == 1 or iT is not None
    return _shape(out[:, 0] if single else out, xs, None if single else u.shape[1])


def _gradient(results, xq, yq, scale):
    nodes, tri, xs, ys, u = _query(results, xq, yq)
    elem, _ = _locate(nodes, tri, xs, ys)
    _, gx, gy, _, _ = _geometry_terms(nodes, tri)
    ok = elem >= 0
    factor = np.ones(elem.size)
    if scale:
        factor[ok] = np.asarray(results["c"], float)[elem[ok]]
    outs = []
    for g in (gx, gy):
        val = np.full((elem.size, u.shape[1]), np.nan)
        val[ok] = np.einsum("pj,pjt->pt", g[elem[ok]], u[tri[elem[ok]]]) * factor[ok, None]
        outs.append(val)
    single = np.asarray(results["NodalSolution"]).ndim == 1
    return tuple(_shape(v[:, 0] if single else v, xs, None if single else u.shape[1]) for v in outs)


def evaluateGradient(results, xq, yq):
    """Return the solution gradient (ux, uy) at query points; piecewise constant per element, NaN outside.

    Example: gx, gy = evaluateGradient(solvepde(generateMesh(applyBoundaryCondition(specifyCoefficients(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), f=1), 'dirichlet', u=0), Hmax=0.25)), [0.25], [0.5])
    """
    return _gradient(results, xq, yq, False)


def evaluateCGradient(results, xq, yq):
    """Return the flux c*grad(u) as (cx, cy) at query points; piecewise constant per element, NaN outside.

    Example: cx, cy = evaluateCGradient(solvepde(generateMesh(applyBoundaryCondition(specifyCoefficients(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), c=2, f=1), 'dirichlet', u=0), Hmax=0.25)), [0.25], [0.5])
    """
    return _gradient(results, xq, yq, True)


def findNodes(mesh, method, arg1=None, arg2=None, *, Edge=None):
    """Return one-based node numbers selected from a mesh (or a model/result holding one).

    method 'nearest': arg1 is a point [x, y] (or 2-by-k) - the closest node per point; 'radius': arg1
    is the centre and arg2 the radius; 'box': arg1 = [xmin, xmax], arg2 = [ymin, ymax]; 'region':
    nodes on the boundary edges listed in Edge.

    Example: ids = findNodes(generateMesh(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), Hmax=0.5), 'nearest', [0.1, 0.1])
    """
    nodes, _, bedges, bids = _mesh_of(mesh)
    kind = choice(method, ("nearest", "radius", "box", "region"), "method")
    if kind == "nearest":
        pts = real_array(arg1, "point")
        pts = pts.reshape(2, -1) if pts.ndim == 1 else pts
        if pts.shape[0] != 2:
            raise ValueError("point must be [x, y] or 2-by-k")
        dist = ((nodes[None, :, :] - pts.T[:, None, :]) ** 2).sum(axis=2)
        return dist.argmin(axis=1) + 1
    if kind == "radius":
        centre, radius = vector(arg1, "centre", size=2), vector(arg2, "radius", size=1)[0]
        return np.flatnonzero(np.linalg.norm(nodes - centre, axis=1) <= radius) + 1
    if kind == "box":
        xr, yr = vector(arg1, "xlim", size=2), vector(arg2, "ylim", size=2)
        keep = (nodes[:, 0] >= xr[0]) & (nodes[:, 0] <= xr[1]) & (nodes[:, 1] >= yr[0]) & (nodes[:, 1] <= yr[1])
        return np.flatnonzero(keep) + 1
    if Edge is None:
        raise ValueError("method 'region' needs Edge")
    ids = [integer(i, 1, "Edge") for i in np.ravel(Edge)]
    return np.unique(bedges[np.isin(bids, ids)]) + 1


def findElements(mesh, method, arg1=None, arg2=None):
    """Return one-based element numbers selected from a mesh (or a model/result holding one).

    method 'nearest': element whose centroid is closest to the point arg1; 'radius' and 'box' (same
    arguments as findNodes): elements with at least one node inside; 'attached': elements that
    contain any of the node numbers in arg1.

    Example: ids = findElements(generateMesh(geometryFromEdges(createpde(), pderect([0, 1, 0, 1])), Hmax=0.5), 'radius', [0, 0], 0.3)
    """
    nodes, tri, _, _ = _mesh_of(mesh)
    kind = choice(method, ("nearest", "radius", "box", "attached"), "method")
    if kind == "nearest":
        pts = real_array(arg1, "point")
        pts = pts.reshape(2, -1) if pts.ndim == 1 else pts
        centroids = nodes[tri].mean(axis=1)
        return ((centroids[None] - pts.T[:, None, :]) ** 2).sum(axis=2).argmin(axis=1) + 1
    if kind == "attached":
        ids = np.asarray(vector(arg1, "node numbers"), int) - 1
        return np.flatnonzero(np.isin(tri, ids).any(axis=1)) + 1
    inside = np.zeros(nodes.shape[0], bool)
    inside[findNodes(mesh, kind, arg1, arg2) - 1] = True
    return np.flatnonzero(inside[tri].any(axis=1)) + 1
