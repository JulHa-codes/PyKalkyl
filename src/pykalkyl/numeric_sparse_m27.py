"""Sparse preprocessing, incomplete factors, orderings, and reusable solves."""

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import csgraph, linalg as spla

from .catalog import _integer
from .matrix_functions_m23 import _finite_matrix
from .numeric_sets_m27 import _real_scalar
from .sparse_m24 import _clean
from .statistical_learning import _outputs


def _matrix(value, square=True):
    a = _clean(value)
    if not np.isfinite(a.data).all() or (square and a.shape[0] != a.shape[1]):
        raise ValueError("Finite matrix is required" + (" with equal dimensions" if square else ""))
    return a.astype(np.result_type(a.dtype, float))


def _p_matrix(p):
    n = len(p)
    return sparse.csc_matrix((np.ones(n), (np.arange(n), p)), shape=(n, n))


def equilibrate(a, outputForm="matrix"):
    """Match a nonzero diagonal and scale rows and columns to unit diagonal magnitude.

    Returns permutation P and diagonal factors R and C for R*P*A*C. Use
    'vector' for one-based row IDs and scaling column vectors.

    Example: equilibrate([[0, 200], [3, 0.5]], "vector")
    """
    values = _matrix(a)
    n = values.shape[0]
    coo = values.tocoo()
    if n == 0:
        empty = np.empty((0, 1)) if outputForm == "vector" else sparse.csc_matrix((0, 0))
        return empty, empty.copy(), empty.copy()
    logs = np.log(np.abs(coo.data))
    if not logs.size:
        raise ValueError("Matrix has no structural nonzero diagonal")
    weights = sparse.csr_matrix((logs - logs.max() - 1, (coo.row, coo.col)), shape=values.shape)
    rind, cind = csgraph.min_weight_full_bipartite_matching(weights, maximize=True)
    order = rind[np.argsort(cind)]
    matrix = values[order, :].tocoo()
    diag = np.log(np.abs(matrix.diagonal()))
    constraints = diag[matrix.row] - np.log(np.abs(matrix.data))
    shifts = np.zeros(n)
    for _ in range(n):
        update = shifts.copy()
        np.minimum.at(update, matrix.col, shifts[matrix.row] + constraints)
        if np.max(np.abs(update - shifts)) < 1e-12:
            shifts = update
            break
        shifts = update
    # Multiplying C by a scalar and dividing R by it preserves the scaling.
    shifts -= (shifts.max() + shifts.min()) / 2
    with np.errstate(over="ignore", under="ignore"):
        col = np.exp(shifts)
        row = np.exp(-diag - shifts)
    if not np.all(np.isfinite(row) & np.isfinite(col) & (row > 0) & (col > 0)):
        raise ValueError("Scaling factors exceed floating-point range")
    if outputForm == "vector":
        return (order + 1)[:, None], row[:, None], col[:, None]
    if outputForm != "matrix":
        raise ValueError("Use matrix or vector output")
    return _p_matrix(order), sparse.diags(row, format="csc"), sparse.diags(col, format="csc")


def decomposition(a, type="auto", *, rhs=None):
    """Prepare a reusable dense LU, Cholesky, QR, diagonal, or triangular solve.

    With rhs, return the solution. A returned model can be used as the first
    argument with another rhs. Square LU/Cholesky and tall full-rank QR are supported.

    Example: decomposition(decomposition([[4, 1], [1, 3]], "chol"), rhs=[1, 2])
    """
    if isinstance(a, dict):
        if a.get("type") != "decomposition" or rhs is None:
            raise ValueError("A decomposition structure requires rhs for solving")
        if not {"rows", "columns", "solver", "factor"}.issubset(a):
            raise ValueError("The decomposition structure is incomplete")
        model = a
    else:
        values = _finite_matrix(a, square=False)
        rows, cols = values.shape
        if not rows or not cols:
            raise ValueError("Nonempty coefficient matrix is required")
        if type == "auto":
            type = "lu" if rows == cols else "qr"
        model = {"type": "decomposition", "solver": type, "rows": rows, "columns": cols}
        if type == "lu" and rows == cols:
            if np.linalg.matrix_rank(values) != cols:
                raise ValueError("LU requires a nonsingular matrix")
            model["factor"], model["pivots"] = linalg.lu_factor(values)
        elif type == "chol" and rows == cols:
            if not np.allclose(values, values.conj().T, rtol=1e-10, atol=0):
                raise ValueError("Cholesky requires a Hermitian matrix")
            model["factor"] = linalg.cholesky(values, lower=True)
        elif type == "qr" and rows >= cols:
            if np.linalg.matrix_rank(values) != cols:
                raise ValueError("QR requires full column rank")
            model["q"], model["factor"] = linalg.qr(values, mode="economic")
        elif type in ("lower", "upper", "triangular", "diagonal") and rows == cols:
            lower = np.array_equal(values, np.tril(values))
            upper = np.array_equal(values, np.triu(values))
            if type == "lower" and not lower or type == "upper" and not upper or type == "diagonal" and not (lower and upper) or not (lower or upper):
                raise ValueError("The structure does not match the requested triangular form")
            if np.any(values.diagonal() == 0):
                raise ValueError("The factor has a zero diagonal")
            model["factor"], model["lower"] = values, lower
        else:
            raise ValueError("Use a supported factorization for the given matrix shape")
        if rhs is None:
            return model
    b = np.asarray(rhs)
    rows = _integer(model["rows"], 1, "rows")
    cols = _integer(model["columns"], 1, "columns")
    fact = np.asarray(model["factor"])
    if b.ndim not in (1, 2) or b.shape[0] != rows or not np.isfinite(b).all():
        raise ValueError("Right-hand side rows must match the factorization")
    solver = model["solver"]
    if solver == "lu":
        pivots = np.asarray(model.get("pivots"))
        if (rows != cols or fact.shape != (rows, cols) or pivots.shape != (rows,)
                or pivots.dtype.kind not in "iu"
                or np.any((pivots < np.arange(rows)) | (pivots >= rows))):
            raise ValueError("Invalid LU factor or pivot vector")
        return linalg.lu_solve((fact, pivots.astype(np.intc)), b)
    if solver == "chol":
        if rows != cols or fact.shape != (rows, cols):
            raise ValueError("Invalid Cholesky factor")
        return linalg.cho_solve((fact, True), b)
    if solver == "qr":
        q = np.asarray(model.get("q"))
        if q.shape != (rows, cols) or fact.shape != (cols, cols):
            raise ValueError("Invalid QR factors")
        return linalg.solve_triangular(fact, q.conj().T @ b)
    if (solver not in ("lower", "upper", "triangular", "diagonal") or fact.shape != (rows, cols)
            or rows != cols or not isinstance(model.get("lower"), (bool, np.bool_))):
        raise ValueError("Invalid triangular factor")
    return linalg.solve_triangular(fact, b, lower=bool(model["lower"]))


def colamd(s):
    """Get a COLAMD column ordering from SuperLU for a nonsingular square matrix.

    Example: colamd(sparse([[1, 0, 2], [2, 3, 0], [0, 1, 4]]))
    """
    a = _matrix(s)
    if a.shape[1] == 0:
        return np.empty(0, dtype=int)
    try:
        lu = spla.splu(a, permc_spec="COLAMD", options={"Equil": False})
    except RuntimeError as exc:
        raise ValueError("COLAMD requires a numerically nonsingular square matrix in this form") from exc
    return np.argsort(lu.perm_c) + 1


def _cholesky_pattern(a, mode):
    values = _matrix(a, square=mode not in ("col", "row")).astype(bool)
    if mode in ("sym", "lo"):
        values = sparse.triu(values, k=1, format="csr") if mode == "sym" else sparse.tril(values, k=-1, format="csr").T
        return (values + values.T).tocsr()
    if mode == "col":
        return (values.T @ values).tocsr()
    if mode == "row":
        return (values @ values.T).tocsr()
    raise ValueError("Choose sym, lo, col, or row")


def _symbolic(a, mode):
    graph = _cholesky_pattern(a, mode)
    n = graph.shape[0]
    adjacency = [set(graph.indices[graph.indptr[i]:graph.indptr[i + 1]]) for i in range(n)]
    parent = np.full(n, -1, dtype=int)
    columns = []
    heights = np.ones(n, dtype=int)
    for i, neighbors in enumerate(adjacency):
        later = sorted(j for j in neighbors if j > i)
        columns.append([i, *later])
        if later:
            j = later[0]
            parent[i] = j
            heights[j] = max(heights[j], heights[i] + 1)
            pending = set(later)
            for j in later:
                adjacency[j].update(pending)
        adjacency[i].clear()
    child = [[] for _ in range(n)]
    roots = []
    for j, i in enumerate(parent):
        (roots if i < 0 else child[i]).append(j)
    post = []
    marked = [(i, False) for i in roots[::-1]]
    while marked:
        node, done = marked.pop()
        if done:
            post.append(node + 1)
        else:
            marked.append((node, True))
            marked.extend((i, False) for i in child[node][::-1])
    return columns, int(heights.max(initial=0)), parent + 1, np.asarray(post, dtype=int)


def etree(a, type="sym", *, nargout=1):
    """Compute elimination parents and optional postorder from a sparse Cholesky pattern.

    Supports the upper or lower symmetric triangle and column/row normal equations.

    Example: etree(sparse([[3, 1, 0], [1, 3, 1], [0, 1, 3]]), nargout=2)
    """
    _, _, parent, post = _symbolic(a, type)
    return _outputs(nargout, parent, post)


def symbfact(a, type="sym", triangle="upper", *, nargout=1):
    """Analyze Cholesky fill-in without computing numerical factors.

    Optional outputs return tree height, parents, postorder, and a 0-1 triangular factor pattern.

    Example: symbfact(sparse([[3, 1, 1], [1, 3, 0], [1, 0, 3]]), nargout=5)
    """
    if triangle not in ("upper", "lower"):
        raise ValueError("Choose upper or lower factor pattern")
    columns, height, parent, post = _symbolic(a, type)
    counts = np.array([len(row) for row in columns])
    n = len(counts)
    pattern = None
    if nargout == 5:
        rows = np.repeat(np.arange(n), counts.astype(int))
        cols = np.array([j for later in columns for j in later], dtype=int)
        pattern = sparse.csc_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n))
        if triangle == "lower":
            pattern = pattern.T.tocsc()
    return _outputs(nargout, counts, height, parent, post, pattern)


def _options(options, keys):
    options = {} if options is None else options
    if not isinstance(options, dict) or options.keys() - keys:
        raise ValueError("Unsupported incomplete factorization option")
    if options.get("type", "nofill") != "nofill":
        raise ValueError("This incomplete factorization supports type='nofill'")
    return options


def _sparse_rows(rows, dtype):
    n = len(rows)
    count = sum(len(values) for values in rows)
    i = np.fromiter((k for k, values in enumerate(rows) for _ in values), count=count, dtype=int)
    j = np.fromiter((k for values in rows for k in values), count=count, dtype=int)
    vals = np.fromiter((v for values in rows for v in values.values()), count=count, dtype=dtype)
    out = sparse.csc_matrix((vals, (i, j)), shape=(n, n))
    out.eliminate_zeros()
    return out


def ichol(a, options=None):
    """Compute a zero-fill incomplete Cholesky factor of a Hermitian triangle.

    The optional options structure accepts diagcomp and shape='lower' or 'upper'.

    Example: ichol(sparse([[4, -1, 0], [-1, 4, -1], [0, -1, 4]]))
    """
    options = _options(options, {"type", "diagcomp", "shape"})
    compensation = _real_scalar(options.get("diagcomp", 0), "diagonal compensation")
    shape = options.get("shape", "lower")
    if compensation < 0 or shape not in ("lower", "upper"):
        raise ValueError("Use a nonnegative diagonal compensation and lower or upper storage")
    values = _matrix(a)
    if shape == "upper":
        values = values.conj().T
    values = sparse.tril(values, format="csr")
    rows = []
    for i in range(values.shape[0]):
        indices = slice(values.indptr[i], values.indptr[i + 1])
        row = {}
        diag = 0
        for j, value in zip(values.indices[indices], values.data[indices]):
            if i == j:
                diag = value
            else:
                overlap = sum(v * rows[j].get(k, 0).conjugate() for k, v in row.items())
                row[j] = (value - overlap) / rows[j][j]
        remaining = diag.real * (1 + compensation) - sum(abs(v)**2 for v in row.values())
        if diag.imag != 0 or remaining <= 0 or not np.isfinite(remaining):
            raise ValueError("Incomplete Cholesky encountered a nonpositive pivot")
        row[i] = np.sqrt(remaining)
        rows.append(row)
    lower = _sparse_rows(rows, values.dtype)
    return lower if shape == "lower" else lower.conj().T.tocsc()


def ilu(a, options=None, *, nargout=2):
    """Compute ILU(0) factors using Doolittle elimination without fill or pivoting.

    One output combines the factors. The third output is the identity permutation.

    Example: ilu(sparse([[4, 1, 0], [2, 5, 3], [0, 2, 4]]), nargout=2)
    """
    _options(options, {"type"})
    values = _matrix(a).tocsr()
    lowers, uppers = [], []
    for i in range(values.shape[0]):
        selection = slice(values.indptr[i], values.indptr[i + 1])
        current = dict(zip(values.indices[selection], values.data[selection]))
        lower = {}
        for j in sorted(k for k in current if k < i):
            factor = current[j] / uppers[j][j]
            lower[j] = factor
            for k, v in uppers[j].items():
                if k > j and k in current:
                    current[k] -= factor * v
        upper = {j: v for j, v in current.items() if j >= i}
        if upper.get(i, 0) == 0 or not np.isfinite(upper[i]):
            raise ValueError("Incomplete LU encountered a zero or invalid pivot")
        lower[i] = 1
        lowers.append(lower)
        uppers.append(upper)
    low, high = (_sparse_rows(x, values.dtype) for x in (lowers, uppers))
    unit = sparse.eye(values.shape[0], format="csc")
    return low + high - unit if nargout == 1 else _outputs(nargout, low, high, unit)


def dissect(a):
    """Construct a nested-dissection permutation using spectral graph separators.

    Example: dissect(sparse([[2, 1, 0], [1, 2, 1], [0, 1, 2]]))
    """
    pattern = _matrix(a)
    graph = (pattern.astype(bool) + pattern.T.astype(bool)).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()

    def visit(indices):
        m = len(indices)
        if m <= 2:
            return list(indices)
        block = graph[indices, :][:, indices]
        count, membership = csgraph.connected_components(block)
        if count > 1:
            return [i for group in range(count) for i in visit(indices[membership == group])]
        lap = csgraph.laplacian(block.astype(float))
        if m <= 64:
            split = linalg.eigh(lap.toarray(), subset_by_index=(1, 1))[1][:, 0]
        else:
            split = spla.eigsh(lap, k=2, which="SM", v0=np.arange(1., m + 1))[1][:, 1]
        order = np.argsort(split, kind="stable")
        left, right = order[:m // 2], order[m // 2:]
        crossing = block[left, :][:, right].tocoo()
        a_boundary, b_boundary = np.unique(crossing.row), np.unique(crossing.col)
        if len(a_boundary) <= len(b_boundary):
            sep, left = left[a_boundary], np.delete(left, a_boundary)
        else:
            sep, right = right[b_boundary], np.delete(right, b_boundary)
        return [*visit(indices[left]), *visit(indices[right]), *indices[sep]]

    return np.array(visit(np.arange(graph.shape[0])), dtype=int) + 1


def _reach(graph, sources):
    found = np.zeros(graph.shape[0], dtype=bool)
    pending = list(sources)
    found[pending] = True
    while pending:
        i = pending.pop()
        for j in graph.indices[graph.indptr[i]:graph.indptr[i + 1]]:
            if not found[j]:
                found[j] = True
                pending.append(j)
    return found


def _scc_order(graph):
    count, labels = csgraph.connected_components(graph, directed=True, connection="strong")
    rows, cols = graph.nonzero()
    edges = { (labels[i], labels[j]) for i, j in zip(rows, cols) if labels[i] != labels[j] }
    indegrees = np.zeros(count, dtype=int)
    adjacent = [[] for _ in range(count)]
    for i, j in sorted(edges):
        adjacent[i].append(j)
        indegrees[j] += 1
    ready = [i for i in range(count) if indegrees[i] == 0]
    result = []
    for i in ready:
        result.append(np.flatnonzero(labels == i))
        for j in adjacent[i]:
            indegrees[j] -= 1
            if indegrees[j] == 0:
                ready.append(j)
    return result


def dmperm(a, *, nargout=1):
    """Return a maximum transversal or a Dulmage–Mendelsohn decomposition.

    Multi-output form returns block-triangular row/column permutations and
    one-based boundaries for fine and coarse blocks.

    Example: dmperm(sparse([[0, 2, 0], [3, 0, 1], [0, 0, 4]]), nargout=4)
    """
    matrix = _matrix(a, square=False).astype(bool).tocsr()
    m, n = matrix.shape
    match = csgraph.maximum_bipartite_matching(matrix, perm_type="row")
    if nargout == 1:
        return match + 1
    reverse = np.full(m, -1, dtype=int)
    paired = np.flatnonzero(match >= 0)
    reverse[match[paired]] = paired
    unmatched_c = np.flatnonzero(match < 0)
    unmatched_r = np.flatnonzero(reverse < 0)
    rids, cids = matrix.nonzero()
    # Unmatched edges go from columns to rows. Only matched edges lead back.
    rr = np.r_[cids, n + match[paired]]
    cc = np.r_[n + rids, paired]
    graph = sparse.csr_matrix((np.ones(len(rr), dtype=bool), (rr, cc)), shape=(m + n, m + n))
    under = _reach(graph, unmatched_c)[:n]
    over = _reach(graph.T.tocsr(), n + unmatched_r)[:n]
    c2, c3, c4 = paired[under[paired]], paired[~(under | over)[paired]], paired[over[paired]]
    r1, r2, r3 = (match[cs] for cs in (c2, c3, c4))
    sub = matrix[r2, :][:, c3]
    groups = _scc_order(sub)
    block_columns = [unmatched_c.size + c2.size, *[len(g) for g in groups], c4.size]
    block_rows = [r1.size, *[len(g) for g in groups], r3.size + unmatched_r.size]
    use = [(i, j) for i, j in zip(block_rows, block_columns) if i or j]
    r = 1 + np.r_[0, np.cumsum([i for i, _ in use], dtype=int)]
    s = 1 + np.r_[0, np.cumsum([j for _, j in use], dtype=int)]
    fine = np.concatenate(groups) if groups else np.empty(0, dtype=int)
    p = np.r_[r1, r2[fine], r3, unmatched_r] + 1
    q = np.r_[unmatched_c, c2, c3[fine], c4] + 1
    coarse_c = 1 + np.r_[0, np.cumsum([unmatched_c.size, c2.size, c3.size, c4.size])]
    coarse_r = 1 + np.r_[0, np.cumsum([r1.size, r2.size, r3.size, unmatched_r.size])]
    return _outputs(nargout, p, q, r, s, coarse_c, coarse_r)


def sprandsym(n, density=None, *, seed=None):
    """Generate a sparse symmetric matrix with normal nonzeros at about the given density.

    Instead of size/density, supply a matrix whose symmetrized structural pattern is reused.

    Example: sprandsym(5, 0.4, seed=17)
    """
    rng = np.random.default_rng(seed)
    if density is None:
        matrix = _matrix(n).astype(bool)
        n = matrix.shape[0]
        p = sparse.triu(matrix + matrix.T, format="coo")
        i, j = p.row, p.col
    else:
        n = _integer(n, 0, "size")
        fraction = _real_scalar(density, "density")
        if not 0 <= fraction <= 1:
            raise ValueError("Density must lie between zero and one")
        total = n * (n + 1) // 2
        index = rng.choice(total, round(total * fraction), replace=False, shuffle=False)
        j = np.floor((np.sqrt(8.0 * index + 1) - 1) / 2).astype(int)
        i = index - j * (j + 1) // 2
    values = rng.standard_normal(len(i))
    upper = sparse.csc_matrix((values, (i, j)), shape=(n, n))
    return upper + sparse.triu(upper, k=1).T
