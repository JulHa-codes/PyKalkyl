"""Sparse matrix construction, structural analysis and storage helpers."""

import numpy as np
from scipy import sparse as _sp

from .array_tools import _entries, _signed_integer
from .catalog import _integer


def _matrix(a):
    if _sp.issparse(a):
        if a.ndim != 2:
            raise ValueError("Two-dimensional sparse matrix is required")
        return a
    array = np.atleast_2d(a)
    if array.ndim != 2 or array.dtype.kind not in "biufc":
        raise ValueError("Two-dimensional numeric matrix is required")
    return array


def _clean(a):
    result = _sp.csc_matrix(_matrix(a), copy=True)
    result.sum_duplicates()
    result.sort_indices()
    result.eliminate_zeros()
    return result


def _type(name):
    if name not in {"double", "single", "logical", "complex128", "complex64"}:
        raise ValueError("Choose double, single or logical storage, or its complex floating counterpart")
    return {"double": "float64", "single": "float32", "logical": "bool"}.get(name, name)


def _reserve(a, capacity):
    if capacity > a.nnz:
        # SciPy compressed matrices store the entry count in indptr, independently
        # of the physical size of their value and index buffers.
        values = np.zeros(capacity, dtype=a.dtype)
        indices = np.zeros(capacity, dtype=a.indices.dtype)
        values[:a.nnz], indices[:a.nnz] = a.data[:a.nnz], a.indices[:a.nnz]
        a.data, a.indices = values, indices
    return a


def _sparse_indices(axis, label):
    return np.array([_integer(value, 1, label) - 1 for value in _entries(axis, label)], dtype=np.int64)


def sparse(*args):
    """Create a sparse matrix from dense data, (m,n), or 1-based (i,j,v[,m,n[,nz]]).

    Repeated coordinates are summed for numeric data and combined with OR for logical data.

    Example: sparse([1, 2, 2], [1, 1, 2], [5, 3, 7], 2, 3)
    """
    if len(args) == 1:
        a = _clean(args[0])
        return a.astype(float) if a.dtype.kind in "iu" else a
    if len(args) in {2, 3} and (len(args) == 2 or isinstance(args[2], str)):
        m, n = (_integer(v, 0, "Matrix size") for v in args[:2])
        return _sp.csc_matrix((m, n), dtype=_type(args[2]) if len(args) == 3 else float)
    if len(args) not in {3, 5, 6}:
        raise TypeError("Supply A, (m,n), (i,j,v), (i,j,v,m,n) or (i,j,v,m,n,nz)")
    row, col = (_sparse_indices(v, label) for v, label in zip(args[:2], ("Row", "Column")))
    values = _entries(args[2], "Values")
    if values.dtype.kind not in "biufc":
        raise TypeError("Sparse values must be numeric")
    if values.dtype.kind in "iu":
        values = values.astype(float)
    lengths = {len(a) for a in (row, col, values)} - {1}
    if len(lengths) > 1:
        raise ValueError("Index and value lengths must match or be scalar")
    count = next(iter(lengths), 1)
    row, col, values = [np.broadcast_to(a, (count,)) for a in (row, col, values)]
    inferred = (int(row.max(initial=-1)) + 1, int(col.max(initial=-1)) + 1)
    shape = tuple(_integer(v, 0, "Matrix size") for v in args[3:5]) if len(args) >= 5 else inferred
    if any(limit < actual for limit, actual in zip(shape, inferred)):
        raise ValueError("A coordinate is outside the specified matrix size")
    out = _clean(_sp.csc_matrix((values, (row, col)), shape=shape))
    return _reserve(out, _integer(args[5], 0, "Capacity")) if len(args) == 6 else out


def full(s):
    """Return a dense copy of a sparse matrix, or pass through dense data.

    Example: full(sparse([[1, 0], [0, 2]]))
    """
    matrix = _matrix(s)
    return matrix.toarray() if _sp.issparse(matrix) else np.asarray(s)


def issparse(s):
    """Test whether a value uses SciPy sparse storage.

    Example: issparse(sparse([[1, 0], [0, 2]]))
    """
    return _sp.issparse(s)


def speye(n, m=None, typename="double"):
    """Create a square or rectangular sparse identity, optionally in single or logical storage.

    Example: speye(3, 4)
    """
    if isinstance(m, str):
        m, typename = None, m
    if m is None and np.ndim(n) > 0:
        n, m = _entries(n, "Size")
    rows = _integer(n, 0, "Rows")
    columns = rows if m is None else _integer(m, 0, "Columns")
    return _sp.eye(rows, columns, dtype=_type(typename), format="csc")


def spalloc(m, n, nz, typename="double"):
    """Create an empty sparse matrix with an initial value/index buffer capacity.

    Example: spalloc(4, 6, 12)
    """
    shape = _integer(m, 0, "Rows"), _integer(n, 0, "Columns")
    return _reserve(_sp.csc_matrix(shape, dtype=_type(typename)), _integer(nz, 0, "Capacity"))


def nzmax(s):
    """Return the sparse entry buffer capacity, with a minimum of one.

    Example: nzmax(spalloc(3, 5, 8))
    """
    if not _sp.issparse(s):
        raise TypeError("nzmax requires a sparse matrix")
    return max(1, len(s.data) if s.format in {"csc", "csr"} else s.nnz)


def _diagonal_positions(shape, offset):
    m, n = shape
    start = max(0, -offset)
    length = max(0, min(m - start, n - start - offset))
    row = np.arange(start, start + length)
    col = row + offset
    return row, col, col if m >= n else row


def spdiags(b, d=None, *shape, nargout=1):
    """Extract diagonals or create/replace sparse diagonals from columns of B.

    Use spdiags(A[,d]), spdiags(B,d,m,n), or spdiags(B,d,A). Offsets follow
    diag conventions. For extraction set nargout=2 to receive the offsets.

    Example: spdiags([[1, 2], [3, 4], [5, 6]], [0, 1], 3, 3)
    """
    if nargout not in {1, 2}:
        raise ValueError("spdiags returns up to two outputs")
    offsets = None if d is None else [_signed_integer(x, "Diagonal") for x in _entries(d, "Diagonals")]
    if not shape:
        a = _clean(b)
        if offsets is None:
            rows, cols = a.nonzero()
            offsets = np.unique(cols - rows)
        bands = np.zeros((min(a.shape), len(offsets)), dtype=a.dtype)
        for j, offset in enumerate(offsets):
            _, _, positions = _diagonal_positions(a.shape, offset)
            if positions.size:
                bands[positions, j] = a.diagonal(offset)
        return bands if nargout == 1 else (bands, np.asarray(offsets, dtype=int))
    if offsets is None or len(set(offsets)) != len(offsets) or nargout != 1:
        raise ValueError("Supply unique diagonal offsets and select one output for construction")
    if len(shape) == 1:
        base = _clean(shape[0]).tocoo()
        dimensions = base.shape
    elif len(shape) == 2:
        base = None
        dimensions = tuple(_integer(n, 0, "Matrix size") for n in shape)
    else:
        raise TypeError("Supply an existing matrix or two dimensions")
    columns = full(b)
    if np.ndim(columns) == 0:
        columns = np.full((min(dimensions), len(offsets)), columns)
    elif columns.ndim == 1:
        columns = columns[:, None] if len(offsets) == 1 else columns[None, :]
    if columns.shape[0] < min(dimensions) or columns.shape[1] != len(offsets):
        raise ValueError("Supply one coefficient column per diagonal with at least min(m,n) rows")
    rows, cols, values = [], [], []
    if base is not None:
        keep = ~np.isin(base.col - base.row, offsets)
        rows.append(base.row[keep])
        cols.append(base.col[keep])
        values.append(base.data[keep])
    for j, offset in enumerate(offsets):
        row, col, positions = _diagonal_positions(dimensions, offset)
        rows.append(row)
        cols.append(col)
        values.append(columns[positions, j])
    if not values:
        return sparse(*dimensions)
    return sparse(np.concatenate(rows) + 1, np.concatenate(cols) + 1, np.concatenate(values), *dimensions)


def spconvert(d):
    """Convert 1-based [row, column, real, optional imaginary] triplets to sparse storage.

    Include a zero-valued coordinate to set a dimension when required.

    Example: spconvert([[1, 1, 3], [2, 4, 0]])
    """
    if _sp.issparse(d):
        return d
    array = np.asarray(d)
    if array.ndim != 2 or array.shape[1] not in {3, 4} or array.dtype.kind not in "iuf":
        raise ValueError("Supply a real matrix with three or four columns")
    values = array[:, 2] if array.shape[1] == 3 else array[:, 2] + 1j * array[:, 3]
    return sparse(array[:, 0], array[:, 1], values)


def spones(s):
    """Replace every nonzero with one and preserve the sparse pattern.

    Example: spones([[9, 0], [0, -2]])
    """
    result = _clean(s)
    result.data = np.ones(result.nnz, dtype=float)
    return result


def spfun(func, s):
    """Evaluate a callable or a named NumPy function on the stored nonzero values.

    Names accepted in sessions and MCP are abs, exp, log, sin, cos and sqrt.

    Example: spfun('exp', sparse([[0, 1], [2, 0]]))
    """
    names = {"abs": np.abs, "exp": np.exp, "log": np.emath.log, "sin": np.sin,
             "cos": np.cos, "sqrt": np.emath.sqrt}
    if isinstance(func, str):
        func = names.get(func)
    if not callable(func):
        raise ValueError("Supply a callable or supported function name")
    result = _clean(s)
    values = np.asarray(func(result.data))
    if values.shape != result.data.shape or values.dtype.kind not in "biufc":
        raise ValueError("The function must return one numeric value per nonzero entry")
    result.data = values
    result.eliminate_zeros()
    return result


def sprank(a):
    """Return the structural rank from the nonzero pattern.

    Example: sprank(sparse([[1, 1, 0], [1, 1, 0], [0, 0, 0]]))
    """
    return _sp.csgraph.structural_rank(_clean(a))


def symrcm(s):
    """Return a 1-based reverse Cuthill-McKee permutation for the symmetrized pattern.

    Example: symrcm(sparse([[1, 0, 1], [0, 1, 0], [1, 0, 1]]))
    """
    graph = _clean(s)
    if graph.shape[0] != graph.shape[1]:
        raise ValueError("Reverse Cuthill-McKee ordering requires a square matrix")
    if not graph.shape[0]:
        return np.empty(0, dtype=int)
    graph.data = np.ones(graph.nnz, dtype=bool)
    return _sp.csgraph.reverse_cuthill_mckee(graph) + 1


def colperm(s):
    """Return 1-based column indices in increasing order of their nonzero counts.

    Example: colperm(sparse([[1, 0, 1], [0, 0, 3]]))
    """
    return np.argsort(np.diff(_clean(s).indptr), kind="stable") + 1


def normest(s, tol=1e-6, *, nargout=1):
    """Estimate the spectral norm by power iteration, optionally returning its step count.

    Example: normest(sparse([[1, 0], [0, 4]]), nargout=2)
    """
    matrix = _matrix(s)
    if not np.isfinite(tol) or tol <= 0 or nargout not in {1, 2}:
        raise ValueError("Use a positive tolerance and one or two outputs")
    estimate, count, v = 0.0, 0, np.asarray(np.abs(matrix).sum(axis=0)).ravel()
    if np.any(v):
        if not np.isfinite(v).all():
            raise ValueError("Input matrix must be finite")
        v = v / np.linalg.norm(v)
        adjoint = matrix.conj().T
        for count in range(1, 10001):
            u = matrix @ v
            if not np.any(u):
                # The sum-based starting vector can lie in the null space.
                v = np.zeros_like(v)
                v[np.argmax(np.asarray(np.abs(matrix).sum(axis=0)).ravel())] = 1
                u = matrix @ v
            v = adjoint @ (u / np.linalg.norm(u))
            new = np.linalg.norm(v)
            if abs(estimate - new) <= tol * new:
                estimate = new
                break
            estimate, v = new, v / new
    return estimate if nargout == 1 else (estimate, count)


def spaugment(a, c=None):
    """Form the sparse block system [[c*I,A],[A^H,0]] for least squares.

    Example: spaugment(sparse([[1, 2], [0, 3], [0, 0]]), 2)
    """
    a = _clean(a)
    m, n = a.shape
    if c is None:
        c = np.max(np.abs(a.data), initial=0) / 1000
    if np.ndim(c) != 0 or not np.isfinite(c):
        raise ValueError("Scaling factor must be a finite scalar")
    return _sp.bmat([[c * speye(m), a], [a.conj().T, sparse(n, n)]], format="csc")


def sparse_payload(value):
    """Get the portable 1-based coordinate representation used by MCP."""
    matrix = _clean(value).tocoo()
    return {
        "shape": list(matrix.shape), "rows": matrix.row + 1, "columns": matrix.col + 1,
        "values": matrix.data, "dtype": matrix.dtype.name, "capacity": nzmax(value),
    }


def sparse_from_payload(payload):
    """Rebuild a sparse matrix from its portable coordinate representation."""
    fields = {"shape", "rows", "columns", "values", "dtype", "capacity"}
    if not isinstance(payload, dict) or payload.keys() != fields or len(payload["shape"]) != 2:
        raise ValueError("Invalid sparse matrix representation")
    name = payload["dtype"]
    if name not in {"float64", "float32", "complex128", "complex64", "bool"}:
        raise ValueError("Invalid sparse matrix storage type")
    values = np.asarray(payload["values"], dtype=name)
    return sparse(payload["rows"], payload["columns"], values, *payload["shape"], payload["capacity"])
