"""Dense matrix factorizations, ranks, norms and basic vector operations."""

import numpy as np
from scipy import linalg

from .array_tools import _array, _signed_integer, isvector
from .catalog import _integer, _reduce, _working_array


def _matrix(a, *, square=False):
    value = _array(a)
    if value.ndim > 2:
        if any(dimension != 1 for dimension in value.shape[2:]):
            raise ValueError("Two-dimensional matrix is required")
        value = value.reshape(value.shape[:2])
    if square and value.shape[0] != value.shape[1]:
        raise ValueError("Square matrix is required")
    return value


def _floating_matrix(a, *, square=False):
    value = _matrix(a, square=square)
    if value.dtype.kind not in "buifc":
        raise TypeError("Numeric matrix is required")
    dtype = np.float64 if value.dtype.kind in "bui" else np.result_type(value.dtype, np.float32)
    return value.astype(dtype, copy=False)


def _tolerance(tol, default):
    if tol is None:
        return default
    value = np.asarray(tol)
    if value.ndim != 0 or value.dtype.kind not in "uif" or not np.isfinite(value) or value < 0:
        raise ValueError("Tolerance must be a finite nonnegative real scalar")
    return value.item()


def _numerical_rank(matrix, singular_values, tol):
    scale = singular_values[0] if singular_values.size else singular_values.dtype.type(0)
    if scale == np.finfo(scale.dtype).max:
        spacing = scale - np.nextafter(scale, singular_values.dtype.type(0))
    else:
        spacing = np.spacing(scale)
    default = max(matrix.shape) * spacing
    return int(np.count_nonzero(singular_values > _tolerance(tol, default)))


def chol(a, triangle="upper", *, nargout=1):
    """Cholesky factor from the selected triangle of a dense square matrix.

    Choose 'upper' for R.H @ R or 'lower' for R @ R.H. Use nargout=2 for
    the factor of the successful leading block and the 1-based failed pivot (zero on success).

    Example: chol([[4, 2], [2, 5]], nargout=2)
    """
    matrix = _floating_matrix(a, square=True)
    if triangle not in ("upper", "lower") or nargout not in (1, 2):
        raise ValueError("Choose 'upper' or 'lower' and request one or two outputs")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Cholesky factorization requires a finite matrix")
    if matrix.size:
        potrf = linalg.get_lapack_funcs("potrf", (matrix,))
        factor, flag = potrf(matrix, lower=triangle == "lower", clean=True)
        if flag > 0:
            if nargout == 1:
                raise np.linalg.LinAlgError("The matrix has no Cholesky factor because it is not positive definite")
            factor = factor[:flag - 1, :flag - 1]
    else:
        factor, flag = matrix.copy(), 0
    return (factor, int(flag)) if nargout == 2 else factor


def lu(a, output_form="matrix", *, nargout=2):
    """LU factorization of a dense matrix with partial pivoting.

    Two outputs satisfy A = L @ U. Three outputs give a permutation P
    with P @ A = L @ U. Choose 'vector' for 1-based row indices.

    Example: lu([[0, 2], [1, 3]], 'vector', nargout=3)
    """
    if nargout not in (2, 3) or output_form not in ("matrix", "vector"):
        raise ValueError("LU supports two or three outputs and a 'matrix' or 'vector' permutation")
    matrix = _floating_matrix(a)
    if nargout == 2:
        return linalg.lu(matrix, permute_l=True)
    if matrix.size:
        permutation, lower, upper = linalg.lu(matrix, p_indices=True)
        indices = np.argsort(permutation)
    else:
        rows, columns = matrix.shape
        lower = np.empty((rows, 0), dtype=matrix.dtype)
        upper = np.empty((0, columns), dtype=matrix.dtype)
        indices = np.arange(rows)
    p = indices.reshape(-1, 1) + 1 if output_form == "vector" else np.eye(matrix.shape[0])[indices]
    return lower, upper, p


def qr(a, mode=None, output_form="matrix", *, nargout=1):
    """Dense full or economy QR with optional column pivoting.

    Returns R, (Q, R), or (Q, R, P) according to nargout. Use 'econ' for
    economy size and 'vector' for a 1-based column permutation.

    Example: qr([[1, 3], [1, 4], [1, 5]], 'econ', 'vector', nargout=3)
    """
    if mode == 0:
        mode, output_form = "econ", "vector"
    if mode in ("matrix", "vector"):
        mode, output_form = None, mode
    if mode not in (None, "econ") or output_form not in ("matrix", "vector") or nargout not in (1, 2, 3):
        raise ValueError("Choose full or 'econ' QR and request one to three valid outputs")
    matrix = _floating_matrix(a)
    if nargout == 1:
        if mode is None:
            return linalg.qr(matrix, mode="r")[0]
        return linalg.qr(matrix, mode="economic")[1]
    factors = linalg.qr(matrix, mode="full" if mode is None else "economic", pivoting=nargout == 3)
    if nargout == 2:
        return factors
    q, r, indices = factors
    p = (indices + 1).reshape(1, -1) if output_form == "vector" else np.eye(matrix.shape[1])[:, indices]
    return q, r, p


def _hermitian(matrix):
    return np.array_equal(matrix, matrix.conj().T)


def eig(a, b=None, option=None, output_form=None, *, nargout=1):
    """Eigenvalues and optional right and left eigenvectors of dense square matrices.

    Provide B for A @ V = B @ V @ D. Choose 'vector' or 'matrix' for the
    eigenvalue form and 'chol' or 'qz' for the generalized algorithm.

    Example: eig([[2, 1], [1, 2]], nargout=2)
    """
    if isinstance(b, str) and option is None:
        b, option = None, b
    if option in ("vector", "matrix") and output_form is None:
        option, output_form = None, option
    if option not in (None, "chol", "qz") or output_form not in (None, "vector", "matrix") or nargout not in (1, 2, 3):
        raise ValueError("Unknown eig option or output count")
    matrix = _floating_matrix(a, square=True)
    metric = None if b is None else _floating_matrix(b, square=True)
    if metric is not None and metric.shape != matrix.shape:
        raise ValueError("A and B must have the same shape")
    use_hermitian = option != "qz" and _hermitian(matrix) and (metric is None or _hermitian(metric))
    if option == "chol" and (metric is None or not use_hermitian):
        raise ValueError("The 'chol' option requires Hermitian A and positive definite B")
    values = None
    if use_hermitian:
        try:
            factors = linalg.eigh(matrix, metric, eigvals_only=nargout == 1)
        except np.linalg.LinAlgError:
            if metric is None or option == "chol":
                raise
        else:
            if nargout == 1:
                values = factors
            else:
                values, right = factors
                if metric is None and not np.any(matrix - np.diag(np.diagonal(matrix))):
                    # Diagonal input: ascending eigenvalues with a plain permutation matrix.
                    order = np.argsort(np.diagonal(matrix).real, kind="stable")
                    values = np.diagonal(matrix).real[order]
                    right = np.eye(matrix.shape[0], dtype=right.dtype)[:, order]
                right = right + 0  # turn -0 into +0
                left = right
    if values is None:
        factors = linalg.eig(matrix, metric, left=nargout == 3, right=nargout >= 2)
        if nargout == 1:
            values = factors
        elif nargout == 2:
            values, right = factors
        else:
            values, left, right = factors
    if np.all(values.imag == 0):
        values = values.real
    as_matrix = output_form == "matrix" or (nargout > 1 and output_form is None)
    diagonal = np.diag(values) if as_matrix else values.reshape(-1, 1)
    if nargout == 1:
        return diagonal
    if nargout == 2:
        return right, diagonal
    return right, diagonal, left


def svd(a, mode=None, output_form=None, *, nargout=1):
    """Singular values or the dense decomposition A = U @ S @ V.H.

    Choose 'econ' for a reduced decomposition and 'vector' for singular values in S.

    Example: svd([[1, 2], [3, 4], [5, 6]], 'econ', nargout=3)
    """
    if mode in ("vector", "matrix") and output_form is None:
        mode, output_form = None, mode
    if mode not in (None, "econ", 0) or output_form not in (None, "vector", "matrix") or nargout not in (1, 2, 3):
        raise ValueError("Unknown svd mode or output count")
    matrix = _floating_matrix(a)
    m, n = matrix.shape
    full = mode != "econ" and not (mode == 0 and m > n)
    finite = np.all(np.isfinite(matrix))
    count = min(m, n)
    shape = (m, n) if full else (count, count)
    if nargout == 1:
        values = linalg.svdvals(matrix) if finite else np.full(count, np.nan, dtype=matrix.real.dtype)
        if output_form != "matrix":
            return values.reshape(-1, 1)
    else:
        if finite:
            u, values, vh = linalg.svd(matrix, full_matrices=full)
        else:
            u = np.full((m, shape[0]), np.nan, dtype=matrix.dtype)
            values = np.full(count, np.nan, dtype=matrix.real.dtype)
            vh = np.full((shape[1], n), np.nan, dtype=matrix.dtype)
    if output_form == "vector":
        result = values.reshape(-1, 1)
    else:
        result = np.zeros(shape, dtype=values.dtype)
        np.fill_diagonal(result, values)
    if nargout == 1:
        return result
    return (u, result) if nargout == 2 else (u, result, vh.conj().T)


def pinv(a, tol=None):
    """Moore-Penrose pseudoinverse using an absolute singular-value threshold.

    Example: pinv([[1, 2], [2, 4], [3, 6]])
    """
    matrix = _floating_matrix(a)
    u, values, vh = linalg.svd(matrix, full_matrices=False)
    count = _numerical_rank(matrix, values, tol)
    return (vh[:count].conj().T / values[:count]) @ u[:, :count].conj().T


def inv(a):
    """Invert a dense nonsingular square matrix.

    Example: inv([[4, 1], [1, 3]])
    """
    return linalg.inv(_floating_matrix(a, square=True))


def det(a):
    """Determinant of a dense square matrix.

    Example: det([[4, 1], [1, 3]])
    """
    return linalg.det(_floating_matrix(a, square=True))


def rank(a, tol=None):
    """Count singular values strictly greater than the optional absolute tolerance.

    Example: rank([[1, 2], [2, 4]])
    """
    matrix = _floating_matrix(a)
    return _numerical_rank(matrix, linalg.svdvals(matrix), tol)


def _norm_order(p, *, allow_negative_infinity=False):
    value = np.asarray(p)
    if value.ndim != 0 or value.dtype.kind not in "iuf":
        raise ValueError("Real scalar vector norm order is required")
    p = value.item()
    if p > 0 or (allow_negative_infinity and p == -np.inf):
        return p
    raise ValueError("Positive vector norm order is required")


def _vector_norm(array, p, axis, *, keepdims=False):
    magnitude = np.abs(array)
    if p == np.inf:
        return np.max(magnitude, axis=axis, initial=0, keepdims=keepdims)
    if p == -np.inf:
        return np.min(magnitude, axis=axis, initial=np.inf, keepdims=keepdims)
    if p == 1:
        return np.sum(magnitude, axis=axis, keepdims=keepdims)
    scale = np.max(magnitude, axis=axis, initial=0, keepdims=True)
    divisor = np.where((scale > 0) & np.isfinite(scale), scale, 1)
    with np.errstate(over="ignore", invalid="ignore"):
        result = divisor * np.sum((magnitude / divisor)**p, axis=axis, keepdims=True)**(1 / p)
    return result if keepdims else np.squeeze(result, axis=axis)


def norm(a, p=2):
    """Vector p-norm or dense matrix norm for 1, 2, Inf, or 'fro'.

    Example: norm([[1, 2], [3, 4]], 'fro')
    """
    matrix = _floating_matrix(a)
    if p == "fro" or isvector(matrix):
        order = 2 if p == "fro" else _norm_order(p, allow_negative_infinity=True)
        return _vector_norm(matrix.ravel(), order, 0)
    if p not in (1, 2, np.inf):
        raise ValueError("Matrix norm order must be 1, 2, Inf, or 'fro'")
    if matrix.size == 0:
        return matrix.real.dtype.type(0)
    if np.isnan(matrix).any():
        return matrix.real.dtype.type(np.nan)
    if np.isinf(matrix).any():
        return matrix.real.dtype.type(np.inf)
    return np.linalg.norm(matrix, ord=p)


def cond(a, p=2):
    """Dense condition number in the 2-norm, 1-norm, infinity norm, or Frobenius norm.

    Example: cond([[1, 0], [0, 10]])
    """
    matrix = _floating_matrix(a, square=p != 2)
    if p not in (1, 2, np.inf, "fro"):
        raise ValueError("Condition number norm must be 1, 2, Inf, or 'fro'")
    if not matrix.size:
        return 0.0
    return np.linalg.cond(matrix, p=p)


def rcond(a):
    """Estimate the reciprocal 1-norm condition number using a pivoted LU factor.

    Example: rcond([[1, 0], [0, 10]])
    """
    matrix = _floating_matrix(a, square=True)
    if matrix.size == 0:
        return float("inf")
    if not np.all(np.isfinite(matrix)):
        return float("nan")
    getrf, gecon = linalg.get_lapack_funcs(("getrf", "gecon"), (matrix,))
    lu_factor, _, status = getrf(matrix)
    if status > 0:
        return 0.0
    estimate, _ = gecon(lu_factor, np.linalg.norm(matrix, ord=1))
    return float(estimate)


def trace(a):
    """Sum the main diagonal of a dense matrix.

    Example: trace([[1, 2], [3, 4]])
    """
    return np.trace(_matrix(a))


def null(a, tol=None):
    """Return an orthonormal null-space basis, or a basis by elimination with 'rational'.

    Example: null([[1, 2], [2, 4]])
    """
    matrix = _floating_matrix(a)
    m, n = matrix.shape
    if isinstance(tol, str) and tol == "rational":
        reduced, pivots = rref(matrix, nargout=2)
        columns = pivots.ravel() - 1
        free = np.setdiff1d(np.arange(n), columns)
        result = np.eye(n, dtype=matrix.dtype)[:, free]
        result[columns, :] = -reduced[:len(columns), free]
        return result
    _, values, vh = linalg.svd(matrix, full_matrices=m < n)
    count = _numerical_rank(matrix, values, tol)
    return vh[count:].conj().T


def orth(a, tol=None):
    """Return an orthonormal basis for the column space of a dense matrix.

    Example: orth([[1, 2], [2, 4]])
    """
    matrix = _floating_matrix(a)
    u, values, _ = linalg.svd(matrix, full_matrices=False)
    return u[:, :_numerical_rank(matrix, values, tol)]


def rref(a, tol=None, *, nargout=1):
    """Reduced row echelon form using Gauss-Jordan elimination with partial pivoting.

    With nargout=2 also return the 1-based pivot column indices.

    Example: rref([[1, 2, 3], [2, 4, 6]], nargout=2)
    """
    matrix = _floating_matrix(a).copy()
    if nargout not in (1, 2):
        raise ValueError("rref supports one or two outputs")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("rref requires a finite matrix")
    rows, columns = matrix.shape
    scale = np.max(np.sum(np.abs(matrix), axis=1), initial=0)
    threshold = _tolerance(tol, max(rows, columns) * np.finfo(matrix.real.dtype).eps * scale)
    pivots = []
    for column in range(columns):
        row = len(pivots)
        if row == rows:
            break
        candidate = row + np.argmax(np.abs(matrix[row:, column]))
        if np.abs(matrix[candidate, column]) <= threshold:
            matrix[row:, column] = 0
            continue
        pivots.append(column + 1)
        matrix[[row, candidate], :] = matrix[[candidate, row], :]
        matrix[row, column:] /= matrix[row, column]
        factors = matrix[:, column].copy()
        factors[row] = 0
        matrix[:, column:] -= factors[:, None] * matrix[row, column:]
    if nargout == 2:
        return matrix, np.asarray(pivots, dtype=np.intp).reshape(1, -1)
    return matrix


def tril(a, k=0):
    """Keep the entries on and below diagonal k of a dense matrix.

    Example: tril([[1, 2], [3, 4]])
    """
    return np.tril(_matrix(a), _signed_integer(k, "Diagonal"))


def triu(a, k=0):
    """Keep the entries on and above diagonal k of a dense matrix.

    Example: triu([[1, 2], [3, 4]])
    """
    return np.triu(_matrix(a), _signed_integer(k, "Diagonal"))


def blkdiag(*arrays):
    """Construct a dense block diagonal matrix from its matrix arguments.

    Example: blkdiag([[1, 2]], [[3], [4]])
    """
    if not arrays:
        return np.empty((0, 0))
    return linalg.block_diag(*(_matrix(a) for a in arrays))


def cross(a, b, dim=None):
    """Compute vector cross products along the first length-3 or specified 1-based axis.

    Example: cross([1, 0, 0], [0, 1, 0])
    """
    original, first, _ = _working_array(a, dim)
    second = _array(b)
    if dim is None and isvector(first) and isvector(second) and first.size == second.size == 3:
        return np.cross(first.ravel(), second.ravel()).reshape(original.shape)
    axis = (next((i for i, count in enumerate(first.shape) if count == 3), first.ndim)
            if dim is None else _integer(dim, 1, "Dimension") - 1)
    if first.shape != second.shape or axis >= first.ndim or first.shape[axis] != 3:
        raise ValueError("Cross product requires matching shapes with length three along the chosen axis")
    return np.cross(first, second, axis=axis).reshape(original.shape)


def dot(a, b, dim=None):
    """Conjugate the first operand and sum elementwise products along a 1-based dimension.

    With no dimension, use the first non-singleton axis or return a scalar for vectors.

    Example: dot([1+1j, 2], [1, 3])
    """
    original, first, axis = _working_array(a, dim)
    second = _array(b)
    if dim is None and isvector(first) and isvector(second) and first.size == second.size:
        return np.vdot(first, second)
    if first.shape != second.shape:
        raise ValueError("Dot product requires matching array shapes")
    return _reduce(np.sum, (first.conj() * second).reshape(original.shape), axis + 1)


def vecnorm(a, p=2, dim=None):
    """Compute vector p-norms along the first non-singleton or requested 1-based axis.

    Example: vecnorm([[3, 5], [4, 12]])
    """
    original, value, axis = _working_array(a, dim)
    value = value.astype(float) if value.dtype.kind in "bui" else value
    p = _norm_order(p)
    result = _vector_norm(value, p, axis, keepdims=True) if axis < value.ndim else np.abs(value)
    if original.ndim == 0 or (original.ndim == 1 and axis == 1):
        return result[0, 0]
    return result[0] if original.ndim == 1 else result


def kron(a, b):
    """Kronecker product of two dense matrices.

    Example: kron([[1, 2], [3, 4]], eye(2))
    """
    return np.kron(_matrix(a), _matrix(b))


def diag(a, k=0):
    """Build a diagonal matrix from a vector, or extract a matrix diagonal as a column.

    Example: diag([1, 2, 3], 1)
    """
    matrix = _matrix(a)
    offset = _signed_integer(k, "Diagonal")
    if isvector(matrix):
        return np.diag(matrix.ravel(), k=offset)
    return np.diagonal(matrix, offset=offset).copy().reshape(-1, 1)
