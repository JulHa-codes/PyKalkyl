"""Matrix exponential actions, sparse condition estimates and random sparsity."""

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

from .array_tools import _entries
from .catalog import _integer
from .iterative_m24 import _coefficient
from .random_m25 import _generator, _permutation
from .sparse_m24 import _clean
from .statistical_learning import _outputs


def expmv(a, b, t=1):
    """Apply exp(t*A) to a vector without forming the matrix exponential.

    Accepts a dense or sparse coefficient matrix and one or more real times.
    With several times each result is a column.

    Example: expmv(sparse([[0, 1], [-1, 0]]), [1, 0], [0, 1, 2])
    """
    matrix = _coefficient(a, square=True)
    vector = _entries(b, "Vector")
    times = _entries(t, "Times")
    if vector.dtype.kind not in "biufc" or vector.size != matrix.shape[0] or not np.isfinite(vector).all():
        raise ValueError("Vector length must match the matrix size and contain finite values")
    if times.dtype.kind not in "iuf" or not np.isfinite(times).all():
        raise ValueError("Times must be finite and real")
    if times.size == 0:
        return np.empty((vector.size, 0), dtype=np.result_type(matrix.dtype, vector.dtype))
    if times.size == 1:
        answer = sparse_linalg.expm_multiply(matrix * times[0], vector)
        return answer if np.ndim(b) == 1 else answer.reshape(-1, 1)
    spacing = np.diff(times.astype(float))
    if np.all(spacing > 0) and np.allclose(spacing, spacing[0], rtol=1e-13, atol=0):
        result = sparse_linalg.expm_multiply(matrix, vector, start=float(times[0]), stop=float(times[-1]),
                                             num=len(times)).T
    else:
        result = np.column_stack([sparse_linalg.expm_multiply(matrix * x, vector) for x in times])
    return result


def condest(a, t=2, *, nargout=1):
    """Estimate the 1-norm condition number of a square dense or sparse matrix.

    With nargout=2, return a column representing one estimated worst direction.
    Exactly singular matrices return infinity and a NaN direction.

    Example: condest(sparse([[2, 0], [0, 8]]), nargout=2)
    """
    if nargout not in (1, 2):
        raise ValueError("Choose one or two outputs")
    matrix = _clean(_coefficient(a, square=True))
    count = min(matrix.shape[0], _integer(t, 1, "Number of test vectors"))
    magnitude = np.max(np.asarray(abs(matrix).sum(axis=0)))
    try:
        factor = sparse_linalg.splu(matrix)
    except RuntimeError:
        return _outputs(nargout, np.inf, np.full((matrix.shape[0], 1), np.nan))
    inverse = sparse_linalg.LinearOperator(matrix.shape, dtype=matrix.dtype, matvec=factor.solve,
                                           rmatvec=lambda x: factor.solve(x, trans="H"),
                                           matmat=factor.solve)
    value, direction = sparse_linalg.onenormest(inverse, t=count, compute_w=True)
    return _outputs(nargout, magnitude * value, (direction / value).reshape(-1, 1))


def _random_sparse(args, typename, seed, mode):
    if args and isinstance(args[-1], str):
        if typename is not None:
            raise TypeError("Specify the output type once")
        args, typename = args[:-1], args[-1]
    if typename not in (None, "double", "single"):
        raise ValueError("Only single and double output types are supported")
    generator = _generator(seed)
    if len(args) == 1:
        pattern = _clean(args[0]).tocoo()
        dimensions = pattern.shape
        rows, columns = pattern.row, pattern.col
        dtype = np.float32 if typename is None and pattern.dtype in (np.float32, np.complex64) else float
    elif len(args) == 3:
        m, n = (_integer(x, 0, "Dimension") for x in args[:2])
        density = args[2]
        if np.ndim(density) or not np.isfinite(density) or not 0 <= density <= 1:
            raise ValueError("Density must be a scalar between zero and one")
        dimensions = m, n
        total = m * n
        count = min(total, int(np.floor(total * density + 0.5)))
        selected = _permutation(generator, total, count)
        if total:
            columns, rows = np.divmod(selected - 1, m)
        else:
            rows = columns = np.empty(0, dtype=np.intp)
        dtype = float
    else:
        raise TypeError("Supply a pattern matrix or (rows, columns, density)")
    if typename is not None:
        dtype = np.float32 if typename == "single" else float
    values = getattr(generator, mode)(len(rows)).astype(dtype, copy=False)
    result = sparse.csc_matrix((values, (rows, columns)), shape=dimensions)
    result.eliminate_zeros()
    return result


def sprand(*args, typename=None, seed=None):
    """Draw a sparse uniform matrix from a pattern or target density.

    Use sprand(S) or sprand(m,n,density). Specify single/double or an explicit seed.

    Example: sprand(4, 5, 0.3, 'single', seed=72)
    """
    return _random_sparse(args, typename, seed, "random_sample")


def sprandn(*args, typename=None, seed=None):
    """Draw a sparse standard normal matrix from a pattern or target density.

    Example: sprandn(sparse([[1, 0], [0, 1], [1, 1]]), seed=23)
    """
    return _random_sparse(args, typename, seed, "standard_normal")
