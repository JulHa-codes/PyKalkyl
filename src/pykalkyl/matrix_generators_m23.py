"""Dense structured and test matrices."""

import warnings

import numpy as np
from scipy import linalg

from .array_tools import _entries
from .catalog import _integer


def _matrix_dtype(typename):
    if typename == "double":
        return np.float64
    if typename == "single":
        return np.float32
    raise ValueError("Matrix type must be 'double' or 'single'")


def _numeric_array(value, label):
    result = np.asarray(value)
    if result.dtype.kind not in "buifc":
        raise TypeError(f"{label} must be numeric")
    return result


def _numeric_vector(value, label, *, floating=True):
    result = _entries(_numeric_array(value, label), label)
    if floating and result.dtype.kind in "bui":
        result = result.astype(np.float64)
    return result


def pascal(n, kind=0, typename="double"):
    """Construct a symmetric Pascal matrix or one of its signed forms.

    Kind 0 is symmetric. Kind 1 is lower triangular and squares to the
    identity. Kind 2 is rotated and cubes to the identity.
    Choose 'single' or 'double' output.

    Example: pascal(4, 1)
    """
    if isinstance(kind, str):
        kind, typename = 0, kind
    n = _integer(n, 0, "Order")
    kind = _integer(kind, 0, "Kind")
    if kind > 2:
        raise ValueError("Pascal matrix kind must be 0, 1, or 2")
    dtype = _matrix_dtype(typename)
    if kind == 0:
        result = np.ones((n, n), dtype=dtype)
        with np.errstate(over="ignore"):
            for i in range(1, n):
                np.cumsum(result[i - 1], out=result[i])
        return result
    result = np.eye(n, dtype=dtype)
    result[:, :1] = 1
    with np.errstate(over="ignore"):
        for i in range(2, n):
            result[i, 1:i] = result[i - 1, :i - 1] + result[i - 1, 1:i]
    result[:, 1::2] *= -1
    if kind == 1:
        return result
    return np.rot90(result, -1) if n % 2 else -np.rot90(result, -1)


def hilb(n, typename="double"):
    """Construct the Hilbert matrix with entries 1/(i + j - 1).

    Example: hilb(4, 'single')
    """
    return linalg.hilbert(_integer(n, 0, "Order")).astype(_matrix_dtype(typename), copy=False)


def invhilb(n, typename="double"):
    """Construct an inverse Hilbert matrix from its binomial coefficients.

    Choose 'single' or 'double'. Large entries are rounded to the output precision.

    Example: invhilb(4)
    """
    n = _integer(n, 0, "Order")
    dtype = _matrix_dtype(typename)
    with np.errstate(over="ignore"):
        return linalg.invhilbert(n, exact=n <= 14).astype(dtype, copy=False)


def hadamard(n, typename="double"):
    """Construct an orthogonal sign matrix of order n.

    Supports powers of two and their multiples by 12 or 20. The latter
    two families use Paley base matrices in quadratic-residue order.

    Example: hadamard(4)
    """
    n = _integer(n, 0, "Order")
    dtype = _matrix_dtype(typename)
    if n == 0:
        return np.empty((0, 0), dtype=dtype)
    base = n // (n & -n)
    if base == 1:
        return linalg.hadamard(n, dtype=dtype)
    if base not in (3, 5) or n % (4 * base):
        raise ValueError("Order must be a power of two or 12 or 20 times a power of two")
    order = 4 * base
    prime = order - 1
    indices = np.arange(prime)
    differences = (indices[:, None] - indices[None, :]) % prime
    residues = (indices[1:] ** 2) % prime
    matrix = np.ones((order, order), dtype=dtype)
    matrix[1:, 1:] = np.where(np.isin(differences, residues), 1, -1)
    doubling = linalg.hadamard(n // order, dtype=dtype)
    return np.kron(doubling, matrix)


def compan(u):
    """Construct the companion matrix for descending polynomial coefficients.

    The first row is the negated remaining coefficients divided by the leading
    coefficient. The subdiagonal consists of ones.

    Example: compan([1, 0, -7, 6])
    """
    coefficients = _numeric_vector(u, "Coefficients")
    if not coefficients.size or coefficients[0] == 0 or not np.all(np.isfinite(coefficients)):
        raise ValueError("Supply finite coefficients with a nonzero leading coefficient")
    order = coefficients.size - 1
    result = np.eye(order, k=-1, dtype=coefficients.dtype)
    if order:
        result[0] = -coefficients[1:] / coefficients[0]
    return result


def wilkinson(n, typename="double"):
    """Construct the symmetric tridiagonal Wilkinson test matrix.

    Example: wilkinson(4)
    """
    n = _integer(n, 0, "Order")
    dtype = _matrix_dtype(typename)
    diagonal = np.abs(np.arange(n, dtype=dtype) - (n - 1) / 2)
    return np.diag(diagonal) + np.eye(n, k=1, dtype=dtype) + np.eye(n, k=-1, dtype=dtype)


def toeplitz(c, r=None):
    """Construct a matrix with constant diagonals.

    Two inputs specify the first column and row, with the column winning a
    conflicting diagonal. One input specifies the first row and its conjugate
    specifies the off-diagonal entries of the first column.

    Example: toeplitz([2, 3, 4], [2, 5, 6])
    """
    first = _numeric_vector(c, "Column or row", floating=False)
    if r is None:
        row, column = first, first.conj()
        if column.size:
            column[0] = row[0]
    else:
        column, row = first, _numeric_vector(r, "Row", floating=False)
        if column.size and row.size and column[0] != row[0]:
            warnings.warn("First column determines the main diagonal", RuntimeWarning, stacklevel=2)
    return linalg.toeplitz(column, row)


def hankel(c, r=None):
    """Construct a constant-antidiagonal matrix from a column and optional last row.

    By default, entries below the main antidiagonal are zero. In a conflict,
    the last element of the column determines the main antidiagonal.

    Example: hankel([1, 2, 3], [3, 4, 5])
    """
    column = _numeric_vector(c, "Column", floating=False)
    row = None if r is None else _numeric_vector(r, "Row", floating=False)
    if row is not None and column.size and row.size and column[-1] != row[0]:
        warnings.warn("First column determines the main antidiagonal", RuntimeWarning, stacklevel=2)
    return linalg.hankel(column, row)


def vander(v):
    """Construct a Vandermonde matrix with descending powers in each row.

    Example: vander([1, 2, 3])
    """
    vector = _numeric_vector(v, "Points")
    return np.vander(vector).astype(vector.dtype, copy=False)
