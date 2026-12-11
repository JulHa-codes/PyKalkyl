"""Decompositions, matrix functions and matrix equations for dense arrays."""

import warnings

import numpy as np
from scipy import linalg

from .matrix_algebra import _floating_matrix, _hermitian


def _finite_matrix(a, *, square=True):
    matrix = _floating_matrix(a, square=square)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix entries must be finite")
    return matrix


def _matrix_pair(a, b):
    first, second = _finite_matrix(a), _finite_matrix(b)
    if first.shape != second.shape:
        raise ValueError("A and B must have the same shape")
    return first, second


def balance(a, option=None, *, nargout=1):
    """Balance a square matrix by diagonal scaling and optional permutation.

    Use 'noperm' for scaling only. Two outputs return (T, B) with A @ T = T @ B.
    Three give column vectors S and 1-based P with T[:, P-1] = diag(S), then B.

    Example: balance([[1, 100], [0.01, 1]], nargout=2)
    """
    if option not in (None, "noperm") or nargout not in (1, 2, 3):
        raise ValueError("Choose one to three outputs and optionally 'noperm'")
    matrix = _finite_matrix(a)
    size = matrix.shape[0]
    if _hermitian(matrix) or np.array_equal(matrix, matrix.T):
        balanced = matrix.copy()
        scale, permutation = np.ones(size, dtype=matrix.real.dtype), np.arange(size)
    else:
        balanced, (scale, permutation) = linalg.matrix_balance(
            matrix, permute=option is None, separate=True,
        )
    if nargout == 1:
        return balanced
    if nargout == 2:
        transform = np.zeros(matrix.shape, dtype=matrix.real.dtype)
        transform[permutation, np.arange(size)] = scale
        return transform, balanced
    order = np.argsort(permutation)
    return scale[order, None], (order + 1).reshape(-1, 1), balanced


def hess(a, *, nargout=1):
    """Return the Hessenberg form H of one dense square matrix.

    With nargout=2, return (P, H) such that A = P @ H @ P.H.

    Example: hess([[1, 2, 3], [4, 2, 6], [7, 8, 3]], nargout=2)
    """
    if nargout not in (1, 2):
        raise ValueError("One-matrix hess supports one or two outputs")
    factors = linalg.hessenberg(_finite_matrix(a), calc_q=nargout == 2, check_finite=False)
    return factors[::-1] if nargout == 2 else factors


def schur(a, mode="real", *, nargout=1):
    """Return the real or complex Schur form T of a dense square matrix.

    For complex matrices the result is complex triangular in either mode.
    With nargout=2, return (U, T) such that A = U @ T @ U.H.

    Example: schur([[0, -1], [1, 0]], 'complex', nargout=2)
    """
    if mode not in ("real", "complex") or nargout not in (1, 2):
        raise ValueError("Choose 'real' or 'complex' and one or two outputs")
    form, unitary = linalg.schur(_finite_matrix(a), output=mode, check_finite=False)
    return form if nargout == 1 else (unitary, form)


def _diagonal_blocks(a, b):
    subdiagonal = np.diag(a, -1) != 0
    if b is not None:
        subdiagonal |= np.diag(b, -1) != 0
    if np.any(subdiagonal[1:] & subdiagonal[:-1]):
        raise ValueError("Diagonal blocks must have size one or two")
    return np.flatnonzero(subdiagonal)


def qz(a, b, mode="complex", *, nargout=4):
    """Return (AA, BB, Q, Z) with Q @ A @ Z = AA and Q @ B @ Z = BB.

    Choose 'real' for real inputs and real block triangular factors.
    With nargout=6, append right and left generalized eigenvectors in
    Schur order. Real mode encodes a conjugate pair as its real and imaginary parts.

    Example: qz([[1, 2], [3, 4]], [[2, 0], [0, 1]], 'real')
    """
    if mode not in ("real", "complex") or nargout not in (4, 6):
        raise ValueError("Choose 'real' or 'complex' and four or six outputs")
    first, second = _matrix_pair(a, b)
    if mode == "real" and (np.iscomplexobj(first) or np.iscomplexobj(second)):
        raise ValueError("Real mode requires real input matrices")
    if first.size == 0:
        empty = np.empty((0, 0), dtype=np.result_type(first, second))
        return tuple(empty.copy() for _ in range(nargout))
    aa, bb, left, right = linalg.qz(first, second, output=mode, check_finite=False)
    factors = (aa, bb, left.conj().T, right)
    if nargout == 4:
        return factors
    values, left_vectors, right_vectors = linalg.eig(aa, bb, left=True, right=True, check_finite=False)
    left_vectors, right_vectors = left @ left_vectors, right @ right_vectors
    if mode == "real":
        for beginning in _diagonal_blocks(aa, bb):
            positive = beginning if values[beginning].imag >= 0 else beginning + 1
            for vectors in (left_vectors, right_vectors):
                vector = vectors[:, positive].copy()
                vectors[:, beginning] = vector.real
                vectors[:, beginning + 1] = vector.imag
        left_vectors, right_vectors = left_vectors.real, right_vectors.real
    return *factors, right_vectors, left_vectors


def ordeig(a, b=None):
    """Return Schur or generalized Schur eigenvalues in diagonal block order.

    A single input is a Schur form. With two inputs, use a pair of
    upper block triangular matrices from a generalized Schur decomposition.

    Example: ordeig([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    """
    first, second = (_finite_matrix(a), None) if b is None else _matrix_pair(a, b)
    if np.any(np.tril(first, -2)) or (second is not None and np.any(np.tril(second, -2))):
        raise ValueError("Upper triangular or upper quasitriangular matrices is required")
    blocks = _diagonal_blocks(first, second)
    values = np.diag(first).copy()
    if second is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            values = values / np.diag(second)
    if blocks.size:
        values = values.astype(np.result_type(values, np.complex64))
    for beginning in blocks:
        block = slice(beginning, beginning + 2)
        metric = None if second is None else second[block, block]
        pair = linalg.eigvals(first[block, block], metric, check_finite=False)
        if pair[0].imag < pair[1].imag:
            pair = pair[::-1]
        values[block] = pair
    if np.iscomplexobj(values) and np.all(values.imag == 0):
        values = values.real
    return values.reshape(-1, 1)


def expm(a):
    """Compute the exponential of a dense square matrix.

    Example: expm([[0, 1], [0, 0]])
    """
    return linalg.expm(_finite_matrix(a))


def logm(a):
    """Compute the matrix logarithm of a dense square matrix.

    The principal logarithm is returned off the branch cut. Eigenvalues on
    the negative real axis give a complex logarithm and a warning.

    Example: logm([[1, 2], [0, 1]])
    """
    matrix = _finite_matrix(a)
    if not matrix.size:
        return matrix.copy()
    result = linalg.logm(matrix)
    if np.iscomplexobj(result):
        eigenvalues = linalg.eigvals(matrix, check_finite=False)
        if np.any((eigenvalues.imag == 0) & (eigenvalues.real < 0)):
            warnings.warn("The principal logarithm is undefined on the negative real axis", RuntimeWarning, stacklevel=2)
    return result


def sqrtm(a, *, nargout=1):
    """Compute the principal matrix square root of a dense square matrix.

    Use nargout=2 to return the root and its relative residual in the matrix 1-norm.

    Example: sqrtm([[4, 3], [0, 1]], nargout=2)
    """
    if nargout not in (1, 2):
        raise ValueError("Choose one output or request the relative residual")
    matrix = _finite_matrix(a)
    if not matrix.size:
        return (matrix.copy(), 0.0) if nargout == 2 else matrix.copy()
    if nargout == 1:
        return linalg.sqrtm(matrix)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Matrix is singular", category=linalg.LinAlgWarning)
        root = linalg.sqrtm(matrix)
    magnitude = np.linalg.norm(matrix, 1)
    residual = np.linalg.norm(matrix - root @ root, 1) / magnitude if magnitude else 0.0
    return root, float(residual)


def sylvester(a, b, c):
    """Solve A @ X + X @ B = C for dense square A and B.

    C has one row per row of A and one column per column of B.
    The spectra of A and -B must be disjoint.

    Example: sylvester([[1, 0], [0, 2]], [[3]], [[4], [10]])
    """
    first, second, rhs = _finite_matrix(a), _finite_matrix(b), _finite_matrix(c, square=False)
    if rhs.shape != (first.shape[0], second.shape[0]):
        raise ValueError("C must have one row per row of A and one column per column of B")
    dtype = np.result_type(first, second, rhs)
    if not rhs.size:
        return np.empty(rhs.shape, dtype=dtype)
    left, u = linalg.schur(first.astype(dtype, copy=False), check_finite=False)
    right, v = linalg.schur(second.astype(dtype, copy=False), check_finite=False)
    transformed = u.conj().T @ rhs @ v
    trsyl = linalg.get_lapack_funcs("trsyl", (left, right, transformed))
    solution, scale, info = trsyl(left, right, transformed)
    if info > 0:
        raise np.linalg.LinAlgError("The spectra of A and -B coincide to working precision")
    if info < 0 or scale == 0:
        raise np.linalg.LinAlgError("Could not solve the Sylvester equation")
    return u @ (solution / scale) @ v.conj().T
