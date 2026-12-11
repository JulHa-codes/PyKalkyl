"""Page-wise matrix decompositions and dense least-squares problems."""

import warnings

import numpy as np
from scipy import linalg, optimize

from .array_tools import _array
from .catalog import _integer


def _dense(a):
    array = _array(a)
    if array.dtype.kind not in "biufc" or not np.isfinite(array).all():
        raise ValueError("Finite numeric data is required")
    return array.astype(float) if array.dtype.kind in "biu" else array


def _pages(x, *, square=False):
    array = _dense(x)
    if square and array.shape[0] != array.shape[1]:
        raise ValueError("Each page must be square")
    return np.moveaxis(array, (0, 1), (-2, -1))


def _matrix_axes(x):
    return np.moveaxis(x, (-2, -1), (0, 1))


def _diagonals(values, rows, columns):
    result = np.zeros((*values.shape[:-1], rows, columns), dtype=values.dtype)
    indices = np.arange(min(rows, columns))
    result[..., indices, indices] = values
    return _matrix_axes(result)


def pageeig(x, output_form=None, *, nargout=1):
    """Compute eigenvalues and optional right and left eigenvectors for square pages.

    Use nargout=2 or 3 for factors and 'vector' or 'matrix' for eigenvalue storage.

    Example: pageeig(cat(3, [[2, 0], [0, 3]], [[1, 1], [1, 1]]), nargout=2)
    """
    pages = _pages(x, square=True)
    if output_form not in (None, "vector", "matrix") or nargout not in {1, 2, 3}:
        raise ValueError("Select up to three outputs and vector or matrix eigenvalues")
    if nargout == 1:
        values = np.linalg.eigvals(pages)
    elif nargout == 2:
        values, right = np.linalg.eig(pages)
    else:
        values, left, right = linalg.eig(pages, left=True)
    if output_form == "matrix" or (output_form is None and nargout > 1):
        eigvals = _diagonals(values, *pages.shape[-2:])
    else:
        eigvals = _matrix_axes(values[..., None])
    if nargout == 1:
        return eigvals
    outputs = (_matrix_axes(right), eigvals)
    return (*outputs, _matrix_axes(left)) if nargout == 3 else outputs


def pageinv(x, *, nargout=1):
    """Invert each square page and optionally return its reciprocal 1-norm condition number.

    Example: pageinv(cat(3, eye(2), [[2, 1], [1, 2]]), nargout=2)
    """
    pages = _pages(x, square=True)
    if nargout not in {1, 2}:
        raise ValueError("pageinv returns one or two outputs")
    try:
        result = np.linalg.inv(pages)
    except np.linalg.LinAlgError:
        raise ValueError("All pages must be nonsingular") from None
    if nargout == 1:
        return _matrix_axes(result)
    cond = np.linalg.norm(pages, 1, axis=(-2, -1)) * np.linalg.norm(result, 1, axis=(-2, -1))
    return _matrix_axes(result), (1 / cond).reshape(1, 1, *cond.shape)


def pagenorm(x, p=2):
    """Return the norm of each matrix or vector page as a 1-by-1 page.

    Matrix norms are 1, 2, infinity or 'fro'; vectors also support any positive p.

    Example: pagenorm(cat(3, eye(2), [[3, 4], [0, 0]]), 'fro')
    """
    pages = _pages(x)
    if 1 in pages.shape[-2:] and p != "fro":
        if not isinstance(p, (int, float, np.number)) or not p > 0:
            raise ValueError("Vector norm order must be positive")
        values = np.linalg.norm(pages.reshape(*pages.shape[:-2], -1), ord=p, axis=-1)
    else:
        if p not in {1, 2, np.inf, "fro"}:
            raise ValueError("Matrix norm order must be 1, 2, infinity or 'fro'")
        values = np.linalg.norm(pages, ord=p, axis=(-2, -1))
    return values.reshape(1, 1, *values.shape)


def pagepinv(a, tol=None):
    """Compute the Moore–Penrose pseudoinverse of each page with an absolute cutoff.

    Example: pagepinv(cat(3, [[1, 2], [2, 4]], eye(2)))
    """
    pages = _pages(a)
    u, s, vh = np.linalg.svd(pages, full_matrices=False)
    if tol is None:
        tol = max(pages.shape[-2:]) * np.spacing(s.max(axis=-1, initial=0, keepdims=True))
    elif np.ndim(tol) != 0 or not np.isfinite(tol) or tol < 0:
        raise ValueError("Tolerance must be a nonnegative finite scalar")
    reciprocal = np.divide(1, s, out=np.zeros_like(s), where=s > tol)
    return _matrix_axes((vh.conj().swapaxes(-1, -2) * reciprocal[..., None, :]) @ u.conj().swapaxes(-1, -2))


def pagesvd(x, *options, nargout=1):
    """Compute singular values or U, S, V on each page, optionally with economy factors.

    Use 'vector' or 'matrix' to select singular-value storage.

    Example: pagesvd(cat(3, [[2, 0], [0, 1]], eye(2)), 'econ', nargout=3)
    """
    opts = set(options)
    if opts - {"econ", "vector", "matrix"} or {"vector", "matrix"} <= opts or nargout not in {1, 3}:
        raise ValueError("Select one or three outputs with optional econ and vector or matrix form")
    pages = _pages(x)
    rows, columns = pages.shape[-2:]
    if nargout == 1:
        s = np.linalg.svd(pages, compute_uv=False)
        return _diagonals(s, rows, columns) if "matrix" in opts else _matrix_axes(s[..., None])
    econ = "econ" in opts
    u, s, vh = np.linalg.svd(pages, full_matrices=not econ)
    if "vector" in opts:
        middle = _matrix_axes(s[..., None])
    elif econ:
        middle = _diagonals(s, min(rows, columns), min(rows, columns))
    else:
        middle = _diagonals(s, rows, columns)
    return _matrix_axes(u), middle, _matrix_axes(vh.conj().swapaxes(-1, -2))


def _rhs(b, rows, *, one=False):
    values = np.asarray(b)
    if values.dtype.kind not in "biufc" or not np.isfinite(values).all():
        raise ValueError("Right-hand side must be finite and numeric")
    if rows != 1 and values.shape == (1, rows):
        values = values.ravel()
    if values.ndim not in {1, 2} or values.shape[0] != rows or (one and values.ndim == 2 and values.shape[1] != 1):
        raise ValueError("Right-hand side size must match the matrix row count")
    return values


def lsqminnorm(a, b, tol=None, rank_warn=False, *, regularization_factor=0):
    """Solve dense least squares with minimum Euclidean norm by a truncated SVD.

    Tol is an absolute singular value cutoff. A positive regularization_factor
    also permits Tikhonov regularization.

    Example: lsqminnorm([[1, 1], [2, 2]], [2, 4])
    """
    matrix = _dense(a)
    if matrix.ndim != 2:
        raise ValueError("Matrix is required")
    values = _rhs(b, matrix.shape[0])
    u, s, vh = linalg.svd(matrix, full_matrices=False)
    if tol is None:
        tol = max(matrix.shape) * np.spacing(s.max(initial=0))
    if not np.isfinite(tol) or tol < 0 or not np.isfinite(regularization_factor) or regularization_factor < 0:
        raise ValueError("Tolerance and regularization must be finite and nonnegative")
    active = s > tol
    if rank_warn in {True, "warn"} and np.count_nonzero(active) < min(matrix.shape):
        warnings.warn("The coefficient matrix is rank deficient", RuntimeWarning, stacklevel=2)
    if regularization_factor:
        weights = s / (s**2 + regularization_factor**2)
    else:
        weights = np.divide(1, s, out=np.zeros_like(s), where=active)
    projection = u.conj().T @ values
    return vh.conj().T @ (weights.reshape((-1,) + (1,) * (values.ndim - 1)) * projection)


def lsqnonneg(c, d, options=None, *, nargout=1):
    """Solve real dense nonnegative least squares. Request the squared residual norm (resnorm) and vector optionally.

    The options dict accepts MaxIter. Up to four outputs are supported, including status.

    Example: lsqnonneg([[1, 0], [0, 1], [1, 1]], [2, -1, 2], nargout=3)
    """
    matrix = _dense(c)
    if matrix.ndim != 2:
        raise ValueError("Matrix is required")
    rhs = _rhs(d, matrix.shape[0], one=True)
    count = _integer(nargout, 1, "Output count")
    if count > 4 or np.iscomplexobj(matrix) or np.iscomplexobj(rhs):
        raise ValueError("Use real data and up to four outputs")
    options = {} if options is None else options
    if not isinstance(options, dict) or options.keys() - {"MaxIter"}:
        raise ValueError("The options dict supports MaxIter")
    maxiter = _integer(options["MaxIter"], 1, "Iteration limit") if "MaxIter" in options else None
    try:
        result, norm = optimize.nnls(matrix, rhs.ravel(), maxiter=maxiter)
    except RuntimeError as err:
        raise ValueError(str(err)) from None
    if rhs.ndim == 2:
        result = result[:, None]
    outputs = (result, norm**2, rhs - matrix @ result, 1)
    return result if count == 1 else outputs[:count]


def lscov(a, b, covariance=None, alg="chol", *, nargout=1):
    """Solve dense ordinary, weighted or generalized least squares for positive definite noise covariance.

    A weight vector can contain zeros. Request standard errors, residual mean
    squared error and parameter covariance with nargout up to four.

    Example: lscov([[1, 0], [1, 1], [1, 2]], [1, 2, 4], [1, 2, 1], nargout=3)
    """
    matrix = _dense(a)
    if matrix.ndim != 2 or alg not in {"chol", "orth"} or nargout not in {1, 2, 3, 4}:
        raise ValueError("Supply a matrix, chol or orth, and up to four outputs")
    values = _rhs(b, matrix.shape[0])
    if covariance is not None:
        info = np.asarray(covariance)
        m = matrix.shape[0]
        weighted = info.ndim == 1 or (info.ndim == 2 and info.size == m and 1 in info.shape and m > 1)
        if weighted:
            if info.size != m or info.dtype.kind not in "iuf" or not np.isfinite(info).all() or np.any(info < 0):
                raise ValueError("Supply one finite, nonnegative weight per row")
            scale = np.sqrt(info.ravel())
            matrix = scale[:, None] * matrix
            values = scale[:, None] * values if values.ndim == 2 else scale * values
            keep = scale > 0
            matrix, values = matrix[keep], values[keep]
        else:
            if info.shape != (m, m) or not np.allclose(info, info.conj().T) or not np.isfinite(info).all():
                raise ValueError("Covariance must be finite and Hermitian, with matching dimension")
            if alg == "orth":
                w, q = linalg.eigh(info)
                if np.any(w <= 0):
                    raise ValueError("Covariance must be positive definite")
                white = q.conj().T / np.sqrt(w[:, None])
                matrix, values = white @ matrix, white @ values
            else:
                factor = linalg.cholesky(info, lower=True)
                matrix, values = [linalg.solve_triangular(factor, y, lower=True) for y in (matrix, values)]
    result, _, rank, _ = linalg.lstsq(matrix, values)
    if nargout == 1:
        return result
    residual = matrix @ result - values
    dof = matrix.shape[0] - rank
    mse = np.sum(np.abs(residual)**2, axis=0) / dof if dof > 0 else np.full(residual.shape[1:], np.nan)
    inverse = linalg.pinv(matrix)
    unscaled = inverse @ inverse.conj().T
    variances = unscaled.diagonal().real
    stderr = np.sqrt(variances.reshape((-1,) + (1,) * np.ndim(mse)) * mse)
    scaled = unscaled if np.ndim(mse) == 0 else unscaled[..., None]
    return (result, stderr, mse, scaled * mse)[:nargout]


def subspace(a, b):
    """Return the largest principal angle between the column spaces in radians.

    Example: subspace([[1], [0]], [[1], [1]])
    """
    first, second = _dense(a), _dense(b)
    if first.ndim != 2 or second.ndim != 2 or first.shape[0] != second.shape[0]:
        raise ValueError("Matrices must have the same number of rows")
    values = linalg.subspace_angles(first, second)
    return values[0] if values.size else (0.0 if not np.any(first) and not np.any(second) else np.pi / 2)
