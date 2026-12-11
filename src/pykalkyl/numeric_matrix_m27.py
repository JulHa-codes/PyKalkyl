"""Dense matrix functions, singular subspace updates, and test matrices."""

import inspect
from math import factorial

import numpy as np
from scipy import linalg, sparse

from .array_tools import _entries
from .catalog import _integer
from .control_response import pade
from .matrix_functions_m23 import _finite_matrix
from .numeric_sets_m27 import _real_scalar
from .statistical_learning import _outputs


def padecoef(t, n=1, *, nargout=2):
    """Return descending-power numerator and denominator for a Padé time-delay approximation.

    Example: padecoef(0.8, 2)
    """
    numerator, denominator = pade(t, n)
    return _outputs(nargout, numerator, denominator)


def polydiv(b, a, *, nargout=2):
    """Perform long division of descending-power coefficient vectors.

    Return the quotient and the full dividend-length remainder by default.

    Example: polydiv([1, -3, 2], [1, -1])
    """
    numerator, denominator = (_entries(x, "coefficient vector") for x in (b, a))
    if any(x.dtype.kind not in "buifc" or not x.size or not np.isfinite(x).all() for x in (numerator, denominator)):
        raise ValueError("Polynomial coefficients must be finite numeric vectors")
    if denominator[0] == 0:
        raise ValueError("The leading divisor coefficient must be nonzero")
    kind = np.result_type(numerator, denominator, float)
    remainder = numerator.astype(kind, copy=True)
    count = max(0, len(numerator) - len(denominator) + 1)
    quotient = np.zeros(max(count, 1), dtype=kind)
    for i in range(count):
        quotient[i] = remainder[i] / denominator[0]
        remainder[i:i + len(denominator)] -= quotient[i] * denominator
        remainder[i] = 0
    return _outputs(nargout, quotient, remainder)


def polyeig(*matrices, nargout=1):
    """Solve a matrix polynomial eigenproblem with coefficients in ascending degree order.

    Supply at least two same-size square matrices. The second-output form
    returns eigenvectors and eigenvalues. A singular leading coefficient can give infinities.

    Example: polyeig([[-4, 0], [0, -9]], [[0, 0], [0, 0]], eye(2), nargout=2)
    """
    arrays = [_finite_matrix(a) for a in matrices]
    if len(arrays) < 2 or any(a.shape != arrays[0].shape for a in arrays) or not arrays[0].size:
        raise ValueError("Supply two or more same-size, nonempty square coefficient matrices")
    n, degree = arrays[0].shape[0], len(arrays) - 1
    dtype = np.result_type(*arrays)
    left = np.zeros((n * degree, n * degree), dtype=dtype)
    right = np.eye(n * degree, dtype=dtype)
    left[:-n, n:] = np.eye(n * (degree - 1))
    left[-n:] = -np.concatenate(arrays[:-1], axis=1)
    right[-n:, -n:] = arrays[-1]
    if nargout == 1:
        return linalg.eigvals(left, right).reshape(-1, 1)
    if nargout != 2:
        raise ValueError("polyeig supports one or two outputs")
    values, lifted = linalg.eig(left, right)
    blocks = lifted.reshape(degree, n, -1)
    largest = np.argmax(np.linalg.norm(blocks, axis=1), axis=0)
    vectors = blocks[largest, :, np.arange(values.size)].T.copy()
    vectors /= np.linalg.norm(vectors, axis=0)
    return vectors, values.reshape(-1, 1)


def funm(a, fun, options=None, *args, nargout=1):
    """Evaluate analytic matrix functions with named functions or derivative callbacks.

    Use exp, log, sin, cos, sinh or cosh. For a callback fun(x,k), supply the
    kth scalar derivative. Generic evaluation uses a Schur–Parlett recurrence
    or a terminating Taylor expansion for a single repeated eigenvalue.

    Example: funm([[1, 1], [0, 1]], "exp")
    """
    matrix = _finite_matrix(a)
    tol = 1e-8
    if options is not None:
        if not isinstance(options, dict) or options.keys() - {"Tol"}:
            raise ValueError("Supported option: Tol")
        tol = _real_scalar(options.get("Tol", tol), "tolerance")
        if tol <= 0:
            raise ValueError("Tolerance must be positive")
    analytic = {"exp": linalg.expm, "log": linalg.logm, "sin": linalg.sinm,
                "cos": linalg.cosm, "sinh": linalg.sinhm, "cosh": linalg.coshm}
    if isinstance(fun, str):
        if fun not in analytic or args:
            raise ValueError("Supported operation name is required")
        result, error = analytic[fun](matrix), 0.0
    elif callable(fun):
        signature = inspect.signature(fun)
        has_derivatives = True
        try:
            signature.bind(np.array([1.0]), 0, *args)
        except TypeError:
            has_derivatives = False
        if has_derivatives:
            t, q = linalg.schur(matrix, output="complex")
            eig = np.diag(t)
            if eig.size and np.all(np.abs(eig - eig[0]) <= np.finfo(float).eps * max(abs(eig[0]), 1)):
                nilpotent = t - eig[0] * np.eye(len(eig))
                power = np.eye(len(eig), dtype=complex)
                summed = np.zeros(t.shape, dtype=complex)
                for k in range(len(eig)):
                    coefficient = np.asarray(fun(eig[0], k, *args)).item() / factorial(k)
                    summed += coefficient * power
                    power = power @ nilpotent
                result, error = np.real_if_close(q @ summed @ q.conj().T), 0.0
            else:
                result, error = linalg.funm(matrix, lambda x: fun(x, 0, *args), disp=False)
        else:
            result, error = linalg.funm(matrix, lambda x: fun(x, *args), disp=False)
    else:
        raise TypeError("Supported name or callable is required")
    return _outputs(nargout, result, int(error > tol), {"errorEstimate": float(error)})


def _embed_basis(rotated, norms, *, economy, threshold):
    rows, columns = rotated.shape
    active = np.flatnonzero(norms > threshold)
    if len(active) > rows:
        raise ValueError("Factors could not be reliably separated at working precision")
    basis = rotated[:, active] / norms[active]
    if economy:
        width = min(rows, columns)
    else:
        width = rows
    if width > len(active):
        complement = linalg.null_space(basis.conj().T)
        basis = np.column_stack((basis, complement[:, :width - len(active)]))
    diag = np.zeros((width, columns), dtype=float)
    diag[np.arange(len(active)), active] = norms[active]
    return basis, diag


def gsvd(a, b, mode=None, *, nargout=1):
    """Compute generalized singular values or factors for a full-column-rank stacked pair.

    For five outputs, A=U*C*X.H and B=V*S*X.H. Use 'econ' or 0 for economy factors.

    Example: gsvd([[2, 0], [0, 3]], eye(2), nargout=5)
    """
    left, right = (_finite_matrix(x, square=False) for x in (a, b))
    if left.shape[1] != right.shape[1] or not left.shape[1]:
        raise ValueError("A and B must have the same positive column count")
    if mode not in (None, 0, "econ") or nargout not in (1, 5):
        raise ValueError("Choose one or five outputs, and optionally 'econ'")
    stack = np.vstack((left, right))
    n = left.shape[1]
    if np.linalg.matrix_rank(stack) != n:
        raise ValueError("This GSVD form requires the stacked pair to have full column rank")
    q, r = linalg.qr(stack, mode="economic")
    qa, qb = q[:len(left)], q[len(left):]
    _, w = linalg.eigh(qa.conj().T @ qa)
    ax, bx = qa @ w, qb @ w
    c, s = (np.linalg.norm(z, axis=0) for z in (ax, bx))
    threshold = np.finfo(c.dtype).eps * max(stack.shape) * 4
    with np.errstate(divide="ignore"):
        sigma = np.where(c <= threshold, 0.0, c / np.where(s <= threshold, 0.0, s))
    if nargout == 1:
        return sigma.reshape(-1, 1)
    u, cm = _embed_basis(ax, c, economy=mode is not None, threshold=threshold)
    v, sm = _embed_basis(bx, s, economy=mode is not None, threshold=threshold)
    return u, v, r.conj().T @ w, cm, sm


def _append_columns(u, s, v, d):
    projected = u.conj().T @ d
    remainder = d - u @ projected
    # Repeat the projection to keep the new basis orthogonal to the old one.
    correction = u.conj().T @ remainder
    projected += correction
    remainder -= u @ correction
    q, singular, h = linalg.svd(remainder, full_matrices=False)
    dtype = np.result_type(u, s, v, d)
    upper = np.finfo(singular.dtype).eps * max(d.shape) * max(np.linalg.norm(d, 2), singular.max(initial=0), 1)
    keep = min(np.count_nonzero(singular > upper), u.shape[0] - u.shape[1])
    q, r = q[:, :keep], singular[:keep, None] * h[:keep]
    core = np.block([[np.diag(s), projected], [np.zeros((keep, len(s)), dtype=dtype), r]])
    new_u, new_s, vh = linalg.svd(core, full_matrices=False)
    return np.column_stack((u, q)) @ new_u, new_s, linalg.block_diag(v, np.eye(d.shape[1])) @ vh.conj().T


def svdappend(u, s, v, d, *, Shape="columns"):
    """Revise an economy SVD after appending columns or rows without reconstructing the old matrix.

    Example: svdappend(eye(2), [3, 1], eye(2), [[2], [0]])
    """
    u, v, d = [_finite_matrix(x, square=False) for x in (u, v, d)]
    values = np.asarray(s)
    if values.ndim == 2 and values.shape == (u.shape[1], u.shape[1]):
        if np.any(values != np.diag(np.diag(values))):
            raise ValueError("S must be diagonal or a vector")
        values = np.diag(values)
    s = _entries(values, "singular values")
    if np.iscomplexobj(s) or not np.all(np.isfinite(s) & (s >= 0)) or s.size != u.shape[1] or s.size != v.shape[1]:
        raise ValueError("Factors must be economy SVD factors with corresponding real singular values")
    if Shape == "columns" and d.shape[0] == u.shape[0]:
        return _append_columns(u, s, v, d)
    if Shape == "rows" and d.shape[1] == v.shape[0]:
        new_v, new_s, new_u = _append_columns(v, s, u, d.conj().T)
        return new_u, new_s, new_v
    raise ValueError("Use matching append dimensions and Shape='columns' or 'rows'")


def svdsketch(a, tol=None, *, MaxSubspaceDimension=None, BlockSize=None, NumPowerIterations=1, seed=None, nargout=3):
    """Approximate an SVD with a randomized block range basis and a Frobenius error estimate.

    An explicit seed yields reproducible sketches.

    Example: svdsketch([[1, 2], [2, 4], [3, 6]], 1e-8, seed=5, nargout=4)
    """
    values = _finite_matrix(a, square=False)
    rows, cols = values.shape
    tolerance = np.sqrt(np.finfo(values.real.dtype).eps) if tol is None else _real_scalar(tol, "tolerance")
    if not 0 < tolerance < 1:
        raise ValueError("Tolerance must be strictly between 0 and 1")
    bound = min(rows, cols)
    if MaxSubspaceDimension is not None:
        bound = min(bound, _integer(MaxSubspaceDimension, 1, "maximum subspace dimension"))
    width = min(bound or 1, 8) if BlockSize is None else _integer(BlockSize, 1, "block size")
    power = _integer(NumPowerIterations, 0, "power iterations")
    generator = np.random.default_rng(seed)
    q = np.empty((rows, 0), dtype=values.dtype)
    total = np.linalg.norm(values)
    residual = values.copy()
    error = float(total > 0)
    while q.shape[1] < bound and error > tolerance:
        size = min(width, bound - q.shape[1])
        sketch = residual @ generator.standard_normal((cols, size))
        for _ in range(power):
            sketch, _ = linalg.qr(sketch, mode="economic")
            sketch = residual @ (residual.conj().T @ sketch)
        sketch -= q @ (q.conj().T @ sketch)
        candidate, r = linalg.qr(sketch, mode="economic", pivoting=True)[:2]
        diagonal = np.abs(np.diagonal(r))
        rank = np.count_nonzero(diagonal > np.finfo(values.real.dtype).eps * max(values.shape) * diagonal.max(initial=0))
        if rank == 0:
            break
        q = np.column_stack((q, candidate[:, :rank]))
        residual = values - q @ (q.conj().T @ values)
        error = float(np.linalg.norm(residual) / total)
    left, s, vh = linalg.svd(q.conj().T @ values, full_matrices=False)
    return _outputs(nargout, q @ left, np.diag(s), vh.conj().T, error)


def rosser(typename="double"):
    """Return Rosser's symmetric 8-by-8 matrix for testing eigenvalue solvers.

    Example: rosser("single")
    """
    if typename not in ("single", "double"):
        raise ValueError("Use single or double")
    return np.array([
        [611, 196, -192, 407, -8, -52, -49, 29],
        [196, 899, 113, -192, -71, -43, -8, -44],
        [-192, 113, 899, 196, 61, 49, 8, 52],
        [407, -192, 196, 611, 8, 44, 59, -23],
        [-8, -71, 61, 8, 411, -599, 208, 208],
        [-52, -43, 49, 44, -599, 411, 208, 208],
        [-49, -8, 8, 59, 208, 208, 99, -911],
        [29, -44, 52, -23, 208, 208, -911, 99],
    ], dtype=np.float32 if typename == "single" else np.float64)


def gallery(name, *args):
    """Construct selected test matrices.

    Supported names: lehmer, minij, lotkin, tridiag, poisson, circul and
    kms. The final type can be 'single' or 'double'.

    Example: gallery("tridiag", 5, -1, 2, -1)
    """
    if not isinstance(name, str):
        raise ValueError("Supply a named gallery matrix")
    dtype = np.float64
    if args and isinstance(args[-1], str):
        if args[-1] not in ("single", "double"):
            raise ValueError("Use single or double")
        dtype = np.float32 if args[-1] == "single" else np.float64
        args = args[:-1]
    name = name.casefold()
    if name == "circul":
        if len(args) != 1:
            raise ValueError("circul accepts one row vector")
        row = _entries(args[0], "first row")
        return linalg.circulant(np.r_[row[:1], row[:0:-1]]).astype(np.result_type(dtype, np.complex64) if np.iscomplexobj(row) else dtype)
    if not args:
        raise ValueError("Supply a positive matrix size")
    n = _integer(args[0], 1, "size")
    i = np.arange(1, n + 1, dtype=dtype)
    if name in ("lehmer", "minij", "lotkin", "poisson") and len(args) == 1:
        if name in ("minij", "lehmer"):
            minimum = np.minimum.outer(i, i)
            return minimum / np.maximum.outer(i, i) if name == "lehmer" else minimum
        if name == "lotkin":
            output = (1 / (i[:, None] + i - 1)).astype(dtype)
            output[0] = 1
            return output
        tridiagonal = sparse.diags([np.full(n-1, -1), np.full(n, 2), np.full(n-1, -1)], [-1, 0, 1], dtype=dtype)
        unit = sparse.eye(n, dtype=dtype)
        return (sparse.kron(unit, tridiagonal) + sparse.kron(tridiagonal, unit)).tocsc()
    if name == "tridiag" and len(args) in (1, 4):
        diagonals = (-1, 2, -1) if len(args) == 1 else args[1:]
        diagonals = [np.broadcast_to(v, (size,)) for v, size in zip(diagonals, (n - 1, n, n - 1))]
        kind = np.result_type(dtype, np.complex64) if any(np.iscomplexobj(z) for z in diagonals) else dtype
        return sparse.diags(diagonals, [-1, 0, 1], dtype=kind, format="csc")
    if name == "kms" and len(args) in (1, 2):
        rho = .5 if len(args) == 1 else np.asarray(args[1]).item()
        column = (rho ** np.arange(n))
        return linalg.toeplitz(column, column.conj()).astype(np.result_type(dtype, np.complex64) if np.iscomplexobj(column) else dtype)
    raise ValueError("Unsupported gallery matrix name or argument combination")
