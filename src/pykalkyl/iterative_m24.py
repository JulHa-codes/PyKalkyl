"""CPU Krylov solvers and partial eigenvalue and singular-value decompositions."""

import numpy as np
from scipy import linalg, sparse as sp
from scipy.sparse import linalg as sla

from .catalog import _integer
from .matrix_decompositions_m24 import _rhs
from .sparse_m24 import _matrix


def _coefficient(a, square=False):
    matrix = _matrix(a)
    if sp.issparse(matrix):
        matrix = matrix.tocsc()
        values = matrix.data[:matrix.nnz]
    else:
        values = matrix
    if not np.isfinite(values).all() or not all(matrix.shape):
        raise ValueError("Matrix must be finite and nonempty")
    if square and matrix.shape[0] != matrix.shape[1]:
        raise ValueError("The matrix is not square")
    return matrix.astype(float, copy=False) if matrix.dtype.kind in "biu" else matrix


def _inverter(matrix, n, dtype):
    if matrix is None:
        return None
    matrix = _coefficient(matrix, square=True).astype(dtype, copy=False)
    if matrix.shape != (n, n):
        raise ValueError("Preconditioner size must match the system")
    if sp.issparse(matrix):
        try:
            factor = sla.splu(matrix)
        except RuntimeError:
            raise ValueError("Preconditioner must be nonsingular") from None
        solve = factor.solve
        return sla.LinearOperator(matrix.shape, matvec=solve, rmatvec=lambda x: solve(x, "H"), dtype=dtype)
    with np.errstate(over="ignore"):
        factor = linalg.lu_factor(matrix)
    if np.any(np.diag(factor[0]) == 0):
        raise ValueError("Preconditioner must be nonsingular")
    return sla.LinearOperator(matrix.shape, matvec=lambda x: linalg.lu_solve(factor, x),
                              rmatvec=lambda x: linalg.lu_solve(factor, x, trans=2), dtype=dtype)


def _system(a, b, tol, maxit, m1, m2, x0, *, square):
    matrix = _coefficient(a, square)
    n = matrix.shape[1]
    rhs = _rhs(b, matrix.shape[0], one=True)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Tolerance must be positive and finite")
    steps = min(n, 20) if maxit is None else _integer(maxit, 1, "Iteration limit")
    dtypes = [matrix.dtype, rhs.dtype]
    dtypes += [_matrix(value).dtype for value in (m1, m2) if value is not None]
    if x0 is not None:
        x0 = _rhs(x0, n, one=True).ravel()
        dtypes.append(x0.dtype)
    dtype = np.result_type(*dtypes)
    matrix = matrix.astype(dtype, copy=False)
    first, second = [_inverter(value, n, dtype) for value in (m1, m2)]
    return matrix, rhs, steps, first, second, x0


def _solver_result(result, b, flag, residual, steps, nargout):
    if b.ndim == 2:
        result = result[:, None]
    return result if nargout == 1 else (result, flag, residual, steps)[:nargout]


def _iterative(method, a, b, tol, maxit, m1, m2, x0, nargout, restart=None):
    if nargout not in ({1, 2, 3} if method == "gmres" else {1, 2, 3, 4}):
        raise ValueError("Select an output count supported by the solver")
    matrix, rhs, maxit, first, second, x0 = _system(a, b, tol, maxit, m1, m2, x0, square=True)
    rhs_vector = rhs.ravel()
    norm = np.linalg.norm(rhs_vector)
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    options = dict(rtol=tol, maxiter=maxit, callback=count)
    if method == "qmr":
        identity = sla.aslinearoperator(sp.eye(matrix.shape[0], dtype=matrix.dtype, format="csc"))
        options.update(M1=first if first is not None else identity,
                       M2=second if second is not None else identity)
    else:
        preconditioner = second @ first if first is not None and second is not None else (
            first if first is not None else second)
        options["M"] = preconditioner
    if method == "gmres":
        size = matrix.shape[0]
        restart = size if restart is None else min(_integer(restart, 1, "Restart"), size)
        options.update(restart=restart, callback_type="x", maxiter=maxit if restart < size else 1)
        if restart == size:
            options["restart"] = min(restart, maxit)
    if method == "minres" and np.iscomplexobj(matrix):
        raise ValueError("minres supports real symmetric matrices")
    if norm == 0:
        return _solver_result(np.zeros_like(rhs_vector, dtype=matrix.dtype), rhs, 0, 0.0, 0, nargout)
    try:
        if method == "tfqmr" and preconditioner is not None:
            # Solve for a right-preconditioned correction to keep the backend's
            # stopping test in the coordinates of the original residual.
            offset = np.zeros(matrix.shape[1], dtype=matrix.dtype) if x0 is None else x0
            operator = sla.aslinearoperator(matrix) @ preconditioner
            options["M"] = None
            correction, status = sla.tfqmr(operator, rhs_vector - matrix @ offset, **options)
            result = offset + preconditioner @ correction
        else:
            result, status = getattr(sla, method)(matrix, rhs_vector, x0=x0, **options)
    except RuntimeError as err:
        raise ValueError(str(err)) from None
    relative = np.linalg.norm(rhs_vector - matrix @ result) / norm
    flag = 0 if relative <= tol else (4 if status < 0 or not np.isfinite(relative) else 1)
    # SciPy's BiCGSTAB can converge at its half-step before invoking the callback.
    if method == "bicgstab" and flag == 0:
        start = rhs_vector if x0 is None else rhs_vector - matrix @ x0
        if np.linalg.norm(start) > tol * norm:
            iterations = max(1, iterations)
    return _solver_result(result, rhs, flag, relative, iterations, nargout)


def pcg(a, b, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a positive definite system with preconditioned conjugate gradients.

    Example: pcg(sparse([[4, 1], [1, 3]]), [1, 2], nargout=4)
    """
    return _iterative("cg", a, b, tol, maxit, m1, m2, x0, nargout)


def gmres(a, b, restart=None, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a square system with optional restarted GMRES, preconditioning and initial guess.

    Request up to three outputs for the solution, flag and true relative residual.

    Example: gmres([[4, 1], [-2, 3]], [1, 2], nargout=3)
    """
    return _iterative("gmres", a, b, tol, maxit, m1, m2, x0, nargout, restart)


def bicg(a, b, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a square linear system with biconjugate gradients.

    Example: bicg([[4, 1], [-2, 3]], [1, 2], nargout=4)
    """
    return _iterative("bicg", a, b, tol, maxit, m1, m2, x0, nargout)


def bicgstab(a, b, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a square linear system with stabilized biconjugate gradients.

    Example: bicgstab([[4, 1], [-2, 3]], [1, 2], nargout=3)
    """
    return _iterative("bicgstab", a, b, tol, maxit, m1, m2, x0, nargout)


def cgs(a, b, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a square linear system with conjugate gradients squared.

    Example: cgs([[4, 1], [-2, 3]], [1, 2], nargout=4)
    """
    return _iterative("cgs", a, b, tol, maxit, m1, m2, x0, nargout)


def minres(a, b, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a real symmetric linear system with minimum residual iteration.

    Example: minres([[4, 1], [1, -3]], [1, 2], nargout=4)
    """
    return _iterative("minres", a, b, tol, maxit, m1, m2, x0, nargout)


def qmr(a, b, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a square linear system with quasi-minimal residual iteration.

    Example: qmr([[4, 1], [-2, 3]], [1, 2], nargout=4)
    """
    return _iterative("qmr", a, b, tol, maxit, m1, m2, x0, nargout)


def tfqmr(a, b, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a square linear system with transpose-free quasi-minimal residual iteration.

    Example: tfqmr([[4, 1], [-2, 3]], [1, 2], 1e-6, 12, nargout=3)
    """
    return _iterative("tfqmr", a, b, tol, maxit, m1, m2, x0, nargout)


def lsqr(a, b, tol=1e-6, maxit=None, m1=None, m2=None, x0=None, *, nargout=1):
    """Solve a rectangular least-squares system using LSQR, with right preconditioning.

    Example: lsqr(sparse([[1, 0], [0, 1], [1, 1]]), [1, 2, 3], nargout=4)
    """
    if nargout not in {1, 2, 3, 4}:
        raise ValueError("lsqr supports up to four outputs")
    matrix, rhs, maxit, first, second, x0 = _system(a, b, tol, maxit, m1, m2, x0, square=False)
    offset = np.zeros(matrix.shape[1], dtype=matrix.dtype) if x0 is None else x0
    preconditioner = second @ first if first is not None and second is not None else (
        first if first is not None else second)
    operator = sla.aslinearoperator(matrix)
    if preconditioner is not None:
        operator = operator @ preconditioner
    target = rhs.ravel()
    result, status, steps, *_ = sla.lsqr(operator, target - matrix @ offset, atol=tol, btol=tol, iter_lim=maxit)
    if preconditioner is not None:
        result = preconditioner @ result
    result += offset
    norm = np.linalg.norm(target)
    relative = np.linalg.norm(target - matrix @ result) / (norm or 1)
    flag = 0 if status in {0, 1, 2, 4, 5} else (1 if status == 7 else 4)
    return _solver_result(result, rhs, flag, relative, steps, nargout)


_TARGETS = {
    "largestabs": ("LM", lambda x: -np.abs(x)), "smallestabs": ("SM", np.abs),
    "largestreal": ("LR", lambda x: -x.real), "smallestreal": ("SR", lambda x: x.real),
    "largestimag": ("LI", lambda x: -x.imag), "smallestimag": ("SI", lambda x: x.imag),
}


def _spectral_options(k, tol, maxiter, limit):
    k = min(6, limit) if k is None else _integer(k, 1, "Number requested")
    if k > limit or not np.isfinite(tol) or tol < 0:
        raise ValueError("Requested count must fit the matrix and tolerance must be nonnegative")
    return k, None if maxiter is None else _integer(maxiter, 1, "Iteration limit")


def _hermitian(a):
    if sp.issparse(a):
        difference = a - a.conj().T
        return not np.any(difference.data)
    return np.array_equal(a, a.conj().T)


def _as_dense(a):
    return a.toarray() if sp.issparse(a) else a


def eigs(a, *args, k=None, sigma="largestabs", b=None, tol=0, maxiter=None, nargout=1):
    """Find selected ordinary or generalized eigenpairs of explicit square matrices.

    Target largest/smallest abs, real or imag, or a finite numeric shift. Sparse
    partial generalized problems use Hermitian A and positive definite B.

    Example: eigs(sparse([[4, 1], [1, 4]]), 1, 'largestabs', nargout=2)
    """
    a = _coefficient(a, square=True)
    n = a.shape[0]
    if args and (sp.issparse(args[0]) or np.ndim(args[0]) == 2):
        b, *args = args
    if len(args) > 2 or nargout not in {1, 2, 3}:
        raise ValueError("Use optional k and sigma with up to three outputs")
    if args:
        k = args[0]
    if len(args) == 2:
        sigma = args[1]
    b = _coefficient(b, square=True) if b is not None else None
    if b is not None and b.shape != a.shape:
        raise ValueError("The generalized eigenproblem requires matching square matrices")
    k, maxiter = _spectral_options(k, tol, maxiter, n)
    hermitian = _hermitian(a) and (b is None or _hermitian(b))
    if isinstance(sigma, str):
        if sigma not in _TARGETS:
            raise ValueError("Unknown eigenvalue target")
        which, priority = _TARGETS[sigma]
        shift = None
    else:
        if np.ndim(sigma) != 0 or not np.isfinite(sigma):
            raise ValueError("Eigenvalue shift must be a finite scalar")
        shift = complex(sigma) if np.iscomplexobj(sigma) else float(sigma)
        if isinstance(shift, complex) and not np.iscomplexobj(a):
            a = a.astype(complex)
        which, priority = "LM", lambda values: np.abs(values - shift)
    flag = 0
    if k >= n - 1:
        values, vectors = linalg.eig(_as_dense(a), _as_dense(b))
    else:
        if hermitian and not isinstance(shift, complex):
            which = {"LR": "LA", "SR": "SA", "LI": "LM", "SI": "SM"}.get(which, which)
            solve = sla.eigsh
        elif b is not None:
            raise ValueError("Sparse partial generalized eigenpairs require Hermitian matrices")
        else:
            solve = sla.eigs
        try:
            values, vectors = solve(a, k=k, M=b, sigma=shift, which=which, tol=tol, maxiter=maxiter)
        except sla.ArpackNoConvergence as err:
            if nargout < 3 or err.eigenvalues is None or err.eigenvectors is None:
                raise ValueError("Requested eigenpairs did not converge") from None
            values, vectors, flag = err.eigenvalues, err.eigenvectors, 1
        except (RuntimeError, sla.ArpackError) as err:
            raise ValueError(str(err)) from None
    order = np.argsort(priority(values), kind="stable")[:k]
    values = np.real_if_close(values[order])
    if nargout == 1:
        return values
    return (vectors[:, order], np.diag(values), flag)[:nargout]


def svds(a, k=None, sigma="largest", *, tol=0, maxiter=None, nargout=1):
    """Find the largest or smallest singular values and optional left/right factors.

    Example: svds(sparse([[3, 0], [0, 1], [0, 0]]), 1, nargout=3)
    """
    a = _coefficient(a)
    limit = min(a.shape)
    k, maxiter = _spectral_options(k, tol, maxiter, limit)
    if sigma == 0 or sigma == "smallest":
        which = "SM"
    elif sigma == "largest":
        which = "LM"
    else:
        raise ValueError("Singular value target must be largest, smallest or 0")
    if nargout not in {1, 3, 4}:
        raise ValueError("svds returns singular values or three factors with an optional flag")
    if k == limit:
        u, s, vh = linalg.svd(_as_dense(a), full_matrices=False)
    else:
        try:
            u, s, vh = sla.svds(a, k=k, which=which, tol=tol, maxiter=maxiter, rng=np.random.default_rng(0))
        except (sla.ArpackError, RuntimeError) as err:
            raise ValueError(f"Singular-value iteration failed: {err}") from None
    order = np.argsort(s if which == "SM" else -s, kind="stable")[:k]
    s = s[order]
    if nargout == 1:
        return s
    return (u[:, order], np.diag(s), vh[order].conj().T, 0)[:nargout]
