"""Dense Lyapunov and Riccati equations for linear control design."""

import numpy as np

from .constrained_optimization import _count, _outputs
from .linear_systems import _matrix
from .system_design import _state_input


def _descriptor(a, q, e):
    if e is None or not np.size(e):
        return a, q
    matrix = _matrix(e, "E")
    if matrix.shape != a.shape:
        raise ValueError("E must have the shape of A")
    a, q = np.linalg.solve(matrix, a), np.linalg.solve(matrix, q)
    return a, np.linalg.solve(matrix, q.conj().T).conj().T


def _lyapunov(A, B, C, E, discrete):
    from scipy.linalg import schur, solve_continuous_lyapunov, solve_discrete_lyapunov
    from scipy.linalg import solve_sylvester, solve_triangular

    a, b = _matrix(A, "A"), _matrix(B, "B")
    if not a.size or a.shape[0] != a.shape[1]:
        raise ValueError("A must be a nonempty square matrix")
    if C is None or not np.size(C):
        if b.shape != a.shape:
            raise ValueError("Q must have the shape of A")
        a, q = _descriptor(a, b, E)
        result = solve_discrete_lyapunov(a, q) if discrete else solve_continuous_lyapunov(a, -q)
        left = a @ result
        residual = left @ a.conj().T - result + q if discrete else left + result @ a.conj().T + q
        scale = max(np.linalg.norm(q), np.linalg.norm(left), np.finfo(float).tiny)
    else:
        c = _matrix(C, "C")
        if E is not None and np.size(E):
            raise ValueError("E is used with the Lyapunov form only")
        if not b.size or b.shape[0] != b.shape[1] or c.shape != (a.shape[0], b.shape[0]):
            raise ValueError("B must be square and C must match the dimensions of A and B")
        if discrete:
            left, u = schur(a, output="complex")
            right, v = schur(b, output="complex")
            f = u.conj().T @ c @ v
            x = np.empty_like(f)
            eye = np.eye(len(a))
            for j in range(len(b)):
                rhs = f[:, j] + left @ (x[:, :j] @ right[:j, j])
                x[:, j] = solve_triangular(eye - right[j, j] * left, rhs)
            result = u @ x @ v.conj().T
            if not any(np.iscomplexobj(m) for m in (a, b, c)):
                result = result.real
            residual = a @ result @ b - result + c
        else:
            result = solve_sylvester(a, b, -c)
            residual = a @ result + result @ b + c
        scale = max(np.linalg.norm(c), np.linalg.norm(result), np.finfo(float).tiny)
    if not np.isfinite(result).all() or np.linalg.norm(residual) > 1e-8 * scale:
        raise ValueError("The matrix equation did not produce an accurate finite solution")
    return result


def lyap(A, B, C=None, E=None):
    """Solve A X + X Aᴴ + B = 0, or A X + X B + C = 0.

    Use (A, Q, [], E) for A X Eᴴ + E X Aᴴ + Q = 0 with nonsingular E.
    Supports finite real and complex dense coefficients.

    Example: X = lyap([[-1, 0], [0, -2]], eye(2))
    """
    return _lyapunov(A, B, C, E, False)


def dlyap(A, B, C=None, E=None):
    """Solve A X Aᴴ - X + B = 0, or A X B - X + C = 0.

    Use (A, Q, [], E) for A X Aᴴ - E X Eᴴ + Q = 0 with nonsingular E.

    Example: X = dlyap(0.5, 1)
    """
    return _lyapunov(A, B, C, E, True)


def lyapchol(A, B, E=None, *, return_residual=False):
    """Factor the continuous Lyapunov solution X = Rᴴ R from input matrix B.

    Uses Q = B Bᴴ. Requires a stable pencil and a positive definite
    solution. Use return_residual=True for (R, relative Frobenius residual).

    Example: R = lyapchol([[-1, 0], [0, -2]], eye(2))
    """
    from scipy.linalg import cholesky, eigvals

    a, b = _state_input(A, B)
    e = np.eye(len(a)) if E is None or not np.size(E) else _matrix(E, "E")
    if e.shape != a.shape or np.any(eigvals(a, e).real >= 0):
        raise ValueError("The pencil (A,E) must be stable")
    q = b @ b.conj().T
    x = lyap(a, q, E=e)
    r = cholesky((x + x.conj().T) / 2)
    term = a @ (r.conj().T @ r) @ e.conj().T
    residual = np.linalg.norm(term + term.conj().T + q) / np.linalg.norm(q)
    return (r, residual) if return_residual else r


def _riccati(A, B, Q, R, S, E, *, discrete, balanced):
    from scipy.linalg import eigvals, solve_continuous_are, solve_discrete_are

    a, b = _state_input(A, B)
    q = _matrix(Q, "Q")
    r = np.eye(b.shape[1]) if R is None or not np.size(R) else _matrix(R, "R")
    s = np.zeros_like(b) if S is None or not np.size(S) else _matrix(S, "S", column=b.shape[1] == 1)
    e = np.eye(len(a)) if E is None or not np.size(E) else _matrix(E, "E")
    if q.shape != a.shape or e.shape != a.shape or r.shape != (b.shape[1], b.shape[1]) or s.shape != b.shape:
        raise ValueError("Riccati matrices have incompatible dimensions")
    solve = solve_discrete_are if discrete else solve_continuous_are
    x = solve(a, b, q, r, e=e, s=s, balanced=balanced)
    bhx = b.conj().T @ x
    if discrete:
        gain = np.linalg.solve(r + bhx @ b, bhx @ a + s.conj().T)
    else:
        gain = np.linalg.solve(r, bhx @ e + s.conj().T)
    poles = eigvals(a - b @ gain, e).reshape(-1, 1)
    return x, gain, poles


def care(A, B, Q, R=None, S=None, E=None, *, nargout=1):
    """Solve a dense continuous algebraic Riccati equation for its stabilizing solution.

    R defaults to identity, S to zero and E to identity. Outputs by nargout
    are the solution, closed-loop poles, gain and a success report.

    Example: X, L, G = care(0, 1, 1, nargout=3)
    """
    count = _count(nargout, 4)
    x, gain, poles = _riccati(A, B, Q, R, S, E, discrete=False, balanced=True)
    return _outputs(count, x, poles, gain, 0)


def dare(A, B, Q, R, S=None, E=None, *, nargout=1):
    """Solve a dense discrete algebraic Riccati equation for its stabilizing solution.

    S defaults to zero and E to identity. Outputs by nargout are the
    solution, closed-loop poles, gain and a success report.

    Example: X, L, G = dare(1, 1, 1, 1, nargout=3)
    """
    count = _count(nargout, 4)
    x, gain, poles = _riccati(A, B, Q, R, S, E, discrete=True, balanced=True)
    return _outputs(count, x, poles, gain, 0)


def icare(A, B, Q, R=None, S=None, E=None, G=None, *, nargout=1, scaling=True):
    """Solve the stabilizing continuous Riccati equation with optional S and E.

    Supports the standard dense problem with G omitted or zero. nargout
    selects the solution, gain, closed-loop poles and solver diagnostics.
    Use scaling=False to disable SciPy balancing.

    Example: X, K, L = icare(0, 1, 1, 2, nargout=3)
    """
    if G is not None and np.any(_matrix(G, "G")):
        raise ValueError("icare supports only the standard problem with G equal to zero")
    count = _count(nargout, 4)
    x, gain, poles = _riccati(A, B, Q, R, S, E, discrete=False, balanced=bool(scaling))
    return _outputs(count, x, gain, poles, {"Report": 0, "balanced": bool(scaling)})


def idare(A, B, Q, R, S=None, E=None, *, nargout=1, scaling=True):
    """Solve the stabilizing discrete Riccati equation with optional S and E.

    nargout selects the solution, gain, closed-loop poles and solver
    diagnostics. Use scaling=False to disable SciPy balancing.

    Example: X, K, L = idare(1, 1, 1, 2, nargout=3)
    """
    count = _count(nargout, 4)
    x, gain, poles = _riccati(A, B, Q, R, S, E, discrete=True, balanced=bool(scaling))
    return _outputs(count, x, gain, poles, {"Report": 0, "balanced": bool(scaling)})
