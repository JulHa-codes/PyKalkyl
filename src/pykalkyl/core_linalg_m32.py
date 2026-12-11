"""M32 matrix operators, factorizations, vector calculus and quadric surface grids."""

import numpy as np
from scipy import linalg

from .comms_util_m28 import number, real, ret
from .statistical_learning import _outputs


def _matrix(value, label="A", square=False):
    a = np.atleast_2d(number(value, label))
    if a.ndim != 2:
        raise ValueError(f"{label} must be a matrix")
    if square and a.shape[0] != a.shape[1]:
        raise ValueError(f"{label} must be square")
    return a


def ldl(A, *, nargout=3):
    """LDL' factorization of a symmetric/Hermitian matrix; returns L, D, P with P*A*P' = L*D*L'.

    Example: L, D, P = ldl([[4, 1, 2], [1, 3, 0], [2, 0, 5]], nargout=3)
    """
    a = _matrix(A, "A", True)
    if not np.allclose(a, a.conj().T):
        raise ValueError("A must be symmetric or Hermitian")
    lu, d, perm = linalg.ldl(a)
    lower = lu[perm]
    return _outputs(nargout, lower, d, np.eye(len(perm))[perm])


def cdf2rdf(V, D, *, nargout=2):
    """Turn complex-conjugate eigenpairs (V, D) into real form with 2x2 blocks; returns V, D.

    Example: V, D = cdf2rdf([[1, 1], [1j, -1j]], [[1j, 0], [0, -1j]], nargout=2)
    """
    v, d = _matrix(V, "V", True), _matrix(D, "D", True)
    if v.shape != d.shape:
        raise ValueError("V and D must have the same size")
    n = len(v)
    vr, dr = np.array(v, dtype=complex), np.array(d, dtype=complex)
    ev = np.diag(d)
    j = 0
    while j < n:
        if abs(ev[j].imag) > 0 and ev[j].imag > 0 and j + 1 < n and np.isclose(ev[j + 1], np.conj(ev[j])):
            a, b = ev[j].real, ev[j].imag
            col = v[:, j]
            vr[:, j], vr[:, j + 1] = col.real, col.imag
            dr[j:j + 2, j:j + 2] = [[a, b], [-b, a]]
            j += 2
        else:
            j += 1
    if np.abs(vr.imag).max() > 1e-12 * max(np.abs(vr).max(), 1) or np.abs(dr.imag).max() > 1e-12 * max(np.abs(dr).max(), 1):
        raise ValueError("Eigenvalues must be real or appear as adjacent conjugate pairs (positive imaginary part first)")
    return _outputs(nargout, vr.real, dr.real)


def _grid_args(args, dims, name):
    if len(args) == 2 * dims:
        coords, fields = args[:dims], args[dims:]
    elif len(args) == dims:
        coords, fields = None, args
    else:
        raise ValueError(f"Use {name}(F1..F{dims}) or {name}(X.., F1..F{dims})")
    fs = [real(f, "field") for f in fields]
    if any(f.shape != fs[0].shape or f.ndim != dims for f in fs):
        raise ValueError(f"Fields must be {dims}-D arrays of equal size")
    if min(fs[0].shape) < 2:
        raise ValueError("Each dimension needs at least two samples")
    axes = []
    for k in range(dims):
        # meshgrid layout: x runs along axis 1, y along axis 0, z along axis 2
        axis = {0: 1, 1: 0, 2: 2}[k]
        if coords is None:
            axes.append(np.arange(fs[0].shape[axis], dtype=float))
        else:
            c = real(coords[k], "coordinate")
            if c.shape != fs[0].shape:
                raise ValueError("Coordinates must match the field size")
            axes.append(c[0, :] if dims == 2 and k == 0 else c[:, 0] if dims == 2 and k == 1 else
                        c[0, :, 0] if k == 0 else c[:, 0, 0] if k == 1 else c[0, 0, :])
    return fs, axes


def _d(field, axes, k):
    axis = {0: 1, 1: 0, 2: 2}[k]
    return np.gradient(field, axes[k], axis=axis)


def curl(*args, nargout=None):
    """Curl of a vector field on a meshgrid: curl(X,Y,U,V) -> curlz, cav; curl(X,Y,Z,U,V,W) -> cx, cy, cz, cav.

    Example: cz, cav = curl([[0, 1], [0, 1]], [[0, 0], [1, 1]], [[0, 0], [1, 1]], [[0, 1], [0, 1]], nargout=2)
    """
    dims = 2 if len(args) in (2, 4) else 3
    fs, ax = _grid_args(args, dims, "curl")
    if dims == 2:
        cz = _d(fs[1], ax, 0) - _d(fs[0], ax, 1)
        return _outputs(nargout or 1, cz, cz / 2)
    u, v, w = fs
    cx = _d(w, ax, 1) - _d(v, ax, 2)
    cy = _d(u, ax, 2) - _d(w, ax, 0)
    cz = _d(v, ax, 0) - _d(u, ax, 1)
    cav = 0.5 * np.sqrt(cx ** 2 + cy ** 2 + cz ** 2)
    return _outputs(nargout or 1, cx, cy, cz, cav)


def divergence(*args):
    """Divergence of a vector field on a meshgrid: divergence(X,Y,U,V) or divergence(X,Y,Z,U,V,W).

    Example: divergence([[0, 1, 2], [0, 1, 2]], [[0, 0, 0], [1, 1, 1]], [[0, 1, 4], [0, 1, 4]], [[0, 0, 0], [1, 1, 1]])
    """
    dims = 2 if len(args) in (2, 4) else 3
    fs, ax = _grid_args(args, dims, "divergence")
    return sum(_d(f, ax, k) for k, f in enumerate(fs))


def charpoly(A):
    """Characteristic polynomial coefficients of a square matrix, highest power first (monic).

    Example: charpoly([[1, 2], [3, 4]])
    """
    a = _matrix(A, "A", True)
    return np.real_if_close(np.poly(a))


def adjoint(A):
    """Classical adjugate (transposed cofactor matrix) of a square matrix.

    Example: adjoint([[1, 2], [3, 4]])
    """
    a = _matrix(A, "A", True)
    n = len(a)
    if n == 1:
        return np.ones((1, 1), dtype=a.dtype)
    out = np.zeros((n, n), dtype=a.dtype)
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(a, i, 0), j, 1)
            out[j, i] = (-1) ** (i + j) * np.linalg.det(minor)
    return np.real_if_close(out)


def mldivide(A, B):
    """Left division A \\ B: exact solve for square nonsingular A, least squares otherwise.

    Example: mldivide([[2, 0], [0, 4]], [2, 4])
    """
    a, b = _matrix(A, "A"), number(B, "B")
    if a.size == 1:
        return ret(np.asarray(b) / a.item())
    vec = b.ndim == 1
    rhs = b.reshape(-1, 1) if vec else b
    if rhs.ndim != 2 or rhs.shape[0] != a.shape[0]:
        raise ValueError("Row counts of A and B must agree")
    if a.shape[0] == a.shape[1] and np.linalg.cond(a) < 1e15:
        x = np.linalg.solve(a, rhs)
    else:
        x = np.linalg.lstsq(a, rhs, rcond=None)[0]
    return ret(x.ravel() if vec else x)


def mrdivide(B, A):
    """Right division B / A = (A.' \\ B.').' for matrices, or plain division for scalars.

    Example: mrdivide([2, 4], [[2, 0], [0, 4]])
    """
    a = _matrix(A, "A")
    if a.size == 1:
        return ret(np.asarray(number(B, "B")) / a.item())
    b = np.atleast_2d(number(B, "B"))
    if b.shape[1] != a.shape[1]:
        raise ValueError("Column counts of B and A must agree")
    x = np.asarray(mldivide(a.T, b.T)).reshape(a.shape[0], -1).T
    return ret(x[0] if np.ndim(B) == 1 else x)


def mpower(A, p):
    """Matrix power: matrix^number, number^matrix, or scalar power.

    Example: mpower([[1, 1], [0, 1]], 3)
    """
    a, b = number(A, "A"), number(p, "p")
    if a.size == 1 and b.size == 1:
        return ret(np.power(a.reshape(()), b.reshape(())) if np.isrealobj(a) and np.isrealobj(b) and (a >= 0 or float(b) == round(float(b)))
                   else np.power(a.astype(complex).reshape(()), b.reshape(())))
    if b.size == 1:
        m = _matrix(a, "A", True)
        e = b.item()
        if np.isreal(e) and float(np.real(e)) == round(float(np.real(e))):
            return np.linalg.matrix_power(m, int(round(float(np.real(e)))))
        out = linalg.fractional_matrix_power(m, e)
        return np.real_if_close(out)
    if a.size == 1:
        return np.real_if_close(linalg.expm(np.log(a.item() + 0j) * _matrix(b, "p", True)))
    raise ValueError("At least one operand must be a scalar")


def mtimes(A, B):
    """Matrix product A*B (scalars multiply elementwise).

    Example: mtimes([[1, 2], [3, 4]], [[1], [1]])
    """
    a, b = number(A, "A"), number(B, "B")
    if a.size == 1 or b.size == 1:
        return ret(a * b)
    if a.ndim > 2 or b.ndim > 2:
        raise ValueError("Operands must be at most 2-D")
    a2, b2 = np.atleast_2d(a), np.atleast_2d(b)
    if a2.shape[1] != b2.shape[0]:
        raise ValueError("Inner dimensions must agree")
    return ret(a2 @ b2)


def _pair(a, b):
    x, y = number(a, "A"), number(b, "B")
    try:
        return np.broadcast_arrays(x, y)
    except ValueError:
        raise ValueError("Operands must have compatible sizes") from None


def times(A, B):
    """Elementwise product A.*B with broadcasting.

    Example: times([1, 2, 3], [4, 5, 6])
    """
    x, y = _pair(A, B)
    return ret(x * y)


def minus(A, B):
    """Elementwise difference A-B with broadcasting.

    Example: minus([5, 7], 2)
    """
    x, y = _pair(A, B)
    return ret(x - y)


def rdivide(A, B):
    """Elementwise right division A./B (zero divisors raise an error).

    Example: rdivide([6, 8], [2, 4])
    """
    x, y = _pair(A, B)
    if np.any(y == 0):
        raise ValueError("Division by zero")
    return ret(x / y)


def ldivide(A, B):
    """Elementwise left division A.\\B = B./A (zero divisors raise an error).

    Example: ldivide([2, 4], [6, 8])
    """
    return rdivide(B, A)


def power(A, B):
    """Elementwise power A.^B; negative bases with fractional exponents give complex values.

    Example: power([1, 2, 3], 2)
    """
    x, y = _pair(A, B)
    if np.isrealobj(x) and np.isrealobj(y) and np.any((x < 0) & (y != np.round(y))):
        x = x.astype(complex)
    if np.any((x == 0) & (np.real(y) < 0)):
        raise ValueError("Zero raised to a negative power")
    return ret(np.power(x, y))


def _compare(a, b, op):
    x, y = real(a, "A"), real(b, "B")
    try:
        return ret(op(*np.broadcast_arrays(x, y)))
    except ValueError:
        raise ValueError("Operands must have compatible sizes") from None


def eq(A, B):
    """Elementwise A == B as a logical array.

    Example: eq([1, 2, 3], 2)
    """
    return _compare(A, B, np.equal)


def ne(A, B):
    """Elementwise A ~= B as a logical array.

    Example: ne([1, 2, 3], 2)
    """
    return _compare(A, B, np.not_equal)


def lt(A, B):
    """Elementwise A < B as a logical array.

    Example: lt([1, 2, 3], 2)
    """
    return _compare(A, B, np.less)


def le(A, B):
    """Elementwise A <= B as a logical array.

    Example: le([1, 2, 3], 2)
    """
    return _compare(A, B, np.less_equal)


def gt(A, B):
    """Elementwise A > B as a logical array.

    Example: gt([1, 2, 3], 2)
    """
    return _compare(A, B, np.greater)


def ge(A, B):
    """Elementwise A >= B as a logical array.

    Example: ge([1, 2, 3], 2)
    """
    return _compare(A, B, np.greater_equal)


def _count(n):
    a = real(n, "n")
    if a.size != 1 or a != np.round(a) or a < 2 or a > 2000:
        raise ValueError("n must be an integer between 2 and 2000")
    return int(a)


def sphere(n=20, *, nargout=3):
    """Unit-sphere grid X, Y, Z of size (n+1) x (n+1), poles and seam closed exactly.

    Example: X, Y, Z = sphere(10, nargout=3)
    """
    k = _count(n)
    theta = np.arange(-k, k + 1, 2) / k * np.pi
    phi = np.arange(-k, k + 1, 2)[:, None] / k * np.pi / 2
    cosphi = np.cos(phi)
    cosphi[0] = cosphi[-1] = 0
    sintheta = np.sin(theta)
    sintheta[0] = sintheta[-1] = 0
    return _outputs(nargout, cosphi * np.cos(theta), cosphi * sintheta, np.sin(phi) * np.ones((1, k + 1)))


def cylinder(r=(1, 1), n=20, *, nargout=3):
    """Cylinder surface grid for a radius profile r (scalar or vector) with n points around.

    Example: X, Y, Z = cylinder([1, 0.5], 8, nargout=3)
    """
    prof = np.atleast_1d(real(r, "r")).reshape(-1)
    if prof.size == 1:
        prof = np.repeat(prof, 2)
    k = _count(n)
    theta = 2 * np.pi * np.arange(k + 1) / k
    z = np.linspace(0, 1, prof.size)[:, None] * np.ones((1, k + 1))
    return _outputs(nargout, prof[:, None] * np.cos(theta), prof[:, None] * np.sin(theta), z)


def ellipsoid(xc, yc, zc, xr, yr, zr, n=20, *, nargout=3):
    """Ellipsoid grid with center (xc, yc, zc) and semi-axes (xr, yr, zr), size (n+1) x (n+1).

    Example: X, Y, Z = ellipsoid(0, 0, 0, 3, 2, 1, 8, nargout=3)
    """
    cs = [float(real(v, "parameter").reshape(-1)[0]) for v in (xc, yc, zc, xr, yr, zr)]
    if any(real(v, "parameter").size != 1 for v in (xc, yc, zc, xr, yr, zr)):
        raise ValueError("Centers and radii must be scalars")
    x, y, z = sphere(n, nargout=3)
    return _outputs(nargout, cs[3] * x + cs[0], cs[4] * y + cs[1], cs[5] * z + cs[2])


def numeric_linalg_m32_functions():
    return (ldl, cdf2rdf, curl, divergence, charpoly, adjoint, mldivide, mrdivide, mpower, mtimes, times,
            minus, rdivide, ldivide, power, eq, ne, lt, le, gt, ge, sphere, cylinder, ellipsoid)
