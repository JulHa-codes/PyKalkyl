"""Eigenvalue conditioning, Schur reordering, and low-rank factor updates."""

import numpy as np
from scipy import linalg

from .array_tools import _entries
from .catalog import _integer
from .matrix_functions_m23 import _diagonal_blocks, _finite_matrix, _matrix_pair, ordeig
from .statistical_learning import _outputs


def _vector(x, length, name):
    vector = _entries(x, name)
    if vector.dtype.kind not in "biufc" or len(vector) != length or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite numeric vector of length {length}")
    return vector


def condeig(a, *, nargout=1):
    """Compute eigenvalue condition numbers from left and right eigenvectors.

    With nargout=3, return right eigenvectors, diagonal eigenvalues, and
    a column of condition numbers in the same order.

    Example: condeig([[1, 3], [0, 2]], nargout=3)
    """
    if nargout not in (1, 3):
        raise ValueError("Choose one or three outputs")
    matrix = _finite_matrix(a)
    values, left, right = linalg.eig(matrix, left=True, check_finite=False)
    products = np.sum(left.conj() * right, axis=0)
    scale = np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0)
    measure = np.abs(products)
    result = np.divide(scale, measure, out=np.full_like(measure, np.inf), where=measure != 0)[:, None]
    return result if nargout == 1 else (right, np.diag(values), result)


def planerot(x, *, nargout=2):
    """Return a unitary Givens plane rotation and optionally its rotated column.

    Example: g, y = planerot([3, 4])
    """
    values = _vector(x, 2, "Input")
    (rotate,) = linalg.get_lapack_funcs(("lartg",), (values,))
    c, s, r = rotate(*values)
    return _outputs(nargout, np.array([[c, s], [-np.conjugate(s), c]]), np.array([[r], [0]]))


def rsf2csf(u, t):
    """Convert a real Schur factorization into complex triangular Schur form.

    Returns unitary vectors and the reordered complex Schur matrix.

    Example: rsf2csf([[1, 0], [0, 1]], [[0, -1], [1, 0]])
    """
    u, t = _matrix_pair(u, t)
    if np.iscomplexobj(u) or np.iscomplexobj(t):
        raise ValueError("Use real Schur factors")
    ordeig(t)
    tri, basis = linalg.rsf2csf(t, u, check_finite=False)
    return basis, tri


def _partitions(t, b, selection):
    values = ordeig(t, b).ravel()
    if isinstance(selection, str):
        if selection == "lhp":
            labels = values.real < 0
        elif selection == "rhp":
            labels = values.real >= 0
        elif selection == "udi":
            labels = np.abs(values) < 1
        elif selection == "udo":
            labels = np.abs(values) >= 1
        else:
            raise ValueError("Use lhp, rhp, udi, udo, or a selection vector")
    else:
        labels = _vector(selection, len(values), "Selection")
        if labels.dtype.kind not in "biuf" or np.any(labels != np.floor(labels)) or np.any(labels < 0):
            raise ValueError("Use a logical selection or nonnegative integer cluster labels")
    labels = labels.copy()
    for i in _diagonal_blocks(t, b):
        labels[i:i + 2] = np.max(labels[i:i + 2])
    # Repeated stable moves to the leading block put the largest cluster first.
    for level in np.unique(labels)[1:]:
        mask = labels == level
        yield mask.astype(np.int32)
        labels = np.concatenate((labels[mask], labels[~mask]))


def ordschur(u, t, select):
    """Reorder a Schur factorization by logical mask, cluster labels or eigenvalue region.

    Leading blocks contain selected eigenvalues or clusters in descending label
    order. Real conjugate pairs move together.

    Example: ordschur([[1, 0], [0, 1]], [[3, 0], [0, -1]], 'lhp')
    """
    u, t = _matrix_pair(u, t)
    (reorder,) = linalg.get_lapack_funcs(("trsen",), (t, u))
    for mask in _partitions(t, None, select):
        t, u, *_, info = reorder(mask, t, u, job="N")
        if info:
            raise ValueError("Could not separate the Schur eigenvalue clusters")
    return u, t


def ordqz(aa, bb, q, z, select):
    """Reorder generalized Schur factors, keeping real conjugate blocks intact.

    Accepts logical selections, descending cluster labels, or lhp/rhp/udi/udo.

    Example: ordqz([[3, 0], [0, -1]], [[1, 0], [0, 1]], eye(2), eye(2), 'lhp')
    """
    aa, bb = _matrix_pair(aa, bb)
    q, z = _matrix_pair(q, z)
    if aa.shape != q.shape:
        raise ValueError("Generalized Schur factors must have matching shapes")
    (reorder,) = linalg.get_lapack_funcs(("tgsen",), (aa, bb, q, z))
    basis = q.conj().T
    for mask in _partitions(aa, bb, select):
        result = reorder(mask, aa, bb, basis, z, ijob=0)
        if result[-1]:
            raise ValueError("Could not separate the generalized Schur eigenvalue clusters")
        aa, bb = result[:2]
        basis, z = result[-7:-5]
    return aa, bb, basis.conj().T, z


def cholupdate(r, x, sign="+", *, nargout=1):
    """Apply a rank-one update or downdate to an upper Cholesky factor.

    A downdate with nargout=2 returns a status and the original factor on failure.

    Example: cholupdate([[2, 1], [0, 3]], [1, -2], '+')
    """
    if sign not in ("+", "-") or nargout not in (1, 2):
        raise ValueError("Use '+' or '-' with one or two outputs")
    source = _finite_matrix(r)
    x = _vector(x, source.shape[0], "Update")
    dtype = np.result_type(source, x)
    result = np.triu(source).astype(dtype, copy=True)
    diagonal = result.diagonal()
    if np.any(diagonal.real <= 0) or np.any(diagonal.imag):
        if sign == "-" and nargout == 2:
            return source.copy(), 2
        raise ValueError("An upper Cholesky factor must have a positive real diagonal")
    work = x.conj().astype(dtype, copy=True)
    for i, value in enumerate(diagonal.real):
        magnitude = abs(work[i])
        if sign == "+":
            updated = np.hypot(value, magnitude)
        elif magnitude < value:
            ratio = magnitude / value
            updated = value * np.sqrt((1 - ratio) * (1 + ratio))
        elif nargout == 2:
            return source.copy(), 1
        else:
            raise ValueError("Downdated matrix is not positive definite")
        c, s = updated / value, work[i] / value
        result[i, i] = updated
        tail = slice(i + 1, None)
        old = result[i, tail]
        changed = np.conjugate(s) * work[tail]
        result[i, tail] = (old + changed if sign == "+" else old - changed) / c
        work[tail] = c * work[tail] - s * result[i, tail]
    return _outputs(nargout, result, 0)


def _qr(q, r):
    q, r = (_finite_matrix(m, square=False) for m in (q, r))
    if q.shape[1] != r.shape[0] or q.shape[0] < q.shape[1] or not q.size or not r.size:
        raise ValueError("Use compatible nonempty full or economy QR factors")
    if q.shape[0] != q.shape[1] and r.shape[0] != r.shape[1]:
        raise ValueError("Economy QR factors require a square R")
    return q, r


def _qr_dtype(*arrays):
    # SciPy's QR update routines require precisely matching operand dtypes.
    dtype = np.result_type(*arrays)
    return tuple(np.asarray(a, dtype=dtype) for a in arrays)


def qrupdate(q, r, u, v):
    """Update full or economy QR factors for the rank-one modification u*v^H.

    Example: qrupdate(eye(2), [[2, 1], [0, 3]], [1, 2], [3, 4])
    """
    q, r = _qr(q, r)
    u, v = _vector(u, q.shape[0], "u"), _vector(v, r.shape[1], "v")
    return linalg.qr_update(*_qr_dtype(q, r, u, v), check_finite=False)


def qrinsert(q, r, j, x, orient="col"):
    """Insert one row or column into full or economy QR factors at a 1-based position.

    Example: qrinsert(eye(2), [[2, 1], [0, 3]], 2, [4, 5], 'col')
    """
    q, r = _qr(q, r)
    location = _integer(j, 1, "Position") - 1
    if orient not in ("row", "col"):
        raise ValueError("Orientation must be 'row' or 'col'")
    size, limit = (r.shape[1], q.shape[0]) if orient == "row" else (q.shape[0], r.shape[1])
    if location > limit:
        raise ValueError("Insertion position is outside the matrix")
    x = _vector(x, size, "Inserted values")
    q, r, x = _qr_dtype(q, r, x)
    try:
        return linalg.qr_insert(q, r, x, location, which=orient, check_finite=False)
    except linalg.LinAlgError:
        # A dependent column can require a fresh basis in an economy factorization.
        if orient != "col" or q.shape[0] == q.shape[1]:
            raise
        updated = np.insert(q @ r, location, x, axis=1)
        return linalg.qr(updated, mode="economic", check_finite=False)


def qrdelete(q, r, j, orient="col"):
    """Delete one row or column from QR factors at a 1-based position.

    Example: qrdelete(eye(3), [[3, 1, 2], [0, 2, 4], [0, 0, 1]], 2, 'col')
    """
    q, r = _qr(q, r)
    location = _integer(j, 1, "Position") - 1
    if orient not in ("row", "col"):
        raise ValueError("Orientation must be 'row' or 'col'")
    limit = q.shape[0] if orient == "row" else r.shape[1]
    if location >= limit:
        raise ValueError("Deletion position is outside the matrix")
    return linalg.qr_delete(*_qr_dtype(q, r), location, which=orient, check_finite=False)
