"""Page-wise matrix division and tensor contractions along column-major page axes."""

import numpy as np
from scipy import linalg

from .array_tools import _entries
from .catalog import _integer
from .matrix_decompositions_m24 import _dense, _matrix_axes
from .statistical_learning import _outputs


def _paired_pages(a, b):
    a, b = _dense(a), _dense(b)
    rank = max(a.ndim, b.ndim)
    a, b = (np.moveaxis(x.reshape(x.shape + (1,) * (rank - x.ndim)), (0, 1), (-2, -1))
            for x in (a, b))
    layout = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    return np.broadcast_to(a, layout + a.shape[-2:]), np.broadcast_to(b, layout + b.shape[-2:])


def _estimate(square):
    if not square.size:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.real(1 / np.linalg.cond(square, p=1)))


def _left(a, b, nargout):
    if nargout not in (1, 2):
        raise ValueError("Select one or two outputs")
    a, b = _paired_pages(a, b)
    rows, columns = a.shape[-2:]
    if (rows, columns) == (1, 1):
        denominator = a[..., 0, 0]
        if np.any(denominator == 0):
            raise ValueError("Scalar coefficient pages must be nonzero")
        solution = b / denominator[..., None, None]
        condition = np.ones(denominator.shape, dtype=b.real.dtype)
    else:
        if b.shape[-2] != rows:
            raise ValueError("The right-hand side row count must match coefficient pages")
        if rows == columns:
            solution = np.linalg.solve(a, b)
            if nargout == 1:
                return _matrix_axes(solution)
            with np.errstate(divide="ignore", invalid="ignore"):
                condition = np.real(1 / np.linalg.cond(a, p=1))
        else:
            dtype = np.result_type(a, b)
            solution = np.zeros((*a.shape[:-2], columns, b.shape[-1]), dtype=dtype)
            condition = np.empty(a.shape[:-2], dtype=solution.real.dtype)
            for location in np.ndindex(condition.shape):
                q, r, pivots = linalg.qr(a[location], pivoting=True, mode="economic", check_finite=False)
                diagonal = np.abs(r.diagonal())
                cutoff = max(rows, columns) * np.spacing(diagonal.max(initial=0))
                rank = np.count_nonzero(diagonal > cutoff)
                if rank:
                    right = q[:, :rank].conj().T @ b[location]
                    values = linalg.solve_triangular(r[:rank, :rank], right, check_finite=False)
                    solution[location][pivots[:rank]] = values
                if nargout == 2:
                    order = len(diagonal)
                    condition[location] = _estimate(r[:, :order]) if rank == order else 0
    return _outputs(nargout, _matrix_axes(solution), condition.reshape(1, 1, *condition.shape)
                    if nargout == 2 else None)


def _transpose(a, option):
    if option == "none":
        return a
    if option in ("transpose", "ctranspose"):
        result = _dense(a).swapaxes(0, 1)
        return result.conj() if option == "ctranspose" else result
    raise ValueError("Use 'none', 'transpose' or 'ctranspose'")


def pagemldivide(a, b, rhs=None, *, nargout=1):
    """Solve A\u005cB on each page with expansion across page axes.

    Supply (A,B) or (A,transpose_option,B). Rectangular pages support basic
    pivoted least-squares solutions. Square pages must be nonsingular.
    nargout=2 also returns reciprocal 1-norm condition numbers.

    Example: pagemldivide(cat(3, eye(2), [[2, 0], [0, 4]]), [[2], [8]], nargout=2)
    """
    if rhs is not None:
        a, b = _transpose(a, b), rhs
    return _left(a, b, nargout)


def pagemrdivide(b, a, transp="none", *, nargout=1):
    """Solve X*A=B for every page, optionally transposing A and returning its condition.

    Example: pagemrdivide([[2, 8]], cat(3, eye(2), [[2, 0], [0, 4]]))
    """
    a = _dense(_transpose(a, transp)).conj().swapaxes(0, 1)
    b = _dense(b).conj().swapaxes(0, 1)
    result = _left(a, b, nargout)
    if nargout == 1:
        return result.conj().swapaxes(0, 1)
    values, condition = result
    return values.conj().swapaxes(0, 1), condition


def pagelsqminnorm(a, b, tol=None, *, regularization_factor=0):
    """Solve each dense page by truncated-SVD minimum norm or Tikhonov regularization.

    Tolerance is an absolute scalar cutoff. The regularization keyword also
    accepts a nonnegative scalar. The first two dimensions are matrix axes.

    Example: pagelsqminnorm([[1, 2], [2, 4]], [[3], [6]])
    """
    a, b = _paired_pages(a, b)
    if b.shape[-2] != a.shape[-2]:
        raise ValueError("The right-hand side row count must match coefficient pages")
    if np.ndim(regularization_factor) or not np.isfinite(regularization_factor) or regularization_factor < 0:
        raise ValueError("Regularization factor must be a nonnegative finite scalar")
    u, singular, vh = np.linalg.svd(a, full_matrices=False)
    if tol is None:
        tol = max(a.shape[-2:]) * np.spacing(singular.max(axis=-1, initial=0, keepdims=True))
    elif np.ndim(tol) or not np.isfinite(tol) or tol < 0:
        raise ValueError("Tolerance must be a nonnegative finite scalar")
    if regularization_factor:
        weight = singular / (singular**2 + regularization_factor**2)
    else:
        weight = np.divide(1, singular, out=np.zeros_like(singular), where=singular > tol)
    projection = u.conj().swapaxes(-2, -1) @ b
    return _matrix_axes(vh.conj().swapaxes(-2, -1) @ (weight[..., None] * projection))


def _axes(values):
    axes = tuple(_integer(value, 1, "Contraction dimension") - 1 for value in _entries(values, "Dimensions"))
    if len(axes) != len(set(axes)):
        raise ValueError("Contraction dimensions must be distinct")
    return axes


def _tensor_shape(value, axes, dimensions):
    rank = max(value.ndim, max(axes, default=-1) + 1)
    if dimensions is not None:
        dimensions = _integer(dimensions, 2, "NumDimensionsA")
        if dimensions < rank:
            raise ValueError("NumDimensionsA cannot discard input or contraction axes")
        rank = dimensions
    if rank > 64:
        raise ValueError("Array rank exceeds the supported NumPy limit")
    return value.reshape(value.shape + (1,) * (rank - value.ndim))


def tensorprod(a, b, dim_a=None, dim_b=None, *, NumDimensionsA=None):
    """Contract tensors along paired 1-based dimensions, or take their outer product.

    Use the same dimension list for both, two separate lists, or 'all'.
    Complex products use no conjugation. NumDimensionsA preserves trailing singleton axes.

    Example: tensorprod([[1, 2], [3, 4]], [[1], [1]], 2, 1)
    """
    a, b = _dense(a), _dense(b)
    if isinstance(dim_a, str):
        if dim_a != "all" or dim_b is not None:
            raise ValueError("Use 'all' alone or supply explicit contraction dimensions")
        a = _tensor_shape(a, (), NumDimensionsA)
        rank = max(a.ndim, b.ndim)
        first = second = tuple(range(rank))
    else:
        if dim_a is None and dim_b is not None:
            raise ValueError("Supply paired contraction dimensions")
        first = () if dim_a is None else _axes(dim_a)
        second = first if dim_b is None else _axes(dim_b)
    a = _tensor_shape(a, first, NumDimensionsA)
    b = _tensor_shape(b, second, None)
    if len(first) != len(second) or any(a.shape[x] != b.shape[y] for x, y in zip(first, second)):
        raise ValueError("Paired dimensions must have equal lengths")
    return np.tensordot(a, b, axes=(first, second))[()]
