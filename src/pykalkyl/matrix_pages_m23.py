"""Transpose and multiply dense matrices stored along the first two axes."""

import numpy as np

from .array_tools import _array


def pagetranspose(a):
    """Transpose the first two dimensions of every page without conjugation.

    Example: pagetranspose(ones(2, 3, 4))
    """
    return _array(a).swapaxes(0, 1)


def pagectranspose(a):
    """Take the conjugate transpose of each page of a dense array.

    Example: pagectranspose([[1 + 2j, 3]])
    """
    return pagetranspose(a).conj()


def _operator(a, option):
    if option == "none":
        return _array(a)
    if option == "transpose":
        return pagetranspose(a)
    if option == "ctranspose":
        return pagectranspose(a)
    raise ValueError("Page transpose option must be 'none', 'transpose', or 'ctranspose'")


def pagemtimes(x, *args):
    """Multiply corresponding matrix pages with singleton expansion.

    Call pagemtimes(X, Y) or pagemtimes(X, transpX, Y, transpY). Options
    are 'none', 'transpose', and 'ctranspose'.

    Example: pagemtimes(ones(2, 3, 4), ones(3, 1))
    """
    if len(args) == 1:
        y, = args
        x, y = _array(x), _array(y)
    elif len(args) == 3:
        op_x, y, op_y = args
        x, y = _operator(x, op_x), _operator(y, op_y)
    else:
        raise TypeError("Supply X and Y, optionally with both transpose options")
    if x.dtype.kind not in "buifc" or y.dtype.kind not in "buifc":
        raise TypeError("Page multiplication requires dense numeric inputs")
    if x.dtype.kind in "bui":
        x = x.astype(np.float64)
    if y.dtype.kind in "bui":
        y = y.astype(np.float64)
    dims = max(x.ndim, y.ndim)
    x = x.reshape(x.shape + (1,) * (dims - x.ndim))
    y = y.reshape(y.shape + (1,) * (dims - y.ndim))
    if x.shape[:2] == (1, 1) or y.shape[:2] == (1, 1):
        return x * y
    x, y = np.moveaxis(x, (0, 1), (-2, -1)), np.moveaxis(y, (0, 1), (-2, -1))
    return np.moveaxis(x @ y, (-2, -1), (0, 1))
