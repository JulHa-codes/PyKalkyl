"""Block interleaving and legacy positional digit conversion."""

import numpy as np

from .catalog import _integer
from .control import _vector


def _columns(data):
    values = np.asarray(data)
    if values.ndim not in (1, 2) or values.dtype.kind not in "biufc":
        raise ValueError("Supply a numeric or logical vector or matrix")
    if values.ndim == 2 and values.shape[0] == 1:
        return values, values.ravel()
    return values, values


def _permute(data, sequence, inverse=False):
    values, columns = _columns(data)
    order = np.argsort(sequence) if inverse else sequence
    return columns[order].reshape(values.shape)


def _explicit(data, elements, inverse):
    _, columns = _columns(data)
    seq = _vector(elements, "Permutation", kinds="iuf", allow_empty=True)
    n = columns.shape[0]
    if (seq.size != n or not np.all(np.isfinite(seq))
            or not np.array_equal(np.sort(seq), np.arange(1, n + 1))):
        raise ValueError("Permutation must contain each 1-based row index exactly once")
    return _permute(data, seq.astype(np.intp) - 1, inverse)


def intrlv(data, elements):
    """Reorder vector elements or matrix rows using a 1-based permutation.

    Example: y = intrlv([10, 20, 30], [3, 1, 2])
    """
    return _explicit(data, elements, False)


def deintrlv(data, elements):
    """Invert the 1-based permutation used by intrlv.

    Example: x = deintrlv([30, 10, 20], [3, 1, 2])
    """
    return _explicit(data, elements, True)


def _matrix_permutation(data, Nrows, Ncols, inverse):
    _, columns = _columns(data)
    rows = _integer(Nrows, 1, "Number of rows")
    cols = _integer(Ncols, 1, "Number of columns")
    if columns.shape[0] != rows * cols:
        raise ValueError("Each data channel must have Nrows*Ncols elements")
    return _permute(data, np.arange(rows * cols).reshape(rows, cols).ravel(order="F"), inverse)


def matintrlv(data, Nrows, Ncols):
    """Fill a temporary block rowwise and read out the columns per channel.

    Example: y = matintrlv([1, 2, 3, 4, 5, 6], 2, 3)
    """
    return _matrix_permutation(data, Nrows, Ncols, False)


def matdeintrlv(data, Nrows, Ncols):
    """Invert a matrix interleaver with the same temporary block dimensions.

    Example: x = matdeintrlv([1, 4, 2, 5, 3, 6], 2, 3)
    """
    return _matrix_permutation(data, Nrows, Ncols, True)


def _random_permutation(data, state, inverse):
    _, columns = _columns(data)
    seed = _integer(state, 0, "Seed")
    if seed >= 2**32:
        raise ValueError("Seed must be a nonnegative 32-bit integer")
    order = np.random.default_rng(seed).permutation(columns.shape[0])
    return _permute(data, order, inverse)


def randintrlv(data, state):
    """Apply a reproducible seeded NumPy permutation to each data channel.

    Example: y = randintrlv([10, 20, 30, 40], 42)
    """
    return _random_permutation(data, state, False)


def randdeintrlv(data, state):
    """Restore element order using the same PyKalkyl interleaver seed.

    Example: x = randdeintrlv(randintrlv([10, 20, 30, 40], 42), 42)
    """
    return _random_permutation(data, state, True)


def _radix(p, flg):
    base = _integer(p, 2, "Base")
    if base > 2**53 or flg not in ("left-msb", "right-msb"):
        raise ValueError("Supply a base up to 2^53 and 'left-msb' or 'right-msb'")
    return base


def _nonnegative(values):
    a = np.asarray(values)
    if (a.dtype.kind not in "biuf" or np.any(~np.isfinite(a)) or np.any(a < 0)
            or np.any(a != np.floor(a)) or np.any(a > 2**53)):
        raise ValueError("Supply nonnegative integers representable in double precision up to 2^53")
    return a


def de2bi(d, n=None, p=2, flg="right-msb"):
    """Convert integers to base-p digit rows in column-major input order.

    Use n to set the output width and 'left-msb' for most significant digit first.

    Example: digits = de2bi([2, 7], 3, 2, 'left-msb')
    """
    if isinstance(n, str):
        n, flg = None, n
    if isinstance(p, str):
        p, flg = 2, p
    base = _radix(p, flg)
    values = _nonnegative(d).ravel(order="F").astype(np.uint64)
    largest = int(values.max(initial=0))
    required = 1
    while largest >= base:
        largest //= base
        required += 1
    width = required if n is None or np.size(n) == 0 else _integer(n, 1, "Width")
    if width < required:
        raise ValueError("Width is too small for the largest input value")
    result = np.zeros((values.size, width))
    for i in range(required):
        values, digit = np.divmod(values, np.uint64(base))
        result[:, i] = digit
    return result[:, ::-1].copy() if flg == "left-msb" else result


def bi2de(b, p=2, flg="right-msb"):
    """Convert each row of base-p digits to a double-precision integer column.

    Example: d = bi2de([[0, 1, 0], [1, 1, 1]], 2, 'left-msb')
    """
    if isinstance(p, str):
        p, flg = 2, p
    base = _radix(p, flg)
    a = np.atleast_2d(_nonnegative(b))
    if a.ndim != 2 or np.any(a >= base):
        raise ValueError("Supply a digit matrix whose digits are less than the base")
    result = np.empty((a.shape[0], 1))
    rows = a[:, ::-1] if flg == "right-msb" else a
    for i, row in enumerate(rows):
        value = 0
        for digit in row:
            value = value * base + int(digit)
            if value > 2**53:
                raise ValueError("Decoded integers must be at most 2^53")
        result[i, 0] = value
    return result
