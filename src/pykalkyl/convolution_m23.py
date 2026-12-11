"""Dense array convolution and polynomial long division."""

import numpy as np
from scipy import signal

from .array_tools import _array, _entries, ndims


def _dtype(*arrays):
    if any(a.dtype.kind not in "buifc" for a in arrays):
        raise TypeError("Convolution requires dense numeric inputs")
    is_single = any(a.dtype in (np.float32, np.complex64) for a in arrays)
    if any(np.iscomplexobj(a) for a in arrays):
        return np.complex64 if is_single else np.complex128
    return np.float32 if is_single else np.float64


def _convolve(a, b, shape):
    if shape not in ("full", "same", "valid"):
        raise ValueError("Shape must be 'full', 'same', or 'valid'")
    dtype = _dtype(a, b)
    dims = max(a.ndim, b.ndim)
    a = a.astype(dtype, copy=False).reshape(a.shape + (1,) * (dims - a.ndim))
    b = b.astype(dtype, copy=False).reshape(b.shape + (1,) * (dims - b.ndim))
    if shape == "valid":
        lengths = tuple(max(0, m - n + 1) for m, n in zip(a.shape, b.shape))
        if 0 in lengths or not a.size or not b.size:
            return np.zeros(lengths, dtype=dtype)
    if not a.size or not b.size:
        if shape == "same":
            return np.zeros(a.shape, dtype=dtype)
        return np.zeros(tuple(m + n - 1 if m and n else 0 for m, n in zip(a.shape, b.shape)), dtype=dtype)
    if shape in ("full", "valid"):
        return signal.convolve(a, b, mode=shape, method="direct")
    full = signal.convolve(a, b, mode="full", method="direct")
    return full[tuple(slice(n // 2, n // 2 + m) for m, n in zip(a.shape, b.shape))].copy()


def conv2(a, b, *args, shape="full"):
    """Convolve two matrices or call conv2(u, v, a) with a separable outer-product kernel.

    Select 'full', 'same', or 'valid'. A native Python vector is a row.

    Example: conv2([[1, 2], [3, 4]], [[1, 1]], 'same')
    """
    if args and not isinstance(args[0], str):
        u, v = _entries(a, "Column kernel"), _entries(b, "Row kernel")
        dtype = _dtype(u, v, np.asarray(args[0]))
        a, b = args[0], np.outer(u.astype(dtype, copy=False), v.astype(dtype, copy=False))
        args = args[1:]
    if args:
        if len(args) != 1 or shape != "full":
            raise ValueError("Specify the convolution shape once")
        shape = args[0]
    if ndims(a) != 2 or ndims(b) != 2:
        raise ValueError("conv2 requires matrices or vectors")
    a, b = _array(a), _array(b)
    return _convolve(a.reshape(a.shape[:2]), b.reshape(b.shape[:2]), shape)


def convn(a, b, shape="full"):
    """Convolve dense arrays with 'full', 'same', or 'valid' output size.

    Example: convn(ones(2, 2, 2), ones(2, 2, 2), 'same')
    """
    return _convolve(_array(a), _array(b), shape)


def deconv(y, h, *, nargout=1):
    """Divide descending polynomial coefficients. Use nargout=2 for the full-size remainder.

    Example: q, r = deconv([2, 7, 4, 9], [1, 0, 1], nargout=2)
    """
    if nargout not in (1, 2):
        raise ValueError("nargout must be 1 or 2")
    original = np.asarray(y)
    y, h = _entries(original, "Dividend"), _entries(h, "Divisor")
    dtype = _dtype(y, h)
    if not h.size or h[0] == 0:
        raise ValueError("The divisor must have a nonzero leading coefficient")
    y, h = y.astype(dtype, copy=False), h.astype(dtype, copy=False)
    if y.size < h.size:
        quotient = dtype(0)
        remainder = y.copy()
    else:
        count = y.size - h.size + 1
        quotient = signal.lfilter(np.ones(1, dtype=dtype), h, y[:count])
        remainder = y - np.convolve(quotient, h) if nargout == 2 else None
        if original.ndim == 2:
            quotient = quotient.reshape((-1, 1) if original.shape[1] == 1 else (1, -1))
    if nargout == 1:
        return quotient
    return quotient, remainder.reshape(original.shape)[()]
