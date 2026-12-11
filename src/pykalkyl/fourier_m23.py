"""Dense Fourier transforms and frequency rearrangement."""

import numpy as np
from scipy import fft as _fft

from .array_tools import _array, _entries, ndims
from .catalog import _integer


def _shift(a, dim, operation):
    original = np.asarray(a)
    if dim is None:
        return operation(original) if original.ndim else original[()]
    axis = _integer(dim, 1, "Dimension") - 1
    working = _array(original)
    if axis >= working.ndim:
        return original[()]
    return operation(working, axes=axis).reshape(original.shape)[()]


def fftshift(a, dim=None):
    """Move zero frequency to the center along all axes or a 1-based dimension.

    Example: fftshift([0, 1, 2, 3, 4])
    """
    return _shift(a, dim, _fft.fftshift)


def ifftshift(a, dim=None):
    """Undo fftshift along all axes or a 1-based dimension, including odd lengths.

    Example: ifftshift([3, 4, 0, 1, 2])
    """
    return _shift(a, dim, _fft.ifftshift)


def _transform(a, sizes, axes, symflag=None):
    if a.dtype.kind not in "buifc":
        raise TypeError("Fourier transforms require a dense numeric array")
    if symflag not in (None, "symmetric", "nonsymmetric"):
        raise ValueError("Symmetry must be 'symmetric' or 'nonsymmetric'")
    dtype = np.result_type(a.dtype, np.complex64) if a.dtype.kind in "fc" else np.complex128
    if 0 in sizes or any(a.shape[axis] == 0 for axis in range(a.ndim) if axis not in axes):
        shape = list(a.shape)
        for axis, length in zip(axes, sizes):
            shape[axis] = length
        if symflag == "symmetric":
            dtype = np.empty((), dtype=dtype).real.dtype
        return np.empty(shape, dtype=dtype)
    a = a.astype(dtype, copy=False)
    if symflag is None:
        return _fft.fftn(a, s=sizes, axes=axes)
    if symflag == "symmetric":
        # irfftn reads the positive frequencies along its last transform axis.
        half_axis = next((i for i, length in enumerate(sizes) if length > 1), 0)
        axes = axes[:half_axis] + axes[half_axis + 1:] + axes[half_axis:half_axis + 1]
        sizes = sizes[:half_axis] + sizes[half_axis + 1:] + sizes[half_axis:half_axis + 1]
        return _fft.irfftn(a, s=sizes, axes=axes)
    result = _fft.ifftn(a, s=sizes, axes=axes)
    return result if np.any(result.imag) else result.real


def _fft2(a, m, n, symflag=None):
    original = np.asarray(a)
    a = _array(original)
    if (m is None) != (n is None):
        raise ValueError("Specify both FFT dimensions")
    sizes = a.shape[:2] if m is None else (_integer(m, 1, "Rows"), _integer(n, 1, "Columns"))
    result = _transform(a, sizes, (0, 1), symflag)
    return result.reshape(original.shape)[()] if m is None else result


def fft2(a, m=None, n=None):
    """Transform the first two dimensions on each page, optionally padding or trimming to m by n.

    Example: fft2([[1, 2], [3, 4]], 4, 4)
    """
    return _fft2(a, m, n)


def ifft2(a, m=None, n=None, symflag="nonsymmetric"):
    """Invert the first two dimensions on each page. Use 'symmetric' for a real result.

    Example: ifft2(fft2([[1, 2], [3, 4]]), 'symmetric')
    """
    if isinstance(m, str) and n is None:
        m, symflag = None, m
    if symflag is None:
        raise ValueError("Symmetry must be 'symmetric' or 'nonsymmetric'")
    return _fft2(a, m, n, symflag)


def _fftn(a, sz, symflag=None):
    original = np.asarray(a)
    if sz is None:
        if original.ndim == 0:
            return _transform(original.reshape(1), (1,), (0,), symflag)[0]
        return _transform(original, original.shape, tuple(range(original.ndim)), symflag)
    sizes = tuple(_integer(length, 1, "Transform length") for length in _entries(sz, "Transform sizes"))
    if len(sizes) < ndims(original):
        raise ValueError("Supply a transform length for each dimension")
    a = _array(original)
    a = a.reshape(a.shape[:len(sizes)] + (1,) * max(len(sizes) - a.ndim, 0))
    return _transform(a, sizes, tuple(range(len(sizes))), symflag)


def fftn(a, sz=None):
    """Transform all dimensions, optionally padding or trimming to the specified sizes.

    Example: fftn(ones(2, 2, 3), [2, 2, 4])
    """
    return _fftn(a, sz)


def ifftn(a, sz=None, symflag="nonsymmetric"):
    """Invert a multidimensional transform. Use 'symmetric' for conjugate-symmetric input.

    Example: ifftn(fftn(ones(2, 2, 3)), 'symmetric')
    """
    if isinstance(sz, str):
        sz, symflag = None, sz
    if symflag is None:
        raise ValueError("Symmetry must be 'symmetric' or 'nonsymmetric'")
    return _fftn(a, sz, symflag)
