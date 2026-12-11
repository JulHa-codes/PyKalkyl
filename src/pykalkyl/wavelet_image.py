"""Separable discrete wavelet transforms for matrices and RGB arrays."""

from math import prod

import numpy as np

from .catalog import _integer
from .signal import _vector
from .wavelet import (_analysis, _energy_percentages, _filter_pair, _level,
                      _paired_coefficients, _synthesis, _synthesis_options, _wavelet_data, _wavelet_mode)


def _image_values(x):
    values = _wavelet_data(x)
    if not values.size or (values.ndim != 2 and not (values.ndim == 3 and values.shape[2] == 3)):
        raise ValueError("Supply a nonempty matrix or RGB array")
    return values


def _analysis_2d(values, bank, mode):
    row_low, row_high = _analysis(values, 0, bank, mode)
    approximation, vertical = _analysis(row_low, 1, bank, mode)
    horizontal, diagonal = _analysis(row_high, 1, bank, mode)
    return approximation, horizontal, vertical, diagonal


def dwt2(x, wavelet, hi_d=None, *, mode="sym"):
    """Return the approximation and horizontal, vertical and diagonal DWT details.

    Matrix or RGB input uses a named wavelet or supplied analysis filters.

    Example: a, h, v, d = dwt2([[1, 2], [3, 4]], 'haar')
    """
    return _analysis_2d(_image_values(x), _filter_pair(wavelet, hi_d, "d"), mode)


def _synthesis_2d(a, h, v, d, bank, mode, shape=None):
    rows, columns = (None, None) if shape is None else shape[:2]
    row_low = _synthesis(a, v, 1, bank, mode, columns)
    row_high = _synthesis(h, d, 1, bank, mode, columns)
    return _synthesis(row_low, row_high, 0, bank, mode, rows)


def idwt2(cA, cH, cV, cD, wavelet, *args, mode="sym"):
    """Reconstruct a matrix or RGB array from one DWT level.

    Use [] for omitted branches. Follow the wavelet name or synthesis
    filter pair with an optional two-element target spatial size.

    Example: x = idwt2(*dwt2([[1, 2], [3, 4]], 'haar'), 'haar')
    """
    bank, shape = _synthesis_options(wavelet, args)
    reference, bands = _paired_coefficients((cA, cH, cV, cD), "coefficient arrays", vector=False)
    _image_values(reference)
    if shape is not None:
        shape = _vector(shape, "Reconstruction size").ravel()
        if shape.size not in (2, reference.ndim) or (shape.size == 3 and shape[2] != 3):
            raise ValueError("Supply two spatial dimensions, optionally followed by 3 for RGB")
    return _synthesis_2d(*bands, bank, mode, shape)


def wavedec2(x, n, wavelet, hi_d=None, *, mode="sym"):
    """Return 2-D DWT coefficients and a bookkeeping matrix for each level.

    The vector stores column-major approximation coefficients followed by
    horizontal, vertical and diagonal bands from coarsest to finest.

    Example: c, s = wavedec2([[1, 2, 3], [4, 5, 6]], 1, 'haar')
    """
    values = _image_values(x)
    original = values.shape
    bank = _filter_pair(wavelet, hi_d, "d")
    depth = _integer(n, 0, "Level count")
    _wavelet_mode(mode)
    details = []
    for _ in range(depth):
        values, *bands = _analysis_2d(values, bank, mode)
        details.append(bands)
    parts = [values, *(branch for bands in reversed(details) for branch in bands)]
    shapes = np.array([values.shape, *(bands[0].shape for bands in reversed(details)), original])
    return np.concatenate([part.ravel(order="F") for part in parts]), shapes


def _image_parts(c, s):
    values = _wavelet_data(_vector(c, "Coefficients")).ravel()
    shapes = np.asarray(s)
    if shapes.ndim != 2 or shapes.shape[0] < 2 or shapes.shape[1] not in (2, 3):
        raise ValueError("Bookkeeping needs one row of dimensions per coefficient level and the original size")
    if shapes.shape[1] == 3 and np.any(shapes[:, 2] != 3):
        raise ValueError("The third dimension must contain the three RGB channels")
    dimensions = [tuple(_integer(v, 1, "Bookkeeping size") for v in row) for row in shapes]
    count = prod(dimensions[0]) + 3 * sum(prod(shape) for shape in dimensions[1:-1])
    if values.size != count or (len(dimensions) > 2 and dimensions[0] != dimensions[1]):
        raise ValueError("Bookkeeping sizes must describe the supplied decomposition")
    approx_length = prod(dimensions[0])
    approximation = values[:approx_length].reshape(dimensions[0], order="F")
    details = []
    offset = approx_length
    for shape in dimensions[1:-1]:
        length = prod(shape)
        details.append(tuple(values[offset + k * length:offset + (k + 1) * length].reshape(shape, order="F")
                             for k in range(3)))
        offset += 3 * length
    return approximation, details, dimensions


def _approximation(approx, details, sizes, bank, mode, level):
    for index, detail in enumerate(details[:len(details) - level]):
        approx = _synthesis_2d(approx, *detail, bank, mode, sizes[index + 2])
    return approx


def appcoef2(c, s, wavelet, *args, n=None, mode="sym"):
    """Return approximation coefficients at the selected 2-D DWT level.

    The level defaults to the coarsest scale. Level zero reconstructs x.

    Example: a = appcoef2(*wavedec2([[1, 2], [3, 4]], 1, 'haar'), 'haar')
    """
    bank, n = _synthesis_options(wavelet, args, n)
    approx, details, sizes = _image_parts(c, s)
    level = _level(n, len(details))
    return _approximation(approx, details, sizes, bank, _wavelet_mode(mode), level)


def waverec2(c, s, wavelet, hi_r=None, *, mode="sym"):
    """Reconstruct an image from the decomposition returned by wavedec2.

    Example: x = waverec2(*wavedec2([[1, 2], [3, 4]], 1, 'haar'), 'haar')
    """
    filters = () if hi_r is None else (hi_r,)
    return appcoef2(c, s, wavelet, *filters, n=0, mode=mode)


def detcoef2(o, c, s, n=None):
    """Extract horizontal, vertical or diagonal details at the requested level.

    Use 'h', 'v' or 'd' for one band, 'all' or 'a' for a tuple of three,
    or 'compact' or 'c' for a concatenated coefficient vector.

    Example: h, v, d = detcoef2('all', *wavedec2([[1, 2], [3, 4]], 1, 'haar'), 1)
    """
    _, details, _ = _image_parts(c, s)
    level = _level(n, len(details), 1)
    parts = details[len(details) - level]
    if o in ("all", "a"):
        return parts
    if o in ("compact", "c"):
        return np.concatenate([part.ravel(order="F") for part in parts])
    if not isinstance(o, str) or o not in ("h", "v", "d"):
        raise ValueError("Choose 'h', 'v', 'd', 'all', or 'compact'")
    return parts["hvd".index(o)]


def wrcoef2(type, c, s, wavelet, *args, n=None, mode="sym"):
    """Reconstruct one 2-D DWT branch at the original image size.

    Use 'a', 'h', 'v', or 'd' for approximation or one detail orientation.

    Example: v = wrcoef2('v', *wavedec2([[1, 2], [3, 4]], 1, 'haar'), 'haar')
    """
    if type not in ("a", "h", "v", "d"):
        raise ValueError("Choose 'a', 'h', 'v', or 'd'")
    bank, n = _synthesis_options(wavelet, args, n)
    mode = _wavelet_mode(mode)
    approx, details, sizes = _image_parts(c, s)
    depth = len(details)
    level = _level(n, depth, 0 if type == "a" else 1)
    index = depth - level
    if type == "a":
        branch = _approximation(approx, details, sizes, bank, mode, level)
    else:
        sample = details[index]["hvd".index(type)]
        zeros = np.zeros_like(sample)
        bands = [zeros, zeros, zeros, zeros]
        bands["ahvd".index(type)] = sample
        branch = _synthesis_2d(*bands, bank, mode, sizes[index + 2])
        index += 1
    for target in sizes[index + 2:]:
        zeros = np.zeros_like(branch)
        branch = _synthesis_2d(branch, zeros, zeros, zeros, bank, mode, target)
    return branch


def wenergy2(c, s, *, nargout=4):
    """Return percentage energies for 2-D DWT approximation and detail bands.

    The default gives separate detail orientations ordered from finest to
    coarsest. Use nargout=2 to get all orientations summed at each level.

    Example: ea, eh, ev, ed = wenergy2(*wavedec2([[1, 2], [3, 4]], 1, 'haar'))
    """
    outputs = _integer(nargout, 2, "Output count")
    if outputs not in (2, 4):
        raise ValueError("Supply an output count of 2 or 4")
    approx, details, _ = _image_parts(c, s)
    parts = [approx, *(band for group in reversed(details) for band in group)]
    energy = _energy_percentages(parts)
    oriented = energy[1:].reshape(-1, 3)
    return (energy[0], oriented.sum(axis=1)) if outputs == 2 else (energy[0], *oriented.T)
