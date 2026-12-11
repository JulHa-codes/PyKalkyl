"""Direct Haar analysis and reconstruction, including integer lifting."""

from math import sqrt

import numpy as np

from .catalog import _integer
from .signal_transforms import _real_signal


def _haar_options(level, integerflag):
    if isinstance(level, str):
        level, integerflag = None, level
    if integerflag not in ("integer", "noninteger"):
        raise ValueError("Choose 'integer' or 'noninteger' Haar arithmetic")
    return level, integerflag == "integer"


def _haar_data(x, integer):
    values = _real_signal(x, "Haar data")
    if not values.size or (integer and np.any(values != np.rint(values))):
        raise ValueError("Supply nonempty data with integer values for integer lifting")
    return values


def _haar_depth(shape, level):
    if any(size < 2 or size % 2 for size in shape):
        raise ValueError("The initial spatial dimensions must have positive even lengths")
    limit = min(shape).bit_length() - 1
    if any(size & (size - 1) for size in shape):
        limit = max(1, limit - 1)
    depth = limit if level is None else _integer(level, 1, "Haar level")
    if depth > limit:
        raise ValueError(f"The maximum Haar level for this input is {limit}")
    return depth


def _split_pairwise(work, axis, integer):
    data = np.moveaxis(work, axis, 0)
    left, right = data[::2], data[1::2]
    paired = left[:len(right)]
    difference = paired - right
    if integer:
        detail = difference
        approximation = right + np.floor(difference / 2)
    else:
        detail = difference / sqrt(2)
        approximation = (paired + right) / sqrt(2)
    if len(left) != len(right):
        approximation = np.concatenate((approximation, left[-1:]), axis=0)
    return np.moveaxis(approximation, 0, axis), np.moveaxis(detail, 0, axis)


def _join_pairwise(a, d, axis, integer):
    lo, hi = np.moveaxis(a, axis, 0), np.moveaxis(d, axis, 0)
    if lo.shape[1:] != hi.shape[1:] or len(lo) - len(hi) not in (0, 1):
        raise ValueError("Approximation and detail sizes must match a Haar decomposition")
    combined = np.empty((len(lo) + len(hi), *lo.shape[1:]), dtype=np.result_type(lo, hi))
    if integer:
        right = lo[:len(hi)] - np.floor(hi / 2)
        left = right + hi
    else:
        right = (lo[:len(hi)] - hi) / sqrt(2)
        left = (lo[:len(hi)] + hi) / sqrt(2)
    combined[:2 * len(hi):2] = left
    combined[1::2] = right
    if len(lo) != len(hi):
        combined[-1] = lo[-1]
    return np.moveaxis(combined, 0, axis)


def _haar_axis(x):
    if x.ndim > 2 or x.ndim == 0:
        raise ValueError("Supply a vector or a matrix with independent channels")
    return 1 if x.ndim == 2 and x.shape[0] == 1 else 0


def haart(x, level=None, integerflag="noninteger"):
    """Decompose each signal channel into a coarse Haar band and details.

    Detail bands are ordered finest first and are a tuple for multiple levels.
    Choose 'integer' for reversible integer lifting.

    Example: a, d = haart([1, 2, 3, 4], 2)
    """
    level, integer = _haar_options(level, integerflag)
    values = _haar_data(x, integer)
    axis = _haar_axis(values)
    depth = _haar_depth((values.shape[axis],), level)
    details = []
    for _ in range(depth):
        values, detail = _split_pairwise(values, axis, integer)
        details.append(detail)
    return values, details[0] if len(details) == 1 else tuple(details)


def _detail_levels(data, integer):
    if isinstance(data, tuple):
        bands = data
    elif isinstance(data, list):
        # JSON cell arrays are lists. Different decomposition levels have
        # different lengths and therefore cannot form a rectangular array.
        try:
            bands = (np.asarray(data),)
        except ValueError:
            bands = data
    else:
        bands = (data,)
    return [_haar_data(band, integer) for band in bands]


def _target_level(level, depth):
    target = 0 if level is None else _integer(level, 0, "Reconstruction level")
    if target >= depth:
        raise ValueError("Reconstruction level must be smaller than the decomposition depth")
    return target


def ihaart(a, d, level=None, integerflag="noninteger"):
    """Invert Haar coefficient bands, or stop at a coarser resolution level.

    Use the same integerflag as for the forward transform.

    Example: x = ihaart(*haart([1, 2, 3, 4], 2))
    """
    level, integer = _haar_options(level, integerflag)
    details = _detail_levels(d, integer)
    target = _target_level(level, len(details))
    values = _haar_data(a, integer)
    axis = _haar_axis(details[0])
    for band in reversed(details[target:]):
        values = _join_pairwise(values, band, axis, integer)
    return values


def haart2(x, level=None, integerflag="noninteger"):
    """Decompose the first two axes using separable Haar analysis.

    Return approximation, horizontal, vertical and diagonal bands. Accepts
    matrix, channel or channel-by-batch data with even spatial dimensions.

    Example: a, h, v, d = haart2([[1, 2], [3, 4]])
    """
    level, integer = _haar_options(level, integerflag)
    values = _haar_data(x, integer)
    if not 2 <= values.ndim <= 4:
        raise ValueError("Supply 2-D through 4-D spatial data")
    depth = _haar_depth(values.shape[:2], level)
    bands = []
    for _ in range(depth):
        lo, hi = _split_pairwise(values, 0, integer)
        values, vertical = _split_pairwise(lo, 1, integer)
        horizontal, diagonal = _split_pairwise(hi, 1, integer)
        bands.append((horizontal, vertical, diagonal))
    return (values, *bands[0]) if depth == 1 else (values, *map(tuple, zip(*bands)))


def ihaart2(a, h, v, d, level=None, integerflag="noninteger"):
    """Invert spatial Haar bands using the same arithmetic as haart2.

    Set level to reconstruct only as far as a coarser spatial resolution.

    Example: x = ihaart2(*haart2([[1, 2], [3, 4]]))
    """
    level, integer = _haar_options(level, integerflag)
    details = [_detail_levels(band, integer) for band in (h, v, d)]
    depth = len(details[0])
    if any(len(band) != depth for band in details):
        raise ValueError("Each detail orientation needs the same number of levels")
    target = _target_level(level, depth)
    values = _haar_data(a, integer)
    for index in range(depth - 1, target - 1, -1):
        horizontal, vertical, diagonal = (bands[index] for bands in details)
        lo = _join_pairwise(values, vertical, 1, integer)
        hi = _join_pairwise(horizontal, diagonal, 1, integer)
        values = _join_pairwise(lo, hi, 0, integer)
    return values
