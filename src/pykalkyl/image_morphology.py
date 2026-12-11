"""Flat morphology, regional extrema, and reconstruction on dense images."""

from heapq import heapify, heappop, heappush
from math import floor, prod

import numpy as np

from .image import _image_array
from .image_analysis import _connectivity, imclose, imopen
from .image_geometry import _GEOMETRY_TYPES, _IMAGE_TYPES, _real


def _morphology_image(image, allowed=_GEOMETRY_TYPES):
    data = np.atleast_2d(_image_array(image, allowed))
    if data.ndim not in (2, 3) or not np.all(np.isfinite(data)):
        raise ValueError("Supply a finite real image or volume")
    return data


def _offsets(structure):
    return [tuple(int(step) for step in row) for row in np.argwhere(structure) - 1 if np.any(row)]


def _shift_slices(offset, shape):
    source = tuple(slice(max(0, -step), n - max(0, step)) for step, n in zip(offset, shape))
    target = tuple(slice(max(0, step), n - max(0, -step)) for step, n in zip(offset, shape))
    return source, target


def _regional_extrema(data, structure, *, maxima):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not data.size:
        return np.zeros(data.shape, dtype=bool)
    compared = np.zeros(data.shape, dtype=bool)
    shifts = [_shift_slices(offset, data.shape) for offset in _offsets(structure)
              if offset > (0,) * data.ndim]
    for source, target in shifts:
        left, right = data[source], data[target]
        lower, higher = (left, right) if maxima else (right, left)
        compared[source] |= lower < higher
        compared[target] |= higher < lower
    if not compared.any():
        return ~compared

    # Mark the full extent of equal-valued plateaus touching a better neighbor.
    vertices = np.arange(data.size).reshape(data.shape)
    sources, targets = [], []
    for source, target in shifts:
        equal = (data[source] == data[target]) & ~(compared[source] & compared[target])
        if equal.any():
            sources.append(vertices[source][equal])
            targets.append(vertices[target][equal])
    if not sources:
        return ~compared
    edges = np.concatenate(sources), np.concatenate(targets)
    graph = coo_matrix((np.ones(edges[0].size, dtype=bool), edges), shape=(data.size,) * 2)
    count, labels = connected_components(graph.tocsr(), directed=False)
    non_extrema = np.zeros(count, dtype=bool)
    non_extrema[labels[compared.ravel()]] = True
    return (~non_extrema[labels]).reshape(data.shape)


def imregionalmax(image, conn=None):
    """Return every pixel on a plateau surrounded only by lower values.

    Supports grayscale 2-D images and 3-D volumes. The defaults are 8 or
    26 neighbors respectively. Custom symmetric connectivity is supported.

    Example: imregionalmax([[0, 1, 1, 2, 2, 0]])
    """
    data = _morphology_image(image)
    _, structure = _connectivity(conn, data.ndim)
    return _regional_extrema(data, structure, maxima=True)


def imregionalmin(image, conn=None):
    """Return every pixel on a plateau surrounded only by higher values.

    Supports grayscale 2-D images and 3-D volumes. The defaults are 8 or
    26 neighbors respectively. Custom symmetric connectivity is supported.

    Example: imregionalmin([[2, 1, 1, 0, 0, 2]])
    """
    data = _morphology_image(image)
    _, structure = _connectivity(conn, data.ndim)
    return _regional_extrema(data, structure, maxima=False)


def _reconstruction(marker, mask, structure):
    from scipy.ndimage import binary_propagation

    result = np.minimum(marker, mask)
    if not result.size or np.array_equal(result, mask):
        return result
    if mask.dtype.kind == "b":
        return binary_propagation(result, structure=structure, mask=mask)
    offsets = _offsets(structure)
    shifts = [_shift_slices(offset, mask.shape) for offset in offsets]
    for _ in range(8):
        updated = result.copy()
        for source, target in shifts:
            np.maximum(updated[target], result[source], out=updated[target])
        np.minimum(updated, mask, out=updated)
        changed = np.flatnonzero(updated != result)
        if not changed.size:
            return updated
        result = updated

    # Only pixels updated in the last pass can still raise neighboring values.
    values = result.ravel().copy()
    ceiling = mask.ravel()
    strides = [prod(mask.shape[axis + 1:]) for axis in range(mask.ndim)]
    neighbors = [(offset, sum(step * stride for step, stride in zip(offset, strides))) for offset in offsets]
    queue = [(-values[i].item(), int(i)) for i in changed]
    heapify(queue)
    while queue:
        negated, index = heappop(queue)
        height = -negated
        if values[index] != height:
            continue
        coords = tuple((index // stride) % n for stride, n in zip(strides, mask.shape))
        for offset, distance in neighbors:
            if any(not 0 <= coord + step < n for coord, step, n in zip(coords, offset, mask.shape)):
                continue
            other = index + distance
            raised = min(height, ceiling[other].item())
            if raised > values[other]:
                values[other] = raised
                heappush(queue, (-raised, other))
    return values.reshape(mask.shape)


def imreconstruct(marker, mask, conn=None):
    """Reconstruct a marker by geodesic dilation below a same-class mask.

    Supports logical and grayscale 2-D images or 3-D volumes. Marker
    pixels greater than the mask are clipped before propagation. Choose
    the neighborhood by numeric connectivity or by a symmetric mask.

    Example: imreconstruct([[5, 0, 0, 0]], [[5, 4, 3, 2]])
    """
    seeds, limit = (_morphology_image(value) for value in (marker, mask))
    if seeds.shape != limit.shape or seeds.dtype != limit.dtype:
        raise ValueError("Marker and mask must have the same size and class")
    _, structure = _connectivity(conn, limit.ndim)
    return _reconstruction(seeds, limit, structure)


def _border_selection(borders, ndim):
    if borders is None:
        return np.ones((ndim, 2), dtype=bool)
    data = np.asarray(borders)
    if data.dtype.kind in "US" and ndim == 2:
        names = {"top": (0, 0), "bottom": (0, 1), "left": (1, 0), "right": (1, 1)}
        result = np.zeros((ndim, 2), dtype=bool)
        for name in data.ravel():
            if name.lower() not in names:
                raise ValueError("Use top, bottom, left, or right for 2-D borders")
            result[names[name.lower()]] = True
        return result
    if data.shape != (ndim, 2) or data.dtype.kind not in "biuf" or not np.all((data == 0) | (data == 1)):
        raise ValueError("Borders must be a dimension-by-2 binary matrix or 2-D border names")
    return data.astype(bool)


def _nonnegative_difference(larger, smaller):
    if larger.dtype.kind == "b":
        return larger & ~smaller
    if larger.dtype.kind == "i":
        dtype = np.dtype(f"u{larger.itemsize}")
        difference = larger.astype(dtype) - np.minimum(larger, smaller).astype(dtype)
        return np.minimum(difference, np.iinfo(larger.dtype).max).astype(larger.dtype)
    with np.errstate(over="ignore"):
        result = larger - np.minimum(larger, smaller)
    if larger.dtype.kind == "f":
        return np.minimum(result, np.finfo(larger.dtype).max)
    return result


def imclearborder(image, conn=None, *, Borders=None, Connectivity=None):
    """Suppress bright components connected to selected image borders.

    In addition to standard or custom connectivity, supply Borders as
    top/bottom/left/right names for 2-D data or a per-dimension binary
    matrix selecting the first and last border. The default clears all
    borders reachable under the neighborhood.

    Example: imclearborder([[1, 0, 0], [0, 1, 0], [0, 0, 0]], 4)
    """
    if Connectivity is not None and conn is not None:
        raise ValueError("Supply connectivity either positionally or by keyword")
    data = _morphology_image(image)
    _, structure = _connectivity(Connectivity if conn is None else conn, data.ndim)
    selected = _border_selection(Borders, data.ndim)
    reachable = (np.argwhere(structure) != 1).any(axis=0)
    selected &= reachable[:, None]
    if not data.size or not selected.any():
        return data.copy()
    marker = np.zeros_like(data)
    for axis, side in np.argwhere(selected):
        index = [slice(None)] * data.ndim
        index[axis] = -1 if side else 0
        marker[tuple(index)] = data[tuple(index)]
    return _nonnegative_difference(data, _reconstruction(marker, data, structure))


def imtophat(image, element):
    """Remove a morphological opening to extract small bright details.

    Pass a flat structuring element made with strel or a logical
    neighborhood. The output keeps the grayscale or logical image class.

    Example: imtophat([[0, 0, 7, 0, 0]], strel('rectangle', [1, 3]))
    """
    data = _morphology_image(image, _IMAGE_TYPES)
    return _nonnegative_difference(data, imopen(data, element))


def imbothat(image, element):
    """Remove the image from its morphological closing to extract dark details.

    Pass a flat structuring element made with strel or a logical
    neighborhood. The output keeps the grayscale or logical image class.

    Example: imbothat([[7, 7, 1, 7, 7]], strel('rectangle', [1, 3]))
    """
    data = _morphology_image(image, _IMAGE_TYPES)
    return _nonnegative_difference(imclose(data, element), data)


def _subtract_height(data, height):
    if data.dtype.kind == "f":
        with np.errstate(over="ignore"):
            return np.maximum(data - height, -np.finfo(data.dtype).max).astype(data.dtype)
    if data.dtype.kind == "b":
        return data.copy() if height < 0.5 else np.zeros_like(data)
    limits = np.iinfo(data.dtype)
    dtype = np.dtype(f"u{data.itemsize}")
    origin = np.array(limits.min, dtype=data.dtype).astype(dtype)
    offsets = data.astype(dtype) - origin
    amount = min(limits.max - limits.min, floor(height) + (height - floor(height) >= 0.5))
    return (np.maximum(offsets, amount) - amount + origin).astype(data.dtype)


def imextendedmax(image, height, conn=None):
    """Find regional maxima after peak suppression by the H-maxima transform.

    Reconstruct the shifted image I-height beneath I and detect its
    regional maxima. Height must be nonnegative. Integer images shift
    by a rounded, class-saturating height.

    Example: imextendedmax([[0, 1, 0, 5, 0]], 2)
    """
    data = _morphology_image(image)
    h = _real(height, "Height")
    if h < 0:
        raise ValueError("Height must be nonnegative")
    _, structure = _connectivity(conn, data.ndim)
    filtered = _reconstruction(_subtract_height(data, h), data, structure)
    return _regional_extrema(filtered, structure, maxima=True)
