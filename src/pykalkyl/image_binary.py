"""Binary components, geodesic distances, and volume neighborhoods."""

from itertools import product
from math import prod

import numpy as np

from .catalog import _integer
from .image_analysis import (
    _binary_image, _components, _linear_locations,
    _region_groups, bwconncomp, regionprops,
)
from .image_restoration import _derivative_kernel, _numeric


def conndef(dimensions, connectivity):
    """Return a minimal or maximal binary connectivity neighborhood.

    Minimal neighborhoods include face neighbors and the center. Maximal
    neighborhoods include the entire 3 by ... by 3 hypercube.

    Example: conndef(3, 'minimal')
    """
    from scipy.ndimage import generate_binary_structure

    count = _integer(dimensions, 1, "Number of dimensions")
    if not isinstance(connectivity, str) or connectivity.lower() not in ("minimal", "maximal"):
        raise ValueError("Connectivity type must be 'minimal' or 'maximal'")
    return generate_binary_structure(count, 1 if connectivity.lower() == "minimal" else count)


def bweuler(image, conn=8):
    """Compute the number of components minus holes in a 2-D binary image.

    Choose 4 or 8 foreground connectivity. The background uses its dual.

    Example: bweuler([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
    """
    from scipy.ndimage import label

    mask = _binary_image(image, volume=False)
    connectivity = _integer(conn, 1, "Connectivity")
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8")
    cross, square = conndef(2, "minimal"), conndef(2, "maximal")
    foreground, background = (square, cross) if connectivity == 8 else (cross, square)
    _, components = label(mask, structure=foreground)
    _, regions = label(~np.pad(mask, 1), structure=background)
    return int(components - (regions - 1))


def bwpropfilt(regions, property_name, selection, keep="largest", conn=None, *, intensity=None):
    """Keep regions by a scalar regionprops property in a 2-D image.

    Supply an inclusive [low, high] interval or a count with 'largest'
    or 'smallest'. Ties retain earlier components. Input and output
    can use bwconncomp structures instead of binary images.

    Example: bwpropfilt([[1, 0, 1, 1]], 'Extent', 1)
    """
    if not isinstance(keep, str):
        if conn is not None:
            raise ValueError("Connectivity was specified twice")
        keep, conn = "largest", keep
    if keep.lower() not in ("largest", "smallest"):
        raise ValueError("Keep must be 'largest' or 'smallest'")
    component_input = isinstance(regions, dict)
    if component_input and conn is not None:
        raise ValueError("A connected component structure already defines connectivity")
    cc = regions if component_input else bwconncomp(_binary_image(regions, volume=False), conn)
    shape, groups = _region_groups(cc)
    if len(shape) != 2:
        raise ValueError("This operation requires a 2-D image")
    if not isinstance(property_name, str) or property_name.casefold() not in {
            "area", "extent", "equivdiameter", "majoraxislength", "minoraxislength",
            "orientation", "eccentricity", "minintensity", "meanintensity", "maxintensity"}:
        raise ValueError("Supply a supported scalar property from regionprops")
    if property_name.casefold() == "area" and intensity is None:
        values = np.array([len(component) for component in groups], dtype=float)
    else:
        properties = regionprops(cc, property_name, intensity=intensity)
        values = np.array([next(iter(item.values())) for item in properties])
    limits = np.asarray(selection)
    if limits.ndim == 0:
        count = _integer(limits.item(), 0, "Component count")
        key = -values if keep.lower() == "largest" else values
        selected = np.sort(np.argsort(key, kind="stable")[:count])
    else:
        limits = limits.squeeze()
        if (limits.shape != (2,) or limits.dtype.kind not in "iuf" or np.isnan(limits).any()
                or limits[0] > limits[1]):
            raise ValueError("Supply an ordered [low, high] interval or component count")
        selected = np.flatnonzero((limits[0] <= values) & (values <= limits[1]))
    if component_input:
        result = cc.copy()
        result["NumObjects"] = len(selected)
        result["PixelIdxList"] = tuple(cc["PixelIdxList"][index] for index in selected)
        return result
    retained = np.zeros(prod(shape), dtype=bool)
    for index in selected:
        retained[groups[index]] = True
    return retained.reshape(shape, order="F")


def bwareafilt(image, selection, keep="largest", conn=None):
    """Keep connected objects by area, using a count or inclusive interval.

    Example: bwareafilt([[1, 0, 1, 1]], 1)
    """
    return bwpropfilt(image, "Area", selection, keep, conn)


def _seeds(seed, rows, shape):
    data = np.asarray(seed)
    if rows is None and data.dtype.kind == "b":
        mask = np.atleast_2d(data)
        if mask.shape != shape:
            raise ValueError("Seed mask must match the image size")
        return np.flatnonzero(mask)
    if rows is None:
        linear = _linear_locations(data.reshape(-1), shape) if data.size else np.empty(0, dtype=int)
        return np.ravel_multi_index(np.unravel_index(linear, shape, order="F"), shape)
    if len(shape) != 2 or data.size != np.size(rows):
        raise ValueError("Row and column vectors of the same length require a 2-D image")
    col, row = [np.array([_integer(item, 1, "Seed coordinate") - 1 for item in np.asarray(axis).ravel()],
                        dtype=np.intp) for axis in (seed, rows)]
    return np.ravel_multi_index((row, col), shape)


def _distance_graph(mask, method):
    from scipy.sparse import csr_matrix

    dimensions = mask.ndim
    indices = np.arange(mask.size).reshape(mask.shape)
    starts, ends, costs = [], [], []
    for offset in product((-1, 0, 1), repeat=dimensions):
        direction = next((delta for delta in offset if delta), 0)
        step = sum(abs(value) for value in offset)
        if direction <= 0 or method == "cityblock" and step > 1:
            continue
        source = tuple(slice(max(0, -delta), length - max(0, delta))
                       for delta, length in zip(offset, mask.shape))
        target = tuple(slice(max(0, delta), length - max(0, -delta))
                       for delta, length in zip(offset, mask.shape))
        valid = mask[source] & mask[target]
        starts.append(indices[source][valid])
        ends.append(indices[target][valid])
        weight = np.sqrt(step) if method == "quasi-euclidean" else 1
        costs.append(np.full(np.count_nonzero(valid), weight, dtype=float))
    return csr_matrix((np.concatenate(costs), (np.concatenate(starts), np.concatenate(ends))),
                      shape=(mask.size, mask.size))


def bwdistgeodesic(image, seeds, rows=None, method="chessboard"):
    """Return shortest distances constrained to a 2-D or 3-D binary image.

    Seeds are a logical mask, 1-based column-major indices, or separate
    column and row vectors for 2-D. Use 'chessboard', 'cityblock', or
    'quasi-euclidean'. Background is NaN and unreached foreground is Inf.

    Example: bwdistgeodesic([[1, 0, 1], [1, 1, 1]], [1], 'cityblock')
    """
    from scipy.sparse.csgraph import dijkstra

    if isinstance(rows, str):
        rows, method = None, rows
    if not isinstance(method, str) or method.lower() not in ("chessboard", "cityblock", "quasi-euclidean"):
        raise ValueError("Use chessboard, cityblock, or quasi-euclidean distance")
    mask = _binary_image(image)
    if not mask.size:
        return np.empty(mask.shape, dtype=np.float32)
    sources = _seeds(seeds, rows, mask.shape)
    sources = np.unique(sources[mask.ravel()[sources]])
    distances = np.full(mask.size, np.inf) if not sources.size else dijkstra(
        _distance_graph(mask, method.lower()), directed=False, indices=sources, min_only=True,
    )
    output = distances.reshape(mask.shape).astype(np.float32)
    output[~mask] = np.nan
    return output


def _label_array(shape, groups, dtype):
    flat = np.zeros(prod(shape), dtype=dtype)
    for index, locations in enumerate(groups, 1):
        flat[locations] = index
    return flat.reshape(shape, order="F")


def labelmatrix(components):
    """Create a label matrix from a 2-D or 3-D bwconncomp structure.

    Selects the smallest unsigned label type that can hold the
    one-based component labels. Background is zero.

    Example: labelmatrix(bwconncomp([[1, 0, 1]]))
    """
    if not isinstance(components, dict):
        raise ValueError("Supply a connected component structure")
    shape, groups = _region_groups(components)
    dtype = next((kind for kind in (np.uint8, np.uint16, np.uint32)
                  if len(groups) <= np.iinfo(kind).max), np.float64)
    return _label_array(shape, groups, dtype)


def bwlabeln(image, conn=None, *, return_count=False):
    """Label 2-D or 3-D connected components with one-based double labels.

    Use scalar connectivity or a symmetric connectivity mask. Labels
    follow column-major first occurrence. return_count also returns
    the number of objects.

    Example: bwlabeln([[[1, 0], [0, 1]]], 6, return_count=True)
    """
    mask = _binary_image(image)
    _, groups = _components(mask, conn)
    result = _label_array(mask.shape, groups, np.float64)
    return (result, len(groups)) if return_count else result


def _lut_weights(size):
    return (1 << np.arange(size * size)).reshape((size, size), order="F")


def bwlookup(image, lut):
    """Filter a binary image using a 16- or 512-element lookup table.

    2 by 2 windows start at each pixel. 3 by 3 windows are centered.
    Outside pixels are zero. Output class follows the table.

    Example: bwlookup([[1, 1], [1, 0]], makelut(lambda hood: hood.sum(), 2))
    """
    from scipy.ndimage import correlate

    values = np.asarray(lut).squeeze()
    if values.ndim != 1 or values.size not in (16, 512) or values.dtype.kind not in "biuf":
        raise ValueError("Lookup table must be a real or logical vector with 16 or 512 elements")
    mask = _binary_image(image, volume=False)
    size = 2 if values.size == 16 else 3
    codes = correlate(mask.astype(np.int16), _lut_weights(size), mode="constant", origin=-1 if size == 2 else 0)
    return values[codes]


def makelut(function, size):
    """Evaluate a callback on all possible 2 by 2 or 3 by 3 binary windows.

    The callback returns a real or logical scalar. Output is a column
    vector usable by bwlookup. Neighborhoods use column-major bit order.

    Example: lut = makelut(lambda hood: hood.sum() >= 2, 2)
    """
    length = _integer(size, 2, "Neighborhood width")
    if length not in (2, 3) or not callable(function):
        raise ValueError("Supply a callable and neighborhood width 2 or 3")
    weights = _lut_weights(length)
    values = []
    for code in range(1 << (length * length)):
        result = np.asarray(function((code & weights) != 0))
        if result.ndim != 0 or result.dtype.kind not in "biuf":
            raise ValueError("Neighborhood callback must return a real or logical scalar")
        values.append(result[()])
    return np.asarray(values).reshape(-1, 1)


def _volume(data):
    array = _numeric(data, "Volume", logical=True)
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError("Supply a finite three-dimensional array")
    return array


def imgradientxyz(image, method="sobel"):
    """Return (Gx, Gy, Gz) for a dense 3-D image with replicated boundaries.

    Use 'sobel', 'prewitt', 'central', or 'intermediate'. Axes increase
    along columns, rows, and planes, respectively.

    Example: gx, gy, gz = imgradientxyz([[[1, 2, 3]]], 'central')
    """
    from scipy.ndimage import correlate, correlate1d

    data = _volume(image)
    if not isinstance(method, str):
        raise ValueError("Gradient method must be a string")
    name = method.lower()
    axes = (1, 0, 2)
    if name in ("sobel", "prewitt"):
        return tuple(correlate(data, _derivative_kernel(name, axis), mode="nearest") for axis in axes)
    stencils = {"central": (-0.5, 0, 0.5), "intermediate": (0, -1, 1)}
    if name not in stencils:
        raise ValueError("Use the sobel, prewitt, central, or intermediate method")
    return tuple(correlate1d(data, stencils[name], axis=axis, mode="nearest") for axis in axes)


def imgradient3(image_or_gx, method_or_gy="sobel", gz=None):
    """Return 3-D gradient magnitude, azimuth and elevation in degrees.

    Pass an image and a method, or three directional arrays from
    imgradientxyz. Azimuth is measured in the image plane from +x.

    Example: magnitude, azimuth, elevation = imgradient3([[[0, 1, 2]]], 'central')
    """
    if gz is None:
        gx, gy, depth = imgradientxyz(image_or_gx, method_or_gy)
    else:
        gx, gy, depth = (_volume(data) for data in (image_or_gx, method_or_gy, gz))
        if gx.shape != gy.shape or gx.shape != depth.shape:
            raise ValueError("Directional gradients must share one shape")
        dtype = np.float32 if any(data.dtype == np.float32 for data in (gx, gy, depth)) else np.float64
        gx, gy, depth = (data.astype(dtype, copy=False) for data in (gx, gy, depth))
    horizontal = np.hypot(gx, gy)
    return np.hypot(horizontal, depth), np.degrees(np.arctan2(-gy, gx)), np.degrees(np.arctan2(depth, horizontal))


def bwmorph3(image, operation):
    """Perform a 3-D 'clean', 'fill', or 'majority' morphology operation.

    Clean removes isolated voxels, fill closes 6-connected one-voxel
    holes, and majority applies a threshold of 14 in a 27-voxel window.

    Example: bwmorph3([[[1, 0, 0, 1, 1]]], 'clean')
    """
    from scipy.ndimage import correlate

    mask = _binary_image(image)
    if mask.ndim != 3 or not isinstance(operation, str):
        raise ValueError("Supply a 3-D binary volume and operation name")
    name = operation.lower()
    if name not in ("clean", "fill", "majority"):
        raise ValueError("Operation must be clean, fill, or majority")
    neighbors = correlate(mask.astype(np.int8), conndef(3, "minimal" if name == "fill" else "maximal"),
                          mode="constant")
    if name == "clean":
        return mask & (neighbors > 1)
    if name == "fill":
        return mask | (neighbors == 6)
    return neighbors >= 14


def bwpack(image):
    """Pack every 32 rows of a binary image into uint32 words by column.

    The first row in each block occupies the least significant bit.

    Example: bwpack([[1, 0], [1, 1]])
    """
    mask = _binary_image(image, volume=False)
    rows, cols = mask.shape
    count = (rows + 31) // 32
    padded = np.pad(mask, ((0, count * 32 - rows), (0, 0)))
    bits = padded.reshape(count, 32, cols).astype(np.uint32)
    return np.bitwise_or.reduce(bits << np.arange(32, dtype=np.uint32)[None, :, None], axis=1)


def bwunpack(packed, rows=None):
    """Unpack uint32 words to logical pixels, optionally selecting row count.

    Plain numeric lists of integers in uint32 range can also be passed.

    Example: bwunpack([[3, 2]], 2)
    """
    data = np.atleast_2d(np.asarray(packed))
    if (data.ndim != 2 or data.dtype.kind not in "iuf" or not np.isfinite(data).all()
            or np.any((data < 0) | (data > 2**32 - 1) | (data != np.floor(data)))):
        raise ValueError("Supply a matrix of uint32 packed words")
    row_count = data.shape[0] * 32 if rows is None else _integer(rows, 0, "Image row count")
    if row_count > data.shape[0] * 32:
        raise ValueError("Row count exceeds packed data")
    shifts = np.arange(32, dtype=np.uint32)
    bits = (data.astype(np.uint32)[:, None, :] >> shifts[None, :, None]) & 1
    return bits.reshape(data.shape[0] * 32, data.shape[1])[:row_count].astype(bool)
