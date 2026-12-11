"""Thresholding and connected-region operations on dense images."""

from collections import deque

import numpy as np

from .catalog import _integer
from .image import (_INTENSITY_TYPES, _image_array, _normalized_intensities,
                    _otsu, _require_unit_range, _restore_class)
from .image_analysis import (_binary_image, _components, _connectivity,
                             imclose, imdilate, imerode, imopen)
from .image_geometry import _real
from .image_intensity import _vector
from .image_morphology import (_morphology_image, _reconstruction, _regional_extrema,
                               _subtract_height)
from .image_neighborhood import _sizes


def imquantize(image, levels, values=None, *, return_index=False):
    """Quantize an image into intervals bounded by ascending thresholds.

    Threshold equality falls in the lower interval. By default the output
    contains one-based interval indices as doubles. An optional value
    vector assigns custom values and controls the output class.

    Example: imquantize([[0, 2, 3, 7]], [2, 5], [10, 20, 30])
    """
    data = np.asarray(image)
    if data.dtype.kind not in "iuf":
        raise ValueError("Supply a real numeric image")
    thresholds = _vector(levels, "Thresholds")
    if not thresholds.size or np.any(thresholds[1:] <= thresholds[:-1]):
        raise ValueError("Thresholds must be strictly increasing")
    indices = np.searchsorted(thresholds, data, side="left")
    labels = np.asarray(indices + 1, dtype=float)
    if values is None:
        result = labels
    else:
        mapping = np.asarray(values)
        if (mapping.ndim > 2 or mapping.ndim == 2 and 1 not in mapping.shape
                or mapping.dtype.kind not in "biuf" or mapping.size != len(thresholds) + 1):
            raise ValueError("Supply one real or logical output value per quantization interval")
        result = mapping.ravel()[indices]
    return (result, labels) if return_index else result


def otsuthresh(counts, *, return_effectiveness=False):
    """Return the normalized Otsu threshold from equally spaced histogram bins.

    Counts must be finite and nonnegative. Set return_effectiveness to
    include the fraction of variance explained by the selected split.

    Example: otsuthresh([2, 0, 0, 2], return_effectiveness=True)
    """
    histogram = _vector(counts, "Histogram counts").astype(float)
    if histogram.size < 2 or np.any(histogram < 0):
        raise ValueError("Supply at least two nonnegative histogram counts")
    peak = histogram.max()
    result = _otsu(histogram / peak) if peak else (0.0, 0.0)
    return result if return_effectiveness else result[0]


def _multi_otsu(counts, classes):
    occupied = np.flatnonzero(counts)
    weights = counts[occupied].astype(float)
    weights /= weights.sum()
    mean = np.dot(weights, occupied)
    variance = np.dot(weights, (occupied - mean)**2)
    cumulative = np.r_[0.0, np.cumsum(weights)]
    moments = np.r_[0.0, np.cumsum(weights * (occupied - mean))]
    weight = cumulative[1:][None, :] - cumulative[:-1][:, None]
    moment = moments[1:][None, :] - moments[:-1][:, None]
    scores = np.divide(moment**2, weight, out=np.full_like(moment, -np.inf), where=weight > 0)
    best = scores[0]
    splits = []
    for _ in range(1, classes):
        candidates = scores[1:] + best[:-1, None]
        previous = np.argmax(candidates, axis=0)
        best = candidates[previous, np.arange(len(best))]
        splits.append(previous)
    end = len(occupied) - 1
    levels = []
    for previous in reversed(splits):
        end = previous[end]
        levels.append((occupied[end] + occupied[end + 1] - 1) / 2)
    return np.asarray(levels[::-1]), float(np.clip(best[-1] / variance, 0, 1))


def multithresh(image, count=1, *, return_effectiveness=False):
    """Choose up to twenty thresholds by multilevel Otsu optimization.

    Quantize the observed image range to 256 histogram bins and maximize
    between-class variance using dynamic programming. Return thresholds
    in the original intensity units. Degenerate images give effectiveness 0.

    Example: multithresh([[0, 0, 10, 10, 50, 50]], 2, return_effectiveness=True)
    """
    source = _image_array(image, _INTENSITY_TYPES)
    data = source.astype(float)
    number = _integer(count, 1, "Threshold count")
    if number > 20 or not data.size or not np.all(np.isfinite(data)):
        raise ValueError("Supply finite nonempty image data and at most twenty thresholds")
    low, high = data.min(), data.max()
    scale = max(abs(low), abs(high), np.finfo(float).tiny)
    minimum, maximum = low / scale, high / scale
    if high == low:
        thresholds, effectiveness = np.repeat(low, number), 0.0
    else:
        bins = np.floor(255 * (data / scale - minimum) / (maximum - minimum) + 0.5)
        histogram = np.bincount(bins.astype(np.intp).ravel(), minlength=256)
        if np.count_nonzero(histogram) <= number:
            unique = np.unique(data)
            if len(unique) <= number:
                filler = np.linspace(minimum, maximum, 2 * number + 1) * scale
                extras = np.setdiff1d(filler, unique)
                thresholds = np.sort(np.r_[unique, extras[:number - len(unique)]])
                if len(thresholds) < number:
                    thresholds = np.pad(thresholds, (0, number - len(thresholds)), mode="edge")
                effectiveness = 0.0
            else:
                levels, effectiveness = _multi_otsu(histogram, np.count_nonzero(histogram))
                thresholds = np.interp(np.linspace(0, len(levels) - 1, number),
                                       np.arange(len(levels)), levels)
                thresholds = ((1 - thresholds / 255) * minimum + thresholds / 255 * maximum) * scale
        elif number == 1:
            threshold, effectiveness = _otsu(histogram)
            thresholds = np.array([((1 - threshold) * minimum + threshold * maximum) * scale])
        else:
            levels, effectiveness = _multi_otsu(histogram, number + 1)
            thresholds = ((1 - levels / 255) * minimum + levels / 255 * maximum) * scale
    result = _restore_class(thresholds.reshape(1, -1), source.dtype)
    return (result, effectiveness) if return_effectiveness else result


def adaptthresh(image, sensitivity=0.5, *, neighborhood_size=None,
                foreground_polarity="bright", statistic="mean"):
    """Compute an adaptive normalized threshold for a grayscale image or volume.

    Compute a local mean, median, or Gaussian-weighted mean with replicated
    borders. The mean is multiplied by 1.6 minus sensitivity for bright
    foreground or 0.4 plus sensitivity for dark foreground. Use a less-than
    comparison to segment dark foreground.

    Example: adaptthresh([[0.1, 0.5, 0.9]], neighborhood_size=[1, 3])
    """
    from scipy.ndimage import correlate1d, median_filter, uniform_filter

    source = _morphology_image(image, _INTENSITY_TYPES)
    data = _normalized_intensities(source)
    _require_unit_range(data, "Image")
    amount = _real(sensitivity, "Sensitivity")
    if not 0 <= amount <= 1:
        raise ValueError("Sensitivity must be between zero and one")
    if foreground_polarity not in ("bright", "dark"):
        raise ValueError("Foreground polarity must be 'bright' or 'dark'")
    sizes = (tuple(2 * (n // 16) + 1 for n in data.shape) if neighborhood_size is None
             else _sizes(neighborhood_size, data.ndim, "Neighborhood size"))
    if statistic not in ("mean", "median", "gaussian"):
        raise ValueError("Statistic must be 'mean', 'median' or 'gaussian'")
    if not data.size:
        return data.copy()
    if statistic == "mean":
        baseline = uniform_filter(data, size=sizes, mode="nearest")
    elif statistic == "median":
        baseline = median_filter(data, size=sizes, mode="nearest")
    else:
        baseline = data
        for axis, size in enumerate(sizes):
            indexes = np.arange(size) - size // 2
            weights = np.exp(-0.5 * (indexes / (size / 6)) ** 2)
            baseline = correlate1d(baseline, weights / weights.sum(), axis=axis, mode="nearest")
    factor = 1.6 - amount if foreground_polarity == "bright" else 0.4 + amount
    return np.clip(factor * baseline, 0, 1)


_CARDINAL = ((0, -1), (-1, 0), (0, 1), (1, 0))
_RING = ((0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1))


def _trace_centers(region, connectivity):
    offsets = _RING if connectivity == 8 else _CARDINAL
    start_index = np.flatnonzero(region.ravel(order="F"))[0]
    start = np.unravel_index(start_index, region.shape, order="F")
    current, scan = start, 0
    path = [start]
    seen = set()
    padded = np.pad(region, 1)
    while True:
        for step in range(len(offsets)):
            direction = (scan + step) % len(offsets)
            row, column = offsets[direction]
            neighbor = current[0] + row, current[1] + column
            if padded[neighbor[0] + 1, neighbor[1] + 1]:
                break
        else:
            break
        edge = current, neighbor
        if edge in seen:
            break
        seen.add(edge)
        path.append(neighbor)
        if connectivity == 8:
            back = offsets[(direction - 1) % len(offsets)]
            scan = offsets.index((back[0] - row, back[1] - column))
        else:
            scan = (direction - 1) % len(offsets)
        current = neighbor
    if path[-1] != path[0]:
        path.append(start)
    return np.asarray(path, dtype=float) + 1


def _trace_edges(region):
    padded = np.pad(region, 1)
    shifted = (padded[:-2, 1:-1], padded[1:-1, 2:], padded[2:, 1:-1], padded[1:-1, :-2])
    corners = ((0, 0), (0, 1), (1, 1), (1, 0))
    outgoing = {}
    for direction, neighbor in enumerate(shifted):
        a, b = corners[direction]
        c, d = corners[(direction + 1) % 4]
        for row, column in np.argwhere(region & ~neighbor):
            begin, end = (row + a, column + b), (row + c, column + d)
            outgoing.setdefault(begin, {})[direction] = end
    start = min(outgoing)
    current, direction = start, 0
    path = [start]
    while True:
        choices = outgoing[current]
        # Turn left first to continue around diagonally joined pixels.
        direction = next(step % 4 for step in range(direction - 1, direction + 3) if step % 4 in choices)
        current = choices.pop(direction)
        path.append(current)
        if current == start:
            break
    return np.asarray(path, dtype=float) + 0.5


def _border_labels(labels):
    return np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]) if labels.size else np.array([0])


def _boundary_relations(labels, count):
    size = int(labels.max(initial=0))
    graph = [set() for _ in range(size + 1)]
    for x, y in ((labels[:-1], labels[1:]), (labels[:, :-1], labels[:, 1:])):
        contact = (x != y) & (((x <= count) != (y <= count)) | (x == 0) | (y == 0))
        for a, b in np.unique(np.column_stack((x[contact], y[contact])), axis=0):
            graph[a].add(b)
            graph[b].add(a)
    for root in _border_labels(labels):
        graph[0].add(root)
    dependency = np.zeros((size, size), dtype=bool)
    queue, seen = deque([0]), {0}
    while queue:
        parent = queue.popleft()
        for child in sorted(graph[parent] - seen):
            if parent:
                dependency[child - 1, parent - 1] = True
            seen.add(child)
            queue.append(child)
    return dependency


def bwboundaries(image, conn=8, options="holes", *, trace_style="pixelcenter",
                 coordinate_order="yx", return_labels=False, return_count=False, return_adjacency=False):
    """Trace 2-D object and hole boundaries in one-based coordinates.

    Use 4 or 8 neighbors and 'holes' or 'noholes'. Pixel centers or
    pixel edges can be traced as (row, column) or (x, y). Optional
    outputs give labels, object count and dense child-to-parent relations.

    Example: bwboundaries([[1, 1], [1, 0]], options="noholes")
    """
    from scipy.ndimage import label

    data = _binary_image(image, volume=False)
    if isinstance(conn, str):
        options, conn = conn, 8
    if conn not in (4, 8) or options not in ("holes", "noholes"):
        raise ValueError("Use 4 or 8 neighbors and 'holes' or 'noholes'")
    if trace_style not in ("pixelcenter", "pixeledge") or coordinate_order not in ("yx", "xy"):
        raise ValueError("Specify a supported trace style and coordinate order")
    _, objects = _components(data, conn)
    groups = list(objects)
    count = len(objects)
    if options == "holes" and data.size:
        _, background_structure = _connectivity(12 - conn, 2)
        background, _ = label(~data, structure=background_structure)
        backgrounds = _border_labels(background)
        holes = (background != 0) & ~np.isin(background, backgrounds)
        _, enclosed = _components(holes, 12 - conn)
        groups.extend(enclosed)

    height, width = data.shape
    labels = np.zeros((height, width), dtype=np.intp)
    boundaries = []
    for index, pixels in enumerate(groups, 1):
        rows, columns = np.unravel_index(pixels, data.shape, order="F")
        labels[rows, columns] = index
        top, left = rows.min(), columns.min()
        local = np.zeros((rows.max() - top + 1, columns.max() - left + 1), dtype=bool)
        local[rows - top, columns - left] = True
        if trace_style == "pixeledge":
            path = _trace_edges(local)
        else:
            path = _trace_centers(local, conn if index <= count else 12 - conn)
        path += (top, left)
        boundaries.append(path if coordinate_order == "yx" else path[:, ::-1])
    if return_adjacency:
        return boundaries, labels, count, _boundary_relations(labels, count)
    if return_count:
        return boundaries, labels, count
    return (boundaries, labels) if return_labels else boundaries


def bwselect(image, columns, rows, conn=8, *, return_indices=False):
    """Select connected components containing any given pixel.

    Columns and rows are one-based coordinates. Fractional coordinates
    round to the nearest pixel. Optional indices are one-based in
    column-major order.

    Example: bwselect([[1, 0, 0], [0, 0, 1]], [3], [2])
    """
    from scipy.ndimage import label

    data = _binary_image(image, volume=False)
    x, y = _vector(columns, "Columns"), _vector(rows, "Rows")
    if x.size != y.size:
        raise ValueError("Columns and rows must have equal lengths")
    col, row = np.floor(x + 0.5), np.floor(y + 0.5)
    if np.any((row < 1) | (row > data.shape[0]) | (col < 1) | (col > data.shape[1])):
        raise ValueError("Selected pixels must lie within the image")
    _, structure = _connectivity(conn, 2)
    labels, _ = label(data, structure=structure)
    chosen = labels[row.astype(np.intp) - 1, col.astype(np.intp) - 1]
    result = np.isin(labels, chosen[chosen > 0])
    if return_indices:
        return result, (np.flatnonzero(result.ravel(order="F")) + 1).reshape(-1, 1)
    return result


def _neighbors(data):
    padded = np.pad(data, 1)
    height, width = data.shape
    return np.array([padded[1 + row:1 + row + height, 1 + col:1 + col + width]
                     for row, col in _RING])


def _neighbor_components(bits):
    from scipy.ndimage import label

    rules = np.zeros(256, dtype=bool)
    for value in np.flatnonzero(bits):
        grid = np.zeros((3, 3), dtype=bool)
        for index, (row, column) in enumerate(_RING):
            grid[row + 1, column + 1] = bool(value & (1 << index))
        rules[value] = label(grid, structure=np.ones((3, 3), bool))[1] > 1
    return rules


def _thin(data):
    # Guo-Hall parallel thinning uses two directional deletion substeps.
    for substep in range(2):
        west, nw, north, ne, east, se, south, sw = _neighbors(data)
        transitions = np.sum([~north & (ne | east), ~east & (se | south),
                              ~south & (sw | west), ~west & (nw | north)], axis=0)
        n1 = np.sum([nw | north, ne | east, se | south, sw | west], axis=0)
        n2 = np.sum([north | ne, east | se, south | sw, west | nw], axis=0)
        boundary = ((south | sw | ~nw) & west if substep == 0
                    else (north | ne | ~se) & east)
        count = np.minimum(n1, n2)
        data = data & ~((transitions == 1) & (count >= 2) & (count <= 3) & ~boundary)
    return data


def _morph_step(data, op):
    square = np.ones((3, 3), dtype=bool)
    if op == "dilate":
        return imdilate(data, square)
    if op == "erode":
        return imerode(data, square)
    if op == "open":
        return imopen(data, square)
    if op == "close":
        return imclose(data, square)
    if op == "tophat":
        return data & ~imopen(data, square)
    if op == "bothat":
        return imclose(data, square) & ~data
    if op == "thin":
        return _thin(data)

    adjacent = _neighbors(data)
    total = adjacent.sum(axis=0)
    cardinals = adjacent[::2]
    if op == "clean":
        return data & (total != 0)
    if op == "fill":
        return data | np.all(cardinals, axis=0)
    if op == "majority":
        return total + data >= 5
    if op == "remove":
        return data & ~np.all(cardinals, axis=0)
    if op == "endpoints":
        return data & (total == 1)
    if op == "spur":
        return data & ~((total == 1) & ~np.any(cardinals, axis=0))
    if op == "branchpoints":
        transitions = np.sum(adjacent & ~np.roll(adjacent, 1, axis=0), axis=0)
        return data & (transitions >= 3)
    if op == "diag":
        return data | np.any(cardinals & np.roll(cardinals, 1, axis=0)
                             & ~np.roll(adjacent[1::2], 1, axis=0), axis=0)
    patterns = np.sum(adjacent * (1 << np.arange(8))[:, None, None], axis=0)
    populations = np.bincount(patterns.ravel(), minlength=256)
    return data | _neighbor_components(populations)[patterns]


def bwmorph(image, operation, count=1):
    """Apply supported 3-by-3 morphological operations to a binary image.

    Operations include bothat, branchpoints, bridge, clean, close, diag,
    dilate, endpoints, erode, fill, majority, open, remove, spur, thin and
    tophat. Use a nonnegative count or infinity to iterate to a fixed point.

    Example: bwmorph([[0, 1, 0, 0, 1, 1]], "clean")
    """
    supported = {"bothat", "branchpoints", "bridge", "clean", "close", "diag", "dilate",
                 "endpoints", "erode", "fill", "majority", "open", "remove", "spur", "thin", "tophat"}
    if not isinstance(operation, str) or operation.lower() not in supported:
        raise ValueError("Unknown or unsupported binary morphology operation")
    data = _binary_image(image, volume=False)
    steps = None if np.isscalar(count) and count == np.inf else _integer(count, 0, "Count")
    previous = None
    while data.size and steps != 0:
        result = _morph_step(data, operation.lower())
        if np.array_equal(result, data) or steps is None and previous is not None and np.array_equal(result, previous):
            return result
        previous, data = data, result
        if steps is not None:
            steps -= 1
    return data


def _dual(data):
    return -data if data.dtype.kind == "f" else np.bitwise_not(data)


def _suppress(data, height, structure, *, maxima):
    value = _real(height, "Height")
    if value < 0:
        raise ValueError("Height must be nonnegative")
    mask = data if maxima else _dual(data)
    reconstructed = _reconstruction(_subtract_height(mask, value), mask, structure)
    return reconstructed if maxima else _dual(reconstructed)


def imhmax(image, height, conn=None):
    """Suppress regional maxima with peaks shallower than a nonnegative height.

    Use morphological reconstruction of a lowered marker beneath the
    source grayscale image or volume. Preserve the input class.

    Example: imhmax([[0, 1, 0, 5, 0]], 2)
    """
    data = _morphology_image(image)
    _, structure = _connectivity(conn, data.ndim)
    return _suppress(data, height, structure, maxima=True)


def imhmin(image, height, conn=None):
    """Suppress regional minima shallower than a nonnegative height.

    Grayscale reconstruction by erosion operates on a raised marker.
    Retain the class of the input image or volume.

    Example: imhmin([[5, 4, 5, 0, 5]], 2)
    """
    data = _morphology_image(image)
    _, structure = _connectivity(conn, data.ndim)
    return _suppress(data, height, structure, maxima=False)


def imextendedmin(image, height, conn=None):
    """Find regional minima after the H-minima transform.

    Returns a logical mask for a two-dimensional image or a volume.

    Example: imextendedmin([[5, 4, 5, 0, 5]], 2)
    """
    data = _morphology_image(image)
    _, structure = _connectivity(conn, data.ndim)
    return _regional_extrema(_suppress(data, height, structure, maxima=False), structure, maxima=False)


def imimposemin(image, marker, conn=None):
    """Impose regional minima at marked pixels by grayscale reconstruction.

    The marker matches the spatial shape. Nonzero values select minima.
    Raised mask values advance one integer or floating-point step before
    reconstruction by erosion. The result retains the input class.

    Example: imimposemin([[5, 1, 5, 2, 5]], [[0, 1, 0, 0, 0]])
    """
    data = _morphology_image(image, _INTENSITY_TYPES)
    seeds = _binary_image(marker)
    if seeds.shape != data.shape:
        raise ValueError("Marker and image must have the same shape")
    _, structure = _connectivity(conn, data.ndim)
    if not data.size:
        return data.copy()
    if data.dtype.kind == "f":
        value = np.finfo(data.dtype)
        with np.errstate(over="ignore", under="ignore"):
            low = np.maximum(np.nextafter(data.min(), -np.inf), -value.max)
            high = value.max
            raised = np.minimum(np.nextafter(data, np.inf), high)
    else:
        value = np.iinfo(data.dtype)
        low, high = value.min, value.max
        raised = np.minimum(data, high - 1) + 1
    minima = np.where(seeds, low, high).astype(data.dtype)
    mask = np.minimum(raised, minima).astype(data.dtype)
    return _dual(_reconstruction(_dual(minima), _dual(mask), structure))
