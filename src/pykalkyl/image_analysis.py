"""Dense image edges, morphology, region measurements, and color conversion."""

import heapq
from itertools import product
from math import cos, radians, sin

import numpy as np

from .catalog import _integer
from .image import _RGB_TYPES, _image_array, _normalized_intensities, _require_unit_range
from .image_geometry import _GEOMETRY_TYPES, _IMAGE_TYPES, _image_matrix, _real


def edge(image, method="sobel", threshold=None, direction="both", *, sigma=None,
         thinning=True, return_threshold=False, return_gradients=False):
    """Detect edges in a finite grayscale or logical image on the CPU.

    Supports Sobel, Prewitt and Canny. Sobel and Prewitt accept 'both',
    'horizontal' or 'vertical' and can skip thinning with thinning=False.
    Supply Canny's [low, high] threshold, a scalar high threshold or None;
    Gaussian standard deviation defaults to sqrt(2). The automatic thresholds
    and thinning depend on the implemented gradient algorithm.
    return_threshold=True adds the threshold. return_gradients=True
    yields (mask, threshold, horizontal gradient, vertical gradient).

    Example: edge([[0, 0, 1, 1]] * 5, 'sobel', 0.25)
    """
    from scipy import ndimage as ndi

    data = _image_matrix(image)
    if not np.all(np.isfinite(data)):
        raise ValueError("Image must be finite")
    data = _normalized_intensities(data)
    if not isinstance(method, str) or method.lower() not in ("sobel", "prewitt", "canny"):
        raise ValueError("Method must be 'sobel', 'prewitt' or 'canny'")
    method = method.lower()
    if not isinstance(thinning, (bool, np.bool_)):
        raise ValueError("thinning must be boolean")
    if method == "canny":
        if not isinstance(direction, str) and sigma is None:
            sigma, direction = direction, "both"
        if direction != "both" or not thinning:
            raise ValueError("Canny uses both gradient directions and thinning")
        width = np.sqrt(2) if sigma is None else _real(sigma, "Sigma")
        if width <= 0:
            raise ValueError("Sigma must be positive")
        gx = ndi.gaussian_filter(data, width, order=(0, 1), mode="nearest")
        gy = ndi.gaussian_filter(data, width, order=(1, 0), mode="nearest")
        magnitude = np.hypot(gx, gy)
        peak = magnitude.max(initial=0)
        if peak:
            magnitude /= peak
        if threshold is None:
            high = float(np.quantile(magnitude, 0.7)) if magnitude.size else 0.0
            low = 0.4 * high
        elif np.ndim(threshold) == 0:
            high = _real(threshold, "Threshold")
            low = 0.4 * high
        else:
            limits = np.asarray(threshold)
            if limits.shape not in ((2,), (1, 2), (2, 1)):
                raise ValueError("Canny threshold must be a scalar or [low, high]")
            low, high = (_real(value, "Threshold") for value in limits.ravel())
        if not 0 <= low <= high <= 1:
            raise ValueError("Canny thresholds must satisfy 0 <= low <= high <= 1")
        candidates = _thin_edges(magnitude, gx, gy)
        strong = candidates & (magnitude >= high)
        weak = candidates & (magnitude >= low)
        result = ndi.binary_propagation(strong, structure=np.ones((3, 3), dtype=bool), mask=weak)
        level = np.array([low, high])
    else:
        if not isinstance(direction, str) or direction.lower() not in ("both", "horizontal", "vertical"):
            raise ValueError("Direction must be 'both', 'horizontal' or 'vertical'")
        if sigma is not None:
            raise ValueError("Sigma is supported with the Canny method")
        direction = direction.lower()
        operation, divisor = (ndi.sobel, 8) if method == "sobel" else (ndi.prewitt, 6)
        gx = operation(data, axis=1, mode="nearest") / divisor
        gy = operation(data, axis=0, mode="nearest") / divisor
        dx = np.zeros_like(gx) if direction == "horizontal" else gx
        dy = np.zeros_like(gy) if direction == "vertical" else gy
        magnitude = np.hypot(dx, dy)
        if threshold is None:
            level = 2 * float(np.sqrt(np.mean(magnitude**2))) if magnitude.size else 0.0
        else:
            level = _real(threshold, "Threshold")
        if level < 0:
            raise ValueError("Threshold must be nonnegative")
        result = magnitude > level
        if thinning:
            result &= _thin_edges(magnitude, dx, dy)
    if return_gradients:
        return result, level, gx, gy
    if return_threshold:
        return result, level
    return result


def _thin_edges(magnitude, gx, gy):
    from scipy.ndimage import map_coordinates

    if not magnitude.size:
        return np.zeros_like(magnitude, dtype=bool)
    norm = np.hypot(gx, gy)
    norm[norm == 0] = 1
    x_step, y_step = gx / norm, gy / norm
    y, x = np.ogrid[:magnitude.shape[0], :magnitude.shape[1]]
    before = map_coordinates(magnitude, [y - y_step, x - x_step], order=1, mode="nearest")
    after = map_coordinates(magnitude, [y + y_step, x + x_step], order=1, mode="nearest")
    return (magnitude > before) & (magnitude >= after)


def _footprint(neighborhood):
    data = np.asarray(neighborhood)
    if data.ndim > 3 or data.dtype.kind not in "biuf" or not np.all(np.isfinite(data)):
        raise ValueError("Neighborhood must be a finite real array of at most three dimensions")
    data = np.atleast_2d(data).astype(bool, copy=True)
    if not data.any():
        raise ValueError("Neighborhood must contain at least one true element")
    return data


def strel(shape, *parameters):
    """Construct a flat structuring element as a logical neighborhood array.

    Supports arbitrary masks, square, rectangle, disk, diamond, line,
    octagon, cube, cuboid, and sphere. Disk elements use exact Euclidean
    distance (the explicit n=0 mode). The
    neighborhood can be passed directly to the morphology functions.

    Example: se = strel('disk', 2, 0)
    """
    if not isinstance(shape, str):
        if parameters:
            raise ValueError("An arbitrary neighborhood takes one argument")
        return _footprint(shape)
    shape = shape.lower()
    if shape == "arbitrary" and len(parameters) == 1:
        return _footprint(parameters[0])
    if shape in ("square", "cube") and len(parameters) == 1:
        side = _integer(parameters[0], 1, "Side length")
        return np.ones((side,) * (2 if shape == "square" else 3), dtype=bool)
    if shape in ("rectangle", "cuboid") and len(parameters) == 1:
        values = np.asarray(parameters[0])
        ndims = 2 if shape == "rectangle" else 3
        if values.size != ndims or values.ndim > 2 or values.ndim == 2 and 1 not in values.shape:
            raise ValueError(f"{shape} requires a {ndims}-element size vector")
        size = tuple(_integer(item, 1, "Side length") for item in values.ravel())
        return np.ones(size, dtype=bool)
    if shape == "line" and len(parameters) == 2:
        length, angle = (_real(item, label) for item, label in zip(parameters, ("Length", "Angle")))
        if length <= 0:
            raise ValueError("Line length must be positive")
        theta = radians(angle % 180)
        offset = (length - 1) / 2
        end = np.array([-offset * sin(theta), offset * cos(theta)])
        y, x = np.copysign(np.floor(np.abs(end) + 0.5), end).astype(np.intp)
        steps = 2 * max(abs(y), abs(x)) + 1
        rows = np.rint(np.linspace(-y, y, steps)).astype(np.intp) + abs(y)
        columns = np.rint(np.linspace(-x, x, steps)).astype(np.intp) + abs(x)
        footprint = np.zeros((2 * abs(y) + 1, 2 * abs(x) + 1), dtype=bool)
        footprint[rows, columns] = True
        return footprint
    if shape in ("disk", "diamond", "octagon", "sphere"):
        if len(parameters) not in ((1, 2) if shape == "disk" else (1,)):
            raise ValueError(f"{shape} requires one radius and disk optionally accepts n=0")
        if len(parameters) == 2 and _integer(parameters[1], 0, "Disk decomposition") != 0:
            raise ValueError("Disk decomposition n must be zero for an exact disk")
        radius = _integer(parameters[0], 0, "Radius")
        if shape == "octagon" and radius % 3:
            raise ValueError("Octagon radius must be a multiple of 3")
        axes = np.ogrid[tuple(slice(-radius, radius + 1) for _ in range(3 if shape == "sphere" else 2))]
        if shape == "diamond":
            return sum(np.abs(axis) for axis in axes) <= radius
        if shape == "octagon":
            return sum(np.abs(axis) for axis in axes) <= 4 * radius // 3
        return sum(axis**2 for axis in axes) <= radius**2
    raise ValueError("Supply a supported structuring element shape and dimensions")


def _morphology(image, element, dilation, output_size="same"):
    from scipy import ndimage as ndi

    data = np.atleast_2d(_image_array(image, _IMAGE_TYPES))
    footprint = _footprint(element)
    if footprint.ndim > data.ndim:
        raise ValueError("Structuring element cannot have more dimensions than image")
    footprint = footprint.reshape(footprint.shape + (1,) * (data.ndim - footprint.ndim))
    if not isinstance(output_size, str) or output_size.lower() not in ("same", "full"):
        raise ValueError("Output size must be 'same' or 'full'")
    if not data.size:
        return data.copy()
    center = tuple((length - 1) // 2 for length in footprint.shape)
    origin = tuple(value - length // 2 for value, length in zip(center, footprint.shape))
    if data.dtype.kind == "b":
        boundary = not dilation
    elif data.dtype.kind in "iu":
        limit = np.iinfo(data.dtype)
        boundary = limit.min if dilation else limit.max
    else:
        boundary = -np.inf if dilation else np.inf
    if output_size.lower() == "full":
        widths = tuple((value, length - 1 - value) for value, length in zip(center, footprint.shape))
        if not dilation:
            widths = tuple((right, left) for left, right in widths)
        data = np.pad(data, widths, mode="constant", constant_values=boundary)
    operation = ndi.grey_dilation if dilation else ndi.grey_erosion
    return operation(data, footprint=footprint, mode="constant", cval=boundary, origin=origin)


def imerode(image, element, output_size="same"):
    """Erode a binary or grayscale image using a flat structuring element.

    Pass a strel neighborhood or a logical mask. The morphology uses
    class-maximum padding. 'same' and 'full' output sizes are supported.

    Example: imerode([[True, True, False]], strel([[1, 1]]))
    """
    return _morphology(image, element, False, output_size)


def imdilate(image, element, output_size="same"):
    """Dilate a binary or grayscale image using a flat structuring element.

    Pass a strel neighborhood or a logical mask. The morphology uses
    class-minimum padding. 'same' and 'full' output sizes are supported.

    Example: imdilate([[False, True, False]], strel([[1, 1, 1]]))
    """
    return _morphology(image, element, True, output_size)


def imopen(image, element):
    """Open a binary or grayscale image by erosion followed by dilation.

    Use a flat strel neighborhood or a binary mask.

    Example: imopen([[False, True, False]], strel([[1, 1, 1]]))
    """
    return imdilate(imerode(image, element), element)


def imclose(image, element):
    """Close a binary or grayscale image by dilation followed by erosion.

    Use a flat strel neighborhood or a binary mask.

    Example: imclose([[True, True, False, True, True]], strel([[1, 1, 1]]))
    """
    return imerode(imdilate(image, element), element)


def _connectivity(conn, ndim, *, minimal=False):
    from scipy.ndimage import generate_binary_structure

    levels = {2: {4: 1, 8: 2}, 3: {6: 1, 18: 2, 26: 3}}[ndim]
    if conn is None:
        conn = min(levels) if minimal else max(levels)
    if np.ndim(conn) == 0:
        scalar = _integer(conn, 1, "Connectivity")
        if scalar not in levels:
            raise ValueError(f"Connectivity must be one of {tuple(levels)}")
        return scalar, generate_binary_structure(ndim, levels[scalar])
    structure = np.asarray(conn)
    if (structure.shape != (3,) * ndim or structure.dtype.kind not in "biuf"
            or not np.all((structure == 0) | (structure == 1)) or not structure[(1,) * ndim]
            or not np.array_equal(structure, np.flip(structure))):
        raise ValueError("Connectivity mask must be symmetric and binary, with a true center")
    structure = structure.astype(bool)
    for scalar, level in levels.items():
        if np.array_equal(structure, generate_binary_structure(ndim, level)):
            return scalar, structure
    return structure, structure


def _binary_image(image, *, volume=True):
    data = np.atleast_2d(np.asarray(image))
    if (data.dtype.kind not in "biuf" or data.ndim not in ((2, 3) if volume else (2,))
            or (data.dtype.kind == "f" and not np.all(np.isfinite(data)))):
        raise ValueError("Supply a finite real binary image" + (" or volume" if volume else ""))
    return data != 0


def _grouped_pixels(labels):
    flat = labels.ravel(order="F")
    indices = np.flatnonzero(flat)
    if not indices.size:
        return ()
    keys = flat[indices]
    order = np.argsort(keys, kind="stable")
    breaks = np.flatnonzero(np.diff(keys[order])) + 1
    return tuple(np.split(indices[order], breaks))


def _components(mask, conn):
    from scipy.ndimage import label

    connectivity, structure = _connectivity(conn, mask.ndim)
    dense, _ = label(mask, structure=structure)
    groups = sorted(_grouped_pixels(dense), key=lambda indices: indices[0])
    return connectivity, groups


def bwlabel(image, conn=8, *, return_count=False):
    """Label 4- or 8-connected regions in a 2-D binary image.

    Nonzero pixels are foreground. Labels start at 1, ordered by the
    first pixel in column-major order. Background is zero.
    return_count=True also returns the number of connected regions.

    Example: labels, count = bwlabel([[1, 0], [0, 1]], 4, return_count=True)
    """
    mask = _binary_image(image, volume=False)
    if np.ndim(conn) != 0 or _integer(conn, 1, "Connectivity") not in (4, 8):
        raise ValueError("bwlabel connectivity must be 4 or 8")
    _, groups = _components(mask, conn)
    flat = np.zeros(mask.size, dtype=np.float64)
    for number, indices in enumerate(groups, start=1):
        flat[indices] = number
    labels = flat.reshape(mask.shape, order="F")
    return (labels, len(groups)) if return_count else labels


def bwconncomp(image, conn=None):
    """Find connected regions in a 2-D binary image or a 3-D binary volume.

    Default connectivity is 8 or 26 respectively. Supply 4/8, 6/18/26,
    or a custom symmetric connectivity mask. The dictionary contains
    Connectivity, ImageSize, NumObjects, and PixelIdxList with 1-based
    column-major pixel index vectors for each connected component.

    Example: cc = bwconncomp([[True, False], [False, True]], 4)
    """
    mask = _binary_image(image)
    connectivity, groups = _components(mask, conn)
    return {"Connectivity": connectivity, "ImageSize": mask.shape, "NumObjects": len(groups),
            "PixelIdxList": tuple((indices + 1).reshape(-1, 1) for indices in groups)}


def bwareaopen(image, minimum_size, conn=None):
    """Remove connected components with fewer than minimum_size pixels.

    Supports 2-D binary images and 3-D binary volumes. Nonzero pixels
    count as foreground. The connectivity options match bwconncomp.

    Example: bwareaopen([[1, 1, 0, 1]], 2)
    """
    from scipy.ndimage import label

    mask = _binary_image(image)
    pixels = _integer(minimum_size, 0, "Minimum region size")
    _, structure = _connectivity(conn, mask.ndim)
    if not mask.size or pixels <= 1:
        return mask
    labels, count = label(mask, structure=structure)
    keep = np.bincount(labels.ravel(), minlength=count + 1) >= pixels
    keep[0] = False
    return keep[labels]


def _linear_locations(locations, shape):
    data = np.asarray(locations)
    if data.ndim > 2 or data.dtype.kind not in "iuf" or not np.all(np.isfinite(data)):
        raise ValueError("Locations must be finite row/column coordinates or 1-based linear indices")
    if np.any(data < 1) or not np.all(data == np.floor(data)):
        raise ValueError("Locations must contain positive integers")
    if data.ndim == 2 and data.shape[1] == len(shape):
        if np.any(data > shape):
            raise ValueError("Location is outside the image")
        points = data.astype(np.intp) - 1
        return np.ravel_multi_index(points.T, shape, order="F")
    if data.ndim == 2 and 1 not in data.shape:
        raise ValueError("Specify a vector of linear indices or one coordinate per column")
    if np.any(data > np.prod(shape)):
        raise ValueError("Location is outside the image")
    return data.astype(np.intp).ravel() - 1


def _fill_grayscale(data, structure):
    # A pixel's filled value is the lowest possible maximum on a path
    # from that pixel to the image border. Expand paths in that order.
    result = data.copy()
    seen = np.zeros(data.shape, dtype=bool)
    for axis in range(data.ndim):
        border = np.moveaxis(seen, axis, 0)
        border[0] = True
        border[-1] = True
    queue = [(data[point].item(), point) for point in zip(*np.nonzero(seen))]
    heapq.heapify(queue)
    offsets = tuple(tuple(point) for point in np.argwhere(structure) - 1 if point.any())
    limits = data.shape
    while queue:
        height, point = heapq.heappop(queue)
        for offset in offsets:
            neighbor = tuple(index + delta for index, delta in zip(point, offset))
            if all(0 <= index < length for index, length in zip(neighbor, limits)) and not seen[neighbor]:
                seen[neighbor] = True
                level = max(height, data[neighbor].item())
                result[neighbor] = level
                heapq.heappush(queue, (level, neighbor))
    return result


def imfill(image, locations=None, conn=None):
    """Fill holes or specified background regions in a dense image.

    Use 'holes' or omit locations to fill binary holes or grayscale
    depressions. Default connectivity is 4 in 2-D or 6 in 3-D. Pass
    positive 1-based linear seed indices, or rows of coordinates, to
    flood-fill a logical image. imfill(image, conn, 'holes') is supported.

    Example: imfill([[True, True, True], [True, False, True], [True, True, True]], 'holes')
    """
    from scipy import ndimage as ndi

    data = np.atleast_2d(_image_array(image, _GEOMETRY_TYPES))
    if data.ndim not in (2, 3) or not np.all(np.isfinite(data)):
        raise ValueError("Supply a finite 2-D image or 3-D volume")
    if isinstance(conn, str) and conn.lower() == "holes":
        locations, conn = "holes", locations
    if data.dtype.kind != "b" and locations is not None and not isinstance(locations, str) and conn is None:
        locations, conn = None, locations
    _, structure = _connectivity(conn, data.ndim, minimal=True)
    if not data.size:
        return data.copy()
    if locations is None or isinstance(locations, str):
        if locations is not None and locations.lower() != "holes":
            raise ValueError("Fill mode must be 'holes' or seed indices for a logical image")
        if data.dtype.kind == "b":
            return ndi.binary_fill_holes(data, structure=structure)
        return _fill_grayscale(data, structure)
    if data.dtype.kind != "b":
        raise ValueError("Seeded flood fill requires a logical image")
    indices = _linear_locations(locations, data.shape)
    start = np.zeros(data.size, dtype=bool)
    start[indices] = True
    start = start.reshape(data.shape, order="F") & ~data
    return data | ndi.binary_propagation(start, structure=structure, mask=~data)


_PROPERTIES = {
    "Area", "BoundingBox", "Centroid", "Eccentricity", "EquivDiameter", "Extent", "Image",
    "MajorAxisLength", "MinorAxisLength", "Orientation", "PixelIdxList", "PixelList",
    "MaxIntensity", "MeanIntensity", "MinIntensity", "PixelValues", "WeightedCentroid",
}
_INTENSITY_PROPERTIES = {"MaxIntensity", "MeanIntensity", "MinIntensity", "PixelValues", "WeightedCentroid"}
_2D_PROPERTIES = {"Eccentricity", "EquivDiameter", "MajorAxisLength", "MinorAxisLength", "Orientation"}


def _region_groups(regions):
    if isinstance(regions, dict):
        if set(regions) != {"Connectivity", "ImageSize", "NumObjects", "PixelIdxList"}:
            raise ValueError("Supply a connected component structure from bwconncomp")
        dimensions = np.asarray(regions["ImageSize"])
        if dimensions.shape not in ((2,), (3,)):
            raise ValueError("ImageSize must contain two or three dimensions")
        shape = tuple(_integer(value, 0, "ImageSize") for value in dimensions)
        _connectivity(regions["Connectivity"], len(shape))
        lists = regions["PixelIdxList"]
        count = _integer(regions["NumObjects"], 0, "NumObjects")
        if not isinstance(lists, (tuple, list)) or len(lists) != count:
            raise ValueError("PixelIdxList must contain one index vector per component")
        groups = tuple(_linear_locations(np.asarray(indices).ravel(), shape) for indices in lists)
        if any(not indices.size for indices in groups):
            raise ValueError("Connected components must contain at least one pixel")
        return shape, groups

    labels = np.atleast_2d(np.asarray(regions))
    if (labels.ndim not in (2, 3) or labels.dtype.kind not in "biuf"
            or np.any(labels < 0) or not np.all(np.isfinite(labels))
            or labels.dtype.kind == "f" and np.any(labels != np.floor(labels))):
        raise ValueError("Supply a logical image or an image with nonnegative integer labels")
    if labels.dtype.kind == "b":
        _, groups = _components(labels, None)
        return labels.shape, groups
    return labels.shape, _grouped_pixels(labels)


def _measure_region(shape, indices, properties, intensity):
    count = len(indices)
    coords = np.array(np.unravel_index(indices, shape, order="F")).T
    axis_order = [1, 0, *range(2, len(shape))]
    points = coords[:, axis_order] + 1
    lower, upper = coords.min(axis=0), coords.max(axis=0)
    width = upper - lower + 1
    centroid = points.mean(axis=0)
    values = {
        "Area": float(count), "Centroid": centroid,
        "BoundingBox": np.r_[lower[axis_order] + 0.5, width[axis_order]],
        "Extent": float(count / np.prod(width)), "PixelList": points,
        "PixelIdxList": (indices + 1).reshape(-1, 1),
    }
    if "Image" in properties:
        cropped = np.zeros(tuple(width), dtype=bool)
        cropped[tuple((coords - lower).T)] = True
        values["Image"] = cropped
    if _2D_PROPERTIES.intersection(properties):
        centered = (points - centroid) * [1, -1]
        covariance = centered.T @ centered / count
        covariance.flat[::3] += 1 / 12  # Unit-square area of an individual pixel.
        variances, vectors = np.linalg.eigh(covariance)
        major = vectors[:, 1]
        angle = (np.degrees(np.arctan2(major[1], major[0])) + 90) % 180 - 90
        if angle == -90:
            angle = 90.0
        values.update(EquivDiameter=2 * np.sqrt(count / np.pi),
                      MajorAxisLength=4 * np.sqrt(variances[1]), MinorAxisLength=4 * np.sqrt(variances[0]),
                      Orientation=angle if variances[1] != variances[0] else 0.0,
                      Eccentricity=np.sqrt(max(0, 1 - variances[0] / variances[1])))
    if _INTENSITY_PROPERTIES.intersection(properties):
        weights = intensity[tuple(coords.T)]
        values.update(MinIntensity=weights.min(), MaxIntensity=weights.max(),
                      MeanIntensity=np.mean(weights), PixelValues=weights.reshape(-1, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            values["WeightedCentroid"] = weights.astype(np.float64) @ points / float(weights.sum(dtype=np.float64))
    return {prop: values[prop] for prop in properties}


def regionprops(regions, *properties, intensity=None):
    """Measure regions of a logical image, integer label image or bwconncomp result.

    Returns a tuple of dictionaries in label order, using occupied labels.
    Defaults to 'Area', 'Centroid', 'BoundingBox'. Also supports 'Image',
    'PixelList', 'PixelIdxList', 'Extent', and 2-D ellipse properties
    'EquivDiameter', 'MajorAxisLength', 'MinorAxisLength', 'Orientation'
    and 'Eccentricity'. With intensity=, supports 'PixelValues',
    'MinIntensity', 'MaxIntensity', 'MeanIntensity' and 'WeightedCentroid'.
    Coordinates are 1-based pixel centers in [x, y, ...] order.

    Example: regions = regionprops([[True, True], [False, False]], 'Area', 'Centroid')
    """
    if properties and not isinstance(properties[0], str) and np.ndim(properties[0]) >= 2:
        if intensity is not None:
            raise ValueError("Supply only one intensity image")
        intensity, properties = properties[0], properties[1:]
    if len(properties) == 1 and not isinstance(properties[0], str):
        properties = tuple(properties[0])
    if not properties or len(properties) == 1 and isinstance(properties[0], str) and properties[0].lower() == "basic":
        properties = ("Area", "Centroid", "BoundingBox")
    names = {name.casefold(): name for name in _PROPERTIES}
    if any(not isinstance(prop, str) or prop.casefold() not in names for prop in properties):
        raise ValueError("Supply supported region property names")
    properties = tuple(names[prop.casefold()] for prop in properties)
    shape, groups = _region_groups(regions)
    if len(shape) != 2 and _2D_PROPERTIES.intersection(properties):
        raise ValueError("Ellipse properties require a 2-D image")
    if intensity is not None:
        intensity = np.atleast_2d(_image_array(intensity, _GEOMETRY_TYPES))
        if intensity.shape != shape:
            raise ValueError("Intensity image must match region image size")
    elif _INTENSITY_PROPERTIES.intersection(properties):
        raise ValueError("Supply an intensity image for intensity properties")
    return tuple(_measure_region(shape, indices, properties, intensity) for indices in groups)


def _color_triplets(colors, allowed):
    data = _image_array(colors, allowed)
    if data.ndim not in (2, 3) or data.shape[-1] != 3:
        raise ValueError("Supply a K-by-3 colormap or M-by-N-by-3 image")
    data = _normalized_intensities(data)
    _require_unit_range(data, "Color values")
    return data


def rgb2hsv(image):
    """Convert an RGB image or colormap to hue, saturation and value in [0, 1].

    uint8 and uint16 RGB values use the full range of their type.
    Floating-point RGB values must be in [0, 1]. Single precision
    input keeps single precision and other supported types yield double.

    Example: rgb2hsv([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    """
    from matplotlib.colors import rgb_to_hsv

    data = _color_triplets(image, _RGB_TYPES)
    result = rgb_to_hsv(data) if data.size else data.copy()
    dtype = np.float32 if np.asarray(image).dtype == np.float32 else np.float64
    return result.astype(dtype, copy=False)


def hsv2rgb(image):
    """Convert an HSV image or colormap in [0, 1] to RGB values.

    A hue of 0 or 1 denotes red. Single precision input keeps single
    precision and double or logical input yields double.

    Example: hsv2rgb([[0, 1, 1], [1/3, 1, 1], [2/3, 1, 1]])
    """
    from matplotlib.colors import hsv_to_rgb

    data = _color_triplets(image, (np.float32, np.float64, np.bool_))
    result = hsv_to_rgb(data) if data.size else data.copy()
    dtype = np.float32 if np.asarray(image).dtype == np.float32 else np.float64
    return result.astype(dtype, copy=False)


def normxcorr2(template, image):
    """Compute full normalized 2-D cross-correlation for template matching.

    The nonconstant template must fit inside the finite real image.
    The result has size image size plus template size minus one on
    each axis. Pixels in the correlation with a zero-variance image
    window yield zero. Partial border windows use zero padding.

    Example: normxcorr2([[0, 1], [1, 0]], [[0, 0, 0], [0, 1, 0], [1, 0, 0]])
    """
    from scipy.ndimage import maximum_filter, minimum_filter
    from scipy.signal import correlate

    pattern, data = (np.atleast_2d(np.asarray(item)) for item in (template, image))
    if any(item.ndim != 2 or item.dtype.kind not in "biuf" or not item.size
           or not np.all(np.isfinite(item)) for item in (pattern, data)):
        raise ValueError("Template and image must be nonempty finite real matrices")
    if np.any(np.array(pattern.shape) > data.shape):
        raise ValueError("Template must fit inside the image")

    pattern = pattern.astype(np.float64)
    pattern_scale = np.max(np.abs(pattern))
    if not pattern_scale or np.all(pattern == pattern.flat[0]):
        raise ValueError("Template must be nonconstant")
    pattern /= pattern_scale
    pattern -= pattern.flat[0]
    pattern -= pattern.mean()
    pattern_norm = np.linalg.norm(pattern)
    if not pattern_norm:
        raise ValueError("Template must be nonconstant")

    data = data.astype(np.float64)
    data_scale = np.max(np.abs(data))
    if data_scale:
        data /= data_scale
    kernel = np.ones(pattern.shape)
    numerator = correlate(data, pattern / pattern_norm, mode="full")
    sums = correlate(data, kernel, mode="full")
    squares = correlate(data * data, kernel, mode="full")
    variance = squares - sums * (sums / pattern.size)
    tolerance = max(squares.max(), 1) * np.finfo(np.float64).eps * 10
    denominator = np.sqrt(np.maximum(variance, 0))
    reliable = variance > tolerance
    result = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=reliable)
    if data_scale and not np.all(reliable):
        # Re-evaluate low-contrast windows directly when accumulated squares
        # cannot distinguish them from constant windows.
        padding = tuple((length - 1, length - 1) for length in pattern.shape)
        padded = np.pad(data, padding)
        centers = tuple(slice(length // 2, length // 2 + count)
                        for length, count in zip(pattern.shape, result.shape))
        upper = maximum_filter(padded, size=pattern.shape)[centers]
        lower = minimum_filter(padded, size=pattern.shape)[centers]
        h, w = pattern.shape
        unit_pattern = pattern / pattern_norm
        for row, col in np.argwhere(~reliable & (upper > lower)):
            window = padded[row:row + h, col:col + w]
            values = (window - lower[row, col]) / (upper[row, col] - lower[row, col])
            values -= values.mean()
            result[row, col] = np.sum(values * unit_pattern) / np.linalg.norm(values)
    return np.clip(result, -1, 1)
