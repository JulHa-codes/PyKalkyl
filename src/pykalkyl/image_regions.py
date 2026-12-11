"""Image masks, harmonic filling, restoration, and YIQ color conversion."""

from math import ceil, floor

import numpy as np

from .catalog import _integer
from .image import _CONVERSION_TYPES, _INTENSITY_TYPES, _normalized_intensities, _require_unit_range, im2double
from .image_analysis import _binary_image, _components, _measure_region, _region_groups
from .image_color import _triplets
from .image_geometry import _GEOMETRY_TYPES, _cast_resampled, _image_matrix, _real, imfilter
from .image_intensity import _background, _from_unit_range
from .image_registration import _coordinates
from .image_restoration import _finite_array, _intensity_image, _pad_shape, psf2otf


def poly2mask(x, y, rows, columns):
    """Rasterize a closed polygon into a binary image of the given size.

    Vertices are one-based image coordinates. Pixel centers on interval
    starts are excluded. Centers on interval ends are included.

    Example: poly2mask([1.5, 3.5, 3.5, 1.5], [1.5, 1.5, 3.5, 3.5], 4, 4)
    """
    shape = (_integer(rows, 0, "Rows"), _integer(columns, 0, "Columns"))
    xs, ys = (_coordinates(coordinates, "Polygon vertices").squeeze() for coordinates in (x, y))
    if xs.ndim != 1 or xs.shape != ys.shape or len(xs) < 3:
        raise ValueError("Supply matching vectors with at least three polygon vertices")
    x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
    lower, upper = np.minimum(ys, y2), np.maximum(ys, y2)
    mask = np.zeros(shape, dtype=bool)
    for row in range(max(1, floor(ys.min()) + 1), min(shape[0], floor(ys.max())) + 1):
        crosses = (lower < row) & (row <= upper)
        boundaries = np.sort(xs[crosses] + (x2[crosses] - xs[crosses]) *
                             ((row - ys[crosses]) / (y2[crosses] - ys[crosses])))
        for left, right in boundaries.reshape(-1, 2):
            start, stop = max(0, floor(left)), min(shape[1], floor(right))
            if start < stop:
                mask[row - 1, start:stop] = True
    return mask


def regionfill(image, mask_or_x, y=None):
    """Fill a grayscale mask by harmonic interpolation from its boundary.

    Pass a binary mask or separate x and y polygon vertices. Uses the
    four-neighbor discrete Laplacian and preserves the original class.

    Example: regionfill([[1, 0, 3]], [[0, 1, 0]])
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve

    data = _image_matrix(image, allowed=_INTENSITY_TYPES)
    chosen = (_binary_image(mask_or_x, volume=False) if y is None
              else poly2mask(mask_or_x, y, *data.shape))
    if data.shape != chosen.shape or not np.isfinite(data[~chosen]).all():
        raise ValueError("Mask must match the image and the unmasked pixels must be finite")
    if not chosen.any():
        return data.copy()
    if chosen.all():
        raise ValueError("A fully masked image has no boundary samples")
    rows, columns = np.nonzero(chosen)
    identifiers = np.full(data.shape, -1, dtype=np.intp)
    indices = np.arange(len(rows))
    identifiers[rows, columns] = indices
    degree = np.zeros(len(rows))
    rhs = np.zeros(len(rows))
    sources, targets = [], []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r, c = rows + dr, columns + dc
        valid = (r >= 0) & (r < data.shape[0]) & (c >= 0) & (c < data.shape[1])
        degree += valid
        adjacent = identifiers[r[valid], c[valid]]
        internal = adjacent >= 0
        sources.append(indices[valid][internal])
        targets.append(adjacent[internal])
        rhs[indices[valid][~internal]] += data[r[valid][~internal], c[valid][~internal]]
    start, end = np.concatenate(sources), np.concatenate(targets)
    system = csr_matrix((np.r_[-np.ones(len(start)), degree], (np.r_[start, indices], np.r_[end, indices])),
                        shape=(len(rows), len(rows)))
    result = data.copy()
    result[chosen] = _cast_resampled(spsolve(system, rhs), data.dtype)
    return result


def roifilt2(kernel_or_image, image_or_mask, mask_or_function, *arguments):
    """Replace masked pixels of a grayscale image with filtered values.

    Pass (kernel, image, mask) for correlation, or (image, mask,
    callback, *args) to supply a Python filter returning the image shape.

    Example: roifilt2([[2]], [[1, 2, 3]], [[0, 1, 0]])
    """
    kernel = None if callable(mask_or_function) else kernel_or_image
    image = _image_matrix(kernel_or_image if kernel is None else image_or_mask)
    mask = _binary_image(image_or_mask if kernel is None else mask_or_function, volume=False)
    if image.shape != mask.shape:
        raise ValueError("Mask size must match image size")
    if kernel is None:
        if not callable(mask_or_function):
            raise ValueError("Supply a filter kernel or a callable")
        filtered = _image_matrix(mask_or_function(image.copy(), *arguments))
    else:
        if arguments:
            raise ValueError("Extra arguments require a Python callback")
        filtered = imfilter(image, kernel)
    if filtered.shape != image.shape:
        raise ValueError("Filter output must match the image size")
    result = image.copy()
    result[mask] = _cast_resampled(filtered[mask].astype(float), image.dtype)
    return result


def _hull_mask(points, output):
    from scipy.spatial import ConvexHull

    offsets = np.array([[-0.5, 0], [0.5, 0], [0, -0.5], [0, 0.5]])
    support = (points[:, None, :] + offsets).reshape(-1, 2)
    hull = ConvexHull(support)
    lower, upper = points.min(axis=0), points.max(axis=0) + 1
    row, col = np.ogrid[lower[0]:upper[0], lower[1]:upper[1]]
    patch = np.ones((len(row), col.size), dtype=bool)
    for a, b, c in hull.equations:
        patch &= (a * row + b * col + c) <= 1e-12
    output[lower[0]:upper[0], lower[1]:upper[1]] |= patch


def bwconvhull(image, method="union", conn=None):
    """Rasterize the convex hull of all foreground or each binary component.

    'union' processes all foreground jointly. 'objects' processes each
    connected object with optional 4/8 or custom connectivity.

    Example: bwconvhull([[1, 0, 1], [0, 0, 0], [1, 0, 1]])
    """
    mask = _binary_image(image, volume=False)
    if not isinstance(method, str) or method.lower() not in ("union", "objects"):
        raise ValueError("Method must be 'union' or 'objects'")
    if method.lower() == "union":
        if conn is not None:
            raise ValueError("Connectivity is only used in 'objects' mode")
        groups = (np.flatnonzero(mask.ravel(order="F")),)
    else:
        _, groups = _components(mask, conn)
    output = np.zeros(mask.shape, dtype=bool)
    for group in groups:
        if group.size:
            _hull_mask(np.column_stack(np.unravel_index(group, mask.shape, order="F")), output)
    return output


_SHAPE_PROPERTIES = {"Volume": "Area", "Centroid": "Centroid", "BoundingBox": "BoundingBox", "Image": "Image",
                     "VoxelIdxList": "PixelIdxList", "VoxelList": "PixelList", "Extent": "Extent"}
_VALUE_PROPERTIES = {"MaxIntensity": "MaxIntensity", "MeanIntensity": "MeanIntensity", "MinIntensity": "MinIntensity",
                     "VoxelValues": "PixelValues", "WeightedCentroid": "WeightedCentroid"}


def regionprops3(regions, *properties, intensity=None):
    """Measure basic geometry and intensity properties of volumetric regions.

    Accepts logical volumes, numeric labels or bwconncomp dictionaries.
    Returns one dictionary per region. Defaults to Volume, Centroid,
    and BoundingBox. Also supports Extent, Image, VoxelIdxList,
    VoxelList, PrincipalAxisLength, and scalar intensity properties.

    Example: regionprops3([[[True, True], [False, True]]], 'Volume', 'Centroid')
    """
    if properties and not isinstance(properties[0], str) and np.ndim(properties[0]) == 3:
        if intensity is not None:
            raise ValueError("Only one intensity volume can be supplied")
        intensity, properties = properties[0], properties[1:]
    if len(properties) == 1 and not isinstance(properties[0], str):
        properties = tuple(properties[0])
    if not properties or len(properties) == 1 and isinstance(properties[0], str) and properties[0].lower() == "basic":
        properties = ("Volume", "Centroid", "BoundingBox")
    aliases = _SHAPE_PROPERTIES | _VALUE_PROPERTIES | {"PrincipalAxisLength": None}
    names = {name.casefold(): name for name in aliases}
    if len(properties) == 1 and isinstance(properties[0], str) and properties[0].lower() == "all":
        properties = (*_SHAPE_PROPERTIES, "PrincipalAxisLength", *(_VALUE_PROPERTIES if intensity is not None else ()))
    if any(not isinstance(prop, str) or prop.casefold() not in names for prop in properties):
        raise ValueError("Supply supported scalar, voxel, or intensity properties")
    requested = tuple(names[prop.casefold()] for prop in properties)
    logical = False
    if not isinstance(regions, dict):
        regions = np.asarray(regions)
        logical = regions.dtype.kind == "b"
        if not logical:
            if regions.dtype.kind not in "iuf" or not np.isfinite(regions).all():
                raise ValueError("Volume labels must be finite real numbers")
            regions = np.floor(np.maximum(regions, 0))
    shape, groups = _region_groups(regions)
    if len(shape) != 3:
        raise ValueError("Supply three-dimensional regions")
    if intensity is not None:
        intensity = np.asarray(intensity)
        if intensity.shape != shape or intensity.dtype.kind not in "biuf" or not np.isfinite(intensity).all():
            raise ValueError("Intensity volume must match the size of the regions")
    elif _VALUE_PROPERTIES.keys() & set(requested):
        raise ValueError("Intensity measurements require an intensity volume")
    if logical:
        def extremum(group):
            row, col, plane = np.unravel_index(group, shape, order="F")
            first = np.lexsort((plane, row, col))[0]
            return col[first], row[first], plane[first]

        groups = sorted(groups, key=extremum)
    base = tuple(aliases[prop] for prop in requested if aliases[prop] is not None)
    result = []
    for group in groups:
        measured = _measure_region(shape, group, base, intensity)
        if "PrincipalAxisLength" in requested:
            coordinates = np.column_stack(np.unravel_index(group, shape, order="F")).astype(float)
            center = coordinates - coordinates.mean(axis=0)
            covariance = center.T @ center / len(center) + np.eye(3) / 12
            measured[None] = np.sqrt(20 * np.linalg.eigvalsh(covariance)[::-1])
        result.append({prop: measured[aliases[prop]] for prop in requested})
    return tuple(result)


def imoverlay(image, mask, color="yellow"):
    """Burn a binary mask into a grayscale or RGB image as uint8 RGB.

    Color accepts names, short names, hex strings, or a unit RGB triplet.

    Example: imoverlay([[0, 0.5]], [[1, 0]], '#f00')
    """
    data = _image_matrix(image, planes=True, allowed=_CONVERSION_TYPES)
    overlay = _binary_image(mask, volume=False)
    if data.shape[:2] != overlay.shape or data.ndim == 3 and data.shape[-1] != 3:
        raise ValueError("Mask shape must match a grayscale or RGB image")
    values = im2double(data)
    if not np.isfinite(values).all():
        raise ValueError("Image values must be finite")
    if values.ndim == 2:
        values = np.repeat(values[..., None], 3, axis=2)
    else:
        values = values.copy()
    values[overlay] = _background(color)
    return _from_unit_range(np.clip(values, 0, 1), np.dtype(np.uint8))


def deconvlucy(image, psf, iterations=10, *, weight=None):
    """Restore an image by multiplicative Richardson-Lucy iterations.

    Uses circular convolution and a nonnegative PSF normalized to unit
    mass. An optional nonnegative image-sized weighting mask controls
    which observed pixels contribute. Input class is preserved.

    Example: deconvlucy([[0.25, 0.75]], [[1]], 4)
    """
    from scipy.fft import fftn, ifftn

    data = _intensity_image(image)
    observed = _normalized_intensities(data)
    kernel = _finite_array(psf, "PSF")
    if np.any(kernel < 0) or kernel.sum() <= 0 or np.any(observed < 0):
        raise ValueError("Supply a nonnegative image and a nonnegative PSF with positive mass")
    if weight is None:
        weights = np.ones(data.shape)
    else:
        weights = np.atleast_2d(_coordinates(weight, "Pixel weights"))
        if weights.shape != data.shape or np.any(weights < 0):
            raise ValueError("Pixel weights must be nonnegative and match the image shape")
    transfer = psf2otf(kernel / kernel.sum(), data.shape)
    adjoint = np.conj(transfer)

    def convolve(values, response):
        return ifftn(fftn(values) * response).real

    normalization = convolve(weights, adjoint)
    positive = normalization > np.finfo(float).eps * np.max(normalization)
    floor_value = max(np.finfo(float).tiny, np.finfo(float).eps * observed.max())
    estimate = np.maximum(observed, floor_value)
    weighted = weights * observed
    for _ in range(_integer(iterations, 1, "Iterations")):
        predicted = np.maximum(convolve(estimate, transfer), floor_value)
        correction = np.maximum(convolve(weighted / predicted, adjoint), 0)
        estimate *= np.divide(correction, normalization, out=np.ones_like(estimate), where=positive)
    if data.dtype.kind in "iu":
        return _from_unit_range(np.clip(estimate, 0, 1), data.dtype)
    return estimate.astype(data.dtype, copy=False)


def _laplacian_frequency(shape, active):
    response = np.zeros(shape)
    for axis, length in enumerate(shape):
        if active[axis] > 1:
            response += (-4 * np.sin(np.pi * np.arange(length) / length) ** 2).reshape(
                tuple(length if index == axis else 1 for index in range(len(shape))))
    return response


def deconvreg(image, psf, noise_power=0, lagrange_range=(1e-9, 1e9), operator=None, *, return_lagrange=False):
    """Restore a circularly blurred image with a regularized inverse filter.

    Supply total noise power and a positive Lagrange search interval, or
    one fixed multiplier. The default penalty is a circular Laplacian
    along the non-singleton PSF dimensions. Returns the original class.

    Example: deconvreg([[0.25, 0.75]], [[1]], return_lagrange=True)
    """
    from scipy.fft import fftn, ifftn
    from scipy.optimize import brentq

    data = _intensity_image(image)
    kernel, _ = _pad_shape(_finite_array(psf, "PSF"), data.shape)
    transfer = psf2otf(kernel, data.shape)
    if operator is None:
        penalty = _laplacian_frequency(data.shape, kernel.shape)
    else:
        reg, _ = _pad_shape(_finite_array(operator, "Regularization operator"), data.shape)
        if any(length > 1 and kernel.shape[axis] == 1 for axis, length in enumerate(reg.shape)):
            raise ValueError("Regularization dimensions must correspond to the PSF dimensions")
        penalty = psf2otf(reg, data.shape)
    spectral = fftn(_normalized_intensities(data))
    power, damping = np.abs(transfer) ** 2, np.abs(penalty) ** 2

    def regularization(multiplier):
        denominator = power + multiplier * damping
        return np.divide(power, denominator, out=np.zeros_like(power), where=denominator > 0)

    bound = np.asarray(lagrange_range)
    if bound.ndim == 0:
        chosen = _real(bound, "Lagrange multiplier")
        if chosen < 0:
            raise ValueError("Lagrange multiplier must be nonnegative")
    else:
        values = _coordinates(bound, "Lagrange search range").squeeze()
        noise = _real(noise_power, "Noise power")
        if values.shape != (2,) or not 0 < values[0] < values[1] or noise < 0:
            raise ValueError("Supply positive ordered Lagrange limits and nonnegative noise power")

        def difference(log_multiplier):
            remaining = spectral * (1 - regularization(np.exp(log_multiplier)))
            return np.sum(np.abs(remaining) ** 2) / data.size - noise

        low, high = np.log(values)
        if difference(low) >= 0:
            chosen = float(values[0])
        elif difference(high) <= 0:
            chosen = float(values[1])
        else:
            chosen = float(np.exp(brentq(difference, low, high)))
    denominator = power + chosen * damping
    numerator = np.conj(transfer) * spectral
    restored = ifftn(np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)).real
    result = (_from_unit_range(np.clip(restored, 0, 1), data.dtype) if data.dtype.kind in "iu"
              else restored.astype(data.dtype, copy=False))
    return (result, chosen) if return_lagrange else result


_RGB_TO_NTSC = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
_NTSC_TO_RGB = np.array([[1, 0.956, 0.621], [1, -0.272, -0.647], [1, -1.106, 1.703]])


def rgb2ntsc(image):
    """Convert RGB image data or triplet rows to NTSC YIQ values.

    Integer RGB inputs are normalized across their class range.
    Single-precision input preserves single precision.

    Example: rgb2ntsc([[1.0, 0.0, 0.0]])
    """
    data = _triplets(image, _CONVERSION_TYPES[:-1])
    values = _normalized_intensities(data)
    _require_unit_range(values, "RGB image")
    return (values @ _RGB_TO_NTSC.T).astype(np.float32 if data.dtype == np.float32 else np.float64)


def ntsc2rgb(image):
    """Convert NTSC YIQ image data or triplet rows to clipped unit RGB.

    Example: ntsc2rgb([[0.299, 0.596, 0.211]])
    """
    data = _triplets(image, _CONVERSION_TYPES[:-1])
    values = _normalized_intensities(data)
    return np.clip(values @ _NTSC_TO_RGB.T, 0, 1).astype(np.float32 if data.dtype == np.float32 else np.float64)
