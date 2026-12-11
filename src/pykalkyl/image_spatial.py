"""Image spatial-reference queries, cropping windows, and volume resampling."""

from itertools import product
from math import ceil

import numpy as np

from .catalog import _integer
from .image import _image_array
from .image_geometry import _GEOMETRY_TYPES, _cast_resampled, _resample_axis
from .image_registration import (
    _axis_order, _coordinates, _map_points, _matrix, _output_reference, _reference_values,
    _spatial_reference, _transform, _transform_matrix, _vector,
)


def _translation(arguments, dimensions):
    matrix = np.eye(dimensions + 1)
    if len(arguments) == 1:
        value = arguments[0]
        if isinstance(value, dict) or np.shape(value) == matrix.shape:
            matrix = _matrix(value, dimensions)
            if not np.array_equal(matrix[:-1, :-1], np.eye(dimensions)):
                raise ValueError("Translation matrix must have an identity linear part")
        else:
            matrix[:-1, -1] = _vector(value, dimensions, "Translation")
    elif arguments:
        matrix[:-1, -1] = _vector(arguments, dimensions, "Translation")
    return _transform(matrix, "translation")


def transltform2d(*translation):
    """Create an xy translation dictionary from a vector, scalars or matrix.

    With no inputs, create the identity. Uses the premultiply convention.

    Example: t = transltform2d(2, -1)
    """
    return _translation(translation, 2)


def transltform3d(*translation):
    """Create an xyz translation dictionary from a vector, scalars or matrix.

    Example: t = transltform3d([2, -1, 3])
    """
    return _translation(translation, 3)


def outputLimits(transform, *limits):
    """Return transformed x, y and optional z bounds for a rectangle or cuboid.

    Accepts one [lower, upper] pair per axis. A projective input must
    map every point of the rectangle to a finite location.

    Example: xlim, ylim = outputLimits(transltform2d(2, -1), [0, 4], [1, 3])
    """
    matrix = _transform_matrix(transform)
    dimensions = len(matrix) - 1
    if len(limits) != dimensions:
        raise ValueError("Supply one limit pair per spatial axis")
    bounds = [_vector(value, 2, "Input limits") for value in limits]
    if any(low > high for low, high in bounds):
        raise ValueError("Input limits must be ordered")
    corners = np.array(list(product(*bounds)))
    denominators = corners @ matrix[-1, :-1] + matrix[-1, -1]
    if denominators.min() <= 0 <= denominators.max():
        raise ValueError("Projective transform maps the input to unbounded coordinates")
    transformed = _map_points(corners, matrix)
    return tuple(np.column_stack((transformed.min(axis=0), transformed.max(axis=0))))


def affineOutputView(size_or_reference, transform, *, bounds_style="CenterOutput"):
    """Create a 2-D or 3-D output reference for an affine image transform.

    'CenterOutput' keeps the input size and centers on the linear part
    of the transform. 'FollowOutput' encloses the complete warped extent.
    'SameAsInput' retains the input grid and limits.

    Example: r = affineOutputView([5, 8], transltform2d(2, 0), bounds_style='FollowOutput')
    """
    matrix = _transform_matrix(transform)
    dimensions = len(matrix) - 1
    if not np.array_equal(matrix[-1], np.eye(dimensions + 1)[-1]):
        raise ValueError("Supply an affine transformation")
    reference = (size_or_reference if isinstance(size_or_reference, dict)
                 else _spatial_reference(size_or_reference, (), dimensions))
    size, limits, spacing = _reference_values(reference, dimensions)
    if not isinstance(bounds_style, str):
        raise ValueError("Supply a bounds style")
    style = bounds_style.lower()
    if style == "followoutput":
        return _output_reference(limits, spacing, matrix)
    if style == "sameasinput":
        return _spatial_reference(size, tuple(limits), dimensions)
    if style != "centeroutput":
        raise ValueError("Bounds style must be CenterOutput, FollowOutput or SameAsInput")
    center = matrix[:-1, :-1] @ limits.mean(axis=1)
    half_extent = (limits[:, 1] - limits[:, 0]) / 2
    new_limits = np.column_stack((center - half_extent, center + half_extent))
    return _spatial_reference(size, tuple(new_limits), dimensions)


def _reference_coordinates(reference, coordinates):
    dimensions = len(coordinates)
    if dimensions not in (2, 3):
        raise ValueError("Supply separate x and y arrays, or x, y and z arrays")
    size, limits, spacing = _reference_values(reference, dimensions)
    arrays = tuple(_coordinates(axis, "Coordinates") for axis in coordinates)
    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Coordinate arrays must have identical shapes")
    return size, limits, spacing, arrays


def worldToIntrinsic(reference, *coordinates):
    """Convert equally shaped world-coordinate arrays to pixel coordinates.

    Coordinates outside the reference are extrapolated. Pixel centers
    use one-based x, y, and optional z coordinates.

    Example: x, y = worldToIntrinsic(imref2d([4, 4], [0, 8], [0, 4]), 1, 0.5)
    """
    _, limits, spacings, arrays = _reference_coordinates(reference, coordinates)
    return tuple((array - bounds[0]) / spacing + 0.5 for array, bounds, spacing in zip(arrays, limits, spacings))


def intrinsicToWorld(reference, *coordinates):
    """Convert intrinsic coordinates to world coordinates, extrapolating outside.

    Example: x, y = intrinsicToWorld(imref2d([4, 4], [0, 8], [0, 4]), 1, 1)
    """
    _, limits, spacings, arrays = _reference_coordinates(reference, coordinates)
    return tuple((array - 0.5) * spacing + bounds[0] for array, bounds, spacing in zip(arrays, limits, spacings))


def _within_limits(arrays, limits):
    return np.logical_and.reduce([(low <= array) & (array <= high) for array, (low, high) in zip(arrays, limits)])


def contains(reference, *coordinates, IgnoreCase=False):
    """Test for a literal substring or for world points inside an image reference.

    For text, supply one string or a list of literal patterns after the input
    text. Use IgnoreCase=True for case-insensitive matching. For a spatial
    reference supply two or three equally shaped coordinate arrays. Image
    outer edges are included.

    Example: contains(['sample_001', 'reference'], 'sample', IgnoreCase=True)
    """
    if len(coordinates) == 1:
        from .text_search_m25 import contains_text

        return contains_text(reference, coordinates[0], IgnoreCase=IgnoreCase)
    _, limits, _, arrays = _reference_coordinates(reference, coordinates)
    return _within_limits(arrays, limits)


def worldToSubscript(reference, *coordinates):
    """Return one-based (row, column[, plane]) subscripts for world points.

    Points outside the spatial reference yield NaN in every subscript.

    Example: row, col = worldToSubscript(imref2d([4, 4]), [2.3, 4.6], [3.1, 1])
    """
    size, limits, spacing, arrays = _reference_coordinates(reference, coordinates)
    order = _axis_order(len(coordinates))
    valid = _within_limits(arrays, limits)
    return tuple(np.where(valid, np.clip(np.floor((arrays[axis] - limits[axis, 0]) / spacing[axis] + 1),
                                         1, size[index]), np.nan)
                 for index, axis in enumerate(order))


def _crop_sizes(values, dimensions, label):
    size = _coordinates(values, label).squeeze()
    permitted = (2, 3) if dimensions == 2 else (3,)
    if size.ndim != 1 or len(size) not in permitted:
        raise ValueError(f"{label} must have one size per spatial axis")
    sizes = np.array([_integer(value, 1, label) for value in size], dtype=np.intp)
    return sizes[:dimensions]


def _center_window(input_size, target_size, dimensions):
    original = _crop_sizes(input_size, dimensions, "Input size")
    target = _crop_sizes(target_size, dimensions, "Target size")
    if np.any(target > original):
        raise ValueError("Target dimensions must not exceed input dimensions")
    order = list(_axis_order(dimensions))
    origin = (original - target) // 2 + 1
    return np.r_[origin[order], target[order] - 1]


def centerCropWindow2d(input_size, target_size):
    """Return a centered rectangle [x, y, width, height] usable by imcrop.

    Input and target size vectors start with [rows, columns]. Either
    vector can include a channel count. The crop uses inclusive endpoints.

    Example: imcrop([[1, 2, 3, 4]], centerCropWindow2d([1, 4], [1, 2]))
    """
    return _center_window(input_size, target_size, 2)


def centerCropWindow3d(input_size, target_size):
    """Return a centered cuboid [x, y, z, width, height, depth] for imcrop3.

    Size vectors are [rows, columns, planes]. Extents are inclusive.

    Example: win = centerCropWindow3d([8, 10, 12], [4, 6, 8])
    """
    return _center_window(input_size, target_size, 3)


def imcrop3(volume, cuboid):
    """Crop a dense volume using [x, y, z, width, height, depth].

    Endpoints are one-based and inclusive, rounded to the nearest voxel
    and clipped to the volume. Preserves all channels of a 4-D volume
    and returns a copy in the original class.

    Example: imcrop3([[[1, 2], [3, 4]]], [2, 1, 1, 0, 0, 1])
    """
    data = _image_array(volume, _GEOMETRY_TYPES)
    if data.ndim not in (3, 4):
        raise ValueError("Supply a 3-D volume with an optional fourth channel dimension")
    box = _vector(cuboid, 6, "Cuboid")
    if np.any(box[3:] < 0):
        raise ValueError("Cuboid sizes must be nonnegative")
    start = np.maximum(np.floor(box[:3] + 0.5) - 1, 0)
    stop = np.maximum(np.floor(box[:3] + box[3:] + 0.5), 0)
    order = _axis_order(3)
    slices = tuple(slice(min(data.shape[index], int(start[axis])), min(data.shape[index], int(stop[axis])))
                   for index, axis in enumerate(order))
    return data[slices].copy()


def _resize_volume_shape(shape, specification):
    size = np.asarray(specification, dtype=object).squeeze()
    if size.ndim == 0:
        scale = float(_coordinates(size.item(), "Scale"))
        if scale <= 0:
            raise ValueError("Scale must be positive")
        return tuple(ceil(length * scale) for length in shape), (scale,) * 3
    if size.shape != (3,):
        raise ValueError("Supply a scale or [rows, columns, planes]")
    missing = tuple(index for index, value in enumerate(size)
                    if value is None or isinstance(value, (float, np.floating)) and np.isnan(value))
    known = tuple(index for index in range(3) if index not in missing)
    if not known or missing and len(known) != 1:
        raise ValueError("Specify all dimensions or exactly one dimension to preserve aspect ratio")
    dimensions = [0] * 3
    for index in known:
        dimensions[index] = _integer(size[index], 1, "Output dimension")
    for index in missing:
        dimensions[index] = ceil(shape[index] * dimensions[known[0]] / shape[known[0]])
    return tuple(dimensions), tuple(n / old for n, old in zip(dimensions, shape))


def imresize3(volume, scale_or_size, method="cubic", *, antialiasing=None):
    """Resize a 3-D volume by a positive scale or a target shape.

    Choose nearest, linear or cubic interpolation with optional
    antialiasing. One specified dimension and two NaNs preserve aspect
    ratio. Interpolation is separable with symmetric border extension.

    Example: imresize3([[[1, 2], [3, 4]]], [2, 4, 4], 'nearest')
    """
    data = _image_array(volume, _GEOMETRY_TYPES)
    if data.ndim != 3 or not data.size:
        raise ValueError("Supply a nonempty three-dimensional volume")
    methods = {"nearest": "nearest", "box": "nearest", "linear": "bilinear", "triangle": "bilinear",
               "cubic": "bicubic"}
    if not isinstance(method, str) or method.lower() not in methods:
        raise ValueError("Use nearest, linear, cubic, box or triangle interpolation")
    name = methods[method.lower()]
    if antialiasing is None:
        antialiasing = method.lower() != "nearest"
    if not isinstance(antialiasing, (bool, np.bool_)):
        raise ValueError("Antialiasing must be boolean")
    dimensions, scales = _resize_volume_shape(data.shape, scale_or_size)
    result = data
    for axis in sorted(range(3), key=scales.__getitem__):
        result = _resample_axis(result, axis, dimensions[axis], scales[axis], name, antialiasing)
    if result.dtype == data.dtype:
        return result.copy() if result is data else result
    return _cast_resampled(result, data.dtype)
