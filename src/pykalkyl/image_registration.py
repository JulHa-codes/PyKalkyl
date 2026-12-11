"""Spatial referencing, geometric transformations, and registration."""

from itertools import product
from math import ceil

import numpy as np

from .catalog import _integer
from .image import _image_array
from .image_geometry import _GEOMETRY_TYPES, _cast_resampled, _image_matrix, _real


def _coordinates(value, label):
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError(f"{label} must contain finite real coordinates")
    return data.astype(np.float64, copy=False)


def _vector(value, length, label):
    vector = _coordinates(value, label).squeeze()
    if vector.shape != (length,):
        raise ValueError(f"{label} must contain {length} values")
    return vector


def _axis_order(dimensions):
    return (1, 0) if dimensions == 2 else (1, 0, 2)


def _spatial_reference(image_size, parameters, dimensions):
    size = tuple(_integer(value, 1, "Image dimension")
                 for value in _vector(image_size, dimensions, "ImageSize"))
    spatial_size = np.array(size)[list(_axis_order(dimensions))]
    if not parameters:
        parameters = (1,) * dimensions
    if len(parameters) != dimensions:
        raise ValueError("Specify one pixel extent or one limit pair for each spatial axis")
    intrinsic = np.column_stack((np.full(dimensions, 0.5), spatial_size + 0.5))
    if all(np.ndim(value) == 0 for value in parameters):
        pixel = np.array([_real(value, "Pixel extent") for value in parameters])
        if np.any(pixel <= 0):
            raise ValueError("Pixel extents must be positive")
        world = intrinsic * pixel[:, None]
    else:
        world = np.stack([_vector(value, 2, "World limits") for value in parameters])
        pixel = np.diff(world, axis=1).ravel() / spatial_size
        if np.any(pixel <= 0):
            raise ValueError("World limits must be strictly increasing")
    reference = {"ImageSize": size}
    for index, axis in enumerate("XYZ"[:dimensions]):
        reference[f"{axis}WorldLimits"] = world[index]
        reference[f"{axis}IntrinsicLimits"] = intrinsic[index]
        reference[f"PixelExtentInWorld{axis}"] = pixel[index]
        reference[f"ImageExtentInWorld{axis}"] = pixel[index] * spatial_size[index]
    return reference


def imref2d(image_size, *parameters):
    """Reference [rows, columns] to world coordinates in a dictionary.

    Supply x and y pixel extents or x and y world limit pairs. By default,
    world and intrinsic coordinates coincide with 1-based pixel centers.

    Example: r = imref2d([3, 4], [0, 8], [0, 3])
    """
    return _spatial_reference(image_size, parameters, 2)


def imref3d(image_size, *parameters):
    """Reference [rows, columns, planes] to world coordinates in a dictionary.

    Supply optional extents or limit pairs for the x, y, and z axes.

    Example: r = imref3d([3, 4, 5], 1, 1, 2)
    """
    return _spatial_reference(image_size, parameters, 3)


def _reference_values(reference, dimensions):
    keys = [f"{axis}WorldLimits" for axis in "XYZ"[:dimensions]]
    if not isinstance(reference, dict) or not all(key in reference for key in ["ImageSize", *keys]):
        raise ValueError("Supply a spatial reference from imref2d or imref3d")
    result = _spatial_reference(reference["ImageSize"], tuple(reference[key] for key in keys), dimensions)
    limits = np.stack([result[key] for key in keys])
    return result["ImageSize"], limits, np.array([result[f"PixelExtentInWorld{axis}"]
                                                   for axis in "XYZ"[:dimensions]])


def _matrix(value, dimensions, *, projective=False):
    if isinstance(value, dict):
        if "A" not in value or value["A"] is None:
            raise ValueError("Transformation dictionary must contain matrix A")
        value = value["A"]
    size = dimensions + 1
    matrix = np.eye(size) if value is None else _coordinates(value, "Transformation matrix")
    if matrix.shape != (size, size) or np.linalg.slogdet(matrix)[0] == 0:
        raise ValueError(f"Transformation matrix must be nonsingular and {size} by {size}")
    if not projective and not np.array_equal(matrix[-1], np.eye(size)[-1]):
        raise ValueError("Affine transformation must have homogeneous last row [0, ..., 0, 1]")
    return matrix.copy()


def _transform(matrix, kind):
    dimensions = len(matrix) - 1
    result = {"A": matrix, "Dimensionality": dimensions, "Type": kind}
    if kind in ("rigid", "similarity", "translation"):
        linear = matrix[:-1, :-1]
        scale = float(np.linalg.norm(linear[:, 0]))
        result["Translation"] = matrix[:-1, -1].copy()
        result["R"] = linear / scale
        if dimensions == 2:
            result["RotationAngle"] = np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))
        if kind == "similarity":
            result["Scale"] = scale
    return result


def affinetform2d(matrix=None):
    """Create a 2-D affine transform from a 3 by 3 premultiplying matrix.

    The default is the identity. A compatible transform dictionary can be
    supplied in place of the matrix. The result exposes A and Dimensionality.

    Example: t = affinetform2d([[2, 0, 3], [0, 1, 0], [0, 0, 1]])
    """
    return _transform(_matrix(matrix, 2), "affine")


def affinetform3d(matrix=None):
    """Create a 3-D affine transform from a 4 by 4 premultiplying matrix.

    Example: t = affinetform3d(eye(4))
    """
    return _transform(_matrix(matrix, 3), "affine")


def projtform2d(matrix=None):
    """Create a 2-D projective transform from a nonsingular 3 by 3 matrix.

    Example: t = projtform2d([[1, 0, 0], [0, 1, 0], [0.01, 0, 1]])
    """
    return _transform(_matrix(matrix, 2, projective=True), "projective")


def _rotation_matrix(rotation, dimensions):
    value = _coordinates(rotation, "Rotation")
    if value.shape == (dimensions, dimensions):
        return value
    if dimensions == 3:
        from scipy.spatial.transform import Rotation

        return Rotation.from_euler("xyz", _vector(value, 3, "Euler angles"), degrees=True).as_matrix()
    angle = np.deg2rad(_real(value, "Rotation angle"))
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine], [sine, cosine]])


def _rigid_similarity(scale_or_matrix, rotation, translation, dimensions, kind):
    if translation is None:
        if rotation is not None:
            raise ValueError("Specify translation along with the rotation")
        matrix = _matrix(scale_or_matrix, dimensions)
    else:
        scale = _real(scale_or_matrix, "Scale")
        if scale <= 0:
            raise ValueError("Scale must be positive")
        matrix = np.eye(dimensions + 1)
        matrix[:-1, :-1] = scale * _rotation_matrix(rotation, dimensions)
        matrix[:-1, -1] = _vector(translation, dimensions, "Translation")
    linear = matrix[:-1, :-1]
    scale = np.linalg.norm(linear[:, 0]) if kind == "similarity" else 1.0
    normalized = linear / scale
    if np.linalg.det(normalized) <= 0 or not np.allclose(normalized.T @ normalized, np.eye(dimensions), atol=1e-7):
        raise ValueError("Linear part must be a proper rotation with the requested scale")
    return _transform(matrix, kind)


def rigidtform2d(rotation=None, translation=None):
    """Create a proper 2-D rotation and translation transform.

    Pass a homogeneous matrix, a translation vector alone, or an angle
    in degrees or 2 by 2 rotation matrix followed by a translation.

    Example: t = rigidtform2d(30, [3, -1])
    """
    if translation is not None:
        return _rigid_similarity(1, rotation, translation, 2, "rigid")
    if rotation is not None and not isinstance(rotation, dict) and np.shape(rotation) != (3, 3):
        return _rigid_similarity(1, 0, rotation, 2, "rigid")
    return _rigid_similarity(rotation, None, None, 2, "rigid")


def rigidtform3d(rotation=None, translation=None):
    """Create a proper 3-D rotation and translation transform.

    Pass a homogeneous matrix or a 3 by 3 rotation matrix or XYZ Euler
    angles in degrees followed by a translation vector.

    Example: t = rigidtform3d([0, 0, 90], [3, 1, 0])
    """
    if translation is not None:
        return _rigid_similarity(1, rotation, translation, 3, "rigid")
    return _rigid_similarity(rotation, None, None, 3, "rigid")


def simtform2d(scale=None, rotation=None, translation=None):
    """Create a 2-D similarity transform with positive isotropic scale.

    Pass a homogeneous matrix or a scale, rotation, and translation.
    Rotation accepts an angle in degrees or a 2 by 2 matrix.

    Example: t = simtform2d(2, 30, [1, 2])
    """
    return _rigid_similarity(scale, rotation, translation, 2, "similarity")


def simtform3d(scale=None, rotation=None, translation=None):
    """Create a 3-D similarity transform with positive isotropic scale.

    Pass a homogeneous matrix or a scale, rotation matrix or XYZ Euler
    angles in degrees, and translation.

    Example: t = simtform3d(2, [0, 0, 90], [0, 0, 1])
    """
    return _rigid_similarity(scale, rotation, translation, 3, "similarity")


def _transform_matrix(transform):
    if not isinstance(transform, dict) or transform.get("Dimensionality") not in (2, 3) or "A" not in transform:
        raise ValueError("Supply a 2-D or 3-D geometric transformation dictionary")
    dimensions = _integer(transform["Dimensionality"], 2, "Dimensionality")
    return _matrix(transform, dimensions, projective=dimensions == 2)


def invert(transform):
    """Invert a PyKalkyl geometric transformation, retaining its type.

    Example: t = invert(rigidtform2d(90, [0, 0]))
    """
    original = _transform_matrix(transform)
    result = np.linalg.inv(original)
    if np.array_equal(original[-1], np.eye(len(original))[-1]):
        result[-1] = original[-1]
    return _transform(result, transform.get("Type", "affine"))


def _map_points(points, matrix):
    numerators = points @ matrix[:-1, :-1].T + matrix[:-1, -1]
    denominator = points @ matrix[-1, :-1] + matrix[-1, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return numerators / denominator[..., None]


def _apply_transform(matrix, points, coordinates):
    dimensions = len(matrix) - 1
    data = _coordinates(points, "Points")
    if not coordinates:
        if data.ndim not in (1, 2) or data.shape[-1] != dimensions:
            raise ValueError(f"Points must have {dimensions} coordinate columns")
        return _map_points(data, matrix)
    axes = [data, *(_coordinates(axis, "Points") for axis in coordinates)]
    if len(axes) != dimensions or any(axis.shape != data.shape for axis in axes):
        raise ValueError("One equally shaped coordinate array is required per axis")
    return tuple(np.moveaxis(_map_points(np.stack(axes, axis=-1), matrix), -1, 0))


def transformPointsForward(transform, points, *coordinates):
    """Map [x, y, ...] point rows or separate coordinate arrays forward.

    Example: transformPointsForward(rigidtform2d([3, 4]), [[1, 2], [0, 0]])
    """
    return _apply_transform(_transform_matrix(transform), points, coordinates)


def transformPointsInverse(transform, points, *coordinates):
    """Map [x, y, ...] point rows or separate coordinate arrays in reverse.

    Example: transformPointsInverse(rigidtform2d([3, 4]), 4, 6)
    """
    return _apply_transform(np.linalg.inv(_transform_matrix(transform)), points, coordinates)


def _point_pairs(moving, fixed, minimum):
    source, target = (_coordinates(value, "Control points") for value in (moving, fixed))
    if source.ndim != 2 or source.shape[1] != 2 or source.shape != target.shape or len(source) < minimum:
        raise ValueError(f"Supply two matching N by 2 point matrices with at least {minimum} pairs")
    return source, target


def _normalize_points(points):
    center = points.mean(axis=0)
    shifted = points - center
    extent = np.linalg.norm(shifted, axis=1).mean()
    if extent == 0:
        raise ValueError("Control points must be distinct")
    scale = np.sqrt(2) / extent
    matrix = np.eye(3)
    matrix[:2, :2] *= scale
    matrix[:2, 2] = -scale * center
    return shifted * scale, matrix


def fitgeotform2d(moving_points, fixed_points, transform_type):
    """Fit a 2-D similarity, reflective similarity, affine, or projective map.

    Corresponding point rows are [x, y]. Fits use all supplied point pairs
    and reject geometrically degenerate designs.

    Example: fitgeotform2d([[0, 0], [1, 0]], [[2, 3], [2, 5]], 'similarity')
    """
    if not isinstance(transform_type, str):
        raise ValueError("Supply a supported transform type")
    kind = transform_type.lower()
    minimum = {"similarity": 2, "reflectivesimilarity": 3, "affine": 3, "projective": 4}
    if kind not in minimum:
        raise ValueError(f"Transform type must be one of {tuple(minimum)}")
    source, target = _point_pairs(moving_points, fixed_points, minimum[kind])
    matrix = np.eye(3)
    if kind in ("similarity", "reflectivesimilarity"):
        src, dst = source - source.mean(axis=0), target - target.mean(axis=0)
        energy = np.sum(src**2)
        if energy == 0 or kind == "reflectivesimilarity" and np.linalg.matrix_rank(src) < 2:
            raise ValueError("Point pairs do not determine a similarity transform")
        u, s, vh = np.linalg.svd(dst.T @ src)
        orientation = np.linalg.det(u @ vh) if kind == "similarity" else 1.0
        linear = (s[0] + orientation * s[1]) / energy * (u * [1, orientation]) @ vh
        matrix[:2, :2] = linear
        matrix[:2, 2] = target.mean(axis=0) - linear @ source.mean(axis=0)
        if kind == "similarity" or np.linalg.det(linear) > 0:
            return simtform2d(matrix)
        return affinetform2d(matrix)
    if kind == "affine":
        design = np.column_stack((source, np.ones(len(source))))
        coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if rank < 3:
            raise ValueError("Point pairs do not determine an affine transform")
        matrix[:2] = coefficients.T
        return affinetform2d(matrix)
    src, source_normalization = _normalize_points(source)
    dst, target_normalization = _normalize_points(target)
    design = np.column_stack((src, np.ones(len(src))))
    zero = np.zeros_like(design)
    system = np.vstack((np.hstack((design, zero, -dst[:, :1] * design)),
                        np.hstack((zero, design, -dst[:, 1:] * design))))
    if np.linalg.matrix_rank(system) < 8:
        raise ValueError("Point pairs do not determine a projective transform")
    _, _, vectors = np.linalg.svd(system, full_matrices=system.shape[0] < 9)
    matrix = np.linalg.solve(target_normalization, vectors[-1].reshape(3, 3) @ source_normalization)
    return projtform2d(matrix / matrix[2, 2] if matrix[2, 2] else matrix)


def _output_reference(limits, spacing, matrix):
    corners = np.asarray(list(product(*limits)))
    denominators = corners @ matrix[-1, :-1] + matrix[-1, -1]
    if denominators.min() <= 0 <= denominators.max():
        raise ValueError("Output bounds are unbounded. Supply output_view")
    mapped = _map_points(corners, matrix)
    left, right = mapped.min(axis=0), mapped.max(axis=0)
    extent = (right - left) / spacing
    dimensions = len(spacing)
    counts = np.array([max(1, ceil(float(value) - 1e-12 * max(1, value))) for value in extent])
    half_width = counts * spacing / 2
    center = (left + right) / 2
    return _spatial_reference(counts[list(_axis_order(dimensions))],
                              tuple(np.column_stack((center - half_width, center + half_width))), dimensions)


def imwarp(image, transform_or_reference, transform=None, interpolation=None, *,
           output_view=None, fill_values=0, smooth_edges=False, return_reference=False):
    """Resample a 2-D image or 3-D volume with a premultiplying transform.

    Supply a transform, or an input spatial reference followed by a
    transform. Interpolation accepts 'nearest' or 'linear' (default).
    output_view selects an imref2d or imref3d grid. Enable smooth_edges
    to include fill values when interpolating near the source border.
    Without it the output encloses the transformed input at input pixel
    spacing. Request return_reference=True for (image, output reference).

    Example: imwarp([[1, 2, 3]], rigidtform2d([1, 0]), output_view=imref2d([1, 3]))
    """
    from scipy.ndimage import map_coordinates

    if isinstance(transform, str) and interpolation is None:
        interpolation, transform = transform, None
    matrix = _transform_matrix(transform_or_reference if transform is None else transform)
    dimensions = len(matrix) - 1
    data = (_image_matrix(image, planes=True, allowed=_GEOMETRY_TYPES) if dimensions == 2
            else _image_array(image, _GEOMETRY_TYPES))
    if not data.size or dimensions == 3 and data.ndim != 3:
        raise ValueError("Supply a nonempty image or volume matching the transformation")
    if interpolation is None:
        interpolation = "linear"
    if not isinstance(interpolation, str) or interpolation.lower() not in ("nearest", "linear", "bilinear"):
        raise ValueError("Interpolation must be 'nearest' or 'linear'")
    nearest = interpolation.lower() == "nearest"
    if not isinstance(smooth_edges, (bool, np.bool_)):
        raise ValueError("smooth_edges must be boolean")
    fill = float(fill_values) if isinstance(fill_values, (bool, np.bool_)) else _real(fill_values, "FillValues")
    reference = transform_or_reference if transform is not None else _spatial_reference(data.shape[:dimensions], (), dimensions)
    size, limits, spacing = _reference_values(reference, dimensions)
    if size != data.shape[:dimensions]:
        raise ValueError("Input reference size must match the input image")
    if output_view is None:
        output_view = _output_reference(limits, spacing, matrix)
    out_size, out_limits, out_spacing = _reference_values(output_view, dimensions)
    order = list(_axis_order(dimensions))
    output_axes = [(np.arange(out_size[axis]) + 0.5) * out_spacing[index] + out_limits[index, 0]
                   for index, axis in enumerate(order)]
    grid = np.stack(np.meshgrid(*(output_axes[index] for index in order), indexing="ij"), axis=-1)[..., order]
    mapped = _map_points(grid, np.linalg.inv(matrix))
    intrinsic = ((mapped - limits[:, 0]) / spacing - 0.5)[..., order]
    intrinsic[~np.isfinite(intrinsic)] = -1e12
    if nearest:
        indices = np.floor(intrinsic + 0.5)
        valid = np.all((indices >= 0) & (indices < size), axis=-1)
        fill_value = _cast_resampled(np.array([fill]), data.dtype).item()
        output = np.full((*out_size, *data.shape[dimensions:]), fill_value, dtype=data.dtype)
        output[valid] = data[tuple(indices[valid].astype(np.intp).T)]
    else:
        coordinates = np.moveaxis(intrinsic, -1, 0)
        planes = data[..., None] if data.ndim == dimensions else data
        mode = "grid-constant" if smooth_edges else "nearest"
        output = np.stack([map_coordinates(planes[..., channel].astype(float), coordinates, order=1,
                                           mode=mode, cval=fill)
                           for channel in range(planes.shape[-1])], axis=-1)
        if not smooth_edges:
            outside = np.any((intrinsic < -0.5) | (intrinsic >= np.array(size) - 0.5), axis=-1)
            output[outside] = fill
        if data.ndim == dimensions:
            output = output[..., 0]
        output = _cast_resampled(output, data.dtype)
    return (output, output_view) if return_reference else output


def imregcorr(moving, fixed, transform_type="translation", *, method="phasecorr", window=True,
              return_peak=False):
    """Estimate a 2-D whole-pixel translation by phase correlation.

    Supports equally shaped, finite grayscale images and the 'translation'
    and 'phasecorr' options. Blackman windowing is optional. Request
    return_peak=True to also return the phase-correlation peak.

    Example: imregcorr([[0, 1, 0]], [[0, 0, 1]], window=False)
    """
    from scipy.fft import fft2, ifft2

    if (not isinstance(transform_type, str) or transform_type.lower() != "translation"
            or not isinstance(method, str) or method.lower() != "phasecorr"):
        raise ValueError("Use 'translation' with method='phasecorr'")
    if not isinstance(window, (bool, np.bool_)):
        raise ValueError("Window must be boolean")
    src, dst = (_image_matrix(image).astype(float) for image in (moving, fixed))
    if not src.size or src.shape != dst.shape or not all(np.isfinite(data).all() for data in (src, dst)):
        raise ValueError("Supply nonempty, equally shaped, finite grayscale images")
    if window:
        weights = [np.blackman(length) if length >= 4 else np.ones(length) for length in src.shape]
        taper = weights[0][:, None] * weights[1]
        src, dst = src * taper, dst * taper
    cross_power = fft2(dst) * np.conj(fft2(src))
    magnitude = np.abs(cross_power)
    active = magnitude > np.finfo(float).eps * magnitude.max()
    if not active.any():
        raise ValueError("Both images must contribute nonzero Fourier coefficients")
    normalized = np.divide(cross_power, magnitude, out=np.zeros_like(cross_power), where=active)
    correlation = ifft2(normalized).real
    peak = np.unravel_index(np.argmax(correlation), src.shape)
    row, column = (value - length if value > length // 2 else value
                   for value, length in zip(peak, src.shape))
    matrix = np.eye(3)
    matrix[:2, 2] = [column, row]
    result = _transform(matrix, "translation")
    return (result, float(correlation[peak])) if return_peak else result
