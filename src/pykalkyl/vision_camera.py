"""Pinhole camera calibration, projection, and stereo geometry."""

import numpy as np

from .catalog import _integer
from .image import _CONVERSION_TYPES
from .image_geometry import _image_matrix, _real
from .image_registration import _coordinates, _point_pairs, _transform_matrix, _vector, invert, rigidtform3d


def _camera_matrix(intrinsics):
    if not isinstance(intrinsics, dict) or not {"K", "ImageSize"} <= intrinsics.keys():
        raise ValueError("Supply a cameraIntrinsics dictionary")
    return _intrinsic_matrix(intrinsics["K"])


def _intrinsic_matrix(value):
    matrix = _coordinates(value, "Intrinsic matrix")
    if (matrix.shape != (3, 3) or np.any(np.diag(matrix)[:2] <= 0)
            or matrix[1, 0] != 0 or not np.array_equal(matrix[2], [0, 0, 1])):
        raise ValueError("Supply a 3-by-3 upper-triangular intrinsic matrix with positive focal lengths")
    return matrix


def _camera_size(image_size):
    return tuple(_integer(size, 1, "Image size") for size in _vector(image_size, 2, "Image size"))


def _distortion_coefficients(radial, tangential):
    radial = _coordinates(radial, "Radial distortion").squeeze()
    if radial.shape not in ((2,), (3,), (6,)):
        raise ValueError("Supply two, three, or six radial coefficients")
    return radial, _vector(tangential, 2, "Tangential distortion")


def cameraIntrinsics(focal_or_matrix, point_or_size, image_size=None, *, radial_distortion=(0, 0),
                     tangential_distortion=(0, 0), skew=None):
    """Create a pinhole camera calibration dictionary with a premultiplying K.

    Pass focal lengths, principal point and [rows, columns], or pass K
    and image size. Distortion uses radial and tangential coefficients.

    Example: c = cameraIntrinsics([100, 100], [3, 2], [4, 6])
    """
    if image_size is None:
        matrix = _intrinsic_matrix(focal_or_matrix).copy()
        size = _camera_size(point_or_size)
        if skew is not None:
            matrix[0, 1] = _real(skew, "Skew")
    else:
        focal = _vector(focal_or_matrix, 2, "Focal length")
        center = _vector(point_or_size, 2, "Principal point")
        amount = 0.0 if skew is None else _real(skew, "Skew")
        matrix = _intrinsic_matrix([[focal[0], amount, center[0]], [0, focal[1], center[1]], [0, 0, 1]])
        size = _camera_size(image_size)
    radial, tangential = _distortion_coefficients(radial_distortion, tangential_distortion)
    return {"K": matrix, "FocalLength": np.diag(matrix)[:2].copy(), "PrincipalPoint": matrix[:2, 2].copy(),
            "ImageSize": size, "Skew": float(matrix[0, 1]), "RadialDistortion": radial.copy(),
            "TangentialDistortion": tangential.copy()}


def cameraIntrinsicsFromOpenCV(intrinsic_matrix, distortion_coefficients, image_size):
    """Convert an OpenCV pinhole calibration to one-based pixel coordinates.

    Supply 5 or 8 plumb-bob distortion coefficients ordered as
    [k1,k2,p1,p2,k3[,k4,k5,k6]]. The principal point is shifted by 1.

    Example: c = cameraIntrinsicsFromOpenCV([[90, 0, 2], [0, 90, 1], [0, 0, 1]], [0, 0, 0, 0, 0], [4, 6])
    """
    matrix = _intrinsic_matrix(intrinsic_matrix).copy()
    coefficients = _coordinates(distortion_coefficients, "Distortion coefficients").squeeze()
    if coefficients.shape not in ((5,), (8,)):
        raise ValueError("Supply five or eight OpenCV pinhole distortion coefficients")
    matrix[:2, 2] += 1
    radial = np.r_[coefficients[:2], coefficients[4:]]
    return cameraIntrinsics(matrix, image_size, radial_distortion=radial, tangential_distortion=coefficients[2:4])


def _rows(values, width, label, minimum=1):
    rows = np.atleast_2d(_coordinates(values, label))
    if rows.ndim != 2 or rows.shape[1] != width or len(rows) < minimum:
        raise ValueError(f"Supply at least {minimum} rows of {width} values for {label}")
    return rows


def _homogeneous(points):
    return np.column_stack((points, np.ones(len(points))))


def _project(rows, matrix):
    projected = _homogeneous(rows) @ matrix.T
    scale = projected[:, -1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        return projected[:, :-1] / scale


def _extrinsic_matrix(transform):
    matrix = _transform_matrix(transform)
    if matrix.shape != (4, 4):
        raise ValueError("Supply a 3-D rigid transform")
    rotation = matrix[:3, :3]
    if np.linalg.det(rotation) <= 0 or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7):
        raise ValueError("Camera extrinsics require a proper rotation and translation")
    return matrix


def cameraProjection(intrinsics, transform):
    """Return the 3-by-4 world-to-image pinhole projection K @ [R, t].

    Example: P = cameraProjection(cameraIntrinsics([100, 100], [3, 2], [4, 6]), rigidtform3d())
    """
    return _camera_matrix(intrinsics) @ _extrinsic_matrix(transform)[:3]


def _normalize(points):
    center = points.mean(axis=0)
    shifted = points - center
    radius = np.sqrt(np.mean(np.sum(shifted ** 2, axis=1)))
    if radius == 0:
        raise ValueError("Control points must have nonzero spatial extent")
    dimension = points.shape[1]
    scale = np.sqrt(dimension) / radius
    matrix = np.eye(dimension + 1)
    matrix[:-1, :-1] *= scale
    matrix[:-1, -1] = -scale * center
    return shifted * scale, matrix


def estimateCameraProjection(image_points, world_points, *, return_errors=False):
    """Fit a 3-by-4 camera projection using normalized linear transformation.

    Requires at least six noncoplanar world points and their undistorted
    image correspondences. Optional errors are Euclidean pixel distances.

    Example: estimateCameraProjection([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0], [0, 0.5]], [[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 2], [0, 1, 2]])
    """
    image = _rows(image_points, 2, "Image points", 6)
    world = _rows(world_points, 3, "World points", 6)
    if len(image) != len(world):
        raise ValueError("Image and world points must have the same number of rows")
    src, world_normalization = _normalize(world)
    dst, image_normalization = _normalize(image)
    coordinates = _homogeneous(src)
    empty = np.zeros_like(coordinates)
    design = np.vstack((np.hstack((coordinates, empty, -dst[:, :1] * coordinates)),
                        np.hstack((empty, coordinates, -dst[:, 1:] * coordinates))))
    if np.linalg.matrix_rank(design) < 11:
        raise ValueError("Point correspondences do not determine a camera matrix")
    _, _, right = np.linalg.svd(design, full_matrices=False)
    projection = np.linalg.solve(image_normalization, right[-1].reshape(3, 4) @ world_normalization)
    magnitude = np.linalg.norm(projection[2, :3])
    if magnitude == 0:
        raise ValueError("The estimated projection has no finite perspective depth")
    sign = np.sign(np.median(_homogeneous(world) @ projection[-1]))
    projection *= (sign or 1) / magnitude
    if return_errors:
        return projection, np.linalg.norm(_project(world, projection) - image, axis=1, keepdims=True)
    return projection


def _lens_distortion(points, radial, tangential, *, derivatives=False):
    x, y = points.T
    radius2 = x * x + y * y
    numerator = np.r_[1, radial[:3]]
    denominator = np.r_[1, radial[3:]]
    numerator_value = np.polynomial.polynomial.polyval(radius2, numerator)
    denominator_value = np.polynomial.polynomial.polyval(radius2, denominator)
    p1, p2 = tangential
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = numerator_value / denominator_value
        xd = x * scale + 2 * p1 * x * y + p2 * (radius2 + 2 * x * x)
        yd = y * scale + p1 * (radius2 + 2 * y * y) + 2 * p2 * x * y
        result = np.column_stack((xd, yd))
        if derivatives:
            dn = np.polynomial.polynomial.polyval(radius2, np.polynomial.polynomial.polyder(numerator))
            dd = np.polynomial.polynomial.polyval(radius2, np.polynomial.polynomial.polyder(denominator))
            derivative = (dn - scale * dd) / denominator_value
            cross = 2 * x * y * derivative + 2 * (p1 * x + p2 * y)
            dx = scale + 2 * x * x * derivative + 2 * p1 * y + 6 * p2 * x
            dy = scale + 2 * y * y * derivative + 6 * p1 * y + 2 * p2 * x
            return result, dx, cross, dy
    return result


def _intrinsic_distortion(intrinsics):
    return _distortion_coefficients(intrinsics.get("RadialDistortion", (0, 0)),
                                    intrinsics.get("TangentialDistortion", (0, 0)))


def world2img(world_points, transform, intrinsics, *, apply_distortion=False, return_valid=False):
    """Project world points through a rigid transform and pinhole camera.

    Optionally apply radial and tangential lens distortion. The validity
    mask marks points in front of the camera and within image bounds.

    Example: world2img([[1, 0, 10]], rigidtform3d(), cameraIntrinsics([100, 100], [3, 2], [4, 6]))
    """
    points = _rows(world_points, 3, "World points")
    matrix = _camera_matrix(intrinsics)
    camera = _homogeneous(points) @ _extrinsic_matrix(transform)[:3].T
    if not isinstance(apply_distortion, (bool, np.bool_)):
        raise ValueError("Apply distortion must be boolean")
    depth = camera[:, 2:]
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = camera[:, :2] / depth
    if apply_distortion:
        normalized = _lens_distortion(normalized, *_intrinsic_distortion(intrinsics))
    projected = normalized @ matrix[:2, :2].T + matrix[:2, 2]
    if return_valid:
        rows, columns = _camera_size(intrinsics["ImageSize"])
        valid = (depth[:, 0] > 0) & np.all((projected >= 0.5) & (projected <= [columns + 0.5, rows + 0.5]), axis=1)
        return projected, valid.reshape(-1, 1)
    return projected


def img2world2d(image_points, transform, intrinsics):
    """Back-project undistorted [x, y] image points to the world plane z=0.

    Example: img2world2d([[13, 2]], rigidtform3d([0, 0, 0], [0, 0, 10]), cameraIntrinsics([100, 100], [3, 2], [4, 6]))
    """
    image = _rows(image_points, 2, "Image points")
    projection = cameraProjection(intrinsics, transform)
    planar = projection[:, [0, 1, 3]]
    if np.linalg.slogdet(planar)[0] == 0:
        raise ValueError("The camera center must lie outside the world plane")
    return _project(image, np.linalg.inv(planar))


def undistortPoints(image_points, intrinsics, *, return_errors=False):
    """Invert the pinhole camera's radial and tangential pixel distortion.

    Uses vectorized Newton iteration. Optionally return Euclidean
    reprojection errors from the forward distortion in pixels.

    Example: undistortPoints([[10, 20]], cameraIntrinsics([100, 100], [3, 2], [4, 6]))
    """
    image = _rows(image_points, 2, "Image points")
    matrix = _camera_matrix(intrinsics)
    lens = _intrinsic_distortion(intrinsics)
    desired = _project(image, np.linalg.inv(matrix))
    corrected = desired.copy()
    for _ in range(30):
        distorted, dx, cross, dy = _lens_distortion(corrected, *lens, derivatives=True)
        residual = distorted - desired
        if np.all(np.abs(residual) <= 1e-13):
            break
        determinant = dx * dy - cross * cross
        if np.any(~np.isfinite(determinant) | (np.abs(determinant) <= np.finfo(float).eps)):
            raise ValueError("Lens distortion has a singular local inverse")
        rx, ry = residual.T
        corrected -= np.column_stack((dy * rx - cross * ry, dx * ry - cross * rx)) / determinant[:, None]
    pixels = corrected @ matrix[:2, :2].T + matrix[:2, 2]
    dtype = np.float32 if np.asarray(image_points).dtype == np.float32 else np.float64
    if return_errors:
        reprojection = _lens_distortion(corrected, *lens) @ matrix[:2, :2].T + matrix[:2, 2]
        return pixels.astype(dtype), np.linalg.norm(reprojection - image, axis=1, keepdims=True).astype(dtype)
    return pixels.astype(dtype)


def extr2pose(extrinsics):
    """Invert a rigid world-to-camera transform to recover camera pose.

    Example: pose = extr2pose(rigidtform3d([0, 0, 0], [1, 2, 3]))
    """
    return invert(rigidtform3d(_extrinsic_matrix(extrinsics)))


def pose2extr(pose):
    """Invert a rigid camera-to-world pose to recover camera extrinsics.

    Example: t = pose2extr(rigidtform3d([0, 0, 90], [0, 3, 0]))
    """
    return extr2pose(pose)


def _projection_matrix(value):
    matrix = _coordinates(value, "Projection matrix")
    if matrix.shape == (4, 3):
        matrix = matrix.T
    if matrix.shape != (3, 4) or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Supply a rank-three camera projection matrix of size 3 by 4 or 4 by 3")
    return matrix


def triangulate(points1, points2, projection1, projection2, *, return_errors=False, return_valid=False):
    """Reconstruct 3-D points from stereo correspondences and projections.

    Accepts 3-by-4 premultiplying matrices or legacy transposed matrices.
    Optional outputs give mean reprojection error and a cheirality mask.

    Example: triangulate([[0, 0]], [[-0.5, 0]], [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], [[1, 0, 0, -1], [0, 1, 0, 0], [0, 0, 1, 0]])
    """
    first, second = _point_pairs(points1, points2, 1)
    matrices = (_projection_matrix(projection1), _projection_matrix(projection2))
    design = np.concatenate([coordinates[..., None] * matrix[2] - matrix[:2]
                             for coordinates, matrix in zip((first, second), matrices)], axis=1)
    _, _, right = np.linalg.svd(design)
    homogeneous = right[:, -1, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        world = homogeneous[:, :3] / homogeneous[:, 3:]
    if not return_errors and not return_valid:
        return world
    errors = np.mean([np.linalg.norm(_project(world, matrix) - coordinates, axis=1)
                      for coordinates, matrix in zip((first, second), matrices)], axis=0).reshape(-1, 1)
    if return_valid:
        valid = np.isfinite(world).all(axis=1)
        for matrix in matrices:
            orientation = np.linalg.slogdet(matrix[:, :3])[0]
            valid &= orientation * (_homogeneous(world) @ matrix[2]) > 0
        return world, errors, valid.reshape(-1, 1)
    return world, errors


def stereoAnaglyph(left, right):
    """Create a red-cyan stereo image from same-class grayscale or RGB inputs.

    Red comes from the left image. Green and blue come from the right.

    Example: stereoAnaglyph([[0.2, 0.4]], [[0.5, 0.7]])
    """
    images = tuple(_image_matrix(image, planes=True, allowed=_CONVERSION_TYPES) for image in (left, right))
    if (images[0].shape != images[1].shape or images[0].dtype != images[1].dtype
            or any(not np.isfinite(image).all() or image.ndim == 3 and image.shape[2] != 3 for image in images)):
        raise ValueError("Supply grayscale or RGB images of the same size and class")
    first, second = images
    if first.ndim == 2:
        return np.stack((first, second, second), axis=-1)
    return np.concatenate((first[..., :1], second[..., 1:]), axis=-1)


def epipolarLine(fundamental_matrix, points):
    """Compute [A, B, C] line coefficients in image two using F @ [x, y, 1].

    Example: epipolarLine([[0, 0, 0], [0, 0, -1], [0, 1, 0]], [[2, 4]])
    """
    matrix = _coordinates(fundamental_matrix, "Fundamental matrix")
    rows = _rows(points, 2, "Image points")
    if matrix.shape != (3, 3):
        raise ValueError("Fundamental matrix must be 3 by 3")
    return _homogeneous(rows) @ matrix.T


def lineToBorderPoints(lines, image_size):
    """Intersect [A, B, C] lines with the outer edges of an image.

    Returns [x1, y1, x2, y2] for each line, or four -1 values if there
    is no intersection. A tangency returns the same point twice.

    Example: lineToBorderPoints([[0, 1, -2]], [4, 7])
    """
    equations = _rows(lines, 3, "Lines")
    shape = _coordinates(image_size, "Image size").squeeze()
    if shape.shape not in ((2,), (3,)):
        raise ValueError("Supply image size beginning with [rows, columns]")
    height, width = _camera_size(shape[:2])
    xmin, xmax = 0.5, width + 0.5
    ymin, ymax = 0.5, height + 0.5
    result = np.full((len(equations), 4), -1.0)
    for index, (a, b, c) in enumerate(equations):
        if a == b == 0:
            continue
        points = []
        if b != 0:
            points.extend((x, -(a * x + c) / b) for x in (xmin, xmax))
        if a != 0:
            points.extend((-(b * y + c) / a, y) for y in (ymin, ymax))
        intersections = list(dict.fromkeys((x, y) for x, y in points if xmin <= x <= xmax and ymin <= y <= ymax))
        if intersections:
            result[index] = (*intersections[0], *intersections[-1])
    return result
