"""Spatial filter kernels, gradients, and binary image distances."""

import numpy as np

from .catalog import _integer
from .image import _pair
from .image_analysis import _binary_image, _connectivity
from .image_geometry import _image_matrix, _real


def _kernel_size(value, default):
    return tuple(_integer(size, 1, "Filter size") for size in _pair(default if value is None else value,
                                                                   "Filter size"))


def _disk(radius):
    if radius == 0:
        return np.ones((1, 1))
    halfwidth = max(0, int(np.ceil(radius - 0.5)))
    if not halfwidth:
        return np.ones((1, 1))
    edges = np.arange(-halfwidth, halfwidth + 2) - 0.5
    signs = np.sign(edges)
    edges = np.minimum(np.abs(edges) / radius, 1)
    x, y = edges[:, None], edges[None, :]
    flat_until = np.minimum(x, np.sqrt(np.maximum(0, 1 - y**2)))

    def integral(t):
        return (t * np.sqrt(np.maximum(0, 1 - t**2)) + np.arcsin(t)) / 2

    area = flat_until * y + integral(x) - integral(flat_until)
    area *= signs[:, None] * signs[None, :]
    pixels = np.maximum(0, np.diff(np.diff(area, axis=0), axis=1))
    return pixels / pixels.sum()


def _motion(length, angle):
    """Measure the length of a uniform line segment in each intersected pixel."""
    theta = np.deg2rad(angle % 180)
    delta = length / 2 * np.array([-np.sin(theta), np.cos(theta)])
    delta[np.abs(delta) < 8 * np.finfo(float).eps * length] = 0
    radii = np.maximum(0, np.ceil(np.abs(delta) - 0.5)).astype(np.intp)
    crossings = [np.array([-1.0, 1.0])]
    for extent, radius in zip(delta, radii):
        if radius:
            crossings.append((np.arange(-radius, radius) + 0.5) / extent)
    steps = np.unique(np.clip(np.concatenate(crossings), -1, 1))
    lengths = np.diff(steps)
    positions = np.floor((steps[:-1] + lengths / 2)[:, None] * delta + 0.5).astype(np.intp) + radii
    result = np.zeros(tuple(2 * radii + 1))
    np.add.at(result, tuple(positions.T), lengths / 2)
    return result


def fspecial(kind, size=None, parameter=None):
    """Create a dense 2-D correlation kernel for imfilter.

    Supported kinds are 'average', 'disk', 'gaussian', 'laplacian', 'log',
    'motion', 'prewitt' and 'sobel'. Pass the size and optional sigma for
    gaussian or log, the radius for disk, alpha for laplacian, or the
    length and angle for motion. Motion weights follow pixel intersections
    with a line segment; other tools may discretize differently.

    Example: fspecial('gaussian', [5, 7], 1.2)
    """
    if not isinstance(kind, str):
        raise ValueError("Filter type must be a string")
    kind = kind.lower()
    if kind in ("prewitt", "sobel"):
        if size is not None or parameter is not None:
            raise ValueError("This filter type takes no other arguments")
        central = 2 if kind == "sobel" else 1
        return np.array([[1, central, 1], [0, 0, 0], [-1, -central, -1]], dtype=float)
    if kind == "average":
        if parameter is not None:
            raise ValueError("Average filter takes only a size")
        ny, nx = _kernel_size(size, 3)
        return np.full((ny, nx), 1 / (ny * nx))
    if kind == "disk":
        if parameter is not None:
            raise ValueError("Disk filter takes only a radius")
        radius = 5 if size is None else _real(size, "Radius")
        if radius < 0:
            raise ValueError("Radius must be nonnegative")
        return _disk(radius)
    if kind == "motion":
        length = 9 if size is None else _real(size, "Motion length")
        angle = 0 if parameter is None else _real(parameter, "Motion angle")
        if length <= 0:
            raise ValueError("Motion length must be positive")
        return _motion(length, angle)
    if kind == "laplacian":
        if parameter is not None:
            raise ValueError("Laplacian filter takes only alpha")
        alpha = 0.2 if size is None else _real(size, "Alpha")
        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be in [0, 1]")
        linear = 1 - alpha
        return np.array([[alpha, linear, alpha], [linear, -4, linear], [alpha, linear, alpha]]) / (1 + alpha)
    if kind not in ("gaussian", "log"):
        raise ValueError("Unsupported filter type")
    ny, nx = _kernel_size(size, 3 if kind == "gaussian" else 5)
    sigma = 0.5 if parameter is None else _real(parameter, "Sigma")
    if sigma <= 0:
        raise ValueError("Sigma must be positive")
    y, x = np.ogrid[:ny, :nx]
    radius_squared = (y - (ny - 1) / 2)**2 + (x - (nx - 1) / 2)**2
    # Remove the common exponent to keep even kernels normalized at small sigma.
    with np.errstate(over="ignore", under="ignore"):
        normalized_radius = np.sqrt(radius_squared - radius_squared.min()) / sigma
        weights = np.exp(-0.5 * normalized_radius**2)
    weights[weights < np.finfo(float).eps] = 0
    weights /= weights.sum()
    if kind == "gaussian":
        return weights
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        inverse_square = np.divide(1.0, sigma) / sigma
        log_kernel = np.zeros_like(weights)
        active = weights > 0
        log_kernel[active] = weights[active] * (radius_squared[active] * inverse_square - 2) * inverse_square
    if not np.all(np.isfinite(log_kernel)):
        raise ValueError("Sigma is too small for a finite Laplacian of Gaussian kernel")
    return log_kernel - log_kernel.mean()


def imgradientxy(image, method="sobel"):
    """Return (Gx, Gy) on a dense 2-D image with replicated borders.

    Select 'sobel', 'prewitt', 'central' or 'intermediate' differences.
    Positive coordinates go right for Gx and down for Gy. Gradients
    use raw input intensity values and keep single precision inputs.

    Example: gx, gy = imgradientxy([[0, 1, 2], [0, 1, 2]], 'central')
    """
    from scipy.ndimage import correlate1d, prewitt, sobel

    data = _image_matrix(image)
    if not np.all(np.isfinite(data)):
        raise ValueError("Image intensities must be finite")
    data = data.astype(np.float32 if data.dtype == np.float32 else np.float64, copy=False)
    if not isinstance(method, str):
        raise ValueError("Gradient method must be a string")
    method = method.lower()
    if method in ("sobel", "prewitt"):
        derivative = sobel if method == "sobel" else prewitt
        return derivative(data, axis=1, mode="nearest"), derivative(data, axis=0, mode="nearest")
    weights = {"central": (-0.5, 0, 0.5), "intermediate": (0, -1, 1)}
    if method not in weights:
        raise ValueError("Gradient method must be 'sobel', 'prewitt', 'central' or 'intermediate'")
    kernel = weights[method]
    return (correlate1d(data, kernel, axis=1, mode="nearest"),
            correlate1d(data, kernel, axis=0, mode="nearest"))


def imgradient(image_or_gx, method_or_gy="sobel"):
    """Return gradient magnitude and counterclockwise direction in degrees.

    Pass a 2-D image with an optional method from imgradientxy or supply
    both arrays of directional gradients. Angles are relative to +x.

    Example: magnitude, direction = imgradient([[0, 1, 2], [0, 1, 2]], 'central')
    """
    if isinstance(method_or_gy, str):
        gx, gy = imgradientxy(image_or_gx, method_or_gy)
    else:
        gx, gy = (_image_matrix(values) for values in (image_or_gx, method_or_gy))
        if gx.shape != gy.shape or not np.all(np.isfinite(gx)) or not np.all(np.isfinite(gy)):
            raise ValueError("Supply two finite gradient arrays of the same shape")
        dtype = np.float32 if gx.dtype == gy.dtype == np.float32 else np.float64
        gx, gy = gx.astype(dtype, copy=False), gy.astype(dtype, copy=False)
    return np.hypot(gx, gy), np.rad2deg(np.arctan2(-gy, gx))


def _quasi_distance(delta):
    steps = np.sort(np.abs(delta), axis=-1)
    weights = np.diff(np.sqrt(np.arange(steps.shape[-1] + 1)))[::-1]
    return steps @ weights


def _quasi_transform(mask):
    from scipy.spatial import cKDTree

    features = np.argwhere(mask)
    background = np.argwhere(~mask)
    nearest = np.zeros(mask.shape, dtype=np.intp)
    distance = np.zeros(mask.shape, dtype=np.float32)
    indices = np.ravel_multi_index(features.T, mask.shape, order="F") + 1
    nearest[tuple(features.T)] = indices
    if background.size:
        tree = cKDTree(features)
        _, candidate = tree.query(background)
        upper = _quasi_distance(background - features[candidate])
        # Euclidean distance is a lower bound on quasi-Euclidean distance.
        # Refine the Euclidean neighbor using only points within this bound.
        for start in range(0, len(background), 1024):
            end = start + 1024
            points = background[start:end]
            bounds = np.nextafter(upper[start:end], np.inf)
            neighborhoods = tree.query_ball_point(points, bounds)
            counts = np.fromiter(map(len, neighborhoods), dtype=np.intp, count=len(points))
            rows = np.repeat(np.arange(len(points)), counts)
            alternatives = np.concatenate(neighborhoods).astype(np.intp, copy=False)
            distances = _quasi_distance(points[rows] - features[alternatives])
            best_distance = np.full(len(points), np.inf)
            np.minimum.at(best_distance, rows, distances)
            winners = distances == best_distance[rows]
            best_index = np.full(len(points), np.iinfo(np.intp).max, dtype=np.intp)
            np.minimum.at(best_index, rows[winners], indices[alternatives[winners]])
            distance[tuple(points.T)] = best_distance
            nearest[tuple(points.T)] = best_index
    return distance, nearest


def bwdist(image, method="euclidean", *, return_indices=False):
    """Return distance to the nearest nonzero pixel as a single-precision image.

    Supports Euclidean, cityblock, chessboard and quasi-Euclidean distance
    in 2-D or 3-D. With return_indices=True also return the uint32,
    1-based column-major feature map. Equidistant pixels may use any
    nearest feature. An image without features returns infinite distance.

    Example: distance, indices = bwdist([[0, 0, 1], [0, 0, 0]], return_indices=True)
    """
    from scipy.ndimage import distance_transform_cdt, distance_transform_edt

    mask = _binary_image(image)
    if not isinstance(method, str) or method.lower() not in ("euclidean", "cityblock", "chessboard",
                                                              "quasi-euclidean"):
        raise ValueError("Unsupported distance metric")
    method = method.lower()
    if return_indices and mask.size >= 2**24:
        raise ValueError("Returning indices requires fewer than 2^24 pixels")
    if not mask.any():
        distances = np.full(mask.shape, np.inf, dtype=np.float32)
        return (distances, np.zeros(mask.shape, dtype=np.uint32)) if return_indices else distances
    if method == "quasi-euclidean":
        distances, nearest = _quasi_transform(mask)
        return (distances, nearest.astype(np.uint32)) if return_indices else distances
    if method == "euclidean":
        result = distance_transform_edt(~mask, return_indices=return_indices)
    else:
        metric = "taxicab" if method == "cityblock" else "chessboard"
        result = distance_transform_cdt(~mask, metric=metric, return_indices=return_indices)
    if not return_indices:
        return result.astype(np.float32)
    distances, subscripts = result
    nearest = np.ravel_multi_index(tuple(subscripts), mask.shape, order="F") + 1
    return distances.astype(np.float32), nearest.astype(np.uint32)


def bwperim(image, conn=None):
    """Find foreground pixels touching the background under the connectivity.

    Numeric nonzero pixels count as foreground. The defaults are 4-neighbor
    connectivity in 2-D and 6-neighbor connectivity in 3-D. Out-of-bounds
    values are background.

    Example: bwperim([[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    """
    from scipy.ndimage import binary_erosion

    data = _binary_image(image)
    _, structure = _connectivity(conn, data.ndim, minimal=True)
    return data & ~binary_erosion(data, structure=structure)
