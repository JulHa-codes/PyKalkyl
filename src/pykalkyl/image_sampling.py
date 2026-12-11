"""Pixel sampling, Gaussian pyramids and geometric test images."""

import numpy as np

from .catalog import _integer
from .image_geometry import _cast_resampled, _image_matrix, _interpolation, _real
from .image_intensity import ind2rgb
from .signal_prediction import _outputs


def _coordinates(x, y):
    coordinates = []
    for values in (x, y):
        vector = np.asarray(values)
        if (vector.dtype.kind not in "uif" or not np.isfinite(vector).all()
                or vector.ndim > 2 or (vector.ndim == 2 and 1 not in vector.shape)):
            raise ValueError("Supply finite real coordinate vectors")
        coordinates.append(vector.astype(float).ravel())
    if coordinates[0].shape != coordinates[1].shape:
        raise ValueError("x and y coordinate counts must match")
    return coordinates


def _intrinsic(values, extent, length):
    if extent is None:
        return values
    limits = np.asarray(extent)
    if (limits.size != 2 or limits.dtype.kind not in "uif"
            or not np.isfinite(limits).all() or limits.flat[0] >= limits.flat[1]):
        raise ValueError("Image extent requires two increasing finite coordinates")
    if length == 1:
        return 1 + (values < limits.flat[0]) * -1 + (values > limits.flat[1])
    return 1 + (values - limits.flat[0]) * (length - 1) / (limits.flat[1] - limits.flat[0])


def _sample(data, x, y, method):
    from scipy.ndimage import map_coordinates

    if data.ndim == 3 and data.shape[2] != 3:
        raise ValueError("Supply an RGB image with three channels")
    if not data.size:
        raise ValueError("Image must be nonempty")
    if method == "nearest":
        row, col = np.floor(y + .5), np.floor(x + .5)
        inside = (row >= 1) & (row <= data.shape[0]) & (col >= 1) & (col <= data.shape[1])
        shape = (x.size, *data.shape[2:])
        samples = np.full(shape, np.nan, dtype=np.result_type(data, np.float64))
        samples[inside] = data[row[inside].astype(np.intp) - 1, col[inside].astype(np.intp) - 1]
        return samples
    coords = np.stack((y - 1, x - 1))
    order = {"bilinear": 1, "bicubic": 3}[method]
    if data.ndim == 2:
        return map_coordinates(data.astype(float), coords, order=order, mode="constant", cval=np.nan)
    return np.column_stack([map_coordinates(channel.astype(float), coords, order=order,
                                             mode="constant", cval=np.nan) for channel in data.transpose(2, 0, 1)])


def impixel(*args, nargout=1):
    """Sample 1-based or world-coordinate pixels and return RGB triplets.

    Specify (I, xi, yi), (X, cmap, xi, yi), or (xref, yref, I, xi, yi).
    Request nargout=3 for the x and y coordinates followed by RGB rows.

    Example: impixel([[5, 8], [7, 9]], [1, 2], [2, 1])
    """
    count = _outputs(nargout, 3)
    xref = yref = None
    if len(args) == 3:
        image, x, y = args
    elif len(args) == 4:
        indexed, cmap, x, y = args
        image = ind2rgb(indexed, cmap)
    elif len(args) == 5:
        xref, yref, image, x, y = args
    else:
        raise ValueError("Supply the image and explicit x and y sample coordinates")
    data = _image_matrix(image, planes=True)
    x, y = _coordinates(x, y)
    values = _sample(data, _intrinsic(x, xref, data.shape[1]), _intrinsic(y, yref, data.shape[0]), "nearest")
    if data.ndim == 2:
        values = np.repeat(values[:, None], 3, axis=1)
    return values if count == 1 else (x[:, None], y[:, None], values)[:count]


def improfile(*args, n=None, method="nearest", nargout=1):
    """Sample an explicit polyline through a grayscale or RGB image.

    Supply (I, xi, yi) or (xref, yref, I, xi, yi) and optionally a point
    count and nearest, bilinear or bicubic interpolation. nargout=3
    returns x, y and samples. nargout=5 also includes the vertices.

    Example: improfile([[0, 1], [2, 3]], [1, 2], [1, 2], 3, 'bilinear')
    """
    count = _outputs(nargout, 5)
    arguments = list(args)
    if arguments and isinstance(arguments[-1], str):
        method = arguments.pop()
    if len(arguments) in (4, 6) and n is None:
        n = arguments.pop()
    xref = yref = None
    if len(arguments) == 3:
        image, xi, yi = arguments
    elif len(arguments) == 5:
        xref, yref, image, xi, yi = arguments
    else:
        raise ValueError("Supply an image and explicit polyline coordinates")
    data = _image_matrix(image, planes=True)
    xi, yi = _coordinates(xi, yi)
    if len(xi) < 2:
        raise ValueError("Supply at least two polyline vertices")
    mode = _interpolation(method)
    x, y = _intrinsic(xi, xref, data.shape[1]), _intrinsic(yi, yref, data.shape[0])
    length = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    points = 1 + int(np.ceil(length[-1])) if n is None else _integer(n, 1, "Sample count")
    positions = np.linspace(0, length[-1], points)
    cx, cy = np.interp(positions, length, xi), np.interp(positions, length, yi)
    sx, sy = np.interp(positions, length, x), np.interp(positions, length, y)
    values = _sample(data, sx, sy, mode)[:, None]
    return values if count == 1 else (cx[:, None], cy[:, None], values, xi[:, None], yi[:, None])[:count]


def impyramid(A, direction):
    """Reduce or expand one Gaussian-pyramid level along the first two axes.

    Reduction gives ceil(size/2). Expansion gives 2*size-1.

    Example: impyramid([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 'reduce')
    """
    from scipy.ndimage import convolve1d

    data = _image_matrix(A, planes=True)
    if not data.size or direction not in ("reduce", "expand"):
        raise ValueError("Supply a nonempty image and choose reduce or expand")
    kernel = np.array([1, 4, 6, 4, 1]) / 16
    work = data.astype(float)
    for axis in (0, 1):
        shape = list(work.shape)
        if direction == "reduce":
            take = [slice(None)] * work.ndim
            take[axis] = slice(None, None, 2)
            work = convolve1d(work, kernel, axis=axis, mode="mirror")[tuple(take)]
        elif shape[axis] > 1:
            shape[axis] = 2 * shape[axis] - 1
            expanded = np.zeros(shape)
            take = [slice(None)] * work.ndim
            take[axis] = slice(None, None, 2)
            expanded[tuple(take)] = work
            work = convolve1d(expanded, 2 * kernel, axis=axis, mode="mirror")
    return _cast_resampled(work, data.dtype)


def reducepoly(P, tolerance=.001):
    """Simplify a planar line using a relative Ramer-Douglas-Peucker tolerance.

    The tolerance is a fraction of the input bounding-box diagonal.

    Example: reducepoly([[0, 0], [1, .01], [2, 0]], .01)
    """
    points = np.asarray(P)
    amount = _real(tolerance, "Tolerance")
    if (points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in "uif"
            or not np.isfinite(points).all() or not 0 <= amount <= 1):
        raise ValueError("Supply finite two-column coordinates and a tolerance in [0, 1]")
    points = points.astype(float)
    if len(points) <= 2:
        return points.copy()
    threshold = amount * np.hypot(*np.ptp(points, axis=0))
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    sections = [(0, len(points) - 1)]
    while sections:
        first, last = sections.pop()
        if last - first < 2:
            continue
        start, end = points[first], points[last]
        direction = end - start
        chord2 = direction @ direction
        offsets = points[first + 1:last] - start
        if chord2 > 0:
            along = np.clip(offsets @ direction / chord2, 0, 1)
            offsets = offsets - along[:, None] * direction
        distance = np.hypot(*offsets.T)
        found = int(np.argmax(distance))
        if distance[found] > threshold:
            split = first + 1 + found
            keep[split] = True
            sections.extend(((first, split), (split, last)))
    return points[keep]


# Ellipse geometry shared by the original and contrast-adjusted Shepp-Logan phantoms.
_HEAD_ELLIPSES = (
    (.6900, .9200, 0., 0., 0.),
    (.6624, .8740, 0., -.0184, 0.),
    (.1100, .3100, .22, 0., -18.),
    (.1600, .4100, -.22, 0., 18.),
    (.2100, .2500, 0., .35, 0.),
    (.0460, .0460, 0., .10, 0.),
    (.0460, .0460, 0., -.10, 0.),
    (.0460, .0230, -.08, -.605, 0.),
    (.0230, .0230, 0., -.606, 0.),
    (.0230, .0460, .06, -.605, 0.),
)


def phantom(definition="Modified Shepp-Logan", n=256, *, nargout=1):
    """Generate a Shepp-Logan phantom or sum a supplied table of ellipses.

    The six columns are amplitude, two semiaxes, two center coordinates
    and angle in degrees. nargout=2 also returns the ellipse table.

    Example: phantom('Modified Shepp-Logan', 32)
    """
    count = _outputs(nargout, 2)
    length = _integer(n, 1, "Image size")
    if isinstance(definition, str):
        levels = {"shepp-logan": (2, -.98, -.02, -.02, .01, .01, .01, .01, .01, .01),
                  "modified shepp-logan": (1, -.8, -.2, -.2, .1, .1, .1, .1, .1, .1)}
        if definition.lower() not in levels:
            raise ValueError("Choose Shepp-Logan or Modified Shepp-Logan")
        ellipses = np.column_stack((levels[definition.lower()], _HEAD_ELLIPSES))
    else:
        ellipses = np.asarray(definition)
        if (ellipses.ndim != 2 or ellipses.shape[1] != 6 or ellipses.dtype.kind not in "uif"
                or not np.isfinite(ellipses).all() or np.any(ellipses[:, 1:3] <= 0)):
            raise ValueError("Supply an e-by-6 finite ellipse table with positive semiaxes")
        ellipses = ellipses.astype(float)
    grid = np.linspace(-1, 1, length) if length > 1 else np.array([0.])
    image = np.zeros((length, length))
    for amplitude, a, b, x0, y0, angle in ellipses:
        x, y = grid[None, :] - x0, grid[::-1, None] - y0
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        image[((c*x + s*y) / a)**2 + ((c*y - s*x) / b)**2 <= 1] += amplitude
    return image if count == 1 else (image, ellipses.copy())
