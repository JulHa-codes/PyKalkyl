"""Line voting and projection/reconstruction on dense images."""

import numpy as np
from scipy import interpolate

from .catalog import _integer
from .noise import _real_scalar


def _matrix(values, name):
    data = np.asarray(values)
    if data.ndim != 2 or not data.size or data.dtype.kind not in "biuf" or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a nonempty real finite matrix")
    return data


def _angles(theta, *, hough_angles=False):
    values = np.asarray(theta)
    if (values.ndim > 2 or values.ndim == 2 and 1 not in values.shape
            or not values.size or values.dtype.kind not in "iuf" or not np.isfinite(values).all()):
        raise ValueError("Projection angles must be a real finite vector")
    angles = values.astype(float, copy=False).ravel()
    if hough_angles and np.any((angles < -90) | (angles >= 90)):
        raise ValueError("Hough angles must lie in [-90, 90) degrees")
    return angles


def hough(BW, *, RhoResolution=1, Theta=None, nargout=1):
    """Vote in the standard line Hough transform of a binary image.

    Request two or three outputs for theta (degrees) and rho (pixels).

    Example: hough([[1, 1, 1], [0, 0, 0], [0, 0, 0]], Theta=[-90, 0], nargout=3)
    """
    data = _matrix(BW, "Binary image")
    angle = _angles(np.arange(-90, 90) if Theta is None else Theta, hough_angles=True)
    step = _real_scalar(RhoResolution, "Rho resolution")
    if not 0 < step < np.linalg.norm(data.shape):
        raise ValueError("Rho resolution must be positive and smaller than the image diagonal")
    if nargout not in {1, 2, 3}:
        raise ValueError("Request one to three outputs")
    radius = int(np.ceil(np.linalg.norm(np.asarray(data.shape) - 1) / step))
    rho = step * np.arange(-radius, radius + 1)
    y, x = np.nonzero(data)
    radians = np.deg2rad(angle)
    votes = np.empty((rho.size, angle.size))
    for i, (c, s) in enumerate(zip(np.cos(radians), np.sin(radians))):
        distances = (c * x + s * y) / step
        bins = (np.sign(distances) * np.floor(abs(distances) + 0.5)).astype(int)
        votes[:, i] = np.bincount(bins + radius, minlength=rho.size)
    return votes if nargout == 1 else (votes, angle, rho)[:nargout]


def houghpeaks(H, numpeaks=1, *, Threshold=None, NHoodSize=None, Theta=None):
    """Return 1-based Hough peak coordinates after neighborhood suppression.

    Example: houghpeaks([[0, 0, 4], [0, 0, 0], [2, 0, 0]], 2, Threshold=1)
    """
    data = _matrix(H, "Hough accumulator").astype(float, copy=True)
    rows, cols = data.shape
    n = _integer(numpeaks, 1, "Number of peaks")
    if np.any(data < 0):
        raise ValueError("Hough votes must be nonnegative")
    threshold = np.ceil(0.5 * data.max()) if Threshold is None else _real_scalar(Threshold, "Threshold")
    if threshold < 0:
        raise ValueError("Threshold must be nonnegative")
    if NHoodSize is None:
        sizes = (np.ceil(np.asarray(data.shape) / 50).astype(int) // 2) * 2 + 1
    else:
        spec = np.asarray(NHoodSize).ravel()
        if spec.size != 2:
            raise ValueError("Specify two suppression neighborhood dimensions")
        sizes = [_integer(v, 1, "Neighborhood size") for v in spec]
    if any(v % 2 != 1 or v > dimension for v, dimension in zip(sizes, data.shape)):
        raise ValueError("Suppression neighborhoods must be odd and fit the accumulator")
    angle = None if Theta is None else _angles(Theta, hough_angles=True)
    if angle is not None and len(angle) != cols:
        raise ValueError("Theta requires one angle per accumulator column")
    wrap = cols == 180
    if angle is not None and cols > 1:
        differences = np.diff(angle)
        wrap = bool(np.all(differences > 0) and np.isclose(angle[-1] - angle[0] + np.median(differences), 180))
    dy, dx = (v // 2 for v in sizes)
    peaks = []
    for _ in range(n):
        column, row = np.unravel_index(np.argmax(data.T), (cols, rows))
        value = data[row, column]
        if value <= 0 or value < threshold:
            break
        peaks.append((row + 1, column + 1))
        for k in range(column - dx, column + dx + 1):
            if 0 <= k < cols:
                middle = row
            elif wrap:
                middle = rows - 1 - row
            else:
                continue
            start, stop = max(middle - dy, 0), min(middle + dy + 1, rows)
            data[start:stop, k % cols] = 0
    return np.asarray(peaks, dtype=np.intp).reshape(-1, 2)


def _projection_radius(shape):
    center = (np.asarray(shape) - 1) // 2
    last = np.asarray(shape) - center - 1
    return center, int(np.ceil(np.linalg.norm(last))) + 1


def radon(I, theta=None, *, nargout=1):
    """Project a real grayscale image using four subpixels and linear binning.

    Example: radon([[0, 1, 0], [1, 1, 1], [0, 1, 0]], [0, 45, 90], nargout=2)
    """
    data = _matrix(I, "Image")
    radians = np.deg2rad(_angles(np.arange(180) if theta is None else theta))
    if nargout not in {1, 2}:
        raise ValueError("Request one or two outputs")
    center, radius = _projection_radius(data.shape)
    xp = np.arange(-radius, radius + 1)
    row, col = np.nonzero(data)
    weights = data[row, col].astype(float) / 4
    x, y = col - center[1], center[0] - row
    result = np.zeros((len(xp), len(radians)))
    for i, (c, s) in enumerate(zip(np.cos(radians), np.sin(radians))):
        bins = c * x + s * y
        for x_offset in (-0.25, 0.25):
            for y_offset in (-0.25, 0.25):
                distances = bins + (x_offset * c + y_offset * s)
                lower = np.floor(distances).astype(int)
                fraction = distances - lower
                result[:, i] += np.bincount(lower + radius, weights * (1 - fraction), minlength=len(xp))
                result[:, i] += np.bincount(lower + radius + 1, weights * fraction, minlength=len(xp))
    return result if nargout == 1 else (result, xp)


def _backproject_angles(theta, count):
    if theta is None or not np.size(theta):
        return np.arange(count) * (180 / count)
    angles = _angles(theta)
    if np.ndim(theta) == 0:
        return angles[0] * np.arange(count)
    spacing = np.diff(angles)
    if len(angles) != count or spacing.size and (spacing[0] == 0 or not np.allclose(spacing, spacing[0])):
        raise ValueError("Specify one equally spaced angle per projection")
    return angles


def _projection_filter(length, cutoff, mode):
    size = max(64, 1 << (2 * length - 1).bit_length())
    freq = np.abs(np.fft.fftfreq(size)) * 2
    windows = {"ram-lak": lambda w: 1, "shepp-logan": lambda w: np.sinc(w / 2),
               "cosine": lambda w: np.cos(np.pi * w / 2), "hamming": lambda w: 0.54 + 0.46 * np.cos(np.pi * w),
               "hann": lambda w: 0.5 + 0.5 * np.cos(np.pi * w)}
    if mode == "none":
        return np.ones(size)
    if mode not in windows:
        raise ValueError("Choose Ram-Lak, Shepp-Logan, Cosine, Hamming, Hann or None")
    return np.where(freq <= cutoff, freq * windows[mode](freq / cutoff), 0)


def _option(value, default):
    return default if value is None or not np.size(value) else value


def iradon(R, theta=None, interp=None, filter=None, frequencyScaling=None, outputSize=None, *, nargout=1):
    """Filter and backproject equally spaced Radon projections into a square image.

    Supports linear, nearest, spline and pchip interpolation and the standard
    Ram-Lak, Shepp-Logan, Cosine, Hamming, Hann and unfiltered responses.

    Example: iradon(radon([[0, 1, 0], [1, 1, 1], [0, 1, 0]]), outputSize=3)
    """
    projection = np.asarray(R)
    if projection.ndim == 1:
        projection = projection[:, None]
    data = _matrix(projection, "Projections")
    length, count = data.shape
    method = str(_option(interp, "linear")).lower()
    mode = str(_option(filter, "ram-lak")).lower()
    cutoff = _real_scalar(_option(frequencyScaling, 1), "Frequency scaling")
    default_size = max(1, 2 * int(length / (2 * np.sqrt(2))))
    n = _integer(_option(outputSize, default_size), 1, "Output size")
    if method not in {"linear", "nearest", "spline", "pchip"} or not 0 < cutoff <= 1 or nargout not in {1, 2}:
        raise ValueError("Invalid interpolation, frequency scaling, or output count")
    angles = np.deg2rad(_backproject_angles(theta, count))
    response = _projection_filter(length, cutoff, mode)
    if mode != "none":
        data = np.fft.ifft(np.fft.fft(data, n=len(response), axis=0) * response[:, None], axis=0).real[:length]
    coords = np.arange(n, dtype=float) - (n - 1) // 2
    x, y = coords[None, :], -coords[:, None]
    sample = np.arange(length, dtype=float) - (length - 1) // 2
    # One bin of zero padding on each end provides a continuous linear boundary.
    grid = np.r_[sample[0] - 1, sample, sample[-1] + 1]
    result = np.zeros((n, n))
    for i, (c, s) in enumerate(zip(np.cos(angles), np.sin(angles))):
        values = np.r_[0, data[:, i], 0]
        points = c * x + s * y
        if method == "linear":
            result += np.interp(points, grid, values, left=0, right=0)
        elif method == "nearest":
            function = interpolate.interp1d(grid, values, kind="nearest-up", bounds_error=False, fill_value=0)
            result += function(points)
        else:
            constructor = interpolate.PchipInterpolator if method == "pchip" else interpolate.CubicSpline
            function = constructor(grid, values, extrapolate=False)
            result += np.nan_to_num(function(points), nan=0)
    result *= np.pi / (2 * count)
    if projection.dtype == np.float32:
        result, response = result.astype(np.float32), response.astype(np.float32)
    return result if nargout == 1 else (result, response[:, None])
