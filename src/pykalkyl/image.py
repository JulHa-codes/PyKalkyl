"""Dense image conversion, smoothing, and thresholding on the CPU."""

from math import ceil

import numpy as np

from .catalog import _integer


_RGB_WEIGHTS = np.array([0.298936021293775, 0.587043074451121, 0.114020904255103])
_FLOAT_TYPES = (np.float32, np.float64)
_UNSIGNED_TYPES = (np.uint8, np.uint16, np.uint32)
_INTEGER_TYPES = _UNSIGNED_TYPES + (np.int8, np.int16, np.int32)
_INTENSITY_TYPES = _FLOAT_TYPES + _INTEGER_TYPES
_RGB_TYPES = _FLOAT_TYPES + (np.uint8, np.uint16)
_CONVERSION_TYPES = _RGB_TYPES + (np.int16, np.bool_)
_PADDING_MODES = {"replicate": "nearest", "symmetric": "reflect", "circular": "wrap"}


def _image_array(image, allowed):
    data = np.asarray(image)
    # Literal numbers represent the default double image class.
    if not isinstance(image, (np.ndarray, np.generic)) and data.dtype.kind in "iu":
        data = data.astype(np.float64)
    if data.dtype.type not in allowed:
        raise ValueError("Unsupported image data type for this operation")
    return data


def _intensity_limits(dtype):
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        return limits.min, limits.max
    return 0, 1


def _normalized_intensities(image):
    normalized = image.astype(np.float64, copy=False)
    if image.dtype.kind in "iu":
        low, high = _intensity_limits(image.dtype)
        if low:
            normalized -= low
        normalized /= high - low
    return normalized


def _require_unit_range(data, label):
    if data.size and not (np.min(data) >= 0 and np.max(data) <= 1):
        raise ValueError(f"{label} must contain finite values between 0 and 1")


def _restore_class(data, dtype):
    if dtype.kind in "iu":
        low, high = _intensity_limits(dtype)
        magnitude = np.abs(data)
        rounded = np.floor(magnitude)
        rounded += magnitude - rounded >= 0.5
        np.copysign(rounded, data, out=rounded)
        data = np.clip(rounded, low, high)
    return data.astype(dtype, copy=False)


def im2double(image, mode=None):
    """Convert an intensity, RGB or logical image to double precision.

    Rescale uint8, uint16 and int16 across their full class range. Floating
    point values are preserved. Use 'indexed' to add 1 to uint8 or uint16
    indices, or pass through existing double and logical indices as doubles.

    Example: im2double(array([[0, 128, 255]], dtype='uint8'))
    """
    data = _image_array(image, _CONVERSION_TYPES)
    if mode is None:
        result = _normalized_intensities(data)
    elif isinstance(mode, str) and mode == "indexed":
        if data.dtype.type not in (np.uint8, np.uint16, np.float64, np.bool_):
            raise ValueError("Indexed images must be uint8, uint16, double or logical")
        result = data.astype(np.float64, copy=False)
        if data.dtype.kind == "u":
            result += 1
    else:
        raise ValueError("Image conversion mode must be 'indexed'")
    return result[()]


def rgb2gray(image):
    """Convert an M-by-N-by-3 RGB image or double K-by-3 colormap to grayscale.

    Apply the BT.601 luminance weights. A grayscale image keeps its input
    type. A colormap has the original shape with three identical columns.
    Floating point inputs use intensities between 0 and 1.

    Example: rgb2gray([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    """
    data = _image_array(image, _RGB_TYPES)
    if data.ndim == 3 and data.shape[2] == 3:
        colormap = False
    elif data.ndim == 2 and data.shape[1] == 3 and data.dtype.type == np.float64:
        colormap = True
    else:
        raise ValueError("Supply an M-by-N-by-3 RGB image or a double K-by-3 colormap")
    if data.dtype.kind == "f":
        _require_unit_range(data, "RGB image")
    luminance = np.einsum("...c,c->...", data, _RGB_WEIGHTS)
    if colormap:
        return np.repeat(luminance[:, np.newaxis], 3, axis=1)
    return _restore_class(luminance, data.dtype)


def _histogram_counts(data, n):
    if n == 1:
        return np.array([data.size], dtype=np.intp)
    if data.dtype.type == np.uint8 and n == 256:
        return np.bincount(data.ravel(order="K"), minlength=n)
    scaled = _normalized_intensities(data).ravel(order="K") * (n - 1)
    bins = scaled.astype(np.intp)
    bins += scaled - bins >= 0.5
    return np.bincount(bins, minlength=n)


def imhist(image, n=None, *, return_bins=False):
    """Count grayscale intensities in bins spanning the image's class range.

    The default is 256 bins for grayscale and two for logical images.
    Use return_bins=True for (counts, centers), with centers in the original
    intensity units. Floating point inputs use intensities between 0 and 1.

    Example: counts, centers = imhist([[0.0, 0.5, 1.0]], 3, return_bins=True)
    """
    data = _image_array(image, _INTENSITY_TYPES + (np.bool_,))
    if data.dtype.kind == "f":
        _require_unit_range(data, "Image")
    if n is None:
        n = 2 if data.dtype.kind == "b" else 256
    n = _integer(n, 1, "Bin count")
    counts = _histogram_counts(data, n).reshape(-1, 1)
    if return_bins:
        centers = np.linspace(*_intensity_limits(data.dtype), n).reshape(-1, 1)
        return counts, centers
    return counts


def _otsu(counts):
    occupied = np.flatnonzero(counts)
    if occupied.size < 2:
        return 0.0, 0.0

    levels = np.arange(counts.size, dtype=np.float64)
    weighted = counts * levels
    total = counts.sum()
    splits = slice(occupied[0], occupied[-1])
    left = counts.cumsum()[splits]
    right = total - left
    left_sum = weighted.cumsum()[splits]
    right_sum = weighted.sum() - left_sum
    p_left = left / total
    p_right = right / total
    score = p_left * p_right * (left_sum / left - right_sum / right) ** 2
    best = np.max(score)
    ties = np.flatnonzero(np.isclose(score, best, rtol=1e-14, atol=0))
    threshold = (occupied[0] + ties.mean()) / (counts.size - 1)
    variance = np.dot(counts, (levels - weighted.sum() / total) ** 2) / total
    return float(threshold), min(1.0, float(best / variance))


def graythresh(image, *, return_effectiveness=False):
    """Calculate a normalized Otsu threshold from a 256-bin image histogram.

    The histogram spans the image class range. Floating point inputs use
    intensities between 0 and 1. Set return_effectiveness=True to also
    return the fraction of the variance explained by the class split.

    Example: level, effectiveness = graythresh([[0.0, 0.0, 1.0, 1.0]], return_effectiveness=True)
    """
    data = _image_array(image, _RGB_TYPES + (np.int16,))
    if data.dtype.kind == "f":
        _require_unit_range(data, "Image")
    level, effectiveness = _otsu(_histogram_counts(data, 256))
    return (level, effectiveness) if return_effectiveness else level


def imbinarize(image, threshold=None, *, return_threshold=False):
    """Select grayscale pixels above an Otsu or user-supplied threshold.

    Use the default or 'global' for Otsu thresholding. A manual threshold
    is a scalar or an array matching the image, normalized to [0, 1].
    A 3-D input is treated as a grayscale volume. Use return_threshold=True
    for (mask, normalized_threshold).

    Example: imbinarize([[0.0, 0.5, 1.0]], 0.5)
    """
    data = _image_array(image, _INTENSITY_TYPES)
    if data.ndim > 3:
        raise ValueError("Supply a grayscale image or a 3-D grayscale volume")
    if data.dtype.kind == "f":
        _require_unit_range(data, "Image")
    if threshold is None or isinstance(threshold, str) and threshold == "global":
        level, _ = _otsu(_histogram_counts(data, 256))
    else:
        level = np.asarray(threshold)
        if level.dtype.kind not in "iuf" or (level.size != 1 and level.shape != data.shape):
            raise ValueError("Threshold must be 'global', a real scalar or an array matching the image")
        _require_unit_range(level, "Threshold")
        level = level.astype(np.float64, copy=False)
        if level.size == 1:
            level = level.item()

    mask = _normalized_intensities(data) > level
    return (mask, level) if return_threshold else mask


def _pair(value, label):
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or data.size not in (1, 2) or data.ndim > 2:
        raise ValueError(f"{label} must be a real scalar or a two-element vector")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must be finite")
    values = tuple(data.reshape(-1))
    return values * 2 if len(values) == 1 else values


def _gaussian_kernel(sigma, radius):
    positions = np.arange(-radius, radius + 1, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-0.5 * (positions / sigma) ** 2)
    return weights / weights.sum()


def imgaussfilt(image, sigma=0.5, *, filter_size=None, padding="replicate"):
    """Apply spatial Gaussian smoothing separately to each image plane.

    Sigma and filter_size can specify one value or separate row and column
    values. Filter sizes are positive odd integers and default to
    2*ceil(2*sigma)+1. Choose 'replicate', 'symmetric', 'circular' or a
    constant padding value. The output keeps the input type and shape.

    Example: imgaussfilt([[0.0, 1.0, 0.0]], 1, filter_size=3)
    """
    from scipy.ndimage import correlate1d

    data = _image_array(image, _INTENSITY_TYPES)
    sigmas = _pair(sigma, "Sigma")
    if any(value <= 0 for value in sigmas):
        raise ValueError("Sigma must be positive")
    if filter_size is None:
        radii = tuple(ceil(2 * float(value)) for value in sigmas)
    else:
        sizes = tuple(_integer(value, 1, "Filter size") for value in _pair(filter_size, "Filter size"))
        if any(value % 2 == 0 for value in sizes):
            raise ValueError("Filter sizes must be odd")
        radii = tuple(value // 2 for value in sizes)

    if isinstance(padding, str) and padding in _PADDING_MODES:
        mode, constant = _PADDING_MODES[padding], 0.0
    else:
        value = np.asarray(padding)
        if value.ndim != 0 or value.dtype.kind not in "biuf" or not np.isfinite(value):
            raise ValueError("Padding must be 'replicate', 'symmetric', 'circular' or a finite real scalar")
        mode, constant = "constant", float(value)

    if data.size == 0:
        return data.copy()
    result = data.astype(np.float64, copy=False)
    if data.ndim < 2:
        result = np.atleast_2d(result)
    for axis, (width, radius) in enumerate(zip(sigmas, radii)):
        if radius:
            weights = _gaussian_kernel(width, radius)
            result = correlate1d(result, weights, axis=axis, mode=mode, cval=constant)
    return _restore_class(result.reshape(data.shape), data.dtype)[()]
