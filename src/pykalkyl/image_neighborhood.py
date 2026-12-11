"""Local statistics, box and Gaussian filters, and integral images."""

from itertools import product
from math import ceil, prod

import numpy as np

from .catalog import _integer
from .image import (_CONVERSION_TYPES, _INTENSITY_TYPES, _gaussian_kernel,
                    _image_array, _normalized_intensities, _require_unit_range,
                    _restore_class, imgaussfilt)
from .image_color import lab2rgb, rgb2lab
from .image_geometry import _IMAGE_TYPES, _image_matrix, _padding, _real
from .image_intensity import _from_unit_range, _vector


def _neighborhood_image(image, allowed=_IMAGE_TYPES):
    data = np.atleast_2d(_image_array(image, allowed))
    if not np.all(np.isfinite(data)):
        raise ValueError("Image must contain finite values")
    return data


def _footprint(nhood, ndim, size):
    mask = np.ones((size, size), dtype=bool) if nhood is None else np.atleast_2d(np.asarray(nhood))
    if (mask.ndim > ndim or mask.dtype.kind not in "biuf"
            or not np.isfinite(mask).all() or not np.any(mask)):
        raise ValueError("Neighborhood must be a nonempty real mask compatible with the image")
    return (mask != 0).reshape(mask.shape + (1,) * (ndim - mask.ndim))


def _center_origin(mask):
    return tuple(-1 if size % 2 == 0 else 0 for size in mask.shape)


def _entropy_levels(image):
    allowed = _CONVERSION_TYPES + (np.uint32,)
    data = _neighborhood_image(image, allowed)
    if data.dtype.kind == "b":
        return data.astype(np.uint8)
    values = _normalized_intensities(data)
    _require_unit_range(values, "Image")
    return np.floor(255 * values + 0.5).astype(np.uint8)


def entropy(image):
    """Return Shannon entropy of the intensity histogram in bits.

    Grayscale values are represented by 256 levels and logical values by
    two levels. The histogram includes every input element.

    Example: entropy([[0, 0, 1, 1]])
    """
    levels = _entropy_levels(image)
    if not levels.size:
        return 0.0
    counts = np.bincount(levels.ravel())
    probabilities = counts[counts > 0] / levels.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


def entropyfilt(image, neighborhood=None):
    """Return local Shannon entropy with symmetric border padding.

    The default neighborhood is 9 by 9. Nonzero entries of a supplied
    mask participate in the histogram. Higher image planes are processed
    independently when using a two-dimensional mask.

    Example: entropyfilt([[0, 0, 1]], [[1, 1, 1]])
    """
    from scipy.ndimage import correlate, uniform_filter
    from scipy.special import xlogy

    data = _entropy_levels(image)
    mask = _footprint(neighborhood, data.ndim, 9)
    result = np.zeros(data.shape)
    count = int(np.count_nonzero(mask))
    origin = _center_origin(mask)
    for level in np.unique(data):
        indicator = (data == level).astype(float)
        if np.all(mask):
            frequencies = uniform_filter(indicator, size=mask.shape, origin=origin)
            probabilities = np.rint(frequencies * count) / count
        else:
            probabilities = correlate(indicator, mask, mode="reflect", origin=origin) / count
        result -= xlogy(probabilities, probabilities)
    return result / np.log(2)


def rangefilt(image, neighborhood=None):
    """Return the local maximum minus local minimum with symmetric padding.

    The default neighborhood is 3 by 3. Signed integer images return the
    unsigned class of the same width. Floating images retain their class.

    Example: rangefilt([[1, 4, 3]], [[1, 1, 1]])
    """
    from scipy.ndimage import maximum_filter, minimum_filter

    data = _neighborhood_image(image, _INTENSITY_TYPES)
    mask = _footprint(neighborhood, data.ndim, 3)
    high = maximum_filter(data, footprint=mask, mode="reflect", origin=_center_origin(mask))
    low = minimum_filter(data, footprint=mask, mode="reflect", origin=_center_origin(mask))
    dtype = np.dtype(f"u{data.itemsize}") if data.dtype.kind == "i" else data.dtype
    return high.astype(dtype) - low.astype(dtype)


def stdfilt(image, neighborhood=None):
    """Return local sample standard deviation with symmetric border padding.

    The default neighborhood is 3 by 3. A single participating sample
    yields zero. The result uses double precision.

    Example: stdfilt([[1, 2, 3]], [[1, 1, 1]])
    """
    from scipy.ndimage import vectorized_filter

    data = _neighborhood_image(image)
    mask = _footprint(neighborhood, data.ndim, 3)
    if not data.size or np.count_nonzero(mask) == 1:
        return np.zeros(data.shape)
    return vectorized_filter(
        data.astype(float), lambda window, axis: np.std(window, axis=axis, ddof=1),
        footprint=mask, mode="reflect", origin=_center_origin(mask), batch_memory=16 * 2**20,
    )


def ordfilt2(image, order, domain, offsets=None, padding="zeros"):
    """Select a one-based order statistic from a 2-D neighborhood.

    The nonzero entries of domain choose participating pixels. Supply
    offsets with domain's shape to add values before ranking. The border
    is zero padded by default. Use 'symmetric' for reflected padding.

    Example: ordfilt2([[1, 5, 2]], 2, [[1, 1, 1]])
    """
    from scipy.ndimage import rank_filter, vectorized_filter

    data = _image_matrix(image)
    if not np.isfinite(data).all():
        raise ValueError("Image must contain finite values")
    mask = _footprint(domain, 2, 3)
    rank = _integer(order, 1, "Order") - 1
    count = int(np.count_nonzero(mask))
    if rank >= count:
        raise ValueError("Order exceeds the number of nonzero domain entries")
    if isinstance(offsets, str):
        padding, offsets = offsets, None
    if padding not in ("zeros", "symmetric"):
        raise ValueError("Padding must be 'zeros' or 'symmetric'")
    mode = "reflect" if padding == "symmetric" else "constant"
    origin = _center_origin(mask)
    if offsets is None:
        return rank_filter(data, rank, footprint=mask, mode=mode, origin=origin)
    additive = np.atleast_2d(np.asarray(offsets, dtype=float))
    if additive.shape != mask.shape or not np.all(np.isfinite(additive)):
        raise ValueError("Offsets must contain finite numbers and match the domain size")
    if not data.size:
        return data.copy()

    def select(window, axis):
        neighborhood = np.moveaxis(window, axis, -1) + additive[mask]
        return np.partition(neighborhood, rank, axis=-1)[..., rank]

    result = vectorized_filter(data.astype(float), select, footprint=mask,
                               mode=mode, origin=origin, batch_memory=16 * 2**20)
    return result >= 0.5 if data.dtype.kind == "b" else _restore_class(result, data.dtype)


def _sizes(value, dimensions, label, *, odd=True):
    raw = _vector(value, label)
    if raw.size == 1:
        raw = np.repeat(raw, dimensions)
    if raw.size != dimensions:
        raise ValueError(f"{label} must be scalar or contain {dimensions} elements")
    lengths = tuple(_integer(v, 1, label) for v in raw)
    if odd and any(v % 2 == 0 for v in lengths):
        raise ValueError(f"{label} must contain odd lengths")
    return lengths


def _volume(image, allowed=_INTENSITY_TYPES):
    data = _neighborhood_image(image, allowed)
    if data.ndim != 3:
        raise ValueError("Supply a three-dimensional grayscale volume")
    return data


def _norm_factor(factor, sizes):
    return 1 / prod(sizes) if factor is None else _real(factor, "Normalization factor")


def _box(data, sizes, padding, factor):
    from scipy.ndimage import uniform_filter

    mode, constant = _padding(padding)
    norm = _norm_factor(factor, sizes)
    if not data.size:
        return data.copy()
    sizes = sizes + (1,) * (data.ndim - len(sizes))
    result = uniform_filter(data.astype(float), size=sizes, mode=mode, cval=constant)
    return _restore_class(result * (prod(sizes) * norm), data.dtype)


def imboxfilt(image, filter_size=3, *, padding="replicate", normalization_factor=None):
    """Apply an odd rectangular box filter to each image plane.

    The output keeps the input shape and class. The default factor
    produces a local mean. Use normalization_factor=1 for local sums.

    Example: imboxfilt([[1, 2, 3]], [1, 3], normalization_factor=1)
    """
    data = _neighborhood_image(image, _INTENSITY_TYPES)
    return _box(data, _sizes(filter_size, 2, "Filter size"), padding, normalization_factor)


def imboxfilt3(image, filter_size=3, *, padding="replicate", normalization_factor=None):
    """Apply a three-dimensional box filter to a grayscale volume.

    Use an odd scalar or three odd lengths. The default calculation is
    a local mean with replicated boundaries.

    Example: imboxfilt3([[[1, 2], [3, 4]]], [1, 1, 3])
    """
    return _box(_volume(image), _sizes(filter_size, 3, "Filter size"), padding, normalization_factor)


def imgaussfilt3(image, sigma=0.5, *, filter_size=None, padding="replicate"):
    """Apply separable Gaussian smoothing along all three volume axes.

    Sigma can be scalar or one positive value per axis. Filter sizes are
    positive and odd and default to 2*ceil(2*sigma)+1. The output retains
    the original shape and class.

    Example: imgaussfilt3([[[0, 1, 0]]], 0.8)
    """
    from scipy.ndimage import correlate1d

    data = _volume(image)
    sigmas = _vector(sigma, "Sigma")
    if sigmas.size == 1:
        sigmas = np.repeat(sigmas, 3)
    if sigmas.size != 3 or np.any(sigmas <= 0):
        raise ValueError("Sigma must be positive and scalar or contain three values")
    if filter_size is None:
        radii = [ceil(2 * float(width)) for width in sigmas]
    else:
        radii = [length // 2 for length in _sizes(filter_size, 3, "Filter size")]
    mode, constant = _padding(padding)
    result = data.astype(float)
    if data.size:
        for axis, (width, radius) in enumerate(zip(sigmas, radii)):
            result = correlate1d(result, _gaussian_kernel(width, radius), axis=axis,
                                 mode=mode, cval=constant)
    return _restore_class(result, data.dtype)


def wiener2(image, neighborhood=(3, 3), noise=None, *, return_noise=False):
    """Apply adaptive Wiener smoothing to a grayscale image.

    Estimate local first and second moments over the supplied rectangle.
    Supply noise power in normalized intensity units or estimate it as
    the mean of local variance. The input image class is retained.

    Example: wiener2([[0.1, 0.2, 0.9]], [1, 3], 0.01)
    """
    from scipy.ndimage import uniform_filter

    data = _image_matrix(image, allowed=_CONVERSION_TYPES[:-1])
    if not data.size or not np.all(np.isfinite(data)):
        raise ValueError("Image must be nonempty and finite")
    sizes = _sizes(neighborhood, 2, "Neighborhood size", odd=False)
    values = _normalized_intensities(data)
    origin = tuple(-1 if size % 2 == 0 else 0 for size in sizes)
    mean = uniform_filter(values, size=sizes, mode="constant", origin=origin)
    variance = np.maximum(uniform_filter(values**2, size=sizes, mode="constant", origin=origin) - mean**2, 0)
    power = float(variance.mean()) if noise is None else _real(noise, "Noise power")
    if power < 0:
        raise ValueError("Noise power cannot be negative")
    shrink = np.divide(np.maximum(variance - power, 0), variance,
                       out=np.ones_like(variance) if power == 0 else np.zeros_like(variance),
                       where=variance > 0)
    result = mean + shrink * (values - mean)
    filtered = _from_unit_range(result, data.dtype) if data.dtype.kind in "iu" else result.astype(data.dtype)
    return (filtered, power) if return_noise else filtered


def _integral(data, dimensions):
    result = data.astype(float, copy=False)
    for axis in range(dimensions):
        result = np.cumsum(result, axis=axis)
    return np.pad(result, ((1, 0),) * dimensions + ((0, 0),) * (data.ndim - dimensions))


def integralImage(image, orientation="upright"):
    """Compute a double-precision integral image for each 2-D plane.

    The upright form prepends one zero row and column. The rotated form
    accumulates diagonal triangles and includes two extra columns.

    Example: integralImage([[1, 2], [3, 4]])
    """
    data = _neighborhood_image(image, _INTENSITY_TYPES)
    if orientation == "upright":
        return _integral(data, 2)
    if orientation != "rotated":
        raise ValueError("Orientation must be 'upright' or 'rotated'")
    rows, columns = data.shape[:2]
    result = np.zeros((rows + 1, columns + 2, *data.shape[2:]))
    if columns:
        for row in range(1, rows + 1):
            previous = result[row - 1]
            result[row, 0], result[row, -1] = previous[1], previous[-2]
            result[row, 1:-1] = previous[:-2] + previous[2:] + data[row - 1]
            if row >= 2:
                result[row, 1:-1] += data[row - 2] - result[row - 2, 1:-1]
    return result


def integralImage3(image):
    """Compute a double-precision integral volume with a zero plane on each axis.

    Each output value accumulates a rectangular prefix of the input.

    Example: integralImage3([[[1, 2], [3, 4]]])
    """
    return _integral(_volume(image), 3)


def _integral_box(data, size, dimensions, factor):
    dimensions = _sizes(size, dimensions, "Filter size")
    windows = tuple(length - width for length, width in zip(data.shape, dimensions))
    trailing_shape = data.shape[len(dimensions):]
    if any(length <= 0 for length in windows):
        return np.empty(tuple(max(0, length) for length in windows) + trailing_shape)
    if any(np.any(np.take(data, 0, axis)) for axis in range(len(dimensions))):
        raise ValueError("An upright integral image must have a leading zero plane on each filtered axis")
    result = np.zeros(windows + trailing_shape)
    for corner in product((0, 1), repeat=len(dimensions)):
        slices = tuple(slice(width * high, width * high + extent)
                       for width, extent, high in zip(dimensions, windows, corner))
        if (len(dimensions) - sum(corner)) % 2:
            result -= data[slices]
        else:
            result += data[slices]
    return result * _norm_factor(factor, dimensions)


def integralBoxFilter(image, filter_size=3, *, normalization_factor=None):
    """Filter an upright integral image by valid rectangular sums.

    Each plane is filtered independently. A scalar size specifies a
    square, and each length must be positive and odd. The default
    normalization returns local means.

    Example: integralBoxFilter(integralImage([[1, 2, 3, 4]]), [1, 3])
    """
    data = _neighborhood_image(image, _INTENSITY_TYPES).astype(float, copy=False)
    return _integral_box(data, filter_size, 2, normalization_factor)


def integralBoxFilter3(image, filter_size=3, *, normalization_factor=None):
    """Filter an upright integral volume with an odd three-dimensional box.

    Returns results for boxes fully present in the input. Use
    normalization_factor=1 for local sums.

    Example: integralBoxFilter3(integralImage3([[[1, 2, 3]]]), [1, 1, 3])
    """
    data = _volume(image).astype(float, copy=False)
    return _integral_box(data, filter_size, 3, normalization_factor)


def imsharpen(image, *, radius=1.0, amount=0.8, threshold=0.0):
    """Sharpen grayscale or RGB with Gaussian unsharp masking.

    Radius is the Gaussian standard deviation. Amount scales the detail
    and threshold rejects low-amplitude details on a normalized scale.
    RGB images are sharpened on CIE Lab luminance.

    Example: imsharpen([[0.1, 0.2, 0.7, 0.8]], amount=1)
    """
    sig = _real(radius, "Radius")
    scale = _real(amount, "Amount")
    cutoff = _real(threshold, "Threshold")
    if sig <= 0 or scale < 0 or not 0 <= cutoff <= 1:
        raise ValueError("Radius must be positive, amount nonnegative, and threshold in [0, 1]")
    data = _image_matrix(image, planes=True, allowed=_CONVERSION_TYPES[:-1])
    if data.ndim == 3 and data.shape[2] != 3:
        raise ValueError("Supply a grayscale or RGB image")
    values = _normalized_intensities(data)
    _require_unit_range(values, "Image")
    if scale == 0 or not data.size:
        return data.copy()

    def sharpen(luminance):
        difference = luminance - imgaussfilt(luminance, sig)
        detail = np.where(np.abs(difference) >= cutoff, difference, 0)
        return np.clip(luminance + scale * detail, 0, 1)

    if data.ndim == 3:
        lab = rgb2lab(values)
        lab[..., 0] = 100 * sharpen(lab[..., 0] / 100)
        values = np.clip(lab2rgb(lab), 0, 1)
    else:
        values = sharpen(values)
    return _from_unit_range(values, data.dtype)
