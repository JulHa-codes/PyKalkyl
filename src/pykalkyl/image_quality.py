"""Saturating image arithmetic, quality measures, and label overlay."""

import numpy as np

from .image import (_CONVERSION_TYPES, _image_array, _intensity_limits,
                    _normalized_intensities, _restore_class)
from .image_geometry import _IMAGE_TYPES, _image_matrix, _real
from .image_intensity import _vector, label2rgb


_CLASSES = {np.dtype(kind).name: np.dtype(kind) for kind in _IMAGE_TYPES}
_CLASSES.update(single=np.dtype("float32"), double=np.dtype("float64"), logical=np.dtype(bool))


def _binary_arrays(x, y, *, scalar=False, logical_mask=False):
    first = _image_array(x, _IMAGE_TYPES)
    second = _image_array(y, _IMAGE_TYPES)
    if scalar and second.ndim == 0 and second.dtype.kind != "b":
        if second.dtype.type != np.float64:
            raise ValueError("Scalar constants must use double precision")
        return first, second
    if first.shape != second.shape:
        raise ValueError("Image operands must have the same size")
    if first.dtype != second.dtype and not (logical_mask and "b" in (first.dtype.kind, second.dtype.kind)):
        raise ValueError("Image operands must have the same class")
    return first, second


def _cast(values, default_dtype, output_type=None):
    if output_type is None:
        dtype = np.dtype(default_dtype)
    elif isinstance(output_type, str) and output_type.lower() in _CLASSES:
        dtype = _CLASSES[output_type.lower()]
    else:
        raise ValueError("Unsupported image output class")
    if dtype.kind in "iu":
        low, high = _intensity_limits(dtype)
        values = np.clip(np.nan_to_num(values, nan=0, posinf=high, neginf=low), low, high)
        return _restore_class(np.atleast_1d(values), dtype).reshape(np.shape(values))[()]
    return np.asarray(values, dtype=dtype)[()]


def imabsdiff(x, y):
    """Return the absolute difference between images of equal size and class.

    Integer differences saturate at the class maximum. Logical differences
    use exclusive OR.

    Example: imabsdiff([[1, 5]], [[4, 2]])
    """
    first, second = _binary_arrays(x, y)
    if first.dtype.kind == "b":
        return np.logical_xor(first, second)
    return _cast(np.abs(first.astype(float) - second), first.dtype)


def imadd(x, y, output_type=None):
    """Add two matching images or add a double scalar to an image.

    Integer results round and saturate to the selected class. Logical
    input defaults to double. Pass output_type to choose a result class.

    Example: imadd(array([[240, 10]], dtype='uint8'), 30)
    """
    first, second = _binary_arrays(x, y, scalar=True)
    result = first.astype(float) + second
    return _cast(result, np.float64 if first.dtype.kind == "b" else first.dtype, output_type)


def imsubtract(x, y):
    """Subtract a matching image or a double scalar from an image.

    Integer results round and saturate. Logical images produce doubles.

    Example: imsubtract(array([[10, 25]], dtype='uint8'), 20)
    """
    first, second = _binary_arrays(x, y, scalar=True)
    return _cast(first.astype(float) - second, np.float64 if first.dtype.kind == "b" else first.dtype)


def immultiply(x, y):
    """Multiply images elementwise or scale the first by a double scalar.

    A logical operand of matching shape can mask a numeric image.
    The numeric image's class controls rounding and saturation.

    Example: immultiply([[1, 4]], [[True, False]])
    """
    first, second = _binary_arrays(x, y, scalar=True, logical_mask=True)
    if first.dtype.kind == "b" and second.ndim == 0 and first.ndim:
        raise ValueError("A logical first operand requires an image of the same size")
    return _cast(first.astype(float) * second, second.dtype if first.dtype.kind == "b" else first.dtype)


def imdivide(x, y):
    """Divide images elementwise or divide an image by a double scalar.

    Floating outputs use IEEE division. Integer results saturate and
    zero divided by zero maps to zero in an integer output.

    Example: imdivide(array([[10, 25]], dtype='uint8'), 2)
    """
    first, second = _binary_arrays(x, y, scalar=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = first.astype(float) / second
    return _cast(result, np.float64 if first.dtype.kind == "b" else first.dtype)


def imlincomb(*terms, output_type=None):
    """Combine coefficient/image pairs and an optional final scalar offset.

    All images must share shape and class. Arithmetic uses double
    precision before a single conversion to the result class. The final
    positional string or output_type selects a different class.

    Example: imlincomb(0.5, [[1, 2]], 0.5, [[3, 4]], 10)
    """
    if terms and isinstance(terms[-1], str):
        if output_type is not None:
            raise ValueError("Supply the output class only once")
        output_type, terms = terms[-1], terms[:-1]
    if len(terms) < 2:
        raise ValueError("Supply at least one coefficient/image pair")
    first = _image_array(terms[1], _IMAGE_TYPES)
    result = _real(terms[-1], "Offset") if len(terms) % 2 else 0.0
    for coefficient, image in zip(terms[::2], terms[1::2]):
        _, data = _binary_arrays(first, image)
        result = result + _real(coefficient, "Coefficient") * data.astype(float)
    return _cast(result, np.float64 if first.dtype.kind == "b" else first.dtype, output_type)


def _quality_pair(x, y):
    first, second = _binary_arrays(x, y)
    if not first.size or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Supply nonempty finite images")
    return first, second


def immse(x, y):
    """Compute mean squared error over all pixels and channels.

    Images must have the same shape and class. Single-precision images
    return a single-precision scalar.

    Example: immse([[0, 1]], [[0, 0]])
    """
    first, second = _quality_pair(x, y)
    result = np.mean((first.astype(float) - second) ** 2)
    return np.float32(result) if first.dtype.type == np.float32 else float(result)


def psnr(image, reference, peak=None, *, return_snr=False):
    """Compute peak signal-to-noise ratio in decibels for matching arrays.

    The default peak is the image class range or 1 for floating-point
    input. Set return_snr=True to also use reference mean-square power.

    Example: psnr([[0, 0.75]], [[0, 1]], return_snr=True)
    """
    first, second = _quality_pair(image, reference)
    low, high = _intensity_limits(first.dtype)
    amplitude = high - low if peak is None else _real(peak, "Peak")
    if amplitude < 0:
        raise ValueError("Peak must be nonnegative")
    error = np.mean((first.astype(float) - second) ** 2)
    cast = np.float32 if first.dtype.type == np.float32 else float
    with np.errstate(divide="ignore", invalid="ignore"):
        result = cast(20 * np.log10(amplitude) - 10 * np.log10(error))
        if return_snr:
            signal_power = np.mean(second.astype(float) ** 2)
            return result, cast(10 * (np.log10(signal_power) - np.log10(error)))
    return result


def _three_parameters(values, label):
    data = _vector(values, label)
    if data.size != 3 or np.any(data < 0):
        raise ValueError(f"{label} must contain three nonnegative numbers")
    return data


def ssim(image, reference, *, dynamic_range=None, radius=1.5,
         exponents=(1, 1, 1), regularization_constants=None, return_map=False):
    """Compute Gaussian-weighted structural similarity for grayscale arrays.

    Two or three spatial dimensions are supported with replicated borders.
    Customize the radius, class range, exponents and regularization
    constants. Set return_map=True for the local similarity map.

    Example: ssim([[0, 0.5, 1]], [[0, 0.5, 1]], return_map=True)
    """
    from scipy.ndimage import gaussian_filter

    first, second = _quality_pair(image, reference)
    if first.ndim > 3:
        raise ValueError("Supply 2-D or 3-D grayscale images")
    sigma = _real(radius, "Radius")
    low, high = _intensity_limits(first.dtype)
    extent = high - low if dynamic_range is None else _real(dynamic_range, "Dynamic range")
    if sigma <= 0 or extent <= 0:
        raise ValueError("Radius and dynamic range must be positive")
    powers = _three_parameters(exponents, "Exponents")
    if regularization_constants is None:
        c1, c2 = (0.01 * extent)**2, (0.03 * extent)**2
        c3 = c2 / 2
    else:
        c1, c2, c3 = _three_parameters(regularization_constants, "Regularization constants")
    x, y = first.astype(float), second.astype(float)

    def moment(values):
        return gaussian_filter(values, sigma, mode="nearest", truncate=3)

    ux, uy = moment(x), moment(y)
    vx = np.maximum(moment(x * x) - ux**2, 0)
    vy = np.maximum(moment(y * y) - uy**2, 0)
    cov = moment(x * y) - ux * uy
    scale = np.sqrt(vx * vy)
    cov = np.clip(cov, -scale, scale)

    def fraction(numerator, denominator):
        return np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator != 0)

    if np.array_equal(powers, (1, 1, 1)) and c3 == c2 / 2 and c2 > 0:
        score = fraction(2 * ux * uy + c1, ux**2 + uy**2 + c1)
        score *= fraction(2 * cov + c2, vx + vy + c2)
    else:
        terms = (fraction(2 * ux * uy + c1, ux**2 + uy**2 + c1),
                 fraction(2 * scale + c2, vx + vy + c2),
                 fraction(cov + c3, scale + c3))
        score = np.ones_like(x)
        for term, power in zip(terms, powers):
            base = term if power == np.floor(power) else np.maximum(term, 0)
            score *= base ** power
    if first.dtype.type == np.float32:
        score = score.astype(np.float32)
    result = score.mean()[()]
    return (result, score) if return_map else result


def _labels(values):
    data = np.asarray(values)
    if data.dtype.kind not in "biuf" or np.any(data < 0):
        raise ValueError("Supply a logical mask or nonnegative integer labels")
    if data.dtype.kind == "f" and not np.all(np.isfinite(data) & (data == np.floor(data))):
        raise ValueError("Labels must be finite nonnegative integers")
    return data


def _overlap(first, second, coefficient):
    x, y = _labels(first), _labels(second)
    if x.shape != y.shape:
        raise ValueError("Label images must have the same size")
    if x.dtype.kind == y.dtype.kind == "b":
        intersection = float(np.count_nonzero(x & y))
        denominator = np.count_nonzero(x) + np.count_nonzero(y) - (2 - coefficient) * intersection
        return coefficient * intersection / denominator if denominator else float("nan")

    maximum = int(max(x.max(initial=0), y.max(initial=0)))
    if maximum > 10_000_000:
        raise ValueError("Label index is too large for a dense similarity vector")
    x, y = x.astype(np.intp).ravel(), y.astype(np.intp).ravel()
    length = maximum + 1
    intersection = np.bincount(x[x == y], minlength=length)[1:]
    total = (np.bincount(x, minlength=length) + np.bincount(y, minlength=length))[1:]
    denominator = total - (2 - coefficient) * intersection
    return np.divide(coefficient * intersection, denominator,
                     out=np.full(maximum, np.nan), where=denominator != 0).reshape(-1, 1)


def dice(first, second):
    """Return Sørensen–Dice overlap for equal-shaped masks or label images.

    Logical masks produce a scalar. Numeric label results use label
    indices beginning at 1. Missing labels give NaN.

    Example: dice([[True, True, False]], [[True, False, True]])
    """
    return _overlap(first, second, 2)


def jaccard(first, second):
    """Return intersection-over-union for equal-shaped masks or label images.

    Logical masks produce a scalar. Numeric label results use label
    indices beginning at 1. Missing labels give NaN.

    Example: jaccard([[True, True, False]], [[True, False, True]])
    """
    return _overlap(first, second, 1)


def labeloverlay(image, labels, *, colormap="kalkyl", transparency=0.5,
                 included_labels=None, color_assignment="auto", seed=None, return_colormap=False):
    """Blend selected segmentation labels over a grayscale or RGB image.

    Return uint8 RGB. Nonzero labels are selected by default. Pass a palette
    name or RGB rows. The optional return_colormap result lists colors in
    ascending order for displayed labels.

    Example: labeloverlay([[0, 0.25, 1]], [[0, 1, 1]], colormap=[[1, 0, 0]])
    """
    data = _image_matrix(image, planes=True, allowed=_CONVERSION_TYPES)
    mask = np.atleast_2d(_labels(labels))
    if (mask.shape != data.shape[:2] or data.ndim == 3 and data.shape[2] != 3
            or not np.isfinite(data).all()):
        raise ValueError("Label size must match the spatial size of a finite grayscale or RGB image")
    alpha = _real(transparency, "Transparency")
    if not 0 <= alpha <= 1:
        raise ValueError("Transparency must be between zero and one")
    if included_labels is None:
        selected = mask != 0
    else:
        choices = _vector(included_labels, "Included labels")
        if np.any((choices < 0) | (choices > mask.max(initial=0)) | (choices != np.floor(choices))):
            raise ValueError("Included labels must be integer indices in the image label range")
        selected = np.isin(mask, choices)
    values = np.clip(_normalized_intensities(data), 0, 1)
    rgb = np.repeat(values[..., None], 3, axis=2) if values.ndim == 2 else values.copy()
    codes, inverse = np.unique(mask[selected], return_inverse=True)
    if color_assignment == "auto":
        color_assignment = "shuffle" if isinstance(colormap, str) else "noshuffle"
    ranks = np.arange(1, len(codes) + 1).reshape(1, -1)
    palette = label2rgb(ranks, colormap, color_assignment=color_assignment,
                        OutputFormat="triplets", seed=seed) / 255
    rgb[selected] = alpha * rgb[selected] + (1 - alpha) * palette[inverse]
    result = _cast(rgb * 255, np.uint8)
    return (result, palette) if return_colormap else result
