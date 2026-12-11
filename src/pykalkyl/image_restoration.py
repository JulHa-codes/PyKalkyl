"""Image transforms, denoising utilities, and dense image statistics."""

from math import ceil, prod

import numpy as np

from .catalog import _integer
from .image import _RGB_TYPES, _image_array, _normalized_intensities, imgaussfilt
from .image_analysis import _binary_image, hsv2rgb, rgb2hsv
from .image_geometry import _cast_resampled, _image_matrix, _real
from .image_intensity import _from_unit_range


def _numeric(values, label, *, logical=False, complex_values=False):
    data = np.asarray(values)
    kinds = "iuf" + ("b" if logical else "") + ("c" if complex_values else "")
    if data.dtype.kind not in kinds:
        raise ValueError(f"{label} must be numeric" + (" or logical" if logical else ""))
    if data.dtype.kind == "c":
        return data.astype(np.complex64 if data.dtype == np.complex64 else np.complex128, copy=False)
    return data.astype(np.float32 if data.dtype == np.float32 else np.float64, copy=False)


def _dimensions(values, count=None):
    sizes = np.asarray(values)
    if sizes.ndim == 2 and 1 in sizes.shape:
        sizes = sizes.ravel()
    if sizes.ndim != 1 or not sizes.size or count is not None and len(sizes) != count:
        raise ValueError("Supply a vector of output or filter dimensions")
    return tuple(_integer(size, 1, "Dimension size") for size in sizes)


def _dct2_shape(matrix, shape_or_rows, columns):
    data = np.atleast_2d(_numeric(matrix, "Matrix", logical=True))
    if data.ndim != 2 or not data.size:
        raise ValueError("Supply a nonempty 2-D matrix")
    if columns is not None:
        shape_or_rows = (shape_or_rows, columns)
    shape = data.shape if shape_or_rows is None else _dimensions(shape_or_rows, 2)
    return data, shape


def dct2(matrix, shape_or_rows=None, columns=None):
    """Return an orthonormal 2-D DCT-II, with optional crop or zero padding.

    Pass [rows, columns] or separate row and column sizes.

    Example: dct2([[1, 1], [1, 1]])
    """
    from scipy.fft import dctn

    data, shape = _dct2_shape(matrix, shape_or_rows, columns)
    return dctn(data, s=shape, norm="ortho")


def idct2(matrix, shape_or_rows=None, columns=None):
    """Invert the orthonormal 2-D DCT-II with optional crop or zero padding.

    Example: idct2([[2, 0], [0, 0]])
    """
    from scipy.fft import idctn

    data, shape = _dct2_shape(matrix, shape_or_rows, columns)
    return idctn(data, s=shape, norm="ortho")


def dctmtx(size):
    """Return the orthonormal DCT-II basis as a square matrix.

    Apply D @ image @ D.T to a square image.

    Example: D = dctmtx(4)
    """
    from scipy.fft import dct

    return dct(np.eye(_integer(size, 1, "Matrix size")), axis=0, norm="ortho")


def _finite_array(values, label, *, complex_values=False):
    data = np.atleast_2d(_numeric(values, label, complex_values=complex_values))
    if not data.size or not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must be nonempty and finite")
    return data


def _pad_shape(data, output_size):
    shape = data.shape if output_size is None else _dimensions(output_size)
    if len(shape) < data.ndim:
        raise ValueError("Output dimensionality cannot be lower than input dimensionality")
    return data.reshape((*data.shape, *((1,) * (len(shape) - data.ndim)))), shape


def _real_if_roundoff(data, input_scale, shape):
    tolerance = np.finfo(data.real.dtype).eps * max(1, np.log2(prod(shape))) * input_scale
    return data.real if np.max(np.abs(data.imag)) <= tolerance else data


def psf2otf(psf, output_size=None):
    """Zero-pad and shift a real point-spread function before its N-D FFT.

    The sample at floor(size/2) in each axis is the zero-based origin.

    Example: psf2otf([[0, 1, 0]], [2, 4])
    """
    from scipy.fft import fftn

    kernel, shape = _pad_shape(_finite_array(psf, "PSF"), output_size)
    if any(size < old for old, size in zip(kernel.shape, shape)):
        raise ValueError("OTF size must contain the PSF")
    padded = np.pad(kernel, [(0, size - old) for old, size in zip(kernel.shape, shape)])
    shifted = np.roll(padded, tuple(-(length // 2) for length in kernel.shape), tuple(range(kernel.ndim)))
    return _real_if_roundoff(fftn(shifted), float(np.sum(np.abs(kernel), dtype=float)), shape)


def otf2psf(otf, output_size=None):
    """Invert an N-D optical transfer function and center the spatial kernel.

    An optional output size extracts the original centered support.

    Example: otf2psf([[1, 1, 1, 1]], [1, 3])
    """
    from scipy.fft import ifftn

    transfer, shape = _pad_shape(_finite_array(otf, "OTF", complex_values=True), output_size)
    if any(size > current for current, size in zip(transfer.shape, shape)):
        raise ValueError("PSF size cannot exceed OTF size")
    sequence = ifftn(transfer)
    sequence = np.roll(sequence, tuple(length // 2 for length in shape), tuple(range(sequence.ndim)))
    cropped = sequence[tuple(slice(0, length) for length in shape)]
    return _real_if_roundoff(cropped, float(np.max(np.abs(transfer))), transfer.shape)


def _intensity_image(image):
    data = np.atleast_2d(_image_array(image, _RGB_TYPES + (np.int16,)))
    if not data.size or not np.isfinite(data).all():
        raise ValueError("Image must be nonempty and finite")
    return data


def deconvwnr(image, psf, nsr=0):
    """Deblur by circular Wiener deconvolution with a scalar or spectral NSR.

    A zero noise-to-signal power ratio gives the inverse filter on
    frequencies where the PSF response is nonzero. The image class is
    retained. A lower-dimensional PSF acts independently on planes.

    Example: deconvwnr([[1, 2, 3]], [[1]])
    """
    from scipy.fft import fftn, ifftn

    data = _intensity_image(image)
    ratio = _numeric(nsr, "Noise-to-signal ratio")
    if ratio.ndim and ratio.shape != data.shape or not np.all(np.isfinite(ratio) & (ratio >= 0)):
        raise ValueError("Noise-to-signal ratio must be nonnegative and scalar or image shaped")
    transfer = psf2otf(psf, data.shape)
    power = np.abs(transfer)**2 + ratio
    numerator = np.conj(transfer) * fftn(data.astype(float))
    result = ifftn(np.divide(numerator, power, out=np.zeros_like(numerator), where=power > 0)).real
    return _cast_resampled(result, data.dtype)


def _noise_variance(value):
    variance = _numeric(value, "Variance")
    if not np.all(np.isfinite(variance) & (variance >= 0)):
        raise ValueError("Noise variance must be finite and nonnegative")
    return variance


def imnoise(image, noise_type, *parameters, seed=None):
    """Add Gaussian, local variance, Poisson, salt-and-pepper, or speckle noise.

    Intensities are clipped to the class range. A seed selects a repeatable
    NumPy generator. Gaussian options are mean and variance, salt and
    pepper takes density, and speckle takes the multiplicative variance.

    Example: imnoise([[0.2, 0.5]], 'gaussian', 0, 0.01, seed=7)
    """
    if not isinstance(noise_type, str):
        raise ValueError("Noise type must be a string")
    kind = noise_type.lower()
    maximum = {"gaussian": 2, "localvar": 2, "poisson": 0, "salt & pepper": 1, "speckle": 1}
    if kind not in maximum or len(parameters) > maximum[kind]:
        raise ValueError("Supply a supported noise type and its parameters")
    data = _intensity_image(image)
    if data.ndim != 2 or data.dtype == np.int16:
        raise ValueError("Supply a grayscale single, double, uint8, or uint16 image")
    random = np.random.default_rng(seed)
    values = np.clip(_normalized_intensities(data), 0, 1)
    match kind:
        case "gaussian":
            mean = 0 if not parameters else _real(parameters[0], "Noise mean")
            variance = 0.01 if len(parameters) < 2 else _real(_noise_variance(parameters[1]), "Variance")
            output = values + random.normal(mean, np.sqrt(variance), values.shape)
        case "localvar":
            if len(parameters) == 1:
                variance = _noise_variance(parameters[0])
                if variance.shape != values.shape:
                    raise ValueError("Local variance must match the image size")
            elif len(parameters) == 2:
                intensities = _numeric(parameters[0], "Intensity map").ravel()
                variances = _noise_variance(parameters[1]).ravel()
                if (len(intensities) < 2 or len(intensities) != len(variances)
                        or not np.isfinite(intensities).all() or np.any(np.diff(intensities) <= 0)
                        or intensities[0] < 0 or intensities[-1] > 1):
                    raise ValueError("Intensity map must be increasing in [0, 1] and match the variance vector")
                variance = np.interp(values, intensities, variances)
            else:
                raise ValueError("Supply local variances")
            output = values + random.normal(0, np.sqrt(variance), values.shape)
        case "poisson":
            scale = 1e12 if data.dtype == np.float64 else 1e6 if data.dtype == np.float32 else np.iinfo(data.dtype).max
            output = random.poisson(values * scale) / scale
        case "salt & pepper":
            density = 0.05 if not parameters else _real(parameters[0], "Noise density")
            if not 0 <= density <= 1:
                raise ValueError("Noise density must be between 0 and 1")
            sample = random.random(values.shape)
            output = np.where(sample < density / 2, 0, np.where(sample >= 1 - density / 2, 1, values))
        case "speckle":
            variance = 0.05 if not parameters else _real(_noise_variance(parameters[0]), "Variance")
            bound = np.sqrt(3 * variance)
            output = values * (1 + random.uniform(-bound, bound, values.shape))
    return _from_unit_range(np.clip(output, 0, 1), data.dtype)


def imflatfield(image, sigma, mask=None, *, filter_size=None):
    """Correct multiplicative shading using Gaussian smoothing.

    Supports grayscale or HSV-value correction of RGB. A mask restricts
    the output correction to selected pixels. Images retain their class.

    Example: imflatfield([[0.2, 0.4, 0.8]], 1)
    """
    data = _image_matrix(image, planes=True, allowed=_RGB_TYPES)
    rgb = data.ndim == 3
    if not data.size or not np.isfinite(data).all() or rgb and data.shape[2] != 3:
        raise ValueError("Supply a nonempty finite grayscale or RGB image")
    values = _normalized_intensities(data)
    hsv = rgb2hsv(values) if rgb else None
    intensity = hsv[..., 2] if rgb else values
    selected = np.ones(intensity.shape, dtype=bool) if mask is None else _binary_image(mask, volume=False)
    if selected.shape != intensity.shape:
        raise ValueError("Mask must match the spatial size of the image")
    if not selected.any():
        return data.copy()
    shading = imgaussfilt(intensity, sigma, filter_size=filter_size)
    correction = np.divide(intensity * np.mean(shading[selected]), shading,
                           out=intensity.copy(), where=shading != 0)
    if rgb:
        hsv[..., 2] = np.clip(correction, 0, 1)
        correction = hsv2rgb(hsv)
    output = data.copy()
    output[selected] = _from_unit_range(correction[selected], data.dtype)
    return output


def mean2(matrix):
    """Return one mean across all elements of a real numeric or logical array.

    Example: mean2([[1, 2], [3, 4]])
    """
    data = _numeric(matrix, "Array", logical=True)
    return np.mean(data) if data.size else data.dtype.type(np.nan)


def std2(matrix):
    """Return the sample standard deviation over all array elements.

    Example: std2([[1, 3]])
    """
    data = _numeric(matrix, "Array", logical=True)
    if data.size <= 1:
        return data.dtype.type(0 if data.size and np.isfinite(data.item()) else np.nan)
    return np.std(data, ddof=1)


def corr2(first, second):
    """Return the Pearson coefficient of two equally sized real arrays.

    Example: corr2([[1, 2], [3, 4]], [[3, 5], [7, 9]])
    """
    left, right = (_numeric(values, "Array", logical=True) for values in (first, second))
    if left.shape != right.shape:
        raise ValueError("Input arrays must have the same size")
    dtype = np.result_type(left.dtype, right.dtype)
    if left.size < 2:
        return dtype.type(np.nan)
    a = left.ravel().astype(float) - np.mean(left, dtype=float)
    b = right.ravel().astype(float) - np.mean(right, dtype=float)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return dtype.type(np.clip((a @ b) / norm, -1, 1) if norm else np.nan)


def _derivative_kernel(kind, axis):
    xy = np.array([[1, 3, 1], [3, 6, 3], [1, 3, 1]]) if kind == "sobel" else np.ones((3, 3))
    return np.moveaxis(xy[..., None] * [-1, 0, 1], -1, axis)


def _three_values(value, label):
    if np.ndim(value) == 0:
        return np.full(3, _real(value, label))
    values = np.asarray(value)
    if values.size != 3 or values.ndim > 2 or values.ndim == 2 and 1 not in values.shape:
        raise ValueError(f"{label} must specify a scalar or three values")
    return np.array([_real(item, label) for item in values.ravel()])


def fspecial3(kind, size=None, parameter=None):
    """Build a 3-D averaging, Gaussian, LoG, Laplacian, Sobel or Prewitt kernel.

    Sizes and Gaussian deviations follow row, column, plane order.
    The Laplacian currently uses the standard six-neighbor stencil.
    For Sobel and Prewitt, pass the direction 'X', 'Y', or 'Z'.

    Example: fspecial3('gaussian', [3, 3, 1], 1)
    """
    if not isinstance(kind, str):
        raise ValueError("Filter type must be a string")
    kind = kind.lower()
    if kind in ("sobel", "prewitt"):
        axes = {"X": 1, "Y": 0, "Z": 2}
        direction = "X" if size is None else size
        if not isinstance(direction, str) or direction.upper() not in axes or parameter is not None:
            raise ValueError("Direction must be 'X', 'Y', or 'Z'")
        return _derivative_kernel(kind, axes[direction.upper()]).astype(float)
    if kind == "laplacian":
        if any(value is not None and _real(value, "Laplacian shape") != 0 for value in (size, parameter)):
            raise ValueError("The six-neighbor Laplacian uses zero shape parameters")
        kernel = np.zeros((3, 3, 3))
        for axis in range(3):
            index = [1, 1, 1]
            for offset in (0, 2):
                index[axis] = offset
                kernel[tuple(index)] = 1
        kernel[1, 1, 1] = -6
        return kernel
    if kind not in ("average", "gaussian", "log"):
        raise ValueError("Unsupported 3-D filter type")
    sigma = _three_values(1 if parameter is None else parameter, "Standard deviation")
    if np.any(sigma <= 0) or kind == "average" and parameter is not None:
        raise ValueError("Gaussian standard deviation must be positive")
    if size is not None and not np.size(size) and kind != "average":
        shape = tuple(2 * ceil(2 * value) + 1 for value in sigma)
    else:
        shape = _dimensions(_three_values(5 if size is None else size, "Filter size"), 3)
    if kind == "average":
        return np.full(shape, 1 / prod(shape))
    grids = np.ogrid[tuple(slice(length) for length in shape)]
    squared = [((grid - (length - 1) / 2) / deviation)**2
               for grid, length, deviation in zip(grids, shape, sigma)]
    exponent = -0.5 * sum(squared)
    kernel = np.exp(exponent - exponent.max())
    kernel /= kernel.sum()
    if kind == "log":
        kernel *= sum((coordinate - 1) / deviation**2 for coordinate, deviation in zip(squared, sigma))
        kernel -= kernel.mean()
    return kernel


def edgetaper(image, psf):
    """Blend an image with its circular blur near edges before deconvolution.

    Weights use the normalized autocorrelation of the PSF projected onto
    each axis. PSF size may be at most half the image size per dimension.

    Example: edgetaper([[1, 1, 1, 0, 0, 0]], [[0.25, 0.5, 0.25]])
    """
    from scipy.fft import fftn, ifftn
    from scipy.signal import correlate

    data = _intensity_image(image)
    kernel, _ = _pad_shape(_finite_array(psf, "PSF"), data.shape)
    if any(k > 1 and k > n // 2 for k, n in zip(kernel.shape, data.shape)) or kernel.sum() <= 0:
        raise ValueError("Supply a PSF with positive total mass and half-image support or smaller")
    kernel = kernel / kernel.sum()
    alpha = np.ones(data.shape)
    for axis, length in enumerate(data.shape):
        if kernel.shape[axis] == 1:
            continue
        profile = kernel.sum(axis=tuple(index for index in range(data.ndim) if index != axis))
        autocorrelation = correlate(profile, profile, mode="full")[len(profile) - 1:]
        indices = np.arange(length)
        distance = np.minimum(indices, length - 1 - indices)
        weights = 1 - np.interp(distance, np.arange(autocorrelation.size), autocorrelation, right=0) / autocorrelation[0]
        alpha *= weights.reshape(tuple(length if index == axis else 1 for index in range(data.ndim)))
    blurred = ifftn(fftn(data.astype(float)) * psf2otf(kernel, data.shape)).real
    return _cast_resampled(alpha * data + (1 - alpha) * blurred, data.dtype)
