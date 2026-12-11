"""Resampling, cropping, and neighborhood filters for dense images."""

from math import ceil, cos, radians, sin

import numpy as np

from .catalog import _integer
from .image import _INTENSITY_TYPES, _PADDING_MODES, _image_array, _restore_class


_IMAGE_TYPES = _INTENSITY_TYPES + (np.bool_,)
_GEOMETRY_TYPES = _IMAGE_TYPES + (np.int64, np.uint64)
_KERNELS = {"nearest": 1, "bilinear": 2, "bicubic": 4}


def _real(value, label):
    data = np.asarray(value)
    if data.ndim or data.dtype.kind not in "iuf" or not np.isfinite(data):
        raise ValueError(f"{label} must be a finite real scalar")
    return float(data)


def _image_matrix(image, *, planes=False, allowed=_IMAGE_TYPES):
    data = np.atleast_2d(_image_array(image, allowed))
    if data.ndim != 2 and not (planes and data.ndim == 3):
        raise ValueError("Supply a 2-D grayscale or binary image" + (" or a multichannel image" if planes else ""))
    return data


def _cast_resampled(data, dtype):
    if dtype.kind == "b":
        return data >= 0.5
    if dtype.type not in (np.int64, np.uint64):
        return _restore_class(data, dtype)
    limits = np.iinfo(dtype)
    magnitude = np.abs(data)
    nearest = np.floor(magnitude)
    nearest += magnitude - nearest >= 0.5
    np.copysign(nearest, data, out=nearest)
    low = nearest <= float(limits.min)
    high = nearest >= float(limits.max)
    result = np.where(low | high, 0, nearest).astype(dtype)
    result[low], result[high] = limits.min, limits.max
    return result


def _interpolation(method):
    if not isinstance(method, str) or method.lower() not in _KERNELS:
        raise ValueError("Method must be 'nearest', 'bilinear' or 'bicubic'")
    return method.lower()


def _kernel(distance, method):
    if method == "nearest":
        return (-0.5 <= distance) & (distance < 0.5)
    distance = np.abs(distance)
    if method == "bilinear":
        return np.maximum(1 - distance, 0)
    return np.select(
        (distance <= 1, distance < 2),
        ((1.5 * distance - 2.5) * distance**2 + 1,
         ((-0.5 * distance + 2.5) * distance - 4) * distance + 2),
    )


def _resample_axis(data, axis, length, scale, method, antialiasing):
    if length == data.shape[axis] and scale == 1:
        return data
    data = np.moveaxis(data, axis, 0)
    if data.shape[0] == 1:
        return np.moveaxis(np.repeat(data, length, axis=0), 0, axis)
    coordinates = (np.arange(length, dtype=np.float64) + 0.5) / scale - 0.5
    if method == "nearest" and not antialiasing:
        indices = np.floor(coordinates + 0.5).astype(np.intp)
        result = data[np.clip(indices, 0, data.shape[0] - 1)]
        return np.moveaxis(result, 0, axis)

    shrink = scale if antialiasing and scale < 1 else 1
    width = _KERNELS[method] / shrink
    starts = np.floor(coordinates - width / 2).astype(np.intp)
    result = np.zeros((length, *data.shape[1:]), dtype=np.float64)
    total = np.zeros(length)
    shape = (length,) + (1,) * (data.ndim - 1)
    # Half-sample symmetry repeats the edge pixel before reflecting.
    for offset in range(1 + ceil(width)):
        index = starts + offset
        weight = _kernel((coordinates - index) * shrink, method)
        valid = weight != 0
        if not valid.any():
            continue
        folded = index[valid] % (2 * data.shape[0])
        index = np.minimum(folded, 2 * data.shape[0] - 1 - folded)
        factors = weight[valid].reshape((-1,) + (1,) * (data.ndim - 1))
        result[valid] += data[index] * factors
        total += weight
    return np.moveaxis(result / total.reshape(shape), 0, axis)


def _resized_shape(shape, scale_or_size):
    quantity = np.asarray(scale_or_size, dtype=object)
    if quantity.ndim == 0:
        scale = _real(scale_or_size, "Scale")
        if scale <= 0:
            raise ValueError("Scale must be positive")
        return tuple(ceil(n * scale) for n in shape), (scale, scale)
    if quantity.size != 2 or quantity.ndim > 2 or (quantity.ndim == 2 and 1 not in quantity.shape):
        raise ValueError("Size must specify [rows, columns]")
    dimensions = list(quantity.ravel())
    inferred = [index for index, value in enumerate(dimensions)
                if value is None or isinstance(value, (float, np.floating)) and np.isnan(value)]
    if len(inferred) > 1:
        raise ValueError("Only one output dimension can be inferred")
    fixed = [axis for axis in range(2) if axis not in inferred]
    for axis in fixed:
        dimensions[axis] = _integer(dimensions[axis], 1, "Output size")
    if inferred:
        axis = inferred[0]
        other = 1 - axis
        dimensions[axis] = ceil(shape[axis] * dimensions[other] / shape[other])
    return tuple(dimensions), tuple(n / old for n, old in zip(dimensions, shape))


def imresize(image, scale_or_size, method=None, *, antialiasing=None):
    """Resize a nonempty grayscale, binary, or multichannel image on the CPU.

    Specify a positive scale or [rows, columns]. One size can be None or
    NaN to preserve the aspect ratio. Sizes obtained from a scale round
    up. Interpolation is bicubic by default and nearest for logical input.
    'nearest', 'bilinear', and 'bicubic' are supported. Shrinking with
    non-nearest methods uses antialiasing unless antialiasing=False.
    The result retains the input dtype.

    Example: imresize([[1, 2], [3, 4]], [4, 4], 'nearest')
    """
    data = _image_matrix(image, planes=True, allowed=_GEOMETRY_TYPES)
    if not data.size:
        raise ValueError("Image must not be empty")
    source = data
    if method is None:
        method = "nearest" if data.dtype.kind == "b" else "bicubic"
    method = _interpolation(method)
    if antialiasing is None:
        antialiasing = method != "nearest"
    if not isinstance(antialiasing, (bool, np.bool_)):
        raise ValueError("antialiasing must be boolean")
    dimensions, scales = _resized_shape(data.shape[:2], scale_or_size)
    for axis in sorted(range(2), key=scales.__getitem__):
        data = _resample_axis(data, axis, dimensions[axis], scales[axis], method, antialiasing)
    if data.dtype == source.dtype:
        return data.copy() if data is source else data
    return _cast_resampled(data, source.dtype)


def imrotate(image, angle, method="nearest", bbox="loose", *, fill_values=0):
    """Rotate an image counterclockwise about its center by an angle in degrees.

    Choose 'nearest', 'bilinear' or 'bicubic' interpolation. 'loose'
    fits the rotated image and 'crop' keeps its original spatial size.
    A scalar fill_values sets the value outside the original image.
    The result retains the input dtype.

    Example: imrotate([[1, 2, 3], [4, 5, 6]], 90)
    """
    data = _image_matrix(image, planes=True, allowed=_GEOMETRY_TYPES)
    if not data.size:
        raise ValueError("Image must not be empty")
    angle = _real(angle, "Angle") % 360
    method = _interpolation(method)
    if not isinstance(bbox, str) or bbox.lower() not in ("loose", "crop"):
        raise ValueError("bbox must be 'loose' or 'crop'")
    fill = float(fill_values) if isinstance(fill_values, (bool, np.bool_)) else _real(fill_values, "Fill value")
    bbox = bbox.lower()
    if angle % 90 == 0 and (bbox == "loose" or angle % 180 == 0 or data.shape[0] == data.shape[1]):
        return np.rot90(data, int(angle // 90), axes=(0, 1)).copy()

    rows, columns = data.shape[:2]
    slope, diagonal = sin(radians(angle)), cos(radians(angle))
    if angle % 90 == 0:
        slope, diagonal = round(slope), round(diagonal)
    if bbox == "loose":
        out_rows = ceil(abs(diagonal) * rows + abs(slope) * columns)
        out_columns = ceil(abs(slope) * rows + abs(diagonal) * columns)
    else:
        out_rows, out_columns = rows, columns

    y = (np.arange(out_rows, dtype=np.float64) - (out_rows - 1) / 2)[:, np.newaxis]
    x = np.arange(out_columns, dtype=np.float64) - (out_columns - 1) / 2
    in_y = diagonal * y + slope * x + (rows - 1) / 2
    in_x = -slope * y + diagonal * x + (columns - 1) / 2
    if method == "nearest":
        row = np.floor(in_y + 0.5).astype(np.intp)
        col = np.floor(in_x + 0.5).astype(np.intp)
        fill = _cast_resampled(np.array([fill]), data.dtype).item()
        result = np.full((out_rows, out_columns, *data.shape[2:]), fill, dtype=data.dtype)
        valid = (0 <= row) & (row < rows) & (0 <= col) & (col < columns)
        result[valid] = data[row[valid], col[valid]]
        return result
    else:
        result = np.full((out_rows, out_columns, *data.shape[2:]), fill)
        offsets = (0, 1) if method == "bilinear" else (-1, 0, 1, 2)
        y0 = np.floor(in_y).astype(np.intp)
        x0 = np.floor(in_x).astype(np.intp)
        for y_offset in offsets:
            row = y0 + y_offset
            row_weight = _kernel(in_y - row, method)
            for x_offset in offsets:
                col = x0 + x_offset
                weight = row_weight * _kernel(in_x - col, method)
                valid = (0 <= row) & (row < rows) & (0 <= col) & (col < columns) & (weight != 0)
                factor = weight[valid].reshape((-1,) + (1,) * (data.ndim - 2))
                result[valid] += factor * (data[row[valid], col[valid]] - fill)

    return _cast_resampled(result, data.dtype)


def imcrop(image, rectangle):
    """Crop with [x, y, width, height] in 1-based intrinsic image coordinates.

    The rectangle uses inclusive endpoints, so integer coordinates
    produce up to width+1 columns and height+1 rows. Fractional endpoints
    round to the nearest pixel and bounds clip to the image.

    Example: imcrop([[1, 2, 3], [4, 5, 6]], [2, 1, 1, 1])
    """
    data = _image_matrix(image, planes=True, allowed=_GEOMETRY_TYPES)
    rect = np.asarray(rectangle)
    if rect.size != 4 or rect.ndim > 2 or rect.ndim == 2 and 1 not in rect.shape:
        raise ValueError("Supply a rectangle [x, y, width, height]")
    x, y, width, height = (_real(item, "Rectangle value") for item in rect.ravel())
    if min(width, height) < 0:
        raise ValueError("Rectangle width and height must be nonnegative")
    col_start, row_start = max(0, int(np.floor(x + 0.5)) - 1), max(0, int(np.floor(y + 0.5)) - 1)
    col_end, row_end = max(0, int(np.floor(x + width + 0.5))), max(0, int(np.floor(y + height + 0.5)))
    return data[row_start:row_end, col_start:col_end].copy()


def _padding(padding):
    if isinstance(padding, str) and padding.lower() in _PADDING_MODES:
        return _PADDING_MODES[padding.lower()], 0
    return "constant", _real(padding, "Padding")


def imfilter(image, kernel, *options, padding=0, output_size="same", operation="corr"):
    """Filter a dense image using an N-D real kernel anchored at floor((size+1)/2).

    Apply correlation ('corr') or convolution ('conv') with 'same' or
    'full' output. Use 'replicate', 'symmetric', 'circular' or scalar
    padding. Options can be supplied positionally, in any order, or as
    keywords. A 2-D kernel filters each plane of a multichannel image.
    Numeric class is retained with rounding and saturation for integers.

    Example: imfilter([[1, 2, 3]], [[1, 0, -1]], 'replicate')
    """
    from scipy.ndimage import correlate

    data = np.atleast_2d(_image_array(image, _IMAGE_TYPES))
    weights = np.atleast_2d(np.asarray(kernel))
    if weights.dtype.kind not in "iuf" or not weights.size or not np.all(np.isfinite(weights)):
        raise ValueError("Kernel must be a nonempty, finite real array")
    if weights.ndim > data.ndim:
        raise ValueError("Kernel cannot have more dimensions than image")
    for option in options:
        key = option.lower() if isinstance(option, str) else None
        if key in ("corr", "conv"):
            operation = key
        elif key in ("same", "full"):
            output_size = key
        else:
            padding = option
    if not isinstance(operation, str) or operation.lower() not in ("corr", "conv"):
        raise ValueError("operation must be 'corr' or 'conv'")
    if not isinstance(output_size, str) or output_size.lower() not in ("same", "full"):
        raise ValueError("output_size must be 'same' or 'full'")
    mode, constant = _padding(padding)
    if not data.size:
        return data.copy()
    weights = weights.reshape(weights.shape + (1,) * (data.ndim - weights.ndim))
    centers = tuple((length - 1) // 2 for length in weights.shape)
    if operation.lower() == "conv":
        weights = np.flip(weights)
        centers = tuple(length - 1 - center for length, center in zip(weights.shape, centers))
    origin = tuple(center - length // 2 for length, center in zip(weights.shape, centers))
    working = data.astype(np.float64, copy=False)
    if output_size.lower() == "full":
        np_mode = {"nearest": "edge", "reflect": "symmetric"}.get(mode, mode)
        pad_args = {"constant_values": constant} if mode == "constant" else {}
        working = np.pad(working,
                         tuple((length - 1, length - 1) for length in weights.shape),
                         mode=np_mode, **pad_args)
        bounds = tuple(slice(center, center + extent + length - 1)
                       for center, extent, length in zip(centers, data.shape, weights.shape))
        result = correlate(working, weights, mode="constant", origin=origin)[bounds]
    else:
        result = correlate(working, weights, mode=mode, cval=constant, origin=origin)
    if data.dtype.kind == "b":
        return result >= 0.5
    return _restore_class(result, data.dtype)


def medfilt2(image, neighborhood=(3, 3), padding="zeros"):
    """Median-filter a dense 2-D grayscale or binary image.

    Supply the [rows, columns] of the window and 'zeros', 'symmetric'
    or 'indexed' padding. Even window counts average both middle values
    and discard the fractional part for integer and logical input.

    Example: medfilt2([[1, 8, 2], [3, 9, 4]], [1, 3], 'symmetric')
    """
    from scipy.ndimage import rank_filter

    data = _image_matrix(image)
    window = np.asarray(neighborhood)
    if window.shape not in ((2,), (1, 2), (2, 1)):
        raise ValueError("Neighborhood must specify [rows, columns]")
    sizes = tuple(_integer(item, 1, "Neighborhood size") for item in window.ravel())
    count = sizes[0] * sizes[1]
    if not isinstance(padding, str) or padding.lower() not in ("zeros", "symmetric", "indexed"):
        raise ValueError("Padding must be 'zeros', 'symmetric' or 'indexed'")
    padding = padding.lower()
    mode = "reflect" if padding == "symmetric" else "constant"
    constant = 1 if padding == "indexed" and data.dtype == np.float64 else 0
    if not data.size:
        return data.copy()
    origin = tuple(-1 if length % 2 == 0 else 0 for length in sizes)
    opts = {"size": sizes, "mode": mode, "cval": constant, "origin": origin}
    upper = rank_filter(data, count // 2, **opts)
    if count % 2:
        return upper
    lower = rank_filter(data, count // 2 - 1, **opts)
    result = lower.astype(np.float64) * 0.5 + upper.astype(np.float64) * 0.5
    if data.dtype.kind in "biu":
        result = np.trunc(result)
    return result.astype(data.dtype)
