"""Padding, intensity remapping, and indexed color for dense images."""

from math import ceil, floor

import numpy as np

from .catalog import _integer
from .image import (_CONVERSION_TYPES, _INTENSITY_TYPES, _RGB_TYPES, _RGB_WEIGHTS,
                    _image_array, _intensity_limits, _normalized_intensities,
                    _require_unit_range)
from .image_geometry import _GEOMETRY_TYPES, _image_matrix


_PAD_MODES = {"replicate": "edge", "symmetric": "symmetric", "circular": "wrap"}
_DIRECTIONS = {"both", "pre", "post"}


def _vector(value, label):
    data = np.asarray(value)
    if (data.ndim > 2 or data.ndim == 2 and data.size and 1 not in data.shape
            or data.dtype.kind not in "iuf" or not np.all(np.isfinite(data))):
        raise ValueError(f"{label} must be a finite real vector")
    return data.ravel()


def _pad_value(value, dtype):
    scalar = np.asarray(value)
    if scalar.ndim or scalar.dtype.kind not in "biufc":
        raise ValueError("Constant padding must be a numeric scalar")
    if dtype.kind != "c" and scalar.dtype.kind == "c":
        raise ValueError("A real array requires a real padding value")
    if dtype.kind in "iu":
        low, high = _intensity_limits(dtype)
        if scalar.dtype.kind == "f":
            magnitude = abs(scalar.item())
            if not np.isfinite(magnitude):
                raise ValueError("Integer padding requires a finite value")
            whole = floor(magnitude)
            value = whole + (magnitude - whole >= 0.5)
            if scalar < 0:
                value = -value
        else:
            value = int(scalar)
        return max(low, min(high, value))
    return scalar.item()


def padarray(A, padsize, padval=0, direction="both"):
    """Pad a dense numeric or logical array along the specified dimensions.

    Pads both sides by default. Choose 'pre' or 'post' for one side and
    a constant, 'replicate', 'symmetric' or 'circular' for the fill.
    A flat vector describes one row. The output preserves the array class.

    Example: padarray([[1, 2], [3, 4]], [1, 0], 'replicate', 'pre')
    """
    data = np.atleast_2d(_image_array(A, _GEOMETRY_TYPES + (np.complex64, np.complex128)))
    sizes = tuple(_integer(size, 0, "Padding size") for size in _vector(padsize, "padsize"))
    if len(sizes) > data.ndim:
        data = data.reshape(data.shape + (1,) * (len(sizes) - data.ndim))
    sizes += (0,) * (data.ndim - len(sizes))
    if isinstance(padval, str) and padval.lower() in _DIRECTIONS and direction == "both":
        direction, padval = padval, 0
    if not isinstance(direction, str) or direction.lower() not in _DIRECTIONS:
        raise ValueError("Direction must be 'both', 'pre' or 'post'")
    direction = direction.lower()
    widths = tuple((0 if direction == "post" else n, 0 if direction == "pre" else n) for n in sizes)
    if isinstance(padval, str):
        if padval.lower() not in _PAD_MODES:
            raise ValueError("Use a constant, 'replicate', 'symmetric' or 'circular'")
        return np.pad(data, widths, mode=_PAD_MODES[padval.lower()])
    return np.pad(data, widths, mode="constant", constant_values=_pad_value(padval, data.dtype))


def mat2gray(A, limits=None):
    """Scale a finite real matrix to a double image in [0, 1].

    Use the data minimum and maximum by default or specify [black, white].
    Values past either limit are clipped. Coincident limits clip directly
    to [0, 1].

    Example: mat2gray([[-2, 0, 4]], [-2, 2])
    """
    data = _image_matrix(A, allowed=_GEOMETRY_TYPES).astype(np.float64, copy=False)
    if not np.all(np.isfinite(data)):
        raise ValueError("Input matrix must be finite")
    if limits is None:
        if not data.size:
            return data.copy()
        lower, upper = float(data.min()), float(data.max())
    else:
        values = _vector(limits, "Limits")
        if values.size != 2:
            raise ValueError("Supply [black, white] limits")
        lower, upper = map(float, values)
    if lower > upper:
        raise ValueError("The black limit must be at most the white limit")
    if lower == upper:
        return np.clip(data, 0, 1)
    clipped = np.clip(data, lower, upper)
    if upper - lower == np.inf:
        return (clipped / 2 - lower / 2) / (upper / 2 - lower / 2)
    return (clipped - lower) / (upper - lower)


def _contrast_image(image):
    data = _image_matrix(image, planes=True, allowed=_RGB_TYPES + (np.int16,))
    if data.ndim == 3 and data.shape[-1] != 3:
        raise ValueError("Supply a grayscale image or an RGB image with three channels")
    if not np.all(np.isfinite(data)):
        raise ValueError("Image intensities must be finite")
    return data


def stretchlim(image, tol=0.01):
    """Return a column of normalized lower and upper contrast limits per channel.

    Use a scalar tol to saturate the same fraction at each end or supply
    [low_fraction, high_fraction] as cumulative fractions. Zero selects
    the exact class-normalized extrema. Coincident limits fall back to [0, 1].

    Example: stretchlim([[0.2, 0.3, 0.5, 0.6]], 0)
    """
    data = _contrast_image(image)
    values = _vector(tol, "Tolerance")
    if values.size == 1:
        low, high = values[0], 1 - values[0]
    elif values.size == 2:
        low, high = values
    else:
        raise ValueError("Tolerance must be a scalar or a two-element vector")
    if not 0 <= low <= 1 or not 0 <= high <= 1:
        raise ValueError("Tolerance values must be between 0 and 1")
    channels = data.shape[-1] if data.ndim == 3 else 1
    pixels = np.clip(_normalized_intensities(data).reshape(-1, channels), 0, 1)
    if not pixels.size or low >= high:
        return np.broadcast_to([[0.0], [1.0]], (2, channels)).copy()
    lower = min(pixels.shape[0] - 1, floor(pixels.shape[0] * low))
    upper = max(0, ceil(pixels.shape[0] * high) - 1)
    indices = np.partition(pixels, (lower, upper), axis=0)[[lower, upper]]
    indices[:, indices[0] >= indices[1]] = np.array([[0.0], [1.0]])
    return indices


def _channel_limits(value, label, rgb):
    values = np.asarray(value)
    if values.ndim <= 2 and values.size == 2:
        values = values.reshape(2, 1) if rgb else values.ravel()
    elif not rgb or values.shape != (2, 3):
        raise ValueError(f"{label} must be [low, high] or a 2-by-3 RGB limits array")
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{label} must contain real limits")
    _require_unit_range(values, label)
    return values.astype(np.float64, copy=False)


def _from_unit_range(values, dtype):
    if dtype.kind in "iu":
        low, high = _intensity_limits(dtype)
        return (_quantized(values, high - low + 1) + low).astype(dtype)
    return values.astype(dtype, copy=False)


def imadjust(image, in_range=None, out_range=None, gamma=1):
    """Remap grayscale images, RGB images, or RGB colormaps with a gamma curve.

    With no ranges, stretch the contrast using the bottom and top 1%.
    Explicit endpoints use normalized [low, high] pairs. For RGB, pass
    2-by-3 endpoint arrays or three nonnegative gamma values for per-channel
    adjustment. Use [] to request [0, 1] for an explicitly empty range.

    Example: imadjust([[0.0, 0.4, 0.6, 1.0]], [0.2, 0.8], [], 2)
    """
    data = _contrast_image(image)
    if in_range is None:
        in_range = stretchlim(data) if out_range is None else (0, 1)
    elif np.size(in_range) == 0:
        in_range = (0, 1)
    if out_range is None or np.size(out_range) == 0:
        out_range = (0, 1)
    channels = data.ndim == 3
    if data.ndim == 2 and data.shape[1] == 3 and data.dtype.kind == "f":
        channels = (np.shape(in_range) == (2, 3) or np.shape(out_range) == (2, 3)
                    or np.size(gamma) == 3)
    low, high = _channel_limits(in_range, "Input limits", channels)
    out_low, out_high = _channel_limits(out_range, "Output limits", channels)
    if np.any(high <= low):
        raise ValueError("Input high limits must be above the low limits")
    powers = _vector(gamma, "Gamma")
    if powers.size not in ((1, 3) if channels else (1,)) or np.any(powers < 0):
        raise ValueError("Gamma must be a nonnegative scalar or one value per RGB channel")
    clipped = np.clip(_normalized_intensities(data), low, high)
    normalized = (clipped - low) / (high - low)
    curve = np.where(normalized == 0, 0, normalized**powers)
    mapped = out_low + (out_high - out_low) * curve
    return _from_unit_range(np.clip(mapped, 0, 1), data.dtype)


def _quantized(values, levels):
    scaled = np.clip(values, 0, 1) * (levels - 1)
    whole = scaled.astype(np.intp)
    return whole + (scaled - whole >= 0.5)


def histeq(image, target=64, *, return_transform=False):
    """Equalize a dense grayscale image against a flat or supplied histogram.

    Set target to the number of output levels or a vector of nonnegative
    counts with positive total. The output preserves the input class.
    return_transform=True also returns the 256-bin normalized lookup table.

    Example: adjusted, transform = histeq([[0.0, 0.1, 0.2, 0.4]], 4, return_transform=True)
    """
    data = _image_array(image, _RGB_TYPES + (np.int16,))
    if not np.all(np.isfinite(data)):
        raise ValueError("Image intensities must be finite")
    if np.ndim(target) == 0:
        levels = _integer(target, 1, "Target histogram size")
        cumulative_target = np.arange(1, levels + 1) / levels
    else:
        counts = _vector(target, "Target histogram").astype(np.float64)
        if not counts.size or np.any(counts < 0) or not np.any(counts):
            raise ValueError("Target histogram must have nonnegative counts with positive total")
        cumulative_target = np.cumsum(counts / counts.max())
        cumulative_target /= cumulative_target[-1]
        levels = counts.size
    bins = _quantized(_normalized_intensities(data), 256)
    if bins.size:
        counts = np.bincount(bins.ravel(), minlength=256) / bins.size
        cumulative = np.cumsum(counts)
        below = np.searchsorted(cumulative_target, cumulative, side="right") - 1
        above = np.minimum(below + 1, levels - 1)
        below = np.maximum(below, 0)
        above_error = cumulative_target[above] - cumulative
        use_above = (above_error < cumulative - cumulative_target[below]) & (above_error <= counts / 2)
        transform = np.where(use_above, above, below) / max(levels - 1, 1)
    else:
        transform = np.linspace(0, 1, 256)
    result = _from_unit_range(transform[bins], data.dtype)
    return (result[()], transform.reshape(1, -1)) if return_transform else result[()]


def imcomplement(image):
    """Complement a logical image or reverse the grayscale or RGB class range.

    Logical values are inverted and floating point values become 1 - I.
    Integer output has the same class and keeps its full intensity range.

    Example: imcomplement(array([[0, 128, 255]], dtype='uint8'))
    """
    data = _image_array(image, _INTENSITY_TYPES + (np.bool_,))
    if data.dtype.kind in "bi":
        return np.invert(data)
    _, high = _intensity_limits(data.dtype)
    return np.subtract(high, data, dtype=data.dtype)


def _convert_image(image, dtype, mode):
    data = _image_array(image, _CONVERSION_TYPES)
    if mode is None:
        if dtype.kind == "f":
            values = _normalized_intensities(data) if data.dtype.kind in "iu" else data
            return values.astype(dtype, copy=False)[()]
        if data.dtype.kind == "f":
            _require_unit_range(data, "Image intensities")
        return _from_unit_range(_normalized_intensities(data), dtype)[()]
    if not isinstance(mode, str) or mode.lower() != "indexed":
        raise ValueError("Image conversion mode must be 'indexed'")
    if data.dtype.type not in (np.uint8, np.uint16, np.float64, np.bool_):
        raise ValueError("Indexed images must be uint8, uint16, double or logical")
    values = data.astype(np.float64)
    if data.dtype.kind == "f" and (not np.all(np.isfinite(values))
                                 or not np.all((values >= 1) & (values == np.floor(values)))):
        raise ValueError("Floating indexed values must be positive integers")
    if dtype.kind == "f":
        if data.dtype.kind == "u":
            values += 1
    else:
        if data.dtype.kind == "f":
            values -= 1
        if values.size and values.max() > np.iinfo(dtype).max:
            raise ValueError("Value falls outside the range of the output class")
    return values.astype(dtype)[()]


def im2uint8(image, mode=None):
    """Convert a grayscale, RGB or logical image to 8-bit unsigned intensity.

    Scale the full input class range to [0, 255]. The 'indexed' mode
    preserves existing integer offsets and shifts one-based double indices.

    Example: im2uint8([[0.0, 0.5, 1.0]])
    """
    return _convert_image(image, np.dtype(np.uint8), mode)


def im2uint16(image, mode=None):
    """Convert a grayscale, RGB or logical image to 16-bit unsigned intensity.

    Scale the full input class range to [0, 65535]. Use 'indexed' for
    color-table offsets with no intensity scaling.

    Example: im2uint16(array([[0, 128, 255]], dtype='uint8'))
    """
    return _convert_image(image, np.dtype(np.uint16), mode)


def im2single(image, mode=None):
    """Convert image intensities to single precision.

    Floating inputs preserve their values, and integer intensities span
    [0, 1]. Use 'indexed' to convert zero-based integer offsets to one-based
    single precision indices.

    Example: im2single(array([[0, 32768, 65535]], dtype='uint16'))
    """
    return _convert_image(image, np.dtype(np.float32), mode)


def gray2ind(image, colors=None):
    """Convert grayscale or logical intensities to a zero-based indexed image.

    Return (index, colormap). Use 64 gray levels by default or 2 for a
    logical image. Up to 256 levels use uint8, and up to 65536 use uint16.

    Example: indices, palette = gray2ind([[0.0, 0.5, 1.0]], 3)
    """
    data = _image_array(image, _CONVERSION_TYPES)
    if data.dtype.kind == "f":
        _require_unit_range(data, "Image intensities")
    colors = (2 if data.dtype.kind == "b" else 64) if colors is None else _integer(colors, 1, "Colors")
    if colors > 65536:
        raise ValueError("Supply at most 65536 colors")
    indices = _quantized(_normalized_intensities(data), colors)
    levels = np.linspace(0, 1, colors) if colors > 1 else np.ones(1)
    return indices.astype(np.uint8 if colors <= 256 else np.uint16)[()], np.repeat(levels[:, None], 3, axis=1)


def _colormap(value):
    palette = np.asarray(value)
    if palette.ndim != 2 or palette.shape[1] != 3 or not palette.size or palette.dtype.kind not in "iuf":
        raise ValueError("Colormap must be a nonempty c-by-3 array of RGB triplets")
    _require_unit_range(palette, "Colormap")
    return palette.astype(np.float64, copy=False)


def _color_indices(data, size):
    if data.dtype.kind == "f":
        if not np.all(np.isfinite(data)) or not np.all(data == np.floor(data)):
            raise ValueError("Indexed values must be finite integers")
        return np.clip(data, 1, size).astype(np.intp) - 1
    return np.minimum(data.astype(np.intp), size - 1)


def ind2gray(image, cmap):
    """Replace indexed image values with grayscale luminance in the input class.

    Unsigned indices are zero-based and floating indices are one-based.
    Values outside the colormap use the nearest endpoint.

    Example: ind2gray([[1, 2]], [[1, 0, 0], [0, 1, 0]])
    """
    palette = _colormap(cmap)
    data = _image_array(image, _RGB_TYPES)
    red, green, blue = palette.T
    luminance = blue + (red - blue) * _RGB_WEIGHTS[0] + (green - blue) * _RGB_WEIGHTS[1]
    gray = luminance[_color_indices(data, len(palette))]
    return _from_unit_range(np.asarray(gray), data.dtype)[()]


def ind2rgb(image, cmap):
    """Replace indexed values with RGB triplets in [0, 1] as doubles.

    A flat vector describes one row. Unsigned indices are zero-based
    and floating indices are one-based. Indices clip to the colormap.

    Example: ind2rgb([[1, 2]], [[1, 0, 0], [0, 1, 0]])
    """
    palette = _colormap(cmap)
    data = _image_matrix(image, allowed=_RGB_TYPES)
    return palette[_color_indices(data, len(palette))]


def _background(color):
    if not isinstance(color, str):
        channels = _vector(color, "Background color")
        if channels.size != 3:
            raise ValueError("Background color requires an RGB triplet")
        _require_unit_range(channels, "Background color")
        return channels
    names = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1),
             "cyan": (0, 1, 1), "magenta": (1, 0, 1), "yellow": (1, 1, 0),
             "black": (0, 0, 0), "white": (1, 1, 1)}
    color = color.lower()
    for name, rgb in names.items():
        if color in (name, "k" if name == "black" else name[0]):
            return rgb
    from matplotlib.colors import to_rgb

    return to_rgb(color)


def label2rgb(labels, cmap="kalkyl", zerocolor="white", color_assignment="noshuffle", *,
              OutputFormat="image", seed=None):
    """Color a matrix of nonnegative integer labels as uint8 RGB.

    Zero uses zerocolor. Use an explicit RGB palette or a Matplotlib palette
    name such as 'kalkyl', 'viridis' or 'gray'. Palette labels are one-based. Choose
    'noshuffle' or 'shuffle' with an optional seed. OutputFormat='triplets'
    returns one RGB row per occupied label in ascending label order.

    Example: label2rgb([[0, 1, 2]], [[1, 0, 0], [0, 0, 1]], 'black')
    """
    data = np.atleast_2d(np.asarray(labels))
    if (data.ndim != 2 or data.dtype.kind not in "biuf" or np.any(data < 0)
            or data.dtype.kind == "f" and not np.all(np.isfinite(data) & (data == np.floor(data)))):
        raise ValueError("Supply a matrix of nonnegative integer labels")
    if not isinstance(color_assignment, str) or color_assignment.lower() not in ("noshuffle", "shuffle"):
        raise ValueError("Color assignment must be 'noshuffle' or 'shuffle'")
    if not isinstance(OutputFormat, str) or OutputFormat.lower() not in ("image", "triplets"):
        raise ValueError("OutputFormat must be 'image' or 'triplets'")
    labels, inverse = np.unique(data, return_inverse=True)
    foreground = labels != 0
    colors = np.empty((labels.size, 3))
    colors[~foreground] = _background(zerocolor)
    if foreground.any():
        positive = labels[foreground]
        if isinstance(cmap, str):
            from .plot_types import ensure_colormap

            colormaps = ensure_colormap()
            if cmap.lower() not in colormaps:
                raise ValueError("Unknown colormap name")
            largest = float(positive[-1])
            positions = (positive.astype(np.float64) - 1) / (largest - 1) if largest > 1 else [1.0]
            palette = colormaps[cmap.lower()](positions)[..., :3]
        else:
            palette = _colormap(cmap)
            if positive[-1].item() > len(palette):
                raise ValueError("Colormap must have at least one entry per label up to max(labels)")
            palette = palette[positive.astype(np.intp) - 1]
        if color_assignment.lower() == "shuffle":
            palette = np.random.default_rng(seed).permutation(palette)
        colors[foreground] = palette
    colors = _from_unit_range(colors, np.dtype(np.uint8))
    return colors if OutputFormat.lower() == "triplets" else colors[inverse.reshape(data.shape)]
