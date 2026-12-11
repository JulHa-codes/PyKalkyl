"""Dense RGB, luma, and CIE color conversions."""

import numpy as np

from .image import (_CONVERSION_TYPES, _FLOAT_TYPES, _RGB_TYPES, _image_array,
                    _normalized_intensities, _require_unit_range, _restore_class,
                    rgb2gray)
from .image_geometry import _image_matrix, _real
from .image_intensity import ind2gray


_YCBCR_MATRIX = np.array([
    [65.481, 128.553, 24.966],
    [-37.797, -74.203, 112.000],
    [112.000, -93.786, -18.214],
]) / 255
_YCBCR_OFFSET = np.array([16, 128, 128]) / 255
_D65 = np.array([0.95047, 1.0, 1.08883])
_D50 = np.array([0.96422, 1.0, 0.82521])
_WHITES = {
    "a": [1.09850, 1.0, 0.35585], "c": [0.98074, 1.0, 1.18232],
    "d50": _D50, "d55": [0.95682, 1.0, 0.92149], "d65": _D65,
    "e": [1.0, 1.0, 1.0], "icc": [0.9642, 1.0, 0.8249],
}
_BRADFORD = np.array([
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
])
_RGB_MATRICES = {
    "srgb": (np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]]), _D65),
    "adobe-rgb-1998": (np.array([[0.5767309, 0.1855540, 0.1881852],
                                 [0.2973769, 0.6273491, 0.0752741],
                                 [0.0270343, 0.0706872, 0.9911085]]), _D65),
    "prophoto-rgb": (np.array([[0.7976749, 0.1351917, 0.0313534],
                               [0.2880402, 0.7118741, 0.0000857],
                               [0.0, 0.0, 0.8252100]]), _D50),
}
_TYPES = {"single": np.float32, "double": np.float64, "uint8": np.uint8, "uint16": np.uint16}


def _triplets(image, allowed):
    data = _image_array(image, allowed)
    if not data.ndim or data.shape[-1] != 3 or data.ndim > 3:
        raise ValueError("Supply RGB or color-space triplets along the last dimension")
    if not np.all(np.isfinite(data)):
        raise ValueError("Color values must be finite")
    return data


def _rgb_values(image):
    data = _triplets(image, _RGB_TYPES)
    values = _normalized_intensities(data)
    _require_unit_range(values, "RGB image")
    return data, values


def _rgb_output(result, default_type, output_type=None):
    if output_type is None:
        dtype = np.dtype(default_type)
    elif isinstance(output_type, str) and output_type.lower() in _TYPES:
        dtype = np.dtype(_TYPES[output_type.lower()])
    else:
        raise ValueError("Output type must be 'single', 'double', 'uint8' or 'uint16'")
    if dtype.kind == "u":
        return _restore_class(np.clip(result, 0, 1) * np.iinfo(dtype).max, dtype)
    return np.asarray(result, dtype=dtype)


def im2gray(image):
    """Convert an RGB image to grayscale using BT.601 luminance.

    Accepts grayscale arrays as well as height-by-width-by-three RGB.
    The result has the input class.

    Example: im2gray([[[0, 1, 0]]])
    """
    data = _image_matrix(image, planes=True, allowed=_RGB_TYPES)
    return data.copy() if data.ndim == 2 else rgb2gray(data)


def rgb2ycbcr(image):
    """Convert sRGB triplets to video-range YCbCr using BT.601.

    Accepts RGB images and arrays of RGB triplets. Floating-point values
    use [0, 1]. Unsigned images retain their class and use its full scale
    to encode the normalized video range.

    Example: rgb2ycbcr([[0, 0, 0], [1, 1, 1]])
    """
    data, values = _rgb_values(image)
    return _rgb_output(values @ _YCBCR_MATRIX.T + _YCBCR_OFFSET, data.dtype)


def ycbcr2rgb(image):
    """Convert BT.601 video-range YCbCr triplets to RGB.

    Accepts YCbCr images and arrays of triplets. The input class is retained
    and RGB values are clipped to its display range.

    Example: ycbcr2rgb(rgb2ycbcr([[0.2, 0.4, 0.8]]))
    """
    data = _triplets(image, _RGB_TYPES)
    values = _normalized_intensities(data)
    _require_unit_range(values, "YCbCr image")
    result = (values - _YCBCR_OFFSET) @ np.linalg.inv(_YCBCR_MATRIX).T
    return _rgb_output(np.clip(result, 0, 1), data.dtype)


def _space(color_space, *, linear=False):
    if isinstance(color_space, str):
        key = color_space.lower()
        if key in _RGB_MATRICES or linear and key == "linear-rgb":
            return key
    raise ValueError("Unsupported RGB color space")


def _transfer(values, space, *, encode):
    if space == "linear-rgb":
        return values
    magnitude = np.abs(values)
    if space == "adobe-rgb-1998":
        exponent = 563 / 256
        result = magnitude ** (1 / exponent if encode else exponent)
    elif space == "prophoto-rgb":
        if encode:
            result = np.where(magnitude < 1 / 512, 16 * magnitude, magnitude ** (1 / 1.8))
        else:
            result = np.where(magnitude < 1 / 32, magnitude / 16, magnitude ** 1.8)
    elif encode:
        result = np.where(magnitude <= 0.0031308, 12.92 * magnitude,
                          1.055 * magnitude ** (1 / 2.4) - 0.055)
    else:
        result = np.where(magnitude <= 0.04045, magnitude / 12.92,
                          ((magnitude + 0.055) / 1.055) ** 2.4)
    return np.copysign(result, values)


def rgb2lin(image, *, color_space="srgb", output_type=None):
    """Linearize the transfer curve of RGB values.

    Supports sRGB, Adobe RGB (1998) and ProPhoto RGB. Choose an output
    class with output_type or retain the input class by default.

    Example: rgb2lin([[0.04, 0.5, 1]])
    """
    data, values = _rgb_values(image)
    return _rgb_output(_transfer(values, _space(color_space), encode=False), data.dtype, output_type)


def lin2rgb(image, *, color_space="srgb", output_type=None):
    """Encode linear RGB with the sRGB, Adobe RGB (1998), or ProPhoto transfer curve.

    The output class defaults to the input class. Set output_type to
    'single', 'double', 'uint8', or 'uint16' to convert it.

    Example: lin2rgb([[0.003, 0.2, 1]])
    """
    data, values = _rgb_values(image)
    return _rgb_output(_transfer(values, _space(color_space), encode=True), data.dtype, output_type)


def _white(value):
    if isinstance(value, str):
        if value.lower() not in _WHITES:
            raise ValueError("Unknown reference white point")
        return np.asarray(_WHITES[value.lower()])
    white = np.asarray(value, dtype=float)
    if white.size != 3 or not np.all(np.isfinite(white) & (white > 0)):
        raise ValueError("White point must contain three finite positive tristimulus values")
    return white.reshape(3)


def _adaptation(source, target):
    if np.array_equal(source, target):
        return np.eye(3)
    source_cone = _BRADFORD @ source
    if np.any(source_cone == 0):
        raise ValueError("Source white point cannot be adapted")
    return np.linalg.solve(_BRADFORD, ((_BRADFORD @ target) / source_cone)[:, None] * _BRADFORD)


def _color_matrix(space, white):
    matrix, native_white = _RGB_MATRICES["srgb" if space == "linear-rgb" else space]
    return _adaptation(native_white, _white(white)) @ matrix


def rgb2xyz(image, *, color_space="srgb", white_point="d65"):
    """Convert an RGB image or triplets to CIE XYZ with normalized white luminance.

    Supports sRGB, linear sRGB, Adobe RGB (1998), and ProPhoto RGB. A
    different reference white is handled with Bradford adaptation.
    The output is float32 for float32 input and float64 otherwise.

    Example: rgb2xyz([[1, 0, 0], [1, 1, 1]])
    """
    data, values = _rgb_values(image)
    space = _space(color_space, linear=True)
    result = _transfer(values, space, encode=False) @ _color_matrix(space, white_point).T
    return result.astype(np.float32 if data.dtype.type == np.float32 else np.float64)


def xyz2rgb(image, *, color_space="srgb", white_point="d65", output_type=None):
    """Convert floating-point CIE XYZ triplets to an RGB representation.

    The white point and color spaces match rgb2xyz. Floating-point output
    retains extended-gamut values. Integer output saturates to its range.

    Example: xyz2rgb([[0.4124564, 0.2126729, 0.0193339]])
    """
    data = _triplets(image, _FLOAT_TYPES)
    space = _space(color_space, linear=True)
    linear = data @ np.linalg.inv(_color_matrix(space, white_point)).T
    return _rgb_output(_transfer(linear, space, encode=True), data.dtype, output_type)


def xyz2lab(image, *, white_point="d65"):
    """Convert CIE XYZ to CIE 1976 L*a*b* at the specified reference white.

    Accepts floating-point triplets and images. The Lab channels are
    returned in the input class using conventional Lab units.

    Example: xyz2lab([[0.95047, 1, 1.08883]])
    """
    data = _triplets(image, _FLOAT_TYPES)
    values = data / _white(white_point)
    delta = 6 / 29
    transformed = np.where(values > delta**3, np.cbrt(values), values / (3 * delta**2) + 4 / 29)
    x, y, z = np.moveaxis(transformed, -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1).astype(data.dtype)


def lab2xyz(image, *, white_point="d65"):
    """Convert CIE 1976 L*a*b* triplets to CIE XYZ at a reference white.

    XYZ is returned with the input floating-point class and shape.

    Example: lab2xyz([[100, 0, 0]])
    """
    data = _triplets(image, _FLOAT_TYPES)
    l, a, b = np.moveaxis(data.astype(float), -1, 0)
    y = (l + 16) / 116
    transformed = np.stack((y + a / 500, y, y - b / 200), axis=-1)
    delta = 6 / 29
    xyz = np.where(transformed > delta, transformed**3, 3 * delta**2 * (transformed - 4 / 29))
    return (xyz * _white(white_point)).astype(data.dtype)


def rgb2lab(image, *, color_space="srgb", white_point="d65"):
    """Convert dense RGB data to CIE L*a*b* through CIE XYZ.

    Accepts the same RGB spaces and reference whites as rgb2xyz.

    Example: rgb2lab([[1, 0, 0]])
    """
    return xyz2lab(rgb2xyz(image, color_space=color_space, white_point=white_point),
                   white_point=white_point)


def lab2rgb(image, *, color_space="srgb", white_point="d65", output_type=None):
    """Convert floating-point CIE L*a*b* to RGB through CIE XYZ.

    Choose the target color space, white point and optional output class.
    Integer results saturate in the display range.

    Example: lab2rgb(rgb2lab([[0.3, 0.5, 0.7]]))
    """
    return xyz2rgb(lab2xyz(image, white_point=white_point), color_space=color_space,
                   white_point=white_point, output_type=output_type)


def im2int16(image):
    """Convert an intensity, RGB, or binary image to the full int16 range.

    Floating-point intensities are clipped to [0, 1] before conversion.
    Existing int16 values are preserved.

    Example: im2int16([[0, 0.5, 1]])
    """
    data = _image_array(image, _CONVERSION_TYPES)
    if data.dtype.type == np.int16:
        return data.copy()[()]
    values = _normalized_intensities(data)
    if np.isnan(values).any():
        raise ValueError("Image intensities cannot contain NaN")
    scaled = np.floor(np.clip(values, 0, 1) * 65535 + 0.5) - 32768
    return scaled.astype(np.int16)[()]


def im2bw(image, level=0.5, indexed_level=None):
    """Threshold grayscale, RGB, or indexed images to logical output.

    Use im2bw(image, level) for grayscale or RGB. For an indexed image
    pass its colormap as the second argument and an optional level third.
    Level must be in [0, 1], and equality maps to background.

    Example: im2bw([[0, 0.5, 1]])
    """
    if np.asarray(level).ndim >= 2:
        gray = ind2gray(image, level)
        level = 0.5 if indexed_level is None else indexed_level
    else:
        if indexed_level is not None:
            raise ValueError("A third argument requires an indexed image and colormap")
        data = _image_matrix(image, planes=True, allowed=_CONVERSION_TYPES)
        gray = rgb2gray(data) if data.ndim == 3 else data
    threshold = _real(level, "Level")
    if not 0 <= threshold <= 1:
        raise ValueError("Level must be between zero and one")
    values = _normalized_intensities(gray)
    _require_unit_range(values, "Image")
    return values > threshold
