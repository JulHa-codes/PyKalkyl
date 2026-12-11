"""Image block processing, texture measurements and intensity lookup."""

import numpy as np

from .bit_conversions import _flag
from .catalog import _integer
from .image import _CONVERSION_TYPES, _image_array, _intensity_limits, _restore_class
from .image_geometry import _image_matrix
from .image_neighborhood import _sizes


def checkerboard(n=10, p=4, q=None):
    """Create a calibration checkerboard with a gray right half.

    n controls the square size. p and q specify rows and columns of two-by-two tiles.

    Example: checkerboard(2, 1, 2)
    """
    square = _integer(n, 1, "Square size")
    rows = _integer(p, 1, "Tile rows")
    columns = rows if q is None else _integer(q, 1, "Tile columns")
    vertical = np.arange(2 * rows * square) // square
    horizontal = np.arange(2 * columns * square) // square
    return ((vertical[:, None] + horizontal) % 2) * np.where(horizontal >= columns, .5, 1.)


def _patch_matrix(image, name):
    data = np.atleast_2d(np.asarray(image))
    if data.ndim != 2 or not data.size or data.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a nonempty real matrix")
    return data


def im2col(A, block_size, block_type="sliding"):
    """Extract sliding or distinct column-major image patches as columns.

    Distinct blocks are zero-padded at the bottom and right as needed.

    Example: im2col([[1, 2, 3], [4, 5, 6]], [2, 2])
    """
    values = _patch_matrix(A, "Image")
    height, width = _sizes(block_size, 2, "Block size", odd=False)
    rows, columns = values.shape
    if block_type == "sliding":
        if height > rows or width > columns:
            raise ValueError("The sliding block must fit inside the image")
        windows = np.lib.stride_tricks.sliding_window_view(values, (height, width))
        return windows.transpose(3, 2, 1, 0).reshape(height * width, -1)
    if block_type != "distinct":
        raise ValueError("Block type must be 'sliding' or 'distinct'")
    padded = np.pad(values, [(0, (-rows) % height), (0, (-columns) % width)])
    blocks = padded.reshape(padded.shape[0] // height, height, padded.shape[1] // width, width)
    return blocks.transpose(3, 1, 2, 0).reshape(height * width, -1)


def col2im(B, block_size, image_size, block_type="sliding"):
    """Reassemble distinct blocks or reshape summaries of sliding image patches.

    Example: col2im(im2col([[1, 2], [3, 4], [5, 6]], [2, 2], 'distinct'), [2, 2], [3, 2], 'distinct')
    """
    data = _patch_matrix(B, "Blocks")
    height, width = _sizes(block_size, 2, "Block size", odd=False)
    rows, columns = _sizes(image_size, 2, "Image size", odd=False)
    if block_type == "sliding":
        shape = rows - height + 1, columns - width + 1
        if min(shape) < 1 or data.shape != (1, shape[0] * shape[1]):
            raise ValueError("Supply one row with a value per sliding patch")
        return data.reshape(shape, order="F")
    if block_type != "distinct":
        raise ValueError("Block type must be 'sliding' or 'distinct'")
    block_rows = (rows + height - 1) // height
    block_columns = (columns + width - 1) // width
    if data.shape != (height * width, block_rows * block_columns):
        raise ValueError("Block matrix dimensions do not match the requested image")
    padded = data.reshape(width, height, block_columns, block_rows).transpose(3, 1, 2, 0)
    return padded.reshape(block_rows * height, block_columns * width)[:rows, :columns]


def convmtx2(H, m, n=None):
    """Return the dense column-major matrix for full 2-D convolution.

    Supply the input height and width separately or as a size vector.

    Example: convmtx2([[1, 2], [3, 4]], [2, 3])
    """
    kernel = np.atleast_2d(np.asarray(H))
    if kernel.ndim != 2 or not kernel.size or kernel.dtype.kind not in "iufc":
        raise ValueError("Supply a nonempty numeric kernel")
    rows, cols = _sizes(m if n is None else (m, n), 2, "Image size", odd=False)
    kr, kc = kernel.shape
    out_rows, out_cols = rows + kr - 1, cols + kc - 1
    offsets = (np.arange(kr)[:, None] + out_rows * np.arange(kc)).ravel(order="F")
    bases = (np.arange(rows)[:, None] + out_rows * np.arange(cols)).ravel(order="F")
    matrix = np.zeros((out_rows * out_cols, rows * cols), dtype=np.result_type(kernel, np.float64))
    matrix[bases + offsets[:, None], np.arange(rows * cols)] = kernel.ravel(order="F")[:, None]
    return matrix


def _quantize(image, levels, limits):
    lo, hi = limits
    if hi == lo:
        return np.zeros(image.shape, dtype=np.intp)
    fraction = (np.clip(image, lo, hi) - lo) / (hi - lo)
    return np.minimum(np.floor(fraction * levels), levels - 1).astype(np.intp)


def grayslice(I, thresholds):
    """Convert intensity values to indexed levels using a count or explicit thresholds.

    Floating image values use [0, 1]. Integer thresholds use their native
    intensity scale, with int16 image values offset by 32768.

    Example: grayslice([[0, .25, .5, .75, 1]], 4)
    """
    data = _image_matrix(I, allowed=_CONVERSION_TYPES[:-1])
    if not np.all(np.isfinite(data)):
        raise ValueError("Image must contain finite values")
    maximum = 65535. if data.dtype == np.int16 else float(_intensity_limits(data.dtype)[1])
    values = data.astype(float) + (32768 if data.dtype == np.int16 else 0)
    spec = np.asarray(thresholds)
    if spec.ndim == 0:
        levels = _integer(spec.item(), 1, "Number of levels")
        result = _quantize(values, levels, (0., maximum))
    else:
        if spec.dtype.kind not in "iuf" or np.any(~((spec >= 0) & (spec <= maximum))):
            raise ValueError("Thresholds must lie within the class intensity scale")
        boundaries = np.sort(spec.ravel())
        levels = len(boundaries) + 1
        result = np.searchsorted(boundaries, values, side="right")
    return result.astype(np.uint8) if levels <= 256 else result.astype(float) + 1


def _paired_slice(length, offset):
    start = max(0, -offset)
    stop = max(start, min(length, length - offset))
    return slice(start, stop), slice(start + offset, stop + offset)


def graycomatrix(I, *, Offset=(0, 1), NumLevels=None, GrayLimits=None, Symmetric=False, nargout=1):
    """Count directional gray-level co-occurrences in a quantized image.

    Default GrayLimits uses the class range. Supply [] for the observed
    range. Request nargout=2 to get the 1-based quantized image as well.

    Example: graycomatrix([[0, 1, 1], [1, 0, 1]], NumLevels=2, nargout=2)
    """
    data = _image_matrix(I)
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    levels = (2 if data.dtype.kind == "b" else 8) if NumLevels is None else _integer(NumLevels, 1, "Levels")
    symmetric = _flag(Symmetric, "Symmetric")
    values = data.astype(float, copy=False)
    finite = np.isfinite(values)
    if GrayLimits is None:
        limits = _intensity_limits(data.dtype)
    elif not np.size(GrayLimits):
        observed = values[finite]
        limits = (observed.min(), observed.max()) if observed.size else (0., 0.)
    else:
        bounds = np.asarray(GrayLimits, dtype=float).ravel()
        if bounds.size != 2 or not np.all(np.isfinite(bounds)) or bounds[1] < bounds[0]:
            raise ValueError("Supply two finite nondecreasing gray limits")
        limits = bounds
    scaled = _quantize(np.where(finite, values, limits[0]), levels, limits)
    offsets = np.atleast_2d(np.asarray(Offset))
    if (offsets.ndim != 2 or offsets.shape[1] != 2 or not offsets.shape[0] or offsets.dtype.kind not in "iuf"
            or not np.all(np.isfinite(offsets) & (offsets == np.floor(offsets)))):
        raise ValueError("Offsets must have two integer columns")
    matrices = []
    for row, column in offsets:
        ra, rb = _paired_slice(data.shape[0], int(row))
        ca, cb = _paired_slice(data.shape[1], int(column))
        first, second = scaled[ra, ca], scaled[rb, cb]
        valid = finite[ra, ca] & finite[rb, cb]
        matrix = np.bincount(first[valid] * levels + second[valid], minlength=levels**2).reshape(levels, levels)
        matrices.append(matrix + matrix.T if symmetric else matrix)
    result = matrices[0] if len(matrices) == 1 else np.stack(matrices, axis=2)
    return result if count == 1 else (result, np.where(finite, scaled + 1, 0))


def graycoprops(glcm, *properties):
    """Calculate contrast, correlation, energy and homogeneity from co-occurrence counts.

    Select properties by name or request 'all'. Returns a dictionary of row arrays.

    Example: graycoprops([[1, 0], [0, 1]], 'Correlation', 'Energy')
    """
    values = np.asarray(glcm)
    if (values.ndim not in (2, 3) or values.shape[0] != values.shape[1] or not values.size
            or values.dtype.kind not in "iuf" or np.any(~np.isfinite(values) | (values < 0))):
        raise ValueError("Supply finite nonnegative square co-occurrence matrices")
    data = values.astype(float).reshape(values.shape[:2] + (-1,))
    names = ("Contrast", "Correlation", "Energy", "Homogeneity")
    selected = np.asarray(properties, dtype=str).ravel().tolist() if len(properties) > 1 else (
        np.asarray(properties[0], dtype=str).ravel().tolist() if properties else ["all"])
    requested = {word.casefold() for item in selected for word in item.split()}
    if "all" in requested:
        requested = {name.casefold() for name in names}
    if requested - {name.casefold() for name in names}:
        raise ValueError("Choose Contrast, Correlation, Energy or Homogeneity")
    total = data.sum(axis=(0, 1), keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = data / total
        i = np.arange(len(data))[:, None, None]
        j = i.swapaxes(0, 1)
        distance = abs(i - j)
        results = {}
        if "contrast" in requested:
            results["Contrast"] = (p * distance**2).sum(axis=(0, 1), keepdims=False)[None]
        if "correlation" in requested:
            di = i - (i * p).sum(axis=(0, 1))
            dj = j - (j * p).sum(axis=(0, 1))
            scale = np.sqrt((p * di**2).sum(axis=(0, 1)) * (p * dj**2).sum(axis=(0, 1)))
            results["Correlation"] = ((p * di * dj).sum(axis=(0, 1)) / scale)[None]
        if "energy" in requested:
            results["Energy"] = (p**2).sum(axis=(0, 1))[None]
        if "homogeneity" in requested:
            results["Homogeneity"] = (p / (1 + distance)).sum(axis=(0, 1))[None]
    return results


def imapplymatrix(M, X, C=None, output_type=None):
    """Apply linear combinations and optional offsets to the last image axis.

    The default output class matches the input image.

    Example: imapplymatrix([[.3, .6, .1]], [[[1, 0, 1], [0, 1, 0]]])
    """
    pixels = _image_matrix(X, planes=True)
    data = pixels if pixels.ndim == 3 else pixels[..., None]
    matrix = np.atleast_2d(np.asarray(M, dtype=float))
    if isinstance(C, str) and output_type is None:
        output_type, C = C, None
    offset = np.asarray(0. if C is None else C, dtype=float).ravel()
    if (matrix.ndim != 2 or matrix.shape[1] != data.shape[-1] or not 0 < matrix.shape[0] <= matrix.shape[1]
            or offset.size not in (1, matrix.shape[0]) or not np.all(np.isfinite(matrix))
            or not np.all(np.isfinite(offset))):
        raise ValueError("Supply one column per input channel and an offset per output channel")
    dtype = pixels.dtype
    if output_type is not None:
        dtype = np.dtype({"double": "float64", "single": "float32"}.get(output_type, output_type))
        if dtype.kind not in "iuf" or dtype.itemsize > 8 or dtype.type in (np.int64, np.uint64):
            raise ValueError("Output type must be a supported real image class")
    result = data @ matrix.T + offset
    if result.shape[-1] == 1:
        result = result[..., 0]
    return _restore_class(result, dtype) if dtype.kind != "b" else result >= .5


def intlut(A, LUT, *, input_type=None):
    """Map uint8, uint16 or int16 intensities through a class-matched lookup table.

    Specify input_type for untyped arrays received over MCP or written as lists.

    Example: intlut([[0, 100, 255]], list(range(255, -1, -1)), input_type='uint8')
    """
    if input_type is None:
        image = _image_array(A, (np.uint8, np.uint16, np.int16))
        table = _image_array(LUT, (image.dtype.type,))
    else:
        types = {"uint8": np.uint8, "uint16": np.uint16, "int16": np.int16}
        if not isinstance(input_type, str) or input_type not in types:
            raise ValueError("Choose uint8, uint16 or int16 as the input type")
        dtype = np.dtype(types[input_type])
        lo, hi = _intensity_limits(dtype)
        values = [np.asarray(x) for x in (A, LUT)]
        if any(x.dtype.kind not in "iuf" or np.any(~((x >= lo) & (x <= hi) & (x == np.floor(x))))
               for x in values):
            raise ValueError("Input and lookup values must be integers in the selected class range")
        image, table = (x.astype(dtype) for x in values)
    lo, hi = _intensity_limits(image.dtype)
    if table.size != hi - lo + 1 or table.ndim > 2 or (table.ndim == 2 and 1 not in table.shape):
        raise ValueError("Supply a lookup vector with one entry per image intensity")
    return table.ravel()[image.astype(np.intp) - lo]


def imsplit(A):
    """Split a multichannel image into its individual last-axis channel arrays.

    Example: red, green, blue = imsplit([[[1, 2, 3], [4, 5, 6]]])
    """
    data = _image_matrix(A, planes=True)
    return (data.copy(),) if data.ndim == 2 else tuple(data[..., i].copy() for i in range(data.shape[2]))


def roicolor(A, low, high=None):
    """Select intensities in an inclusive interval or in a vector of exact values.

    Example: roicolor([[0, 1, 2, 3]], 1, 2)
    """
    data = _image_matrix(A)
    if high is None:
        return np.isin(data, low)
    lower, upper = np.asarray(low), np.asarray(high)
    if lower.ndim or upper.ndim or lower > upper:
        raise ValueError("Supply two scalar bounds in increasing order")
    return (data >= lower) & (data <= upper)
