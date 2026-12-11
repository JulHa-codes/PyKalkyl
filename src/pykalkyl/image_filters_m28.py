"""M28 image processing: color helpers, neighborhood filters, quadtrees, and enhancement."""

import heapq
from math import ceil, floor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage

from .catalog import _integer
from .image import (_CONVERSION_TYPES, _FLOAT_TYPES, _INTENSITY_TYPES, _image_array, _intensity_limits,
                    _normalized_intensities, _restore_class)
from .image_binary import bwlookup
from .image_color import lab2xyz, rgb2lab, rgb2xyz, xyz2lab, xyz2rgb
from .image_features import bwdist
from .image_morphology import imregionalmax
from .image_regions import poly2mask
from .statistical_learning import _outputs


# ---------------------------------------------------------------- helpers
def _raw(image, label="Image", planes=False):
    data = np.atleast_2d(_image_array(image, _INTENSITY_TYPES))
    if data.ndim != 2 and not (planes and data.ndim == 3):
        raise ValueError(f"{label} must be a 2-D grayscale image" + (" or a multichannel image" if planes else ""))
    if data.size and not np.all(np.isfinite(data)):
        raise ValueError(f"{label} must contain finite values")
    return data.astype(np.float64), data.dtype, _intensity_limits(data.dtype)


def _float_matrix(value, label):
    data = np.asarray(value)
    if data.dtype.kind not in "biuf" or not data.size:
        raise ValueError(f"{label} must be a nonempty real numeric array")
    return data.astype(np.float64)


def _size_pair(value, label, odd=False, default=None):
    if value is None:
        value = default
    arr = np.asarray(value).ravel()
    if arr.size == 1:
        arr = np.repeat(arr, 2)
    if arr.size != 2:
        raise ValueError(f"{label} must be a scalar or a two-element vector")
    out = tuple(_integer(v, 1, label) for v in arr)
    if odd and any(v % 2 == 0 for v in out):
        raise ValueError(f"{label} must contain odd integers")
    return out


def _positive(value, label, allow_zero=False):
    arr = np.asarray(value)
    if arr.size != 1 or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be a finite real scalar")
    v = float(arr.reshape(()))
    if v < 0 or (v == 0 and not allow_zero):
        raise ValueError(f"{label} must be positive")
    return v


def _box_mean(data, size):
    """Mean over the valid part of an odd window (truncated at the borders)."""
    weights = ndimage.uniform_filter(np.ones_like(data), size=size, mode="constant")
    return ndimage.uniform_filter(data, size=size, mode="constant") / weights


def _per_plane(data, function):
    if data.ndim == 2:
        return function(data)
    return np.stack([function(data[..., k]) for k in range(data.shape[2])], axis=2)


# ---------------------------------------------------------------- spectral/color scalars
def ndvi(NIR, VIS):
    """Compute the normalized difference vegetation index (NIR - VIS) / (NIR + VIS).

    Inputs are same-sized bands. Pixels where both bands are zero yield NaN. Output is double.

    Example: ndvi([[0.8, 0.5]], [[0.2, 0.5]])
    """
    nir, vis = _float_matrix(NIR, "NIR band"), _float_matrix(VIS, "VIS band")
    if nir.shape != vis.shape:
        raise ValueError("NIR and VIS bands must have the same size")
    with np.errstate(invalid="ignore", divide="ignore"):
        return (nir - vis) / (nir + vis)


def rgb2lightness(RGB):
    """Convert sRGB values to CIE lightness scaled to the range 0 to 1.

    Accepts M-by-N-by-3 images or K-by-3 colormaps and returns L*/100 as double.

    Example: rgb2lightness([[[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]])
    """
    return rgb2lab(RGB)[..., 0] / 100.0


def xyz2double(XYZ):
    """Convert uint16-encoded CIE XYZ values to double values.

    Encoded value 65535 corresponds to 1+32767/32768. Double input is returned unchanged.

    Example: xyz2double(array([[32768, 16384, 0]], dtype='uint16'))
    """
    data = np.asarray(XYZ)
    if data.ndim == 0 or data.shape[-1] != 3:
        raise ValueError("XYZ data must have three values along the last dimension")
    if data.dtype == np.uint16:
        return data.astype(np.float64) / 32768.0
    if data.dtype.kind == "f":
        return data.astype(np.float64)
    raise ValueError("XYZ data must be uint16 or floating point")


def xyz2uint16(XYZ):
    """Convert double CIE XYZ values to the uint16 encoding used by ICC profiles.

    Values are scaled by 32768, rounded, and saturated to 0..65535.

    Example: xyz2uint16([[0.9505, 1.0, 1.089]])
    """
    data = np.asarray(XYZ)
    if data.ndim == 0 or data.shape[-1] != 3 or data.dtype.kind not in "fiu":
        raise ValueError("XYZ data must be real with three values along the last dimension")
    return np.clip(np.floor(data.astype(np.float64) * 32768.0 + 0.5), 0, 65535).astype(np.uint16)


def _ciede2000(lab1, lab2, kL, kC, kH):
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    Cbar = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    G = 0.5 * (1 - np.sqrt(Cbar**7 / (Cbar**7 + 25.0**7)))
    ap1, ap2 = (1 + G) * a1, (1 + G) * a2
    Cp1, Cp2 = np.hypot(ap1, b1), np.hypot(ap2, b2)
    hp1 = np.where((ap1 == 0) & (b1 == 0), 0.0, np.degrees(np.arctan2(b1, ap1)) % 360)
    hp2 = np.where((ap2 == 0) & (b2 == 0), 0.0, np.degrees(np.arctan2(b2, ap2)) % 360)
    dL, dC = L2 - L1, Cp2 - Cp1
    dh = hp2 - hp1
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(Cp1 * Cp2 == 0, 0.0, dh)
    dH = 2 * np.sqrt(Cp1 * Cp2) * np.sin(np.radians(dh) / 2)
    Lbar, Cpbar = (L1 + L2) / 2, (Cp1 + Cp2) / 2
    hsum = hp1 + hp2
    hbar = np.where(Cp1 * Cp2 == 0, hsum,
                    np.where(np.abs(hp1 - hp2) <= 180, hsum / 2, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))
    dtheta = 30 * np.exp(-(((hbar - 275) / 25) ** 2))
    RC = 2 * np.sqrt(Cpbar**7 / (Cpbar**7 + 25.0**7))
    SL = 1 + 0.015 * (Lbar - 50) ** 2 / np.sqrt(20 + (Lbar - 50) ** 2)
    SC, SH = 1 + 0.045 * Cpbar, 1 + 0.015 * Cpbar * T
    RT = -np.sin(np.radians(2 * dtheta)) * RC
    a, b, c = dL / (kL * SL), dC / (kC * SC), dH / (kH * SH)
    return np.sqrt(a * a + b * b + c * c + RT * b * c)


def imcolordiff(RGB1, RGB2, *, Standard="CIEDE2000", isInputLab=False, kL=1, kC=1, kH=1, K1=0.045, K2=0.015):
    """Compute the color difference (Delta E) between two images or color lists.

    Inputs are sRGB (default) or CIE L*a*b* with isInputLab=True, sized M-by-N-by-3 or K-by-3.
    Standard is 'CIEDE2000', 'CIE94' or 'CIE76'. kL, kC, kH, K1 and K2 weight CIE94/CIEDE2000.

    Example: imcolordiff([[[1.0, 0.0, 0.0]]], [[[0.9, 0.1, 0.0]]], Standard="CIE76")
    """
    if not isinstance(Standard, str) or Standard.lower() not in ("ciede2000", "cie94", "cie76"):
        raise ValueError("Standard must be 'CIEDE2000', 'CIE94' or 'CIE76'")
    standard = Standard.lower()
    weights = [_positive(v, n) for v, n in ((kL, "kL"), (kC, "kC"), (kH, "kH"), (K1, "K1"), (K2, "K2"))]
    if isInputLab:
        labs = []
        for value in (RGB1, RGB2):
            lab = np.asarray(value, dtype=np.float64)
            if lab.ndim == 0 or lab.shape[-1] != 3:
                raise ValueError("Lab input must have three values along the last dimension")
            labs.append(lab)
        lab1, lab2 = labs
    else:
        lab1, lab2 = rgb2lab(RGB1), rgb2lab(RGB2)
    try:
        lab1, lab2 = np.broadcast_arrays(lab1, lab2)
    except ValueError:
        raise ValueError("The input arrays differ in size") from None
    if standard == "ciede2000":
        return _ciede2000(lab1, lab2, *weights[:3])
    dL, da, db = (lab1 - lab2)[..., 0], (lab1 - lab2)[..., 1], (lab1 - lab2)[..., 2]
    if standard == "cie76":
        return np.sqrt(dL**2 + da**2 + db**2)
    C1, C2 = np.hypot(lab1[..., 1], lab1[..., 2]), np.hypot(lab2[..., 1], lab2[..., 2])
    dC = C1 - C2
    dH2 = np.maximum(da**2 + db**2 - dC**2, 0)
    SC, SH = 1 + weights[3] * C1, 1 + weights[4] * C1
    return np.sqrt((dL / weights[0]) ** 2 + (dC / (weights[1] * SC)) ** 2 + dH2 / (weights[2] * SH) ** 2)


_CFORMS = ("srgb2lab", "lab2srgb", "srgb2xyz", "xyz2srgb", "xyz2lab", "lab2xyz")


def makecform(type, *, AdaptedWhitePoint="d50"):
    """Create a color transformation structure for sRGB, XYZ and L*a*b* conversions.

    Supported types are srgb2lab, lab2srgb, srgb2xyz, xyz2srgb, xyz2lab and lab2xyz.
    AdaptedWhitePoint is a named white point such as 'd50' (default) or 'd65'.

    Example: makecform("srgb2lab")
    """
    if not isinstance(type, str) or type.lower() not in _CFORMS:
        raise ValueError(f"Transform type must be one of {_CFORMS}")
    if not isinstance(AdaptedWhitePoint, str):
        raise ValueError("AdaptedWhitePoint must be a named white point such as 'd50'")
    name = AdaptedWhitePoint.lower()
    rgb2xyz([[0.5, 0.5, 0.5]], white_point=name)  # validates the name
    return {"Type": type.lower(), "AdaptedWhitePoint": name}


def applycform(A, C):
    """Apply a color transformation created by makecform to M-by-N-by-3 or K-by-3 data.

    RGB input may be uint8, uint16 or double; the result is double. No ICC profile
    data is used, so results follow the standard sRGB matrices with Bradford adaptation.

    Example: applycform([[1.0, 0.0, 0.0]], makecform("srgb2lab"))
    """
    if not isinstance(C, dict) or C.get("Type") not in _CFORMS:
        raise ValueError("Supply a color transformation created by makecform")
    white = C["AdaptedWhitePoint"]
    kind = C["Type"]
    data = np.asarray(A)
    if data.dtype.type == np.uint16 and kind in ("xyz2srgb", "xyz2lab"):
        data = xyz2double(data)
    if kind == "srgb2lab":
        return rgb2lab(data, white_point=white)
    if kind == "srgb2xyz":
        return rgb2xyz(data, white_point=white)
    if kind == "xyz2lab":
        return xyz2lab(data.astype(np.float64), white_point=white)
    if kind == "lab2xyz":
        return lab2xyz(data.astype(np.float64), white_point=white)
    if kind == "lab2srgb":
        return xyz2rgb(lab2xyz(data.astype(np.float64), white_point=white), white_point=white)
    return xyz2rgb(data.astype(np.float64), white_point=white)


# ---------------------------------------------------------------- block utilities
def bestblk(siz, k=64, *, nargout=1):
    """Choose the block size (at most k) that minimizes padding for an image size.

    siz is [rows, columns]. One output returns [siz1, siz2]; two return them separately.

    Example: bestblk([640, 800], 72)
    """
    size = np.asarray(siz).ravel()
    if size.size != 2:
        raise ValueError("Image size must be [rows, columns]")
    limit = _integer(k, 1, "Block size limit")
    best = []
    for m in (_integer(v, 1, "Image size") for v in size):
        if m <= limit:
            best.append(m)
            continue
        candidates = np.arange(1, limit + 1)
        padding = -m % candidates
        best.append(int(candidates[np.flatnonzero(padding == padding.min())[-1]]))
    if nargout == 1:
        return np.array([best], dtype=float)
    return _outputs(nargout, float(best[0]), float(best[1]))


def qtdecomp(I, threshold=0, mindim=1):
    """Perform quadtree decomposition of a square power-of-two image.

    A block splits while max-min exceeds threshold (scaled by 255 or 65535 for integer
    classes) and its size exceeds mindim. Returns a dense matrix holding each block's size
    at its upper-left pixel (a sparse matrix would hold the same data).

    Example: qtdecomp([[1, 1, 2, 3], [1, 1, 4, 5], [1, 1, 1, 1], [1, 1, 1, 1]], 0)
    """
    data, dtype, (low, high) = _raw(I, "Image")
    rows, cols = data.shape
    if rows != cols or rows & (rows - 1):
        raise ValueError("Image must be square with a power-of-two side length")
    limit = _positive(threshold, "Threshold", allow_zero=True)
    if dtype.kind in "iu":
        limit *= high - low
    smallest = _integer(mindim, 1, "Minimum block dimension")
    if smallest & (smallest - 1) or smallest > rows:
        raise ValueError("Minimum block dimension must be a power of two not larger than the image")
    result = np.zeros((rows, cols))
    stack = [(0, 0, rows)]
    while stack:
        r, c, size = stack.pop()
        block = data[r:r + size, c:c + size]
        if size > smallest and size > 1 and block.max() - block.min() > limit:
            half = size // 2
            stack.extend([(r, c, half), (r + half, c, half), (r, c + half, half), (r + half, c + half, half)])
        else:
            result[r, c] = size
    return result


def _blocks(S, dim):
    matrix = np.asarray(S)
    size = _integer(dim, 1, "Block dimension")
    cols, rows = np.nonzero(matrix.T == size)  # column-major order like find
    return size, rows, cols


def qtgetblk(I, S, dim, *, nargout=1):
    """Return all dim-by-dim blocks of a quadtree decomposition with their positions.

    vals is dim-by-dim-by-K; r and c are the one-based upper-left rows and columns.

    Example: qtgetblk([[1, 2], [3, 4]], [[2, 0], [0, 0]], 2, nargout=3)
    """
    image = np.atleast_2d(np.asarray(I))
    size, rows, cols = _blocks(S, dim)
    if np.asarray(S).shape != image.shape:
        raise ValueError("S must have the same size as I")
    vals = np.empty((size, size, rows.size), dtype=image.dtype)
    for k, (r, c) in enumerate(zip(rows, cols)):
        vals[:, :, k] = image[r:r + size, c:c + size]
    return _outputs(nargout, vals, (rows + 1).reshape(-1, 1).astype(float), (cols + 1).reshape(-1, 1).astype(float))


def qtsetblk(I, S, dim, vals):
    """Replace all dim-by-dim blocks of a quadtree decomposition with new values.

    vals is dim-by-dim-by-K with one page per block in qtgetblk order.

    Example: qtsetblk([[1, 2], [3, 4]], [[2, 0], [0, 0]], 2, [[[9], [9]], [[9], [9]]])
    """
    image = np.array(np.atleast_2d(np.asarray(I)))
    size, rows, cols = _blocks(S, dim)
    if np.asarray(S).shape != image.shape:
        raise ValueError("S must have the same size as I")
    values = np.asarray(vals)
    if values.ndim == 2:
        values = values[:, :, None]
    if values.shape != (size, size, rows.size):
        raise ValueError("vals must be dim-by-dim-by-K with one page per block")
    for k, (r, c) in enumerate(zip(rows, cols)):
        image[r:r + size, c:c + size] = values[:, :, k]
    return image


def applylut(BW, LUT):
    """Apply a 16- or 512-element lookup table to 2-by-2 or 3-by-3 neighborhoods.

    Same behavior as bwlookup; the table values become the output.

    Example: applylut([[1, 1], [1, 0]], [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    """
    return bwlookup(BW, LUT)


# ---------------------------------------------------------------- neighborhood operations
_REDUCERS = {
    "mean": np.mean, "median": np.median, "max": np.max, "min": np.min, "std": lambda v, axis: np.std(v, axis=axis, ddof=1),
    "sum": np.sum, "var": lambda v, axis: np.var(v, axis=axis, ddof=1), "range": lambda v, axis: np.ptp(v, axis=axis),
}


def _reducer(fun):
    if isinstance(fun, str):
        name = fun.lstrip("@").lower()
        if name not in _REDUCERS:
            raise ValueError(f"Function must be a callable or one of {tuple(_REDUCERS)}")
        return lambda windows: _REDUCERS[name](windows, axis=-1)
    if callable(fun):
        return lambda windows: np.apply_along_axis(lambda w: float(fun(w)), -1, windows)
    raise ValueError(f"Function must be a callable or one of {tuple(_REDUCERS)}")


def nlfilter(A, nhood, fun):
    """Apply a function over sliding m-by-n windows with zero padding.

    fun is one of the names mean, median, max, min, std, sum, var or range (or a Python
    callable receiving the flattened window). The window center is floor((size+1)/2).
    The result is double.

    Example: nlfilter([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [3, 3], "max")
    """
    data, _, _ = _raw(A, "A")
    m, n = _size_pair(nhood, "Neighborhood size")
    reduce = _reducer(fun)
    top, left = (m - 1) // 2, (n - 1) // 2
    padded = np.pad(data, ((top, m - 1 - top), (left, n - 1 - left)))
    windows = sliding_window_view(padded, (m, n)).reshape(data.shape[0], data.shape[1], m * n)
    return reduce(windows).astype(np.float64)


def colfilt(A, block, kind, fun):
    """Filter with sliding neighborhoods by applying a reducing function to window columns.

    Only the 'sliding' kind is supported. fun is a documented name (see nlfilter) or a
    Python callable on the flattened window. Zero padding; result is double.

    Example: colfilt([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [3, 3], "sliding", "mean")
    """
    if not isinstance(kind, str) or kind.lower() != "sliding":
        raise ValueError("Only the 'sliding' block type is supported")
    return nlfilter(A, block, fun)


def blockproc(A, blockSize, fun, *, PadPartialBlocks=False):
    """Reduce each distinct m-by-n block of an image with a scalar-valued function.

    fun is a documented name (mean, median, max, min, std, sum, var, range) or a Python
    callable. The result holds one value per block; partial edge blocks are processed
    unpadded unless PadPartialBlocks is true (zero padding).

    Example: blockproc([[1, 2, 3, 4], [5, 6, 7, 8]], [2, 2], "sum")
    """
    data, _, _ = _raw(A, "A")
    m, n = _size_pair(blockSize, "Block size")
    reduce = _reducer(fun)
    rows, cols = ceil(data.shape[0] / m), ceil(data.shape[1] / n)
    if PadPartialBlocks:
        data = np.pad(data, ((0, rows * m - data.shape[0]), (0, cols * n - data.shape[1])))
    result = np.empty((rows, cols))
    for i in range(rows):
        for j in range(cols):
            block = data[i * m:(i + 1) * m, j * n:(j + 1) * n]
            result[i, j] = reduce(block.reshape(1, -1))[0]
    return result


def freqz2(h, n=64, m=None, *, nargout=1):
    """Compute the 2-D frequency response of a filter on an FFT frequency grid.

    freqz2(h, n1, n2) (or freqz2(h, [n2, n1])) samples n2 rows by n1 columns; the default is
    64-by-64. Returns the complex H and the normalized frequency axes f1 (columns), f2 (rows).

    Example: freqz2(ones(3,3) / 9, 8, 8, nargout=3)
    """
    kernel = _float_matrix(h, "Filter")
    if kernel.ndim != 2:
        raise ValueError("Filter must be a 2-D array")
    if m is None and np.asarray(n).size == 2:
        n2, n1 = (_integer(v, 1, "Frequency grid size") for v in np.asarray(n).ravel())
    else:
        n1 = _integer(n, 1, "Frequency grid size")
        n2 = n1 if m is None else _integer(m, 1, "Frequency grid size")

    def axis(length):
        start = -length / 2 if length % 2 == 0 else -(length - 1) / 2
        return np.arange(start, start + length) * 2 / length

    response = np.fft.fftshift(np.fft.fft2(kernel, (n2, n1)))
    return _outputs(nargout, response, axis(n1).reshape(-1, 1), axis(n2).reshape(-1, 1))


def ftrans2(b, t=None):
    """Design a 2-D FIR filter from a 1-D odd-length linear-phase filter (McClellan transform).

    b is the 1-D symmetric filter; t is the transformation matrix (default
    [1 2 1; 2 -4 2; 1 2 1]/8). The result's response follows b evaluated at acos(T(w1,w2)).

    Example: ftrans2([1, 2, 1])
    """
    coeffs = np.asarray(b, dtype=np.float64).ravel()
    if coeffs.size % 2 == 0 or coeffs.size < 3:
        raise ValueError("b must have an odd length of at least 3")
    T = (np.array([[1, 2, 1], [2, -4, 2], [1, 2, 1]]) / 8.0 if t is None else _float_matrix(t, "Transformation"))
    if T.ndim != 2 or any(s % 2 == 0 for s in T.shape):
        raise ValueError("t must be a 2-D matrix with odd dimensions")
    from scipy.signal import convolve2d

    n = (coeffs.size - 1) // 2
    a = np.concatenate(([coeffs[n]], 2 * coeffs[n + 1:]))
    ins = [(s - 1) // 2 for s in T.shape]
    P0, P1 = np.ones((1, 1)), T
    h = a[1] * P1
    h[ins[0], ins[1]] += a[0]
    for i in range(2, n + 1):
        P2 = 2 * convolve2d(T, P1, mode="full")
        P2[2 * ins[0]:2 * ins[0] + P0.shape[0], 2 * ins[1]:2 * ins[1] + P0.shape[1]] -= P0
        previous = h
        h = a[i] * P2
        h[ins[0]:ins[0] + P1.shape[0], ins[1]:ins[1] + P1.shape[1]] += previous
        P0, P1 = P1, P2
    return h[::-1, ::-1]


# ---------------------------------------------------------------- smoothing filters
def _range_default(dtype_limits, factor=0.01):
    low, high = dtype_limits
    return factor * (high - low) ** 2


def imbilatfilt(A, DegreeOfSmoothing=None, SpatialSigma=1, *, NeighborhoodSize=None, Padding="replicate"):
    """Apply an edge-preserving bilateral filter to a grayscale image.

    DegreeOfSmoothing is the range-kernel variance in class units (default 0.01*range^2),
    SpatialSigma the Gaussian spatial sigma. NeighborhoodSize defaults to 2*ceil(2*sigma)+1.
    Padding is 'replicate', 'symmetric' or 'zeros'. The output keeps the input class.

    Example: imbilatfilt([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]], 0.01, 1)
    """
    data, dtype, limits = _raw(A, "A", planes=True)
    degree = _positive(_range_default(limits) if DegreeOfSmoothing is None else DegreeOfSmoothing,
                       "DegreeOfSmoothing")
    sigma = _positive(SpatialSigma, "SpatialSigma")
    size = _integer(2 * ceil(2 * sigma) + 1 if NeighborhoodSize is None else NeighborhoodSize, 1, "NeighborhoodSize")
    if size % 2 == 0:
        raise ValueError("NeighborhoodSize must be odd")
    mode = {"replicate": "edge", "symmetric": "symmetric", "zeros": "constant"}.get(Padding)
    if mode is None:
        raise ValueError("Padding must be 'replicate', 'symmetric' or 'zeros'")
    half = size // 2

    def one(plane):
        padded = np.pad(plane, half, mode=mode)
        rows, cols = plane.shape
        numerator, denominator = np.zeros_like(plane), np.zeros_like(plane)
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                shifted = padded[half + dy:half + dy + rows, half + dx:half + dx + cols]
                weight = np.exp(-(dx * dx + dy * dy) / (2 * sigma**2) - (shifted - plane) ** 2 / (2 * degree))
                numerator += weight * shifted
                denominator += weight
        return numerator / denominator

    return _restore_class(_per_plane(data, one), dtype)


def imdiffusefilt(A, *, ConductionMethod="exponential", GradientThreshold=None, NumberOfIterations=5):
    """Smooth an image by Perona-Malik anisotropic diffusion.

    Four-neighbor scheme with time step 1/7 and replicated borders. ConductionMethod is
    'exponential' or 'quadratic'. The default GradientThreshold is the 90th percentile of the
    gradient magnitude (a simple heuristic). The output keeps the input class.

    Example: imdiffusefilt([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]], GradientThreshold=0.1)
    """
    data, dtype, _ = _raw(A, "A", planes=True)
    if not isinstance(ConductionMethod, str) or ConductionMethod.lower() not in ("exponential", "quadratic"):
        raise ValueError("ConductionMethod must be 'exponential' or 'quadratic'")
    iterations = _integer(NumberOfIterations, 1, "NumberOfIterations")
    exponential = ConductionMethod.lower() == "exponential"

    def one(plane):
        current = plane.copy()
        threshold = (np.percentile(np.hypot(*np.gradient(current)), 90) or 1.0
                     if GradientThreshold is None else _positive(GradientThreshold, "GradientThreshold"))
        for _ in range(iterations):
            padded = np.pad(current, 1, mode="edge")
            total = np.zeros_like(current)
            for part in (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]):
                delta = part - current
                ratio = (delta / threshold) ** 2
                total += (np.exp(-ratio) if exponential else 1 / (1 + ratio)) * delta
            current = current + total / 7.0
        return current

    return _restore_class(_per_plane(data, one), dtype)


def imguidedfilter(A, *, Guide=None, NeighborhoodSize=(5, 5), DegreeOfSmoothing=None):
    """Smooth an image while preserving edges of a guidance image (He et al. guided filter).

    Guide defaults to A itself; NeighborhoodSize is odd [rows, columns] (default [5 5]);
    DegreeOfSmoothing is the regularization epsilon in class units (default 0.01*range^2).
    Window means use only valid border pixels. The output keeps the class of A.

    Example: imguidedfilter([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]], DegreeOfSmoothing=0.01)
    """
    data, dtype, limits = _raw(A, "A", planes=True)
    if Guide is None:
        guide = data
    else:
        guide, _, _ = _raw(Guide, "Guide", planes=True)
        if guide.shape != data.shape and guide.shape != data.shape[:2]:
            raise ValueError("Guide must have the size of A")
    size = _size_pair(NeighborhoodSize, "NeighborhoodSize", odd=True)
    epsilon = _positive(_range_default(limits) if DegreeOfSmoothing is None else DegreeOfSmoothing,
                        "DegreeOfSmoothing")

    def one(plane, g):
        mean_g, mean_p = _box_mean(g, size), _box_mean(plane, size)
        cov = _box_mean(g * plane, size) - mean_g * mean_p
        var = _box_mean(g * g, size) - mean_g**2
        a = cov / (var + epsilon)
        b = mean_p - a * mean_g
        return _box_mean(a, size) * g + _box_mean(b, size)

    if data.ndim == 2:
        result = one(data, guide)
    else:
        result = np.stack([one(data[..., k], guide if guide.ndim == 2 else guide[..., k])
                           for k in range(data.shape[2])], axis=2)
    return _restore_class(result, dtype)


def imnlmfilt(A, *, DegreeOfSmoothing=None, SearchWindowSize=21, ComparisonWindowSize=5):
    """Denoise a grayscale image with non-local means.

    Patch distances use the mean squared difference over a ComparisonWindowSize square;
    weights are exp(-d^2/h^2) with h = DegreeOfSmoothing (default: Immerkaer noise estimate)
    over a SearchWindowSize square. Both windows must be odd. The output keeps the class.

    Example: imnlmfilt([[0, 0, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 0, 1, 1]], DegreeOfSmoothing=0.3, SearchWindowSize=5, ComparisonWindowSize=3)
    """
    data, dtype, _ = _raw(A, "A")
    search = _integer(SearchWindowSize, 1, "SearchWindowSize")
    compare = _integer(ComparisonWindowSize, 1, "ComparisonWindowSize")
    if search % 2 == 0 or compare % 2 == 0:
        raise ValueError("Window sizes must be odd")
    if DegreeOfSmoothing is None:
        kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=float)
        residual = ndimage.convolve(data, kernel, mode="nearest")
        h = max(np.sqrt(np.pi / 2) * np.abs(residual).mean() / 6, 1e-12)
    else:
        h = _positive(DegreeOfSmoothing, "DegreeOfSmoothing")
    half, rows, cols = search // 2, *data.shape
    padded = np.pad(data, half, mode="symmetric")
    numerator, denominator = np.zeros_like(data), np.zeros_like(data)
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            shifted = padded[half + dy:half + dy + rows, half + dx:half + dx + cols]
            distance = ndimage.uniform_filter((shifted - data) ** 2, size=compare, mode="nearest")
            weight = np.exp(-distance / h**2)
            numerator += weight * shifted
            denominator += weight
    return _restore_class(numerator / denominator, dtype)


def _tile_maps(tiles, bins, limit):
    counts = np.bincount(tiles.ravel(), minlength=bins).astype(float)
    total = counts.sum()
    for _ in range(100):
        excess = np.maximum(counts - limit, 0).sum()
        if excess < 1e-9:
            break
        counts = np.minimum(counts, limit) + excess / bins
    return np.cumsum(counts) / total


def adapthisteq(I, *, NumTiles=(8, 8), ClipLimit=0.01, NBins=256, Range="full", Distribution="uniform"):
    """Enhance contrast with contrast-limited adaptive histogram equalization (CLAHE).

    NumTiles is [rows, columns] (each >= 2), ClipLimit in [0, 1] scales the per-bin cap
    (cap = max(1, ClipLimit*pixels per tile)), NBins is the histogram size. Range is
    'full' or 'original'; only the 'uniform' Distribution is supported. Tile mappings are
    bilinearly blended; details may differ slightly from other implementations.

    Example: adapthisteq(mod(magic(8), 9) / 9, NumTiles=[2, 2])
    """
    data, dtype, (low, high) = _raw(I, "I")
    ty, tx = _size_pair(NumTiles, "NumTiles")
    if ty < 2 or tx < 2:
        raise ValueError("NumTiles values must be at least 2")
    clip = _positive(ClipLimit, "ClipLimit", allow_zero=True)
    if clip > 1:
        raise ValueError("ClipLimit must be between 0 and 1")
    bins = _integer(NBins, 2, "NBins")
    if not isinstance(Distribution, str) or Distribution.lower() != "uniform":
        raise ValueError("Only the 'uniform' Distribution is supported")
    if not isinstance(Range, str) or Range.lower() not in ("full", "original"):
        raise ValueError("Range must be 'full' or 'original'")
    lo, hi = (low, high) if Range.lower() == "full" else (data.min(), data.max())
    if hi == lo:
        return _restore_class(data, dtype)
    rows, cols = data.shape
    th, tw = ceil(rows / ty), ceil(cols / tx)
    padded = np.pad(data, ((0, th * ty - rows), (0, tw * tx - cols)), mode="symmetric")
    index = np.clip(np.floor((padded - lo) / (hi - lo) * (bins - 1) + 0.5), 0, bins - 1).astype(int)
    limit = max(1.0, clip * th * tw)
    maps = np.empty((ty, tx, bins))
    for i in range(ty):
        for j in range(tx):
            maps[i, j] = _tile_maps(index[i * th:(i + 1) * th, j * tw:(j + 1) * tw], bins, limit)
    fy = (np.arange(rows) + 0.5) / th - 0.5
    fx = (np.arange(cols) + 0.5) / tw - 0.5
    y0, x0 = np.clip(np.floor(fy).astype(int), 0, ty - 1), np.clip(np.floor(fx).astype(int), 0, tx - 1)
    y1, x1 = np.minimum(y0 + 1, ty - 1), np.minimum(x0 + 1, tx - 1)
    wy = np.clip(fy - y0, 0, 1)[:, None]
    wx = np.clip(fx - x0, 0, 1)[None, :]
    level = index[:rows, :cols]
    Y0, Y1, X0, X1 = y0[:, None], y1[:, None], x0[None, :], x1[None, :]
    value = ((1 - wy) * ((1 - wx) * maps[Y0, X0, level] + wx * maps[Y0, X1, level])
             + wy * ((1 - wx) * maps[Y1, X0, level] + wx * maps[Y1, X1, level]))
    return _restore_class(lo + value * (hi - lo), dtype)


def imadjustn(V, in_range=None, out_range=None, gamma=1):
    """Adjust intensities of an N-D volume or image with a linear map and gamma curve.

    in_range and out_range are [low, high] fractions of the class range (defaults [0, 1]);
    values outside in_range saturate. The output keeps the class of V.

    Example: imadjustn([[0.1, 0.5], [0.9, 0.3]], [0.1, 0.9], [0, 1], 1)
    """
    data = _image_array(V, _INTENSITY_TYPES)
    if data.size and not np.all(np.isfinite(data)):
        raise ValueError("V must contain finite values")
    normalized = _normalized_intensities(data)

    def limits(value, label):
        if value is None or np.asarray(value).size == 0:
            return 0.0, 1.0
        arr = np.asarray(value, dtype=np.float64).ravel()
        if arr.size != 2 or arr.min() < 0 or arr.max() > 1:
            raise ValueError(f"{label} must be a two-element vector of fractions in [0, 1]")
        return float(arr[0]), float(arr[1])

    a, b = limits(in_range, "in_range")
    c, d = limits(out_range, "out_range")
    g = _positive(gamma, "gamma")
    if a == b:
        raise ValueError("in_range must span a nonzero interval")
    scaled = np.clip((normalized - a) / (b - a), 0, 1) ** g
    result = c + scaled * (d - c)
    if data.dtype.kind in "iu":
        lo, hi = _intensity_limits(data.dtype)
        result = lo + result * (hi - lo)
    return _restore_class(result, data.dtype)


# ---------------------------------------------------------------- watershed
def watershed(A, conn=None):
    """Label the watershed basins of an image, using 0 for ridge lines.

    Meyer flooding from the regional minima. conn defaults to 8 (2-D) or 26 (3-D); 4/6/18
    are also accepted. Labels follow minima in column-major order.

    Example: watershed([[0, 1, 2, 1, 0]])
    """
    data = np.asarray(A)
    if data.dtype.kind not in "biuf" or data.ndim not in (2, 3) or not data.size:
        raise ValueError("A must be a nonempty real 2-D image or 3-D volume")
    data = data.astype(np.float64)
    if np.isnan(data).any():
        raise ValueError("A must not contain NaN")
    default = 8 if data.ndim == 2 else 26
    connectivity = default if conn is None else _integer(conn, 1, "Connectivity")
    allowed = (4, 8) if data.ndim == 2 else (6, 18, 26)
    if connectivity not in allowed:
        raise ValueError(f"Connectivity must be one of {allowed}")
    order = {4: 1, 8: 2, 6: 1, 18: 2, 26: 3}[connectivity]
    structure = ndimage.generate_binary_structure(data.ndim, order)
    offsets = [tuple(np.subtract(p, 1)) for p in np.argwhere(structure) if any(p != 1)]
    # regional minima: plateaus that have no lower neighbor
    equal_label = np.zeros(data.shape, dtype=np.int64)
    next_label = 0
    for value in np.unique(data):
        mask = data == value
        parts, n = ndimage.label(mask, structure=structure)
        equal_label[mask] = parts[mask] + next_label
        next_label += n
    lower = ndimage.minimum_filter(data, footprint=structure, mode="constant", cval=np.inf)
    not_minimum = np.unique(equal_label[lower < data])
    is_minimum = ~np.isin(equal_label, not_minimum)
    markers_cm, _ = ndimage.label(is_minimum.T if data.ndim == 2 else np.transpose(is_minimum), structure=structure)
    markers = markers_cm.T if data.ndim == 2 else np.transpose(markers_cm)
    labels = markers.astype(np.int64)
    visited = markers > 0
    queue = []
    serial = 0
    shape = data.shape

    def neighbors(p):
        for off in offsets:
            q = tuple(p[i] + off[i] for i in range(len(shape)))
            if all(0 <= q[i] < shape[i] for i in range(len(shape))):
                yield q

    for p in map(tuple, np.argwhere(markers > 0)):
        for q in neighbors(p):
            if not visited[q]:
                visited[q] = True
                heapq.heappush(queue, (data[q], serial, q))
                serial += 1
    while queue:
        _, _, p = heapq.heappop(queue)
        seen = {labels[q] for q in neighbors(p) if labels[q] > 0}
        if len(seen) == 1:
            labels[p] = seen.pop()
            for q in neighbors(p):
                if not visited[q]:
                    visited[q] = True
                    heapq.heappush(queue, (data[q], serial, q))
                    serial += 1
        # more than one basin meets here: ridge pixel stays 0
    return labels.astype(np.float64)


# ---------------------------------------------------------------- lines, regions, preferences
def houghlines(BW, theta, rho, peaks, *, FillGap=20, MinLength=40):
    """Extract line segments from a binary image using Hough transform peaks.

    theta (degrees) and rho come from hough; peaks are one-based [row, column] bins from
    houghpeaks. Returns a list of dicts with one-based point1/point2 [x, y], theta and rho.
    Segments separated by gaps up to FillGap are merged; those shorter than MinLength are dropped.

    Example: houghlines([[1, 1, 1, 1, 1, 1]], [0, 90], [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5], [[6, 1]], MinLength=2)
    """
    image = np.atleast_2d(np.asarray(BW))
    if image.ndim != 2 or image.dtype.kind not in "biuf":
        raise ValueError("BW must be a 2-D binary image")
    angles = np.asarray(theta, dtype=np.float64).ravel()
    rhos = np.asarray(rho, dtype=np.float64).ravel()
    pk = np.atleast_2d(np.asarray(peaks))
    if pk.size and (pk.ndim != 2 or pk.shape[1] != 2):
        raise ValueError("peaks must be a P-by-2 array of [row, column] bins")
    gap, minimum = _positive(FillGap, "FillGap", allow_zero=True), _positive(MinLength, "MinLength", allow_zero=True)
    step = rhos[1] - rhos[0] if rhos.size > 1 else 1.0
    ys, xs = np.nonzero(image)
    lines = []
    for r_bin, t_bin in (pk.astype(int) if pk.size else []):
        if not (1 <= r_bin <= rhos.size and 1 <= t_bin <= angles.size):
            raise ValueError("peaks refer to bins outside theta/rho")
        t = np.deg2rad(angles[t_bin - 1])
        d = (xs * np.cos(t) + ys * np.sin(t)) / step
        bins = np.sign(d) * np.floor(np.abs(d) + 0.5)
        selected = np.isclose(bins * step, rhos[r_bin - 1], atol=step / 4)
        if not selected.any():
            continue
        px, py = xs[selected].astype(float), ys[selected].astype(float)
        along = px * (-np.sin(t)) + py * np.cos(t)
        order = np.argsort(along, kind="stable")
        px, py = px[order], py[order]
        gaps = np.hypot(np.diff(px), np.diff(py))
        cuts = np.flatnonzero(gaps > gap) + 1
        for start, stop in zip(np.r_[0, cuts], np.r_[cuts, px.size]):
            length = np.hypot(px[stop - 1] - px[start], py[stop - 1] - py[start])
            if length >= minimum:
                lines.append({"point1": np.array([px[start] + 1, py[start] + 1]),
                              "point2": np.array([px[stop - 1] + 1, py[stop - 1] + 1]),
                              "theta": float(angles[t_bin - 1]), "rho": float(rhos[r_bin - 1])})
    return lines


def roipoly(I, c, r):
    """Create a binary mask of a polygonal region of interest.

    c and r are the one-based column and row coordinates of the polygon vertices; the mask has
    the size of I.

    Example: roipoly(zeros(4,4), [1.5, 3.5, 3.5, 1.5], [1.5, 1.5, 3.5, 3.5])
    """
    image = np.atleast_2d(np.asarray(I))
    if image.ndim < 2:
        raise ValueError("I must be an image")
    return poly2mask(c, r, image.shape[0], image.shape[1])


def bwulterode(BW, method="euclidean", conn=8):
    """Compute the ultimate erosion of a binary image.

    The result marks the regional maxima of the distance transform of the foreground; the image
    border counts as background. method is
    'euclidean', 'cityblock', 'chessboard' or 'quasi-euclidean'; conn is 4 or 8.

    Example: bwulterode(ones(5,7))
    """
    image = np.atleast_2d(np.asarray(BW))
    if image.ndim != 2 or image.dtype.kind not in "biuf":
        raise ValueError("BW must be a 2-D binary image")
    foreground = np.pad(image != 0, 1)
    distance = np.asarray(bwdist(~foreground, method), dtype=np.float64)
    return (np.asarray(imregionalmax(distance, conn)).astype(bool) & foreground)[1:-1, 1:-1]


_PREFERENCES = {"ImshowBorder": "loose", "ImshowAxesVisible": "off", "ImshowInitialMagnification": 100,
                "ImtoolStartWithOverview": False, "ImtoolInitialMagnification": "adaptive"}
_CHOICES = {"ImshowBorder": ("loose", "tight"), "ImshowAxesVisible": ("on", "off")}


def iptgetpref(prefname=None):
    """Return an image-processing preference (or the whole preference dictionary).

    Preferences live only for the current process.

    Example: iptgetpref("ImshowBorder")
    """
    if prefname is None:
        return dict(_PREFERENCES)
    if not isinstance(prefname, str):
        raise ValueError("Preference name must be a string")
    matches = [k for k in _PREFERENCES if k.lower() == prefname.lower()]
    if not matches:
        raise ValueError(f"Unknown preference; choose from {tuple(_PREFERENCES)}")
    return _PREFERENCES[matches[0]]


def iptsetpref(prefname, value=None):
    """Set an image-processing preference for the current process.

    ImshowBorder is 'loose' or 'tight', ImshowAxesVisible 'on' or 'off', ImshowInitialMagnification
    a positive number or 'fit', ImtoolStartWithOverview a boolean, ImtoolInitialMagnification
    a positive number, 'adaptive' or 'fit'. Calling with only a name resets it to its default.

    Example: iptsetpref("ImshowBorder", "loose")
    """
    matches = [k for k in _PREFERENCES if isinstance(prefname, str) and k.lower() == prefname.lower()]
    if not matches:
        raise ValueError(f"Unknown preference; choose from {tuple(_PREFERENCES)}")
    key = matches[0]
    defaults = {"ImshowBorder": "loose", "ImshowAxesVisible": "off", "ImshowInitialMagnification": 100,
                "ImtoolStartWithOverview": False, "ImtoolInitialMagnification": "adaptive"}
    if value is None:
        _PREFERENCES[key] = defaults[key]
        return None
    if key in _CHOICES:
        if not isinstance(value, str) or value.lower() not in _CHOICES[key]:
            raise ValueError(f"{key} must be one of {_CHOICES[key]}")
        value = value.lower()
    elif key == "ImtoolStartWithOverview":
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{key} must be a boolean")
        value = bool(value)
    else:
        words = ("fit",) if key == "ImshowInitialMagnification" else ("fit", "adaptive")
        if isinstance(value, str):
            if value.lower() not in words:
                raise ValueError(f"{key} must be a positive number or one of {words}")
            value = value.lower()
        else:
            value = _positive(value, key)
    _PREFERENCES[key] = value
    return None
