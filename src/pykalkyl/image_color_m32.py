"""M32 color, illuminant, sensor-mosaic and blending commands."""

import numpy as np
from scipy import ndimage

from .image_color import _BRADFORD, _D65, _WHITES, _color_matrix, _space, _transfer
from .image_util_m32 import binary, choice, coerce, gray, outputs, real, rgb, scalar, to_class, vector
from .image import _INTENSITY_TYPES, _image_array, _normalized_intensities


def _channels(A, mask, label="A"):
    img, _ = rgb(A, label)
    if mask is None:
        keep = np.ones(img.shape[:2], bool)
    else:
        keep = binary(mask, "Mask")
        if keep.shape != img.shape[:2]:
            raise ValueError("Mask must match the image size")
    if not keep.any():
        raise ValueError("Mask selects no pixels")
    return img[keep]


def illumgray(A, percentile=1, *, Mask=None, Norm=1):
    """Gray-world illuminant estimate (row [R G B]) from an RGB image.

    Per channel, values below the bottom and above the top percentile are ignored; the estimate is the
    p-norm mean (Norm, default 1) of what remains. percentile is a scalar in [0, 50] or [bottom top]. Input
    should be linear RGB; Mask restricts the pixels used.

    Example: illumgray(cat(3, 0.2 * ones(4, 4), 0.4 * ones(4, 4), 0.8 * ones(4, 4)))
    """
    px = _channels(A, Mask)
    p = real(percentile, "percentile").ravel()
    if p.size == 1:
        if not 0 <= p[0] <= 50:
            raise ValueError("A scalar percentile must lie in [0, 50]")
        low, high = p[0], p[0]
    elif p.size == 2:
        low, high = p
        if low < 0 or high < 0 or low >= 100 or high >= 100 or low + high > 100:
            raise ValueError("percentile must give [bottom top] in [0, 100) with sum at most 100")
    else:
        raise ValueError("percentile must be a scalar or a two-element vector")
    norm = scalar(Norm, "Norm", 0, exclusive_min=True)
    out = np.zeros(3)
    for c in range(3):
        v = px[:, c]
        lo, hi = np.percentile(v, low), np.percentile(v, 100 - high)
        v = v[(v >= lo) & (v <= hi)]
        out[c] = np.mean(np.abs(v) ** norm) ** (1 / norm)
    return out.reshape(1, 3)


def illumwhite(A, topPercentile=1, *, Mask=None):
    """White-patch illuminant estimate (row [R G B]): per channel, the mean of the brightest topPercentile percent.

    topPercentile lies in [0, 100); 0 gives the channel maxima. Input should be linear RGB.

    Example: illumwhite(cat(3, [[0.1, 0.5], [0.2, 0.6]], [[0.2, 0.4], [0.1, 0.8]], [[0.3, 0.3], [0.9, 0.5]]), 0)
    """
    px = _channels(A, Mask)
    top = scalar(topPercentile, "topPercentile", 0)
    if top >= 100:
        raise ValueError("topPercentile must be below 100")
    out = np.zeros(3)
    for c in range(3):
        v = px[:, c]
        out[c] = v.max() if top == 0 else v[v >= np.percentile(v, 100 - top)].mean()
    return out.reshape(1, 3)


def illumpca(A, percentage=3.5, *, Mask=None):
    """Illuminant direction (unit-length row [R G B]) from PCA of the darkest and brightest colors.

    Colors are ranked by their projection on the mean color; the lowest and highest percentage percent
    are kept and the first principal axis of that subset (sign chosen positive) is returned.

    Example: illumpca(cat(3, [[0.1, 0.5, 0.9, 0.3]], [[0.05, 0.25, 0.45, 0.15]], [[0.02, 0.1, 0.18, 0.06]]), 50)
    """
    px = _channels(A, Mask)
    pct = scalar(percentage, "percentage", 0, 50, exclusive_min=True)
    mean = px.mean(axis=0)
    if np.linalg.norm(mean) == 0:
        raise ValueError("The image is entirely black")
    score = px @ (mean / np.linalg.norm(mean))
    order = np.argsort(score, kind="stable")
    n = max(1, int(np.ceil(len(px) * pct / 100)))
    subset = px[np.concatenate([order[:n], order[-n:]])]
    centered = subset - subset.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    axis = axis if axis.sum() >= 0 else -axis
    return (axis / np.linalg.norm(axis)).reshape(1, 3)


def chromadapt(A, illuminant, *, ColorSpace="srgb", Method="bradford"):
    """Neutralize a color cast given the RGB value of the scene illuminant.

    The illuminant ([R G B], in the same encoding as A) is mapped to neutral in linear light with a Bradford
    or von Kries cone transform, or by plain channel gains ('simple'); luminance of the illuminant is kept.
    ColorSpace is srgb, adobe-rgb-1998, prophoto-rgb or linear-rgb. The output keeps the class of A.

    Example: chromadapt(cat(3, 0.8, 0.6, 0.4), [0.8, 0.6, 0.4])
    """
    img, dtype = rgb(A)
    space = _space(ColorSpace, linear=True)
    method = choice(Method, ("bradford", "vonkries", "simple"), "Method")
    ill = vector(illuminant, 3, "illuminant")
    if np.any(ill < 0) or not ill.any():
        raise ValueError("illuminant must be non-negative and nonzero")
    scale = np.iinfo(dtype).max if dtype.kind in "iu" and np.max(ill) > 1 else 1.0
    ill_lin = _transfer(ill / scale, space, encode=False)
    to_xyz = _color_matrix(space, "d65")
    lum = to_xyz[1] @ ill_lin
    lin = _transfer(img, space, encode=False)
    if lum <= 0:
        raise ValueError("illuminant has no luminance")
    if method == "simple":
        out = lin * (lum / np.maximum(ill_lin, 1e-12))
    else:
        cone = _BRADFORD if method == "bradford" else np.array(
            [[0.40024, 0.7076, -0.08081], [-0.2263, 1.16532, 0.0457], [0.0, 0.0, 0.91822]])
        src = cone @ (to_xyz @ ill_lin)
        dst = cone @ (to_xyz @ np.full(3, lum))
        gain = np.linalg.inv(to_xyz) @ np.linalg.inv(cone) @ np.diag(dst / src) @ cone @ to_xyz
        out = lin @ gain.T
    out = _transfer(np.clip(out, 0, 1), space, encode=True)
    return to_class(out, dtype)


# ---------------------------------------------------------------- wide-gamut video RGB
_PRIMARIES_2020 = np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]])
_M1, _M2 = 2610 / 16384, 2523 / 4096 * 128
_C1, _C2, _C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
_HA, _HB, _HC = 0.17883277, 0.28466892, 0.55991073


def _bt2020_matrix(white):
    prim = np.column_stack((_PRIMARIES_2020, 1 - _PRIMARIES_2020.sum(1)))
    base = (prim / prim[:, 1:2]).T
    d65 = np.array(_D65, dtype=float)
    mat = base @ np.diag(np.linalg.solve(base, d65))
    if isinstance(white, str):
        key = white.lower()
        if key not in _WHITES:
            raise ValueError("Unsupported white point")
        target = np.array(_WHITES[key], dtype=float)
    else:
        target = vector(white, 3, "WhitePoint")
    if np.allclose(target, d65):
        return mat
    ca, cb = _BRADFORD @ d65, _BRADFORD @ target
    return np.linalg.inv(_BRADFORD) @ np.diag(cb / ca) @ _BRADFORD @ mat


def _range(bps):
    if bps not in (10, 12):
        raise ValueError("BPS must be 10 or 12")
    return (64.0, 940.0) if bps == 10 else (256.0, 3760.0)


def _linearize(signal, fcn):
    s = np.clip(signal, 0, 1)
    if fcn == "pq":
        p = s ** (1 / _M2)
        return (np.maximum(p - _C1, 0) / (_C2 - _C3 * p)) ** (1 / _M1)
    return np.where(s <= 0.5, s * s / 3, (np.exp((s - _HC) / _HA) + _HB) / 12)


def _delinearize(linear, fcn):
    x = np.clip(linear, 0, None)
    if fcn == "pq":
        p = x ** _M1
        return ((_C1 + _C2 * p) / (1 + _C3 * p)) ** _M2
    return np.where(x <= 1 / 12, np.sqrt(3 * x), _HA * np.log(np.maximum(12 * x - _HB, 1e-300)) + _HC)


def _wide_options(ColorSpace, LinearizationFcn):
    choice(ColorSpace, ("bt.2020", "bt.2100"), "ColorSpace")
    return choice(LinearizationFcn, ("pq", "hlg"), "LinearizationFcn")


def rgbwide2xyz(RGB, BPS, *, ColorSpace="BT.2020", WhitePoint="d65", LinearizationFcn="PQ"):
    """Convert 10- or 12-bit wide-gamut (BT.2020/2100) code values to CIE XYZ.

    Codes use the narrow video range (64..940 or 256..3760), are mapped to a nonlinear signal in [0, 1],
    linearized with the PQ curve (10000-nit scale) or the HLG inverse curve, and multiplied by the BT.2020
    primaries matrix for the chosen white. RGB is an array of triplets along the last axis.

    Example: rgbwide2xyz([[940, 940, 940]], 10)
    """
    fcn = _wide_options(ColorSpace, LinearizationFcn)
    low, high = _range(int(scalar(BPS, "BPS", integer=True)))
    data = real(RGB, "RGB")
    if data.ndim < 1 or data.shape[-1] != 3:
        raise ValueError("RGB must have three channels along the last axis")
    lin = _linearize((data - low) / (high - low), fcn)
    return lin @ _bt2020_matrix(WhitePoint).T


def xyz2rgbwide(XYZ, BPS, *, ColorSpace="BT.2020", WhitePoint="d65", LinearizationFcn="PQ"):
    """Convert CIE XYZ triplets to rounded 10- or 12-bit wide-gamut code values (inverse of rgbwide2xyz).

    Results are clipped to the narrow video range and returned as uint16.

    Example: xyz2rgbwide([[0.9505, 1.0, 1.089]], 10)
    """
    fcn = _wide_options(ColorSpace, LinearizationFcn)
    low, high = _range(int(scalar(BPS, "BPS", integer=True)))
    data = real(XYZ, "XYZ")
    if data.ndim < 1 or data.shape[-1] != 3:
        raise ValueError("XYZ must have three channels along the last axis")
    lin = data @ np.linalg.inv(_bt2020_matrix(WhitePoint)).T
    signal = _delinearize(lin, fcn) * (high - low) + low
    return np.clip(np.round(signal), low, high).astype(np.uint16)


# ---------------------------------------------------------------- contrast and quantization
def decorrstretch(A, *, Mode="correlation", TargetMean=None, TargetSigma=None, Tol=None):
    """Decorrelation stretch of an RGB or multiband image.

    Bands are decorrelated through the eigenvectors of the correlation (default) or covariance matrix,
    whitened, then rescaled to TargetSigma and shifted to TargetMean (defaults: the band statistics). Tol
    adds a per-band linear stretch saturating Tol and 1-Tol quantiles. Output keeps the class of A.

    Example: decorrstretch(cat(3, [[0.2, 0.4], [0.3, 0.5]], [[0.25, 0.45], [0.3, 0.55]], [[0.9, 0.2], [0.4, 0.1]]))
    """
    data = _image_array(coerce(A), _INTENSITY_TYPES)
    if data.ndim != 3 or data.shape[2] < 2 or not np.all(np.isfinite(data)):
        raise ValueError("A must be a finite M-by-N-by-nBands image with at least two bands")
    dtype = data.dtype
    mode = choice(Mode, ("correlation", "covariance"), "Mode")
    img = _normalized_intensities(data)
    bands = img.shape[2]
    x = img.reshape(-1, bands)
    if len(x) < 2:
        raise ValueError("At least two pixels are required")
    mean, sigma = x.mean(0), x.std(0, ddof=1)
    tmean = mean if TargetMean is None else np.broadcast_to(real(TargetMean, "TargetMean"), (bands,))
    tsigma = sigma if TargetSigma is None else np.broadcast_to(real(TargetSigma, "TargetSigma"), (bands,))
    if np.any(tsigma < 0):
        raise ValueError("TargetSigma must be positive")
    safe = np.where(sigma > 0, sigma, 1.0)
    z = (x - mean) / safe if mode == "correlation" else x - mean
    cov = np.cov(z, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-12)
    whiten = vecs @ np.diag(vals ** -0.5) @ vecs.T
    out = z @ whiten.T
    out = out * np.where(sigma > 0, tsigma, 0) + tmean
    if Tol is not None:
        t = real(Tol, "Tol").ravel()
        lo_q, hi_q = (t[0], 1 - t[0]) if t.size == 1 else (t[0], t[1]) if t.size == 2 else (None, None)
        if lo_q is None or not 0 <= lo_q < hi_q <= 1:
            raise ValueError("Tol must be a scalar in [0, 0.5) or [low high] within [0, 1]")
        for b in range(bands):
            lo, hi = np.quantile(out[:, b], [lo_q, hi_q])
            out[:, b] = np.clip((out[:, b] - lo) / (hi - lo), 0, 1) if hi > lo else 0
    out = out.reshape(img.shape)
    if dtype.kind not in "iu" and Tol is not None:
        out = np.clip(out, 0, 1)
    return to_class(out, dtype)


def rgb2ind(RGB, tol, *, nargout=1):
    """Quantize an RGB image on a uniform grid; returns zero-based indices and the colormap of used colors.

    tol in (0, 1] sets the cell size: each channel uses floor(1/tol)+1 equally spaced levels. Indices are
    uint8 for up to 256 colors, else uint16. Only the minimum-variance (count) form is not provided.

    Example: rgb2ind(cat(3, [[0, 1]], [[0, 1]], [[0, 1]]), 0.5, nargout=2)
    """
    img, _ = rgb(RGB, "RGB")
    t = scalar(tol, "tol", 0, 1, exclusive_min=True)
    levels = int(np.floor(1 / t)) + 1
    q = np.rint(np.clip(img, 0, 1) * (levels - 1)).astype(int)
    code = (q[..., 0] * levels + q[..., 1]) * levels + q[..., 2]
    used, inverse = np.unique(code, return_inverse=True)
    cmap = np.column_stack((used // (levels * levels), (used // levels) % levels, used % levels)) / max(levels - 1, 1)
    index = inverse.reshape(code.shape).astype(np.uint8 if len(used) <= 256 else np.uint16)
    return outputs(nargout, index, cmap)


# ---------------------------------------------------------------- Bayer mosaics
_PATTERN = {"rggb": "rggb", "bggr": "bggr", "grbg": "grbg", "gbrg": "gbrg"}


def _masks(shape, pattern):
    colors = np.empty(shape, dtype="U1")
    for k, ch in enumerate(pattern):
        colors[k // 2::2, k % 2::2] = ch
    return colors


def demosaic(bayer, sensorAlignment, *, BitsPerSample=None):
    """Reconstruct an RGB image from a Bayer mosaic with gradient-corrected linear interpolation (Malvar-He-Cutler).

    sensorAlignment names the top-left 2-by-2 block read row by row: 'gbrg', 'grbg', 'bggr' or 'rggb'.
    Input is an M-by-N (M, N >= 5) uint8/uint16/uint32 array; the result keeps the class, clipped to the
    BitsPerSample range (default: full class range).

    Example: demosaic(uint8([[10, 20, 10, 20, 10], [20, 30, 20, 30, 20], [10, 20, 10, 20, 10], [20, 30, 20, 30, 20], [10, 20, 10, 20, 10]]), "rggb")
    """
    arr = np.asarray(bayer)
    if arr.dtype.type not in (np.uint8, np.uint16, np.uint32) or arr.ndim != 2 or min(arr.shape) < 5:
        raise ValueError("bayer must be a uint8, uint16 or uint32 matrix of at least 5-by-5")
    pattern = choice(sensorAlignment, tuple(_PATTERN), "sensorAlignment")
    default_bits = arr.dtype.itemsize * 8
    bits = default_bits if BitsPerSample is None else scalar(BitsPerSample, "BitsPerSample", 1, integer=True)
    raw = arr.astype(float)
    col = _masks(raw.shape, pattern)

    def kernel(rows):
        return np.array(rows, dtype=float) / 8.0

    g_at_rb = kernel([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]])
    horizontal = kernel([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]])
    vertical = horizontal.T
    diagonal = kernel([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]])
    f = {k: ndimage.correlate(raw, v, mode="mirror") for k, v in
         (("g", g_at_rb), ("h", horizontal), ("v", vertical), ("d", diagonal))}
    # for a green site, "same row as red" decides which neighbours carry the other colors
    row_has_red = np.zeros(raw.shape, bool)
    for r in range(2):
        if "r" in pattern[2 * r:2 * r + 2]:
            row_has_red[r::2, :] = True
    green = col == "g"
    out = np.zeros(raw.shape + (3,))
    out[..., 1] = np.where(green, raw, f["g"])
    for ch, idx, other in (("r", 0, "b"), ("b", 2, "r")):
        same_row = row_has_red if ch == "r" else ~row_has_red
        plane = np.where(col == ch, raw, 0.0)
        plane = np.where(green & same_row, f["h"], plane)
        plane = np.where(green & ~same_row, f["v"], plane)
        plane = np.where(col == other, f["d"], plane)
        out[..., idx] = plane
    top = 2.0 ** bits - 1
    return np.clip(np.rint(out), 0, top).astype(arr.dtype)


def raw2planar(cfa):
    """Split a color-filter-array image into four half-size planes in 2-by-2 block order (top-left, top-right, bottom-left, bottom-right).

    Input must have even size; output is (M/2)-by-(N/2)-by-4 with the input class.

    Example: raw2planar([[1, 2], [3, 4]])
    """
    a = np.atleast_2d(np.asarray(cfa))
    if a.dtype.kind not in "biuf" or a.ndim != 2 or a.shape[0] % 2 or a.shape[1] % 2:
        raise ValueError("cfa must be a numeric matrix with even dimensions")
    return np.stack([a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2]], axis=2)


def planar2raw(I):
    """Interleave four planes (block order top-left, top-right, bottom-left, bottom-right) into one mosaic of twice the size.

    Inverse of raw2planar.

    Example: planar2raw(cat(3, 1, 2, 3, 4))
    """
    a = np.asarray(I)
    if a.dtype.kind not in "biuf" or a.ndim != 3 or a.shape[2] != 4:
        raise ValueError("I must be an M-by-N-by-4 numeric array")
    out = np.zeros((2 * a.shape[0], 2 * a.shape[1]), dtype=a.dtype)
    out[0::2, 0::2], out[0::2, 1::2], out[1::2, 0::2], out[1::2, 1::2] = (a[..., k] for k in range(4))
    return out


# ---------------------------------------------------------------- blending
def imblend(fg, bg, mask=None, *, Mode="alpha", Location=(1, 1), ForegroundOpacity=0.7):
    """Place a foreground patch on a background at Location = [column row] (one-based top-left corner).

    Modes: alpha (default; opacity ForegroundOpacity), min, max, average, overlay. Only pixels where mask is
    true change. Both images are gray or RGB with matching channels; the output has the class of bg.

    Example: imblend([[1, 1], [1, 1]], zeros(4, 4), Location=[2, 2], ForegroundOpacity=0.5)
    """
    f_arr, b_arr = _image_array(coerce(fg), _INTENSITY_TYPES), _image_array(coerce(bg), _INTENSITY_TYPES)
    if f_arr.ndim != b_arr.ndim or f_arr.ndim not in (2, 3) or (f_arr.ndim == 3 and f_arr.shape[2] != b_arr.shape[2]):
        raise ValueError("fg and bg must both be grayscale or have the same number of channels")
    mode = choice(Mode, ("alpha", "min", "max", "average", "overlay", "guided", "poisson", "poissonmixgradients"), "Mode")
    if mode in ("guided", "poisson", "poissonmixgradients"):
        raise ValueError(f"Mode '{Mode}' is not supported")
    col, row = (int(v) for v in vector(Location, 2, "Location"))
    h, w = f_arr.shape[:2]
    if col < 1 or row < 1 or row - 1 + h > b_arr.shape[0] or col - 1 + w > b_arr.shape[1]:
        raise ValueError("The foreground must fit inside the background at Location")
    opacity = scalar(ForegroundOpacity, "ForegroundOpacity", 0, 1, exclusive_min=True)
    f, b = _normalized_intensities(f_arr), _normalized_intensities(b_arr)
    region = b[row - 1:row - 1 + h, col - 1:col - 1 + w]
    if mask is None:
        m = np.ones((h, w), bool)
    else:
        m = binary(mask, "mask")
        if m.shape != (h, w):
            raise ValueError("mask must match the foreground size")
    if mode == "alpha":
        blended = (1 - opacity) * region + opacity * f
    elif mode == "min":
        blended = np.minimum(region, f)
    elif mode == "max":
        blended = np.maximum(region, f)
    elif mode == "average":
        blended = 0.5 * (region + f)
    else:
        blended = np.where(region < 0.5, 2 * region * f, 1 - 2 * (1 - region) * (1 - f))
    sel = m if f.ndim == 2 else m[..., None]
    out = b.copy()
    out[row - 1:row - 1 + h, col - 1:col - 1 + w] = np.where(sel, blended, region)
    return to_class(out, b_arr.dtype)
