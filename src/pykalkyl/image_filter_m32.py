"""M32 filter, kernel, volume-resampling and quality-metric commands."""

import numpy as np
from scipy import ndimage

from .image_util_m32 import choice, coerce, gray, outputs, real, scalar, to_class, vector
from .image import _INTENSITY_TYPES, _image_array, _normalized_intensities


# ---------------------------------------------------------------- Gabor
def _gabor_kernel(wavelength, orientation, bandwidth, aspect):
    lam = scalar(wavelength, "wavelength", 2)
    theta = np.deg2rad(scalar(orientation, "orientation", 0, 360))
    bw = scalar(bandwidth, "SpatialFrequencyBandwidth", 0, exclusive_min=True)
    ar = scalar(aspect, "SpatialAspectRatio", 0, exclusive_min=True)
    sx = lam / np.pi * np.sqrt(np.log(2) / 2) * (2 ** bw + 1) / (2 ** bw - 1)
    sy = sx / ar
    half = int(np.ceil(3 * max(sx, sy)))
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    y = -y                                           # image rows grow downwards, orientation is counterclockwise
    xr = x * np.cos(theta) + y * np.sin(theta)
    yr = -x * np.sin(theta) + y * np.cos(theta)
    env = np.exp(-0.5 * (xr ** 2 / sx ** 2 + yr ** 2 / sy ** 2))
    phase = 2 * np.pi * xr / lam
    return env * np.cos(phase), env * np.sin(phase), sx, sy


def gabor(wavelength, orientation, *, SpatialFrequencyBandwidth=1, SpatialAspectRatio=0.5):
    """Build a complex Gabor kernel (wavelength in pixels per cycle >= 2, orientation in degrees) as a dictionary.

    The Gaussian envelope has sigma_x = wavelength/pi*sqrt(ln2/2)*(2^B+1)/(2^B-1) for bandwidth B (octaves) and
    sigma_y = sigma_x / aspect; the kernel is the square window of half-width ceil(3*max sigma). Fields:
    SpatialKernelReal, SpatialKernelImag, SigmaX, SigmaY and the inputs. Vector arguments give a list.

    Example: gabor(4, 90)
    """
    lams, thetas = np.atleast_1d(real(wavelength, "wavelength")), np.atleast_1d(real(orientation, "orientation"))
    items = []
    for lam in lams:
        for th in thetas:
            re, im, sx, sy = _gabor_kernel(lam, th, SpatialFrequencyBandwidth, SpatialAspectRatio)
            items.append({"Wavelength": float(lam), "Orientation": float(th),
                          "SpatialFrequencyBandwidth": float(SpatialFrequencyBandwidth),
                          "SpatialAspectRatio": float(SpatialAspectRatio), "SigmaX": float(sx), "SigmaY": float(sy),
                          "SpatialKernelReal": re, "SpatialKernelImag": im})
    return items[0] if len(items) == 1 else items


def imgaborfilt(A, wavelength, orientation, *, SpatialFrequencyBandwidth=1, SpatialAspectRatio=0.5, nargout=1):
    """Filter a grayscale image with Gabor kernels and return magnitude and phase (radians) planes.

    Scalar wavelength/orientation give 2-D results; vectors give one plane per combination (wavelength
    varies slowest). Borders are replicated and the kernel is applied as a correlation.

    Example: imgaborfilt(repmat([0, 1, 0, 1, 0, 1, 0, 1], 8, 1), 2, 0)
    """
    img, _ = gray(A, "A")
    lams, thetas = np.atleast_1d(real(wavelength, "wavelength")), np.atleast_1d(real(orientation, "orientation"))
    mags, phases = [], []
    for lam in lams:
        for th in thetas:
            re, im, _, _ = _gabor_kernel(lam, th, SpatialFrequencyBandwidth, SpatialAspectRatio)
            r = ndimage.correlate(img, re, mode="nearest")
            i = ndimage.correlate(img, im, mode="nearest")
            mags.append(np.hypot(r, i))
            phases.append(np.arctan2(i, r))
    if len(mags) == 1:
        return outputs(nargout, mags[0], phases[0])
    return outputs(nargout, np.stack(mags, axis=2), np.stack(phases, axis=2))


# ---------------------------------------------------------------- FIR design
def fsamp2(Hd):
    """Frequency-sampling design of a 2-D FIR kernel of the same size as the desired response.

    Hd samples the response on the freqspace grid (-1..1, DC at index floor(n/2)). The kernel is the real part of
    the shifted inverse DFT, usable with correlation.

    Example: fsamp2([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    """
    h = np.atleast_2d(real(Hd, "Hd"))
    if h.ndim != 2:
        raise ValueError("Hd must be a 2-D array")
    return np.fft.fftshift(np.real(np.fft.ifft2(np.fft.ifftshift(h))))


# ---------------------------------------------------------------- volume resampling
_ORDER = {"nearest": 0, "linear": 1, "cubic": 3}


def _rodrigues(axis, angle_deg):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n == 0:
        raise ValueError("W must be a nonzero axis vector")
    k = axis / n
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.deg2rad(angle_deg)
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * (kx @ kx)


def _volume(V, label="V"):
    arr = np.asarray(V)
    if arr.dtype.kind not in "biuf" or arr.ndim != 3 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must be a finite non-empty 3-D numeric or logical volume")
    return arr


def _cast(values, dtype):
    if dtype.kind == "b":
        return values >= 0.5
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return np.clip(np.rint(values), info.min, info.max).astype(dtype)
    return values.astype(dtype)


def imrotate3(V, angle, W, method="linear", bbox="loose", *, FillValues=0):
    """Rotate a volume counterclockwise by angle degrees about the axis W = [x y z] through its center.

    Axes are x = columns, y = rows, z = planes. method is nearest, linear (default) or cubic; bbox is loose
    (default, grows to hold the result) or crop. FillValues fills voxels mapped outside the input.

    Example: imrotate3(reshape(linspace(1, 64, 64), 4, 4, 4), 90, [0, 0, 1], "nearest", "crop")
    """
    vol = _volume(V)
    ang = scalar(angle, "angle")
    flip = np.diag([1.0, -1.0, 1.0])               # rows grow downwards: rotate as seen on screen (like imrotate)
    rot = flip @ _rodrigues(vector(W, 3, "W"), ang) @ flip
    order = _ORDER[choice(method, tuple(_ORDER), "method")]
    box = choice(bbox, ("loose", "crop"), "bbox")
    fill = scalar(FillValues, "FillValues")
    perm = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], float)       # (row, col, plane) <-> (x, y, z)
    shape = np.array(vol.shape)
    center_in = (shape - 1) / 2
    if box == "crop":
        out_shape = shape
    else:
        half = (shape[[1, 0, 2]] - 1) / 2
        corners = np.array([[sx * half[0], sy * half[1], sz * half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        extent = np.ptp(corners @ rot.T, axis=0)
        out_shape = np.ceil(extent[[1, 0, 2]] + 1 - 1e-9).astype(int)
    center_out = (out_shape - 1) / 2
    matrix = perm @ rot.T @ perm.T                 # maps output index offsets to input index offsets (inverse rotation)
    matrix = np.round(matrix, 12)                  # keeps boundary voxels of exact quarter turns inside
    offset = np.round(center_in - matrix @ center_out, 12)
    out = ndimage.affine_transform(vol.astype(float), matrix, offset=offset, output_shape=tuple(out_shape),
                                   order=order, mode="constant", cval=fill)
    return _cast(out, vol.dtype)


def obliqueslice(V, point, normal, *, Method="linear", OutputSize="limit", FillValues=0, nargout=1):
    """Sample a planar slice through a volume: plane normal = [a b c] through point = [x y z] (one-based; x = column, y = row, z = plane).

    Unit-spaced samples form the slice; OutputSize 'limit' crops to the part inside the volume, 'full' keeps the
    largest square grid. Returns the slice and (second to fourth outputs) the sample coordinates x, y, z.
    Normal [0 0 1] reproduces constant-plane xy slices.

    Example: obliqueslice(reshape(linspace(1, 27, 27), 3, 3, 3), [2, 2, 2], [0, 0, 1])
    """
    vol = _volume(V)
    p = vector(point, 3, "point")
    n = vector(normal, 3, "normal")
    if not n.any():
        raise ValueError("normal must be nonzero")
    n = n / np.linalg.norm(n)
    order = _ORDER[choice(Method, ("nearest", "linear"), "Method")]
    size = choice(OutputSize, ("limit", "full"), "OutputSize")
    fill = scalar(FillValues, "FillValues")
    u = np.cross([0.0, 1.0, 0.0], n)
    u = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(u) < 1e-9 else u / np.linalg.norm(u)
    v = np.cross(n, u)
    shape = np.array(vol.shape)
    diag = int(np.ceil(np.linalg.norm(shape)))
    s = np.arange(-diag, diag + 1)
    ss, tt = np.meshgrid(s, s)
    pts = p[None, None, :] + ss[..., None] * u + tt[..., None] * v      # (x, y, z) one-based
    idx = np.stack([pts[..., 1], pts[..., 0], pts[..., 2]], axis=0) - 1
    inside = np.all((idx >= -1e-9) & (idx <= (shape - 1)[:, None, None] + 1e-9), axis=0)
    if size == "limit":
        if not inside.any():
            raise ValueError("The plane does not intersect the volume")
        rows, cols = np.nonzero(inside)
        sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    else:
        sl = (slice(None), slice(None))
    pts, idx = pts[sl], idx[(slice(None),) + sl]
    out = ndimage.map_coordinates(vol.astype(float), idx.reshape(3, -1), order=order, mode="constant", cval=fill)
    out = _cast(out.reshape(pts.shape[:2]), vol.dtype)
    return outputs(nargout, out, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32),
                   pts[..., 2].astype(np.float32))


# ---------------------------------------------------------------- speckle reduction
def specklefilt(I, *, DegreeOfSmoothing=0.2, NumIterations=30):
    """Reduce speckle with speckle-reducing anisotropic diffusion (SRAD) on a 2-D image.

    DegreeOfSmoothing in (0, 1] scales the diffusion step (stable up to 0.25 per unit), NumIterations sets the
    iterations. The speckle scale comes from the whole image. Output keeps size and class of I.

    Example: specklefilt([[1, 2, 1, 2], [2, 1, 2, 1], [1, 2, 1, 2], [2, 1, 2, 1]], NumIterations=3)
    """
    img, dtype = gray(I)
    deg = scalar(DegreeOfSmoothing, "DegreeOfSmoothing", 0, 1, exclusive_min=True)
    iters = scalar(NumIterations, "NumIterations", 1, integer=True)
    low = img.min()
    j = img - low + 1e-3 if low <= 0 else img.copy()
    shift = img - j
    lam = 0.25 * deg
    for _ in range(iters):
        p = np.pad(j, 1, mode="edge")
        dn, ds = p[:-2, 1:-1] - j, p[2:, 1:-1] - j
        de, dw = p[1:-1, 2:] - j, p[1:-1, :-2] - j
        g2 = (dn ** 2 + ds ** 2 + de ** 2 + dw ** 2) / j ** 2
        lap = (dn + ds + de + dw) / j
        q2 = (0.5 * g2 - lap ** 2 / 16) / (1 + 0.25 * lap) ** 2
        mean = j.mean()
        q02 = j.var() / mean ** 2 if mean > 0 else 0.0
        if q02 <= 0:
            break
        c = np.clip(1 / (1 + (q2 - q02) / (q02 * (1 + q02))), 0, 1)
        cp = np.pad(c, 1, mode="edge")
        j = j + lam * (cp[2:, 1:-1] * ds + c * dn + cp[1:-1, 2:] * de + c * dw)
    return to_class(j + shift, dtype)


# ---------------------------------------------------------------- multiscale SSIM
def _quality_pair(I, Iref, ndim):
    a, b = _image_array(coerce(I), _INTENSITY_TYPES), _image_array(coerce(Iref), _INTENSITY_TYPES)
    if a.shape != b.shape or a.ndim != ndim:
        raise ValueError(f"I and Iref must be {ndim}-D arrays of the same size")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Inputs must be finite")
    return a, b


def _ms(I, Iref, ndim, NumScales, ScaleWeights, Sigma, DynamicRange, nargout):
    a, b = _quality_pair(I, Iref, ndim)
    scales = scalar(NumScales, "NumScales", 1, integer=True)
    if ScaleWeights is None:
        x = np.arange(scales) - (scales - 1) / 2
        weights = np.exp(-x ** 2 / 2)
    else:
        weights = real(ScaleWeights, "ScaleWeights").ravel()
        if weights.size != scales or np.any(weights < 0) or not weights.any():
            raise ValueError("ScaleWeights must be non-negative with one element per scale")
    weights = weights / weights.sum()
    sigma = scalar(Sigma, "Sigma", 0, exclusive_min=True)
    if DynamicRange is None:
        span = (np.iinfo(a.dtype).max - np.iinfo(a.dtype).min) if a.dtype.kind in "iu" else 1.0
    else:
        span = scalar(DynamicRange, "DynamicRange", 0, exclusive_min=True)
    x, y = a.astype(float), b.astype(float)
    c1, c2 = (0.01 * span) ** 2, (0.03 * span) ** 2
    score, maps = 1.0, []
    for s in range(scales):
        if min(x.shape) < 2 and s < scales - 1:
            raise ValueError("The image is too small for this many scales")
        mom = lambda v: ndimage.gaussian_filter(v, sigma, mode="nearest", truncate=3)
        ux, uy = mom(x), mom(y)
        vx, vy = np.maximum(mom(x * x) - ux ** 2, 0), np.maximum(mom(y * y) - uy ** 2, 0)
        cov = mom(x * y) - ux * uy
        lum = (2 * ux * uy + c1) / (ux ** 2 + uy ** 2 + c1)
        cs = (2 * cov + c2) / (vx + vy + c2)
        maps.append(lum * cs)
        term = np.mean(cs * lum) if s == scales - 1 else np.mean(cs)
        if s == scales - 1:
            term = np.mean(lum) * np.mean(cs) if scales == 1 else np.mean(lum) * np.mean(cs)
        score *= max(term, 0.0) ** weights[s]
        if s < scales - 1:
            cut = tuple(slice(0, (n // 2) * 2) for n in x.shape)
            x, y = x[cut], y[cut]
            for ax in range(ndim):
                x = 0.5 * (np.take(x, range(0, x.shape[ax], 2), axis=ax) + np.take(x, range(1, x.shape[ax], 2), axis=ax))
                y = 0.5 * (np.take(y, range(0, y.shape[ax], 2), axis=ax) + np.take(y, range(1, y.shape[ax], 2), axis=ax))
    return outputs(nargout, float(score), maps)


def multissim(I, Iref, *, NumScales=5, ScaleWeights=None, Sigma=1.5, DynamicRange=None, nargout=1):
    """Multiscale structural similarity of two 2-D images (1 means identical).

    At each of NumScales dyadic scales (2-by-2 averaging between scales) the Gaussian-window (Sigma) contrast-structure
    mean is taken; the last scale also uses luminance. Scores are combined as a product raised to the normalized
    ScaleWeights (default Gaussian over scales, sigma 1). Second output: per-scale local similarity maps (list).

    Example: multissim(sin(reshape(linspace(1, 2304, 2304), 48, 48)), sin(reshape(linspace(1, 2304, 2304), 48, 48) * 1.7), NumScales=2)
    """
    return _ms(I, Iref, 2, NumScales, ScaleWeights, Sigma, DynamicRange, nargout)


def multissim3(I, Iref, *, NumScales=5, ScaleWeights=None, Sigma=1.5, DynamicRange=None, nargout=1):
    """Multiscale structural similarity of two 3-D volumes; same procedure as multissim with 3-D windows and scale reduction.

    Example: multissim3(sin(reshape(linspace(1, 512, 512), 8, 8, 8)), sin(reshape(linspace(1, 512, 512), 8, 8, 8) * 1.7), NumScales=2)
    """
    return _ms(I, Iref, 3, NumScales, ScaleWeights, Sigma, DynamicRange, nargout)
