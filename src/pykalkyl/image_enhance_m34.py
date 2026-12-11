"""M34 image enhancement, filtering and restoration commands."""

import numpy as np
from scipy import ndimage as ndi
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve

from .image_util_m34 import (box_mean, choice, gauss_down, guided_filter, image_any, luminance, real, resize_to,
                             scalar, to_class, vector)


# ----------------------------------------------------------------------------- ridge filters

def _hessian(a, sigma):
    """Gaussian-smoothed Hessian entries as an array of shape (ndim, ndim) + a.shape."""
    n = a.ndim
    h = np.empty((n, n) + a.shape)
    for i in range(n):
        for j in range(i, n):
            order = [0] * n
            order[i] += 1
            order[j] += 1
            h[i, j] = h[j, i] = ndi.gaussian_filter(a, sigma, order=order, mode="nearest")
    return h


def _array_float(value, label, ndims=(2, 3)):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or a.ndim not in ndims or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must be a finite numeric array with {' or '.join(map(str, ndims))} dimensions")
    a = a.astype(float)
    if np.asarray(value).dtype.kind in "iu" and isinstance(value, np.ndarray):
        info = np.iinfo(np.asarray(value).dtype)
        a = (a - info.min) / (info.max - info.min)
    return a


def maxhessiannorm(I, sigma=2):
    """Largest Frobenius norm of the Gaussian-smoothed Hessian over an image or volume.

    The image is smoothed with a Gaussian of the given standard deviation (default 2) and the second
    derivatives are combined into the Frobenius norm at every sample; the maximum is returned as a
    scalar. The value is useful as a reference for the sensitivity of ridge detectors. Entries are not
    scale-normalized.

    Example: maxhessiannorm(magic(8) / 64, 1)
    """
    a = _array_float(I, "I")
    s = scalar(sigma, "sigma", 0, exclusive_min=True)
    norm = np.sqrt((_hessian(a, s) ** 2).sum(axis=(0, 1)))
    m = int(np.ceil(3 * s))
    if all(n > 2 * m + 2 for n in a.shape):
        norm = norm[(slice(m, -m),) * a.ndim]
    return float(norm.max())


def fibermetric(I, thickness=4, *, StructureSensitivity=None, ObjectPolarity="bright"):
    """Multi-scale tubular-structure (vesselness) measure for 2-D images and 3-D volumes.

    thickness is a scalar or vector of structure widths in pixels; each is mapped to a Gaussian scale of
    width/(2*sqrt(3)). Eigenvalues of the scale-normalized Hessian give the classical Frangi response, and
    the maximum over all scales is returned. StructureSensitivity is the saturation constant of the
    second-order structureness term (default: half of the largest normalized Hessian norm over the scales).
    ObjectPolarity is "bright" or "dark".

    Example: fibermetric(padarray(ones(1, 15), [7, 0]), 3)
    """
    a = _array_float(I, "I")
    widths = real(thickness, "thickness").reshape(-1)
    if widths.size == 0 or np.any(widths <= 0):
        raise ValueError("thickness must contain positive widths")
    pol = choice(ObjectPolarity, ("bright", "dark"), "ObjectPolarity")
    scales = widths / (2 * np.sqrt(3))
    hess = [_hessian(a, s) * s ** 2 for s in scales]
    if StructureSensitivity is None:
        c = 0.5 * max(float(np.sqrt((h ** 2).sum(axis=(0, 1))).max()) for h in hess)
    else:
        c = scalar(StructureSensitivity, "StructureSensitivity", 0, exclusive_min=True)
    c = c if c > 0 else 1.0
    best = np.zeros(a.shape)
    for h in hess:
        n = a.ndim
        mat = np.moveaxis(h, (0, 1), (-2, -1))
        lam = np.linalg.eigvalsh(mat)
        lam = np.take_along_axis(lam, np.argsort(np.abs(lam), axis=-1), axis=-1)
        if pol == "dark":
            lam = -lam
        s2 = (lam ** 2).sum(axis=-1)
        eps = 1e-12
        if n == 2:
            l1, l2 = lam[..., 0], lam[..., 1]
            v = np.exp(-(l1 / (l2 - np.sign(l2) * eps + (l2 == 0) * eps)) ** 2 / (2 * 0.5 ** 2))
            v = v * (1 - np.exp(-s2 / (2 * c ** 2)))
            v = np.where(l2 < 0, v, 0.0)
        else:
            l1, l2, l3 = lam[..., 0], lam[..., 1], lam[..., 2]
            ra = np.abs(l2) / (np.abs(l3) + eps)
            rb = np.abs(l1) / (np.sqrt(np.abs(l2 * l3)) + eps)
            v = (1 - np.exp(-ra ** 2 / (2 * 0.5 ** 2))) * np.exp(-rb ** 2 / (2 * 0.5 ** 2))
            v = v * (1 - np.exp(-s2 / (2 * c ** 2)))
            v = np.where((l2 < 0) & (l3 < 0), v, 0.0)
        best = np.maximum(best, v)
    return best


# ----------------------------------------------------------------------------- 2-D FIR design

def _freqspace(n):
    k = np.arange(-n, n, 2) if n % 2 == 0 else np.arange(-n + 1, n, 2)
    return k / n


def _ideal_response(Hd, shape):
    hd = real(Hd, "Hd")
    if hd.ndim != 2 or min(hd.shape) < 2:
        raise ValueError("Hd must be a 2-D array of frequency samples with at least two rows and columns")
    wr, wc = _freqspace(hd.shape[0]), _freqspace(hd.shape[1])
    nr = np.arange(shape[0]) - (shape[0] - 1) / 2
    nc = np.arange(shape[1]) - (shape[1] - 1) / 2
    er = np.exp(1j * np.pi * np.outer(nr, wr))
    ec = np.exp(1j * np.pi * np.outer(wc, nc))
    return np.real(er @ hd @ ec) / hd.size


def fwind2(Hd, win):
    """2-D FIR filter by the window method from a sampled frequency response and a 2-D window.

    Hd holds samples of the desired response on a regular grid over [-1, 1) in both directions (1 is half
    the sampling rate); win is the 2-D window. The ideal impulse response, obtained by inverse
    Fourier summation, is multiplied by the window and has its size. Returns the coefficient matrix.

    Example: fwind2(ones(9, 9), hamming(5) * hamming(5).T)
    """
    w = real(win, "win")
    if w.ndim != 2 or w.size == 0:
        raise ValueError("win must be a nonempty 2-D window")
    return _ideal_response(Hd, w.shape) * w


def fwind1(Hd, win, win2=None):
    """2-D FIR filter by the window method with a 1-D window rotated into 2-D.

    Hd are frequency samples over [-1, 1) in both directions. With one window vector win (length P) the
    2-D window is its radial rotation (linear interpolation of the window at distance sqrt(n1^2+n2^2) from the
    center, zero outside) and the filter is P-by-P. With two vectors the window is their outer product
    and the filter is len(win)-by-len(win2).

    Example: fwind1(ones(9, 9), hamming(5))
    """
    w1 = real(win, "win").reshape(-1)
    if w1.size < 2:
        raise ValueError("win must contain at least two samples")
    if win2 is None:
        pos = np.arange(w1.size) - (w1.size - 1) / 2
        n = pos
        rad = np.hypot(n[:, None], n[None, :])
        half = w1[pos >= 0] if w1.size % 2 else w1[w1.size // 2:]
        px = pos[pos >= 0]
        w = np.interp(rad, px, half, right=0.0)
    else:
        w2 = real(win2, "win2").reshape(-1)
        if w2.size < 2:
            raise ValueError("win2 must contain at least two samples")
        w = np.outer(w1, w2)
    return _ideal_response(Hd, w.shape) * w


# ----------------------------------------------------------------------------- exposure and contrast

def _laplacian_pyramid(a, levels):
    gp = [a]
    for _ in range(levels - 1):
        gp.append(gauss_down(gp[-1]))
    lp = [gp[i] - resize_to(gp[i + 1], gp[i].shape[:2]) for i in range(levels - 1)]
    return lp + [gp[-1]]


def _gaussian_pyramid(a, levels):
    gp = [a]
    for _ in range(levels - 1):
        gp.append(gauss_down(gp[-1]))
    return gp


def blendexposure(*images, ContrastWeight=1, SaturationWeight=1, ExposureWeight=0, ExposureTarget=0.5):
    """Fuse differently exposed images of one scene into one image by multi-resolution blending.

    Pass two or more images of equal size (gray or RGB). A weight map per image is the product of local
    contrast (Laplacian magnitude), color saturation and closeness of the intensity to ExposureTarget, each
    raised to the corresponding exponent (ContrastWeight, SaturationWeight, ExposureWeight). Weights are
    normalized across the stack and blended on Laplacian pyramids. Returns a double image in [0, 1].

    Example: blendexposure(0.2 * ones(16, 16), 0.8 * ones(16, 16))
    """
    if len(images) < 2:
        raise ValueError("blendexposure needs at least two images")
    imgs = [image_any(im, f"image {k + 1}")[0] for k, im in enumerate(images)]
    if any(i.shape != imgs[0].shape for i in imgs):
        raise ValueError("All images must have the same size and number of channels")
    wc, ws, we = (scalar(v, n, 0) for v, n in ((ContrastWeight, "ContrastWeight"), (SaturationWeight, "SaturationWeight"),
                                                (ExposureWeight, "ExposureWeight")))
    target = scalar(ExposureTarget, "ExposureTarget", 0, 1)
    weights = []
    for im in imgs:
        lum = luminance(im)
        w = np.ones(lum.shape)
        if wc:
            w = w * (np.abs(ndi.laplace(lum, mode="nearest")) + 1e-12) ** wc
        if ws and im.ndim == 3:
            w = w * (im.std(axis=2) + 1e-12) ** ws
        if we:
            w = w * np.exp(-((im - target) ** 2 / (2 * 0.2 ** 2)).sum(axis=-1 if im.ndim == 3 else None)) ** we \
                if im.ndim == 3 else w * np.exp(-(im - target) ** 2 / (2 * 0.2 ** 2)) ** we
        weights.append(w + 1e-12)
    total = np.sum(weights, axis=0)
    weights = [w / total for w in weights]
    shape = imgs[0].shape[:2]
    levels = max(1, min(6, int(np.floor(np.log2(min(shape)))) - 1))
    fused = None
    for im, w in zip(imgs, weights):
        lp = _laplacian_pyramid(im, levels)
        wp = _gaussian_pyramid(w, levels)
        part = [l * (g[..., None] if l.ndim == 3 else g) for l, g in zip(lp, wp)]
        fused = part if fused is None else [f + p for f, p in zip(fused, part)]
    out = fused[-1]
    for lev in range(levels - 2, -1, -1):
        out = fused[lev] + resize_to(out, fused[lev].shape[:2])
    return np.clip(out, 0, 1)


def _remap(i, g, sigma, alpha, beta):
    d = i - g
    ad = np.abs(d)
    detail = g + np.sign(d) * sigma * (ad / sigma) ** alpha
    edge = g + np.sign(d) * (sigma + beta * (ad - sigma))
    return np.where(ad <= sigma, detail, edge)


def _local_laplacian(lum, sigma, alpha, beta, nlevels):
    shape = lum.shape
    pyr = max(1, min(8, int(np.floor(np.log2(min(shape)))) - 1))
    gauss_in = _gaussian_pyramid(lum, pyr)
    refs = np.linspace(0, 1, nlevels)
    out_lap = None
    lap_k = []
    for g in refs:
        lap_k.append(_laplacian_pyramid(_remap(lum, g, sigma, alpha, beta), pyr))
    out = []
    step = refs[1] - refs[0] if nlevels > 1 else 1.0
    for lev in range(pyr):
        gl = np.clip(gauss_in[lev], 0, 1)
        pos = gl / step
        k0 = np.minimum(np.floor(pos).astype(int), nlevels - 2) if nlevels > 1 else np.zeros(gl.shape, int)
        frac = pos - k0
        stack = np.stack([lap_k[k][lev] for k in range(nlevels)])
        r, c = np.indices(gl.shape)
        a = stack[k0, r, c]
        b = stack[np.minimum(k0 + 1, nlevels - 1), r, c]
        out.append((1 - frac) * a + frac * b)
    res = out[-1]
    for lev in range(pyr - 2, -1, -1):
        res = out[lev] + resize_to(res, out[lev].shape)
    return res


def _apply_luminance(image, label, func):
    img, dtype = image_any(image, label)
    if img.ndim == 2:
        out = func(img)
    else:
        lum = luminance(img)
        new = func(lum)
        out = np.clip(img * (new / np.maximum(lum, 1e-6))[..., None], 0, 1)
    return to_class(np.clip(out, 0, 1), dtype)


def locallapfilt(I, sigma, alpha, beta=1, *, NumIntensityLevels=20):
    """Edge-aware detail manipulation with a fast local Laplacian filter.

    sigma separates details from edges (in intensity units of the class range), alpha < 1 boosts details
    and alpha > 1 smooths them, beta < 1 compresses edges and beta > 1 expands them. alpha = beta = 1 leaves the
    image unchanged. The function is evaluated at NumIntensityLevels reference intensities and
    interpolated. For RGB input the luminance is processed and the color ratios are kept.

    Example: locallapfilt(magic(16) / 256, 0.2, 0.5)
    """
    s = scalar(sigma, "sigma", 0, exclusive_min=True)
    al = scalar(alpha, "alpha", 0, exclusive_min=True)
    be = scalar(beta, "beta", 0, exclusive_min=True)
    n = scalar(NumIntensityLevels, "NumIntensityLevels", 2, integer=True)
    return _apply_luminance(I, "I", lambda lum: _local_laplacian(lum, s, al, be, n))


def localcontrast(A, edgeThreshold=0.3, amount=0.5):
    """Enhance (amount < 1) or flatten (amount > 1) local contrast while preserving strong edges.

    Details with a gradient below edgeThreshold (range 0 to 1) are rescaled by the exponent amount through
    the local Laplacian filter; larger steps are left unchanged. amount = 1 returns the input.

    Example: localcontrast(magic(16) / 256, 0.3, 0.5)
    """
    return locallapfilt(A, edgeThreshold, amount, 1)


# ----------------------------------------------------------------------------- haze and tone mapping

def _dark_channel(img, radius):
    dc = img if img.ndim == 2 else img.min(axis=2)
    return ndi.minimum_filter(dc, size=2 * radius + 1, mode="nearest")


def imreducehaze(A, amount=0.9, *, Radius=7, AtmosphericLight=None):
    """Reduce haze with the dark-channel prior and a guided-filter-refined transmission map.

    amount in [0, 1] sets the fraction of haze that is removed. The local minimum over a window of half
    width Radius (default 7) over all channels estimates the haze thickness. AtmosphericLight is the
    scalar or RGB value of the haze color; by default it is taken from the brightest pixels of the 0.1
    percent haziest locations. The input class is returned.

    Example: imreducehaze(0.3 + 0.5 * rand(24, 24, 3, seed=1), 0.8)
    """
    img, dtype = image_any(A, "A")
    amt = scalar(amount, "amount", 0, 1)
    r = scalar(Radius, "Radius", 1, integer=True)
    dc = _dark_channel(img, r)
    if AtmosphericLight is None:
        k = max(1, int(round(dc.size * 0.001)))
        idx = np.argsort(dc.reshape(-1))[-k:]
        flat = img.reshape(-1, 1) if img.ndim == 2 else img.reshape(-1, 3)
        pick = flat[idx]
        light = pick[np.argmax(pick.sum(axis=1))]
    else:
        light = real(AtmosphericLight, "AtmosphericLight").reshape(-1)
        if light.size not in (1, img.shape[-1] if img.ndim == 3 else 1) or np.any(light <= 0):
            raise ValueError("AtmosphericLight must be a positive scalar or one value per channel")
        light = np.broadcast_to(light, (img.shape[-1] if img.ndim == 3 else 1,))
    light = np.maximum(light, 1e-3)
    norm = img / (light if img.ndim == 3 else light[0])
    t = 1 - amt * _dark_channel(norm, r)
    t = np.clip(guided_filter(luminance(img), t, 4 * r, 1e-3), 0.1, 1)
    if img.ndim == 3:
        out = (img - light) / t[..., None] + light
    else:
        out = (img - light[0]) / t + light[0]
    return to_class(np.clip(out, 0, 1), dtype)


def imlocalbrighten(A, amount=0.5, *, Radius=7):
    """Brighten dark regions by applying haze reduction to the inverted image.

    amount in [0, 1] controls the strength (default 0.5); Radius is the half width of the local window.
    The input class is returned.

    Example: imlocalbrighten(0.1 + 0.2 * rand(24, 24, 3, seed=1), 0.6)
    """
    img, dtype = image_any(A, "A")
    amt = scalar(amount, "amount", 0, 1)
    inv = to_class(1 - img, np.dtype(float))
    out = 1 - imreducehaze(inv, amt, Radius=Radius)
    return to_class(np.clip(out, 0, 1), dtype)


def tonemap(HDR, *, AdjustLightness=(0, 1), AdjustSaturation=1, Key=0.18):
    """Global tone mapping of a high-dynamic-range image to a displayable image in [0, 1].

    Uses the log-average luminance scaled to Key, a Reinhard-type curve L(1 + L/Lwhite^2)/(1 + L), keeps the
    color ratios raised to AdjustSaturation, remaps the luminance to the range AdjustLightness and applies
    the sRGB transfer curve. Input is a nonnegative float gray or RGB image.

    Example: tonemap(10 * rand(8, 8, 3, seed=1))
    """
    img = np.asarray(HDR, dtype=float) if np.asarray(HDR).dtype.kind in "biuf" else None
    if img is None or img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3) or not np.all(np.isfinite(img)) \
            or img.min() < 0:
        raise ValueError("HDR must be a nonnegative finite gray or RGB image")
    lo, hi = vector(AdjustLightness, 2, "AdjustLightness")
    if not 0 <= lo < hi <= 1:
        raise ValueError("AdjustLightness must be [low high] with 0 <= low < high <= 1")
    sat = scalar(AdjustSaturation, "AdjustSaturation", 0)
    key = scalar(Key, "Key", 0, exclusive_min=True)
    lum = luminance(img)
    avg = np.exp(np.mean(np.log(lum + 1e-6)))
    ls = key * lum / avg
    white = max(ls.max(), 1e-6)
    ld = ls * (1 + ls / white ** 2) / (1 + ls)
    peak = ld.max()
    ld = lo + (hi - lo) * ld / (peak if peak > 0 else 1)
    if img.ndim == 3:
        ratio = (img / np.maximum(lum, 1e-9)[..., None]) ** sat
        out = ratio * ld[..., None]
    else:
        out = ld
    out = np.clip(out, 0, 1)
    return np.where(out <= 0.0031308, 12.92 * out, 1.055 * out ** (1 / 2.4) - 0.055)


# ----------------------------------------------------------------------------- restoration

def deconvblind(I, PSF, iterations=10):
    """Blind Richardson-Lucy deconvolution that updates the image and the point-spread function.

    I is a nonnegative gray image, PSF the initial point-spread function (nonnegative, normalized
    to unit sum internally) whose size fixes the support of the estimate. Each iteration performs one
    multiplicative update of the image and one of the PSF. Returns (restored image, estimated PSF); the
    PSF sums to 1.

    Example: deconvblind(0.1 + magic(16) / 40, ones(3, 3), 3)
    """
    g = np.asarray(I, dtype=float)
    if g.ndim != 2 or g.size == 0 or not np.all(np.isfinite(g)) or g.min() < -1e-9:
        raise ValueError("I must be a nonnegative finite 2-D image")
    g = np.maximum(g, 0)
    h = real(PSF, "PSF")
    if h.ndim != 2 or h.size == 0 or h.min() < 0 or h.sum() <= 0:
        raise ValueError("PSF must be a nonnegative nonzero 2-D array")
    n = scalar(iterations, "iterations", 1, integer=True)
    h = h / h.sum()
    f = np.full(g.shape, max(g.mean(), 1e-6))
    eps = 1e-12
    pr, pc = h.shape
    cy, cx = g.shape[0] // 2, g.shape[1] // 2
    for _ in range(n):
        blur = signal.fftconvolve(f, h, mode="same")
        ratio = g / np.maximum(blur, eps)
        corr = signal.fftconvolve(ratio, h[::-1, ::-1], mode="same")
        f = np.maximum(f * corr, 0)
        blur = signal.fftconvolve(f, h, mode="same")
        ratio = g / np.maximum(blur, eps)
        corr = signal.fftconvolve(ratio, f[::-1, ::-1], mode="same")
        r0, c0 = cy - pr // 2, cx - pc // 2
        crop = corr[r0:r0 + pr, c0:c0 + pc]
        h = np.maximum(h * crop, 0)
        total = h.sum()
        h = h / total if total > 0 else np.full_like(h, 1 / h.size)
    return f, h


def inpaintCoherent(I, mask, *, SmoothingFactor=0):
    """Fill masked pixels of a gray or RGB image by solving the Laplace equation from the known pixels.

    mask is a logical array of the same size, true at pixels to fill. The filled values are harmonic
    (each is the average of its four neighbors), which reproduces linear intensity ramps exactly; this is
    a smooth diffusion fill and not a texture-propagating method. SmoothingFactor > 0 blurs the filled
    region with a Gaussian of that width afterwards. The input class is returned.

    Example: inpaintCoherent(repmat(linspace(1, 8, 8), 8, 1), padarray(ones(2, 2), [3, 3]) > 0)
    """
    img, dtype = image_any(I, "I")
    m = np.asarray(mask)
    if m.shape != img.shape[:2] or m.dtype.kind not in "biuf":
        raise ValueError("mask must have the same height and width as the image")
    m = m != 0
    if not m.any():
        return to_class(img, dtype)
    if m.all():
        raise ValueError("mask must leave at least one known pixel")
    sm = scalar(SmoothingFactor, "SmoothingFactor", 0)
    h, w = m.shape
    idx = -np.ones(m.shape, int)
    idx[m] = np.arange(int(m.sum()))
    rows, cols, data = [], [], []
    rhs_idx = []
    n = int(m.sum())
    yy, xx = np.nonzero(m)
    diag = np.zeros(n)
    rhs_terms = []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y2, x2 = yy + dy, xx + dx
        ok = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < w)
        diag += ok
        sel = np.nonzero(ok)[0]
        nb = idx[y2[sel], x2[sel]]
        unk = nb >= 0
        rows.append(sel[unk])
        cols.append(nb[unk])
        data.append(-np.ones(int(unk.sum())))
        rhs_terms.append((sel[~unk], y2[sel][~unk], x2[sel][~unk]))
    a = sparse.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    a = a + sparse.diags(diag)
    chans = [img] if img.ndim == 2 else [img[..., k] for k in range(img.shape[2])]
    out = []
    for ch in chans:
        b = np.zeros(n)
        for sel, y2, x2 in rhs_terms:
            np.add.at(b, sel, ch[y2, x2])
        filled = ch.copy()
        filled[m] = spsolve(a.tocsc(), b)
        if sm > 0:
            filled[m] = ndi.gaussian_filter(filled, sm, mode="nearest")[m]
        out.append(filled)
    res = out[0] if img.ndim == 2 else np.stack(out, axis=2)
    return to_class(np.clip(res, 0, 1), dtype)


# ----------------------------------------------------------------------------- segmentation

def activecontour(A, mask, N=100, method="Chan-Vese", *, SmoothFactor=1, ContractionBias=0):
    """Region-based active contour (Chan-Vese) evolved from an initial binary mask.

    A is a gray image, mask the initial region, N the number of iterations. Each iteration labels a pixel
    as foreground when it is closer to the mean intensity inside than to the mean outside, and then applies
    SmoothFactor curvature-smoothing passes (nonnegative integer) based on binary morphology. A positive
    ContractionBias shrinks, a negative one grows the region by that many pixels per iteration. Returns the
    final logical mask. Only method "Chan-Vese" is available.

    Example: activecontour(padarray(ones(8, 8), [6, 6]), padarray(ones(12, 12), [4, 4]) > 0, 20)
    """
    img, _ = image_any(A, "A")
    if img.ndim == 3:
        img = luminance(img)
    m = np.asarray(mask)
    if m.shape != img.shape or m.dtype.kind not in "biuf":
        raise ValueError("mask must have the same size as the image")
    n = scalar(N, "N", 0, integer=True)
    if not isinstance(method, str) or method.lower() != "chan-vese":
        raise ValueError("method must be 'Chan-Vese'")
    smooth = scalar(SmoothFactor, "SmoothFactor", 0, integer=True)
    bias = scalar(ContractionBias, "ContractionBias")
    u = m != 0
    if not u.any():
        raise ValueError("mask must contain at least one foreground pixel")
    se_plus = np.ones((3, 3), bool)
    for _ in range(n):
        if u.all() or not u.any():
            break
        c_in, c_out = img[u].mean(), img[~u].mean()
        force = (img - c_in) ** 2 - (img - c_out) ** 2
        new = force < 0
        if bias > 0:
            new = ndi.binary_erosion(new, se_plus, iterations=max(1, int(round(bias))))
        elif bias < 0:
            new = ndi.binary_dilation(new, se_plus, iterations=max(1, int(round(-bias))))
        for _s in range(smooth):
            new = ndi.binary_opening(ndi.binary_closing(new, se_plus), se_plus)
        if np.array_equal(new, u):
            break
        u = new
    return u


# ----------------------------------------------------------------------------- composition and conversion

def _stack_images(images):
    # Nested plain lists (as delivered over MCP) describe one array; only lists of arrays are image lists.
    if isinstance(images, (list, tuple)) and any(isinstance(a, np.ndarray) for a in images):
        arrs = [np.asarray(a) for a in images]
        if not arrs or any(a.shape != arrs[0].shape or a.ndim not in (2, 3) for a in arrs):
            raise ValueError("images must be a nonempty list of equally sized gray or RGB images")
        return arrs
    a = np.asarray(images)
    if a.ndim == 3:
        return [a[..., k] for k in range(a.shape[2])]
    if a.ndim == 4 and a.shape[2] == 3:
        return [a[..., k] for k in range(a.shape[3])]
    raise ValueError("images must be an M-by-N-by-K stack, an M-by-N-by-3-by-K stack or a list of images")


def montage(images, *, Size=None, BorderSize=0, BackgroundColor=0):
    """Tile a stack or list of equally sized images into one image.

    images is M-by-N-by-K (gray), M-by-N-by-3-by-K (RGB) or a list of images. Size = [rows cols] gives the
    tile layout (NaN lets one dimension follow from the image count; default: close to square);
    BorderSize adds a margin in pixels between and around the tiles and BackgroundColor fills it.
    Images are filled row by row; unused tiles are background.

    Example: montage(cat(3, ones(4, 4), zeros(4, 4), ones(4, 4)), Size=[1, 3])
    """
    tiles = _stack_images(images)
    count = len(tiles)
    if Size is None:
        rows = int(np.ceil(np.sqrt(count)))
        cols = int(np.ceil(count / rows))
    else:
        sz = np.asarray(Size, dtype=float).reshape(-1)
        if sz.size != 2 or np.all(np.isnan(sz)) or np.any(sz[~np.isnan(sz)] < 1):
            raise ValueError("Size must be [rows cols] with positive entries (one may be NaN)")
        rows, cols = (None if np.isnan(v) else int(v) for v in sz)
        if rows is None:
            rows = int(np.ceil(count / cols))
        if cols is None:
            cols = int(np.ceil(count / rows))
        if rows * cols < count:
            raise ValueError("Size is too small for the number of images")
    b = scalar(BorderSize, "BorderSize", 0, integer=True)
    bg = scalar(BackgroundColor, "BackgroundColor")
    h, w = tiles[0].shape[:2]
    extra = tiles[0].shape[2:]
    out = np.full((rows * h + (rows + 1) * b, cols * w + (cols + 1) * b) + extra, bg, dtype=tiles[0].dtype)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        y0, x0 = b + r * (h + b), b + c * (w + b)
        out[y0:y0 + h, x0:x0 + w] = t
    return out


def imfuse(A, B, method="falsecolor", *, ColorChannels="red-cyan", Scaling="independent"):
    """Combine two images into one RGB uint8 image for comparison.

    method is "falsecolor" (default), "blend", "diff" or "montage". For falsecolor, ColorChannels is
    "red-cyan", "green-magenta" or a 3-vector choosing for the R, G and B plane image 1 (A), 2 (B) or 0
    (none). Scaling is "independent" (each image stretched to its own min and max), "joint" or "none".
    Images of unequal size are zero-padded at the bottom and right (except for montage).

    Example: imfuse(magic(8) / 64, rot90(magic(8)) / 64, "blend")
    """
    a, _ = image_any(A, "A")
    b, _ = image_any(B, "B")
    meth = choice(method, ("falsecolor", "blend", "diff", "montage"), "method")
    scaling = choice(Scaling, ("independent", "joint", "none"), "Scaling")
    a = luminance(a)
    b = luminance(b)

    def stretch(x, lo, hi):
        return np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(x)

    if scaling == "independent":
        a, b = stretch(a, a.min(), a.max()), stretch(b, b.min(), b.max())
    elif scaling == "joint":
        lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
        a, b = stretch(a, lo, hi), stretch(b, lo, hi)
    else:
        a, b = np.clip(a, 0, 1), np.clip(b, 0, 1)
    if meth != "montage":
        shape = (max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1]))
        a = np.pad(a, ((0, shape[0] - a.shape[0]), (0, shape[1] - a.shape[1])))
        b = np.pad(b, ((0, shape[0] - b.shape[0]), (0, shape[1] - b.shape[1])))
    if meth == "falsecolor":
        if isinstance(ColorChannels, str):
            ch = {"red-cyan": (1, 2, 2), "green-magenta": (2, 1, 2)}.get(ColorChannels.lower())
            if ch is None:
                raise ValueError("ColorChannels must be 'red-cyan', 'green-magenta' or a 3-vector of 0, 1 and 2")
        else:
            ch = tuple(int(v) for v in vector(ColorChannels, 3, "ColorChannels"))
            if any(v not in (0, 1, 2) for v in ch):
                raise ValueError("ColorChannels entries must be 0, 1 or 2")
        zero = np.zeros_like(a)
        out = np.stack([(zero, a, b)[c] for c in ch], axis=2)
    elif meth == "blend":
        out = np.repeat(((a + b) / 2)[..., None], 3, axis=2)
    elif meth == "diff":
        out = np.repeat(np.abs(a - b)[..., None], 3, axis=2)
    else:
        h = max(a.shape[0], b.shape[0])
        pa = np.pad(a, ((0, h - a.shape[0]), (0, 0)))
        pb = np.pad(b, ((0, h - b.shape[0]), (0, 0)))
        out = np.repeat(np.hstack([pa, pb])[..., None], 3, axis=2)
    return np.round(out * 255).astype(np.uint8)


def imattributes(I):
    """Report basic attributes of an image: size, class, image type and intensity range.

    Returns a dictionary with Width, Height, Class, ImageType ("binary", "grayscale" or "truecolor") and the
    minimum and maximum value over all samples.

    Example: imattributes(magic(4) / 16)
    """
    a = np.asarray(I)
    if a.dtype.kind not in "biuf" or a.ndim not in (2, 3) or a.size == 0 or (a.ndim == 3 and a.shape[2] not in (1, 3)):
        raise ValueError("I must be a nonempty gray, binary or RGB image")
    kind = "binary" if a.dtype.kind == "b" else ("truecolor" if a.ndim == 3 and a.shape[2] == 3 else "grayscale")
    return {"Width": int(a.shape[1]), "Height": int(a.shape[0]), "Class": str(a.dtype), "ImageType": kind,
            "MinIntensity": float(a.min()), "MaxIntensity": float(a.max())}


def _ycc_params(bitdepth):
    bd = scalar(bitdepth, "BitDepth", 8, 16, integer=True)
    s = 2 ** (bd - 8)
    return s, bd


def rgbwide2ycbcr(rgb_in, *, BitDepth=10):
    """Convert wide-gamut (BT.2020 primaries) nonlinear RGB to studio-range Y'CbCr code values.

    rgb_in is an M-by-N-by-3 or N-by-3 array of float values in [0, 1] (or an integer image). The
    non-constant-luminance matrix with Kr = 0.2627 and Kb = 0.0593 is applied; code values use the narrow
    range at BitDepth bits (luma 16*2^(b-8) to 235*2^(b-8), chroma 16..240). Returns a uint16 array.

    Example: rgbwide2ycbcr([[0, 0, 0], [1, 1, 1], [1, 0, 0]])
    """
    from .image_util_m34 import rgb as _rgb
    arr = np.asarray(rgb_in)
    if arr.ndim == 2 and arr.shape[1] == 3:
        x, _ = _rgb(arr[None] if arr.dtype.kind in "iu" and isinstance(arr, np.ndarray) else np.asarray(arr, float)[None])
        x = x[0]
    else:
        x, _ = _rgb(rgb_in)
    s, _bd = _ycc_params(BitDepth)
    kr, kb = 0.2627, 0.0593
    kg = 1 - kr - kb
    y = kr * x[..., 0] + kg * x[..., 1] + kb * x[..., 2]
    cb = (x[..., 2] - y) / (2 * (1 - kb))
    cr = (x[..., 0] - y) / (2 * (1 - kr))
    out = np.stack([16 * s + 219 * s * y, 128 * s + 224 * s * cb, 128 * s + 224 * s * cr], axis=-1)
    return np.round(out).astype(np.uint16)


def ycbcr2rgbwide(ycbcr, *, BitDepth=10):
    """Convert studio-range Y'CbCr code values (wide-gamut, Kr = 0.2627, Kb = 0.0593) back to RGB.

    ycbcr is an M-by-N-by-3 or N-by-3 array of code values at BitDepth bits (default 10). Returns a double
    array of nonlinear RGB values clipped to [0, 1]; the inverse of rgbwide2ycbcr up to rounding.

    Example: ycbcr2rgbwide([[64, 512, 512], [940, 512, 512]])
    """
    v = np.asarray(ycbcr)
    if v.dtype.kind not in "iuf" or v.ndim not in (2, 3) or v.shape[-1] != 3 or not np.all(np.isfinite(v)):
        raise ValueError("ycbcr must be an M-by-N-by-3 or N-by-3 array of code values")
    s, _bd = _ycc_params(BitDepth)
    v = v.astype(float)
    y = (v[..., 0] - 16 * s) / (219 * s)
    cb = (v[..., 1] - 128 * s) / (224 * s)
    cr = (v[..., 2] - 128 * s) / (224 * s)
    kr, kb = 0.2627, 0.0593
    kg = 1 - kr - kb
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    return np.clip(np.stack([r, g, b], axis=-1), 0, 1)
