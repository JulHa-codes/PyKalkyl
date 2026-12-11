"""M34 intensity-based registration, random geometric transforms and spectral-cube preprocessing commands."""

import numpy as np
from scipy import ndimage as ndi
from scipy import optimize

from .image_registration import _transform
from .image_util_m34 import (choice, cube, gray, outputs, real, rng_for, sample_xy, scalar, vector)


def _img2(value, label):
    a, _ = gray(value, label)
    return a


def _plane_transform(matrix, kind):
    return _transform(np.asarray(matrix, float), kind)


# ----------------------------------------------------------------------------- control-point refinement

def cpcorr(movingPoints, fixedPoints, moving, fixed, *, TemplateRadius=5, SearchRadius=4):
    """Refine control-point pairs by normalized cross-correlation of small image windows.

    For each pair, a (2*TemplateRadius+1)-square window of the fixed image around the fixed point is
    compared with windows of the moving image shifted by up to SearchRadius pixels around the moving
    point; the position of the correlation peak (with parabolic sub-pixel interpolation) replaces the moving
    point. Points whose windows leave the image, whose template is flat, or whose peak is not
    unique stay unchanged. Points are one-based [x y]; returns the adjusted moving points.

    Example: cpcorr([[10, 10]], [[10, 10]], magic(24), magic(24))
    """
    mp = np.atleast_2d(real(movingPoints, "movingPoints"))
    fp = np.atleast_2d(real(fixedPoints, "fixedPoints"))
    if mp.shape[1] != 2 or mp.shape != fp.shape:
        raise ValueError("movingPoints and fixedPoints must be N-by-2 arrays of equal size")
    mv, fx = _img2(moving, "moving"), _img2(fixed, "fixed")
    tr = scalar(TemplateRadius, "TemplateRadius", 1, integer=True)
    sr = scalar(SearchRadius, "SearchRadius", 1, integer=True)
    out = mp.copy()
    for k in range(len(mp)):
        fcx, fcy = int(round(fp[k, 0])) - 1, int(round(fp[k, 1])) - 1
        mcx, mcy = int(round(mp[k, 0])) - 1, int(round(mp[k, 1])) - 1
        m = tr + sr
        if (fcy - tr < 0 or fcx - tr < 0 or fcy + tr >= fx.shape[0] or fcx + tr >= fx.shape[1]
                or mcy - m < 0 or mcx - m < 0 or mcy + m >= mv.shape[0] or mcx + m >= mv.shape[1]):
            continue
        tpl = fx[fcy - tr:fcy + tr + 1, fcx - tr:fcx + tr + 1].ravel()
        tpl = tpl - tpl.mean()
        tn = np.linalg.norm(tpl)
        if tn < 1e-12:
            continue
        size = 2 * sr + 1
        score = np.full((size, size), -np.inf)
        for dy in range(-sr, sr + 1):
            for dx in range(-sr, sr + 1):
                win = mv[mcy + dy - tr:mcy + dy + tr + 1, mcx + dx - tr:mcx + dx + tr + 1].ravel()
                win = win - win.mean()
                wn = np.linalg.norm(win)
                if wn > 1e-12:
                    score[dy + sr, dx + sr] = tpl @ win / (tn * wn)
        iy, ix = np.unravel_index(np.argmax(score), score.shape)
        if not np.isfinite(score[iy, ix]):
            continue
        sub = [0.0, 0.0]
        for axis, i in ((0, iy), (1, ix)):
            if 0 < i < size - 1:
                lo, mid, hi = (score[i - 1, ix], score[i, ix], score[i + 1, ix]) if axis == 0 else \
                    (score[iy, i - 1], score[iy, i], score[iy, i + 1])
                den = lo - 2 * mid + hi
                if np.isfinite(lo) and np.isfinite(hi) and den < 0:
                    sub[axis] = 0.5 * (lo - hi) / den
        out[k, 0] = mcx + 1 + (ix - sr) + sub[1]
        out[k, 1] = mcy + 1 + (iy - sr) + sub[0]
    return out


# ----------------------------------------------------------------------------- bitmap and demons registration

def _shift_error(a, ma, b, mb, dy, dx):
    h, w = a.shape
    ya, yb = slice(max(0, dy), min(h, h + dy)), slice(max(0, -dy), min(h, h - dy))
    xa, xb = slice(max(0, dx), min(w, w + dx)), slice(max(0, -dx), min(w, w - dx))
    if ya.stop <= ya.start or xa.stop <= xa.start:
        return np.inf
    valid = ma[ya, xa] & mb[yb, xb]
    n = valid.sum()
    if n == 0:
        return np.inf
    return float(((a[ya, xa] != b[yb, xb]) & valid).sum()) / n


def imregmtb(moving, fixed, *, Levels=5, Tolerance=0.02):
    """Estimate a translation between two similar images from median-threshold bitmaps.

    Each image is thresholded at its median intensity (pixels within Tolerance of the median, as a
    fraction of the intensity range, are ignored), and the integer shift with the fewest differing bits is
    searched coarse to fine over an image pyramid with Levels levels. Returns a rigid transform
    dictionary mapping moving coordinates onto fixed coordinates by the found [x y] translation (use with
    imwarp). Works for images of different exposure, not for large rotations.

    Example: imregmtb(circshift(magic(32), [2, 3]), magic(32), Levels=2)
    """
    mv, fx = _img2(moving, "moving"), _img2(fixed, "fixed")
    if mv.shape != fx.shape:
        raise ValueError("moving and fixed must have the same size")
    levels = scalar(Levels, "Levels", 1, integer=True)
    tol = scalar(Tolerance, "Tolerance", 0)
    sy = sx = 0
    for lev in range(levels - 1, -1, -1):
        s = 2 ** lev
        if min(mv.shape) // s < 4:
            continue
        a = ndi.uniform_filter(fx, s)[::s, ::s]
        b = ndi.uniform_filter(mv, s)[::s, ::s]
        bits = []
        for im in (a, b):
            med = np.median(im)
            rng = max(float(im.max() - im.min()), 1e-12)
            bits.append((im > med, np.abs(im - med) > tol * rng))
        sy, sx = 2 * sy, 2 * sx
        best = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                e = _shift_error(bits[0][0], bits[0][1], bits[1][0], bits[1][1], sy + dy, sx + dx)
                if best is None or e < best[0]:
                    best = (e, sy + dy, sx + dx)
        _, sy, sx = best
    return _plane_transform([[1, 0, sx], [0, 1, sy], [0, 0, 1]], "rigid")


def imregdemons(moving, fixed, iterations=(100, 50, 25), *, AccumulatedFieldSmoothing=1.0):
    """Diffeomorphic-style demons registration of two gray images with a coarse-to-fine pyramid.

    iterations lists the number of demons updates per pyramid level (coarsest first; its length is the number
    of levels). Each update moves along the combined image gradient by the Thirion step and the
    accumulated displacement field is smoothed with a Gaussian of width AccumulatedFieldSmoothing. Returns
    (D, moved): D is M-by-N-by-2 with the [x y] displacement such that moved(p) = moving(p + D(p)), and
    moved is the resampled moving image.

    Example: imregdemons(magic(16) / 256, magic(16) / 256, [2, 2])
    """
    mv, fx = _img2(moving, "moving"), _img2(fixed, "fixed")
    if mv.shape != fx.shape or mv.ndim != 2:
        raise ValueError("moving and fixed must be 2-D images of the same size")
    its = [int(v) for v in vector(iterations, np.asarray(iterations).size, "iterations")] if np.asarray(iterations).size else []
    if not its or min(its) < 0:
        raise ValueError("iterations must be a nonempty vector of nonnegative integers")
    sig = scalar(AccumulatedFieldSmoothing, "AccumulatedFieldSmoothing", 0)
    lo, hi = float(fx.min()), float(fx.max())
    span = hi - lo if hi > lo else 1.0
    mvn, fxn = (mv - lo) / span, (fx - lo) / span
    levels = len(its)
    disp = None
    for li, n in enumerate(its):
        s = 2 ** (levels - 1 - li)
        m = ndi.zoom(ndi.gaussian_filter(mvn, s / 2), 1 / s, order=1) if s > 1 else mvn
        f = ndi.zoom(ndi.gaussian_filter(fxn, s / 2), 1 / s, order=1) if s > 1 else fxn
        if disp is None:
            disp = np.zeros(f.shape + (2,))
        else:
            disp = np.stack([ndi.zoom(disp[..., k], np.array(f.shape) / np.array(disp.shape[:2]), order=1) * 2
                             for k in range(2)], axis=-1)
        yy, xx = np.mgrid[0:f.shape[0], 0:f.shape[1]].astype(float)
        gfy, gfx = np.gradient(f)
        for _ in range(n):
            mw = ndi.map_coordinates(m, [yy + disp[..., 1], xx + disp[..., 0]], order=1, mode="nearest")
            diff = f - mw
            gmy, gmx = np.gradient(mw)
            gx, gy = (gfx + gmx) / 2, (gfy + gmy) / 2
            den = gx ** 2 + gy ** 2 + diff ** 2
            den = np.where(den < 1e-12, 1.0, den)
            disp[..., 0] += diff * gx / den
            disp[..., 1] += diff * gy / den
            if sig > 0:
                disp[..., 0] = ndi.gaussian_filter(disp[..., 0], sig, mode="nearest")
                disp[..., 1] = ndi.gaussian_filter(disp[..., 1], sig, mode="nearest")
    yy, xx = np.mgrid[0:mv.shape[0], 0:mv.shape[1]].astype(float)
    moved = ndi.map_coordinates(mv, [yy + disp[..., 1], xx + disp[..., 0]], order=1, mode="nearest")
    return disp, moved


# ----------------------------------------------------------------------------- optimizer/metric registration

def MeanSquares():
    """Similarity metric configuration: mean of squared intensity differences (for same-modality images).

    Returns a dictionary describing the metric for imregtform and imregister.

    Example: MeanSquares()
    """
    return {"Type": "MeanSquares"}


def MattesMutualInformation(*, NumberOfSpatialSamples=500, NumberOfHistogramBins=50, UseAllPixels=True):
    """Similarity metric configuration: mutual information from a joint intensity histogram.

    NumberOfHistogramBins sets the histogram resolution; with UseAllPixels false only a random subset
    of NumberOfSpatialSamples pixels enters the score. Returns a dictionary for imregtform and imregister.

    Example: MattesMutualInformation(NumberOfHistogramBins=32)
    """
    return {"Type": "MattesMutualInformation",
            "NumberOfSpatialSamples": scalar(NumberOfSpatialSamples, "NumberOfSpatialSamples", 1, integer=True),
            "NumberOfHistogramBins": scalar(NumberOfHistogramBins, "NumberOfHistogramBins", 2, integer=True),
            "UseAllPixels": bool(UseAllPixels)}


def RegularStepGradientDescent(*, GradientMagnitudeTolerance=1e-4, MinimumStepLength=1e-5, MaximumStepLength=0.0625,
                               MaximumIterations=100, RelaxationFactor=0.5):
    """Optimizer configuration with its step-length controls, as a dictionary.

    Of these settings, imregtform uses MaximumIterations as the iteration cap and MinimumStepLength as
    the convergence tolerance of its derivative-free search; the other entries are stored for reference.

    Example: RegularStepGradientDescent(MaximumIterations=50)
    """
    return {"Type": "RegularStepGradientDescent",
            "GradientMagnitudeTolerance": scalar(GradientMagnitudeTolerance, "GradientMagnitudeTolerance", 0),
            "MinimumStepLength": scalar(MinimumStepLength, "MinimumStepLength", 0, exclusive_min=True),
            "MaximumStepLength": scalar(MaximumStepLength, "MaximumStepLength", 0, exclusive_min=True),
            "MaximumIterations": scalar(MaximumIterations, "MaximumIterations", 1, integer=True),
            "RelaxationFactor": scalar(RelaxationFactor, "RelaxationFactor", 0, 1, exclusive_min=True)}


def OnePlusOneEvolutionary(*, GrowthFactor=1.05, Epsilon=1.5e-6, InitialRadius=6.25e-3, MaximumIterations=100):
    """Optimizer configuration for a (1+1) evolution strategy, as a dictionary.

    imregtform uses MaximumIterations as the iteration cap and Epsilon as the convergence tolerance; the
    other entries are stored for reference.

    Example: OnePlusOneEvolutionary(MaximumIterations=60)
    """
    return {"Type": "OnePlusOneEvolutionary",
            "GrowthFactor": scalar(GrowthFactor, "GrowthFactor", 1, exclusive_min=True),
            "Epsilon": scalar(Epsilon, "Epsilon", 0, exclusive_min=True),
            "InitialRadius": scalar(InitialRadius, "InitialRadius", 0, exclusive_min=True),
            "MaximumIterations": scalar(MaximumIterations, "MaximumIterations", 1, integer=True)}


def imregconfig(modality):
    """Default optimizer and metric for "monomodal" or "multimodal" registration.

    Monomodal gives a RegularStepGradientDescent optimizer with a MeanSquares metric, multimodal a
    OnePlusOneEvolutionary optimizer with a MattesMutualInformation metric. Returns (optimizer, metric)
    dictionaries.

    Example: imregconfig("multimodal")
    """
    mod = choice(modality, ("monomodal", "multimodal"), "modality")
    if mod == "monomodal":
        return RegularStepGradientDescent(), MeanSquares()
    return OnePlusOneEvolutionary(), MattesMutualInformation()


def _matrix_from_params(kind, p, center):
    if kind == "translation":
        lin, t = np.eye(2), p[:2]
    elif kind == "rigid":
        c, s = np.cos(p[0]), np.sin(p[0])
        lin, t = np.array([[c, -s], [s, c]]), p[1:3]
    elif kind == "similarity":
        c, s = np.cos(p[0]), np.sin(p[0])
        lin, t = np.exp(p[1]) * np.array([[c, -s], [s, c]]), p[2:4]
    else:
        lin, t = np.array([[1 + p[0], p[1]], [p[2], 1 + p[3]]]), p[4:6]
    a = np.eye(3)
    a[:2, :2] = lin
    a[:2, 2] = center - lin @ center + t
    return a


def _param_count(kind):
    return {"translation": 2, "rigid": 3, "similarity": 4, "affine": 6}[kind]


def _metric_value(metric, fx, warped, mutual_bins):
    valid = np.isfinite(warped)
    if valid.mean() < 0.25:
        return 1e6
    a, b = fx[valid], warped[valid]
    if metric == "meansquares":
        return float(np.mean((a - b) ** 2))
    h, _, _ = np.histogram2d(a, b, bins=mutual_bins, range=[[0, 1], [0, 1]])
    p = h / h.sum()
    px, py = p.sum(axis=1, keepdims=True), p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float(-(p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def _register(moving, fixed, kind, optimizer, metric, levels, initial):
    mv, fx = _img2(moving, "moving"), _img2(fixed, "fixed")
    if mv.ndim != 2 or fx.ndim != 2:
        raise ValueError("moving and fixed must be 2-D gray images")
    kind = choice(kind, ("translation", "rigid", "similarity", "affine"), "transformType")
    if not isinstance(optimizer, dict) or "Type" not in optimizer or not isinstance(metric, dict) or "Type" not in metric:
        raise ValueError("optimizer and metric must be configuration dictionaries, see imregconfig")
    mtype = metric["Type"].lower()
    if mtype not in ("meansquares", "mattesmutualinformation"):
        raise ValueError("Unknown metric type")
    levels = scalar(levels, "PyramidLevels", 1, integer=True)
    maxit = int(optimizer.get("MaximumIterations", 100))
    bins = int(metric.get("NumberOfHistogramBins", 50))
    lo, hi = float(fx.min()), float(fx.max())
    mlo, mhi = float(mv.min()), float(mv.max())
    fxn = (fx - lo) / ((hi - lo) or 1.0)
    mvn = (mv - mlo) / ((mhi - mlo) or 1.0)
    center = np.array([(fx.shape[1] + 1) / 2, (fx.shape[0] + 1) / 2])
    n = _param_count(kind)
    params = np.zeros(n)
    if initial is not None:
        a0 = np.asarray(initial["A"] if isinstance(initial, dict) else initial, float)
        if a0.shape != (3, 3):
            raise ValueError("InitialTransformation must be a 2-D transform or 3-by-3 matrix")
        params[-2:] = (a0[:2, 2] - (center - a0[:2, :2] @ center))
        if kind == "rigid":
            params[0] = np.arctan2(a0[1, 0], a0[0, 0])
        elif kind == "similarity":
            params[0] = np.arctan2(a0[1, 0], a0[0, 0])
            params[1] = np.log(np.linalg.norm(a0[:2, 0]))
        elif kind == "affine":
            params[:4] = [a0[0, 0] - 1, a0[0, 1], a0[1, 0], a0[1, 1] - 1]
    tol = float(optimizer.get("MinimumStepLength", optimizer.get("Epsilon", 1e-4)))
    for lev in range(levels - 1, -1, -1):
        s = 2 ** lev
        if min(fx.shape) // s < 8 and lev > 0:
            continue
        fs = ndi.gaussian_filter(fxn, s / 2) if s > 1 else fxn
        ms = ndi.gaussian_filter(mvn, s / 2) if s > 1 else mvn
        off = (s - 1) // 2
        rows = np.arange(off, fx.shape[0], s)
        cols = np.arange(off, fx.shape[1], s)
        fsamp = fs[np.ix_(rows, cols)]
        gx, gy = np.meshgrid(cols + 1.0, rows + 1.0)
        pts = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])

        def cost(p, fsamp=fsamp, ms=ms, pts=pts):
            a = _matrix_from_params(kind, p, center)
            try:
                src = np.linalg.solve(a, pts)
            except np.linalg.LinAlgError:
                return 1e6
            w = sample_xy(ms, src[0], src[1]).reshape(fsamp.shape)
            return _metric_value(mtype, fsamp, w, bins)

        res = optimize.minimize(cost, params, method="Powell", options={"maxiter": maxit * 20, "xtol": max(tol, 1e-3),
                                                                      "ftol": 1e-8})
        params = res.x
    a = _matrix_from_params(kind, params, center)
    return a, mv.astype(float), fx.shape


def imregtform(moving, fixed, transformType, optimizer, metric, *, PyramidLevels=3, InitialTransformation=None):
    """Estimate a 2-D geometric transform that registers a moving image to a fixed image.

    transformType is "translation", "rigid", "similarity" or "affine". The score of the metric configuration
    (MeanSquares or MattesMutualInformation, see imregconfig) is minimized by a derivative-free search over
    the transform parameters at PyramidLevels resolutions, starting from InitialTransformation (default:
    identity). The optimizer dictionary supplies the iteration cap. Returns the transform dictionary mapping
    moving [x y] coordinates to fixed coordinates, rotation and scale being about the image center.

    Example: imregtform(magic(24), magic(24), "translation", RegularStepGradientDescent(MaximumIterations=2), MeanSquares(), PyramidLevels=1)
    """
    a, _, _ = _register(moving, fixed, transformType, optimizer, metric, PyramidLevels, InitialTransformation)
    kind = transformType.lower()
    return _plane_transform(a, "affine" if kind == "affine" else ("similarity" if kind == "similarity" else "rigid"))


def imregister(moving, fixed, transformType, optimizer, metric, *, PyramidLevels=3, InitialTransformation=None, nargout=1):
    """Register a moving 2-D image to a fixed image and return the resampled result.

    Arguments are as for imregtform. The moving image is resampled on the fixed image grid with linear
    interpolation (zero outside). With nargout=2 the estimated transform is returned as well.

    Example: imregister(magic(24), magic(24), "translation", RegularStepGradientDescent(MaximumIterations=2), MeanSquares(), PyramidLevels=1)
    """
    a, mv, shape = _register(moving, fixed, transformType, optimizer, metric, PyramidLevels, InitialTransformation)
    gx, gy = np.meshgrid(np.arange(1.0, shape[1] + 1), np.arange(1.0, shape[0] + 1))
    src = np.linalg.solve(a, np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)]))
    out = np.nan_to_num(sample_xy(mv, src[0], src[1]).reshape(shape), nan=0.0)
    kind = transformType.lower()
    tf = _plane_transform(a, "affine" if kind == "affine" else ("similarity" if kind == "similarity" else "rigid"))
    return outputs(nargout, out, tf)


def imregmoment(moving, fixed, *, TransformType="rigid"):
    """Moment-based alignment of two 2-D images or 3-D volumes by intensity centroids and principal axes.

    The intensity-weighted centroid and covariance of each image give a translation and (for
    TransformType "rigid", the default) a rotation aligning the principal axes; the axis signs are chosen
    among the proper rotations by the smallest mean squared difference after resampling. TransformType
    "translation" matches centroids only. Returns the transform dictionary mapping moving [x y (z)]
    coordinates to fixed coordinates.

    Example: imregmoment(padarray(ones(4, 8), [6, 6]), padarray(ones(4, 8), [8, 4]))
    """
    mv = np.asarray(moving, dtype=float)
    fx = np.asarray(fixed, dtype=float)
    if mv.ndim not in (2, 3) or mv.ndim != fx.ndim or not np.all(np.isfinite(mv)) or not np.all(np.isfinite(fx)):
        raise ValueError("moving and fixed must be finite 2-D or 3-D arrays of the same dimensionality")
    kind = choice(TransformType, ("translation", "rigid"), "TransformType")
    d = mv.ndim

    def moments(a):
        w = a - min(a.min(), 0)
        total = w.sum()
        if total <= 0:
            raise ValueError("Images must contain nonzero intensity")
        grids = list(np.meshgrid(*[np.arange(1.0, n + 1) for n in a.shape], indexing="ij"))
        # coordinates ordered [x y z] = [column row plane]
        coords = np.stack([grids[1], grids[0]] + grids[2:], axis=-1).reshape(-1, d)
        w = w.reshape(-1)
        c = (coords * w[:, None]).sum(axis=0) / total
        dev = coords - c
        cov = (dev * w[:, None]).T @ dev / total
        return c, cov

    cm, covm = moments(mv)
    cf, covf = moments(fx)
    rot = np.eye(d)
    if kind == "rigid":
        _, vm = np.linalg.eigh(covm)
        _, vf = np.linalg.eigh(covf)
        best = None
        for signs in np.ndindex(*(2,) * d):
            s = np.where(np.array(signs) == 1, -1.0, 1.0)
            r = vf @ np.diag(s) @ vm.T
            if np.linalg.det(r) < 0:
                continue
            t = cf - r @ cm
            a = np.eye(d + 1)
            a[:d, :d], a[:d, d] = r, t
            inv = np.linalg.inv(a)
            order = [1, 0] + list(range(2, d))
            grids = list(np.meshgrid(*[np.arange(1.0, n + 1) for n in fx.shape], indexing="ij"))
            pts = np.stack([grids[1], grids[0]] + grids[2:] + [np.ones(fx.shape)]).reshape(d + 1, -1)
            src = inv @ pts
            coords = [src[1] - 1, src[0] - 1] + [src[k] - 1 for k in range(2, d)]
            warped = ndi.map_coordinates(mv, coords, order=1, mode="constant", cval=0.0).reshape(fx.shape)
            err = float(np.mean((warped - fx) ** 2))
            if best is None or err < best[0]:
                best = (err, r)
        rot = best[1]
    t = cf - rot @ cm
    a = np.eye(d + 1)
    a[:d, :d], a[:d, d] = rot, t
    return _plane_transform(a, "rigid")


# ----------------------------------------------------------------------------- random augmentation transforms

def _range(value, label, default=(0, 0)):
    r = real(default if value is None else value, label).reshape(-1)
    if r.size == 1:
        r = np.repeat(r, 2)
    if r.size != 2 or r[0] > r[1]:
        raise ValueError(f"{label} must be a scalar or an increasing [min max] pair")
    return r


def _draw(rng, r):
    return float(rng.uniform(r[0], r[1])) if r[1] > r[0] else float(r[0])


def randomAffine2d(*, Rotation=(0, 0), Scale=(1, 1), XReflection=False, YReflection=False, XShear=(0, 0), YShear=(0, 0),
                   XTranslation=(0, 0), YTranslation=(0, 0), seed=None):
    """Draw a random 2-D affine transform from parameter ranges (for data augmentation).

    Rotation and shear angles are in degrees, each given as a scalar or [min max] range sampled uniformly;
    Scale is positive; XReflection/YReflection flip the axis with probability one half when true.
    The matrix is translation * x-shear * y-shear * rotation * scale/reflection. seed fixes the random stream.
    Returns an affine transform dictionary.

    Example: randomAffine2d(Rotation=[-20, 20], Scale=[0.9, 1.1], seed=3)
    """
    rng = rng_for(seed)
    rot = _draw(rng, _range(Rotation, "Rotation"))
    sc_r = _range(Scale, "Scale", (1, 1))
    if sc_r[0] <= 0:
        raise ValueError("Scale must be positive")
    sc = _draw(rng, sc_r)
    xs, ys = _draw(rng, _range(XShear, "XShear")), _draw(rng, _range(YShear, "YShear"))
    if abs(xs) >= 90 or abs(ys) >= 90:
        raise ValueError("Shear angles must lie strictly between -90 and 90 degrees")
    tx, ty = _draw(rng, _range(XTranslation, "XTranslation")), _draw(rng, _range(YTranslation, "YTranslation"))
    fx = -1.0 if XReflection and rng.random() < 0.5 else 1.0
    fy = -1.0 if YReflection and rng.random() < 0.5 else 1.0
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    r = np.array([[c, -s], [s, c]])
    shx = np.array([[1, np.tan(np.radians(xs))], [0, 1]])
    shy = np.array([[1, 0], [np.tan(np.radians(ys)), 1]])
    lin = shx @ shy @ r @ np.diag([sc * fx, sc * fy])
    a = np.eye(3)
    a[:2, :2], a[:2, 2] = lin, [tx, ty]
    return _plane_transform(a, "affine")


def randomAffine3d(*, Rotation=(0, 0), Scale=(1, 1), XReflection=False, YReflection=False, ZReflection=False,
                   XTranslation=(0, 0), YTranslation=(0, 0), ZTranslation=(0, 0), seed=None):
    """Draw a random 3-D affine transform (rotation, scale, reflection, translation) from parameter ranges.

    Rotation is a [min max] range in degrees about a random axis (default none), Scale a positive range
    (isotropic), the Reflection options flip an axis with probability one half and the translations are
    ranges per axis. seed fixes the random stream. Returns an affine transform dictionary (4-by-4).

    Example: randomAffine3d(Rotation=[0, 30], XTranslation=[-2, 2], seed=5)
    """
    rng = rng_for(seed)
    ang = np.radians(_draw(rng, _range(Rotation, "Rotation")))
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    r = np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * (k @ k)
    sc_r = _range(Scale, "Scale", (1, 1))
    if sc_r[0] <= 0:
        raise ValueError("Scale must be positive")
    sc = _draw(rng, sc_r)
    flips = [(-1.0 if f and rng.random() < 0.5 else 1.0) for f in (XReflection, YReflection, ZReflection)]
    t = [_draw(rng, _range(v, n)) for v, n in ((XTranslation, "XTranslation"), (YTranslation, "YTranslation"),
                                              (ZTranslation, "ZTranslation"))]
    a = np.eye(4)
    a[:3, :3] = r @ np.diag(np.array(flips) * sc)
    a[:3, 3] = t
    return _transform(a, "affine")


# ----------------------------------------------------------------------------- spectral cube preprocessing

def subtractDarkPixel(inputData, *, Method="band", Percentile=0):
    """Remove the dark-object offset from a spectral data cube.

    inputData is M-by-N-by-C. With Method "band" (default) the darkest value of every band is
    subtracted from that band, with "global" the single darkest value over all bands is subtracted from
    everything. Percentile (0 to 100, default 0) takes that percentile instead of the minimum. Returns
    (corrected cube, offsets).

    Example: subtractDarkPixel(cat(3, [[1, 2], [3, 4]], [[5, 6], [7, 9]]))
    """
    c = cube(inputData)
    m = choice(Method, ("band", "global"), "Method")
    q = scalar(Percentile, "Percentile", 0, 100)
    flat = c.reshape(-1, c.shape[2])
    if m == "band":
        off = np.percentile(flat, q, axis=0)
        return c - off, off
    off = float(np.percentile(flat, q))
    return c - off, np.full(c.shape[2], off)


def iarr(inputData):
    """Internal average relative reflectance: divide every spectrum by the scene's mean spectrum.

    inputData is M-by-N-by-C; each band is divided by its mean over all pixels, so the mean spectrum of the
    result is 1 in every band. Bands with a zero mean are rejected.

    Example: iarr(cat(3, [[1, 3], [2, 2]], [[4, 4], [2, 6]]))
    """
    c = cube(inputData)
    mean = c.reshape(-1, c.shape[2]).mean(axis=0)
    if np.any(mean == 0):
        raise ValueError("A band has zero mean and cannot be normalized")
    return c / mean


def flatField(inputData, background):
    """Flat-field normalization of a spectral cube by a reference (white) spectrum.

    background is either a spectrum with one value per band or a region [rowStart rowEnd colStart colEnd]
    (one-based, inclusive) whose mean spectrum is used. Every pixel spectrum is divided by the reference.

    Example: flatField(cat(3, ones(3, 3), 2 * ones(3, 3)), [1, 2, 1, 2])
    """
    c = cube(inputData)
    b = real(background, "background").reshape(-1)
    if b.size == c.shape[2]:
        ref = b
    elif b.size == 4:
        r0, r1, c0, c1 = (int(v) for v in b)
        if not (1 <= r0 <= r1 <= c.shape[0] and 1 <= c0 <= c1 <= c.shape[1]):
            raise ValueError("background region is outside the cube")
        ref = c[r0 - 1:r1, c0 - 1:c1].reshape(-1, c.shape[2]).mean(axis=0)
    else:
        raise ValueError("background must be a spectrum with one value per band or a 4-element region")
    if np.any(ref == 0):
        raise ValueError("The reference spectrum contains zeros")
    return c / ref


def empiricalLine(inputData, imageSpectra, groundReflectance):
    """Empirical line calibration of a spectral cube to reflectance from reference targets.

    imageSpectra (K-by-C) are measured values of K reference targets and groundReflectance (K-by-C or a
    length-K vector for a flat target reflectance) their known reflectances. For each band a straight line
    reflectance = gain * value + offset is fitted by least squares (K >= 2) and applied to the cube. Returns
    (calibrated cube, gain, offset).

    Example: empiricalLine(cat(3, [[10, 20]], [[30, 60]]), [[10, 30], [20, 60]], [0.1, 0.2])
    """
    c = cube(inputData)
    x = np.atleast_2d(real(imageSpectra, "imageSpectra"))
    if x.shape[1] != c.shape[2] or x.shape[0] < 2:
        raise ValueError("imageSpectra must have one row per target (at least two) and one column per band")
    g = real(groundReflectance, "groundReflectance")
    if g.ndim == 1 and g.size == x.shape[0]:
        g = np.repeat(g[:, None], x.shape[1], axis=1)
    if g.shape != x.shape:
        raise ValueError("groundReflectance must match imageSpectra or give one value per target")
    gain = np.zeros(x.shape[1])
    off = np.zeros(x.shape[1])
    for b in range(x.shape[1]):
        if np.ptp(x[:, b]) == 0:
            raise ValueError("The targets do not vary in a band")
        gain[b], off[b] = np.polyfit(x[:, b], g[:, b], 1)
    return c * gain + off, gain, off


def ppi(inputData, numProjections=1000, *, seed=None):
    """Pixel purity index: count how often each pixel is extreme along random projection directions.

    inputData is M-by-N-by-C. For numProjections random unit vectors the spectra are projected and the
    pixels with the smallest and largest projection receive one count each. High counts mark candidate
    pure pixels (endmembers). Returns an integer M-by-N count image; seed fixes the directions.

    Example: ppi(cat(3, [[1, 0, 0.5]], [[0, 1, 0.5]], [[0, 0, 0.5]]), 50, seed=1)
    """
    c = cube(inputData)
    n = scalar(numProjections, "numProjections", 1, integer=True)
    rng = rng_for(seed)
    flat = c.reshape(-1, c.shape[2])
    centered = flat - flat.mean(axis=0)
    dirs = rng.normal(size=(n, c.shape[2]))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    proj = centered @ dirs.T
    counts = np.zeros(flat.shape[0], int)
    np.add.at(counts, proj.argmax(axis=0), 1)
    np.add.at(counts, proj.argmin(axis=0), 1)
    return counts.reshape(c.shape[:2])
