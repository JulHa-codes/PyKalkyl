"""Image mask selection, neighborhood modes, histograms and Lab encodings."""

from math import prod

import numpy as np

from .catalog import _integer
from .image import _RGB_TYPES, _normalized_intensities, _require_unit_range
from .image_analysis import _connectivity
from .image_color import _WHITES, _triplets
from .image_geometry import _image_matrix, _real
from .image_intensity import _from_unit_range, _quantized
from .image_morphology import _border_selection, _morphology_image, _offsets, _reconstruction, _shift_slices
from .image_neighborhood import _sizes
from .signal_prediction import _outputs


def boundarymask(L, conn=8):
    """Mark pixels with a different-valued neighbor in a 2-D label or binary image.

    Example: boundarymask([[1, 1, 2, 2]], 4)
    """
    values = _image_matrix(L)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError("Supply finite nonnegative integer labels or a binary image")
    if _integer(conn, 1, "Connectivity") not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8")
    _, structure = _connectivity(conn, 2)
    mask = np.zeros(values.shape, dtype=bool)
    for offset in _offsets(structure):
        if offset > (0, 0):
            source, target = _shift_slices(offset, values.shape)
            different = values[source] != values[target]
            mask[source] |= different
            mask[target] |= different
    return mask


def circles2mask(centers, radii, maskSize):
    """Rasterize a union of circles at 1-based (x, y) pixel centers.

    Example: circles2mask([[2, 2], [4, 4]], [1, 1], [5, 5])
    """
    points = np.atleast_2d(np.asarray(centers))
    radius = np.asarray(radii)
    size = np.asarray(maskSize).ravel()
    if (points.shape == (1, 0) and not radius.size):
        points = points.reshape(0, 2)
    if (points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in "uif"
            or radius.dtype.kind not in "uif" or radius.ndim > 2 or not np.isfinite(points).all()
            or not np.all(np.isfinite(radius) & (radius >= 0)) or radius.size != len(points) or size.size != 2):
        raise ValueError("Supply center/radius pairs and [height, width]")
    height, width = [_integer(value, 0, "Mask dimension") for value in size]
    result = np.zeros((height, width), dtype=bool)
    for (x, y), r in zip(points.astype(float), radius.astype(float).ravel(), strict=True):
        x0, x1 = int(np.ceil(max(1, x - r))), int(np.floor(min(width, x + r)))
        y0, y1 = int(np.ceil(max(1, y - r))), int(np.floor(min(height, y + r)))
        if x0 <= x1 and y0 <= y1:
            xd, yd = np.ogrid[y0:y1 + 1, x0:x1 + 1]
            result[y0 - 1:y1, x0 - 1:x1] |= np.hypot(yd - x, xd - y) <= r
    return result


def grayconnected(I, row, column, tolerance=None, *, Connectivity=8):
    """Flood-fill similar pixels within a tolerance around a 1-based grayscale seed.

    Example: grayconnected([[.1, .16, .9], [.2, .3, .9]], 1, 1, .1, Connectivity=4)
    """
    from scipy.ndimage import binary_propagation

    values = _image_matrix(I)
    r, c = _integer(row, 1, "Row") - 1, _integer(column, 1, "Column") - 1
    default = 32 if values.dtype.kind in "iu" else .1
    tol = default if tolerance is None else _real(tolerance, "Tolerance")
    if r >= values.shape[0] or c >= values.shape[1] or tol < 0 or not np.isfinite(values).all():
        raise ValueError("Supply a valid seed, finite image and nonnegative tolerance")
    if _integer(Connectivity, 1, "Connectivity") not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8")
    _, structure = _connectivity(Connectivity, 2)
    seed = np.zeros(values.shape, dtype=bool)
    seed[r, c] = True
    mask = np.abs(values.astype(float) - float(values[r, c])) <= tol
    return binary_propagation(seed, structure=structure, mask=mask)


def imkeepborder(I, *, Borders=None, Connectivity=None):
    """Retain bright grayscale or logical structures connected to selected borders.

    Supports 2-D images and 3-D volumes. Borders can name sides in 2-D or
    give a per-dimension first/last flag matrix.

    Example: imkeepborder([[0, 1, 0], [0, 0, 0], [1, 0, 1]], Borders='top')
    """
    data = _morphology_image(I)
    _, structure = _connectivity(Connectivity, data.ndim)
    selected = _border_selection(Borders, data.ndim)
    if not data.size:
        return data.copy()
    baseline = min(0, data.min().item())
    marker = np.full_like(data, baseline)
    for axis, side in np.argwhere(selected):
        index = [slice(None)] * data.ndim
        index[axis] = -1 if side else 0
        marker[tuple(index)] = data[tuple(index)]
    return _reconstruction(marker, data, structure)


def modefilt(A, filtSize=None, padopt="symmetric"):
    """Filter a 2-D image or 3-D volume by the local numeric mode.

    Prefer the center pixel if tied for the mode. Otherwise choose the
    smallest tied value. Choose symmetric, replicated or zero padding.

    Example: modefilt([[1, 1, 2], [2, 3, 3], [1, 1, 3]])
    """
    data = _morphology_image(A)
    if isinstance(filtSize, str):
        padopt, filtSize = filtSize, None
    size = _sizes(3 if filtSize is None else filtSize, data.ndim, "Filter size", odd=False)
    modes = {"symmetric": "symmetric", "replicate": "edge", "zeros": "constant"}
    if padopt not in modes:
        raise ValueError("Padding must be symmetric, replicate or zeros")
    if not data.size:
        return data.copy()
    padded = np.pad(data, [(n // 2, (n - 1) // 2) for n in size], mode=modes[padopt])
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    samples = prod(size)
    steps = np.arange(samples)
    batch_size = max(1, 400_000 // (samples * prod(data.shape[1:])))
    output = np.empty_like(data)
    for start in range(0, data.shape[0], batch_size):
        section = slice(start, start + batch_size)
        sorted_values = np.sort(windows[section].reshape(-1, samples), axis=1)
        diff = sorted_values[:, :-1] != sorted_values[:, 1:]
        left = np.maximum.accumulate(np.where(np.pad(diff, ((0, 0), (1, 0)), constant_values=True),
                                              steps, 0), axis=1)
        right = np.minimum.accumulate(np.where(np.pad(diff, ((0, 0), (0, 1)), constant_values=True),
                                               steps + 1, samples)[:, ::-1], axis=1)[:, ::-1]
        counts = right - left
        rows = np.arange(len(sorted_values))
        best = counts.argmax(axis=1)
        centers = data[section].reshape(-1, 1)
        may_keep_center = np.any((counts == counts[rows, best, None]) & (sorted_values == centers), axis=1)
        output[section] = np.where(may_keep_center, centers[:, 0],
                                   sorted_values[rows, best]).reshape(data[section].shape)
    return output


def _histogram_match(data, target, bins, method):
    from scipy.interpolate import PchipInterpolator

    source = _normalized_intensities(data)
    reference = _normalized_intensities(target)
    _require_unit_range(source, "Source image")
    _require_unit_range(reference, "Reference image")
    if not source.size or not reference.size:
        raise ValueError("Source and reference images must be nonempty")
    counts = np.bincount(_quantized(reference, bins).ravel(), minlength=bins)
    populated = np.flatnonzero(counts)
    reference_counts = counts[populated]
    target_cdf = (np.cumsum(reference_counts) - reference_counts / 2) / reference.size
    _, index, source_counts = np.unique(source, return_inverse=True, return_counts=True)
    source_cdf = (np.cumsum(source_counts) - source_counts / 2) / source.size
    if method == "polynomial" and populated.size > 1:
        transform = PchipInterpolator(target_cdf, populated, extrapolate=False)
        mapped = transform(np.clip(source_cdf, target_cdf[0], target_cdf[-1]))
    else:
        closest = np.searchsorted(target_cdf, source_cdf)
        upper = np.minimum(closest, populated.size - 1)
        lower = np.maximum(closest - 1, 0)
        nearest = np.where(source_cdf - target_cdf[lower] <= target_cdf[upper] - source_cdf,
                           lower, upper)
        mapped = populated[nearest]
    result = (mapped / max(1, bins - 1))[index].reshape(data.shape)
    return _from_unit_range(result, data.dtype), counts


def imhistmatch(I, ref, nbins=64, *, Method="uniform", nargout=1):
    """Match a grayscale or RGB image's histogram to a reference image.

    The uniform method maps quantiles to discrete bins. Use polynomial
    for cubic Hermite quantile interpolation. nargout=2 adds reference counts.

    Example: imhistmatch([[.2, .5, .8]], [[.1, .2, .4]], 8, nargout=2)
    """
    count, bins = _outputs(nargout, 2), _integer(nbins, 1, "Histogram bin count")
    supported = _RGB_TYPES + (np.int16,)
    image = _image_matrix(I, planes=True, allowed=supported)
    target = _image_matrix(ref, planes=True, allowed=supported)
    if Method not in ("uniform", "polynomial"):
        raise ValueError("Choose uniform or polynomial histogram matching")
    if any(value.ndim == 3 and value.shape[2] != 3 for value in (image, target)):
        raise ValueError("Supply grayscale images or RGB images with three channels")
    if image.ndim == 2:
        if target.ndim == 3:
            raise ValueError("Use a grayscale reference with a grayscale input")
        matched, hist = _histogram_match(image, target, bins, Method)
    else:
        results = [_histogram_match(image[..., i], target[..., i] if target.ndim == 3 else target, bins, Method)
                   for i in range(3)]
        matched = np.stack([result for result, _ in results], axis=2)
        hist = np.stack([hist for _, hist in results]) if target.ndim == 3 else results[0][1]
    return matched if count == 1 else (matched, np.atleast_2d(hist))


def imhistmatchn(I, ref, nbins=64, *, nargout=1):
    """Match flattened intensity distributions of N-D grayscale arrays.

    nargout=2 also returns the reference histogram.

    Example: imhistmatchn([[[.2, .6]]], [[[.1, .8]]], 16)
    """
    from .image import _image_array

    count = _outputs(nargout, 2)
    bin_count = _integer(nbins, 1, "Histogram bin count")
    supported = _RGB_TYPES + (np.int16,)
    image, target = _image_array(I, supported), _image_array(ref, supported)
    result, histogram = _histogram_match(image, target, bin_count, "uniform")
    return result if count == 1 else (result, histogram[None, :])


def lab2double(lab):
    """Decode ICC uint8/uint16 or convert floating data to standard CIE Lab doubles.

    Example: lab2double(array([[255, 128, 128]], dtype='uint8'))
    """
    data = _triplets(lab, _RGB_TYPES)
    result = data.astype(float)
    if data.dtype.kind == "u":
        result /= 256 if data.dtype == np.uint16 else 1
        result[..., 0] *= 100 / 255
        result[..., 1:] -= 128
    return result


def _encode_lab(lab, dtype):
    values = lab2double(lab)
    values[..., 0] *= 255 / 100
    values[..., 1:] += 128
    if dtype == np.uint16:
        values *= 256
    return np.clip(np.floor(values + .5), 0, np.iinfo(dtype).max).astype(dtype)


def lab2uint8(lab):
    """Encode CIE Lab triplets in the ICC 8-bit representation.

    Example: lab2uint8([[100, 0, 0], [50, 5, -5]])
    """
    return _encode_lab(lab, np.uint8)


def lab2uint16(lab):
    """Encode CIE Lab triplets in the ICC 16-bit representation.

    Example: lab2uint16([[100, 0, 0], [50, 5, -5]])
    """
    return _encode_lab(lab, np.uint16)


def whitepoint(illuminant="icc"):
    """Return an XYZ white point with Y=1 for a standard illuminant.

    Example: whitepoint('d65')
    """
    if not isinstance(illuminant, str) or illuminant.casefold() not in _WHITES:
        raise ValueError("Choose ICC, A, C, E, D50, D55 or D65")
    name = illuminant.casefold()
    if name == "icc":
        return np.array([31595, 32768, 27030]) / 32768
    return np.asarray(_WHITES[name]).copy()
