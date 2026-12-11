"""Binary region selections and dense image/volume measurements."""

from math import prod

import numpy as np

from .bit_conversions import _flag
from .catalog import _integer
from .image_analysis import _binary_image, _components, _connectivity, imerode
from .image_binary import imgradientxyz
from .image_geometry import _IMAGE_TYPES, _real
from .image_neighborhood import _sizes, _volume
from .image_registration import imref2d, imref3d, imwarp
from .image_spatial import transltform2d, transltform3d


def bwarea(BW):
    """Estimate binary object area by weighting each 2-by-2 pixel pattern.

    Example: bwarea([[1, 0], [0, 1]])
    """
    data = np.pad(_binary_image(BW, volume=False), 1).astype(np.uint8)
    a, b, c, d = data[:-1, :-1], data[:-1, 1:], data[1:, :-1], data[1:, 1:]
    patterns = a + 2*b + 4*c + 8*d
    weights = np.array([0, .25, .25, .5, .25, .5, .75, .875,
                        .25, .75, .5, .875, .5, .875, .875, 1])
    return float(weights @ np.bincount(patterns.ravel(), minlength=16))


def bwhitmiss(BW, SE1, SE2=None):
    """Match foreground and background using two masks or a -1/0/+1 interval.

    Example: bwhitmiss([[0, 1, 0, 1, 1, 0]], [[-1, 1, -1]])
    """
    mask = _binary_image(BW)
    if SE2 is None:
        interval = np.asarray(SE1)
        if not interval.size or not np.all(np.isin(interval, (-1, 0, 1))):
            raise ValueError("Supply an interval containing only -1, 0 or 1")
        foreground, background = interval == 1, interval == -1
    else:
        foreground, background = SE1, SE2
    hit = imerode(mask, foreground) if np.any(foreground) else np.ones_like(mask)
    miss = imerode(~mask, background) if np.any(background) else np.ones_like(mask)
    return hit & miss


def _indices(values, limit, label):
    data = np.asarray(values)
    if (data.dtype.kind not in "iuf" or not np.all(np.isfinite(data) & (data == np.floor(data))
                                                   & (data >= 1) & (data <= limit))):
        raise ValueError(f"{label} must contain valid 1-based indices")
    return data.astype(np.intp) - 1


def cc2bw(CC, *, ObjectsToKeep=None):
    """Reconstruct a binary image or volume from a bwconncomp structure.

    Keep all components, or select by 1-based component indices or a logical mask.

    Example: cc2bw(bwconncomp([[1, 0, 1]], 4), ObjectsToKeep=[2])
    """
    if not isinstance(CC, dict) or not {"ImageSize", "NumObjects", "PixelIdxList"} <= CC.keys():
        raise ValueError("Supply a bwconncomp structure")
    size = tuple(_integer(v, 0, "Dimension") for v in np.asarray(CC["ImageSize"]).ravel())
    count = _integer(CC["NumObjects"], 0, "Object count")
    groups = CC["PixelIdxList"]
    if len(size) not in (2, 3) or not isinstance(groups, (list, tuple)) or len(groups) != count:
        raise ValueError("Invalid object count or image size")
    if ObjectsToKeep is None:
        selected = np.arange(count)
    else:
        values = np.asarray(ObjectsToKeep).ravel()
        if values.dtype.kind == "b":
            if values.size != count:
                raise ValueError("Supply one logical value per object")
            selected = np.flatnonzero(values)
        else:
            selected = _indices(values, count, "Object selection")
    flat = np.zeros(prod(size), dtype=bool)
    for i in selected:
        flat[_indices(groups[i], flat.size, "Object pixels")] = True
    return flat.reshape(size, order="F")


def _binary_volume(data):
    mask = _binary_image(data)
    if mask.ndim != 3:
        raise ValueError("Supply a three-dimensional binary volume")
    return mask


def bwselect3(V, c, r, p, n=26, *, nargout=1):
    """Select connected volume objects intersecting 1-based column, row and plane seeds.

    Request nargout=2 for their column-major linear indices.

    Example: bwselect3([[[1, 0, 1]]], 1, 1, 3, nargout=2)
    """
    from scipy.ndimage import label

    volume = _binary_volume(V)
    count = _integer(nargout, 1, "Output count")
    if count > 2:
        raise ValueError("Request one or two outputs")
    rcp = [_indices(value, limit, "Voxel coordinates") for value, limit in zip((r, c, p), volume.shape)]
    if len({index.size for index in rcp}) != 1:
        raise ValueError("Supply equally many columns, rows and planes")
    _, structure = _connectivity(n, 3)
    labeled, _ = label(volume, structure=structure)
    groups = np.unique(labeled[tuple(index.ravel() for index in rcp)])
    mask = np.isin(labeled, groups[groups != 0])
    return mask if count == 1 else (mask, (np.flatnonzero(mask.ravel(order="F")) + 1)[:, None])


def bwvolumefilt(BW, volume_or_count, keep="largest", conn=None):
    """Keep volume components by inclusive voxel-count range or by rank.

    Ties use the first voxel in column-major order.

    Example: bwvolumefilt([[[1, 1, 0, 1]]], 1, 'smallest', 6)
    """
    if conn is None and not isinstance(keep, str):
        conn, keep = keep, "largest"
    mask = _binary_volume(BW)
    _, groups = _components(mask, conn)
    sizes = np.array([len(group) for group in groups], dtype=np.intp)
    values = np.asarray(volume_or_count)
    if not values.ndim:
        count = _integer(values.item(), 0, "Object count")
        if keep not in ("largest", "smallest"):
            raise ValueError("Choose 'largest' or 'smallest'")
        selected = np.argsort(-sizes if keep == "largest" else sizes, kind="stable")[:count]
    else:
        bounds = values.ravel()
        if bounds.size != 2 or bounds.dtype.kind not in "iuf" or not 0 <= bounds[0] <= bounds[1]:
            raise ValueError("Supply an inclusive nonnegative two-element volume range")
        selected = np.flatnonzero((sizes >= bounds[0]) & (sizes <= bounds[1]))
    output = np.zeros(mask.size, dtype=bool)
    for i in selected:
        output[groups[i]] = True
    return output.reshape(mask.shape, order="F")


def label2idx(L):
    """Group 1-based column-major indices by integer label, skipping background zero.

    Missing positive labels produce empty index columns.

    Example: label2idx([[1, 3], [0, 1]])
    """
    data = np.asarray(L)
    if (data.ndim == 0 or data.dtype.kind not in "iuf"
            or np.any(~np.isfinite(data) | (data < 0) | (data != np.floor(data))
                      | (data >= float(np.iinfo(np.intp).max)))):
        raise ValueError("Labels must be nonnegative integers")
    flat = data.ravel(order="F").astype(np.intp)
    indices = np.flatnonzero(flat)
    labels = flat[indices]
    if not len(labels):
        return ()
    order = np.argsort(labels, kind="stable")
    counts = np.bincount(labels[order], minlength=labels.max() + 1)[1:]
    return tuple(group[:, None] for group in np.split(indices[order] + 1, np.cumsum(counts)[:-1]))


def medfilt3(A, neighborhood=(3, 3, 3), padopt="symmetric"):
    """Apply a 3-D median with odd window sides and symmetric, zero or replicated padding.

    Example: medfilt3([[[0, 99, 0]]])
    """
    from scipy.ndimage import median_filter

    values = _volume(A, _IMAGE_TYPES)
    sizes = _sizes(neighborhood, 3, "Neighborhood")
    modes = {"symmetric": "reflect", "zeros": "constant", "replicate": "nearest"}
    if padopt not in modes:
        raise ValueError("Padding must be symmetric, zeros or replicate")
    return median_filter(values, size=sizes, mode=modes[padopt])


def edge3(V, method, thresh, option=None):
    """Detect 3-D edges by Sobel gradients or approximate Canny hysteresis.

    Supports approximate non-maximum suppression and optional Sobel 'nothinning'.
    Thresholds are relative to the maximum gradient of the input volume.

    Example: edge3([[[0, 0, 1, 1]]], 'Sobel', .3, 'nothinning')
    """
    from scipy.ndimage import binary_propagation, gaussian_filter, map_coordinates

    data = _volume(V, _IMAGE_TYPES).astype(float)
    mode = method.lower() if isinstance(method, str) else ""
    thresholds = np.asarray(thresh, dtype=float).ravel()
    if (not thresholds.size or not np.all(np.isfinite(thresholds) & (thresholds >= 0))
            or np.any(thresholds > 1)):
        raise ValueError("Supply relative thresholds in [0, 1]")
    if mode == "sobel":
        if thresholds.size != 1 or option not in (None, "thinning", "nothinning"):
            raise ValueError("Sobel takes one threshold and an optional thinning mode")
        gx, gy, gz = imgradientxyz(data, "sobel")
        high = thresholds[0]
    elif mode == "approxcanny":
        if thresholds.size > 2 or np.any(np.diff(thresholds) < 0):
            raise ValueError("Supply one high threshold or increasing low/high thresholds")
        sigma = 1. if option is None else _real(option, "Sigma")
        if sigma <= 0:
            raise ValueError("Sigma must be positive")
        high = thresholds[-1]
        low = .4 * high if thresholds.size == 1 else thresholds[0]
        gy, gx, gz = [gaussian_filter(data, sigma, order=tuple(int(i == axis) for i in range(3)),
                                      mode="nearest") for axis in range(3)]
    else:
        raise ValueError("Method must be 'Sobel' or 'approxcanny'")
    magnitude = np.hypot(np.hypot(gx, gy), gz)
    peak = magnitude.max(initial=0.)
    strong = magnitude > high * peak
    if mode == "sobel" and option == "nothinning":
        return strong
    divisor = np.where(magnitude > 0, magnitude, 1.)
    steps = np.stack((gy, gx, gz)) / divisor
    coords = np.indices(magnitude.shape, dtype=float)
    before = map_coordinates(magnitude, coords - steps, order=1, mode="nearest")
    after = map_coordinates(magnitude, coords + steps, order=1, mode="nearest")
    thinned = (magnitude > before) & (magnitude >= after)
    if mode == "sobel":
        return thinned & strong
    return binary_propagation(thinned & strong, mask=thinned & (magnitude > low * peak),
                              structure=np.ones((3, 3, 3), dtype=bool))


def imtranslate(A, translation, method="linear", *, OutputView="same", FillValues=0,
                return_reference=False):
    """Translate a 2-D image or 3-D volume in intrinsic pixel units.

    Supports nearest or linear sampling, scalar fill and same or full bounds.

    Example: imtranslate([[1, 2, 3]], [1, 0], 'nearest', OutputView='full')
    """
    displacement = np.asarray(translation, dtype=float).ravel()
    if displacement.size not in (2, 3) or not np.all(np.isfinite(displacement)):
        raise ValueError("Supply two or three finite intrinsic shifts")
    dimensions = displacement.size
    data = np.atleast_2d(np.asarray(A))
    if data.ndim not in (2, 3) or data.ndim < dimensions or not data.size:
        raise ValueError("Supply a nonempty image or volume matching the translation")
    if OutputView not in ("same", "full"):
        raise ValueError("OutputView must be 'same' or 'full'")
    shape = data.shape[:dimensions]
    if OutputView == "same":
        output = imref2d(shape) if dimensions == 2 else imref3d(shape)
    else:
        axes = (1, 0) if dimensions == 2 else (1, 0, 2)
        shift = tuple(int(np.ceil(abs(value))) for value in displacement)
        size = list(shape)
        limits = []
        for axis, value, pixels in zip(axes, displacement, shift):
            size[axis] += pixels
            limits.append((.5 - (pixels if value < 0 else 0),
                           shape[axis] + .5 + (pixels if value > 0 else 0)))
        output = imref2d(size, *limits) if dimensions == 2 else imref3d(size, *limits)
    transform = transltform2d(displacement) if dimensions == 2 else transltform3d(displacement)
    return imwarp(A, transform, interpolation=method, output_view=output, fill_values=FillValues,
                  smooth_edges=True, return_reference=_flag(return_reference, "return_reference"))
