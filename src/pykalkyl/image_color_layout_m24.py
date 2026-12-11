"""Color, image layout, and segmentation similarity operations."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .catalog import _integer
from .image_analysis import hsv2rgb, rgb2hsv
from .image_color import _rgb_output, _rgb_values, rgb2lab
from .image_features import bwperim
from .noise import _real_scalar


def _real(values, name):
    data = np.asarray(values)
    if not data.size or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError(f"{name} must contain real finite numeric values")
    return data


def colorangle(rgb1, rgb2):
    """Return the angle in degrees between two RGB color triplets.

    Example: colorangle([1, 1, 0], [1, 0, 0])
    """
    first, second = (_real(value, "RGB color").astype(float).squeeze() for value in (rgb1, rgb2))
    if first.shape != (3,) or second.shape != (3,):
        raise ValueError("Each RGB color must contain three components")
    product = np.linalg.norm(first) * np.linalg.norm(second)
    if product == 0:
        return float("nan")
    return float(np.rad2deg(np.arccos(np.clip(np.dot(first, second) / product, -1, 1))))


def _lab(data, is_lab):
    if not is_lab and data.dtype.kind in "iu" and data.dtype not in (np.uint8, np.uint16):
        data = data.astype(float)
    if data.ndim <= 3:
        return data if is_lab else rgb2lab(data)
    if is_lab:
        return np.moveaxis(data, 2, -1)
    colors = np.moveaxis(data, 2, -1)
    return rgb2lab(colors.reshape(-1, 3)).reshape(colors.shape)


def deltaE(I1, I2, *, isInputLab=False):
    """Return CIE76 color distance between corresponding sRGB or L*a*b* colors.

    Supports triplets, K-by-3 color lists, images and H-by-W-by-3-by-N batches.

    Example: deltaE([[50, 5, 10], [50, 0, 0]], [50, 0, 0], isInputLab=True)
    """
    first, second = (_real(data, "Color data") for data in (I1, I2))
    if isInputLab not in (0, 1):
        raise ValueError("isInputLab must be logical")
    for data in (first, second):
        if not 1 <= data.ndim <= 4 or data.shape[min(2, data.ndim - 1)] != 3:
            raise ValueError("Color data require exactly three channels")
    if first.shape != second.shape and first.size != 3 and second.size != 3:
        raise ValueError("Supply matching color data or compare with a single reference color")
    if first.size == 3:
        first = first.reshape(3)
    if second.size == 3:
        second = second.reshape(3)
    lab1, lab2 = _lab(first, isInputLab), _lab(second, isInputLab)
    result = np.linalg.norm(lab1.astype(float) - lab2.astype(float), axis=-1)
    if max(first.ndim, second.ndim) == 4:
        result = np.expand_dims(result, 2)
    elif max(first.ndim, second.ndim) == 2:
        result = result[:, None]
    narrow = (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32"))
    dtype = np.float32 if first.dtype in narrow and second.dtype in narrow else np.float64
    return result.astype(dtype)[()]


def axes2pix(n, extent, axesCoord):
    """Convert axes coordinates linearly to intrinsic 1-based pixel coordinates.

    Example: axes2pix(5, [10, 50], [10, 20, 50])
    """
    count = _integer(n, 1, "Image size")
    limits = _real(extent, "Extent").reshape(-1)
    data = _real(axesCoord, "Axes coordinates")
    if len(limits) != 2:
        raise ValueError("Image extent requires two endpoints")
    scale = (count - 1) / (float(limits[1]) - float(limits[0])) if count > 1 and limits[0] != limits[1] else 1.
    dtype = np.float32 if all(np.asarray(a).dtype == np.float32 for a in (n, extent, axesCoord)) else np.float64
    return np.asarray(1 + (data.astype(float) - limits[0]) * scale, dtype=dtype)[()]


def _jitter_range(value, name, *, contrast=False):
    data = _real(value, name).ravel()
    if len(data) == 1:
        amount = data.item()
        if amount < 0 or not contrast and amount > 1:
            raise ValueError(f"{name} offset must be nonnegative and in its valid range")
        return (1 - amount, 1 + amount) if contrast else (-amount, amount)
    if len(data) != 2 or data[0] > data[1] or not contrast and np.any(abs(data) > 1):
        raise ValueError(f"{name} endpoints must be ordered and in their valid range")
    return tuple(data)


def jitterColorHSV(I, *, Hue=0, Saturation=0, Brightness=0, Contrast=0, seed=None):
    """Apply independent uniform hue, saturation, brightness and contrast changes.

    One draw per operation applies to the entire image. Set seed for repeatability.

    Example: jitterColorHSV([[[1, 0, 0], [0, 1, 0]]], Hue=[0.25, 0.25], seed=17)
    """
    source = np.asarray(I)
    if source.ndim != 3:
        raise ValueError("Jitter requires an H-by-W-by-3 RGB image")
    data, values = _rgb_values(source.astype(float) if source.dtype.kind in "iu" and source.dtype not in (np.uint8, np.uint16) else source)
    rng = np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))
    h, s, b = (rng.uniform(*_jitter_range(value, name)) for value, name in (
        (Hue, "Hue"), (Saturation, "Saturation"), (Brightness, "Brightness")))
    c = rng.uniform(*_jitter_range(Contrast, "Contrast", contrast=True))
    if (h, s, b, c) == (0, 0, 0, 1):
        return data.copy()
    hsv = rgb2hsv(values)
    hsv[..., 0] = (hsv[..., 0] + h) % 1
    hsv[..., 1] = np.clip(hsv[..., 1] + s, 0, 1)
    hsv[..., 2] = np.clip(np.clip(hsv[..., 2] * c, 0, 1) + b, 0, 1)
    return _rgb_output(hsv2rgb(hsv), data.dtype)


def _feature_map(data, format):
    features = np.asarray(data)
    if features.ndim == 2 and format is None:
        features = features[..., None]
    format = str(format).upper() if format is not None else ("SSCB" if features.ndim == 4 else "SSC")
    expected = "BCSS" if features.ndim == 4 else "CSS" if features.ndim == 3 else ""
    if not expected or "".join(sorted(format)) != expected or features.dtype.kind not in "biufc":
        raise ValueError("Use a numeric feature map with two spatial dimensions, channels and optional batch")
    axes = tuple(i for i, label in enumerate(format) if label == "S") + (format.index("C"),)
    if "B" in format:
        axes += (format.index("B"),)
    return features.transpose(axes), np.argsort(axes)


def _blocks(block_size):
    spec = np.asarray(block_size).reshape(-1)
    if len(spec) not in (1, 2):
        raise ValueError("Block size requires one or two positive integers")
    return (_integer(spec[0], 1, "Block height"), _integer(spec[-1], 1, "Block width"))


def spaceToDepth(X, blockSize, *, DataFormat=None):
    """Pack complete spatial blocks into channels in depth-column-row order.

    Supports SSC/SSCB arrays and permutations supplied by DataFormat.

    Example: spaceToDepth([[[1], [2]], [[3], [4]]], 2)
    """
    data, dims = _feature_map(X, DataFormat)
    h, w = _blocks(blockSize)
    rows, cols, channels, *batch = data.shape
    nr, nc = rows // h, cols // w
    blocks = data[:nr * h, :nc * w].reshape(nr, h, nc, w, channels, *batch)
    out = blocks.transpose(0, 2, 1, 3, 4, *range(5, blocks.ndim)).reshape(nr, nc, h * w * channels, *batch)
    return out.transpose(dims)


def depthToSpace(X, blockSize, *, DataFormat=None, Mode="DCR"):
    """Unpack feature channels into spatial blocks in DCR or CRD order.

    Example: depthToSpace([[[1, 2, 3, 4]]], 2)
    """
    data, dims = _feature_map(X, DataFormat)
    h, w = _blocks(blockSize)
    rows, cols, depth, *batch = data.shape
    mode = str(Mode).upper()
    if depth % (h * w) or mode not in {"DCR", "CRD"}:
        raise ValueError("Depth must be a multiple of the block area and mode must be DCR or CRD")
    channels = depth // (h * w)
    tail = tuple(range(5, 5 + len(batch)))
    if mode == "DCR":
        blocks = data.reshape(rows, cols, h, w, channels, *batch).transpose(0, 2, 1, 3, 4, *tail)
    else:
        blocks = data.reshape(rows, cols, channels, h, w, *batch).transpose(0, 3, 1, 4, 2, *tail)
    return blocks.reshape(rows * h, cols * w, channels, *batch).transpose(dims)


def _segments(labels):
    data = np.asarray(labels)
    if (data.ndim not in (2, 3) or not data.size or data.dtype.kind not in "biuf"
            or not np.isfinite(data).all() or np.any(data < 0) or np.any(data != np.floor(data))):
        raise ValueError("Supply a 2-D or 3-D mask or nonnegative integer label array")
    return data


def _boundary_scores(first, second, threshold):
    pred, truth = bwperim(first), bwperim(second)
    if not np.any(pred) or not np.any(truth):
        agreement = float(not np.any(pred) and not np.any(truth))
        return agreement, agreement
    precision = float(np.mean(distance_transform_edt(~truth)[pred] <= threshold))
    recall = float(np.mean(distance_transform_edt(~pred)[truth] <= threshold))
    return precision, recall


def bfscore(prediction, groundTruth, threshold=None, *, nargout=1):
    """Compute classwise contour precision, recall and harmonic-mean F1 scores.

    Supports two or three spatial dimensions, Boolean masks and numeric labels.
    Label zero is background. Use nargout=3 for score, precision and recall.

    Example: bfscore([[True, True], [False, False]], [[True, False], [False, False]], 1, nargout=3)
    """
    pred, truth = (_segments(v) for v in (prediction, groundTruth))
    if pred.shape != truth.shape or (pred.dtype.kind == "b") != (truth.dtype.kind == "b"):
        raise ValueError("Both segmentations must share shape and be masks or label arrays")
    if nargout not in {1, 2, 3}:
        raise ValueError("Request one to three outputs")
    distance = 0.0075 * np.linalg.norm(pred.shape) if threshold is None else _real_scalar(threshold, "Threshold")
    if distance <= 0:
        raise ValueError("Threshold must be positive")
    binary = pred.dtype.kind == "b"
    labels = [1] if binary else np.union1d(pred, truth)
    pairs = [_boundary_scores(pred == label, truth == label, distance) for label in labels if label != 0]
    precision, recall = np.asarray(pairs, dtype=float).reshape(-1, 2).T
    score = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=precision + recall > 0)
    outputs = tuple(float(a[0]) if binary else a[:, None] for a in (score, precision, recall))
    return outputs[0] if nargout == 1 else outputs[:nargout]
