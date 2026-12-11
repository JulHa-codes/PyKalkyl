"""Bounding-box transformations, nonmaximal suppression, and stereo geometry."""

import numpy as np

from .catalog import _integer
from .image_geometry import _real
from .image_registration import (
    _coordinates, _map_points, _normalize_points, _point_pairs, _reference_values, _transform_matrix,
)


def _boxes(values, *, rotated=False):
    source = np.asarray(values)
    dtype = np.float32 if isinstance(values, np.ndarray) and source.dtype != np.float64 else np.float64
    boxes = np.atleast_2d(_coordinates(source, "Bounding boxes"))
    if boxes.shape == (1, 0):
        boxes = boxes.reshape(0, 4)
    widths = (4, 5) if rotated else (4,)
    if boxes.ndim != 2 or boxes.shape[1] not in widths or np.any(boxes[:, 2:4] < 0):
        raise ValueError("Supply rows of [x, y, width, height] with nonnegative sizes" +
                         (" or rotated rectangle rows" if rotated else ""))
    return boxes, dtype


def _intersection(first, second):
    lower = np.maximum(first[..., :2], second[..., :2])
    upper = np.minimum(first[..., :2] + first[..., 2:], second[..., :2] + second[..., 2:])
    return lower, np.maximum(upper - lower, 0)


def _overlap(first, second, ratio_type):
    _, sizes = _intersection(first, second)
    common = np.prod(sizes, axis=-1)
    left, right = (np.prod(values[..., 2:], axis=-1) for values in (first, second))
    denominator = left + right - common if ratio_type == "union" else np.minimum(left, right)
    return np.divide(common, denominator, out=np.zeros_like(common), where=denominator > 0)


def _ratio_type(value):
    if not isinstance(value, str) or value.lower() not in ("union", "min"):
        raise ValueError("Ratio type must be 'Union' or 'Min'")
    return value.lower()


def bboxOverlapRatio(first, second, ratio_type="Union"):
    """Compare all pairs of axis-aligned 2-D bounding boxes.

    Each input uses rows [x, y, width, height]. Divide intersection area
    by union area (default) or the smaller of the two areas with 'Min'.

    Example: bboxOverlapRatio([[150, 80, 100, 100]], [[200, 130, 150, 150]])
    """
    left, left_dtype = _boxes(first)
    right, right_dtype = _boxes(second)
    return _overlap(left[:, None, :], right[None, :, :], _ratio_type(ratio_type)).astype(
        np.result_type(left_dtype, right_dtype), copy=False,
    )


def _rectangle_corners(boxes):
    offsets = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    if boxes.shape[1] == 4:
        return boxes[:, None, :2] + boxes[:, None, 2:4] * offsets
    relative = boxes[:, None, 2:4] * (offsets - 0.5)
    angle = np.deg2rad(boxes[:, 4:5])
    cosine, sine = np.cos(angle), np.sin(angle)
    x, y = relative[..., 0], relative[..., 1]
    rotated = np.stack((cosine * x - sine * y, sine * x + cosine * y), axis=-1)
    return boxes[:, None, :2] + rotated


def bbox2points(rectangles):
    """Convert rectangular boxes to four counterclockwise image corners.

    Supply [x, y, width, height] or [cx, cy, width, height, yaw] rows.
    Positive yaw rotates clockwise in image coordinates. A single box
    returns a 4 by 2 array. Multiple boxes return 4 by 2 by N.

    Example: bbox2points([10, 20, 50, 60])
    """
    boxes, dtype = _boxes(rectangles, rotated=True)
    vertices = _rectangle_corners(boxes).astype(dtype, copy=False)
    return vertices[0] if len(vertices) == 1 else np.moveaxis(vertices, 0, -1)


def bboxresize(boxes, scale):
    """Scale 2-D axis-aligned boxes together with a resized image.

    Supply a positive scalar or [row scale, column scale]. The intrinsic
    image edge at 0.5 is the coordinate origin for scaling.

    Example: bboxresize([[0.5, 0.5, 4, 2]], [2, 3])
    """
    rectangles, dtype = _boxes(boxes)
    factors = _coordinates(scale, "Scale").squeeze()
    if factors.ndim == 0:
        factors = np.repeat(factors, 2)
    if factors.shape != (2,) or np.any(factors <= 0):
        raise ValueError("Scale must be positive and scalar or [row scale, column scale]")
    spatial = factors[::-1]
    output = np.hstack(((rectangles[:, :2] - 0.5) * spatial + 0.5, rectangles[:, 2:] * spatial))
    return output.astype(dtype, copy=False)


def _threshold(value, *, includes_zero=False):
    threshold = _real(value, "Overlap threshold")
    if not 0 <= threshold <= 1 or not includes_zero and threshold == 0:
        raise ValueError("Overlap threshold must be in (0, 1]" if not includes_zero else
                         "Overlap threshold must be in [0, 1]")
    return threshold


def _clip_boxes(boxes, window, threshold):
    corner, size = _intersection(boxes, window)
    full = np.prod(boxes[:, 2:], axis=1)
    remaining = np.prod(size, axis=1)
    keep = np.flatnonzero((remaining > 0) & (remaining >= threshold * full))
    return corner[keep], size[keep], keep


def bboxcrop(boxes, window, *, overlap_threshold=1, return_indices=False):
    """Clip 2-D boxes against an [x, y, width, height] crop window.

    Retain boxes with the requested fraction of their original area.
    The crop origin maps to (1, 1). Optional retained indices are one-based.

    Example: bboxcrop([[2, 2, 2, 2]], [2, 2, 3, 3], return_indices=True)
    """
    rectangles, dtype = _boxes(boxes)
    crop, _ = _boxes(window)
    if len(crop) != 1 or np.any(crop[0, 2:] <= 0):
        raise ValueError("Supply one crop window with positive extent")
    corner, size, retained = _clip_boxes(rectangles, crop[0], _threshold(overlap_threshold))
    result = np.hstack((corner - crop[0, :2] + 1, size)).astype(dtype, copy=False)
    return (result, (retained + 1).reshape(-1, 1)) if return_indices else result


def bboxwarp(boxes, transform, output_reference, *, overlap_threshold=1, return_indices=False):
    """Warp axis-aligned 2-D boxes and clip them in an imref2d output view.

    Warped corners define an axis-aligned enclosure. Returns intrinsic
    output image coordinates and optional one-based retained indices.

    Example: bboxwarp([[1, 1, 2, 2]], rigidtform2d([2, 1]), imref2d([8, 8]))
    """
    rectangles, dtype = _boxes(boxes)
    matrix = _transform_matrix(transform)
    if matrix.shape != (3, 3):
        raise ValueError("Bounding boxes require a 2-D transformation")
    _, limits, spacing = _reference_values(output_reference, 2)
    points = _rectangle_corners(rectangles)
    denominators = points @ matrix[-1, :-1] + matrix[-1, -1]
    bounded = np.flatnonzero(~((denominators.min(axis=1) <= 0) & (denominators.max(axis=1) >= 0)))
    warped = _map_points(points[bounded], matrix)
    low, high = warped.min(axis=1), warped.max(axis=1)
    window = np.r_[limits[:, 0], limits[:, 1] - limits[:, 0]]
    corner, size, kept = _clip_boxes(np.hstack((low, high - low)), window, _threshold(overlap_threshold))
    result = np.hstack(((corner - limits[:, 0]) / spacing + 0.5, size / spacing)).astype(dtype, copy=False)
    return (result, (bounded[kept] + 1).reshape(-1, 1)) if return_indices else result


def _confidence_vector(values, length, label, *, categorical=False):
    data = np.asarray(values)
    if data.ndim == 2 and 1 in data.shape:
        data = data.ravel()
    numeric = data.dtype.kind in "iuf" and np.isfinite(data).all()
    if data.shape != (length,) or not (numeric or categorical and data.dtype.kind in "US"):
        raise ValueError(f"Supply one valid {label} per bounding box")
    return data


def _suppress(boxes, scores, labels, overlap_threshold, ratio_type, num_strongest):
    ratio = _ratio_type(ratio_type)
    threshold = _threshold(overlap_threshold, includes_zero=True)
    unlimited = num_strongest is None or isinstance(num_strongest, (float, np.floating)) and num_strongest == np.inf
    limit = len(boxes) if unlimited else min(_integer(num_strongest, 1, "Maximum number"), len(boxes))
    pending = np.argsort(-scores.astype(float), kind="stable")
    selected = []
    while pending.size and len(selected) < limit:
        strongest, rest = pending[0], pending[1:]
        selected.append(strongest)
        overlap = _overlap(boxes[strongest], boxes[rest], ratio)
        suppressed = overlap > threshold
        if labels is not None:
            suppressed &= labels[rest] == labels[strongest]
        pending = rest[~suppressed]
    return np.asarray(selected, dtype=np.intp)


def selectStrongestBbox(boxes, scores, *, overlap_threshold=0.5, ratio_type="Union",
                        num_strongest=None, return_indices=False):
    """Apply score-ordered greedy nonmaximal suppression to 2-D boxes.

    Returns selected boxes and column scores. Request return_indices=True
    to add their one-based input indices. Equal scores keep input order.

    Example: selectStrongestBbox([[1, 1, 3, 3], [1, 1, 3, 3]], [0.9, 0.7])
    """
    rectangles, dtype = _boxes(boxes)
    confidence = _confidence_vector(scores, len(rectangles), "score")
    selected = _suppress(rectangles, confidence, None, overlap_threshold, ratio_type, num_strongest)
    result = (rectangles[selected].astype(dtype, copy=False), confidence[selected].reshape(-1, 1))
    return (*result, (selected + 1).reshape(-1, 1)) if return_indices else result


def selectStrongestBboxMulticlass(boxes, scores, labels, *, overlap_threshold=0.5,
                                  ratio_type="Union", num_strongest=None, return_indices=False):
    """Apply greedy nonmaximal suppression within each class of 2-D boxes.

    Returns selected boxes, column scores, and column labels. Labels can
    be numeric or text. Request optional one-based input indices.

    Example: selectStrongestBboxMulticlass([[1, 1, 3, 3], [1, 1, 3, 3]], [0.9, 0.7], ['a', 'b'])
    """
    rectangles, dtype = _boxes(boxes)
    confidence = _confidence_vector(scores, len(rectangles), "score")
    classes = _confidence_vector(labels, len(rectangles), "label", categorical=True)
    selected = _suppress(rectangles, confidence, classes, overlap_threshold, ratio_type, num_strongest)
    result = (rectangles[selected].astype(dtype, copy=False), confidence[selected].reshape(-1, 1),
              classes[selected].reshape(-1, 1))
    return (*result, (selected + 1).reshape(-1, 1)) if return_indices else result


def estimateFundamentalMatrix(points1, points2, *, method="Norm8Point", output_class="double",
                              return_inliers=False):
    """Estimate a stereo fundamental matrix by the normalized eight-point method.

    Supply at least eight precisely matched 2-D point pairs without
    outliers. Output has rank two. Optional inlier mask marks all pairs.

    Example: F = estimateFundamentalMatrix([[0, 0], [1, 1], [2, 0], [4, 2], [3, 1], [2, 3], [1, 5], [3, 4]], [[1, 0], [3, 1], [3, 0], [5, 2], [7, 1], [4, 3], [4, 5], [4, 4]])
    """
    if not isinstance(method, str) or method.lower() != "norm8point":
        raise ValueError("Use the normalized eight-point method 'Norm8Point'")
    if output_class not in ("single", "double"):
        raise ValueError("Output class must be 'single' or 'double'")
    first, second = _point_pairs(points1, points2, 8)
    left, left_normalization = _normalize_points(first)
    right, right_normalization = _normalize_points(second)
    homogeneous_left = np.column_stack((left, np.ones(len(left))))
    homogeneous_right = np.column_stack((right, np.ones(len(right))))
    design = (homogeneous_right[:, :, None] * homogeneous_left[:, None, :]).reshape(-1, 9)
    if np.linalg.matrix_rank(design) < 8:
        raise ValueError("Point correspondences do not determine a fundamental matrix")
    _, _, vh = np.linalg.svd(design, full_matrices=len(first) == 8)
    u, s, vectors = np.linalg.svd(vh[-1].reshape(3, 3))
    s[-1] = 0
    denormalized = right_normalization.T @ (u * s) @ vectors @ left_normalization
    scaled = denormalized / np.linalg.norm(denormalized)
    matrix = scaled.astype(np.float32 if output_class == "single" else np.float64)
    return (matrix, np.ones((len(first), 1), dtype=bool)) if return_inliers else matrix
