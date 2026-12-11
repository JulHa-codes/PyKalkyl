"""Group summaries, categorical encodings, and classification evaluation."""

import numpy as np

from .statistical_learning import _observations, _outputs, _sample_vector
from .statistical_tests import _category_indices


def _label_vector(values):
    data = np.asarray(values, dtype=object)
    if data.ndim > 2 or (data.ndim == 2 and 1 not in data.shape):
        raise ValueError("Group labels must be a row or column vector")
    return data.ravel()


def _labels(values):
    data = _label_vector(values)
    indices, names = _category_indices(data, False)
    present = indices >= 0
    levels = np.empty(len(names), dtype=object)
    levels[indices[present]] = data[present]
    return indices, names, levels


def grp2idx(s, *, nargout=1):
    """Encode numeric or text group labels as one-based column indices.

    Numeric levels sort by value and text levels keep their first appearance.
    Missing labels give NaN. Optional outputs contain names and raw levels.

    Example: codes, names, levels = grp2idx(['B', 'A', 'B'], nargout=3)
    """
    indices, names, levels = _labels(s)
    codes = np.where(indices < 0, np.nan, indices + 1) if (indices < 0).any() else indices + 1
    return _outputs(nargout, codes[:, None], np.asarray(names, dtype=str)[:, None], levels[:, None])


def dummyvar(group):
    """Expand numeric grouping columns into one-hot indicator blocks.

    Each block covers levels from 1 through the maximum positive integer
    label in its column, including absent levels. NaN gives a missing block.

    Example: dummyvar([1, 3, 2, 1])
    """
    data = _observations(group, "Group", column_vector=True)
    blocks = []
    for column in data.T:
        present = ~np.isnan(column)
        levels = column[present]
        if np.any((levels < 1) | (levels != np.floor(levels))):
            raise ValueError("Numeric groups must contain positive integers or NaNs")
        block = np.zeros((len(data), int(levels.max(initial=0))))
        block[~present] = np.nan
        block[np.flatnonzero(present), levels.astype(np.intp) - 1] = 1
        blocks.append(block)
    return np.hstack(blocks)


def tabulate(x):
    """Return group levels, counts and percentages, excluding missing labels.

    All-positive integer samples include absent levels between 1 and max(X).

    Example: tabulate([1, 1, 3])
    """
    indices, _, levels = _labels(x)
    counts = np.bincount(indices[indices >= 0], minlength=len(levels))
    numeric = all(not isinstance(level, str) for level in levels)
    if numeric:
        levels = levels.astype(float)
        if len(levels) and np.all((levels > 0) & np.isfinite(levels) & (levels == np.floor(levels))):
            full_counts = np.zeros(int(levels[-1]), dtype=np.intp)
            full_counts[levels.astype(np.intp) - 1] = counts
            levels = np.arange(1, len(full_counts) + 1)
            counts = full_counts
    percentages = 100 * counts / max(1, counts.sum())
    return np.column_stack((levels, counts, percentages))


def grpstats(x, group, whichstats="mean"):
    """Summarize columns by numeric or text group with NaN omission.

    Supply mean, std, var, sem, min, max, range, numel or gname. A list of
    statistic names returns a tuple in that order, with one row per level.

    Example: means, sizes = grpstats([1, 4, 2], ['a', 'b', 'a'], ['mean', 'numel'])
    """
    from .statistics import std, var

    values = _observations(x, column_vector=True)
    codes, names, _ = _labels(group)
    if len(values) != len(codes):
        raise ValueError("Supply one group label per observation row")
    requested = [whichstats] if isinstance(whichstats, str) else list(whichstats)
    supported = {"mean", "std", "var", "sem", "min", "max", "range", "numel", "gname"}
    if not requested or any(not isinstance(name, str) or name not in supported for name in requested):
        raise ValueError("Unsupported group summary statistic")
    outputs = {name: np.empty((len(names), values.shape[1])) for name in set(requested) - {"gname"}}
    for row in range(len(names)):
        sample = values[codes == row]
        valid = ~np.isnan(sample)
        count = valid.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            for name, output in outputs.items():
                if name == "numel":
                    output[row] = count
                elif name == "mean":
                    output[row] = np.nansum(sample, axis=0) / count
                elif name in ("min", "max", "range"):
                    low = np.min(sample, axis=0, where=valid, initial=np.inf)
                    high = np.max(sample, axis=0, where=valid, initial=-np.inf)
                    chosen = {"min": low, "max": high, "range": high - low}
                    output[row] = np.where(count > 0, chosen[name], np.nan)
                elif name == "var":
                    output[row] = var(sample, 0, 1, "omitnan")
                else:
                    sd = std(sample, 0, 1, "omitnan")
                    output[row] = sd if name == "std" else sd / np.sqrt(count)
    outputs["gname"] = np.asarray(names, dtype=str)[:, None]
    result = tuple(outputs[name] for name in requested)
    return result[0] if len(result) == 1 else result


def confusionmat(group, grouphat, *, order=None, nargout=1):
    """Count true versus predicted classes, omitting missing observations.

    Supply class order explicitly or use sorted numeric labels and stable
    text labels. The optional second output returns that order as a column.

    Example: C, order = confusionmat([1, 1, 2], [2, 1, 2], nargout=2)
    """
    known, predicted = _label_vector(group), _label_vector(grouphat)
    if known.size != predicted.size:
        raise ValueError("Known and predicted groups must have equal lengths")
    labels = np.concatenate((known, predicted))
    ids, _, unique = _labels(labels)
    if order is None:
        boolean = labels.size and all(isinstance(item, (bool, np.bool_)) for item in labels)
        levels = np.array([False, True]) if boolean else unique
    else:
        levels = _label_vector(order)
        order_ids, _, _ = _labels(levels)
        if (order_ids < 0).any() or np.unique(order_ids).size != len(levels) or not set(unique) <= set(levels):
            raise ValueError("Order must include every observed class exactly once")
    lookup = {label: i for i, label in enumerate(levels)}
    observed = ids >= 0
    coded = np.full(len(ids), -1, dtype=np.intp)
    coded[observed] = np.asarray([lookup[label] for label in unique], dtype=np.intp)[ids[observed]]
    left, right = np.split(coded, 2)
    valid = (left >= 0) & (right >= 0)
    counts = np.zeros((len(levels), len(levels)), dtype=np.int64)
    np.add.at(counts, (left[valid], right[valid]), 1)
    return _outputs(nargout, counts, levels[:, None])


def perfcurve(labels, scores, posclass, *, weights=None, nargout=1):
    """Compute a binary ROC curve from scores for the selected positive label.

    Optional nonnegative observation weights are supported. The first point
    rejects every sample. Outputs are FPR, TPR, score thresholds and AUC.

    Example: fpr, tpr, thresholds, auc = perfcurve([0, 1, 1, 0], [0, 3, 2, 1], 1, nargout=4)
    """
    classes = _label_vector(labels)
    class_indices, _, _ = _labels(classes)
    points = _sample_vector(scores, "Scores").astype(float)
    positive = _label_vector(posclass)
    if len(positive) != 1 or len(points) != len(classes):
        raise ValueError("Supply one positive class and one score per observation")
    weight = np.ones(len(points)) if weights is None else _sample_vector(weights, "Weights").astype(float)
    if weight.shape != points.shape or not np.all(np.isfinite(weight) & (weight >= 0)):
        raise ValueError("Weights must supply a finite nonnegative value per score")
    valid = (class_indices >= 0) & ~np.isnan(points) & (weight > 0)
    points, weight, classes = points[valid], weight[valid], classes[valid]
    is_positive = classes == positive[0]
    if not is_positive.any() or not (~is_positive).any():
        raise ValueError("Both positive and negative observations are required")
    order = np.argsort(-points, kind="stable")
    points, weight, is_positive = points[order], weight[order], is_positive[order]
    weight /= weight.max()
    end = np.r_[points[1:] != points[:-1], True]
    positive_counts = np.cumsum(weight * is_positive)[end]
    negative_counts = np.cumsum(weight * ~is_positive)[end]
    fpr = np.r_[0, negative_counts / negative_counts[-1]]
    tpr = np.r_[0, positive_counts / positive_counts[-1]]
    thresholds = np.r_[points[0], points[end]]
    auc = np.trapezoid(tpr, fpr)
    return _outputs(nargout, fpr[:, None], tpr[:, None], thresholds[:, None], auc)
