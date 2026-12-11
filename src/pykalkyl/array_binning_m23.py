"""Dense grouped accumulation and one- and two-dimensional histogram bins."""

import numpy as np

from .array_tools import _entries, _index_shape, _indices
from .catalog import _integer
from .statistical_learning import _outputs


def _numeric(values, label, *, real=False):
    value = np.asarray(values)
    if value.dtype.kind not in ("buif" if real else "buifc"):
        raise ValueError(f"{label} must be a dense {'real ' if real else ''}numeric array")
    return value


def _empty(value):
    return value is None or (isinstance(value, (tuple, list, np.ndarray)) and np.size(value) == 0)


def accumarray(ind, data, sz=None, fun=None, fillval=None):
    """Apply a group reduction at 1-based subscripts and fill absent groups.

    Indices are a vector or a matrix of subscript rows. The numeric data may
    be a scalar or vector. Supply a Python callable returning a numeric scalar
    or one of 'sum', 'mean', 'min', 'max', 'prod' and 'count'.

    Example: accumarray([[1, 1], [2, 2], [1, 1]], [3, 4, 5], [2, 2])
    """
    values = _numeric(data, "Data")
    values = values.ravel() if values.shape == (0, 0) else _entries(values, "Data")
    indices = _numeric(ind, "Indices", real=True)
    if indices.dtype.kind == "b":
        raise ValueError("Indices must be positive integers")
    dimensions = None if _empty(sz) else _index_shape(sz)
    if indices.shape == (0, 0):
        indices = indices.reshape(0, 1)
    if indices.ndim < 2 or (indices.ndim == 2 and indices.shape[0] == 1 and
                            (values.size != 1 or dimensions is None)):
        indices = indices.reshape(-1, 1)
    if indices.ndim != 2 or not indices.shape[1]:
        raise ValueError("Indices must be a vector or a matrix of subscript rows")
    vector = indices.shape[1] == 1
    if vector:
        indices = np.column_stack((indices, np.ones(len(indices), dtype=np.intp)))
    if values.size == 1:
        values = np.broadcast_to(values, (len(indices),))
    elif len(indices) != values.size:
        raise ValueError("Supply one data value per subscript row or a scalar")

    if dimensions is None:
        subscripts = _indices(indices, np.iinfo(np.intp).max)
        implied = np.max(subscripts, axis=0, initial=-1) + 1
        if vector:
            implied[1] = 1
        dimensions = _index_shape(tuple(implied))
    else:
        if len(dimensions) != indices.shape[1]:
            raise ValueError("Supply an output size for each dimension")
        subscripts = np.column_stack([_indices(index, size) for index, size in zip(indices.T, dimensions)])

    fill = _numeric(0 if _empty(fillval) else fillval, "Fill value")
    if fill.size != 1:
        raise ValueError("Fill value must be scalar")
    linear = np.ravel_multi_index(subscripts.T, dimensions, order="F")
    occupied, inverse = np.unique(linear, return_inverse=True)
    if _empty(fun) or (isinstance(fun, str) and fun == "sum"):
        dtype = np.float64 if values.dtype.kind in "bui" else values.dtype
        reduced = np.zeros(occupied.size, dtype=dtype)
        np.add.at(reduced, inverse, values)
    else:
        reducers = {"mean": np.mean, "min": np.min, "max": np.max,
                    "prod": np.prod, "count": np.size}
        reducer = reducers.get(fun) if isinstance(fun, str) else fun
        if not callable(reducer):
            raise ValueError("Provide a group reduction name or callable")
        order = np.argsort(inverse, kind="stable")
        groups = np.split(values[order], np.flatnonzero(np.diff(inverse[order])) + 1)
        outputs = [_numeric(reducer(group[:, None]), "Group result") for group in groups if group.size]
        if any(value.size != 1 for value in outputs):
            raise ValueError("The group reduction must return a scalar")
        reduced = np.asarray([value.reshape(())[()] for value in outputs])

    output = np.full(dimensions, fill.item(), dtype=np.result_type(reduced, fill.item()), order="F")
    output.ravel(order="F")[occupied] = reduced
    return output


def _bin_edges(x, bins, *, method="auto"):
    if bins is None or np.ndim(bins) == 0:
        finite = x[np.isfinite(x)]
        count = method if bins is None else _integer(bins, 1, "Bin count")
        return np.histogram_bin_edges(finite.astype(np.result_type(finite, float)), bins=count)
    edges = _numeric(bins, "Bin edges", real=True)
    values = _entries(edges, "Bin edges")
    if values.size < 2 or np.any(np.isnan(values)) or np.any(values[1:] < values[:-1]):
        raise ValueError("Bin edges must be nondecreasing with at least two entries")
    return edges


def _bin_indices(x, edges, included="left"):
    edges = edges.ravel()
    if included == "left":
        index = np.searchsorted(edges, x, side="right")
        index = np.where(x == edges[-1], len(edges) - 1, index)
    elif included == "right":
        index = np.searchsorted(edges, x, side="left")
        index = np.where(x == edges[0], 1, index)
    else:
        raise ValueError("Included edge must be 'left' or 'right'")
    return np.where((x >= edges[0]) & (x <= edges[-1]), index, 0)


def discretize(x, edges, values=None, *, included_edge="left", nargout=1):
    """Map real data to 1-based bin indices or numeric labels.

    Supply explicit edges or a positive bin count using equal-width NumPy
    edges. The last bin includes its right edge by default. With
    included_edge='right', the first bin also includes its left edge.
    Values outside the bins produce NaN, or zero for integer labels.
    Request nargout=2 for the edges.

    Example: discretize([0, 1, 2, 3, 5], [0, 2, 4], nargout=2)
    """
    x = _numeric(x, "Data", real=True)
    edges = _bin_edges(x, edges)
    index = _bin_indices(x, edges, included_edge)
    if values is None:
        output = np.where(index, index, np.nan)
    else:
        labels = _entries(_numeric(values, "Bin labels"), "Bin labels")
        if labels.size != edges.size - 1:
            raise ValueError("Supply one numeric label per bin")
        fill = 0 if labels.dtype.kind in "bui" else np.nan
        labels = np.r_[np.asarray(fill, dtype=labels.dtype), labels]
        output = labels[index]
    return _outputs(nargout, np.asarray(output)[()], edges)


def _normalized(counts, mode, sample_count, widths):
    if mode not in ("count", "countdensity", "cumcount", "probability", "percentage", "pdf", "cdf"):
        raise ValueError("Unknown histogram normalization")
    if mode in ("cdf", "cumcount"):
        for axis in range(counts.ndim):
            counts = np.cumsum(counts, axis=axis)
    if mode in ("count", "cumcount"):
        return counts
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode in ("probability", "percentage", "pdf", "cdf"):
            counts = counts / sample_count
        if mode in ("pdf", "countdensity"):
            counts = counts / widths
    return counts * 100 if mode == "percentage" else counts


def histcounts(x, bins=None, *, normalization="count", nargout=1):
    """Count real data in bins given by explicit edges or by an integer count.

    Omit bins to use NumPy's automatic edges. Normalization accepts count,
    probability, percentage, countdensity, cumcount, pdf and cdf. Request
    nargout=2 for edges or 3 to also obtain 1-based bin indices (zero if absent).

    Example: histcounts([0, 0.5, 1, 2, 2.5], [0, 1, 2], nargout=3)
    """
    x = _numeric(x, "Data", real=True)
    edges = _bin_edges(x, bins).ravel()
    index = _bin_indices(x, edges)
    counts = np.bincount(index.ravel(), minlength=len(edges))[1:]
    widths = None
    if normalization in ("pdf", "countdensity"):
        with np.errstate(invalid="ignore"):
            widths = np.diff(edges.astype(np.result_type(edges, float)))
    return _outputs(nargout, _normalized(counts, normalization, x.size, widths), edges, index[()])


def histcounts2(x, y, bins=None, yedges=None, *, normalization="count", nargout=1):
    """Count coordinate pairs by x-bin rows and y-bin columns.

    Supply an integer bin count, a pair of bin counts, or two explicit edge
    vectors. The default uses NumPy's automatic edges for each axis. Use
    nargout=3 for counts and both edge arrays or 5 to include both bin indices.

    Example: histcounts2([0.5, 1, 2], [0.5, 0, 2], [0, 1, 2], [0, 1, 2], nargout=5)
    """
    x = _numeric(x, "X data", real=True)
    y = _numeric(y, "Y data", real=True)
    if x.shape != y.shape:
        raise ValueError("X and Y must have the same shape")
    if yedges is not None:
        if np.ndim(bins) == 0 or np.ndim(yedges) == 0:
            raise ValueError("Supply two edge vectors")
        xedges = _bin_edges(x, bins).ravel()
        yedges = _bin_edges(y, yedges).ravel()
    else:
        if bins is None or np.ndim(bins) == 0:
            xcount = ycount = bins
        else:
            pair = _entries(bins, "Bin counts")
            if pair.size != 2:
                raise ValueError("Supply one count, two counts or two edge vectors")
            xcount, ycount = pair
        xedges, yedges = _bin_edges(x, xcount), _bin_edges(y, ycount)

    index_x, index_y = _bin_indices(x, xedges), _bin_indices(y, yedges)
    assigned = (index_x > 0) & (index_y > 0)
    nx, ny = len(xedges) - 1, len(yedges) - 1
    linear = (index_x[assigned] - 1) * ny + index_y[assigned] - 1
    counts = np.bincount(linear, minlength=nx * ny).reshape(nx, ny)
    area = None
    if normalization in ("pdf", "countdensity"):
        with np.errstate(invalid="ignore"):
            area = np.outer(np.diff(xedges.astype(float)), np.diff(yedges.astype(float)))
    counts = _normalized(counts, normalization, x.size, area)
    return _outputs(nargout, counts, xedges, yedges, index_x[()], index_y[()])
