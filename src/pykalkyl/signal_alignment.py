"""Signal alignment, periodic sequences and region-of-interest limits."""

import numpy as np

from .bit_conversions import _flag
from .catalog import _integer
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_column, _is_single, _is_vector, _numeric, _vector
from .signal_analysis import findpeaks
from .signal_operations import finddelay
from .signal_prediction import _outputs


def _finite_vector(values, label):
    vector = _vector(values, label)
    if not np.isfinite(vector).all():
        raise ValueError(f"{label} must contain finite values")
    return vector


def _orient(values, original):
    if original.ndim == 2:
        return values.reshape(-1, 1) if _is_column(original) else values.reshape(1, -1)
    return values


def alignsignals(x, y, *, Method="xcorr", MaxLag=None, PeakNum=1,
                 MinPeakProminence=0, MinPeakHeight=None, Truncate=False, nargout=1):
    """Align vectors by prepending zeros to the earlier signal.

    Use cross-correlation, the highest peak or a numbered peak. Truncate
    keeps original lengths. nargout=3 also returns the signed delay.

    Example: xa, ya, delay = alignsignals([1, 2, 3], [0, 0, 1, 2, 3], nargout=3)
    """
    count = _outputs(nargout, 3)
    first, second = _finite_vector(x, "First signal"), _finite_vector(y, "Second signal")
    truncate = _flag(Truncate, "Truncate")
    if Method == "xcorr":
        delay = finddelay(first, second, MaxLag)
    elif Method in ("maxpeak", "npeak"):
        peak = _integer(PeakNum, 1, "Peak number") if Method == "npeak" else 1

        def peak_index(values):
            _, locations = findpeaks(values, MinPeakHeight=MinPeakHeight,
                                     MinPeakProminence=MinPeakProminence,
                                     SortStr="descend" if Method == "maxpeak" else "none",
                                     NPeaks=peak, return_locs=True)
            if locations.size < peak:
                raise ValueError("The requested peak does not occur in both signals")
            return int(locations.ravel()[peak - 1])

        delay = peak_index(second) - peak_index(first)
    else:
        raise ValueError("Choose xcorr, maxpeak or npeak as the alignment method")

    def delayed(values, amount):
        output = np.pad(values.ravel(), (amount, 0))[:values.size if truncate else None]
        return _orient(output, values)

    result = delayed(first, max(delay, 0)), delayed(second, max(-delay, 0)), delay
    return result[0] if count == 1 else result[:count]


def dtw(x, y, maxsamp=None, metric="euclidean", *, nargout=1):
    """Compute a dynamic time-warping distance between vectors or matrix columns.

    Select euclidean, absolute, squared, or symmkl distances. maxsamp bounds
    the path around the endpoint-to-endpoint line. nargout=3 provides the
    two 1-based index vectors.

    Example: distance, ix, iy = dtw([1, 2, 3], [1, 1, 2, 3], nargout=3)
    """
    def frames(data):
        values = _numeric(data, "Signal")
        if values.ndim > 2 or not values.size or not np.isfinite(values).all():
            raise ValueError("Supply a finite vector or a features-by-samples matrix")
        return values.reshape(1, -1) if _is_vector(values) else values

    count = _outputs(nargout, 3)
    if isinstance(maxsamp, str):
        maxsamp, metric = None, maxsamp
    radius = None if maxsamp is None or (np.ndim(maxsamp) == 0 and maxsamp == np.inf) else _integer(maxsamp, 0, "Path limit")
    first, second = frames(x), frames(y)
    if first.shape[0] != second.shape[0]:
        raise ValueError("The signals must have the same number of features")
    dtype = _arithmetic_dtype(False, first, second)
    first, second = first.astype(dtype), second.astype(dtype)
    if metric == "symmkl":
        if dtype == np.complex128 or np.any(first <= 0) or np.any(second <= 0):
            raise ValueError("Symmetric KL distance requires positive real signals")
        log_first, log_second = np.log(first), np.log(second)
    elif metric not in ("euclidean", "absolute", "squared"):
        raise ValueError("Choose euclidean, absolute, squared or symmkl")
    rows, columns = first.shape[1], second.shape[1]
    previous = np.full(columns + 1, np.inf)
    previous[0] = 0
    pointers = [] if count > 1 else None
    for i in range(rows):
        center = i * (columns - 1) / max(1, rows - 1)
        if radius is None or rows == 1:
            start, stop = 0, columns
        else:
            start, stop = max(0, int(np.ceil(center - radius))), min(columns, int(np.floor(center + radius)) + 1)
        current = np.full(columns + 1, np.inf)
        diff = first[:, i, None] - second[:, start:stop]
        if metric == "symmkl":
            distances = (diff * (log_first[:, i, None] - log_second[:, start:stop])).sum(axis=0)
        elif metric == "absolute":
            distances = np.abs(diff).sum(axis=0)
        else:
            distances = (np.abs(diff)**2).sum(axis=0)
            if metric == "euclidean":
                distances = np.sqrt(distances)
        moves = np.empty(stop - start, dtype=np.uint8) if pointers is not None else None
        for j, distance in enumerate(distances, start=start):
            diagonal, up, left = previous[j], previous[j + 1], current[j]
            if diagonal <= up and diagonal <= left:
                best, move = diagonal, 0
            elif up <= left:
                best, move = up, 1
            else:
                best, move = left, 2
            current[j + 1] = distance + best
            if moves is not None:
                moves[j - start] = move
        previous = current
        if pointers is not None:
            pointers.append((start, moves))
    distance = float(previous[-1])
    if count == 1:
        return distance
    ix, iy = [], []
    if np.isfinite(distance):
        i, j = rows - 1, columns - 1
        while i >= 0 and j >= 0:
            ix.append(i + 1)
            iy.append(j + 1)
            start, moves = pointers[i]
            move = moves[j - start]
            i -= move != 2
            j -= move != 1
    return (distance, np.asarray(ix[::-1], dtype=np.intp), np.asarray(iy[::-1], dtype=np.intp))[:count]


def shiftdata(x, dim=None, *, nargout=1):
    """Move a 1-based dimension to the front, or strip leading singleton axes.

    nargout=3 returns permutation and shift metadata for unshiftdata.
    With an explicit dimension, native vectors are interpreted as rows.

    Example: shifted, perm, shifts = shiftdata([[1, 2, 3]], 2, nargout=3)
    """
    count = _outputs(nargout, 3)
    values = np.asarray(x)
    if dim is None or np.size(dim) == 0:
        shift = next((i for i, size in enumerate(values.shape) if size != 1), 0)
        result = values.reshape(values.shape[shift:])
        if shift and result.ndim == 2 and result.shape[1] == 1:
            # Keep a native column axis distinguishable from a synthesized one.
            return shiftdata(values, shift + 1, nargout=count)
        if values.ndim >= 2 and result.ndim == 1:
            result = result[:, None]
        outputs = result, np.empty(0, dtype=np.intp), shift
    else:
        axis = _integer(dim, 1, "Dimension") - 1
        values = np.atleast_2d(values)
        if axis >= values.ndim:
            values = values.reshape(values.shape + (1,) * (axis - values.ndim + 1))
        permutation = [axis] + [i for i in range(values.ndim) if i != axis]
        outputs = values.transpose(permutation), np.asarray(permutation) + 1, np.empty(0, dtype=np.intp)
    return outputs[0] if count == 1 else outputs[:count]


def unshiftdata(x, perm, nshifts):
    """Restore dimensions using the permutation and shift count from shiftdata.

    Example: unshiftdata([[1], [2], [3]], [2, 1], [])
    """
    values = np.asarray(x)
    raw = np.asarray(perm).ravel()
    if raw.size:
        inverse = [_integer(i, 1, "Permutation axis") - 1 for i in raw]
        if sorted(inverse) != list(range(values.ndim)):
            raise ValueError("Permutation must contain each axis exactly once")
        return np.transpose(values, np.argsort(inverse))
    count = _integer(nshifts, 0, "Shift count")
    if count and values.ndim == 2 and values.shape[-1] == 1:
        values = values[:, 0]
    return values.reshape((1,) * count + values.shape)


def seqperiod(x, tol=1e-10, *, nargout=1):
    """Find the shortest repeating prefix along the first non-singleton dimension.

    Incomplete trailing repeats are allowed. nargout=2 also returns the
    number of repetitions as length divided by period.

    Example: seqperiod([1, 2, 3, 1, 2, 3, 1, 2], nargout=2)
    """
    count = _outputs(nargout, 2)
    tolerance = _real_scalar(tol, "Tolerance")
    values = _numeric(x, "Sequence")
    if tolerance < 0 or not values.size or not np.isfinite(values).all():
        raise ValueError("Supply a finite nonempty sequence and nonnegative tolerance")
    dtype = _arithmetic_dtype(_is_single(values), values)
    axis = next((i for i, size in enumerate(values.shape) if size > 1), 0)
    values = np.moveaxis(np.atleast_1d(values).astype(dtype), axis, 0)
    length = len(values)
    periods = np.empty(values.shape[1:], dtype=np.intp)
    for index in np.ndindex(periods.shape):
        series = values[(slice(None), *index)]
        candidates = np.flatnonzero(np.abs(series[1:] - series[0]) <= tolerance) + 1
        candidates = candidates[np.abs(series[-1] - series[(length - 1) % candidates]) <= tolerance]
        position = np.arange(length)
        periods[index] = next((p for p in candidates
                               if np.all(np.abs(series[p:] - series[position[p:] % p]) <= tolerance)), length)
    repetitions = length / periods
    if periods.size == 1:
        periods, repetitions = periods.item(), repetitions.item()
    elif values.ndim > 2:
        periods, repetitions = periods[None, ...], repetitions[None, ...]
    return periods if count == 1 else (periods, repetitions)


def binmask2sigroi(mask):
    """Convert mask runs to inclusive, 1-based start/stop pairs.

    Example: binmask2sigroi([0, 1, 1, 0, 1])
    """
    values = _vector(mask, "Binary mask", allow_empty=True).ravel()
    if not np.isin(values, (0, 1)).all():
        raise ValueError("Supply a binary mask")
    changes = np.diff(np.r_[0, values.astype(np.int8), 0])
    return np.column_stack((np.flatnonzero(changes == 1) + 1, np.flatnonzero(changes == -1)))


def sigroi2binmask(roilims, length=None):
    """Convert inclusive 1-based start/stop pairs to a column-shaped logical mask.

    Supply length to pad or truncate the mask. Overlapping regions are merged.

    Example: sigroi2binmask([[2, 3], [5, 5]], 7)
    """
    limits = np.asarray(roilims)
    if not limits.size and limits.ndim <= 2:
        limits = limits.reshape(0, 2)
    elif limits.ndim == 1:
        limits = limits[None, :]
    if (limits.ndim != 2 or limits.shape[1] != 2 or limits.dtype.kind not in "uif"
            or not np.all(np.isfinite(limits) & (limits >= 1) & (limits == np.floor(limits))
                          & (limits < float(np.iinfo(np.intp).max)))
            or np.any(limits[:, 0] > limits[:, 1])):
        raise ValueError("Supply inclusive 1-based start and stop indices")
    required = int(limits.max(initial=0))
    size = required if length is None else _integer(length, 0, "Mask length")
    starts, ends = limits.astype(np.intp).T
    retained = starts <= size
    changes = np.zeros(size + 1, dtype=np.intp)
    np.add.at(changes, starts[retained] - 1, 1)
    np.add.at(changes, np.minimum(ends[retained], size), -1)
    return (np.cumsum(changes[:-1]) > 0)[:, None]
