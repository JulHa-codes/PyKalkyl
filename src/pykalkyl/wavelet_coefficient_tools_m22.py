"""Wavelet threshold selection, coefficient editing and entropy."""

import numpy as np

from .bit_conversions import _flag
from .catalog import _integer
from .noise import _real_scalar
from .signal import _is_vector, _vector
from .signal_prediction import _outputs
from .wavelet import _level, _oriented, _wavelet_data, _wavelet_parts, wavedec, wthresh
from .wavelet_image import _image_parts
from .wavelet_stationary import modwt


def _level_indices(levels, depth):
    return [_level(item, depth, 1) for item in _vector(levels, "Levels", allow_empty=True).ravel()]


def wnoisest(c, l=None, s=None):
    """Estimate Gaussian noise scale from median absolute coefficient deviations.

    Supply wavedec coefficients, bookkeeping and levels, or one coefficient
    vector per matrix row or sequence element.

    Example: wnoisest(*wavedec([1, 5, 2, 3, 0, 4, 1, 2], 2, 'haar'), [1, 2])
    """
    def estimate(values):
        values = _wavelet_data(values).ravel()
        center = np.median(values)
        return np.median(np.abs(values - center)) / .6745

    if l is not None:
        parts, lengths = _wavelet_parts(c, l)
        depth = len(lengths) - 2
        levels = range(1, depth + 1) if s is None else _level_indices(s, depth)
        return np.asarray([estimate(parts[depth - level + 1]) for level in levels])
    if s is not None:
        raise ValueError("Detail levels require decomposition bookkeeping")
    try:
        values = np.asarray(c)
    except ValueError:
        if isinstance(c, (tuple, list)):
            return tuple(estimate(part) for part in c)
        raise
    if _is_vector(values):
        if values.ndim == 2 and values.shape[0] > 1:
            return np.zeros(values.shape[0])
        return estimate(values)
    if values.ndim != 2:
        raise ValueError("Provide coefficient vectors or a coefficient matrix")
    return np.asarray([estimate(row) for row in values])


def wthcoef(option, c, l, n=None, p=None, sorh=None):
    """Edit selected levels in a 1-D wavedec coefficient vector.

    Use 'a' to zero the approximation, 'd' to zero details or the smallest
    given percentages, or 't' with thresholds and 's' or 'h'.

    Example: wthcoef('d', *wavedec([1, 2, 3, 5], 2, 'haar'), [1])
    """
    original = np.asarray(c)
    parts, lengths = _wavelet_parts(c, l)
    if option == "a" and n is None and p is None and sorh is None:
        parts[0] = np.zeros_like(parts[0])
    elif option in ("d", "t") and n is not None:
        depth = len(lengths) - 2
        levels = _level_indices(n, depth)
        indices = [depth - level + 1 for level in levels]
        if p is None and option == "d" and sorh is None:
            for index in indices:
                parts[index] = np.zeros_like(parts[index])
        else:
            amounts = _vector(p, "Thresholds or percentages", allow_empty=True).ravel()
            if len(amounts) != len(indices):
                raise ValueError("Supply one threshold or percentage per level")
            for index, amount in zip(indices, amounts, strict=True):
                values = parts[index]
                if option == "t":
                    parts[index] = wthresh(values, sorh, amount)
                else:
                    percent = _integer(amount, 0, "Percentage")
                    if percent > 100 or sorh is not None:
                        raise ValueError("Use percentages between zero and 100")
                    count = (len(values) * percent + 50) // 100
                    smallest = np.argsort(np.abs(values), kind="stable")[:count]
                    parts[index] = values.copy()
                    parts[index][smallest] = 0
    else:
        raise ValueError("Choose a for approximation, d for details, or t for thresholding")
    return _oriented(np.concatenate(parts), original)


def wthcoef2(option, C, S, N=None, T=None, SORH=None):
    """Zero or threshold selected approximation or detail bands of wavedec2.

    Choose 'a' for approximation, 'h', 'v' or 'd' for one detail orientation,
    or 't' to threshold all detail orientations at the specified levels.

    Example: wthcoef2('h', *wavedec2([[1, 2], [3, 6]], 1, 'haar'), [1])
    """
    original = np.asarray(C)
    approximation, details, _ = _image_parts(C, S)
    bands = [list(group) for group in details]
    if option == "a" and N is None and T is None and SORH is None:
        approximation = np.zeros_like(approximation)
    elif option in ("h", "v", "d", "t") and N is not None:
        levels = _level_indices(N, len(bands))
        if T is None:
            if option == "t" or SORH is not None:
                raise ValueError("Specify thresholds and hard or soft mode")
            thresholds = [None] * len(levels)
        else:
            thresholds = _vector(T, "Thresholds", allow_empty=True).ravel()
            if len(thresholds) != len(levels) or SORH not in ("s", "h"):
                raise ValueError("Specify one threshold per level and hard or soft mode")
        orientations = range(3) if option == "t" else ("hvd".index(option),)
        for level, threshold in zip(levels, thresholds, strict=True):
            group = bands[len(bands) - level]
            for axis in orientations:
                group[axis] = np.zeros_like(group[axis]) if threshold is None else wthresh(group[axis], SORH, threshold)
    else:
        raise ValueError("Choose a, h, v, d or t with decomposition and matching levels")
    rebuilt = [approximation, *(band for group in bands for band in group)]
    return _oriented(np.concatenate([value.ravel(order="F") for value in rebuilt]), original)


def thselect(X, TPTR):
    """Select a threshold for a vector under a unit-noise denoising model.

    Rules are rigrsure, sqtwolog, heursure and minimaxi.

    Example: thselect([.1, .5, -2.6, 1.4], 'rigrsure')
    """
    values = _wavelet_data(_vector(X, "Signal"))
    size = values.size
    universal = np.sqrt(2 * np.log(size))
    if TPTR == "sqtwolog":
        return float(universal)
    if TPTR == "minimaxi":
        return float(0 if size <= 32 else .3936 + .1829 * np.log2(size))
    squared = np.sort(np.abs(values).ravel()**2)
    if TPTR == "heursure":
        energy = (squared.sum() - size) / size
        if energy < (np.log2(size)**1.5) / np.sqrt(size):
            return float(universal)
    elif TPTR != "rigrsure":
        raise ValueError("Choose rigrsure, sqtwolog, heursure or minimaxi")
    positions = np.arange(1, size + 1)
    risk = (size - 2 * positions + np.cumsum(squared) + (size - positions) * squared) / size
    threshold = np.sqrt(squared[np.argmin(risk)])
    return float(min(universal, threshold) if TPTR == "heursure" else threshold)


def _entropy(probabilities, method, exponent, scaled):
    active = probabilities[probabilities > 0]
    count = probabilities.size
    if not len(active) or (scaled and count == 1):
        return 0.
    exact_shannon = method == "shannon" or exponent == 1
    if exact_shannon:
        raw = -float(active @ np.log(active))
        maximum = np.log(count)
    elif method == "renyi":
        from scipy.special import logsumexp
        raw = logsumexp(exponent * np.log(active)) / (1 - exponent)
        maximum = np.log(count)
    else:
        from scipy.special import logsumexp
        raw = -np.expm1(logsumexp(exponent * np.log(active))) / (exponent - 1)
        maximum = -np.expm1((1 - exponent) * np.log(count)) / (exponent - 1)
    return float(raw / maximum if scaled else raw)


def wentropy(X, *, Entropy="Shannon", Exponent=None, Transform=None, Level=None,
             Wavelet=None, Distribution="scale", Scaled=True, EnergyThreshold=1e-8, nargout=1):
    """Compute Shannon, Renyi, or Tsallis entropy of wavelet energies.

    A signal vector uses periodic MODWT by default or optional DWT. A
    matrix or ragged coefficient sequence supplies one scale per row.
    Use global distribution for a single entropy across scales.
    nargout=2 returns the underlying relative energy distribution.

    Example: wentropy([1, 3, 2, 4, 6, 0, 3, 1], Wavelet='haar', nargout=2)
    """
    count = _outputs(nargout, 2)
    method = Entropy.lower() if isinstance(Entropy, str) else None
    exponent = 2 if Exponent is None else _real_scalar(Exponent, "Entropy exponent")
    if (method not in ("shannon", "renyi", "tsallis")
            or method == "shannon" and Exponent is not None
            or method == "renyi" and exponent < 0 or method == "tsallis" and exponent < -.5):
        raise ValueError("Choose Shannon, nonnegative-order Renyi or Tsallis with exponent >= -.5")
    if Distribution not in ("scale", "global"):
        raise ValueError("Choose scale or global energy normalization")
    scaled = _flag(Scaled, "Scaled")
    cutoff = _real_scalar(EnergyThreshold, "Energy threshold")
    if cutoff < 0:
        raise ValueError("Energy threshold must be nonnegative")
    try:
        data = np.asarray(X)
    except ValueError:
        data = None
    if data is not None and _is_vector(data):
        signal = _wavelet_data(data).ravel()
        if signal.size < 4 or np.iscomplexobj(signal):
            raise ValueError("Supply at least four real signal samples")
        level = signal.size.bit_length() - 2 if Level is None else _integer(Level, 1, "Level")
        wavelet = "sym4" if Wavelet is None else Wavelet
        if Transform in (None, "modwt"):
            rows = modwt(signal, wavelet, lev=level)
        elif Transform == "dwt":
            c, lengths = wavedec(signal, level, wavelet, mode="per")
            parts, _ = _wavelet_parts(c, lengths)
            rows = (*reversed(parts[1:]), parts[0])
        else:
            raise ValueError("Choose periodic modwt or dwt")
    elif (data is not None and data.ndim == 2) or (data is None and isinstance(X, (list, tuple))):
        if any(value is not None for value in (Transform, Level, Wavelet)):
            raise ValueError("Transform settings apply only to time-domain input")
        rows = X
    else:
        raise ValueError("Supply a signal vector, scale matrix or sequence of coefficient vectors")
    values = [_wavelet_data(_vector(row, "Scale coefficients")).ravel() for row in rows]
    if not values or any(np.iscomplexobj(row) for row in values):
        raise ValueError("Supply real coefficients for at least one scale")
    energies = [np.asarray(row, dtype=float)**2 for row in values]
    totals = np.array([row.sum() for row in energies])
    totals[totals < cutoff] = 0
    if Distribution == "global":
        probabilities = totals / totals.sum() if totals.sum() else totals
        result = _entropy(probabilities, method, exponent, scaled)
        relative = probabilities[:, None]
    else:
        probabilities = [row / total if total else np.zeros_like(row) for row, total in zip(energies, totals, strict=True)]
        result = np.array([_entropy(row, method, exponent, scaled) for row in probabilities])[:, None]
        relative = np.stack(probabilities) if len({row.size for row in probabilities}) == 1 else tuple(probabilities)
    return result if count == 1 else (result, relative)
