"""Wavelet scaling filters, bank diagnostics and signal extensions."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _is_vector, _numeric, _vector
from .signal_prediction import _outputs
from .wavelet import _PAD_MODES, _oriented, _wavelet_data, qmf, wfilters


def _sampling_parameters(X, parity, direction, default):
    data = _numeric(X, "Data")
    if isinstance(parity, str):
        parity, direction = default, parity
    odd = _integer(parity, 0, "Parity") % 2
    if data.ndim > 2 or not isinstance(direction, (type(None), str)):
        raise ValueError("Supply a vector or matrix and sampling direction")
    if direction is None and _is_vector(data):
        nonzero_axis = 1 if data.ndim == 2 and data.shape[0] == 1 else 0
        return np.atleast_1d(data), (nonzero_axis,), odd
    if direction not in (None, "c", "r", "m"):
        raise ValueError("Use c for columns, r for rows or m for both")
    return np.atleast_2d(data), {"c": (1,), "r": (0,), "m": (0, 1)}[direction or "c"], odd


def dyaddown(X, EVENODD=0, type=None):
    """Downsample even or odd 1-based vector positions or selected matrix axes.

    Set type to r for rows, c for columns or m for both.

    Example: dyaddown([[1, 2, 3], [4, 5, 6]], 1, 'c')
    """
    values, axes, odd = _sampling_parameters(X, EVENODD, type, 0)
    slices = tuple(slice(1 - odd, None, 2) if axis in axes else slice(None) for axis in range(values.ndim))
    return values[slices].copy()


def dyadup(X, EVENODD=1, type=None):
    """Insert zeros on alternate 1-based positions along vector or matrix axes.

    The default adds endpoint zeros, so default dyaddown recovers the input.

    Example: dyadup([1, 2, 3])
    """
    values, axes, odd = _sampling_parameters(X, EVENODD, type, 1)
    shape = tuple(max(0, 2 * size + 2 * odd - 1) if axis in axes and size else size
                  for axis, size in enumerate(values.shape))
    slices = tuple(slice(odd, None, 2) if axis in axes else slice(None) for axis in range(values.ndim))
    result = np.zeros(shape, dtype=values.dtype)
    result[slices] = values
    return result


def _pad_width(length, location):
    modes = {"l": (length, 0), "u": (length, 0), "r": (0, length), "d": (0, length),
             "b": (length, length), "n": (0, 0)}
    if location not in modes:
        raise ValueError("Choose l, u, r, d, b or n for the extension location")
    return modes[location]


def _extend_axis(values, axis, width, mode):
    if width == (0, 0) and mode != "per":
        return values
    borders = [(0, 0)] * values.ndim
    borders[axis] = width
    if mode in _PAD_MODES:
        if mode == "per" and values.shape[axis] % 2:
            repeat = [(0, 0)] * values.ndim
            repeat[axis] = (0, 1)
            values = np.pad(values, repeat, mode="edge")
        return np.pad(values, borders, mode=_PAD_MODES[mode])
    moved = np.moveaxis(values, axis, 0)
    size = len(moved)
    left, right = width
    if mode in ("spd", "sp1"):
        moved = moved.astype(float)
        lower = moved[1] - moved[0] if size > 1 else 0
        upper = moved[-1] - moved[-2] if size > 1 else 0
        tail = (1,) * (moved.ndim - 1)
        before = moved[0] - np.arange(left, 0, -1).reshape((-1, *tail)) * lower
        after = moved[-1] + np.arange(1, right + 1).reshape((-1, *tail)) * upper
        extended = np.concatenate((before, moved, after), axis=0)
    else:
        # Reflection changes sign on each successive reflected interval.
        whole = mode == "asymw"
        extended = np.pad(moved, [width, *([(0, 0)] * (moved.ndim - 1))],
                          mode="reflect" if whole else "symmetric")
        span = max(1, size - whole)
        flips_start = (np.arange(left, 0, -1) - 1) // span
        flips_end = np.arange(right) // span
        signs = np.r_[2 * (flips_start % 2) - 1, np.ones(size), 2 * (flips_end % 2) - 1]
        if extended.dtype.kind in "ub":
            extended = extended.astype(float)
        extended = extended * signs.astype(extended.dtype).reshape((-1,) + (1,) * (extended.ndim - 1))
    return np.moveaxis(extended, 0, axis)


def wextend(type, mode, x, length, loc=None):
    """Extend a vector, a 2-D image, or selected rows/columns.

    Supports zero, periodic, symmetric, antisymmetric and smooth padding.
    Set loc to one location per processed axis, such as 'ub' in 2-D.

    Example: wextend('1D', 'sym', [1, 2, 3], 2, 'l')
    """
    data = _numeric(x, "Input")
    kind = str(type).lower()
    selected = mode.lower() if isinstance(mode, str) else ""
    if selected not in {*_PAD_MODES, "asym", "asymh", "asymw", "spd", "sp1"}:
        raise ValueError("Unknown wavelet extension mode")
    if np.iscomplexobj(data) or not data.size or not np.isfinite(data).all():
        raise ValueError("Supply finite nonempty real data")
    dims = _vector(length, "Extension length").ravel()
    lengths = [_integer(item, 0, "Extension length") for item in dims]
    if kind in ("1", "1d") and _is_vector(data) and len(lengths) == 1:
        if loc is not None and not isinstance(loc, str):
            raise ValueError("Specify a text extension location")
        side = "b" if loc is None else loc.lower()
        if side == "n":
            return data.copy()
        result = _extend_axis(data.ravel(), 0, _pad_width(lengths[0], side), selected)
        return _oriented(result, data)
    data = np.atleast_2d(data)
    if data.ndim != 2:
        raise ValueError("Supply a vector or matrix")
    if kind in ("2", "2d") and len(lengths) in (1, 2):
        axes = (0, 1)
        lengths = lengths * 2 if len(lengths) == 1 else lengths
    elif kind in ("ar", "addrow", "ac", "addcol") and len(lengths) == 1:
        axes = (0,) if kind in ("ar", "addrow") else (1,)
    else:
        raise ValueError("Use 1D, 2D, addrow or addcol with matching extension lengths")
    locations = "b" * len(axes) if loc is None else loc
    if not isinstance(locations, str) or len(locations) != len(axes):
        raise ValueError("Supply one location per extended dimension")
    for axis, amount, side in zip(axes, lengths, locations.lower(), strict=True):
        if side != "n":
            data = _extend_axis(data, axis, _pad_width(amount, side), selected)
    return data


def orthfilt(W):
    """Build an orthogonal wavelet bank from a scaling coefficient vector.

    Returns decomposition low/high and reconstruction low/high filters.

    Example: orthfilt([.5, .5])
    """
    scale = _wavelet_data(_vector(W, "Scaling filter")).ravel()
    norm = np.linalg.norm(scale)
    if len(scale) % 2 or norm == 0:
        raise ValueError("Supply a nonzero even-length scaling filter")
    lor = scale / norm
    lod = lor[::-1].conj().copy()
    hid = qmf(lod, 1).conj()
    return lod, hid, lor, hid[::-1].conj().copy()


def dbaux(N, SUMW=1):
    """Compute normalized Daubechies scaling taps for orders 1 through 12.

    SUMW requests a different sum of scaling taps.

    Example: dbaux(3)
    """
    order = _integer(N, 1, "Wavelet order")
    total = _real_scalar(SUMW, "Filter sum")
    return wfilters(f"db{order}", "l")[1] * (total / np.sqrt(2))


def dbwavf(wname):
    """Return the sum-one scaling filter for db1 through db12 or Haar.

    Example: dbwavf('db3')
    """
    if not isinstance(wname, str) or not wname.lower().startswith("db") and wname.lower() != "haar":
        raise ValueError("Choose a Daubechies wavelet (db1-db12 or haar)")
    return wfilters(wname, "l")[1] / np.sqrt(2)


def symwavf(wname):
    """Return a sum-one scaling filter for a supported Symlet.

    Example: symwavf('sym4')
    """
    if not isinstance(wname, str) or not wname.lower().startswith("sym"):
        raise ValueError("Choose a supported Symlet (sym1-sym4)")
    return wfilters(wname, "l")[1] / np.sqrt(2)


def coifwavf(wname):
    """Return the sum-one scaling filter for Coiflet 1.

    Example: coifwavf('coif1')
    """
    if not isinstance(wname, str) or wname.lower() != "coif1":
        raise ValueError("Choose the supported wavelet coif1")
    return wfilters(wname, "l")[1] / np.sqrt(2)


def _dual_high(lor, lod):
    return lor * (-1.)**(np.arange(lor.size) + 1), lod * (-1.)**np.arange(lod.size)


def biorfilt(DF, RF):
    """Build four even-length biorthogonal filters from two real scaling filters.

    Scale the analysis and synthesis lowpass sums to sqrt(2) and center-pad
    the shorter filter. Returns low/high analysis and low/high synthesis taps.

    Example: biorfilt([-.125, .25, .75, .25, -.125], [.25, .5, .25])
    """
    analysis, synthesis = [_wavelet_data(_vector(item, "Scaling filter")).ravel() for item in (DF, RF)]
    if any(np.iscomplexobj(item) or item.sum() == 0 for item in (analysis, synthesis)):
        raise ValueError("Supply real scaling filters with nonzero sums")
    length = max(len(analysis), len(synthesis))
    base_length = length + length % 2
    analysis_padding = base_length - len(analysis)
    synthesis_padding = base_length - len(synthesis)
    lo_d = np.pad(analysis[::-1] * (np.sqrt(2) / analysis.sum()),
                  ((analysis_padding + 1) // 2, analysis_padding // 2))
    lo_r = np.pad(synthesis * (np.sqrt(2) / synthesis.sum()),
                  (synthesis_padding // 2, (synthesis_padding + 1) // 2))
    hi_d, hi_r = _dual_high(lo_r, lo_d)
    return lo_d, hi_d, lo_r, hi_r


def _max_error(values):
    return float(np.max(np.abs(values), initial=0))


def _even_correlation(first, second, target):
    values = np.correlate(first, second, mode="full")
    lags = np.arange(-len(second) + 1, len(first))
    values[lags == 0] -= target
    return _max_error(values[lags % 2 == 0])


def _check_result(errors, output_count):
    diagnostics = {name: {"passed": err <= threshold, "maximumError": err, "tolerance": threshold}
                   for name, err, threshold in errors}
    passed = all(item["passed"] for item in diagnostics.values())
    return passed if output_count == 1 else (passed, diagnostics)


def isorthwfb(Lo, Hi=None, *, Tolerance=1e-7, nargout=1):
    """Test even shifts, sums and norms of a two-channel orthogonal bank.

    The lowpass filter is normalized to a sum of sqrt(2). When omitted,
    Hi is its quadrature mirror. nargout=2 returns individual checks.

    Example: isorthwfb([.5, .5], nargout=2)
    """
    count = _outputs(nargout, 2)
    tol = _real_scalar(Tolerance, "Tolerance")
    if tol < 0:
        raise ValueError("Tolerance must be nonnegative")
    low = _wavelet_data(_vector(Lo, "Lowpass taps")).ravel()
    total = low.sum()
    if total != 0:
        low = low * (np.sqrt(2) / total)
    high = qmf(low).conj() if Hi is None else _wavelet_data(_vector(Hi, "Highpass taps")).ravel()
    error = [
        ("equalLengths", abs(len(low) - len(high)), 0),
        ("evenLengths", max(len(low) % 2, len(high) % 2), 0),
        ("norms", _max_error([np.linalg.norm(low) - 1, np.linalg.norm(high) - 1]), tol),
        ("sums", _max_error([low.sum() - np.sqrt(2), high.sum()]), tol),
        ("evenOddSum", _max_error(low[::2].sum() - low[1::2].sum()), tol),
        ("evenAutocorrelation", max(_even_correlation(low, low, 1), _even_correlation(high, high, 1)), tol),
        ("evenCrossCorrelation", _even_correlation(low, high, 0), tol),
    ]
    return _check_result(error, count)


def isbiorthwfb(LoR, LoD, HiR=None, HiD=None, *, Tolerance=1e-7, nargout=1):
    """Test perfect reconstruction for a real biorthogonal filter bank.

    Supply both lowpass filters and optionally both highpass filters.
    nargout=2 returns individual sum, length, alias and response checks.

    Example: isbiorthwfb([sqrt(.5), sqrt(.5)], [sqrt(.5), sqrt(.5)], nargout=2)
    """
    count = _outputs(nargout, 2)
    tol = _real_scalar(Tolerance, "Tolerance")
    if tol < 0 or (HiR is None) != (HiD is None):
        raise ValueError("Supply a nonnegative tolerance and zero or two highpass filters")
    lo_r, lo_d = [_wavelet_data(_vector(value, "Lowpass taps")).ravel() for value in (LoR, LoD)]
    if HiR is None:
        hi_d, hi_r = _dual_high(lo_r, lo_d)
    else:
        hi_r, hi_d = [_wavelet_data(_vector(value, "Highpass taps")).ravel() for value in (HiR, HiD)]
    if any(np.iscomplexobj(value) for value in (lo_r, lo_d, hi_r, hi_d)):
        raise ValueError("Biorthogonal check supports real filters")

    def combine(left, right):
        size = max(len(left), len(right))
        return np.pad(left, (0, size - len(left))) + np.pad(right, (0, size - len(right)))

    response = combine(np.convolve(lo_d, lo_r), np.convolve(hi_d, hi_r))
    delayed = int(np.argmax(np.abs(response)))
    response[delayed] -= 2
    alias = combine(np.convolve(lo_d * (-1.)**np.arange(len(lo_d)), lo_r),
                    np.convolve(hi_d * (-1.)**np.arange(len(hi_d)), hi_r))
    error = [
        ("dualLengths", max(abs(len(lo_d) - len(hi_r)), abs(len(lo_r) - len(hi_d))), 0),
        ("filterSums", _max_error([lo_r.sum() - np.sqrt(2), lo_d.sum() - np.sqrt(2), hi_r.sum(), hi_d.sum()]), tol),
        ("aliasCancellation", _max_error(alias), tol),
        ("reconstructionResponse", _max_error(response), tol),
    ]
    return _check_result(error, count)
