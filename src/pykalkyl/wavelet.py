"""One-dimensional discrete wavelet analysis and reconstruction."""

from functools import lru_cache
from math import comb, sqrt

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_column, _is_single, _numeric, _vector
from .signal_transforms import _real_signal


_OTHER_SCALING = {
    "sym4": (.0322231006040427, -.012603967262037833, -.09921954357684722, .29785779560527736,
             .8037387518059161, .49761866763201545, -.02963552764599851, -.07576571478927333),
    "coif1": (-.07273261951252645, .3378976624574818, .8525720202116004,
              .3848648468648578, -.07273261951252645, -.015655728135791993),
}


@lru_cache(maxsize=16)
def _daubechies(order):
    # Spectral factor of the half-band polynomial, with all nontrivial zeros
    # inside the unit circle to produce the extremal-phase scaling filter.
    polynomial = [comb(order - 1 + k, k) for k in range(order)]
    roots = []
    for zero in np.roots(polynomial[::-1]):
        reciprocal_pair = np.roots([1, 4 * zero - 2, 1])
        roots.append(min(reciprocal_pair, key=abs))
    binomial = [comb(order, i) for i in range(order + 1)]
    scaling = np.convolve(np.atleast_1d(np.poly(roots)).real, binomial)
    return tuple(scaling * (sqrt(2) / np.sum(scaling)))


def _wavelet_bank(wname):
    if not isinstance(wname, str):
        raise ValueError("Wavelet name must be text")
    name = wname.casefold()
    aliases = {"haar": "db1", "sym1": "db1", "sym2": "db2", "sym3": "db3"}
    name = aliases.get(name, name)
    if name == "bior2.2":
        low_dec = np.array((0, -.125, .25, .75, .25, -.125)) * sqrt(2)
        low_rec = np.array((0, .25, .5, .25, 0, 0)) * sqrt(2)
        high_dec = np.array((0, .25, -.5, .25, 0, 0)) * sqrt(2)
        high_rec = np.array((0, .125, .25, -.75, .25, .125)) * sqrt(2)
        return low_dec, high_dec, low_rec, high_rec
    if name.startswith("db") and name[2:] in map(str, range(1, 13)):
        low_rec = np.array(_daubechies(int(name[2:])))
    elif name in _OTHER_SCALING:
        low_rec = np.array(_OTHER_SCALING[name])
    else:
        raise ValueError("Choose Haar, db1 through db12, sym1 through sym4, coif1, or bior2.2")
    low_dec = low_rec[::-1].copy()
    high_dec = qmf(low_dec, 1)
    return low_dec, high_dec, low_rec, high_dec[::-1].copy()


def wfilters(wname, type=None):
    """Return low/high decomposition and reconstruction wavelet filters.

    Use 'd', 'r', 'l', or 'h' to obtain only decomposition, reconstruction,
    lowpass, or highpass filters. Supports Haar, db1-db12, sym1-sym4,
    coif1 and bior2.2.

    Example: lo_d, hi_d, lo_r, hi_r = wfilters('db2')
    """
    filters = _wavelet_bank(wname)
    if type is None:
        return filters
    pairs = {"d": (0, 1), "r": (2, 3), "l": (0, 2), "h": (1, 3)}
    if not isinstance(type, str) or type not in pairs:
        raise ValueError("Choose decomposition 'd', reconstruction 'r', lowpass 'l' or highpass 'h'")
    first, second = pairs[type]
    return filters[first], filters[second]


def qmf(x, p=0):
    """Reverse a coefficient vector and alternate the signs of its entries.

    With p=0 flip even 1-based entries. With p=1 flip odd entries.

    Example: qmf([1, 2, 3, 4])
    """
    vector = _vector(x, "Filter")
    phase = _integer(p, 0, "Phase")
    if phase > 1:
        raise ValueError("Phase must be either zero or one")
    dtype = _arithmetic_dtype(_is_single(vector), vector)
    result = vector.ravel()[::-1].astype(dtype)
    result[1 - phase::2] *= -1
    return result.reshape(vector.shape)


def wmaxlev(s, wname):
    """Return the largest DWT level with interior coefficients for this size.

    Give a positive signal length or matrix dimensions and a wavelet name.

    Example: wmaxlev([512, 128], 'db7')
    """
    dimensions = _vector(s, "Size").ravel()
    if len(dimensions) > 2:
        raise ValueError("Supply a signal length or two matrix dimensions")
    length = min(_integer(value, 1, "Size") for value in dimensions)
    lo, _ = wfilters(wname, "d")
    return max(0, (length // (len(lo) - 1)).bit_length() - 1)


def _filter_pair(wavelet, high, kind):
    if isinstance(wavelet, str):
        if high is not None:
            raise ValueError("Supply either a named wavelet or two filters")
        return wfilters(wavelet, kind)
    lo = _vector(wavelet, "Lowpass wavelet filter").ravel()
    hi = _vector(high, "Highpass wavelet filter").ravel()
    if len(lo) != len(hi) or len(lo) % 2 or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise ValueError("Supply two finite wavelet filters with the same positive even length")
    return lo, hi


_PAD_MODES = {"sym": "symmetric", "symh": "symmetric", "symw": "reflect", "zpd": "constant",
              "sp0": "edge", "ppd": "wrap", "per": "wrap"}


def _wavelet_mode(mode):
    if not isinstance(mode, str) or mode not in _PAD_MODES:
        raise ValueError("Choose mode 'sym', 'symh', 'symw', 'zpd', 'sp0', 'ppd', or 'per'")
    return mode


def _wavelet_data(x):
    values = _numeric(x, "Wavelet data")
    if not np.isfinite(values).all():
        raise ValueError("Wavelet data must be finite")
    return values.astype(_arithmetic_dtype(_is_single(values), values), copy=False)


def _causal_convolution(x, taps):
    from scipy.ndimage import convolve1d

    # All supported tap vectors have even length. Align the origin so the
    # first output is x[0] * taps[0], without flattening the other dimensions.
    return convolve1d(x, taps, axis=0, mode="constant", origin=-(len(taps) // 2))


def _analysis(x, axis, bank, mode):
    mode = _wavelet_mode(mode)
    values = np.moveaxis(x, axis, 0)
    width = len(bank[0])
    if mode == "per":
        # Periodization repeats an odd signal's final sample, then wraps
        # around the resulting even-length period.
        if len(values) % 2:
            values = np.concatenate((values, values[-1:]), axis=0)
        padding = (width // 2 - 1, width // 2)
    else:
        padding = (width - 2, width - 1)
    padded = np.pad(values, (padding,) + ((0, 0),) * (values.ndim - 1), mode=_PAD_MODES[mode])
    dtype = _arithmetic_dtype(_is_single(x), x, *bank)
    padded = padded.astype(dtype, copy=False)
    return tuple(np.moveaxis(_causal_convolution(padded, f.astype(dtype, copy=False))[width - 1::2], 0, axis)
                 for f in bank)


def _synthesis(lo, hi, axis, bank, mode, length=None):
    mode = _wavelet_mode(mode)
    lo, hi = np.moveaxis(lo, axis, 0), np.moveaxis(hi, axis, 0)
    dtype = _arithmetic_dtype(_is_single(lo) or _is_single(hi), lo, hi, *bank)
    width = len(bank[0])
    upsampled = np.zeros((2 * len(lo) + width - 2, *lo.shape[1:]), dtype=dtype)
    locations = slice(0, 2 * len(lo), 2)
    upsampled[locations] = lo
    values = _causal_convolution(upsampled, bank[0].astype(dtype, copy=False))
    upsampled[locations] = hi
    values += _causal_convolution(upsampled, bank[1].astype(dtype, copy=False))
    if mode == "per":
        period = 2 * len(lo)
        result = np.zeros((period, *values.shape[1:]), dtype=dtype)
        positions = (np.arange(len(values)) - (width // 2 - 1)) % period
        np.add.at(result, positions, values)
    else:
        count = 2 * len(lo) - width + 2
        if count < 1:
            raise ValueError("Wavelet coefficients are too short for the reconstruction filters")
        result = values[width - 2:width - 2 + count]
    if length is not None:
        section = _section(len(result), _integer(length, 1, "Reconstruction length"), "c")
        result = result[section]
    return np.moveaxis(result, 0, axis)


def _oriented(values, reference):
    if reference.ndim < 2:
        return values
    return values.reshape(-1, 1) if _is_column(reference) else values.reshape(1, -1)


def dwt(x, wavelet, hi_d=None, *, mode="sym"):
    """Return single-level (approximation, detail) coefficients for a vector.

    Give a named wavelet or a lowpass/highpass analysis filter pair.
    Extension is half-point symmetric by default.

    Example: a, d = dwt([1, 2, 3, 4], 'haar')
    """
    vector = _wavelet_data(_vector(x, "Signal"))
    bank = _filter_pair(wavelet, hi_d, "d")
    return tuple(_oriented(values, vector) for values in _analysis(vector.ravel(), 0, bank, mode))


def _paired_coefficients(arrays, label, *, vector):
    source = [None if x is None or np.size(x) == 0 else _wavelet_data(x) for x in arrays]
    present = [x for x in source if x is not None]
    if not present:
        raise ValueError(f"Supply at least one nonempty set of {label}")
    reference = present[0]
    if vector:
        present = [_vector(x, label).ravel() for x in present]
    size = present[0].shape
    if any(x.shape != size for x in present):
        raise ValueError(f"All supplied {label} must have the same size")
    missing = np.zeros(size, dtype=_arithmetic_dtype(any(_is_single(x) for x in present), *present))
    supplied = iter(present)
    return reference, [missing if value is None else next(supplied) for value in source]


def idwt(cA, cD, wavelet, *args, mode="sym"):
    """Reconstruct a vector from one level of approximation and detail.

    Supply a wavelet name or synthesis filter pair, followed optionally by
    a target length. Use [] to omit one coefficient branch.

    Example: x = idwt(*dwt([1, 2, 3], 'haar'), 'haar', 3)
    """
    names = isinstance(wavelet, str)
    if len(args) > (1 if names else 2) or (not names and not args):
        raise ValueError("Supply a named wavelet or two filters, and optionally a target length")
    bank = _filter_pair(wavelet, None if names else args[0], "r")
    length = args[-1] if len(args) == (1 if names else 2) else None
    reference, (lo, hi) = _paired_coefficients((cA, cD), "coefficients", vector=True)
    return _oriented(_synthesis(lo, hi, 0, bank, mode, length), reference)


def wavedec(x, n, wavelet, hi_d=None, *, mode="sym"):
    """Return concatenated DWT coefficients and their bookkeeping lengths.

    Coefficients are ordered as the coarsest approximation, then details
    from coarsest to finest. The final length is the original sample count.

    Example: c, l = wavedec([1, 2, 3, 4, 5], 2, 'haar')
    """
    values = _wavelet_data(_vector(x, "Signal")).ravel()
    bank = _filter_pair(wavelet, hi_d, "d")
    depth = _integer(n, 0, "Level count")
    _wavelet_mode(mode)
    details = []
    for _ in range(depth):
        values, detail = _analysis(values, 0, bank, mode)
        details.append(detail)
    coefficients = [values, *reversed(details)]
    return np.concatenate(coefficients), np.array([*(len(x) for x in coefficients), np.size(x)])


def _wavelet_parts(c, l):
    values = _wavelet_data(_vector(c, "Coefficients")).ravel()
    sizes = [_integer(length, 1, "Bookkeeping length") for length in _vector(l, "Lengths").ravel()]
    if len(sizes) < 2 or sum(sizes[:-1]) != values.size or (len(sizes) > 2 and sizes[0] != sizes[1]):
        raise ValueError("Bookkeeping lengths must describe the supplied decomposition")
    return np.split(values, np.cumsum(sizes[:-2])), sizes


def _level(n, depth, minimum=0):
    level = depth if n is None else _integer(n, minimum, "Level")
    if level < minimum or level > depth:
        raise ValueError(f"Level must be between {minimum} and {depth}")
    return level


def _reconstruct_1d(parts, lengths, bank, mode, target):
    current = parts[0]
    depth = len(lengths) - 2
    for index in range(1, depth - target + 1):
        current = _synthesis(current, parts[index], 0, bank, mode, lengths[index + 1])
    return current


def waverec(c, l, wavelet, hi_r=None, *, mode="sym"):
    """Reconstruct the full signal from coefficients and lengths of wavedec.

    Example: x = waverec(*wavedec([1, 2, 3, 4, 5], 2, 'haar'), 'haar')
    """
    filters = () if hi_r is None else (hi_r,)
    return appcoef(c, l, wavelet, *filters, n=0, mode=mode)


def _synthesis_options(wavelet, args, last=None):
    named = isinstance(wavelet, str)
    if len(args) > (1 if named else 2) or (not named and not args):
        raise ValueError("Supply a named wavelet or two reconstruction filters")
    if len(args) == (1 if named else 2):
        if last is not None:
            raise ValueError("Supply the optional argument once")
        last = args[-1]
    return _filter_pair(wavelet, None if named else args[0], "r"), last


def appcoef(c, l, wavelet, *args, n=None, mode="sym"):
    """Return approximation coefficients at the requested decomposition level.

    The default is the coarsest level. Level zero reconstructs the signal.
    Give a wavelet name or reconstruction filters and optionally a level.

    Example: a = appcoef(*wavedec([1, 2, 3, 4], 2, 'haar'), 'haar', 1)
    """
    bank, n = _synthesis_options(wavelet, args, n)
    parts, lengths = _wavelet_parts(c, l)
    return _reconstruct_1d(parts, lengths, bank, _wavelet_mode(mode), _level(n, len(lengths) - 2))


def detcoef(c, l, n=None):
    """Extract detail coefficients at one or more levels from wavedec.

    With a level vector, return a tuple in the requested order.

    Example: d1, d2 = detcoef(*wavedec([1, 2, 3, 4], 2, 'haar'), [1, 2])
    """
    parts, lengths = _wavelet_parts(c, l)
    depth = len(lengths) - 2
    if n is None or np.ndim(n) == 0:
        return parts[depth - _level(n, depth, 1) + 1]
    levels = _vector(n, "Levels").ravel()
    return tuple(parts[depth - _level(level, depth, 1) + 1] for level in levels)


def wrcoef(type, c, l, wavelet, *args, n=None, mode="sym"):
    """Reconstruct one approximation or detail branch at the original length.

    Use 'a' for the approximation and 'd' for details. The level defaults
    to the coarsest one. Name a wavelet or supply both synthesis filters.

    Example: detail = wrcoef('d', *wavedec([1, 2, 3, 4], 2, 'haar'), 'haar', 1)
    """
    if type not in ("a", "d"):
        raise ValueError("Select 'a' for approximation or 'd' for detail")
    bank, n = _synthesis_options(wavelet, args, n)
    mode = _wavelet_mode(mode)
    parts, lengths = _wavelet_parts(c, l)
    depth = len(lengths) - 2
    level = _level(n, depth, 1 if type == "d" else 0)
    first = depth - level + 1
    if type == "a":
        value = _reconstruct_1d(parts, lengths, bank, mode, level)
    else:
        detail = parts[first]
        value = _synthesis(np.zeros_like(detail), detail, 0, bank, mode, lengths[first + 1])
        first += 1
    for index in range(first, depth + 1):
        value = _synthesis(value, np.zeros_like(parts[index]), 0, bank, mode, lengths[index + 1])
    return value


def _energy_percentages(parts):
    scale = max(np.max(np.maximum(abs(x.real), abs(x.imag)), initial=0) for x in parts)
    if scale == 0:
        return np.full(len(parts), np.nan)
    power = np.array([np.sum(abs(x / scale)**2, dtype=np.float64) for x in parts])
    return 100 * power / power.sum()


def wenergy(c, l):
    """Return percentage energy in the approximation and each detail level.

    Detail percentages are ordered from finest to coarsest level.

    Example: ea, ed = wenergy(*wavedec([1, 2, 3, 4], 2, 'haar'))
    """
    parts, _ = _wavelet_parts(c, l)
    energy = _energy_percentages(parts)
    return energy[0], energy[:0:-1]


def wthresh(x, sorh, t):
    """Threshold wavelet coefficients using hard ('h') or soft ('s') shrinkage.

    Hard thresholding keeps magnitudes strictly above t. Soft thresholding
    shrinks their magnitudes by t while keeping their original phases.

    Example: wthresh([-3, -1, 0, 1, 3], 's', 1)
    """
    values = _wavelet_data(x)
    threshold = _real_scalar(t, "Threshold")
    if threshold < 0 or sorh not in ("s", "h"):
        raise ValueError("Use a nonnegative threshold and 's' or 'h'")
    magnitude = abs(values)
    if sorh == "h":
        return np.where(magnitude > threshold, values, 0)
    factor = np.divide(np.maximum(magnitude - threshold, 0), magnitude,
                       out=np.zeros_like(magnitude), where=magnitude > 0)
    return factor * values


def _section(size, length, position):
    if isinstance(position, str):
        if position == "l":
            start = 0
        elif position == "r":
            start = size - length
        elif position == "c":
            start = (size - length) // 2
        else:
            raise ValueError("Choose center 'c', left 'l', right 'r', or a 1-based start index")
    else:
        start = _integer(position, 1, "Start index") - 1
    if start < 0 or start + length > size:
        raise ValueError("Requested segment lies outside the input")
    return slice(start, start + length)


def wkeep(x, l, opt="c"):
    """Extract a vector segment or the center of a matrix at a given size.

    For a vector choose 'c', 'l', 'r' or a 1-based start. For a matrix use
    a two-element size and optionally two 1-based indices.

    Example: wkeep([1, 2, 3, 4, 5], 3)
    """
    values = _numeric(x, "Input")
    lengths = _vector(l, "Output size").ravel()
    if lengths.size == 1:
        vector = _vector(values, "Input").ravel()
        section = _section(len(vector), _integer(lengths[0], 0, "Length"), opt)
        return _oriented(vector[section].copy(), values)
    if values.ndim != 2 or lengths.size != 2:
        raise ValueError("Give a vector length or two matrix dimensions")
    starts = (opt, opt) if isinstance(opt, str) and opt == "c" else _vector(opt, "Start indices").ravel()
    if len(starts) != 2:
        raise ValueError("A matrix needs two start indices")
    sections = tuple(_section(size, _integer(length, 0, "Dimension"), start)
                     for size, length, start in zip(values.shape, lengths, starts))
    return values[sections].copy()


def wcodemat(x, nbcodes=16, opt="mat", absol=1):
    """Rescale values to integer colormap codes from 1 through nbcodes.

    Scale the whole array, rows, or columns. By default scale magnitudes.
    Give absol=0 for signed values.

    Example: wcodemat([[-3, 0, 3], [1, 2, 0]], 8, 'row')
    """
    values = _real_signal(x, "Matrix")
    if not values.size or values.ndim > 2:
        raise ValueError("Supply a nonempty real vector or matrix")
    count = _integer(nbcodes, 1, "Code count")
    if not isinstance(opt, str) or opt not in ("m", "mat", "r", "row", "c", "column"):
        raise ValueError("Choose matrix, row, or column scaling")
    if _real_scalar(absol, "Absolute-value option"):
        values = abs(values)
    work = np.atleast_2d(values)
    axis = {"m": None, "r": 1, "c": 0}[opt[0]]
    lo = np.min(work, axis=axis, keepdims=True)
    hi = np.max(work, axis=axis, keepdims=True)
    scaled = np.divide(work - lo, hi - lo, out=np.zeros_like(work), where=hi != lo)
    codes = np.minimum(np.floor(count * scaled) + 1, count)
    return codes.reshape(values.shape)
