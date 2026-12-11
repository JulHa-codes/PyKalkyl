"""Spectral frequencies, bandwidth measurements and octave-band axes."""

import numpy as np

from .noise import _real_scalar
from .signal import _signal_channels, _vector
from .signal_analysis import periodogram
from .signal_prediction import _outputs


def _spectral_data(x, f, options, limits, domain):
    _, values = _signal_channels(x)
    arguments = list(options)
    rbw = None
    if arguments and np.ndim(arguments[0]) == 0:
        rbw = _real_scalar(arguments.pop(0), "Resolution bandwidth")
        if rbw <= 0:
            raise ValueError("Resolution bandwidth must be positive")
    if arguments:
        if len(arguments) != 1 or limits is not None:
            raise ValueError("Supply one frequency interval")
        limits = arguments[0]
    if domain not in (None, "time", "frequency"):
        raise ValueError("Domain must be time or frequency")
    if f is None or (np.size(f) == 1 and domain != "frequency"):
        if rbw is not None or domain == "frequency":
            raise ValueError("A spectrum requires its frequency grid")
        fs = None if f is None else _real_scalar(np.asarray(f).item(), "Sample rate")
        rate = 2 * np.pi if fs is None else fs
        spec, grid = periodogram(x, nfft=len(values), fs=fs,
                                 freq_range="centered" if np.iscomplexobj(x) else "onesided")
        grid = grid.ravel()
        singleton_width = rate / len(values)
    elif domain == "time":
        times = _vector(f, "Time grid").ravel()
        if times.size != len(values) or times.size < 2 or np.iscomplexobj(times) or not np.isfinite(times).all():
            raise ValueError("Supply one real time per sample and at least two samples")
        steps = np.diff(times.astype(float))
        if steps[0] <= 0 or not np.allclose(steps, steps[0]):
            raise ValueError("Time grid must be uniformly increasing")
        return _spectral_data(x, 1 / steps[0], (), limits, "time")
    else:
        grid = _vector(f, "Frequency grid").ravel()
        if (len(grid) != len(values) or np.iscomplexobj(grid) or np.iscomplexobj(values)
                or not np.isfinite(grid).all() or np.any(values < 0)):
            raise ValueError("Supply real increasing frequencies and nonnegative spectral powers")
        grid = grid.astype(float, copy=False)
        spec = values.astype(np.result_type(values, np.float32), copy=False)
        if rbw is not None:
            spec = spec / rbw
        singleton_width = 1 if rbw is None else rbw
    steps = np.diff(grid)
    if np.any(steps <= 0):
        raise ValueError("Frequency grid must be strictly increasing")
    if len(grid) == 1:
        edges = grid[0] + np.array([-.5, .5]) * singleton_width
    else:
        edges = np.r_[grid[0] - steps[0] / 2, grid[:-1] + steps / 2, grid[-1] + steps[-1] / 2]
    if limits is not None and np.size(limits):
        bounds = _vector(limits, "Frequency limits").ravel()
        if bounds.size != 2 or np.iscomplexobj(bounds) or np.any(np.isnan(bounds)) or not bounds[0] < bounds[1]:
            raise ValueError("Frequency limits must contain a lower and upper bound")
        selected = np.flatnonzero((grid >= bounds[0]) & (grid <= bounds[1]))
        if not len(selected):
            raise ValueError("Frequency limits contain no bins")
        start, stop = selected[0], selected[-1] + 1
        grid, spec, edges = grid[start:stop], spec[start:stop], edges[start:stop + 1]
    return grid, spec, edges


def _quantile_frequency(proportion, grid, masses, edges):
    results = np.empty(masses.shape[1])
    for i, weights in enumerate(masses.T):
        total = np.sum(weights)
        if total == 0:
            results[i] = np.nan
            continue
        cdf = np.r_[0, np.cumsum(weights) / total]
        index = min(len(grid) - 1, np.searchsorted(cdf, proportion, side="right") - 1)
        if cdf[index + 1] == cdf[index]:
            results[i] = grid[index]
        else:
            weight = (proportion - cdf[index]) / (cdf[index + 1] - cdf[index])
            results[i] = np.clip(edges[index] + weight * (edges[index + 1] - edges[index]),
                                 grid[0], grid[-1])
    return results


def _band_outputs(count, *outputs):
    shaped = tuple(np.asarray(item).item() if np.size(item) == 1 else item for item in outputs)
    return shaped[0] if count == 1 else shaped[:count]


def meanfreq(x, f=None, *options, freqRange=None, Domain=None, nargout=1):
    """Compute the power-weighted mean frequency of each channel.

    Pass a sampled signal and optional rate, a PSD with increasing frequency
    bins, or a power spectrum with frequency bins and resolution bandwidth.

    Example: meanfreq([1, 2, 1], [10, 20, 30], nargout=2)
    """
    count = _outputs(nargout, 2)
    grid, spec, edges = _spectral_data(x, f, options, freqRange, Domain)
    masses = spec * np.diff(edges)[:, None]
    power = masses.sum(axis=0)
    center = np.divide(grid @ masses, power, out=np.full(power.shape, np.nan), where=power > 0)
    return _band_outputs(count, center, power)


def medfreq(x, f=None, *options, freqRange=None, Domain=None, nargout=1):
    """Find the frequency that divides a channel's integral power in half.

    Accepts sampled data, PSD data, or power spectrum data with resolution
    bandwidth. nargout=2 includes integrated power over the chosen range.

    Example: medfreq([1, 2, 1], [10, 20, 30], nargout=2)
    """
    count = _outputs(nargout, 2)
    grid, spec, edges = _spectral_data(x, f, options, freqRange, Domain)
    masses = spec * np.diff(edges)[:, None]
    return _band_outputs(count, _quantile_frequency(.5, grid, masses, edges), masses.sum(axis=0))


def _band_options(options, limits, level):
    if len(options) > 1 and np.ndim(options[-2]) != 0 and np.ndim(options[-1]) == 0:
        if level is not None:
            raise ValueError("Specify the bandwidth level once")
        level = options[-1]
        options = options[:-1]
    return options, limits, level


def obw(x, f=None, *options, freqLims=None, p=None, nargout=1):
    """Measure occupied bandwidth containing the central p percent of power.

    Supply time samples and optionally a rate, or spectral data and frequency
    bins. The default percentage is 99. Optional outputs add the lower and
    upper bounds and the total analyzed power.

    Example: obw([1, 2, 1], [10, 20, 30], p=75, nargout=4)
    """
    count = _outputs(nargout, 4)
    options, limits, amount = _band_options(options, freqLims, p)
    percent = 99 if amount is None else _real_scalar(amount, "Occupied power percentage")
    if not 0 < percent < 100:
        raise ValueError("Occupied power percentage must be between zero and 100")
    grid, spec, edges = _spectral_data(x, f, options, limits, None)
    masses = spec * np.diff(edges)[:, None]
    tail = (1 - percent / 100) / 2
    lower = _quantile_frequency(tail, grid, masses, edges)
    upper = _quantile_frequency(1 - tail, grid, masses, edges)
    return _band_outputs(count, upper - lower, lower, upper, masses.sum(axis=0))


def powerbw(x, f=None, *options, freqLims=None, r=None, nargout=1):
    """Measure the frequency span around each spectral peak at a given dB drop.

    The default drop is 10*log10(2). Optional outputs include the lower and
    upper crossing frequencies and integrated power in the span.

    Example: powerbw([0, 1, 2, 1, 0], [0, 10, 20, 30, 40], nargout=4)
    """
    count = _outputs(nargout, 4)
    options, limits, amount = _band_options(options, freqLims, r)
    drop = 10 * np.log10(2) if amount is None else _real_scalar(amount, "Power drop in dB")
    if drop <= 0:
        raise ValueError("Power drop must be positive")
    grid, spec, edges = _spectral_data(x, f, options, limits, None)
    lower, upper, powers = np.empty((3, spec.shape[1]))
    for i, spectrum in enumerate(spec.T):
        peak = int(np.argmax(spectrum))
        threshold = spectrum[peak] * 10**(-drop / 10)
        below = np.flatnonzero(spectrum[:peak] <= threshold)
        if below.size:
            j = below[-1]
            lower[i] = np.interp(threshold, spectrum[j:j + 2], grid[j:j + 2])
        else:
            lower[i] = grid[0]
        below = np.flatnonzero(spectrum[peak + 1:] <= threshold)
        if below.size:
            j = below[0] + peak + 1
            upper[i] = np.interp(threshold, spectrum[j - 1:j + 1][::-1], grid[j - 1:j + 1][::-1])
        else:
            upper[i] = grid[-1]
        overlap = np.maximum(0, np.minimum(edges[1:], upper[i]) - np.maximum(edges[:-1], lower[i]))
        powers[i] = spectrum @ overlap
    return _band_outputs(count, upper - lower, lower, upper, powers)


def freqoctspace(Fmin, Fmax, Nsbpo, *, ReferenceFrequency=1000, OctaveRatioBase=10, nargout=1):
    """Generate fractional-octave center frequencies between inclusive bounds.

    Use a base of 10 for the ANSI approximate octave or 2 for exact octaves.
    With nargout=2, return the lower and upper band edges as a two-row matrix.

    Example: freqoctspace(100, 10000, 3, nargout=2)
    """
    count = _outputs(nargout, 2)
    low = _real_scalar(Fmin, "Minimum frequency")
    high = _real_scalar(Fmax, "Maximum frequency")
    bands = _real_scalar(Nsbpo, "Subbands per octave")
    reference = _real_scalar(ReferenceFrequency, "Reference frequency")
    base = _real_scalar(OctaveRatioBase, "Octave ratio base")
    if not 0 < low <= high or bands <= 0 or reference <= 0 or base not in (2, 10):
        raise ValueError("Supply a positive ordered frequency range, positive bands and a base of 2 or 10")
    spacing = (np.log(2) if base == 2 else .3 * np.log(10)) / bands
    offset = .5 if bands % 2 == 0 else 0
    log_ref = np.log(reference)
    bounds = (np.log([low, high]) - log_ref) / spacing + offset
    rounding = 8 * np.finfo(float).eps * np.maximum(1, np.abs(bounds))
    start, stop = int(np.ceil(bounds[0] - rounding[0])), int(np.floor(bounds[1] + rounding[1]))
    indices = np.arange(start, stop + 1)
    centers = np.clip(reference * np.exp((indices - offset) * spacing), low, high)
    edge_factor = np.exp(spacing / 2)
    return centers if count == 1 else (centers, np.vstack((centers / edge_factor, centers * edge_factor)))
