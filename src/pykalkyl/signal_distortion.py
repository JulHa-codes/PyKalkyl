"""Spectral distortion, instantaneous frequency and crossing statistics."""

import numpy as np

from .bit_conversions import _flag
from .catalog import _integer
from .noise import _real_scalar
from .signal import _numeric, _signal_channels, _vector
from .signal_analysis import periodogram
from .signal_transforms import _real_signal


def _db(power):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(power)


def _positive(value, label):
    result = _real_scalar(value, label)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _distortion_spectrum(x, sample, kind, rbw):
    values = _real_signal(_vector(x, "Signal or spectrum"), "Signal or spectrum").ravel()
    if len(values) < 4:
        raise ValueError("Supply at least four signal samples or spectral bins")
    if kind is None:
        rate = 1. if sample is None else _positive(sample, "Sample rate")
        window = np.kaiser(len(values), 38)
        density, frequencies = periodogram(values - values.mean(), window, len(values), rate)
        power = density.ravel() * rate / len(values)
        frequencies = frequencies.ravel()
        nyquist = rate / 2
    else:
        frequencies = _real_signal(_vector(sample, "Frequency grid"), "Frequency grid").ravel()
        spacing = np.diff(frequencies)
        if (frequencies.size != values.size or frequencies[0] != 0 or not spacing.size
                or spacing[0] <= 0 or not np.allclose(spacing, spacing[0]) or np.any(values < 0)):
            raise ValueError("Supply a nonnegative spectrum and matching uniform one-sided frequencies beginning at DC")
        width = 1 if kind == "power" and rbw is None else spacing[0] / (_positive(rbw, "Resolution bandwidth") if kind == "power" else 1)
        power = values * width
        nyquist = frequencies[-1]
    return power, frequencies, nyquist


def _lobe(power, peak, minimum=0):
    lo = hi = peak
    while lo > minimum and 0 < power[lo - 1] < power[lo]:
        lo -= 1
    while hi + 1 < len(power) and 0 < power[hi + 1] < power[hi]:
        hi += 1
    return slice(lo, hi + 1)


def _carrier(power):
    if len(power) < 2:
        raise ValueError("The spectrum has no non-DC bins")
    dc = _lobe(power, 0)
    # Time-domain input is mean removed. DC leakage in supplied spectra can
    # otherwise mask the first nonzero peak.
    trimmed = power.copy()
    trimmed[dc] = 0
    if not np.any(trimmed > 0):
        return trimmed, None
    return trimmed, int(np.argmax(trimmed))


def _spectral_metrics(x, sample, args, metric):
    from scipy.signal import find_peaks

    arguments = list(args)
    alias = False
    if arguments and isinstance(arguments[-1], str) and arguments[-1] in ("aliased", "omitaliases"):
        alias = arguments.pop() == "aliased"
    kind = arguments.pop() if arguments and isinstance(arguments[-1], str) else None
    if kind not in (None, "power", "psd") or (metric == "sfdr" and kind == "psd"):
        raise ValueError("Use a supported spectral scaling: 'psd' or 'power'")
    rbw = None
    if kind == "power" and metric != "sfdr":
        if not arguments:
            raise ValueError("A power spectrum requires its resolution bandwidth")
        rbw = arguments.pop(0)
    if len(arguments) > (0 if metric == "sinad" else 1):
        raise ValueError("More spectral measurement arguments were supplied than allowed")
    power, frequencies, nyquist = _distortion_spectrum(x, sample, kind, rbw)
    power, fundamental = _carrier(power)
    if fundamental is None:
        return np.nan, -np.inf, np.nan
    main = _lobe(power, fundamental, 1)
    fundamental_frequency = float(np.average(frequencies[main], weights=power[main]))
    selected = np.zeros(len(power), dtype=bool)
    selected[main] = True
    if metric == "sfdr":
        distance = _real_scalar(arguments[0], "Minimum spur distance") if arguments else 0.
        if distance < 0:
            raise ValueError("Minimum spur distance must be nonnegative")
        available = (~selected) & (abs(frequencies - fundamental_frequency) >= distance)
        if not np.any(available & (power > 0)):
            return np.inf, -np.inf, np.nan
        candidate = int(np.argmax(np.where(available, power, 0)))
        pulse = _lobe(power, candidate, 1)
        spur_power = power[pulse].sum()
        spur_location = np.average(frequencies[pulse], weights=power[pulse])
        return _db(power[main].sum()) - _db(spur_power), _db(spur_power), spur_location

    count = (_integer(arguments[0], 1, "Harmonic count") if arguments else 6) if metric != "sinad" else 1
    lobes = [main]
    positions = np.full(count, np.nan)
    positions[0] = fundamental_frequency
    peaks = np.r_[find_peaks(power)[0], len(power) - 1]
    step = frequencies[1] - frequencies[0]
    for index in range(1, count):
        harmonic = (index + 1) * fundamental_frequency
        if alias:
            harmonic = abs((harmonic + nyquist) % (2 * nyquist) - nyquist)
        if not 0 < harmonic <= nyquist:
            lobes.append(slice(0, 0))
            continue
        nearest = int(np.argmin(abs(frequencies - harmonic)))
        candidates = peaks[(abs(frequencies[peaks] - harmonic) <= 1.5 * step) & ~selected[peaks]]
        location = int(candidates[np.argmax(power[candidates])]) if candidates.size else nearest
        region = _lobe(power, location, 1)
        if selected[location] or np.any(selected[region]):
            region = slice(0, 0)
        elif np.any(power[region] > 0):
            selected[region] = True
            positions[index] = np.average(frequencies[region], weights=power[region])
        lobes.append(region)
    residual = power[~selected & (np.arange(len(power)) > 0)]
    baseline = np.median(residual) if residual.size else 0.
    energies = np.asarray([np.maximum(power[region] - baseline, 0).sum() for region in lobes])
    if metric == "thd":
        return _db(energies[1:].sum()) - _db(energies[0]), _db(energies)[:, None], positions[:, None]
    interference = max(0., power.sum() - energies.sum())
    return _db(energies[0]) - _db(interference), _db(interference), None


def snr(x, fs_or_noise=None, *args, return_noise=False):
    """Measure the dB ratio to known noise or estimate sinusoidal SNR.

    A same-shaped noise array gives the exact energy ratio. A sample rate
    selects sinusoid analysis. One-sided PSD and power forms are accepted.

    Example: r = snr([1, 1, 1], [.1, .1, .1])
    """
    if fs_or_noise is not None and np.ndim(fs_or_noise) > 0 and not args:
        signal = _numeric(x, "Signal")
        noise = _numeric(fs_or_noise, "Noise")
        if signal.shape != noise.shape or not signal.size or not np.all(np.isfinite(signal)) or not np.all(np.isfinite(noise)):
            raise ValueError("Signal and noise must be equally shaped nonempty finite numeric arrays")
        from .signal_measurements import rssq

        energy, floor = rssq(signal, "all"), rssq(noise, "all")
        ratio, noise_value = 2 * (_db(energy) - _db(floor)), 2 * _db(floor)
    else:
        ratio, noise_value, _ = _spectral_metrics(x, fs_or_noise, args, "snr")
    return (ratio, noise_value) if return_noise else ratio


def sinad(x, fs=None, *args, return_distortion=False):
    """Measure fundamental power versus noise plus distortion in decibels.

    Use time samples or a one-sided PSD or power spectrum. An optional
    second result is the combined distortion and noise power in dB.

    Example: r = sinad(cos(linspace(0, 125, 256)))
    """
    ratio, distortion, _ = _spectral_metrics(x, fs, args, "sinad")
    return (ratio, distortion) if return_distortion else ratio


def thd(x, fs=None, *args, return_harmonics=False):
    """Measure summed harmonic distortion relative to the fundamental in dBc.

    Accepts a sample rate and optional harmonic count, or a one-sided
    spectrum. 'aliased' includes harmonics folded into the Nyquist band.

    Example: r = thd(cos(linspace(0, 125, 256)), 100, 4)
    """
    result = _spectral_metrics(x, fs, args, "thd")
    return result if return_harmonics else result[0]


def sfdr(x, fs=None, *args, return_spur=False):
    """Measure the power ratio between a carrier and the largest other spur.

    A minimum separation can follow the sample-rate or frequency argument.
    Set return_spur to include the spur power in dB and frequency.

    Example: r = sfdr(cos(linspace(0, 125, 256)), 100)
    """
    result = _spectral_metrics(x, fs, args, "sfdr")
    return result if return_spur else result[0]


def _time_values(samples, spec):
    if np.size(spec) == 1:
        rate = _positive(np.asarray(spec).item(), "Sample rate")
        times = np.arange(samples) / rate
    else:
        times = _real_signal(_vector(spec, "Sample times"), "Sample times").ravel()
        if len(times) != samples or np.any(np.diff(times) <= 0):
            raise ValueError("Use a time vector that is strictly increasing and matches the signal")
        rate = (samples - 1) / (times[-1] - times[0])
    return rate, times


def _frequency_moment(values, frequencies, limits):
    if limits is not None:
        bounds = _real_signal(_vector(limits, "Frequency limits"), "Frequency limits").ravel()
        if bounds.size != 2 or not bounds[0] < bounds[1]:
            raise ValueError("Set two strictly increasing frequency limits")
        mask = (frequencies >= bounds[0]) & (frequencies <= bounds[1])
        values, frequencies = values[mask], frequencies[mask]
    f = frequencies.reshape((-1,) + (1,) * (values.ndim - 1))
    totals = np.sum(values, axis=0)
    return np.divide(np.sum(f * values, axis=0), totals, out=np.full(totals.shape, np.nan), where=totals > 0)


def instfreq(x, fs_or_t, td=None, *, Method="tfmoment", FrequencyLimits=None, return_time=False):
    """Estimate instantaneous frequency by a spectral moment or Hilbert phase.

    Supply waveform with a rate or time coordinates, or supply a power
    time-frequency distribution with frequency and time vectors.

    Example: fi, t = instfreq(cos(linspace(0, 125, 256)), 128, Method='hilbert', return_time=True)
    """
    from scipy.signal import hilbert, stft

    if Method not in ("tfmoment", "hilbert"):
        raise ValueError("Choose the 'tfmoment' or 'hilbert' method")
    if td is not None:
        spectrum = _real_signal(x, "Time-frequency spectrum")
        frequencies = _real_signal(_vector(fs_or_t, "Frequencies"), "Frequencies").ravel()
        times = _real_signal(_vector(td, "Times"), "Times").ravel()
        if (Method != "tfmoment" or spectrum.ndim not in (2, 3) or np.any(spectrum < 0)
                or spectrum.shape[:2] != (len(frequencies), len(times))):
            raise ValueError("Supply a nonnegative frequency by time spectrum and matching coordinates")
        moment = _frequency_moment(spectrum, frequencies, FrequencyLimits)
    else:
        _, data = _signal_channels(x)
        if len(data) < 2:
            raise ValueError("At least two samples are needed")
        data = data.astype(np.result_type(data, float))
        rate, times = _time_values(len(data), fs_or_t)
        uniform = np.linspace(times[0], times[-1], len(times))
        if not np.allclose(np.diff(times), 1 / rate):
            data = np.column_stack([np.interp(uniform, times, channel) for channel in data.T])
        if Method == "hilbert":
            if FrequencyLimits is not None:
                raise ValueError("Frequency limits apply to the spectral moment method")
            analytic = data if np.iscomplexobj(data) else hilbert(data, axis=0)
            phase = np.unwrap(np.angle(analytic), axis=0)
            moment = np.gradient(phase, 1 / rate, axis=0) / (2 * np.pi)
            times = uniform
        else:
            segment = min(len(data), max(8, min(256, len(data) // 8)))
            frequencies, offsets, transform = stft(data, fs=rate, nperseg=segment, axis=0,
                                                   return_onesided=not np.iscomplexobj(data), boundary=None, padded=False)
            spectrum = abs(transform.transpose(0, 2, 1))**2
            moment = _frequency_moment(spectrum, frequencies, FrequencyLimits)
            times = uniform[0] + offsets
    if np.ndim(moment) == 1:
        moment = moment[:, None]
    return (moment, times[:, None]) if return_time else moment


def zerocrossrate(x, *, Level=0, InitialState=0, Method="difference", WindowLength=None,
                  OverlapLength=0, Threshold=0, TransitionEdge="both", ZeroPositive=False, nargout=1):
    """Count signed level transitions in complete windows of each channel.

    Use 'comparison' to count threshold-class changes or 'difference' to
    count sign changes. Two or three outputs add counts and logical indices.

    Example: rate, count, marks = zerocrossrate([1, -1, 1, -1], nargout=3)
    """
    _, raw = _signal_channels(x)
    data = _real_signal(raw, "Signal")
    count = _integer(nargout, 1, "Output count")
    length = len(data) if WindowLength is None else _integer(WindowLength, 1, "Window length")
    overlap = _integer(OverlapLength, 0, "Overlap length")
    threshold, level = _real_scalar(Threshold, "Threshold"), _real_scalar(Level, "Level")
    if length > len(data) or overlap >= length or count > 3 or threshold < 0:
        raise ValueError("Use valid window dimensions, a nonnegative threshold and up to three outputs")
    if Method not in ("difference", "comparison") or TransitionEdge not in ("both", "rising", "falling"):
        raise ValueError("Select a crossing method and transition edge")
    initial = _real_signal(_vector(InitialState, "Initial state"), "Initial state").ravel()
    if initial.size not in (1, data.shape[1]):
        raise ValueError("Supply one initial value per channel or a common scalar")
    with_history = np.vstack((np.broadcast_to(initial, (data.shape[1],)), data)) - level
    centered = np.where(abs(with_history) <= threshold, 0, with_history)
    positive_zero = _flag(ZeroPositive, "ZeroPositive") or Method == "comparison"
    signs = np.where(centered >= 0, 1, -1) if positive_zero else np.sign(centered)
    diff = np.diff(signs, axis=0)
    transitions = {"both": abs(diff), "rising": np.maximum(diff, 0), "falling": np.maximum(-diff, 0)}[TransitionEdge] / 2
    frames = np.lib.stride_tricks.sliding_window_view(transitions, length, axis=0)[::length - overlap].transpose(0, 2, 1)
    counts = frames.sum(axis=1)
    rate = counts / length
    return rate if count == 1 else (rate, counts, frames > 0)[:count]
