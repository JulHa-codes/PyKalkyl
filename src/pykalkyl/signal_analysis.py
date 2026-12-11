"""Peak detection, analytic signals, chirps, and spectral analysis."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_column, _is_single, _numeric, _signal_channels, _vector, hamming
from .signal_filters import _restore_samples, _sample_axis


def _nonnegative(value, name):
    result = _real_scalar(value, name)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def findpeaks(y, x=None, *, MinPeakHeight=None, MinPeakProminence=0, Threshold=0,
              MinPeakDistance=0, MinPeakWidth=0, MaxPeakWidth=None, SortStr="none",
              NPeaks=None, return_locs=False, return_properties=False):
    """Find local maxima of a finite real vector, excluding endpoints.

    The first sample of a plateau represents its peak. Locations are 1-based
    indices by default. Supply a positive sample rate or a vector of
    increasing locations for times or other coordinates. Widths use
    half-prominence. SortStr is 'none', 'ascend' or 'descend'. Set
    return_locs=True for (peaks, locations) or return_properties=True for
    (peaks, locations, widths, prominences).

    Example: pks, locs = findpeaks([0, 2, 2, 0, 1, 0], return_locs=True)
    """
    from scipy.signal import find_peaks, peak_prominences, peak_widths

    original = _vector(y, "Signal")
    if np.iscomplexobj(original) or not np.isfinite(original).all() or original.size < 3:
        raise ValueError("Supply a finite real signal with at least three samples")
    values = original.astype(np.float32 if _is_single(original) else np.float64, copy=False).ravel()
    sample_indices = np.arange(values.size)
    if x is None:
        positions = sample_indices + 1
    else:
        locations = _vector(x, "Locations or sample rate").ravel()
        if locations.size == 1:
            rate = _real_scalar(locations.item(), "Sample rate")
            if rate <= 0:
                raise ValueError("Sample rate must be positive")
            positions = sample_indices / rate
        elif (locations.size == values.size and not np.iscomplexobj(locations)
              and np.isfinite(locations).all() and np.all(locations[1:] > locations[:-1])):
            positions = locations.astype(np.float64, copy=False)
        else:
            raise ValueError("Locations must be a finite increasing vector matching the signal length")

    height = -np.inf if MinPeakHeight is None else _real_scalar(MinPeakHeight, "MinPeakHeight")
    prominence = _nonnegative(MinPeakProminence, "MinPeakProminence")
    threshold = _nonnegative(Threshold, "Threshold")
    distance = _nonnegative(MinPeakDistance, "MinPeakDistance")
    minimum_width = _nonnegative(MinPeakWidth, "MinPeakWidth")
    maximum_width = np.inf if MaxPeakWidth is None else _nonnegative(MaxPeakWidth, "MaxPeakWidth")
    if minimum_width > maximum_width:
        raise ValueError("MinPeakWidth must not exceed MaxPeakWidth")
    if not isinstance(SortStr, str) or SortStr not in ("none", "ascend", "descend"):
        raise ValueError("SortStr must be 'none', 'ascend', or 'descend'")
    limit = None if NPeaks is None else _integer(NPeaks, 1, "NPeaks")

    _, info = find_peaks(values, plateau_size=(None, None))
    peaks = info["left_edges"]
    selection = values[peaks] > height
    if threshold:
        neighbor_height = np.maximum(values[peaks - 1], values[peaks + 1])
        selection &= values[peaks] - neighbor_height >= threshold
    peaks = peaks[selection]

    metrics = return_properties or prominence > 0 or minimum_width > 0 or np.isfinite(maximum_width)
    if metrics:
        prominence_data = peak_prominences(values, peaks)
        prominences = prominence_data[0]
        _, _, left, right = peak_widths(values, peaks, prominence_data=prominence_data)
        widths = np.interp(right, sample_indices, positions) - np.interp(left, sample_indices, positions)
        selection = (prominences >= prominence) & (widths >= minimum_width) & (widths <= maximum_width)
        peaks, widths, prominences = peaks[selection], widths[selection], prominences[selection]

    selected = np.arange(peaks.size)
    if distance:
        peak_positions = positions[peaks]
        offsets = np.searchsorted(peak_positions, peak_positions - distance, side="right")
        ends = np.searchsorted(peak_positions, peak_positions + distance, side="left")
        suppressed = np.zeros(peaks.size, dtype=bool)
        for candidate in np.argsort(-values[peaks], kind="stable"):
            if not suppressed[candidate]:
                suppressed[offsets[candidate]:ends[candidate]] = True
                suppressed[candidate] = False
        selected = selected[~suppressed]
    if SortStr != "none":
        heights = values[peaks[selected]]
        selected = selected[np.argsort(heights if SortStr == "ascend" else -heights, kind="stable")]
    selected = selected[:limit]
    indices = peaks[selected]

    outputs = [values[indices]]
    if return_locs or return_properties:
        outputs.append(positions[indices])
    if return_properties:
        outputs.extend((widths[selected], prominences[selected]))
    if original.ndim == 2:
        shape = (-1, 1) if _is_column(original) else (1, -1)
        outputs = [output.reshape(shape) for output in outputs]
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


def hilbert(x, n=None):
    """Return the analytic signal of a vector or of each matrix column.

    The transform uses the real part of x. The optional positive DFT length
    n truncates or zero-pads the signal. A vector retains its orientation.

    Example: z = hilbert(cos(linspace(0, 6.1850105368, 64)))
    """
    from scipy.signal import hilbert as scipy_hilbert

    original, working, axis = _sample_axis(x)
    if original.ndim > 2 or not original.size or not np.isfinite(working.real).all():
        raise ValueError("Supply a nonempty vector or channel matrix with a finite real part")
    length = None if n is None else _integer(n, 1, "DFT length")
    values = working.real.astype(np.float32 if _is_single(original) else np.float64, copy=False)
    result = scipy_hilbert(values, N=length, axis=axis)
    return _restore_samples(result, original, axis)


def chirp(t, f0=None, t1=1, f1=100, method="linear", phi=0, shape=None, cplx="real"):
    """Generate a swept-frequency cosine or complex sinusoid at the times t.

    Frequencies are in Hz and phase phi is in degrees. Choose 'linear',
    'quadratic' or 'logarithmic'. For quadratic sweeps, select 'convex'
    or 'concave'. Logarithmic sweeps require nonzero frequencies of
    the same sign. Set cplx='complex' for the complex sinusoid.

    Example: y = chirp(linspace(0, 1, 1000), 5, 1, 100)
    """
    from scipy.signal import chirp as scipy_chirp

    if isinstance(method, str) and method in ("real", "complex"):
        cplx, method = method, "linear"
    if isinstance(phi, str) and phi in ("real", "complex"):
        cplx, phi = phi, 0
    if isinstance(shape, str) and shape in ("real", "complex"):
        cplx, shape = shape, None
    if not isinstance(cplx, str) or cplx not in ("real", "complex"):
        raise ValueError("Output complexity must be 'real' or 'complex'")
    if not isinstance(method, str) or method not in ("linear", "quadratic", "logarithmic"):
        raise ValueError("Sweep must be 'linear', 'quadratic', or 'logarithmic'")
    start = (1e-6 if method == "logarithmic" else 0) if f0 is None else _real_scalar(f0, "f0")
    end = _real_scalar(f1, "f1")
    stop = _real_scalar(t1, "t1")
    phase = 0 if phi is None or np.size(phi) == 0 else _real_scalar(phi, "Phase")
    if stop <= 0:
        raise ValueError("t1 must be positive")
    if method == "logarithmic" and (start == 0 or end == 0 or np.sign(start) != np.sign(end)):
        raise ValueError("Logarithmic chirps require nonzero frequencies of the same sign")
    if shape is not None and (method != "quadratic" or not isinstance(shape, str)
                              or shape not in ("convex", "concave")):
        raise ValueError("Quadratic sweep shape must be 'convex' or 'concave'")
    vertex_zero = shape is None or (shape == "convex") == (start > end)
    times = _numeric(t, "Times")
    if np.iscomplexobj(times) or not np.isfinite(times).all():
        raise ValueError("Times must be finite and real")
    dtype = np.float32 if _is_single(times) else np.float64
    values = scipy_chirp(times.astype(dtype, copy=False), start, stop, end, method,
                         phase, vertex_zero, complex=cplx == "complex")
    return values.astype(_arithmetic_dtype(_is_single(times), values), copy=False)


def _spectrum_options(fs, freq_range, spectrum_type):
    ranges = ("onesided", "twosided", "centered")
    scalings = ("psd", "power")
    if isinstance(fs, str):
        if fs in ranges:
            if freq_range is not None:
                spectrum_type = freq_range
            fs, freq_range = None, fs
        elif fs in scalings and freq_range is None:
            fs, spectrum_type = None, fs
    if isinstance(freq_range, str) and freq_range in scalings:
        freq_range, spectrum_type = None, freq_range
    if freq_range is not None and (not isinstance(freq_range, str) or freq_range not in ranges):
        raise ValueError("Frequency range must be 'onesided', 'twosided', or 'centered'")
    if not isinstance(spectrum_type, str) or spectrum_type not in scalings:
        raise ValueError("Spectrum type must be 'psd' or 'power'")
    rate = 2 * np.pi if fs is None else (1 if np.size(fs) == 0 else _real_scalar(fs, "Sample rate"))
    if rate <= 0:
        raise ValueError("Sample rate must be positive")
    return rate, freq_range, spectrum_type


def _weights(window, length):
    values = _vector(window, "Window").ravel()
    if values.size != length or np.iscomplexobj(values) or not np.isfinite(values).all():
        raise ValueError("Window must contain one finite real weight per sample")
    if not np.any(values):
        raise ValueError("Window must have at least one nonzero weight")
    return values


def _spectral_transform(samples, nfft, rate, freq_range):
    from scipy.fft import fft, rfft
    from scipy.signal import freqz

    length, channels = samples.shape
    spec = _vector([] if nfft is None else nfft, "Frequency specification", allow_empty=True).ravel()
    if spec.size > 1:
        if freq_range is not None or np.iscomplexobj(spec) or not np.isfinite(spec).all():
            raise ValueError("Explicit frequencies must be real and finite and omit the frequency range")
        frequencies, values = freqz(samples[:, :, None], worN=spec, fs=rate)
        return values.T.astype(_arithmetic_dtype(_is_single(samples), values), copy=False), frequencies, None, False

    count = max(256, 1 << (length - 1).bit_length()) if not spec.size else _integer(spec.item(), 1, "FFT length")
    complex_input = np.iscomplexobj(samples)
    if freq_range is None:
        freq_range = "twosided" if complex_input else "onesided"
    if count < length:
        complete = length // count * count
        folded = samples[:complete].reshape(-1, count, channels).sum(axis=0)
        folded[:length - complete] += samples[complete:]
        samples = folded

    one_sided = freq_range == "onesided"
    if one_sided and complex_input:
        raise ValueError("One-sided spectra require a real signal")
    values = rfft(samples, n=count, axis=0) if one_sided else fft(samples, n=count, axis=0)
    if freq_range == "centered":
        half = (count - 1) // 2
        values = np.roll(values, half, axis=0)
        bins = np.arange(-half, count - half)
    else:
        bins = np.arange(values.shape[0])
    return values, bins / count * rate, count, one_sided


def _spectral_power(values, weights, rate, count, one_sided, spectrum_type):
    if spectrum_type == "psd":
        scale = np.dot(weights, weights) * rate
    else:
        scale = np.sum(weights) ** 2
    if scale <= 0:
        raise ValueError("Window must have nonzero energy for PSD or nonzero sum for power")
    power = np.abs(values) ** 2 / scale
    if one_sided:
        power[1:(-1 if count % 2 == 0 else None)] *= 2
    return power


def periodogram(x, window=None, nfft=None, fs=None, freq_range=None, spectrum_type="psd"):
    """Return (spectrum, frequencies) from a single windowed periodogram.

    Matrix columns are independent signals. The default window is
    rectangular. Use an FFT length or an explicit frequency vector.
    Frequencies are in radians/sample or Hz with fs. Select 'onesided',
    'twosided' or 'centered' for the FFT grid. Use 'power' for the power
    spectrum instead of power spectral density.

    Example: p, f = periodogram(cos(linspace(0, 31.4, 100)), None, 256, 100)
    """
    _, values = _signal_channels(x)
    rate, freq_range, spectrum_type = _spectrum_options(fs, freq_range, spectrum_type)
    weights = np.ones(len(values)) if window is None or np.size(window) == 0 else _weights(window, len(values))
    dtype = _arithmetic_dtype(_is_single(values), values)
    weights = weights.astype(np.float32 if _is_single(values) else np.float64, copy=False)
    windowed = values.astype(dtype, copy=False) * weights[:, None]
    transform, frequencies, count, one_sided = _spectral_transform(windowed, nfft, rate, freq_range)
    power = _spectral_power(transform, weights, rate, count, one_sided, spectrum_type)
    return power, frequencies.reshape(-1, 1)


def spectrogram(x, window=None, noverlap=None, nfft=None, fs=None, freq_range=None,
                spectrum_type="psd", *, return_power=False):
    """Return (STFT, frequencies, times) for a vector of samples.

    A scalar window length selects Hamming weights. Supply a vector for
    custom weights or omit window for roughly eight segments. When both
    window and overlap are omitted the length is floor(len(x)/4.5), with
    a minimum of one. The default overlap is half the window.
    Frequencies are rows, times are columns, and segment centers are
    measured in sample units divided by fs (2*pi by default).
    Set return_power=True to include the scaled PSD or 'power' spectrum.

    Example: s, f, t = spectrogram(sin(linspace(0, 25, 128)), 32, 16, 128)
    """
    signal = _vector(x, "Signal")
    if not np.isfinite(signal).all():
        raise ValueError("Signal must be finite")
    rate, freq_range, spectrum_type = _spectrum_options(fs, freq_range, spectrum_type)
    overlap = None if noverlap is None or np.size(noverlap) == 0 else _integer(noverlap, 0, "Overlap")
    if window is None or np.size(window) == 0:
        length = max(1, 2 * signal.size // 9) if overlap is None else max(1, (signal.size + 7 * overlap) // 8)
        if length > signal.size:
            raise ValueError("Overlap must allow a complete window in the signal")
        weights = hamming(length).ravel()
    else:
        option = _vector(window, "Window")
        if option.size == 1:
            length = _integer(option.item(), 1, "Window length")
            if length > signal.size:
                raise ValueError("Window cannot be longer than the signal")
            weights = hamming(length).ravel()
        else:
            length = option.size
            weights = _weights(option, length)
    if length > signal.size:
        raise ValueError("Window cannot be longer than the signal")
    if overlap is None:
        overlap = length // 2
    if overlap >= length:
        raise ValueError("Overlap must be below the window length")
    stride = length - overlap
    dtype = _arithmetic_dtype(_is_single(signal), signal)
    weights = weights.astype(np.float32 if _is_single(signal) else np.float64, copy=False)
    frames = np.lib.stride_tricks.sliding_window_view(signal.astype(dtype, copy=False).ravel(), length)
    windowed = frames[::stride].T * weights[:, None]
    transform, frequencies, count, one_sided = _spectral_transform(windowed, nfft, rate, freq_range)
    times = (np.arange(windowed.shape[1]) * stride + length / 2) / rate
    outputs = transform, frequencies.reshape(-1, 1), times.reshape(1, -1)
    if return_power:
        return (*outputs, _spectral_power(transform, weights, rate, count, one_sided, spectrum_type))
    return outputs
