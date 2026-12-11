"""Cross-spectra, time-frequency transforms and spectral measurements."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_single, _numeric, _signal_channels, _vector, hamming, hann
from .signal_analysis import _spectral_transform, _spectrum_options, _weights, periodogram
from .signal_filters import _restore_samples, _sample_axis


def _absent(value):
    return value is None or np.size(value) == 0


def _frames(values, length, stride):
    return np.lib.stride_tricks.sliding_window_view(values, length, axis=0)[::stride].transpose(2, 0, 1)


def _welch_pair(x, y, window, noverlap, nfft, fs, freq_range, mimo):
    _, left = _signal_channels(x)
    _, right = _signal_channels(y)
    if len(left) != len(right):
        raise ValueError("Signals must have the same sample count")
    options = [window, noverlap, nfft, fs, freq_range]
    for index, option in enumerate(options):
        if isinstance(option, str) and option == "mimo":
            mimo = True
            options[index] = None
    window, noverlap, nfft, fs, freq_range = options
    a, b = left.shape[1], right.shape[1]
    mimo = mimo or (a > 1 and b > 1 and a != b)
    overlap = None if _absent(noverlap) else _integer(noverlap, 0, "Overlap")
    if _absent(window):
        length = max(1, 2 * len(left) // 9) if overlap is None else (len(left) + 7 * overlap) // 8
        if not 1 <= length <= len(left):
            raise ValueError("Overlap must allow a complete window in the signal")
        weights = hamming(length).ravel()
    else:
        window = _vector(window, "Window")
        if window.size == 1:
            length = _integer(window.item(), 1, "Window length")
            if length > len(left):
                raise ValueError("Window cannot exceed the signal length")
            weights = hamming(length).ravel()
        else:
            length = window.size
            weights = _weights(window, length)
    overlap = length // 2 if overlap is None else overlap
    if length > len(left) or overlap >= length:
        raise ValueError("Window and overlap must allow a complete segment")
    rate, freq_range, _ = _spectrum_options(fs, freq_range, "psd")
    dtype = _arithmetic_dtype(_is_single(left) or _is_single(right), left, right)
    values = np.column_stack((left.astype(dtype, copy=False), right.astype(dtype, copy=False)))
    weights = np.array(weights, dtype=np.float64, copy=True)
    weights /= np.max(np.abs(weights))
    weights = weights.astype(values.real.dtype, copy=False)
    framed = _frames(values, length, length - overlap) * weights[:, None, None]
    spectra, frequencies, count, sided = _spectral_transform(framed.reshape(length, -1), nfft, rate, freq_range)
    spectra = spectra.reshape(len(frequencies), -1, a + b)
    scale = np.full(len(frequencies), 1 / (rate * np.dot(weights, weights)), dtype=values.real.dtype)
    if sided:
        scale[1:(-1 if count % 2 == 0 else None)] *= 2
    return spectra[..., :a], spectra[..., a:], frequencies[:, None], scale, mimo


def _cross_spectra(left, right, mimo):
    if mimo:
        return np.einsum("fsi,fsj->fij", left, np.conj(right)) / left.shape[1]
    return np.mean(left * np.conj(right), axis=1)


def _ratio(numerator, denominator):
    with np.errstate(divide="ignore", invalid="ignore"):
        return numerator / denominator


def cpsd(x, y, window=None, noverlap=None, nfft=None, fs=None, freq_range=None, *, mimo=False):
    """Estimate cross-power spectral density using Welch averaging.

    Return (Pxy, f) with Pxy defined as the mean of X times conjugate(Y)
    per frequency. Signals of the same length can be vectors or column
    matrices. A scalar window length selects Hamming weights. Choose an
    FFT length or explicit frequencies. Use 'onesided', 'twosided' or
    'centered' and supply fs for hertz. Use mimo=True for all channel pairs.

    Example: p, f = cpsd([1, 2, 3, 4], [2, 4, 6, 8], 2, 1, 4)
    """
    left, right, frequencies, scale, mimo = _welch_pair(x, y, window, noverlap, nfft, fs, freq_range, mimo)
    results = _cross_spectra(left, right, mimo)
    return results * scale.reshape((-1,) + (1,) * (results.ndim - 1)), frequencies


def mscohere(x, y, window=None, noverlap=None, nfft=None, fs=None, freq_range=None, *, mimo=False):
    """Estimate magnitude-squared coherence and return (coherence, frequencies).

    Use the same segment and frequency options as cpsd. The default is
    column-wise coherence for matching channel counts, or joint coherence
    for matrices with different channel counts. Use mimo=True to request
    joint coherence using all input channels. Zero-power bins give NaN.

    Example: c, f = mscohere([1, 2, 3, 4], [2, 4, 6, 8], 2, 1, 4)
    """
    left, right, frequencies, _, mimo = _welch_pair(x, y, window, noverlap, nfft, fs, freq_range, mimo)
    yy = np.mean(np.abs(right) ** 2, axis=1)
    xy = _cross_spectra(left, right, mimo)
    if mimo:
        xx = _cross_spectra(left, left, True)
        response = np.linalg.pinv(xx, hermitian=True) @ xy
        estimate = _ratio(np.sum((np.conj(xy) * response).real, axis=1), yy)
    else:
        xx = np.mean(np.abs(left) ** 2, axis=1)
        estimate = _ratio(np.abs(xy) ** 2, xx * yy)
    return np.clip(estimate, 0, 1), frequencies


def tfestimate(x, y, window=None, noverlap=None, nfft=None, fs=None, freq_range=None, *,
               Estimator="H1", mimo=False):
    """Estimate the input-to-output transfer function using Welch spectra.

    Return (response, frequencies). Use the same segment and frequency
    options as cpsd. Choose H1 for noise uncorrelated with the input or H2
    for noise uncorrelated with the output. MIMO results are indexed by
    frequency, output and input. MIMO H2 requires equal channel counts.

    Example: h, f = tfestimate([1, 2, 3, 4], [2, 4, 6, 8], 2, 1, 4)
    """
    if Estimator not in ("H1", "H2"):
        raise ValueError("Estimator must be 'H1' or 'H2'")
    left, right, frequencies, _, mimo = _welch_pair(x, y, window, noverlap, nfft, fs, freq_range, mimo)
    if mimo:
        if Estimator == "H2":
            if left.shape[2] != right.shape[2]:
                raise ValueError("MIMO H2 requires equal input and output channel counts")
            xy = _cross_spectra(left, right, True)
            estimate = _cross_spectra(right, right, True) @ np.linalg.pinv(xy)
        else:
            yx = _cross_spectra(right, left, True)
            estimate = yx @ np.linalg.pinv(_cross_spectra(left, left, True), hermitian=True)
    elif Estimator == "H2":
        estimate = _ratio(np.mean(np.abs(right) ** 2, axis=1), _cross_spectra(left, right, False))
    else:
        estimate = _ratio(_cross_spectra(right, left, False), np.mean(np.abs(left) ** 2, axis=1))
    return estimate, frequencies


def _time_frequency_options(fs, window, overlap, count, frequency_range, time_dimension):
    sample_rate = 1 if fs is None else _real_scalar(fs, "Sample rate")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")
    if _absent(window):
        weights = hann(128, "periodic").ravel()
    else:
        weights = _vector(window, "Window").ravel()
        weights = _weights(weights, weights.size)
    length = len(weights)
    if length < 2:
        raise ValueError("Window must contain at least two samples")
    overlap = 3 * length // 4 if _absent(overlap) else _integer(overlap, 0, "OverlapLength")
    if overlap >= length:
        raise ValueError("OverlapLength must be smaller than the window length")
    count = max(128, length) if _absent(count) else _integer(count, length, "FFTLength")
    if frequency_range not in ("centered", "twosided", "onesided"):
        raise ValueError("FrequencyRange must be 'centered', 'twosided', or 'onesided'")
    if time_dimension not in ("downrows", "acrosscolumns"):
        raise ValueError("Time dimension must be 'downrows' or 'acrosscolumns'")
    return weights, length - overlap, count, sample_rate


def stft(x, Fs=None, *, Window=None, OverlapLength=None, FFTLength=None,
         FrequencyRange="centered", OutputTimeDimension="acrosscolumns"):
    """Return (STFT, frequencies, times) of vectors or column-channel signals.

    The default is a 128-sample periodic Hann window and 75% overlap.
    Only complete frames are transformed, using an unscaled FFT. Supply
    Fs for frequencies in hertz and times in seconds. Otherwise frequencies
    are in radians per sample and times are in samples. The nominal FFT
    length is 128 or the window length if longer. Frequencies are rows
    unless OutputTimeDimension='downrows'. Channels occupy the third axis.

    Example: s, f, t = stft([1, 2, 3, 4], Window=[1, 1], OverlapLength=1, FFTLength=4)
    """
    _, samples = _signal_channels(x)
    weights, stride, count, rate = _time_frequency_options(
        Fs, Window, OverlapLength, FFTLength, FrequencyRange, OutputTimeDimension)
    if len(samples) < len(weights):
        raise ValueError("Signal must contain a complete STFT window")
    dtype = _arithmetic_dtype(_is_single(samples), samples)
    samples = samples.astype(dtype, copy=False)
    framed = _frames(samples, len(weights), stride) * weights.astype(samples.real.dtype)[:, None, None]
    freq_scale = 2 * np.pi if Fs is None else rate
    transform, frequencies, _, _ = _spectral_transform(framed.reshape(len(weights), -1), count,
                                                        freq_scale, FrequencyRange)
    shape = (len(frequencies), framed.shape[1])
    if samples.shape[1] > 1:
        shape += (samples.shape[1],)
    transform = transform.reshape(shape)
    if OutputTimeDimension == "downrows":
        transform = np.swapaxes(transform, 0, 1)
    centers = (np.arange(framed.shape[1]) * stride + len(weights) / 2) / rate
    return transform, frequencies[:, None], centers[None, :]


def istft(s, Fs=None, *, Window=None, OverlapLength=None, FFTLength=None,
          FrequencyRange="centered", InputTimeDimension="acrosscolumns",
          Method="wola", ConjugateSymmetric=False):
    """Return (samples, times) reconstructed from an STFT by overlap-add.

    Match the window, overlap, FFT length, frequency range and time
    dimension used by stft. Method='wola' uses an additional synthesis
    window and Method='ola' overlap-adds the inverse FFT directly.
    Normalize by the sum of overlapping window weights. Set samples
    with zero summed weight to zero. Set ConjugateSymmetric=True for
    real-valued reconstruction from a conjugate-symmetric full spectrum.

    Example: x, t = istft(stft([1, 2, 3, 4], Window=[1, 1], OverlapLength=1, FFTLength=4)[0], Window=[1, 1], OverlapLength=1, FFTLength=4)
    """
    from scipy.fft import ifft, irfft

    weights, stride, count, rate = _time_frequency_options(
        Fs, Window, OverlapLength, FFTLength, FrequencyRange, InputTimeDimension)
    if Method not in ("wola", "ola"):
        raise ValueError("Method must be 'wola' or 'ola'")
    values = _numeric(s, "STFT")
    if values.ndim not in (2, 3) or not values.size or not np.isfinite(values).all():
        raise ValueError("Supply a finite frequency-by-time array with optional channels")
    if InputTimeDimension == "downrows":
        values = np.swapaxes(values, 0, 1)
    if values.ndim == 2:
        values = values[:, :, None]
    values = values.astype(_arithmetic_dtype(_is_single(values), 1j), copy=False)
    if FrequencyRange == "onesided":
        if values.shape[0] != count // 2 + 1:
            raise ValueError("One-sided STFT row count must be floor(FFTLength/2) + 1")
        frames = irfft(values, n=count, axis=0)
    else:
        if values.shape[0] != count:
            raise ValueError("STFT frequency bin count must match FFTLength")
        if FrequencyRange == "centered":
            values = np.roll(values, -((count - 1) // 2), axis=0)
        frames = ifft(values, axis=0)
        if ConjugateSymmetric:
            frames = frames.real
    frames = frames[:len(weights)]
    weights = weights.astype(frames.real.dtype)
    synthesis = weights if Method == "wola" else np.ones_like(weights)
    normalization = weights * synthesis
    samples = (frames.shape[1] - 1) * stride + len(weights)
    result = np.zeros((samples, frames.shape[2]), dtype=frames.dtype)
    norm = np.zeros(samples, dtype=weights.dtype)
    for step, frame in enumerate(frames.transpose(1, 0, 2)):
        segment = slice(step * stride, step * stride + len(weights))
        result[segment] += synthesis[:, None] * frame
        norm[segment] += normalization
    nonzero = norm != 0
    np.divide(result, norm[:, None], out=result, where=nonzero[:, None])
    result[~nonzero] = 0
    return result, (np.arange(samples) / rate)[:, None]


def goertzel(data, findx=None, dim=None):
    """Evaluate the DTFT at specified one-based, possibly fractional bin indices.

    Indices can be negative or above the signal length and are reduced
    modulo that length after converting to a zero-based bin. By default
    return all DFT bins using an FFT. Fractional bins use polynomial
    evaluation. Select a 1-based dimension or use the first nonsingleton.

    Example: goertzel([1, 2, 3, 4], [1, 2.5])
    """
    from scipy.fft import fft
    from scipy.signal import freqz

    original, working, axis = _sample_axis(data, dim)
    dtype = _arithmetic_dtype(_is_single(working), working)
    working = working.astype(dtype, copy=False)
    lookup = None if _absent(findx) else _vector(findx, "Frequency indices").ravel()
    if not np.isfinite(working).all():
        raise ValueError("Data must be finite")
    size = working.shape[axis]
    if lookup is None:
        result = fft(working, axis=axis) if size else working.astype(_arithmetic_dtype(_is_single(working), 1j))
    else:
        if np.iscomplexobj(lookup) or not np.isfinite(lookup).all() or size == 0:
            raise ValueError("Supply real finite indices and a nonempty transform dimension")
        bins = np.remainder(lookup.astype(float) - 1, size)
        if np.all(bins == np.trunc(bins)):
            result = np.take(fft(working, axis=axis), bins.astype(np.intp), axis=axis)
        else:
            samples = np.moveaxis(working, axis, 0)
            _, evaluated = freqz(samples[..., None], worN=bins / size, fs=1.0)
            evaluated = evaluated.astype(_arithmetic_dtype(_is_single(working), 1j), copy=False)
            result = np.moveaxis(evaluated, -1, axis)
    return _restore_samples(result, original, axis)


def bandpower(x, Fs=None, freqRange=None, mode=None):
    """Return average signal power or integrate PSD values over frequency.

    With one input, use mean square magnitude by channel. The (x, Fs,
    freqRange) syntax uses a Hamming periodogram to estimate band power.
    For (pxx, f, 'psd') or (pxx, f, freqRange, 'psd'), supply a linear
    PSD on a uniformly spaced increasing grid. Bounds map to the nearest
    available frequency bins.

    Example: p = bandpower([1, -1, 1, -1])
    """
    _, channels = _signal_channels(x)
    if isinstance(freqRange, str) and mode is None:
        freqRange, mode = None, freqRange
    if mode is None and Fs is None and freqRange is None:
        dtype = _arithmetic_dtype(_is_single(channels), channels)
        power = np.mean(np.abs(channels.astype(dtype)) ** 2, axis=0)
    else:
        if mode == "psd":
            points = _vector(Fs, "Frequencies").ravel()
            if (np.iscomplexobj(points) or not np.isfinite(points).all() or len(points) != len(channels)
                    or len(points) < 2 or np.iscomplexobj(channels) or np.any(channels < 0)):
                raise ValueError("PSD requires nonnegative real values on a matching frequency grid")
            differences = np.diff(points.astype(float))
            width = (float(points[-1]) - float(points[0])) / (len(points) - 1)
            tolerance = 1e-5 if _is_single(points) else 1e-8
            if (not np.isfinite(width) or width <= 0 or np.any(differences <= 0)
                    or not np.allclose(differences, width, atol=0, rtol=tolerance)):
                raise ValueError("PSD frequencies must be uniformly spaced and increasing")
        elif mode is None and Fs is not None and freqRange is not None:
            rate = _real_scalar(Fs, "Sample rate")
            sample_count = len(channels)
            if sample_count < 2 or rate <= 0:
                raise ValueError("Band power requires at least two samples and a positive sample rate")
            frequency_range = "centered" if np.iscomplexobj(channels) else "onesided"
            channels, grid = periodogram(channels, hamming(sample_count), sample_count, rate, frequency_range)
            points = grid.ravel()
            width = rate / sample_count
        else:
            raise ValueError("Supply a frequency band and sample rate or a PSD frequency grid")
        if freqRange is not None:
            band = _vector(freqRange, "Frequency band").ravel()
            if band.size != 2 or np.iscomplexobj(band) or not np.isfinite(band).all() or band[0] > band[1]:
                raise ValueError("Frequency band must contain two ordered real endpoints")
            first, last = (np.argmin(np.abs(points - point)) for point in band)
            channels = channels[first:last + 1]
        power = channels.astype(np.float32 if _is_single(channels) else np.float64, copy=False).sum(axis=0) * width
    return power[0] if power.size == 1 else power.reshape(1, -1)


def grpdelay(b, a=1, n=512, range_or_fs=None, fs=None):
    """Compute the group delay of a digital filter given transfer coefficients.

    Return (delay in samples, frequencies). Use 'whole' for the full unit
    circle. Supply a sample rate for frequencies in hertz. When n is a
    vector of evaluation frequencies, return just the delay at those points.

    Example: g, f = grpdelay([1, 2, 1], 1, 32)
    """
    from scipy.signal import group_delay

    b = _vector(b, "Numerator").ravel()
    a = _vector(a, "Denominator").ravel()
    if not (np.isfinite(b).all() and np.isfinite(a).all()) or a[0] == 0:
        raise ValueError("Filter coefficients must be finite with nonzero a[0]")
    whole = isinstance(range_or_fs, str)
    if whole and range_or_fs != "whole":
        raise ValueError("Frequency range must be 'whole'")
    if range_or_fs is not None and not whole:
        if fs is not None:
            raise ValueError("Supply only one sample rate")
        fs = range_or_fs
    rate = 2 * np.pi if fs is None else _real_scalar(fs, "Sample rate")
    if rate <= 0:
        raise ValueError("Sample rate must be positive")
    points = _vector(n, "Frequency count or vector", allow_empty=True)
    if points.size > 1:
        if whole or np.iscomplexobj(points) or not np.isfinite(points).all():
            raise ValueError("Supply real finite frequencies without 'whole'")
        return group_delay((b, a), w=points.ravel(), fs=rate)[1].reshape(points.shape)
    count = 512 if points.size == 0 else _integer(points.item(), 1, "Frequency count")
    frequencies, delay = group_delay((b, a), w=count, whole=whole, fs=rate)
    return delay[:, None], frequencies[:, None]
