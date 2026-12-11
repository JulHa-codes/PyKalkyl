"""Framed spectral descriptors, streaming deltas and overload levels."""

import numpy as np

from .audio_features import _descriptor_input, _quotient, _range
from .catalog import _integer
from .noise import _real_scalar
from .signal import _signal_channels
from .signal_transforms import _real_signal


def _outputs(nargout, maximum=2):
    count = _integer(nargout, 1, "Output count")
    if count > maximum:
        raise ValueError(f"Request up to {maximum} outputs")
    return count


def _moments(order, x, f, window, overlap, fft_length, frequency_range, spectrum_type, nargout):
    count = _outputs(nargout, 2 if order == 2 else 3)
    values, bins = _descriptor_input(x, f, window, overlap, fft_length, frequency_range, spectrum_type)
    frequencies = bins[:, None, None]
    weight = values.sum(axis=0)
    centroid = _quotient((frequencies * values).sum(axis=0), weight)
    centered = frequencies - centroid
    spread = np.sqrt(_quotient((centered**2 * values).sum(axis=0), weight))
    if order == 2:
        result = (spread, centroid)
    else:
        normalized = np.divide(centered, spread, out=np.full_like(centered, np.nan), where=spread > 0)
        moment = _quotient((normalized**order * values).sum(axis=0), weight)
        result = (moment, spread, centroid)
    return result[0] if count == 1 else result[:count]


def spectralSpread(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                   Range=None, SpectrumType="power", nargout=1):
    """Return the weighted standard deviation of spectral frequency in hertz.

    Supply sampled audio and rate, or a numerical spectrum and its frequencies.
    Request nargout=2 for the centroid as well.

    Example: spectralSpread([1, 2, 1], [0, 100, 200], nargout=2)
    """
    return _moments(2, x, f, Window, OverlapLength, FFTLength, Range, SpectrumType, nargout)


def spectralSkewness(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                     Range=None, SpectrumType="power", nargout=1):
    """Calculate the third standardized moment of spectral frequencies.

    Optionally return the spread and centroid after the skewness.

    Example: spectralSkewness([1, 2, 1], [0, 100, 200])
    """
    return _moments(3, x, f, Window, OverlapLength, FFTLength, Range, SpectrumType, nargout)


def spectralKurtosis(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                     Range=None, SpectrumType="power", nargout=1):
    """Calculate the fourth standardized moment of spectral frequencies.

    This is ordinary kurtosis. Optional outputs add spread and centroid.

    Example: spectralKurtosis([1, 2, 1], [0, 100, 200])
    """
    return _moments(4, x, f, Window, OverlapLength, FFTLength, Range, SpectrumType, nargout)


def spectralCrest(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                  Range=None, SpectrumType="power", nargout=1):
    """Return maximum spectral value divided by average spectral value per frame.

    Optional outputs add the peak and mean.

    Example: spectralCrest([1, 4, 1], [0, 100, 200])
    """
    values, _ = _descriptor_input(x, f, Window, OverlapLength, FFTLength, Range, SpectrumType)
    count = _outputs(nargout, 3)
    peak, mean = values.max(axis=0), values.mean(axis=0)
    result = (_quotient(peak, mean), peak, mean)
    return result[0] if count == 1 else result[:count]


def spectralEntropy(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                    Range=None, SpectrumType="power"):
    """Return per-frame Shannon entropy normalized by the logarithm of the bin count.

    Supply a waveform with a sample rate or nonnegative spectra with a frequency vector.

    Example: spectralEntropy([1, 1, 1], [0, 100, 200])
    """
    from scipy.special import xlogy

    values, _ = _descriptor_input(x, f, Window, OverlapLength, FFTLength, Range, SpectrumType)
    total = values.sum(axis=0)
    probability = np.divide(values, total, out=np.zeros_like(values), where=total > 0)
    scale = np.log(len(values)) if len(values) > 1 else 1.
    return np.where(total > 0, -xlogy(probability, probability).sum(axis=0) / scale, np.nan)


def spectralSlope(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                  Range=None, SpectrumType="magnitude"):
    """Find the least-squares slope of spectral values against frequency.

    Example: spectralSlope([1, 2, 3], [0, 100, 200])
    """
    values, frequencies = _descriptor_input(x, f, Window, OverlapLength, FFTLength, Range, SpectrumType)
    centered = frequencies - frequencies.mean()
    denominator = centered @ centered
    if denominator == 0:
        return np.full(values.shape[1:], np.nan)
    return np.einsum("k,kfc->fc", centered, values) / denominator


def spectralDecrease(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                     Range=None, SpectrumType="magnitude"):
    """Measure spectral falloff relative to the first retained bin.

    Example: spectralDecrease([5, 3, 1], [0, 100, 200])
    """
    values, _ = _descriptor_input(x, f, Window, OverlapLength, FFTLength, Range, SpectrumType)
    offsets = np.arange(1, len(values))[:, None, None]
    return _quotient(((values[1:] - values[0]) / offsets).sum(axis=0), values[1:].sum(axis=0))


def spectralFlux(x, f, initialCondition=None, *, Window=None, OverlapLength=None, FFTLength=None,
                 Range=None, SpectrumType="power", NormType=2, nargout=1):
    """Measure the Lp change in spectral values from the preceding frame.

    An explicit spectrum may include a prior spectral frame for streaming.
    Request nargout=2 to return the last frame as state.

    Example: spectralFlux([[1, 3], [2, 2], [3, 1]], [0, 100, 200], nargout=2)
    """
    count = _outputs(nargout)
    norm = _real_scalar(NormType, "Norm type")
    if norm not in (1, 2):
        raise ValueError("Norm type must be 1 or 2")
    values, frequencies = _descriptor_input(x, f, Window, OverlapLength, FFTLength, None, SpectrumType)
    nyquist = _real_scalar(np.asarray(f).item(), "Sample rate") / 2 if np.size(f) == 1 else frequencies[-1]
    low, high = _range(Range, frequencies[0], nyquist)
    bins = (frequencies >= low) & (frequencies <= high)
    if not np.any(bins) or values.shape[1] == 0:
        raise ValueError("Supply at least one retained bin and one frame")
    previous = values[:, 0]
    if initialCondition is not None and np.size(initialCondition):
        if np.size(f) == 1:
            raise ValueError("Previous spectrum is supported for frequency-domain input")
        previous = _real_signal(initialCondition, "Previous spectrum")
        if previous.ndim == 1:
            previous = previous[:, None]
        if previous.shape != values[:, 0].shape or np.any(previous < 0):
            raise ValueError("Previous spectrum must match the spectral bins and channels")
    changes = np.diff(values[bins], axis=1, prepend=previous[bins, None, :])
    flux = np.linalg.vector_norm(changes, ord=norm, axis=0)
    return flux if count == 1 else (flux, values[:, -1].copy())


def audioDelta(x, deltaWindowLength=9, initialCondition=None, *, nargout=1):
    """Compute delayed least-squares slopes along the first array dimension.

    The causal FIR uses zero initial state by default. Request nargout=2
    to continue the filter in a later call.

    Example: audioDelta([[1], [2], [3], [4]], 3, nargout=2)
    """
    from scipy.signal import lfilter

    data = _real_signal(x, "Audio features")
    if not data.ndim or data.size == 0:
        raise ValueError("Supply a nonempty time-by-feature array")
    width = _integer(deltaWindowLength, 3, "Delta window length")
    if width % 2 == 0:
        raise ValueError("Delta window length must be odd")
    count = _outputs(nargout)
    half = width // 2
    coefficients = np.arange(half, -half - 1, -1, dtype=data.dtype)
    coefficients /= coefficients @ coefficients
    state_shape = (width - 1, *data.shape[1:])
    state = np.zeros(state_shape, dtype=data.dtype)
    if initialCondition is not None and np.size(initialCondition):
        state = _real_signal(initialCondition, "Filter state").astype(data.dtype, copy=False)
        if state.shape != state_shape:
            raise ValueError("Filter state must match the feature dimensions and window length")
    result, final = lfilter(coefficients, np.ones(1, dtype=data.dtype), data, axis=0, zi=state)
    return result if count == 1 else (result, final)


def dBov(audioIn, *, ClippingMagnitude=1, nargout=1):
    """Return RMS signal level in dB relative to a given overload amplitude.

    Request nargout=2 for peak level in dB. Columns are independent channels.

    Example: dBov([0, .5, 0, -.5], nargout=2)
    """
    _, channels = _signal_channels(audioIn)
    magnitude = abs(_real_signal(channels, "Audio"))
    reference = _real_scalar(ClippingMagnitude, "Clipping magnitude")
    if reference <= 0:
        raise ValueError("Clipping magnitude must be positive")
    count = _outputs(nargout)
    peak = magnitude.max(axis=0, keepdims=True)
    normalized = np.divide(magnitude, peak, out=np.zeros_like(magnitude), where=peak > 0)
    with np.errstate(divide="ignore"):
        peak_db = 20 * (np.log10(peak) - np.log10(reference))
        mean_db = peak_db + 10 * np.log10(np.mean(normalized**2, axis=0, keepdims=True))
    return mean_db if count == 1 else (mean_db, peak_db)
