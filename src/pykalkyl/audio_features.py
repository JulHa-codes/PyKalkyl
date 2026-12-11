"""Framed audio spectra, mel filter banks and spectral descriptors."""

from math import floor

import numpy as np

from .audio_scales import hz2mel, mel2hz
from .bit_conversions import _flag
from .catalog import _integer
from .noise import _real_scalar
from .signal import _numeric, _signal_channels, _vector, hamming
from .signal_transforms import _real_signal


def _positive_rate(fs):
    rate = _real_scalar(fs, "Sample rate")
    if rate <= 0:
        raise ValueError("Sample rate must be positive")
    return rate


def _spectral_frames(x, fs, window, overlap, fft_length, tapered):
    from scipy.fft import rfft

    _, values = _signal_channels(x)
    data = _real_signal(values, "Audio signal")
    default_length = min(len(data), max(1, floor(.03 * fs + .5)))
    if window is None:
        weights = hamming(default_length, "periodic").ravel() if tapered else np.ones(default_length)
    else:
        weights = _real_signal(_vector(window, "Window"), "Window").ravel()
    length = len(weights)
    shared = min(length - 1, floor(.02 * fs + .5)) if overlap is None else _integer(overlap, 0, "Overlap length")
    if length > len(data) or shared >= length or not np.any(weights):
        raise ValueError("Supply a nonzero analysis window with valid size and overlap")
    transforms = length if fft_length is None else _integer(fft_length, length, "FFT length")
    hop = length - shared
    frames = np.lib.stride_tricks.sliding_window_view(data, length, axis=0)[::hop]
    weighted = frames * weights.astype(data.dtype, copy=False)
    spectrum = rfft(weighted, n=transforms, axis=-1).transpose(2, 0, 1)
    frequencies = np.fft.rfftfreq(transforms, 1 / fs)
    starts = np.arange(len(frames)) * hop
    return spectrum, frequencies, starts, weights, frames


def _range(option, lower, upper):
    if option is None:
        return lower, upper
    bounds = _real_signal(_vector(option, "Frequency range"), "Frequency range").ravel()
    if bounds.size != 2 or not lower <= bounds[0] < bounds[1] <= upper:
        raise ValueError("Frequency range must lie within the available frequencies")
    return bounds


def _triangles(frequencies, edges, normalization):
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    x = frequencies[None, :]
    response = np.maximum(0, np.minimum((x - lower[:, None]) / (center - lower)[:, None],
                                         (upper[:, None] - x) / (upper - center)[:, None]))
    if normalization == "bandwidth":
        return response / (upper - lower)[:, None]
    if normalization == "area":
        return response * (2 / (upper - lower))[:, None]
    if normalization != "none":
        raise ValueError("Choose filter bank normalization 'bandwidth', 'area', or 'none'")
    return response


def _spectral_values(spectrum, scaling):
    if scaling == "power":
        return abs(spectrum)**2
    if scaling == "magnitude":
        return abs(spectrum)
    raise ValueError("SpectrumType must be 'power' or 'magnitude'")


def _drop_single_channel(values):
    return values[..., 0] if values.shape[-1] == 1 else values


def melSpectrogram(audioIn, fs, *, Window=None, OverlapLength=None, FFTLength=None, NumBands=32,
                   FrequencyRange=None, SpectrumType="power", WindowNormalization=True,
                   FilterBankNormalization="bandwidth", MelStyle="oshaughnessy", ApplyLog=False,
                   return_axes=False):
    """Compute a time-frequency array using triangular mel-spaced filters.

    Return mel bands by frames by channels. With return_axes, also return
    filter-center frequencies and frame-center times.

    Example: s, f, t = melSpectrogram(cos(linspace(0, 75, 400)), 1000, NumBands=8, return_axes=True)
    """
    rate = _positive_rate(fs)
    count = _integer(NumBands, 1, "Number of bands")
    spectrum, frequencies, starts, weights, _ = _spectral_frames(audioIn, rate, Window, OverlapLength, FFTLength, True)
    power = _spectral_values(spectrum, SpectrumType)
    if _flag(WindowNormalization, "WindowNormalization"):
        divisor = np.dot(weights, weights) if SpectrumType == "power" else np.sum(weights)
        if divisor <= 0:
            raise ValueError("Window normalization requires positive gain")
        power /= divisor
    interval = hz2mel(_range(FrequencyRange, 0, rate / 2), MelStyle=MelStyle)
    edges = mel2hz(np.linspace(*interval, count + 2), MelStyle=MelStyle)
    bank = _triangles(frequencies, edges, FilterBankNormalization)
    result = np.einsum("bk,kfc->bfc", bank, power, optimize=True)
    if _flag(ApplyLog, "ApplyLog"):
        with np.errstate(divide="ignore"):
            result = np.log10(result)
    result = _drop_single_channel(result.astype(power.dtype, copy=False))
    if _flag(return_axes, "return_axes"):
        return result, edges[1:-1, None], ((starts + len(weights) / 2) / rate)[:, None]
    return result


def _default_mfcc_edges(rate):
    linear = 133.33333333333333 + 66.66666666666667 * np.arange(13)
    edges = np.r_[linear, linear[-1] * 1.0711703 ** np.arange(1, 30)]
    return edges[edges <= rate / 2]


def _delta(values, length):
    width = length // 2
    weights = np.arange(-width, width + 1, dtype=values.dtype)
    data = np.pad(values, ((width, width), (0, 0), (0, 0)), mode="edge")
    frames = np.lib.stride_tricks.sliding_window_view(data, length, axis=0)
    return (frames @ weights) / (weights @ weights)


def mfcc(audioIn, fs, *, Window=None, OverlapLength=None, NumCoeffs=13, BandEdges=None,
         FFTLength=None, Rectification="log", DeltaWindowLength=9, LogEnergy="append", nargout=1):
    """Compute mel-frequency cepstral coefficients frame by frame.

    Accepts a real waveform or a complex unshifted STFT. Request up to
    four outputs to add deltas, delta-deltas and 1-based frame-end locations.

    Example: coeffs = mfcc(cos(linspace(0, 200, 1024)), 16000)
    """
    from scipy.fft import dct

    rate = _positive_rate(fs)
    count = _integer(NumCoeffs, 1, "Number of coefficients")
    outputs = _integer(nargout, 1, "Output count")
    delta_width = _integer(DeltaWindowLength, 3, "Delta window length")
    if (outputs > 4 or delta_width % 2 == 0 or Rectification not in ("log", "cubic-root")
            or not isinstance(LogEnergy, str) or LogEnergy.casefold() not in ("append", "replace", "ignore")):
        raise ValueError("Use valid coefficient, log-energy, rectification and delta settings")
    if BandEdges is None:
        edges = _default_mfcc_edges(rate)
    else:
        edges = _real_signal(_vector(BandEdges, "Mel band edges"), "Mel band edges").ravel()
    if not 4 <= len(edges) <= 160 or count > len(edges) - 2 or not np.all(np.diff(edges) > 0) or not 0 <= edges[0] < edges[-1] <= rate / 2:
        raise ValueError("The mel edges must define enough increasing bands within Nyquist for NumCoeffs")

    audio = _numeric(audioIn, "Audio input")
    if np.iscomplexobj(audio):
        if audio.ndim not in (2, 3) or not audio.size or not np.all(np.isfinite(audio)):
            raise ValueError("Supply a finite DFT-by-frame complex array")
        if audio.ndim == 2:
            audio = audio[..., None]
        samples = audio.shape[0]
        f = np.fft.rfftfreq(samples, 1 / rate)
        spectrum = audio[:len(f)]
        energy = np.sum(abs(audio)**2, axis=0) / samples
        locations = np.arange(1, audio.shape[1] + 1)
    else:
        spectrum, f, starts, weights, frames = _spectral_frames(audio, rate, Window, OverlapLength, FFTLength, True)
        energy = np.sum(frames * frames, axis=-1)
        locations = starts + len(weights)
    power = abs(spectrum)**2
    bank = _triangles(f, edges, "area")
    bands = np.einsum("bk,kfc->fbc", bank, power, optimize=True).astype(power.dtype, copy=False)
    finfo = np.finfo(bands.dtype)
    if Rectification == "log":
        # Prevent roundoff at spectral nulls from dominating the cepstrum.
        floor_power = np.maximum(finfo.tiny, finfo.eps * bands.max(axis=1, keepdims=True))
        rectified = np.log(np.maximum(bands, floor_power))
    else:
        rectified = np.cbrt(bands)
    cepstrum = dct(rectified, type=2, norm="ortho", axis=1)[:, :count]
    log_energy = LogEnergy.casefold()
    if log_energy != "ignore":
        measured = np.log(np.maximum(energy, finfo.tiny))[:, None, :]
        first = 1 if log_energy == "replace" else 0
        cepstrum = np.concatenate((measured, cepstrum[:, first:]), axis=1)
    result = _drop_single_channel(cepstrum)
    if outputs == 1:
        return result
    delta = _delta(cepstrum, delta_width)
    if outputs == 2:
        return result, _drop_single_channel(delta)
    dd = _drop_single_channel(_delta(delta, delta_width))
    return (result, _drop_single_channel(delta), dd, locations[:, None])[:outputs]


def _descriptor_input(x, f, window, overlap, fft_length, frequency_range, spectrum_type):
    if np.size(f) == 1:
        fs = _positive_rate(np.asarray(f).item())
        spectrum, frequencies, _, _, _ = _spectral_frames(x, fs, window, overlap, fft_length, False)
        spectra = _spectral_values(spectrum, spectrum_type)
        low, high = _range(frequency_range, 0, fs / 2)
    else:
        frequencies = _real_signal(_vector(f, "Frequencies"), "Frequencies").ravel()
        spectra = _real_signal(x, "Spectrum")
        if (frequencies.size < 2 or frequencies[0] < 0 or np.any(np.diff(frequencies) <= 0)
                or spectra.ndim not in (1, 2, 3) or spectra.shape[0] != len(frequencies) or np.any(spectra < 0)):
            raise ValueError("Supply nonnegative spectra by frequency and a matching increasing frequency vector")
        spectra = spectra.reshape((*spectra.shape, *((1,) * (3 - spectra.ndim))))
        low, high = _range(frequency_range, frequencies[0], frequencies[-1])
    selected = (frequencies >= low) & (frequencies <= high)
    if not np.any(selected):
        raise ValueError("The frequency range contains no measured spectral bins")
    return spectra[selected], frequencies[selected]


def _quotient(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(denominator.shape, np.nan), where=denominator > 0)


def spectralCentroid(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                     FrequencyRange=None, SpectrumType="power"):
    """Return the power- or magnitude-weighted frequency centroid per frame.

    Supply sampled audio and a rate or a nonnegative spectrum and its grid.

    Example: centroid = spectralCentroid([0, 2, 0], [0, 200, 400])
    """
    values, frequencies = _descriptor_input(x, f, Window, OverlapLength, FFTLength, FrequencyRange, SpectrumType)
    result = _quotient(np.einsum("k,kfc->fc", frequencies, values), values.sum(axis=0))
    return result


def spectralRolloffPoint(x, f, *, Threshold=.95, Window=None, OverlapLength=None, FFTLength=None,
                        FrequencyRange=None, SpectrumType="power"):
    """Find the lowest bin containing the specified cumulative power fraction.

    Supports sampled audio and numerical spectra. Rolloff is in hertz.

    Example: r = spectralRolloffPoint([1, 5, 1], [0, 200, 400], Threshold=.8)
    """
    threshold = _real_scalar(Threshold, "Rolloff fraction")
    if not 0 < threshold < 1:
        raise ValueError("Threshold must lie between 0 and 1")
    values, frequencies = _descriptor_input(x, f, Window, OverlapLength, FFTLength, FrequencyRange, SpectrumType)
    cumulative = values.cumsum(axis=0)
    total = cumulative[-1]
    index = np.argmax(cumulative >= threshold * total, axis=0)
    return np.where(total > 0, frequencies[index], np.nan)


def spectralFlatness(x, f, *, Window=None, OverlapLength=None, FFTLength=None,
                     FrequencyRange=None, SpectrumType="power", return_means=False):
    """Return the geometric-to-arithmetic mean ratio of each spectrum.

    Optionally return both means after the flatness ratio. Supply audio
    with its sample rate or explicit frequency-domain magnitudes or power.

    Example: flatness, arithmetic, geometric = spectralFlatness([1, 4, 1], [0, 200, 400], return_means=True)
    """
    values, _ = _descriptor_input(x, f, Window, OverlapLength, FFTLength, FrequencyRange, SpectrumType)
    arithmetic = values.mean(axis=0)
    with np.errstate(divide="ignore"):
        geometric = np.exp(np.log(values).mean(axis=0))
    flatness = _quotient(geometric, arithmetic)
    return (flatness, arithmetic, geometric) if return_means else flatness
