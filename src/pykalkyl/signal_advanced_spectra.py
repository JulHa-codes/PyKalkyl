"""Slepian sequences, multitaper spectra and unevenly sampled periodograms."""

from math import floor

import numpy as np

from .catalog import _integer
from .noise import _real_scalar
from .signal import _arithmetic_dtype, _is_single, _signal_channels, _vector
from .signal_analysis import _spectral_transform, _spectrum_options
from .signal_transforms import _real_signal


def dpss(seqLength, timeHalfBW, numSeq=None, *, return_concentration=False):
    """Return orthonormal Slepian sequences as columns in concentration order.

    Set return_concentration=True to also return the in-band energy ratios.

    Example: tapers, ratios = dpss(64, 3, 4, return_concentration=True)
    """
    from scipy.signal.windows import dpss as scipy_dpss

    samples = _integer(seqLength, 2, "Sequence length")
    width = _real_scalar(timeHalfBW, "Time-half-bandwidth product")
    if not 0 < width < samples / 2:
        raise ValueError("The time-half-bandwidth product must lie between zero and half the sequence length")
    count = max(1, floor(2 * width + .5)) if numSeq is None else _integer(numSeq, 1, "Taper count")
    if count > samples:
        raise ValueError("The taper count must not exceed the sequence length")
    windows, ratios = scipy_dpss(samples, width, Kmax=count, norm=2, return_ratios=True)
    return (windows.T, ratios[:, None]) if return_concentration else windows.T


def _adaptive_power(periodograms, ratios, variance):
    estimate = periodograms[:, :2].mean(axis=1, keepdims=True)
    eigenvalues = ratios[None, :, None]
    broadband = variance[None, None, :] * (1 - eigenvalues)
    for _ in range(100):
        denominator = eigenvalues * estimate + broadband
        weights = np.divide(estimate, denominator, out=np.zeros_like(periodograms), where=denominator > 0)**2 * eigenvalues
        normalization = weights.sum(axis=1, keepdims=True)
        updated = np.divide((weights * periodograms).sum(axis=1, keepdims=True), normalization,
                            out=np.zeros_like(estimate), where=normalization > 0)
        if np.allclose(updated, estimate, rtol=1e-8, atol=1e-14):
            return updated[:, 0]
        estimate = updated
    return estimate[:, 0]


def pmtm(x, nw=4, nfft=None, fs=None, freq_range=None, method="adapt", *, DropLastTaper=True, Tapers="dpss"):
    """Return frequency columns and multitaper PSDs for each signal channel.

    Use unity, eigenvalue or adaptive weights with Slepian tapers. For
    Tapers='sine', nw is the taper count and all tapers have equal weight.

    Example: pxx, f = pmtm(cos(linspace(0, 48, 128)), 3, 128)
    """
    _, samples = _signal_channels(x)
    length, channels = samples.shape
    if freq_range in ("unity", "eigen", "adapt"):
        method, freq_range = freq_range, None
    rate, freq_range, _ = _spectrum_options(fs, freq_range, "psd")
    if Tapers == "dpss":
        width = _real_scalar(nw, "Time-half-bandwidth product")
        count = max(1, floor(2 * width + .5) - int(bool(DropLastTaper)))
        tapers, ratios = dpss(length, width, count, return_concentration=True)
        ratios = np.clip(ratios.ravel(), 0, 1)
    elif Tapers == "sine":
        count = _integer(nw, 1, "Taper count")
        if count > length:
            raise ValueError("Sine taper count must not exceed signal length")
        sine = np.arange(1, length + 1)[:, None] * np.arange(1, count + 1)
        tapers = np.sqrt(2 / (length + 1)) * np.sin(np.pi * sine / (length + 1))
        ratios, method = np.ones(count), "unity"
    else:
        raise ValueError("Choose 'dpss' or 'sine' tapers")
    values = samples.astype(_arithmetic_dtype(_is_single(samples), samples), copy=False)
    tapered = (tapers[:, :, None] * values[:, None, :]).reshape(length, -1)
    spectra, frequencies, fft_count, one_sided = _spectral_transform(tapered, nfft, rate, freq_range)
    power = (abs(spectra)**2).reshape((-1, count, channels))
    if method == "unity":
        estimate = power.mean(axis=1)
    elif method == "eigen":
        estimate = np.average(power, weights=ratios, axis=1)
    elif method == "adapt":
        estimate = _adaptive_power(power, ratios, np.mean(abs(values)**2, axis=0))
    else:
        raise ValueError("Choose multitaper weights 'unity', 'eigen', or 'adapt'")
    estimate /= rate
    if one_sided:
        estimate[1:-1 if fft_count % 2 == 0 else None] *= 2
    return estimate.astype(values.real.dtype, copy=False), frequencies[:, None]


def plomb(x, t=None, f=None, ofac=4, spectrumtype="psd"):
    """Return a Lomb-Scargle periodogram for a real sampled signal vector.

    Supply monotone times, a uniform sample rate, or omit t for rad/sample.
    NaN samples are skipped. Choose a maximum frequency or an explicit grid,
    and PSD, power, or variance-normalized scaling.

    Example: p, f = plomb([0, 1, 0, -1, 0, 1, 0, -1], 4)
    """
    from scipy.signal import lombscargle

    if isinstance(f, str):
        spectrumtype, f = f, None
    if isinstance(ofac, str):
        spectrumtype, ofac = ofac, 4
    values = _real_signal(_vector(x, "Signal"), "Signal", finite=False).ravel()
    if np.any(np.isinf(values)):
        raise ValueError("Signal samples must be finite or NaN")
    if t is None or np.size(t) == 1:
        rate = 2 * np.pi if t is None else _real_scalar(np.asarray(t).item(), "Sample rate")
        if rate <= 0:
            raise ValueError("Sample rate must be positive")
        times = np.arange(len(values)) / rate
    else:
        times = _real_signal(_vector(t, "Sample times"), "Sample times").ravel()
        if times.size != values.size or times[0] < 0 or np.any(np.diff(times) <= 0):
            raise ValueError("Sample times must be nonnegative, strictly increasing and match the signal")
    present = ~np.isnan(values)
    values, times = values[present], times[present]
    if values.size < 3:
        raise ValueError("At least three valid observations are required")
    elapsed = float(times[-1] - times[0])
    spacing = elapsed / (len(times) - 1)
    spec = _real_signal(_vector([] if f is None else f, "Frequency", allow_empty=True), "Frequency").ravel()
    if spec.size < 2:
        upper = 1 / (2 * spacing) if not spec.size else spec.item()
        if upper <= 0:
            raise ValueError("Maximum frequency must be positive")
        interval = 1 / (_integer(ofac, 1, "Oversampling factor") * len(times) * spacing)
        frequencies = interval * np.arange(1, max(1, floor(upper / interval + .5)) + 1)
    else:
        frequencies = spec
    if np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
        raise ValueError("Evaluation frequencies must be positive and strictly increasing")
    centered = values - values.mean()
    power = lombscargle(times - times[0], centered, 2 * np.pi * frequencies)
    if spectrumtype == "psd":
        power *= 2 * spacing
    elif spectrumtype == "power":
        power *= 2 / len(values)
    elif spectrumtype == "normalized":
        variance = centered.var(ddof=1)
        power = power / variance if variance else np.zeros_like(power)
    else:
        raise ValueError("Choose 'psd', 'power' or 'normalized'")
    return power[:, None], frequencies[:, None]
