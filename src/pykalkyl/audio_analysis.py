"""Audio bandwidth, loudness, signal quality and sample-rate conversion."""

from math import gcd

import numpy as np

from .audio_descriptors import _outputs
from .bit_conversions import _flag
from .catalog import _integer
from .noise import _real_scalar
from .signal_transforms import _real_signal


_SAMPLE_RATES = {8000, 16000, 32000, 11025, 22050, 44100, 88200, 176400, 352800, 705600,
                 12000, 24000, 48000, 96000, 192000, 384000, 768000}


def _nonnegative(value, label, *, positive=False):
    values = np.asarray(value)
    if values.dtype.kind not in "uif" or not np.isfinite(values).all():
        raise ValueError(f"{label} must contain finite real values")
    if np.any(values <= 0 if positive else values < 0):
        raise ValueError(f"{label} must contain {'positive' if positive else 'nonnegative'} values")
    return values.astype(np.float32 if values.dtype == np.float32 else np.float64, copy=False)


def bw2octavebw(CutoffFrequencies, *, SampleRate=None, nargout=1):
    """Convert pairs of band cutoffs to octave widths and optional center frequencies.

    Use a two-row matrix for multiple bands. nargout=2 adds analog geometric
    centers. nargout=3 additionally returns bilinear-warped digital centers.

    Example: bw2octavebw([[1500, 2500], [3500, 5000]], SampleRate=16000, nargout=3)
    """
    count = _outputs(nargout, 3)
    freq = _nonnegative(CutoffFrequencies, "Cutoff frequencies", positive=True)
    if freq.size == 2 and freq.ndim <= 2:
        freq = freq.reshape(2, 1)
    if freq.ndim != 2 or freq.shape[0] != 2 or np.any(freq[1] <= freq[0]):
        raise ValueError("Supply one or more strictly increasing pairs as columns")
    low, high = freq
    width = np.log2(high) - np.log2(low)
    center = np.sqrt(low) * np.sqrt(high)
    if count == 1:
        return width
    if count == 2:
        return width, center
    fs = _real_scalar(2 if SampleRate is None else SampleRate, "Sample rate")
    if fs <= 0 or np.any(high > fs / 2):
        raise ValueError("Digital cutoff frequencies must be at or below the Nyquist frequency")
    angles = np.minimum(freq.astype(float) / fs * np.pi, np.nextafter(np.pi / 2, 0))
    warped = np.tan(angles)
    center_digital = fs / np.pi * np.arctan(np.sqrt(warped[0]) * np.sqrt(warped[1]))
    center_digital[high == fs / 2] = fs / 2
    return width, center, center_digital


def octavebw2bw(N, fc, *, SampleRate=None, nargout=1):
    """Convert positive octave widths and center frequencies to linear band edges.

    Request nargout=2 for digital edges centered at fc after bilinear warping.

    Example: octavebw2bw([.2, .5], [3000, 4000], SampleRate=16000, nargout=2)
    """
    from scipy.optimize import brentq

    count = _outputs(nargout, 2)
    width = _nonnegative(N, "Octave bandwidth", positive=True).ravel()
    center = _nonnegative(fc, "Center frequency", positive=True).ravel()
    width, center = np.broadcast_arrays(width, center)
    factor = np.exp2(width / 2)
    analog = np.vstack((center / factor, center * factor))
    if count == 1:
        return analog
    fs = _real_scalar(2 if SampleRate is None else SampleRate, "Sample rate")
    if fs <= 0 or np.any(center > fs / 2):
        raise ValueError("Digital center frequencies must be at or below the Nyquist frequency")
    # Maintain both the prescribed cutoff ratio and the geometric center in
    # the prewarped analog domain. The equation is monotone in the lower edge.
    digital = np.empty_like(analog)
    for index, (f, f_ratio) in enumerate(zip(center, np.exp2(width), strict=True)):
        if f == fs / 2:
            digital[:, index] = f / f_ratio, f
            continue
        angle = np.pi * f / fs
        tan_center2 = np.tan(angle)**2
        high_limit = np.nextafter(np.pi / 2, 0) / f_ratio
        lower = brentq(lambda a: np.tan(a) * np.tan(a * f_ratio) - tan_center2,
                       0, high_limit, xtol=np.finfo(float).tiny)
        digital[:, index] = fs / np.pi * lower * np.array([1, f_ratio])
    return analog, digital


def octavebw2q(N):
    """Convert analog octave bandwidth to the filter quality factor Q.

    Example: octavebw2q([1, 1/3, 1/4])
    """
    widths = _nonnegative(N, "Octave bandwidth", positive=True)
    with np.errstate(over="ignore"):
        return .5 / np.sinh(np.log(2) * widths / 2)


def q2octavebw(Q):
    """Convert a positive quality factor Q to analog octave bandwidth.

    Example: q2octavebw([2/3, 1, 3])
    """
    quality = _nonnegative(Q, "Quality factor", positive=True)
    return 2 / np.log(2) * np.arcsinh(.5 / quality)


# Discrete conversion values from ISO 532-2, table 5.
_PHON = (0, 2.2, 4, 5, 7.5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55,
         60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120)
_SONE = (.001, .004, .008, .010, .019, .031, .073, .146, .26, .43, .67, 1,
         1.46, 2.09, 2.96, 4.14, 5.77, 8.04, 11.2, 15.8, 22.7, 32.9, 47.7,
         69.6, 102, 151, 225, 337.6)


def phon2sone(phon, standard="ISO 532-1"):
    """Convert nonnegative loudness levels in phon to sones.

    Use ISO 532-1 or interpolate within the ISO 532-2 table from 0 to 120 phon.

    Example: phon2sone([20, 40, 60])
    """
    values = _nonnegative(phon, "Loudness level")
    if standard == "ISO 532-1":
        return np.where(values < 40, (values / 40)**(1 / .35), np.exp2((values - 40) / 10))
    if standard == "ISO 532-2" and np.all(values <= _PHON[-1]):
        return np.asarray(np.interp(values, _PHON, _SONE), dtype=values.dtype)
    raise ValueError("Choose ISO 532-1 or use ISO 532-2 with phon in [0, 120]")


def sone2phon(sone, standard="ISO 532-1"):
    """Convert nonnegative loudness in sones to phon.

    Use ISO 532-1 or interpolate within the ISO 532-2 table from .001 to 337.6 sones.

    Example: sone2phon([.5, 1, 4])
    """
    values = _nonnegative(sone, "Loudness")
    if standard == "ISO 532-1":
        return np.where(values < 1, 40 * values**.35, 40 + 10 * np.log2(np.maximum(values, 1)))
    if standard == "ISO 532-2" and np.all((values >= _SONE[0]) & (values <= _SONE[-1])):
        return np.asarray(np.interp(values, _SONE, _PHON), dtype=values.dtype)
    raise ValueError("Choose ISO 532-1 or use ISO 532-2 with sones in [.001, 337.6]")


def _audio_channels(x, label):
    values = _real_signal(x, label)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not all(values.shape):
        raise ValueError(f"{label} must be a nonempty signal or samples-by-channels matrix")
    return values.astype(np.float32 if values.dtype == np.float32 else np.float64, copy=False)


def sisnr(proc, ref, *, SubtractMean=True):
    """Measure scale-invariant SNR in dB for each pair of real audio channels.

    A single channel may broadcast against several channels. Set SubtractMean
    to False to compute the scale-invariant signal-to-distortion ratio.

    Example: sisnr([1, 2, 2, 4], [1, 2, 3, 4])
    """
    processed, reference = _audio_channels(proc, "Processed signal"), _audio_channels(ref, "Reference signal")
    if processed.shape[0] != reference.shape[0]:
        raise ValueError("Processed and reference signals must contain the same number of samples")
    if _flag(SubtractMean, "SubtractMean"):
        processed = processed - processed.mean(axis=0)
        reference = reference - reference.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = reference * ((processed * reference).sum(axis=0) / (reference**2).sum(axis=0))
        result = 10 * np.log10((estimate**2).sum(axis=0) / ((processed - estimate)**2).sum(axis=0))
    return result[0] if result.size == 1 else result


def audioresample(audioIn, *, InputRate, OutputRate, Quality="high"):
    """Convert a batch of real audio channels between integer sample rates.

    Quality chooses a Kaiser-window polyphase FIR design at 'medium', 'high'
    or 'ultra'. A one-dimensional input returns a one-dimensional signal.

    Example: audioresample([1., 0., -1., 0.], InputRate=8000, OutputRate=16000)
    """
    from scipy.signal import firwin, kaiserord, resample_poly

    values = _audio_channels(audioIn, "Audio signal")
    input_rate = _integer(InputRate, 1, "InputRate")
    output_rate = _integer(OutputRate, 1, "OutputRate")
    if input_rate not in _SAMPLE_RATES or output_rate not in _SAMPLE_RATES:
        raise ValueError("InputRate and OutputRate must be standard supported audio sample rates")
    qualities = {"medium": (96, .10), "high": (120, .06), "ultra": (144, .02)}
    if not isinstance(Quality, str) or Quality.lower() not in qualities:
        raise ValueError("Choose medium, high or ultra quality")
    if input_rate != output_rate:
        divisor = gcd(input_rate, output_rate)
        up, down = output_rate // divisor, input_rate // divisor
        width = max(up, down)
        attenuation, transition = qualities[Quality.lower()]
        order, beta = kaiserord(attenuation, 2 * transition / width)
        taps = firwin(order | 1, (1 - transition) / width, window=("kaiser", beta)).astype(values.dtype)
        values = resample_poly(values, up, down, axis=0, window=taps)
    return values[:, 0] if np.ndim(audioIn) == 1 else values.copy()
