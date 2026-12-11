"""Filter design helpers (notch/peak, shelving, parametric EQ, comb, halfband, window FIR, Butterworth IIR)."""

import numpy as np
from scipy import signal as _sig

from .signal_m28_util import _real_vector, _scalar, _whole


def _nyquist(SampleRate):
    if SampleRate is None:
        return 1.0
    fs = _scalar(SampleRate, "SampleRate")
    if fs <= 0:
        raise ValueError("SampleRate must be positive")
    return fs / 2


def _frequency(value, nyq, name):
    f = _scalar(value, name)
    if not 0 < f < nyq:
        raise ValueError(f"{name} must lie strictly between 0 and the Nyquist frequency")
    return f


def _bandwidth_to_beta(bw_rad):
    t = np.tan(bw_rad / 2)
    return (1 - t) / (1 + t)


def designNotchPeakIIR(Response, *, CenterFrequency, Bandwidth=None, QualityFactor=None, SampleRate=None):
    """Second-order notch or peaking IIR section; returns (b, a).

    Response is 'notch' or 'peak'. The width is the -3 dB bandwidth (Bandwidth) or CenterFrequency/QualityFactor.
    Frequencies are normalised to Nyquist=1 unless SampleRate (Hz) is given.

    Example: b, a = designNotchPeakIIR('notch', CenterFrequency=0.3, Bandwidth=0.05)
    """
    kind = str(Response).lower()
    if kind not in ("notch", "peak"):
        raise ValueError("Response must be 'notch' or 'peak'")
    nyq = _nyquist(SampleRate)
    fc = _frequency(CenterFrequency, nyq, "CenterFrequency")
    if (Bandwidth is None) == (QualityFactor is None):
        raise ValueError("Give exactly one of Bandwidth and QualityFactor")
    bw = _scalar(Bandwidth, "Bandwidth") if Bandwidth is not None else fc / _scalar(QualityFactor, "QualityFactor")
    if bw <= 0 or bw >= nyq:
        raise ValueError("Bandwidth must be positive and below the Nyquist frequency")
    beta = _bandwidth_to_beta(np.pi * bw / nyq)
    c = np.cos(np.pi * fc / nyq)
    a = np.array([1.0, -c * (1 + beta), beta])
    if kind == "notch":
        b = (1 + beta) / 2 * np.array([1.0, -2 * c, 1.0])
    else:
        b = (1 - beta) / 2 * np.array([1.0, 0.0, -1.0])
    return b, a


def designShelvingEQ(Gdb, S, Fc, type="lowpass", *, SampleRate=None):
    """Second-order low or high shelving section with gain Gdb (dB) and slope S; returns (b, a).

    Fc is the shelf midpoint frequency (Nyquist=1 unless SampleRate is given); type is
    'lowpass' (low shelf) or 'highpass' (high shelf). Cookbook (biquad) formulation.

    Example: b, a = designShelvingEQ(6, 1, 0.2, 'lowpass')
    """
    g = _scalar(Gdb, "Gdb")
    s = _scalar(S, "S")
    if s <= 0:
        raise ValueError("S must be positive")
    kind = str(type).lower()
    if kind not in ("lowpass", "highpass"):
        raise ValueError("type must be 'lowpass' or 'highpass'")
    nyq = _nyquist(SampleRate)
    w0 = np.pi * _frequency(Fc, nyq, "Fc") / nyq
    amp = 10 ** (g / 40)
    root = (amp + 1 / amp) * (1 / s - 1) + 2
    if root < 0:
        raise ValueError("S is too large for this gain")
    alpha = np.sin(w0) / 2 * np.sqrt(root)
    c, r = np.cos(w0), 2 * np.sqrt(amp) * alpha
    if kind == "lowpass":
        b = amp * np.array([(amp + 1) - (amp - 1) * c + r, 2 * ((amp - 1) - (amp + 1) * c), (amp + 1) - (amp - 1) * c - r])
        a = np.array([(amp + 1) + (amp - 1) * c + r, -2 * ((amp - 1) + (amp + 1) * c), (amp + 1) + (amp - 1) * c - r])
    else:
        b = amp * np.array([(amp + 1) + (amp - 1) * c + r, -2 * ((amp - 1) + (amp + 1) * c), (amp + 1) + (amp - 1) * c - r])
        a = np.array([(amp + 1) - (amp - 1) * c + r, 2 * ((amp - 1) - (amp + 1) * c), (amp + 1) - (amp - 1) * c - r])
    return b / a[0], a / a[0]


def designParamEQ(N, Gdb, Wo, BW, *, SampleRate=None):
    """Second-order parametric peaking/cut EQ; returns (b, a). Only N=2 is supported.

    Gdb is the centre gain, Wo the centre frequency and BW the bandwidth at gain Gdb/2 (dB).
    Frequencies are normalised to Nyquist=1 unless SampleRate is given.

    Example: b, a = designParamEQ(2, 9, 0.3, 0.1)
    """
    if _whole(N, 1, "N") != 2:
        raise ValueError("Only order N=2 is supported")
    nyq = _nyquist(SampleRate)
    w0 = np.pi * _frequency(Wo, nyq, "Wo") / nyq
    bw = _scalar(BW, "BW")
    if bw <= 0 or bw >= nyq:
        raise ValueError("BW must be positive and below the Nyquist frequency")
    gain = 10 ** (_scalar(Gdb, "Gdb") / 20)
    if abs(gain - 1) < 1e-12:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    beta = np.tan(np.pi * bw / nyq / 2) * np.sqrt(abs(gain - 1) / abs(gain ** 2 - gain))
    c = np.cos(w0)
    b = np.array([1 + gain * beta, -2 * c, 1 - gain * beta]) / (1 + beta)
    a = np.array([1.0, -2 * c / (1 + beta), (1 - beta) / (1 + beta)])
    return b, a


def iircomb(n, bw, ab="notch"):
    """Comb IIR filter with n teeth over the spectrum; returns (b, a) of order n.

    bw is the -3 dB width of each tooth, normalised to Nyquist=1; ab selects 'notch' (nulls at
    multiples of 2/n) or 'peak' (maxima there). Requires n*bw < 1.

    Example: b, a = iircomb(10, 0.02, 'notch')
    """
    n = _whole(n, 2, "n")
    bw = _scalar(bw, "bw")
    kind = str(ab).lower()
    if kind not in ("notch", "peak"):
        raise ValueError("ab must be 'notch' or 'peak'")
    if bw <= 0 or n * bw >= 1:
        raise ValueError("bw must be positive with n*bw < 1")
    beta = _bandwidth_to_beta(n * np.pi * bw)
    b = np.zeros(n + 1)
    a = np.zeros(n + 1)
    a[0], a[n] = 1.0, -beta
    if kind == "notch":
        b[0], b[n] = (1 + beta) / 2, -(1 + beta) / 2
    else:
        b[0], b[n] = (1 - beta) / 2, (1 - beta) / 2
    return b, a


def designHalfbandFIR(TransitionWidth, StopbandAttenuation=80, *, SampleRate=None):
    """Kaiser-window halfband FIR lowpass (every second tap zero, centre tap 0.5).

    TransitionWidth and SampleRate share units (Nyquist=1 if SampleRate omitted). The order is
    the smallest 4k+2 meeting the Kaiser estimate for the attenuation (dB).

    Example: h = designHalfbandFIR(0.2, 60)
    """
    nyq = _nyquist(SampleRate)
    tw = _scalar(TransitionWidth, "TransitionWidth")
    att = _scalar(StopbandAttenuation, "StopbandAttenuation")
    if not 0 < tw < nyq:
        raise ValueError("TransitionWidth must be positive and below Nyquist")
    if att <= 0:
        raise ValueError("StopbandAttenuation must be positive")
    order = int(np.ceil(max(att - 7.95, 1) / (2.285 * np.pi * tw / nyq)))
    order = max(2, order + (-(order - 2)) % 4)
    m = np.arange(order + 1) - order / 2
    h = 0.5 * np.sinc(m / 2) * np.kaiser(order + 1, _sig.kaiser_beta(att))
    h[1::2] = 0.0
    h[order // 2] = 0.5
    return h


def _fir_args(FilterOrder, SampleRate, names, values):
    order = _whole(FilterOrder, 1, "FilterOrder")
    nyq = _nyquist(SampleRate)
    return order, [_frequency(v, nyq, n) / nyq for n, v in zip(names, values)]


def designLowpassFIR(*, FilterOrder, CutoffFrequency, SampleRate=None, Window="hamming"):
    """Window-method lowpass FIR (cutoff = -6 dB point) with FilterOrder+1 taps.

    Frequencies are in Nyquist=1 units unless SampleRate is given.

    Example: h = designLowpassFIR(FilterOrder=20, CutoffFrequency=0.3)
    """
    n, (fc,) = _fir_args(FilterOrder, SampleRate, ["CutoffFrequency"], [CutoffFrequency])
    return _sig.firwin(n + 1, fc, window=Window)


def designHighpassFIR(*, FilterOrder, CutoffFrequency, SampleRate=None, Window="hamming"):
    """Window-method highpass FIR (even FilterOrder, cutoff = -6 dB point).

    Example: h = designHighpassFIR(FilterOrder=20, CutoffFrequency=0.3)
    """
    n, (fc,) = _fir_args(FilterOrder, SampleRate, ["CutoffFrequency"], [CutoffFrequency])
    if n % 2:
        raise ValueError("FilterOrder must be even for a highpass FIR")
    return _sig.firwin(n + 1, fc, window=Window, pass_zero=False)


def _band_edges(n, SampleRate, f1, f2, names):
    n, (lo, hi) = _fir_args(n, SampleRate, names, [f1, f2])
    if lo >= hi:
        raise ValueError("The first cutoff must be below the second")
    return n, lo, hi


def designBandpassFIR(*, FilterOrder, CutoffFrequency1, CutoffFrequency2, SampleRate=None, Window="hamming"):
    """Window-method bandpass FIR with FilterOrder+1 taps.

    Example: h = designBandpassFIR(FilterOrder=30, CutoffFrequency1=0.2, CutoffFrequency2=0.5)
    """
    n, lo, hi = _band_edges(FilterOrder, SampleRate, CutoffFrequency1, CutoffFrequency2,
                            ["CutoffFrequency1", "CutoffFrequency2"])
    return _sig.firwin(n + 1, [lo, hi], window=Window, pass_zero=False)


def designBandstopFIR(*, FilterOrder, CutoffFrequency1, CutoffFrequency2, SampleRate=None, Window="hamming"):
    """Window-method bandstop FIR (even FilterOrder).

    Example: h = designBandstopFIR(FilterOrder=30, CutoffFrequency1=0.2, CutoffFrequency2=0.5)
    """
    n, lo, hi = _band_edges(FilterOrder, SampleRate, CutoffFrequency1, CutoffFrequency2,
                            ["CutoffFrequency1", "CutoffFrequency2"])
    if n % 2:
        raise ValueError("FilterOrder must be even for a bandstop FIR")
    return _sig.firwin(n + 1, [lo, hi], window=Window)


def _iir(FilterOrder, kind, edges, SampleRate, names):
    order = _whole(FilterOrder, 1, "FilterOrder")
    nyq = _nyquist(SampleRate)
    w = [_frequency(e, nyq, nm) / nyq for e, nm in zip(edges, names)]
    if len(w) == 2:
        if w[0] >= w[1]:
            raise ValueError("The first half-power frequency must be below the second")
        if order % 2:
            raise ValueError("FilterOrder must be even for band filters")
        order //= 2
    b, a = _sig.butter(order, w if len(w) == 2 else w[0], btype=kind)
    return b, a


def designLowpassIIR(*, FilterOrder, HalfPowerFrequency, SampleRate=None):
    """Butterworth lowpass IIR; returns (b, a). Half-power (-3 dB) frequency, Nyquist=1 by default.

    Example: b, a = designLowpassIIR(FilterOrder=4, HalfPowerFrequency=0.3)
    """
    return _iir(FilterOrder, "lowpass", [HalfPowerFrequency], SampleRate, ["HalfPowerFrequency"])


def designHighpassIIR(*, FilterOrder, HalfPowerFrequency, SampleRate=None):
    """Butterworth highpass IIR; returns (b, a).

    Example: b, a = designHighpassIIR(FilterOrder=4, HalfPowerFrequency=0.3)
    """
    return _iir(FilterOrder, "highpass", [HalfPowerFrequency], SampleRate, ["HalfPowerFrequency"])


def designBandpassIIR(*, FilterOrder, HalfPowerFrequency1, HalfPowerFrequency2, SampleRate=None):
    """Butterworth bandpass IIR of even total order; returns (b, a).

    Example: b, a = designBandpassIIR(FilterOrder=4, HalfPowerFrequency1=0.2, HalfPowerFrequency2=0.5)
    """
    return _iir(FilterOrder, "bandpass", [HalfPowerFrequency1, HalfPowerFrequency2], SampleRate,
                ["HalfPowerFrequency1", "HalfPowerFrequency2"])


def designBandstopIIR(*, FilterOrder, HalfPowerFrequency1, HalfPowerFrequency2, SampleRate=None):
    """Butterworth bandstop IIR of even total order; returns (b, a).

    Example: b, a = designBandstopIIR(FilterOrder=4, HalfPowerFrequency1=0.2, HalfPowerFrequency2=0.5)
    """
    return _iir(FilterOrder, "bandstop", [HalfPowerFrequency1, HalfPowerFrequency2], SampleRate,
                ["HalfPowerFrequency1", "HalfPowerFrequency2"])


def firminphase(b):
    """Minimum-phase spectral factor of a symmetric odd-length FIR b (length (L+1)/2, |H|^2 = amplitude of b).

    Small negative dips of the zero-phase amplitude are lifted to zero before factoring.

    Example: h = firminphase(conv([1, 0.5, 0.2], [0.2, 0.5, 1]))
    """
    v = _real_vector(b, "b")
    length = v.size
    if length % 2 == 0 or length < 3 or not np.allclose(v, v[::-1], atol=1e-12 * max(1.0, np.abs(v).max())):
        raise ValueError("b must be a symmetric FIR of odd length >= 3")
    nfft = 1 << max(14, int(np.ceil(np.log2(length * 32))))
    spec = np.fft.rfft(v, nfft) * np.exp(1j * np.pi * np.arange(nfft // 2 + 1) / nfft * (length - 1))
    amp = np.maximum(spec.real, 0.0)
    if not amp.any():
        raise ValueError("b has no positive zero-phase amplitude")
    amp = np.maximum(amp, amp.max() * 1e-14)
    cep = np.fft.irfft(0.5 * np.log(amp), nfft)
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1:nfft // 2] = 2 * cep[1:nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    h = np.fft.irfft(np.exp(np.fft.rfft(fold)), nfft)
    return h[:(length + 1) // 2]
