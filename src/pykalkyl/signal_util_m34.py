"""Shared helpers for the M34 signal modules (validation, framing, short-time transforms)."""

import numpy as np

from .signal_m28_util import _real_vector, _scalar, _whole


def vec(x, name):
    return _real_vector(x, name)


def scalar(x, name):
    return _scalar(x, name)


def whole(x, minimum, name):
    return _whole(x, minimum, name)


def positive(x, name):
    v = _scalar(x, name)
    if v <= 0:
        raise ValueError(f"{name} must be positive")
    return v


def rate(fs, name="fs"):
    return positive(fs, name)


def real_matrix(x, name):
    raw = np.asarray(x)
    if raw.dtype.kind not in "biuf" or raw.size == 0 or raw.ndim > 2:
        raise ValueError(f"{name} must be a nonempty real vector or matrix")
    v = raw.astype(float)
    if not np.isfinite(v).all():
        raise ValueError(f"{name} must contain finite values")
    return v


def columns(x, name):
    """Real vector or matrix as an (n, channels) array."""
    v = real_matrix(x, name)
    return v.reshape(-1, 1) if v.ndim == 1 else v


def hann(n, periodic=True):
    if n == 1:
        return np.ones(1)
    k = np.arange(n)
    d = n if periodic else n - 1
    return 0.5 - 0.5 * np.cos(2 * np.pi * k / d)


def hamming(n, periodic=True):
    if n == 1:
        return np.ones(1)
    d = n if periodic else n - 1
    return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / d)


def resolve_window(window, default_length):
    """None -> Hamming(default_length); integer -> Hamming(n); vector -> that window."""
    if window is None:
        n = max(2, int(default_length))
        return hamming(n)
    arr = np.asarray(window)
    if arr.size == 1:
        n = whole(window, 2, "Window length")
        return hamming(n)
    return vec(window, "Window")


def stft_frames(x, win, hop, nfft=None):
    """Plain short-time FFT without padding. Returns (S [nfft//2+1, frames], starts)."""
    n = win.size
    if x.size < n:
        raise ValueError("Signal is shorter than the window")
    nfft = n if nfft is None else int(nfft)
    if nfft < n:
        raise ValueError("FFT length must not be smaller than the window length")
    starts = np.arange(0, x.size - n + 1, hop)
    idx = starts[:, None] + np.arange(n)[None, :]
    frames = x[idx] * win
    return np.fft.rfft(frames, nfft, axis=1).T, starts


def overlap_hop(win_len, overlap):
    if overlap is None:
        ov = win_len // 2
    else:
        ov = whole(overlap, 0, "OverlapLength")
    if ov >= win_len:
        raise ValueError("OverlapLength must be smaller than the window length")
    return win_len - ov


def power_spectrogram(x, fs, window, overlap, nfft):
    """One-sided power spectral density spectrogram: (P, f, t)."""
    win = resolve_window(window, min(x.size, max(8, int(x.size / 4.5))))
    hop = overlap_hop(win.size, overlap)
    n = win.size if nfft is None else whole(nfft, win.size, "FFTLength")
    S, starts = stft_frames(x, win, hop, n)
    P = np.abs(S) ** 2 / (fs * np.sum(win ** 2))
    P[1:(-1 if n % 2 == 0 else None)] *= 2
    f = np.arange(n // 2 + 1) * fs / n
    t = (starts + win.size / 2) / fs
    return P, f, t


def band_edges_third(fc, bands, base10=True):
    g = 10 ** 0.3 if base10 else 2.0
    return fc * g ** (-1 / (2 * bands)), fc * g ** (1 / (2 * bands))


def gray_decode(n):
    r = 0
    while n:
        r ^= n
        n >>= 1
    return r
