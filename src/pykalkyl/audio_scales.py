"""Auditory frequency scales and their inverse mappings."""

import numpy as np

from .signal_transforms import _real_signal


def _nonnegative(values, label):
    a = _real_signal(values, label)
    if np.any(a < 0):
        raise ValueError(f"{label} must be nonnegative")
    return a


def hz2mel(hz, *, MelStyle="oshaughnessy"):
    """Convert hertz to the O'Shaughnessy or Slaney mel scale elementwise.

    Example: hz2mel([0, 1000, 4000])
    """
    hz = _nonnegative(hz, "Frequency")
    if MelStyle == "oshaughnessy":
        return ((2595 / np.log(10)) * np.log1p(hz / 700)).astype(hz.dtype, copy=False)
    if MelStyle == "slaney":
        slope = float(np.log(6.4)) / 27
        return np.where(hz < 1000, 0.015 * hz, 15 + np.log(np.maximum(hz, 1000) / 1000) / slope)
    raise ValueError("MelStyle must be 'oshaughnessy' or 'slaney'")


def mel2hz(mel, *, MelStyle="oshaughnessy"):
    """Convert O'Shaughnessy or Slaney mel frequencies back to hertz.

    Example: mel2hz(hz2mel([0, 2000], MelStyle='slaney'), MelStyle='slaney')
    """
    mel = _nonnegative(mel, "Mel frequency")
    if MelStyle == "oshaughnessy":
        return 700 * np.expm1((float(np.log(10)) / 2595) * mel)
    if MelStyle == "slaney":
        return np.where(mel < 15, mel / 0.015, 1000 * np.exp((mel - 15) * (float(np.log(6.4)) / 27)))
    raise ValueError("MelStyle must be 'oshaughnessy' or 'slaney'")


def hz2bark(hz):
    """Convert hertz to the Traunmüller Bark scale, including band corrections.

    Example: hz2bark([0, 1000, 16000])
    """
    hz = _nonnegative(hz, "Frequency")
    bark = 26.81 * (hz / (1960 + hz)) - .53
    return bark + .15 * np.maximum(2 - bark, 0) + .22 * np.maximum(bark - 20.1, 0)


def bark2hz(bark):
    """Convert corrected Bark values into frequencies in hertz.

    Example: bark2hz(hz2bark([20, 1000, 16000]))
    """
    bark = _real_signal(bark, "Bark frequency")
    uncorrected = np.where(bark < 2, (bark - .3) / .85,
                           np.where(bark > 20.1, (bark + .22 * 20.1) / 1.22, bark))
    if np.any(uncorrected >= 26.28) or np.any(uncorrected < -.53 - np.finfo(bark.dtype).eps):
        raise ValueError("Bark values must map to finite nonnegative frequencies")
    return 1960 * np.maximum(uncorrected + .53, 0) / (26.28 - uncorrected)


def hz2erb(hz):
    """Convert hertz to equivalent rectangular bandwidth rate elementwise.

    Example: hz2erb([0, 1000, 4000])
    """
    a = _nonnegative(hz, "Frequency")
    return (1000 / (24.7 * 4.37)) * np.log1p(.00437 * a)


def erb2hz(erb):
    """Convert an equivalent rectangular bandwidth rate back to hertz.

    Example: erb2hz(hz2erb([0, 1000, 4000]))
    """
    a = _nonnegative(erb, "ERB frequency")
    return np.expm1((24.7 * 4.37 / 1000) * a) / .00437
