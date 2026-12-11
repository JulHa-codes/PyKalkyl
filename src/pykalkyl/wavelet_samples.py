"""Donoho–Johnstone test signals for wavelet applications."""

import numpy as np

from .catalog import _integer
from .noise import _real_scalar


_NAMES = ("blocks", "bumps", "heavy sine", "doppler", "quadchirp", "mishmash")
_POINTS = np.array([.1, .13, .15, .23, .25, .4, .44, .65, .76, .78, .81])
_STEPS = np.array([4., -5., 3., -4., 5., -4.2, 2.1, 4.3, -3.1, 2.1, -4.2])
_HEIGHTS = np.array([4., 5., 3., 4., 5., 4.2, 2.1, 4.3, 3.1, 5.1, 4.2])
_WIDTHS = np.array([.005, .005, .006, .01, .01, .03, .01, .01, .005, .008, .005])


def wnoise(fun, n, sqrtsnr=None, init=None):
    """Generate a wavelet test signal on 2**n samples from zero to one.

    Choose blocks, bumps, heavy sine, Doppler, quadchirp or mishmash by
    name or 1-based index. With sqrtsnr return normalized and noisy data.

    Example: clean, noisy = wnoise('doppler', 8, 7, 42)
    """
    if isinstance(fun, str):
        name = fun.casefold()
        if name in ("heavisine", "heavysine"):
            name = "heavy sine"
        if name not in _NAMES:
            raise ValueError("Unknown wavelet test signal")
    else:
        index = _integer(fun, 1, "Signal index")
        if index > len(_NAMES):
            raise ValueError("Signal index must be between one and six")
        name = _NAMES[index - 1]
    exponent = _integer(n, 1, "Sample-count exponent")
    if exponent > 20:
        raise ValueError("This implementation supports up to 2**20 samples")
    size = 1 << exponent
    t = np.linspace(0, 1, size)
    if name == "blocks":
        values = sum(height * (.5 + .5 * np.sign(t - center)) for height, center in zip(_STEPS, _POINTS))
    elif name == "bumps":
        values = sum(height / (1 + abs(t - center) / width)**4
                     for height, center, width in zip(_HEIGHTS, _POINTS, _WIDTHS))
    elif name == "heavy sine":
        values = 4 * np.sin(4 * np.pi * t) - np.sign(t - .3) - np.sign(.72 - t)
    elif name == "doppler":
        values = np.sqrt(t * (1 - t)) * np.sin(2 * np.pi * 1.05 / (t + .05))
    else:
        values = np.sin((np.pi * size / 3) * t**3)
        if name == "mishmash":
            values += np.sin((np.pi * size / 2) * t) + np.sin((np.pi * size / 4) * t**2)
    if sqrtsnr is None:
        if init is not None:
            raise ValueError("A noise seed requires a requested signal-to-noise ratio")
        return values
    target = _real_scalar(sqrtsnr, "Square root of SNR")
    deviation = values.std(ddof=1)
    if target <= 0 or deviation <= np.finfo(float).eps:
        raise ValueError("Positive SNR scaling requires a nonconstant sampled signal")
    seed = None if init is None else _integer(init, 0, "Noise seed")
    deterministic = values * (target / deviation)
    return deterministic, deterministic + np.random.default_rng(seed).standard_normal(size)
