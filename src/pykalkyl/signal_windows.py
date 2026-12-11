"""Additional real-valued spectral windows."""

import numpy as np

from .noise import _real_scalar
from .signal import _window


def blackman(length, sampling="symmetric", dtype="double"):
    """Return a Blackman window as a column vector.

    Select 'symmetric' or 'periodic' sampling and 'single' or 'double'
    output precision. Noninteger lengths round to the nearest integer.

    Example: blackman(16, 'periodic')
    """
    from scipy.signal.windows import blackman as window

    return _window(window, length, sampling, dtype)


def bartlett(length, dtype="double"):
    """Return a symmetric triangular Bartlett window as a column vector.

    Lengths above one have zero endpoints. Choose 'single' or 'double'
    output precision. Noninteger lengths round to the nearest integer.

    Example: bartlett(9)
    """
    from scipy.signal.windows import bartlett as window

    return _window(window, length, "symmetric", dtype)


def blackmanharris(length, sampling="symmetric", dtype="double"):
    """Return a four-term Blackman-Harris window as a column vector.

    Select 'symmetric' or 'periodic' sampling and 'single' or 'double'
    output precision. Noninteger lengths round to the nearest integer.

    Example: blackmanharris(16, 'periodic')
    """
    from scipy.signal.windows import blackmanharris as window

    return _window(window, length, sampling, dtype)


def flattopwin(length, sampling="symmetric", dtype="double"):
    """Return a five-term flat-top window as a column vector.

    Select 'symmetric' or 'periodic' sampling and 'single' or 'double'
    output precision. Noninteger lengths round to the nearest integer.

    Example: flattopwin(16, 'periodic', 'single')
    """
    from scipy.signal.windows import flattop as window

    return _window(window, length, sampling, dtype)


def kaiser(length, beta=0.5, dtype="double"):
    """Return a symmetric Kaiser window with nonnegative shaping factor beta.

    Specify 'single' or 'double' output precision. Noninteger lengths
    round to the nearest integer.

    Example: kaiser(16, 6)
    """
    from scipy.special import i0e

    if isinstance(beta, str) and beta in ("single", "double") and dtype == "double":
        beta, dtype = 0.5, beta
    beta = _real_scalar(beta, "Beta")
    if beta < 0:
        raise ValueError("Beta must be nonnegative")

    def window(count, *, sym):
        if count < 2:
            return np.ones(count)
        offsets = np.linspace(-1, 1, count)
        radius = np.sqrt(1 - offsets**2)
        # Scale the Bessel functions before taking their ratio to avoid overflow.
        return np.exp(beta * (radius - 1)) * i0e(beta * radius) / i0e(beta)

    return _window(window, length, "symmetric", dtype)


def tukeywin(length, r=0.5, dtype="double"):
    """Return a symmetric Tukey window with cosine fraction r.

    r <= 0 gives a rectangular window and r >= 1 gives a Hann window.
    The output is a column vector in 'single' or 'double' precision.

    Example: tukeywin(16, 0.25)
    """
    from functools import partial
    from scipy.signal.windows import tukey

    if isinstance(r, str) and r in ("single", "double") and dtype == "double":
        r, dtype = 0.5, r
    window = partial(tukey, alpha=_real_scalar(r, "Cosine fraction"))
    return _window(window, length, "symmetric", dtype)


def gausswin(length, alpha=2.5, dtype="double"):
    """Return a symmetric Gaussian window with positive shape factor alpha.

    The standard deviation is (length - 1)/(2*alpha). The result is a
    column vector in 'single' or 'double' precision.

    Example: gausswin(9, 2)
    """
    if isinstance(alpha, str) and alpha in ("single", "double") and dtype == "double":
        alpha, dtype = 2.5, alpha
    alpha = _real_scalar(alpha, "Alpha")
    if alpha <= 0:
        raise ValueError("Alpha must be positive")

    def window(count, *, sym):
        if count < 2:
            return np.ones(count)
        with np.errstate(over="ignore"):
            return np.exp(-0.5 * np.square(np.linspace(-1, 1, count) * alpha))

    return _window(window, length, "symmetric", dtype)


def rectwin(length, dtype="double"):
    """Return a column vector of ones in 'single' or 'double' precision.

    Noninteger lengths round to the nearest integer.

    Example: rectwin(8, 'single')
    """
    from scipy.signal.windows import boxcar

    return _window(boxcar, length, "symmetric", dtype)
