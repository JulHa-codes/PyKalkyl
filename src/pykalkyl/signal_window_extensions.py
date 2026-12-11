"""Additional real spectral windows."""

from functools import partial
from warnings import catch_warnings, filterwarnings

from .catalog import _integer
from .noise import _real_scalar
from .signal import _window
from .signal_iir import _positive


def nuttallwin(length, sampling="symmetric", dtype="double"):
    """Return the four-term Nuttall window as a column.

    Use symmetric or periodic sampling and single or double precision.

    Example: nuttallwin(16, 'periodic')
    """
    from scipy.signal.windows import nuttall

    return _window(nuttall, length, sampling, dtype)


def bohmanwin(length, dtype="double"):
    """Return the symmetric Bohman taper as a column.

    The Bohman taper is a convolution of two half-length cosine lobes.

    Example: bohmanwin(9)
    """
    from scipy.signal.windows import bohman

    return _window(bohman, length, "symmetric", dtype)


def triang(length, dtype="double"):
    """Return a symmetric triangular window as a column.

    Its endpoints are nonzero. Select single or double precision.

    Example: triang(8, 'single')
    """
    from scipy.signal.windows import triang as window

    return _window(window, length, "symmetric", dtype)


def chebwin(length, r=100, dtype="double"):
    """Return the peak-normalized Dolph-Chebyshev window as a column.

    The parameter r sets positive sidelobe attenuation in decibels.

    Example: chebwin(32, 70)
    """
    from scipy.signal.windows import chebwin as window

    if isinstance(r, str) and dtype == "double":
        r, dtype = 100, r
    attenuation = _positive(r, "Attenuation")
    with catch_warnings():
        filterwarnings("ignore", message="This window is not suitable for spectral analysis.*",
                       category=UserWarning)
        return _window(partial(window, at=attenuation), length, "symmetric", dtype)


def taylorwin(length, nbar=4, sll=-30, dtype="double"):
    """Return a symmetric Taylor window as a column.

    nbar gives the number of near-constant sidelobes. Specify their
    relative level as negative decibels. Coefficients retain the Taylor scale.

    Example: taylorwin(32, 4, -35)
    """
    from scipy.signal.windows import taylor

    if isinstance(nbar, str) and dtype == "double" and sll == -30:
        nbar, dtype = 4, nbar
    if isinstance(sll, str) and dtype == "double":
        sll, dtype = -30, sll
    sidelobes = _integer(nbar, 1, "Sidelobe count")
    level = _real_scalar(sll, "Sidelobe level")
    if level >= 0:
        raise ValueError("Sidelobe level must be negative")
    shape = partial(taylor, nbar=sidelobes, sll=-level, norm=False)
    return _window(shape, length, "symmetric", dtype)


def parzenwin(length, dtype="double"):
    """Return a symmetric piecewise-cubic Parzen window as a column.

    Select single or double output precision.

    Example: parzenwin(9)
    """
    from scipy.signal.windows import parzen

    return _window(parzen, length, "symmetric", dtype)


def barthannwin(length, dtype="double"):
    """Return a symmetric modified Bartlett-Hann window as a column.

    Select single or double output precision.

    Example: barthannwin(9)
    """
    from scipy.signal.windows import barthann

    return _window(barthann, length, "symmetric", dtype)
