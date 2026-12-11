"""Complex components and numeric array predicates."""

import numpy as np


def angle(z):
    """Return the phase of each complex value in radians, in the interval [-pi, pi].

    Example: angle([1, 1j, -1])
    """
    return np.angle(z)


def real(z):
    """Extract the real part of each numeric element.

    Example: real([2 + 3j, -1j])
    """
    return np.real(z)


def imag(z):
    """Extract the imaginary part of each numeric element.

    Example: imag([2 + 3j, -1j])
    """
    return np.imag(z)


def conj(z):
    """Conjugate each numeric element by negating its imaginary part.

    Example: conj([2 + 3j, -1j])
    """
    return np.conjugate(z)


def isnumeric(a):
    """Test for dense integer, floating-point or complex numeric storage.

    Example: isnumeric([2, 3j])
    """
    try:
        return np.asarray(a).dtype.kind in "uifc"
    except (TypeError, ValueError):
        return False


def isreal(a):
    """Test whether the array is stored without a complex dtype.

    Example: isreal([1 + 0j, 2 + 0j])
    """
    return not np.iscomplexobj(a)


def isfinite(a):
    """Return a logical mask where both parts of each value are finite.

    Example: isfinite([1, float('inf'), float('nan')])
    """
    return np.isfinite(a)


def isnan(a):
    """Return a logical mask where the real or imaginary part is NaN.

    Example: isnan([1, float('nan')])
    """
    return np.isnan(a)


def isinf(a):
    """Return a logical mask where the real or imaginary part is infinite.

    Example: isinf([1, float('inf')])
    """
    return np.isinf(a)
