"""Elementwise trigonometry, real roots and stable elementary operations."""

import numpy as np


def _numeric(value):
    array = np.asarray(value)
    if array.dtype.kind not in "buifc":
        raise TypeError("Numeric array is required")
    return array.astype(float) if array.dtype.kind in "bui" else array


def _real(value):
    array = _numeric(value)
    if np.iscomplexobj(array):
        raise ValueError("Real array is required")
    return array


def _angle_real(array, quarter_turn, radians, cosine):
    with np.errstate(invalid="ignore"):
        remainder = np.fmod(array, 4 * quarter_turn)
        quadrant = np.rint(remainder / quarter_turn)
        angle = radians * (remainder - quadrant * quarter_turn)
        quadrant = np.remainder(quadrant + int(cosine), 4)
    magnitude = np.where(np.remainder(quadrant, 2) == 0, np.sin(angle), np.cos(angle))
    result = np.where(quadrant >= 2, -magnitude, magnitude)
    return result[()]


def _angle(value, quarter_turn, radians, *, cosine=False):
    array = _numeric(value)
    real = _angle_real(array.real, quarter_turn, radians, cosine)
    if not np.iscomplexobj(array):
        return real
    imaginary_angle = radians * array.imag
    companion = _angle_real(array.real, quarter_turn, radians, not cosine)
    if cosine:
        companion = -companion
    result = np.empty_like(array)
    with np.errstate(over="ignore", invalid="ignore"):
        result.real = np.where(real == 0, real, real * np.cosh(imaginary_angle))
        result.imag = np.where(companion == 0, companion, companion * np.sinh(imaginary_angle))
    return result[()]


def sind(x):
    """Sine in degrees with exact zeros at real multiples of 180.

    Example: sind([0, 30, 90, 180])
    """
    return _angle(x, 90, np.pi / 180)


def cosd(x):
    """Cosine in degrees with exact zeros at real odd multiples of 90.

    Example: cosd([0, 60, 90, 180])
    """
    return _angle(x, 90, np.pi / 180, cosine=True)


def tand(x):
    """Tangent in degrees with signed infinities at real odd multiples of 90.

    Example: tand([0, 30, 45, 180])
    """
    array = _numeric(x)
    sine, cosine = sind(array.real), cosd(array.real)
    with np.errstate(divide="ignore", invalid="ignore"):
        real = sine / np.where(cosine == 0, 0.0, cosine)
        if not np.iscomplexobj(array):
            return real
        reduced = array.copy()
        reduced.real = np.fmod(array.real, 180)
        return np.where(array.imag == 0, real, np.tan(deg2rad(reduced)))[()]


def asind(x):
    """Inverse sine in degrees, including complex results outside [-1, 1].

    Example: asind([0, 0.5, 1])
    """
    return np.lib.scimath.arcsin(_numeric(x)) * (180 / np.pi)


def acosd(x):
    """Inverse cosine in degrees, including complex results outside [-1, 1].

    Example: acosd([0, 0.5, 1])
    """
    return np.lib.scimath.arccos(_numeric(x)) * (180 / np.pi)


def atand(x):
    """Elementwise inverse tangent in degrees.

    Example: atand([-1, 0, 1])
    """
    return np.arctan(_numeric(x)) * (180 / np.pi)


def atan2d(y, x):
    """Four-quadrant inverse tangent of real coordinates in degrees.

    Example: atan2d([0, 1, 0, -1], [1, 0, -1, 0])
    """
    return np.rad2deg(np.arctan2(_real(y), _real(x)))


def sinpi(x):
    """Compute sine of pi times the input with exact zeros at real integers.

    Example: sinpi([0, 0.5, 1, 1.5])
    """
    return _angle(x, 0.5, np.pi)


def cospi(x):
    """Compute cosine of pi times the input with exact zeros at real half-integers.

    Example: cospi([0, 0.5, 1, 1.5])
    """
    return _angle(x, 0.5, np.pi, cosine=True)


def deg2rad(x):
    """Convert degrees to radians, including complex angles.

    Example: deg2rad([0, 90, 180])
    """
    return _numeric(x) * (np.pi / 180)


def rad2deg(x):
    """Convert radians to degrees, including complex angles.

    Example: rad2deg([0, 1.5707963267948966, 3.141592653589793])
    """
    return _numeric(x) * (180 / np.pi)


def hypot(a, b):
    """Compute sqrt(abs(a)**2 + abs(b)**2) without premature overflow or underflow.

    Example: hypot([3, 5], [4, 12])
    """
    return np.hypot(np.abs(_numeric(a)), np.abs(_numeric(b)))


def pow2(f, e=None):
    """Compute 2**f or scale real f by a power of two, truncating the supplied exponent.

    Example: pow2([0.5, 0.75], [3, 4])
    """
    if e is None:
        with np.errstate(over="ignore", under="ignore"):
            return np.exp2(_numeric(f))
    significand, exponent = _real(f), _real(e)
    if np.any(~np.isfinite(exponent)):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            fallback = significand * np.exp2(exponent)
    else:
        fallback = 0
    finite = np.isfinite(exponent)
    bounded = np.clip(np.where(finite, exponent, 0), -65536, 65536).astype(np.int32)
    with np.errstate(over="ignore", under="ignore"):
        result = np.ldexp(significand, bounded)
    return np.where(finite, result, fallback)[()]


def nthroot(x, n):
    """Real roots of real arrays and nonzero real orders. Negative x needs an odd order.

    Example: nthroot([-27, 0, 8], 3)
    """
    x, n = _real(x), _real(n)
    with np.errstate(invalid="ignore"):
        odd = np.remainder(n, 2) == 1
    if np.any((n == 0) | ((x < 0) & ~odd)):
        raise ValueError("nthroot requires nonzero orders and odd integer orders for negative inputs")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        absolute = np.abs(x)
        root = np.power(absolute, 1 / n)
        root = np.where(n == 3, np.cbrt(absolute), root)
        return np.where(x < 0, -root, root)[()]


def _nonnegative(x, name):
    array = _real(x)
    if np.any(array < 0):
        raise ValueError(f"{name} requires nonnegative inputs")
    return array


def reallog(x):
    """Natural logarithm of nonnegative real values. Zeros yield negative infinity.

    Example: reallog([1, 2, 4])
    """
    with np.errstate(divide="ignore"):
        return np.log(_nonnegative(x, "reallog"))


def realsqrt(x):
    """Real square root of nonnegative real values.

    Example: realsqrt([0, 1, 4, 9])
    """
    return np.sqrt(_nonnegative(x, "realsqrt"))


def realpow(x, y):
    """Elementwise power for real inputs and results, with NumPy broadcasting.

    Example: realpow([-3, 2, 4], [2, 3, 0.5])
    """
    base, exponent = _real(x), _real(y)
    with np.errstate(invalid="ignore"):
        noninteger = np.isfinite(exponent) & (np.floor(exponent) != exponent)
    if np.any((base < 0) & noninteger):
        raise ValueError("Negative bases require integer exponents for real results")
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        return np.power(base, exponent)


def expm1(x):
    """Accurately evaluate exp(x) - 1 near zero for real or complex inputs.

    Example: expm1([0, 1e-12, 1])
    """
    with np.errstate(over="ignore"):
        return np.expm1(_numeric(x))


def log1p(x):
    """Accurately evaluate log(1 + x) near zero, with complex continuation below -1.

    Example: log1p([0, 1e-12, 1])
    """
    array = _numeric(x)
    if not np.iscomplexobj(array) and np.any(array < -1):
        array = array.astype(np.result_type(array.dtype, np.complex64))
    with np.errstate(divide="ignore"):
        return np.log1p(array)


def nextpow2(x):
    """Return the smallest exponent p such that 2**p >= abs(x). Zero returns zero.

    Example: nextpow2([0, 0.25, 3, 64, 65])
    """
    magnitude = np.abs(_numeric(x))
    fraction, exponent = np.frexp(magnitude)
    result = np.where(magnitude == 0, 0, exponent - (fraction == 0.5))
    return np.where(np.isfinite(magnitude), result, magnitude).astype(magnitude.dtype)[()]
