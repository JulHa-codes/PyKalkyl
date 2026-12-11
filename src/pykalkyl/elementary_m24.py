"""Elementary functions for dense real and complex arrays."""

import numpy as np

from .cast_m24 import (
    _cast_integer, _numeric_array, _real_array, complex, double, int8, int16, int32, logical,
    single, uint8, uint16, uint32,
)
from .elementary_math import _numeric, _real, cosd, rad2deg, sind
from .rounding_m24 import ceil, fix, floor, round


def _principal(operation, array, outside, imaginary_zero=None):
    if not np.iscomplexobj(array) and np.any(outside(array)):
        target = np.result_type(array.dtype, np.complex64)
        original = array
        array = array.astype(target)
        if imaginary_zero is not None:
            array.imag = np.copysign(0.0, imaginary_zero(original))
    with np.errstate(divide="ignore", invalid="ignore"):
        return operation(array)


def _reciprocal(value):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        result = np.reciprocal(value)
        if np.iscomplexobj(value):
            axis = value.imag == 0
            result = np.asarray(result)
            result.real = np.where(axis, np.reciprocal(value.real), result.real)
            result.imag = np.where(axis, -value.imag, result.imag)
            return result[()]
        return result


def _compatible_shapes(first, second):
    # Native 1-D values act as row vectors. Matching N-D array dimensions extends the
    # shorter shape on the right.
    ndim = max(first.ndim, second.ndim)
    if ndim <= 2 or first.ndim == 0 or second.ndim == 0:
        return first, second
    if first.ndim == 1:
        first = first[None, :]
    if second.ndim == 1:
        second = second[None, :]
    return (first.reshape(first.shape + (1,) * (ndim - first.ndim)),
            second.reshape(second.shape + (1,) * (ndim - second.ndim)))


def abs(x):
    """Compute magnitudes of real or complex values, saturating signed integer minima.

    Example: abs([3 + 4j, -2])
    """
    array = _numeric_array(x)
    magnitude = np.abs(array)
    if array.dtype.kind == "i":
        magnitude = np.where(magnitude < 0, np.iinfo(array.dtype).max, magnitude)
    return magnitude[()]


def acos(x):
    """Inverse cosine in radians, including the complex continuation for real |x| > 1.

    Example: acos([-1, 0, 1])
    """
    return _principal(np.arccos, _numeric(x), lambda value: np.abs(value) > 1, np.negative)


def acosh(x):
    """Inverse hyperbolic cosine, continued to complex values below real x = 1.

    Example: acosh([1, 2, 4])
    """
    return _principal(np.arccosh, _numeric(x), lambda value: value < 1)


def acot(x):
    """Inverse cotangent in radians, with real outputs in [-pi/2, pi/2].

    Example: acot([-2, 0, 2])
    """
    return np.arctan(_reciprocal(_numeric(x)))


def acoth(x):
    """Inverse hyperbolic cotangent, with complex outputs for real |x| < 1.

    Example: acoth([-2, 0.5, 2])
    """
    reciprocal = _reciprocal(_numeric(x))
    return _principal(np.arctanh, reciprocal, lambda value: np.abs(value) > 1)


def acsc(x):
    """Inverse cosecant in radians, including complex values inside (-1, 1).

    Example: acsc([-2, -1, 1, 2])
    """
    return asin(_reciprocal(_numeric(x)))


def acscd(x):
    """Inverse cosecant in degrees, including complex angles.

    Example: acscd([-2, -1, 1, 2])
    """
    return rad2deg(acsc(x))


def acsch(x):
    """Inverse hyperbolic cosecant of real and complex values.

    Example: acsch([-2, -1, 1, 2])
    """
    return np.arcsinh(_reciprocal(_numeric(x)))


def asec(x):
    """Inverse secant in radians, including complex values inside (-1, 1).

    Example: asec([-2, -1, 1, 2])
    """
    return acos(_reciprocal(_numeric(x)))


def asecd(x):
    """Inverse secant in degrees, including complex angles.

    Example: asecd([-2, -1, 1, 2])
    """
    return rad2deg(asec(x))


def asech(x):
    """Inverse hyperbolic secant of real and complex values.

    Example: asech([0.25, 0.5, 1])
    """
    return acosh(_reciprocal(_numeric(x)))


def asin(x):
    """Inverse sine in radians, including the complex continuation for real |x| > 1.

    Example: asin([-1, 0, 1])
    """
    return _principal(np.arcsin, _numeric(x), lambda value: np.abs(value) > 1, np.negative)


def asinh(x):
    """Inverse hyperbolic sine of real and complex values.

    Example: asinh([-2, 0, 2])
    """
    return np.arcsinh(_numeric(x))


def atan(x):
    """Inverse tangent in radians for real and complex inputs.

    Example: atan([-1, 0, 1])
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.arctan(_numeric(x))


def _floating_type(first, second):
    return np.dtype(np.float32 if np.dtype(np.float32) in (first.dtype, second.dtype) else np.float64)


def atan2(y, x):
    """Four-quadrant inverse tangent of broadcast-compatible real coordinates.

    The result is in radians. All signed zero pairs return zero.

    Example: atan2([0, 1, 0, -1], [1, 0, -1, 0])
    """
    y, x = _compatible_shapes(_real(y), _real(x))
    dtype = _floating_type(y, x)
    result = np.arctan2(y, x, dtype=dtype)
    return np.where((y == 0) & (x == 0), 0.0, result)[()]


def atanh(x):
    """Inverse hyperbolic tangent, with complex continuation for real |x| > 1.

    Example: atanh([-0.5, 0, 0.5, 2])
    """
    return _principal(np.arctanh, _numeric(x), lambda value: np.abs(value) > 1, lambda value: value)


def cosh(x):
    """Hyperbolic cosine of real and complex values.

    Example: cosh([-1, 0, 1])
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return np.cosh(_numeric(x))


def cot(x):
    """Cotangent of real and complex angles in radians.

    Example: cot([0.1, 0.5, 1])
    """
    return _reciprocal(tan(x))


def _degree_divide(numerator, denominator):
    poles = denominator == 0
    denominator = np.where(poles, 0.0, denominator)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = numerator / denominator
        if np.iscomplexobj(result) and np.any(poles):
            result = np.asarray(result)
            result.real = np.where(poles, np.copysign(np.inf, np.real(numerator)), result.real)
            result.imag = np.where(poles, 0.0, result.imag)
        return result[()]


def cotd(x):
    """Cotangent of angles in degrees with exact poles at real multiples of 180.

    Example: cotd([0, 45, 90, 180])
    """
    return _degree_divide(cosd(x), sind(x))


def coth(x):
    """Hyperbolic cotangent of real and complex values.

    Example: coth([-2, -1, 1, 2])
    """
    return _reciprocal(tanh(x))


def csc(x):
    """Cosecant of real and complex angles in radians.

    Example: csc([0.1, 0.5, 1])
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return _reciprocal(np.sin(_numeric(x)))


def cscd(x):
    """Cosecant of angles in degrees with exact poles at real multiples of 180.

    Example: cscd([30, 90, 180])
    """
    return _degree_divide(1, sind(x))


def _hyperbolic_reciprocal(x, *, cosecant):
    array = _numeric(x)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        if np.iscomplexobj(array):
            return _reciprocal(np.sinh(array) if cosecant else np.cosh(array))
        magnitude = np.abs(array)
        numerator = np.exp(np.log(array.dtype.type(2)) - magnitude)
        # The exponential form retains subnormal results after sinh/cosh
        # would overflow and avoids cancellation near the cosecant pole.
        if cosecant:
            return np.copysign(numerator / -np.expm1(-2 * magnitude), array)
        return numerator / (1 + np.exp(-2 * magnitude))


def csch(x):
    """Hyperbolic cosecant of real and complex values.

    Example: csch([-2, -1, 1, 2])
    """
    return _hyperbolic_reciprocal(x, cosecant=True)


def exp(x):
    """Elementwise natural exponential of real or complex values.

    Example: exp([0, 1, 1j])
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return np.exp(_numeric(x))


def _logarithm(operation, x):
    array = _numeric(x)
    if not np.iscomplexobj(array):
        array = np.where(array == 0, 0.0, array)
    return _principal(operation, array, lambda value: value < 0)


def log(x):
    """Natural logarithm, promoting negative real inputs to principal complex values.

    Example: log([1, 2, -1])
    """
    return _logarithm(np.log, x)


def log10(x):
    """Base-ten logarithm, including the principal complex branch.

    Example: log10([0.1, 1, 10, 100])
    """
    return _logarithm(np.log10, x)


def log2(x, *, nargout=1):
    """Base-two logarithm. Use nargout=2 to dissect real values into mantissa and exponent.

    Example: log2([-3, 1, 10], nargout=2)
    """
    if nargout == 1:
        return _logarithm(np.log2, x)
    if nargout != 2:
        raise ValueError("log2 supports one or two outputs")
    values = _real(x)
    fraction, exponent = np.frexp(values)
    return fraction, exponent.astype(values.dtype)[()]


def _remainder(a, b, *, modulo):
    a, b = _compatible_shapes(_real_array(a), _real_array(b))
    operation = np.remainder if modulo else np.fmod
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        if a.dtype.kind in "iub" and b.dtype.kind in "iub" and np.result_type(a, b).kind != "f":
            result = operation(a, b)
            if modulo:
                return np.where(b == 0, a, result)[()]
            return np.where(b == 0, np.nan, result)[()] if np.any(b == 0) else result

        integer_type = None
        for integer, scalar in ((a, b), (b, a)):
            if integer.dtype.kind in "iu" and integer.dtype.itemsize <= 4:
                if scalar.ndim == 0 and scalar.dtype == np.float64:
                    integer_type = integer.dtype
        dtype = _floating_type(a, b)
        a, b = a.astype(dtype, copy=False), b.astype(dtype, copy=False)
        result = operation(a, b)
        quotient = np.abs(a / b)
        nearest = np.rint(quotient)
        fractional_operand = (a != np.trunc(a)) | (b != np.trunc(b))
        meaningful = (nearest != 0) & (quotient < 2.0 ** np.finfo(dtype).nmant)
        multiple = fractional_operand & meaningful & (np.abs(quotient - nearest) <= np.spacing(quotient))
        result = np.where(multiple, 0.0, result)
        if modulo:
            result = np.where(b == 0, a, result)
        if integer_type is not None and np.isfinite(result).all():
            return _cast_integer(result, integer_type)
        return result[()]


def mod(a, b):
    """Modulo of real arrays. Nonzero results follow the divisor sign. mod(a, 0) is a.

    Example: mod([-4, -1, 7, 9], 3)
    """
    return _remainder(a, b, modulo=True)


def rem(a, b):
    """Remainder of real arrays. Nonzero results follow the dividend sign. rem(a, 0) is NaN.

    Example: rem([-4, -1, 7, 9], 3)
    """
    return _remainder(a, b, modulo=False)


def sec(x):
    """Secant of real or complex angles in radians.

    Example: sec([0, 0.5, 1])
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return _reciprocal(np.cos(_numeric(x)))


def secd(x):
    """Secant of degree angles with exact poles at real odd multiples of 90.

    Example: secd([0, 60, 90])
    """
    return _degree_divide(1, cosd(x))


def sech(x):
    """Hyperbolic secant of real and complex values.

    Example: sech([-1, 0, 1])
    """
    return _hyperbolic_reciprocal(x, cosecant=False)


def sign(x):
    """Real signum or the unit-magnitude phase of a nonzero complex value.

    Example: sign([-3, 0, 2, 3 + 4j])
    """
    array = _numeric_array(x)
    with np.errstate(invalid="ignore"):
        return np.sign(array.astype(float) if array.dtype.kind == "b" else array)


def sinh(x):
    """Hyperbolic sine of real and complex values.

    Example: sinh([-1, 0, 1])
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return np.sinh(_numeric(x))


def tan(x):
    """Tangent of real and complex angles in radians.

    Example: tan([0, 0.25, 0.5])
    """
    with np.errstate(invalid="ignore"):
        return np.tan(_numeric(x))


def tanh(x):
    """Hyperbolic tangent of real and complex values.

    Example: tanh([-1, 0, 1])
    """
    with np.errstate(invalid="ignore"):
        return np.tanh(_numeric(x))


def numeric_elementary_m24_groups():
    return {
        "Elementary math": (
            abs, acos, acosh, acot, acoth, acsc, acscd, acsch, asec, asecd, asech, asin,
            asinh, atan, atan2, atanh, ceil, cosh, cot, cotd, coth, csc, cscd, csch, exp,
            fix, floor, log, log10, log2, mod, rem, round, sec, secd, sech, sign, sinh,
            tan, tanh,
        ),
        "Numeric types": (complex, double, single, logical, int8, int16, int32, uint8, uint16, uint32),
    }
