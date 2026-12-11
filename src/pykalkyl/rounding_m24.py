"""Componentwise rounding of dense numeric arrays."""

import numpy as np

from .array_tools import _signed_integer
from .cast_m24 import _combine_complex, _numeric_array


def _components(operation, x):
    array = _numeric_array(x)
    if np.iscomplexobj(array):
        return _combine_complex(operation(array.real), operation(array.imag), array.dtype)
    return operation(array)[()]


def _directional_round(operation, x):
    def apply(array):
        if array.dtype.kind in "iu":
            return array
        return operation(array.astype(float) if array.dtype.kind == "b" else array)

    return _components(apply, x)


def ceil(x):
    """Round upward to the nearest integer, componentwise on complex inputs.

    Example: ceil([-1.4, 0.5, 2.1])
    """
    return _directional_round(np.ceil, x)


def fix(x):
    """Round toward zero, componentwise on complex inputs.

    Example: fix([-1.4, 0.5, 2.1])
    """
    return _directional_round(np.trunc, x)


def floor(x):
    """Round downward to the nearest integer, componentwise on complex inputs.

    Example: floor([-1.4, 0.5, 2.1])
    """
    return _directional_round(np.floor, x)


def _scale_by_power_of_ten(array, digits):
    # Use two finite power factors so very small values can be rounded
    # at subnormal scales without first creating an infinite factor.
    if np.ndim(digits) == 0 and digits == 0:
        return array
    first = np.clip(digits, -308, 308)
    second = digits - first
    factor = np.power(10.0, np.abs(first))
    extra = np.power(10.0, np.abs(second))
    bigger = (array * extra) * factor
    smaller = (array / extra) / factor
    return np.where(digits >= 0, bigger, smaller)


def _round_digits(array, n, kind, tie_breaker):
    if array.dtype.kind in "iu":
        return array
    dtype = np.dtype(np.float64) if array.dtype.kind == "b" else array.dtype
    value = array.astype(np.float64, copy=False)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        digits = n
        if kind == "significant":
            finite_nonzero = np.isfinite(value) & (value != 0)
            exponent = np.floor(np.log10(np.where(finite_nonzero, np.abs(value), 1)))
            digits = np.clip(n - 1 - exponent, -616, 616)

        scaled = _scale_by_power_of_ten(value, digits)
        magnitude = np.abs(scaled)
        whole = np.floor(magnitude)
        fraction = magnitude - whole
        # Scaling and conversion from decimal input can move a halfway
        # value just beside the tie. Test within one unit of last place.
        spacing = np.spacing(magnitude.astype(dtype)).astype(np.float64)
        is_tie = (fraction > 0) & (np.abs(fraction - 0.5) <= spacing)
        if tie_breaker == "even":
            tie_adds_one = np.remainder(whole, 2) == 1
        elif tie_breaker == "odd":
            tie_adds_one = np.remainder(whole, 2) == 0
        elif tie_breaker == "plusinf":
            tie_adds_one = scaled >= 0
        elif tie_breaker == "minusinf":
            tie_adds_one = scaled < 0
        else:
            tie_adds_one = tie_breaker == "fromzero"

        rounded = np.copysign(whole + np.where(is_tie, tie_adds_one, fraction > 0.5), scaled)
        unscaled = _scale_by_power_of_ten(rounded, -digits)
        actionable = magnitude < 2.0 ** np.finfo(dtype).nmant
        return np.where(actionable, unscaled, value).astype(dtype)


def round(x, n=0, kind="decimals", *, TieBreaker="fromzero"):
    """Round real and imaginary parts to decimal places or significant digits.

    TieBreaker accepts fromzero (default), tozero, even, odd, plusinf and
    minusinf. Negative n rounds to the left of the decimal point.

    Example: round([1.015, -2.125], 2, TieBreaker="even")
    """
    if kind not in ("decimals", "significant"):
        raise ValueError("Rounding kind must be decimals or significant")
    if TieBreaker not in ("fromzero", "tozero", "even", "odd", "plusinf", "minusinf"):
        raise ValueError("Unknown rounding TieBreaker")
    digits = _signed_integer(n, "Number of digits")
    if kind == "significant" and digits <= 0:
        raise ValueError("Significant digit count must be positive")
    digits = max(-616, min(616, digits))
    array = _numeric_array(x)
    if array.dtype.kind in "iub" and (digits != 0 or kind != "decimals"):
        array = array.astype(np.float64)
    return _components(lambda values: _round_digits(values, digits, kind, TieBreaker), array)
