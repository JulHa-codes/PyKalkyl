"""String values and element-wise text transformations."""

import numpy as np

from .catalog import _shape


_WHITESPACE = " \t\n\r\v\f"


def _text_array(value):
    """Validate text without converting mixed Python values to strings."""
    from .text_chars_m26 import char_text

    converted = char_text(value)
    if converted is not None:
        value = converted
    a = np.asarray(value) if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    if a.dtype.kind == "U":
        return a
    if a.dtype.kind == "O" and all(isinstance(s, str) for s in a.flat):
        return a
    raise TypeError("String or an array of strings is required")


def _result(values, shape, dtype=None):
    if not shape and dtype is str:
        return str(values[0])
    array = np.asarray(values, dtype=dtype).reshape(shape)
    return array if array.ndim else array.item()


def _map(operation, a, dtype=str):
    a = _text_array(a)
    return _result([operation(s) for s in a.flat], a.shape, dtype)


def _matrix_text(a):
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 1:
        return a.reshape(1, -1)
    return a


def _broadcast(*arrays):
    if len({a.ndim for a in arrays if a.ndim}) == 1:
        return np.broadcast_arrays(*arrays)
    arrays = [_matrix_text(a) for a in arrays]
    rank = max(a.ndim for a in arrays)
    return np.broadcast_arrays(*(a.reshape(a.shape + (1,) * (rank - a.ndim)) for a in arrays))


def _each(operation, *arrays, dtype=str):
    if all(a.ndim == 0 for a in arrays):
        return _result([operation(*(a.item() for a in arrays))], (), dtype)
    arrays = _broadcast(*arrays)
    return _result([operation(*elements) for elements in zip(*(a.flat for a in arrays))], arrays[0].shape, dtype)


def _numeric_text(number):
    if isinstance(number, (bool, np.bool_)):
        return "true" if number else "false"
    if isinstance(number, (int, np.integer)):
        return str(number)
    if isinstance(number, (complex, np.complexfloating)):
        value = _numeric_text(number.real)
        if number.imag:
            sign = "-" if np.signbit(number.imag) else "+"
            return f"{value}{sign}{_numeric_text(abs(number.imag))}i"
        return value
    if isinstance(number, (float, np.floating)):
        if np.isnan(number):
            return "NaN"
        if np.isinf(number):
            return "-Inf" if number < 0 else "Inf"
        return format(number, ".5g")
    if isinstance(number, str):
        return str(number)
    raise TypeError("string accepts numeric, logical, and text values")


def string(value=""):
    """Convert text, numbers, or logical values to strings element by element.

    Native strings represent scalars and NumPy Unicode arrays represent arrays.

    Example: string([[137, 0.0031], [1e-6, -9]])
    """
    from .text_chars_m26 import char_text

    converted = char_text(value)
    if converted is not None:
        return converted
    a = np.asarray(value) if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    if a.dtype.kind == "U":
        return a.copy() if a.ndim else a.item()
    return _result([_numeric_text(element) for element in a.flat], a.shape, str)


def strings(n, *dimensions):
    """Create an array of empty strings. A single size creates a square array.

    Example: strings(2, 3)
    """
    return np.full(_shape(n, dimensions, square=True), "", dtype=str)


def isstring(value):
    """Test whether a value is a text scalar or an array of text.

    Example: isstring(string([1, 2]))
    """
    from .text_chars_m26 import ischar

    if ischar(value):
        return False
    try:
        _text_array(value)
    except (TypeError, ValueError):
        return False
    return True


def strlength(value):
    """Return the number of Unicode code points in each string.

    Example: strlength(["alpha", "", "β"])
    """
    return _map(len, value, int)


def strtrim(value):
    r"""Remove ordinary whitespace at both ends of each string.

    Example: strtrim(["  alpha ", "\tbeta\n"])
    """
    return _map(lambda s: s.strip(_WHITESPACE), value)


def strip(value, side="both", stripCharacter=None):
    """Trim whitespace or one specified character from either end of each string.

    Use 'left', 'right', or 'both' for side. A character can be supplied
    directly as the second argument, or with the side as the third argument.

    Example: strip(["__one__", "_two_"], "left", "_")
    """
    trim = {"both": str.strip, "left": str.lstrip, "right": str.rstrip}
    if stripCharacter is None and isinstance(side, str) and len(side) == 1:
        side, stripCharacter = "both", side
    if not isinstance(side, str) or side not in trim:
        raise ValueError("Side must be 'both', 'left', or 'right'")
    if stripCharacter is None:
        stripCharacter = _WHITESPACE
    elif not isinstance(stripCharacter, str) or len(stripCharacter) != 1:
        raise ValueError("Supply a single character to trim")
    return _map(lambda s: trim[side](s, stripCharacter), value)


def lower(value):
    """Convert each element to lowercase.

    Example: lower(["HELLO", "ÄÖÜ"])
    """
    return _map(str.lower, value)


def upper(value):
    """Convert each element to uppercase.

    Example: upper(["hello", "äöü"])
    """
    return _map(str.upper, value)


def reverse(value):
    """Reverse the Unicode characters within each string.

    Example: reverse(["abc", "de"])
    """
    return _map(lambda s: s[::-1], value)
