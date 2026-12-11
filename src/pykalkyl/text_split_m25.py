"""Split, join and parse text arrays."""

import re

import numpy as np

from .catalog import _integer
from .text_search_m25 import _literal, _patterns
from .text_values_m25 import _each, _map, _matrix_text, _result, _text_array


_WHITESPACE_RUN = re.compile(r"[ \t\n\r\v\f]+")
_NEWLINE = re.compile(r"\r\n|\n|\r")
_DELIMITER_ESCAPES = {
    "\\": "\\", "0": "\0", "a": "\a", "b": "\b", "f": "\f",
    "n": "\n", "r": "\r", "t": "\t", "v": "\v",
}
_ESCAPE = re.compile(r"\\([\\0abfnrtv])")


def _tokens(text, expression):
    fields, separators = [], []
    cursor = 0
    for match in expression.finditer(text):
        fields.append(text[cursor:match.start()])
        separators.append(match[0])
        cursor = match.end()
    fields.append(text[cursor:])
    return fields, separators


def _with_tokens(rows, shape, axis, length):
    base = np.asarray(rows, dtype=str).reshape(shape + (length,))
    if axis > len(shape):
        base = base.reshape(shape + (1,) * (axis - len(shape)) + (length,))
    out = np.moveaxis(base, -1, axis)
    return out.reshape(out.shape + (1,) * max(0, 2 - out.ndim))


def _split(value, expression, dim, nargout, *, lines=False):
    a = _matrix_text(_text_array(value))
    if lines:
        tail = 1 if a.size == 1 else a.ndim
    else:
        tail = max((i + 1 for i, n in enumerate(a.shape) if n != 1), default=0)
    axis = tail if dim is None else _integer(dim, 1, "Dimension") - 1
    layout = a.shape[:tail]
    fields, delimiters = [], []
    length = None
    for s in a.flat:
        row, separators = _tokens(s, expression)
        if length is None:
            length = len(row)
        if len(row) != length:
            raise ValueError("All strings must split into the same number of parts")
        fields.extend(row)
        if nargout == 2:
            delimiters.extend(separators)
    total = 0 if length is None else length
    new = _with_tokens(fields, layout, axis, total)
    if nargout == 1:
        return new
    return new, _with_tokens(delimiters, layout, axis, max(0, total - 1))


def split(value, delimiter=None, dim=None, *, nargout=1):
    """Split text by whitespace or literal delimiters into equal-size groups.

    Specify a 1-based output dimension or use the first trailing singleton.
    With nargout=2, also return the delimiters that were matched.

    Example: split("north,east;west", [",", ";"], nargout=2)
    """
    if nargout not in (1, 2):
        raise ValueError("split supports one or two outputs")
    expression = _WHITESPACE_RUN if delimiter is None else _literal(_patterns(delimiter))
    return _split(value, expression, dim, nargout)


def splitlines(value):
    r"""Split every string at LF, CRLF, or CR line endings.

    Array elements must contain the same number of line endings.

    Example: splitlines("line one\nline two")
    """
    return _split(value, _NEWLINE, None, 1, lines=True)


def _interleave(parts, delimiters):
    if len(parts) == 0:
        return ""
    return "".join(piece for pair in zip(parts[:-1], delimiters) for piece in pair) + parts[-1]


def strjoin(value, delimiter=" "):
    """Join a vector of text with one delimiter or a separate delimiter per gap.

    Scalar delimiters accept backslash escapes such as backslash-n. Arrays
    of delimiters are taken literally.

    Example: strjoin(["alpha", "beta", "gamma"], [" + ", " = "])
    """
    a = _text_array(value)
    if a.ndim > 2 or (a.ndim == 2 and min(a.shape) > 1):
        raise ValueError("strjoin expects a vector of strings")
    s = a.ravel(order="F").tolist()
    d = _text_array(delimiter)
    if d.ndim == 0:
        separator = _ESCAPE.sub(lambda match: _DELIMITER_ESCAPES[match[1]], d.item())
        return separator.join(s)
    if d.ndim > 2 or (d.ndim == 2 and min(d.shape) > 1) or d.size != max(0, len(s) - 1):
        raise ValueError("Supply a delimiter vector with one element per gap")
    return _interleave(s, d.ravel(order="F").tolist())


def join(value, delimiter=" ", dim=None):
    """Join text along the given 1-based dimension or the last nonsingleton one.

    A delimiter array can have one element per gap and singleton dimensions
    over the other axes. Single-string delimiters are inserted literally.

    Example: join([["one", "two"], ["three", "four"]], " / ")
    """
    if dim is None and isinstance(delimiter, (int, float, np.number)):
        dim, delimiter = delimiter, " "
    original = _text_array(value)
    a = _matrix_text(original)
    if dim is None:
        axis = max((i for i, n in enumerate(a.shape) if n != 1), default=0)
    else:
        axis = _integer(dim, 1, "Dimension") - 1
    d = _text_array(delimiter)
    values = np.moveaxis(a, axis, -1) if axis < a.ndim else a[..., None]
    if d.ndim == 0:
        separator = d.item()
        outputs = [separator.join(values[index].tolist()) for index in np.ndindex(values.shape[:-1])]
    else:
        gaps = max(0, values.shape[-1] - 1)
        d = _matrix_text(d)
        shape = a.shape + (1,) * max(0, axis + 1 - a.ndim)
        target = shape[:axis] + (gaps,) + shape[axis + 1:]
        if d.ndim > len(target):
            raise ValueError("Delimiter dimensions must agree with the input gaps")
        d = d.reshape(d.shape + (1,) * (len(target) - d.ndim))
        if d.shape[axis] != gaps:
            raise ValueError("Supply one delimiter for each gap along the joined dimension")
        delims = np.moveaxis(np.broadcast_to(d, target), axis, -1).reshape(values.shape[:-1] + (gaps,))
        outputs = [_interleave(values[index].tolist(), delims[index].tolist())
                   for index in np.ndindex(values.shape[:-1])]

    if axis < a.ndim:
        shape = a.shape[:axis] + (1,) + a.shape[axis + 1:]
    else:
        shape = a.shape
    if original.ndim == 0 or (original.ndim == 1 and axis == 1):
        return _result(outputs, (), str)
    if original.ndim == 1:
        shape = original.shape
    return _result(outputs, shape, str)


def strcat(*values):
    """Concatenate text element by element, preserving whitespace in string values.

    Example: strcat(["run", "test"], "-", ["01", "02"])
    """
    if not values:
        raise TypeError("Supply at least one string or array")
    return _each(lambda *parts: "".join(parts), *map(_text_array, values))


# Accept decimal and exponent forms with optional thousands-group separators.
_MAGNITUDE = r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?"
_MAGNITUDE = rf"(?:{_MAGNITUDE}|inf(?:inity)?|nan)"
_SIGNED = re.compile(rf"[+-]?{_MAGNITUDE}", re.IGNORECASE)
_COMPLEX = re.compile(
    rf"(?P<real>[+-]?{_MAGNITUDE})\s*(?P<sign>[+-])\s*(?P<imag>{_MAGNITUDE})?\s*[ij]",
    re.IGNORECASE,
)
_IMAGINARY = re.compile(rf"(?P<sign>[+-]?)\s*(?P<imag>{_MAGNITUDE})?\s*[ij]", re.IGNORECASE)


def _parse_number(text):
    text = text.strip()
    if _SIGNED.fullmatch(text):
        return float(text.replace(",", ""))
    parts = _COMPLEX.fullmatch(text)
    real_value = 0.0
    if parts:
        real_value = float(parts["real"].replace(",", ""))
    else:
        parts = _IMAGINARY.fullmatch(text)
    if parts:
        imag_value = float((parts["imag"] or "1").replace(",", ""))
        return complex(real_value, -imag_value if parts["sign"] == "-" else imag_value)
    return float("nan")


def str2double(value):
    """Parse real or complex numbers from text. Invalid entries become NaN.

    Supports decimal, scientific and thousands-group notation, Inf, NaN and
    a trailing i or j for imaginary components.

    Example: str2double(["1,024.5", "3 - 2.5i", "invalid"])
    """
    return _map(_parse_number, value, dtype=None)
