"""Text formatting and console display for core workflows."""

import re

import numpy as np

from .catalog import _integer
from .core_values_m27 import _text_scalar
from .text_chars_m26 import CharArray, char, char_text
from .text_values_m25 import _each, _text_array


_FORMAT = re.compile(r"%[-+ #0]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlL]?[diuoxXfeEgGcs%]")
_ESCAPES = {"a": "\a", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v", "\\": "\\"}


def _tokens(spec):
    spec = re.sub(r"\\([abfnrtv\\])", lambda m: _ESCAPES[m[1]], spec)
    cursor = 0
    for match in _FORMAT.finditer(spec):
        before = spec[cursor:match.start()]
        if "%" in before:
            raise ValueError("Unsupported formatting directive")
        if before:
            yield before, 0
        directive = match.group()
        if directive == "%%":
            yield "%", 0
        elif directive.endswith("%"):
            raise ValueError("Use %% for a literal percent sign")
        else:
            yield directive, 1 + directive.count("*")
        cursor = match.end()
    if "%" in spec[cursor:]:
        raise ValueError("Incomplete formatting directive")
    if cursor < len(spec):
        yield spec[cursor:], 0


def _format_values(values):
    for value in values:
        converted = char_text(value)
        if converted is not None:
            value = converted
        if isinstance(value, str):
            yield value
        else:
            array = np.asarray(value)
            if array.dtype.kind not in "biufcU":
                raise ValueError("Formatting accepts numeric or text values")
            yield from (item.item() for item in array.ravel(order="F"))


def _render(spec, values):
    tokens = list(_tokens(_text_scalar(spec, "Format")))
    values = list(_format_values(values))
    required = sum(count for _, count in tokens)
    if not required:
        return "".join(token for token, _ in tokens)
    if not values:
        prefix = []
        for token, count in tokens:
            if count:
                break
            prefix.append(token)
        return "".join(prefix)
    output, offset = [], 0
    while offset < len(values):
        for text, count in tokens:
            if count:
                if offset == len(values):
                    return "".join(output)
                if len(values) - offset < count:
                    raise ValueError("A formatting directive is missing arguments")
                arguments = values[offset:offset + count]
                if count > 1:
                    arguments[:-1] = [int(a) for a in arguments[:-1]]
                try:
                    output.append(text % tuple(arguments))
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"Invalid argument for {text}: {error}") from None
                offset += count
            else:
                output.append(text)
    return "".join(output)


def sprintf(spec, *values, nargout=1):
    """Format numbers and text with C-style directives and column-major repetition.

    The result uses the format's string or character class. With nargout=2,
    also return an empty error message on success or a message on failure.

    Example: sprintf('mean=%0.2f ± %0.2f', 3.25, 0.4)
    """
    if nargout not in (1, 2):
        raise ValueError("Choose one or two outputs")
    wrap = char if isinstance(spec, CharArray) else str
    try:
        result = wrap(_render(spec, values))
    except (TypeError, ValueError) as error:
        if nargout == 1:
            raise
        return wrap(""), char(str(error))
    return result if nargout == 1 else (result, char(""))


def fprintf(spec, *values):
    r"""Write formatted text to the session console and return its UTF-8 byte count.

    Example: fprintf('sample %d: %.2f\n', 7, 3.5)
    """
    result = _render(spec, values)
    print(result, end="")
    return len(result.encode("utf-8", errors="surrogatepass"))


def disp(value):
    """Display a value in the session console without its variable name.

    Example: disp([2, 4, 6])
    """
    converted = char_text(value)
    print(value if converted is None else converted)


def newline():
    """Return a line-feed character row.

    Example: newline()
    """
    return char("\n")


def blanks(n):
    """Return a character row containing n ASCII spaces.

    Example: blanks(4)
    """
    if isinstance(n, (int, float, np.number)) and np.isreal(n) and n < 0:
        n = 0
    return char(" " * _integer(n, 0, "Length"))


def deblank(value):
    """Remove trailing whitespace and null characters from each text value.

    Example: deblank([' a  ', ' b\t'])
    """
    result = _each(lambda text: str(text).rstrip(" \t\r\n\f\v\0"), _text_array(value))
    return char(result) if isinstance(value, CharArray) else result
