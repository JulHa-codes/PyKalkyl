"""Prefix comparisons, delimited edits, tokenizing, and text alignment."""

import numpy as np

from .catalog import _integer
from .text_chars_m26 import _from_rows, _strings, _to_units, ischar
from .text_search_m25 import _indicator, _position
from .text_values_m25 import _WHITESPACE, _each, _result


def _prefix(first, second, n, folded=False):
    count = _integer(n, 0, "Prefix length")

    def compare(a, b):
        a, b = a[:count], b[:count]
        return a.casefold() == b.casefold() if folded else a == b

    return _each(compare, _strings(first), _strings(second), dtype=bool)


def strncmp(first, second, n):
    """Compare at most the first n characters with singleton expansion.

    Example: strncmp(['sample.csv', 'signal.dat'], 'sample.raw', 6)
    """
    return _prefix(first, second, n)


def strncmpi(first, second, n):
    """Compare text prefixes without regard to case.

    Example: strncmpi(['SAMple', 'ref'], 'sample.csv', 6)
    """
    return _prefix(first, second, n, folded=True)


def _preserve_chars(value, result, width=None):
    if not ischar(value):
        return result
    return _from_rows(np.asarray(result).ravel(order="F").tolist(), width=width)


def _literal_spans(text, start, end, inclusive):
    cursor = 0
    while cursor <= len(text):
        begin = text.find(start, cursor)
        if begin < 0:
            return
        after_start = begin + len(start)
        finish = text.find(end, after_start)
        if finish < 0:
            return
        next_cursor = finish + len(end)
        yield (begin, next_cursor) if inclusive else (after_start, finish)
        cursor = max(next_cursor, begin + 1)


def _boundary(value):
    return _strings(value) if ischar(value) else _indicator(value)


def replaceBetween(value, start, end, newText, option=None, Boundaries=None):
    """Replace all substrings between literal delimiters or one 1-based position range.

    Literal boundaries default to exclusive and positions to inclusive. Use
    Boundaries='inclusive' or 'exclusive' to select how endpoints are treated.

    Example: replaceBetween('run [old] and [old]', '[', ']', 'new')
    """
    if option not in (None, "Boundaries") or Boundaries not in (None, "inclusive", "exclusive"):
        raise ValueError("Boundaries must be 'inclusive' or 'exclusive'")
    left, right = _boundary(start), _boundary(end)
    literal = left.dtype.kind in "OU"
    if literal != (right.dtype.kind in "OU"):
        raise ValueError("Specify two literal delimiters or two numeric positions")
    inclusive = Boundaries == "inclusive" or (Boundaries is None and not literal)

    typed = ischar(value)

    def substitute(text, a, b, replacement):
        if typed:
            text = "".join(chr(int(unit)) for unit in _to_units(text))
            if literal:
                a, b = ("".join(chr(int(unit)) for unit in _to_units(pattern)) for pattern in (a, b))
        if literal:
            spans = _literal_spans(text, a, b, inclusive)
        else:
            low, high = _position(a, len(text)), _position(b, len(text))
            if low > high:
                raise ValueError("Start position must not exceed end position")
            spans = [(low - 1, high) if inclusive else (low, max(low, high - 1))]
        pieces = []
        cursor = 0
        for begin, finish in spans:
            pieces.extend((text[cursor:begin], replacement))
            cursor = finish
        pieces.append(text[cursor:])
        return "".join(pieces)

    result = _each(substitute, _strings(value), left, right, _strings(newText))
    return _preserve_chars(value, result)


def eraseBetween(value, start, end, option=None, Boundaries=None):
    """Delete substrings between literal delimiters or 1-based positions.

    Example: eraseBetween('run [temporary] done', '[', ']', Boundaries='inclusive')
    """
    return replaceBetween(value, start, end, "", option, Boundaries)


def strtok(value, delimiters=None, *, nargout=1):
    """Extract the first token and optionally its remainder.

    Skip leading delimiters and retain the next delimiter in the remainder.
    The delimiter argument is a set of characters, or whitespace by default.

    Example: strtok(' , first;rest', ' ,;', nargout=2)
    """
    if nargout not in (1, 2):
        raise ValueError("strtok supports one or two outputs")
    if delimiters is None:
        separators = _WHITESPACE
    else:
        raw = _strings(delimiters)
        separators = "".join(raw.ravel(order="F"))

    def split_word(word):
        text = word.lstrip(separators) if separators else word
        end = next((i for i, c in enumerate(text) if c in separators), len(text))
        return text[:end], text[end:]

    source = _strings(value)
    tokens, remaining = [], []
    for word in source.flat:
        one, rest = split_word(word)
        tokens.append(one)
        remaining.append(rest)
    result = _preserve_chars(value, _result(tokens, source.shape, str))
    if nargout == 1:
        return result
    return result, _preserve_chars(value, _result(remaining, source.shape, str))


def _code_length(text, typed):
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2 if typed else len(text)


def _pad_to(text, width, length, side, character):
    spaces = max(0, width - length)
    left = spaces if side == "left" else (spaces // 2 if side == "both" else 0)
    return character * left + text + character * (spaces - left)


def strjust(value, side="right"):
    """Move leading and trailing whitespace to justify each entry within its own width.

    Example: strjust(char(['  apple ', 'banana  ']), 'center')
    """
    if side not in ("left", "right", "center"):
        raise ValueError("Side must be 'left', 'right', or 'center'")
    direction = {"left": "right", "right": "left", "center": "both"}[side]
    source = _strings(value)
    typed = ischar(value)

    def justify(text):
        word = text.strip(_WHITESPACE)
        return _pad_to(word, _code_length(text, typed), _code_length(word, typed), direction, " ")

    result = _result([justify(text) for text in source.flat], source.shape, str)
    width = value.shape[1] if typed and value.ndim == 2 else None
    return _preserve_chars(value, result, width)


def pad(value, numberOfCharacters=None, side=None, padCharacter=" "):
    """Pad strings to an explicit width or to the longest input string.

    Use 'left', 'right', or 'both'. An optional padding character defaults to
    a space. Long strings remain unchanged.

    Example: pad(['A', 'long'], 6, 'both', '.')
    """
    if isinstance(numberOfCharacters, str):
        if side is not None:
            if padCharacter != " ":
                raise TypeError("Padding character was supplied twice")
            padCharacter = side
        numberOfCharacters, side = None, numberOfCharacters
    if side is None:
        side = "right"
    if side not in ("left", "right", "both"):
        raise ValueError("Side must be 'left', 'right', or 'both'")
    fill = _strings(padCharacter)
    typed = ischar(value)
    if fill.size != 1 or _code_length(fill.item(), typed) != 1:
        raise ValueError("Supply one padding character")
    source = _strings(value)
    lengths = [_code_length(text, typed) for text in source.flat]
    width = (max(lengths, default=0) if numberOfCharacters is None
             else _integer(numberOfCharacters, 0, "Width"))
    result = _result([_pad_to(text, width, length, side, fill.item())
                      for text, length in zip(source.flat, lengths)], source.shape, str)
    return _preserve_chars(value, result)
