"""Literal search, comparison, replacement and indexing of text."""

import re

import numpy as np

from .catalog import _integer
from .text_values_m25 import _each, _map, _text_array


def _patterns(value):
    return _text_array(value).ravel(order="F").tolist()


def _literal(patterns):
    # An empty list of alternatives never matches. A literal empty string
    # still matches a character boundary.
    alternatives = "|".join(map(re.escape, patterns)) if patterns else "(?!)"
    return re.compile(alternatives)


def _ignore_case(name, value):
    if name not in (None, "IgnoreCase") or not isinstance(value, (bool, np.bool_)):
        raise ValueError("Use IgnoreCase=True or 'IgnoreCase', True")
    return value


def _case_patterns(patterns, name, ignore_case):
    ignore_case = _ignore_case(name, ignore_case)
    values = _patterns(patterns)
    return tuple(s.casefold() for s in values) if ignore_case else tuple(values)


def startsWith(value, pat, option=None, IgnoreCase=False):
    """Test whether each string starts with any supplied literal prefix.

    Example: startsWith(["README.md", "task.py"], ["read", "test"], IgnoreCase=True)
    """
    patterns = _case_patterns(pat, option, IgnoreCase)
    return _map(lambda s: (s.casefold() if IgnoreCase else s).startswith(patterns), value, bool)


def endsWith(value, pat, option=None, IgnoreCase=False):
    """Test whether each string ends with any supplied literal suffix.

    Example: endsWith(["sample.csv", "notes.txt"], [".csv", ".tsv"])
    """
    patterns = _case_patterns(pat, option, IgnoreCase)
    return _map(lambda s: (s.casefold() if IgnoreCase else s).endswith(patterns), value, bool)


def contains_text(value, pattern, *, IgnoreCase=False):
    """Test for any of several literal substrings in each string."""
    patterns = _case_patterns(pattern, None, IgnoreCase)

    def contains_one(text):
        folded = text.casefold() if IgnoreCase else text
        return any(pattern in folded for pattern in patterns)

    return _map(contains_one, value, bool)


def matches(value, pat, option=None, IgnoreCase=False):
    """Test whether each whole string equals one of the literal patterns.

    Example: matches(["red", "Blue", "green tea"], ["RED", "blue"], IgnoreCase=True)
    """
    candidates = frozenset(_case_patterns(pat, option, IgnoreCase))
    return _map(lambda s: (s.casefold() if IgnoreCase else s) in candidates, value, bool)


def count(value, pat, option=None, IgnoreCase=False):
    """Count nonoverlapping literal matches in each string, with optional case folding.

    Example: count(["red blue red", "BLUE"], ["red", "blue"], IgnoreCase=True)
    """
    candidates = _case_patterns(pat, option, IgnoreCase)
    expression = _literal(candidates)
    return _map(lambda s: sum(1 for _ in expression.finditer(s.casefold() if IgnoreCase else s)), value, int)


def _replacement_map(old, new):
    patterns, substitutes = _patterns(old), _patterns(new)
    if len(substitutes) == 1:
        substitutes *= len(patterns)
    if len(patterns) != len(substitutes):
        raise ValueError("Supply one replacement or a replacement for each pattern")
    replacements = {}
    for pattern, substitute in zip(patterns, substitutes):
        replacements.setdefault(pattern, substitute)
    return replacements


def replace(value, old, new):
    """Replace nonoverlapping literal substrings using one or several replacements.

    Example: replace(["tone-1", "tone-2"], ["tone", "-"], ["note", "_"])
    """
    replacements = _replacement_map(old, new)
    expression = _literal(replacements)
    return _map(lambda s: expression.sub(lambda match: replacements[match[0]], s), value)


def erase(value, match):
    """Remove each nonoverlapping occurrence of any literal substring.

    Example: erase(["[alpha]", "{beta}"], ["[", "]", "{", "}"])
    """
    return replace(value, match, "")


def _locations(value, substring):
    if not substring:
        return
    start = value.find(substring)
    while start >= 0:
        yield start
        start = value.find(substring, start + 1)


def strfind(value, pat, option=None, ForceCellOutput=False):
    """Return 1-based positions of every literal match, including overlaps.

    An array input produces an array of position lists. ForceCellOutput=True
    also places the list for a scalar input in a one-element object array.

    Example: strfind(["banana", "bandana"], "ana")
    """
    patterns = _text_array(pat)
    if patterns.ndim != 0:
        raise ValueError("The search pattern must be a single string")
    if option not in (None, "ForceCellOutput") or not isinstance(ForceCellOutput, (bool, np.bool_)):
        raise ValueError("Use ForceCellOutput=True or 'ForceCellOutput', True")
    a = _text_array(value)
    hits = ([start + 1 for start in _locations(s, patterns.item())] for s in a.flat)
    if a.ndim == 0 and not ForceCellOutput:
        return np.asarray(next(hits), dtype=int)
    out = np.empty(a.shape if a.ndim else (1, 1), dtype=object)
    for i, hit in enumerate(hits):
        out.flat[i] = hit
    return out


def strrep(value, old, new):
    """Replace every occurrence of a literal substring, including overlapping matches.

    All matching positions refer to the original text. An empty old string is ignored.

    Example: strrep("22 222 2222", "22", "*")
    """
    def substitute(s, pattern, replacement):
        cursor = 0
        pieces = []
        for start in _locations(s, pattern):
            pieces.extend((s[cursor:start], replacement))
            cursor = start + len(pattern)
        return "".join(pieces) + s[cursor:]

    return _each(substitute, *map(_text_array, (value, old, new)))


def strcmp(first, second):
    """Compare text arrays element by element, with singleton expansion.

    Example: strcmp(["red", "blue"], "blue")
    """
    return _each(lambda a, b: a == b, _text_array(first), _text_array(second), dtype=bool)


def strcmpi(first, second):
    """Compare text arrays element by element without regard to case.

    Example: strcmpi(["red", "blue"], ["RED", "BLue"])
    """
    return _each(lambda a, b: a.casefold() == b.casefold(), _text_array(first), _text_array(second), dtype=bool)


def _indicator(value):
    a = np.asarray(value)
    return a if a.dtype.kind in "iuf" else _text_array(value)


def _position(value, length):
    position = _integer(value, 1, "Character position")
    if position > length:
        raise ValueError("Character position exceeds the string length")
    return position


def _extract_edge(s, position, after):
    if isinstance(position, str):
        offset = s.find(position)
        if offset < 0:
            return ""
        return s[offset + len(position):] if after else s[:offset]
    offset = _position(position, len(s))
    return s[offset:] if after else s[:offset - 1]


def extractAfter(value, position):
    """Extract text after a 1-based position or the first literal match.

    Example: extractAfter(["part:one", "part:two"], ":")
    """
    return _each(lambda s, pos: _extract_edge(s, pos, True), _text_array(value), _indicator(position))


def extractBefore(value, position):
    """Extract text before a 1-based position or the first literal match.

    Example: extractBefore(["first.csv", "second.txt"], ".")
    """
    return _each(lambda s, pos: _extract_edge(s, pos, False), _text_array(value), _indicator(position))


def _literal_ranges(s, start, end, inclusive):
    cursor = 0
    while cursor <= len(s):
        left = s.find(start, cursor)
        if left < 0:
            return
        after_start = left + len(start)
        right = s.find(end, after_start)
        if right < 0:
            return
        after_end = right + len(end)
        yield s[left:after_end] if inclusive else s[after_start:right]
        cursor = max(after_end, left + 1)


def extractBetween(value, start, end, option=None, Boundaries=None):
    """Extract text between literal delimiters or 1-based integer positions.

    Literal boundaries default to exclusive and numeric ones to inclusive.
    A scalar text with scalar literals returns all nonoverlapping pairs in
    a column. Array inputs preserve shape when each string has one pair.

    Example: extractBetween("Run [A] then [B]", "[", "]")
    """
    if option not in (None, "Boundaries") or Boundaries not in (None, "inclusive", "exclusive"):
        raise ValueError("Boundaries must be 'inclusive' or 'exclusive'")
    a, left, right = _text_array(value), _indicator(start), _indicator(end)
    literal = left.dtype.kind in "OU"
    if literal != (right.dtype.kind in "OU"):
        raise ValueError("Use two literal delimiters or two numeric positions")
    inclusive = Boundaries == "inclusive" or (Boundaries is None and not literal)
    if literal and all(v.ndim == 0 for v in (a, left, right)):
        ranges = list(_literal_ranges(a.item(), left.item(), right.item(), inclusive))
        return np.asarray(ranges, dtype=str).reshape(-1, 1)

    def extract(s, start_value, end_value):
        if literal:
            found = list(_literal_ranges(s, start_value, end_value, inclusive))
            if len(found) > 1:
                raise ValueError("Array inputs require at most one literal pair per string")
            return found[0] if found else ""
        low, high = _position(start_value, len(s)), _position(end_value, len(s))
        return s[low - 1:high] if inclusive else s[low:high - 1]

    return _each(extract, a, left, right)


def _insert(s, position, text, after):
    if isinstance(position, str):
        if position:
            replacement = position + text if after else text + position
            return s.replace(position, replacement)
        return text + text.join(s) + (text if s else "")
    offset = _position(position, len(s)) - (not after)
    return s[:offset] + text + s[offset:]


def insertAfter(value, position, newText):
    """Insert text after a 1-based position or after each literal match.

    Example: insertAfter(["A:B:C", "D:E:F"], ":", " ")
    """
    return _each(lambda s, pos, text: _insert(s, pos, text, True),
                 _text_array(value), _indicator(position), _text_array(newText))


def insertBefore(value, position, newText):
    """Insert text before a 1-based position or before each literal match.

    Example: insertBefore("ABC", 2, "-")
    """
    return _each(lambda s, pos, text: _insert(s, pos, text, False),
                 _text_array(value), _indicator(position), _text_array(newText))
