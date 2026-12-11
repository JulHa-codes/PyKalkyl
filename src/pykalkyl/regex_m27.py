"""Regular-expression matching, replacement and text splitting."""

import re

import numpy as np

from .container_types_m26 import CellArray
from .core_values_m27 import _text_scalar
from .text_chars_m26 import CharArray, char
from .text_values_m25 import _broadcast, _each, _text_array


_OUTPUTS = ("start", "end", "tokenextents", "match", "tokens", "names", "split")
_FLAGS = {
    "ignorecase": (re.IGNORECASE, True), "matchcase": (re.IGNORECASE, False),
    "dotall": (re.DOTALL, True), "dotexceptnewline": (re.DOTALL, False),
    "lineanchors": (re.MULTILINE, True), "stringanchors": (re.MULTILINE, False),
    "freespacing": (re.VERBOSE, True), "literalspacing": (re.VERBOSE, False),
}


def _cell(values):
    values = list(values)
    return CellArray((1, len(values)), values)


def _options(options, *, ignore=False):
    flags = re.DOTALL | (re.IGNORECASE if ignore else 0)
    once = empty = False
    outputs = []
    for option in options:
        option = _text_scalar(option, "Regular expression option").casefold()
        if option in _FLAGS:
            flag, enable = _FLAGS[option]
            flags = flags | flag if enable else flags & ~flag
        elif option == "once":
            once = True
        elif option in ("emptymatch", "noemptymatch"):
            empty = option == "emptymatch"
        elif option in _OUTPUTS:
            outputs.append(option)
        else:
            raise ValueError(f"Unsupported regular expression option {option!r}")
    return flags, once, empty, outputs


def _pattern(expression, flags):
    # Accept named captures written (?<name>...) and back references written \k<name>.
    expression = re.sub(r"(?<!\\)\(\?<([A-Za-z_]\w*)>", r"(?P<\1>", expression)
    expression = re.sub(r"(?<!\\)\\k<([A-Za-z_]\w*)>", r"(?P=\1)", expression)
    try:
        return re.compile(expression, flags)
    except re.error as error:
        raise ValueError(str(error)) from None


def _separated(source, matches, wrap):
    completed = []
    previous = 0
    for m in matches:
        completed.append(wrap(source[previous:m.start()]))
        previous = m.end()
    completed.append(wrap(source[previous:]))
    return _cell(completed)


def _matches(pattern, source, once, empty):
    got = (item for item in pattern.finditer(source) if empty or item.start() != item.end())
    if once:
        first = next(got, None)
        return [first] if first is not None else []
    return list(got)


def _match_outputs(source, pattern, matches, outputs, once, wrap):
    offsets = None
    if wrap is char and any(ord(character) > 0xFFFF for character in source):
        offsets = np.r_[0, np.cumsum([1 + (ord(character) > 0xFFFF) for character in source])]

    def index(position):
        return position if offsets is None else int(offsets[position])

    def vector(numbers):
        values = np.fromiter(numbers, dtype=np.int64, count=len(matches))
        return int(values[0]) if once and len(values) else values
    result = []
    for field in outputs:
        if field == "start":
            value = vector(index(item.start()) + 1 for item in matches)
        elif field == "end":
            value = vector(index(item.end()) for item in matches)
        elif field == "tokenextents":
            values = [np.array([(index(start) + 1, index(end)) if start >= 0 else (0, 0)
                                for start, end in item.regs[1:]], dtype=int).reshape(-1, 2)
                      for item in matches]
            value = values[0] if once and values else _cell(values)
        elif field == "match":
            values = [wrap(item.group()) for item in matches]
            value = values[0] if once and values else _cell(values)
        elif field == "tokens":
            values = [_cell(wrap(token or "") for token in item.groups()) for item in matches]
            value = values[0] if once and values else _cell(values)
        elif field == "names":
            value = {name: (wrap(matches[0].group(name) or "") if once and matches else
                            _cell(wrap(item.group(name) or "") for item in matches))
                     for name in pattern.groupindex}
        else:
            value = _separated(source, matches, wrap)
        result.append(value)
    return result


def _regex(value, expression, options, nargout, ignore=False):
    sources, expressions = _text_array(value), _text_array(expression)
    flags, once, empty, outputs = _options(options, ignore=ignore)
    if nargout is not None and (int(nargout) != nargout or not 1 <= nargout <= len(_OUTPUTS)):
        raise ValueError("Choose up to seven outputs")
    if not outputs:
        outputs = _OUTPUTS[:1 if nargout is None else int(nargout)]
    elif nargout is not None and nargout != len(outputs):
        raise ValueError("The output count must match the explicit output selectors")
    wrap = char if isinstance(value, CharArray) else str

    compiled = {}

    def one(source, pattern):
        source, expression = str(source), str(pattern)
        if expression not in compiled:
            compiled[expression] = _pattern(expression, flags)
        pattern = compiled[expression]
        return _match_outputs(source, pattern, _matches(pattern, source, once, empty), outputs, once, wrap)

    if sources.ndim == expressions.ndim == 0:
        got = one(sources.item(), expressions.item())
    else:
        sources, expressions = _broadcast(sources, expressions)
        shape = sources.shape
        rows = [one(source, pattern) for source, pattern in zip(sources.ravel(order="F"), expressions.ravel(order="F"))]
        dims = (1, *shape) if len(shape) == 1 else shape
        got = [CellArray(dims, (row[k] for row in rows)) for k in range(len(outputs))]
    return got[0] if len(got) == 1 else tuple(got)


def regexp(value, expression, *options, nargout=None):
    r"""Match regular expressions and return 1-based offsets or selected match information.

    Supports once, case, line anchors, dot behavior, free spacing and named
    captures. Choose start, end, tokenExtents, match, tokens, names, or split.

    Example: regexp('Item-120; Item-95', r'Item-(\d+)', 'start', 'tokens')
    """
    return _regex(value, expression, options, nargout)


def regexpi(value, expression, *options, nargout=None):
    """Match regular expressions case-insensitively, using regexp's output forms.

    Example: regexpi('AaBb', 'a', 'match')
    """
    return _regex(value, expression, options, nargout, ignore=True)


_REFERENCE = re.compile(r"\$(\d+|[A-Za-z_]\w*|\$)")


def _replacement(template, match):
    def group(reference):
        index = reference[1]
        if index == "$":
            return "$"
        try:
            return match.group(int(index) if index.isascii() and index.isdecimal() else index) or ""
        except IndexError:
            raise ValueError(f"Unknown replacement capture {index!r}") from None
    return _REFERENCE.sub(group, template)


def regexprep(value, expression, replacement, *options):
    r"""Replace regex matches, expanding $1, $name, $0 or $$ in replacement text.

    Pattern arrays are processed in sequence. Use once for one match per
    pattern. Embedded code in replacement text is unsupported.

    Example: regexprep('item-123', r'([a-z]+)-(\d+)', '$2-$1')
    """
    flags, once, empty, outputs = _options(options)
    if outputs:
        raise ValueError("Output selectors apply only to regexp and regexpi")
    patterns, values = _text_array(expression), _text_array(replacement)
    count = patterns.size
    if values.size not in (1, count):
        raise ValueError("Supply one replacement or one per expression")
    if any(("$" + "{") in item for item in values.flat):
        raise ValueError("Replacement only supports numeric or named capture references")
    rules = [(_pattern(str(pattern), flags), str(values.flat[0 if values.size == 1 else i]))
             for i, pattern in enumerate(patterns.flat)]

    def replace(value):
        source = str(value)
        for pattern, template in rules:
            matches = _matches(pattern, source, once, empty)
            parts, previous = [], 0
            for item in matches:
                parts.extend((source[previous:item.start()], _replacement(template, item)))
                previous = item.end()
            parts.append(source[previous:])
            source = "".join(parts)
        return source

    result = _each(replace, _text_array(value))
    return char(result) if isinstance(value, CharArray) else result


def regexptranslate(operation, value):
    """Convert wildcard * and ? or escape a literal value for use as a regex.

    Example: regexptranslate('wildcard', '*.mat')
    """
    operation = _text_scalar(operation, "Operation")
    if operation not in ("wildcard", "escape"):
        raise ValueError("Choose wildcard or escape")
    def translate(s):
        escaped = re.escape(str(s))
        return escaped.replace(r"\*", ".*").replace(r"\?", ".") if operation == "wildcard" else escaped
    result = _each(translate, _text_array(value))
    return char(result) if isinstance(value, CharArray) else result


def strsplit(value, delimiters=None, *, CollapseDelimiters=True, DelimiterType="Simple", nargout=1):
    """Split scalar text at whitespace, literal separators or regular expressions.

    Delimiters collapse by default. Use nargout=2 to also return matched
    separator texts, and DelimiterType='RegularExpression' for regex separators.

    Example: strsplit('1::2:3', ':', nargout=2)
    """
    if nargout not in (1, 2) or not isinstance(CollapseDelimiters, (bool, np.bool_)):
        raise ValueError("Select one or two outputs and a logical collapse option")
    mode = _text_scalar(DelimiterType, "Delimiter type").casefold()
    if mode not in ("simple", "regularexpression"):
        raise ValueError("Use Simple or RegularExpression delimiters")
    source = _text_scalar(value, "Input")
    if delimiters is None:
        expression = r"[ \t\r\n\f\v]"
    else:
        parts = list(map(str, _text_array(delimiters).flat))
        if not parts or any(part == "" for part in parts):
            raise ValueError("Delimiters must be nonempty")
        expression = "|".join(re.escape(part) if mode == "simple" else f"(?:{part})" for part in parts)
    if CollapseDelimiters:
        expression = f"(?:{expression})+"
    matches = list(_pattern(expression, re.DOTALL).finditer(source))
    wrap = char if isinstance(value, CharArray) else str
    split = _separated(source, matches, wrap)
    return split if nargout == 1 else (split, _cell(wrap(match.group()) for match in matches))
