"""Translate a conservative subset of .m scripts to editable PyKalkyl Python."""

import keyword
import re
from dataclasses import dataclass


class MScriptImportError(ValueError):
    """A conversion diagnostic in the original source (one-based line and column)."""

    def __init__(self, filename, line, column, message):
        self.filename = filename
        self.line = line
        self.column = column
        self.message = message
        super().__init__(f"{filename}:{line}:{column}: {message}")


class MScriptFunctionError(MScriptImportError):
    """The script calls functions that PyKalkyl lacks or that the importer cannot translate.

    ``functions`` lists every such name once, in order of first use, as dictionaries with the keys
    ``name``, ``available`` (PyKalkyl has a command of that name) and ``lines`` (one-based).
    """

    def __init__(self, filename, line, column, functions):
        self.functions = functions
        super().__init__(filename, line, column, _function_report(functions))


_NUMBER = r"(?:[0-9]+(?:\.(?![*/\\^'.])[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_TOKEN = re.compile(
    rf"(?P<number>{_NUMBER}(?:[ij](?![A-Za-z0-9_]))?)"
    r"|(?P<name>[A-Za-z][A-Za-z0-9_]*)"
    r"|(?P<symbol>\.\.\.|\.[*/\\^']|[+\-*/\\^:;=,()\[\]])"
)
_QUOTED = {quote: re.compile(quote + f"(?:[^{quote}]|{quote}{quote})*" + quote)
           for quote in ("'", '"')}
_M_KEYWORDS = frozenset("""
    arguments break case catch classdef continue else elseif end for function global if
    otherwise parfor persistent return spmd switch try while
""".split())

# The arities are limited to the documented import subset.
_CALLS = {
    "zeros": (1, 2), "ones": (1, 2), "eye": (1, 2), "linspace": (2, 3),
    "size": (1, 2), "numel": (1, 1), "reshape": (3, 3), "sum": (1, 2),
    "mean": (1, 2), "sin": (1, 1), "cos": (1, 1), "sqrt": (1, 1), "fft": (1, 3),
    "logspace": (2, 3), "peaks": (0, 2),
}
_EXTENDED_CALLS = {
    "rng": (0, 2), "rand": (0, None), "randn": (0, None), "randi": (1, None),
    "randperm": (1, 2), "ifft": (1, 4), "gamma": (1, 1), "gammaln": (1, 1),
    "psi": (1, 2), "factorial": (1, 1), "gcd": (2, 2), "lcm": (2, 2),
    "int64": (1, 1), "uint64": (1, 1),
    "datetime": (0, None), "datenum": (1, 6), "datevec": (1, 3), "datestr": (1, 3),
    "year": (1, 2), "month": (1, 2), "day": (1, 2), "posixtime": (1, 1),
    "duration": (1, None), "days": (1, 1), "hours": (1, 1), "minutes": (1, 1),
    "seconds": (1, 1), "timeofday": (1, 1), "isdatetime": (1, 1), "isduration": (1, 1),
    "str2double": (1, 1), "strlength": (1, 1), "lower": (1, 1), "upper": (1, 1),
    "strcmp": (2, 2), "strcmpi": (2, 2), "contains": (2, 2), "startsWith": (2, 2),
    "endsWith": (2, 2), "string": (1, 1),
    "graph": (0, None), "digraph": (0, None), "numnodes": (1, 1), "numedges": (1, 1),
    "expmv": (2, 3), "condest": (1, 2), "sprand": (1, 4), "sprandn": (1, 4),
    "clip": (3, 3), "cov": (1, 4), "iqr": (1, 2), "mode": (1, 2), "quantile": (2, 3),
    "bin2dec": (1, 1), "hex2dec": (1, 1), "str2num": (1, 1), "num2str": (1, 2), "int2str": (1, 1),
    "true": (0, None), "false": (0, None), "Inf": (0, None), "NaN": (0, None), "NaT": (0, None),
    "plus": (2, 2), "uminus": (1, 1), "uplus": (1, 1), "xor": (2, 2),
    "isvarname": (1, 1), "isa": (2, 2), "fileparts": (1, 1), "fullfile": (1, None),
    "isfile": (1, 1), "isfolder": (1, 1), "regexp": (2, None), "regexpi": (2, None),
    "regexprep": (3, None), "regexptranslate": (2, 2), "sprintf": (1, None), "fprintf": (1, None),
    "mustBeFinite": (1, 1), "mustBePositive": (1, 1), "mustBeNonempty": (1, 1),
    "mustBeNonnegative": (1, 1), "mustBeInteger": (1, 1), "mustBeBetween": (3, 4),
}
_EXTENDED_STATEMENTS = {
    "rng", "fprintf", "mustBeFinite", "mustBePositive", "mustBeNonempty",
    "mustBeNonnegative", "mustBeInteger", "mustBeBetween",
}
_STATEMENTS = {
    "disp": (1, 1), "figure": (0, 1), "plot": (1, None), "title": (1, 1),
    "xlabel": (1, 1), "ylabel": (1, 1), "hold": (0, 1), "close": (0, 1),
    "zlabel": (1, 1), "sgtitle": (1, 1), "clf": (0, 1), "grid": (0, 1), "legend": (0, None),
    "xlim": (0, 1), "ylim": (0, 1), "zlim": (0, 1), "axis": (0, 1),
    "subplot": (3, 4), "tiledlayout": (2, 2), "nexttile": (0, 1),
    "scatter": (2, 5), "scatter3": (3, 6), "plot3": (3, 4), "bar": (1, 2), "barh": (1, 2),
    "histogram": (1, 2), "stairs": (1, 3), "stem": (1, 2), "area": (1, 2), "errorbar": (2, 5),
    "semilogx": (1, None), "semilogy": (1, None), "loglog": (1, None),
    "surf": (1, 3), "mesh": (1, 3), "contour": (1, 4), "contourf": (1, 4), "imagesc": (1, 3),
    "colorbar": (0, 1), "colormap": (0, 1), "view": (0, 2), "xline": (1, 3), "yline": (1, 3),
    "exportgraphics": (2, 2),
}
_TEXT_ARGUMENTS = {
    "disp": (0,), "title": (0,), "xlabel": (0,), "ylabel": (0,), "hold": (0,), "close": (0,),
    "sum": (1,), "mean": (1,), "zlabel": (0,), "sgtitle": (0,), "grid": (0,),
    "axis": (0,), "xlim": (0,), "ylim": (0,), "zlim": (0,), "subplot": (3,),
    "plot3": (3,), "scatter": (3, 4), "scatter3": (4, 5), "histogram": (1,), "stairs": (1, 2),
    "errorbar": (4,), "xline": (1, 2), "yline": (1, 2), "colorbar": (0,),
    "colormap": (0,), "exportgraphics": (1,),
}
_TEXT_ONLY = {"title", "xlabel", "ylabel", "zlabel", "sgtitle", "hold", "legend"}
_PLOT_LINES = {"plot", "semilogx", "semilogy", "loglog"}
_COMMAND_STATES = {
    "hold": {"on", "off"}, "grid": {"on", "off", "minor"}, "close": {"all"},
    "legend": {"show", "off"}, "colorbar": {"on", "off"}, "axis": {
        "on", "off", "auto", "manual", "equal", "image", "square", "normal", "tight",
    },
}
_BARE_CALLS = {"figure", "clf", "nexttile"} | _COMMAND_STATES.keys()
_RESERVED_NAMES = _CALLS.keys() | _STATEMENTS.keys()
_CONSTANTS = {
    "pi": "3.141592653589793", "eps": "2.220446049250313e-16",
    "i": "1j", "j": "1j", "inf": "__mscript_float('inf')", "Inf": "__mscript_float('inf')",
    "nan": "__mscript_float('nan')", "NaN": "__mscript_float('nan')",
}
_PRECEDENCE = {
    ":": 10, "+": 20, "-": 20, "*": 30, "/": 30, "\\": 30,
    ".*": 30, "./": 30, ".\\": 30, "^": 50, ".^": 50, "'": 50, ".'": 50,
}
_BINARY_FUNCTIONS = {
    "*": "__mscript_mtimes", "/": "__mscript_mrdivide", "\\": "__mscript_mldivide",
    "./": "__mscript_rdivide", ".\\": "__mscript_ldivide",
    "^": "__mscript_mpower", ".^": "__mscript_power",
}
_POWERS = {"^", ".^"}
_TRANSPOSES = {"'", ".'"}


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    start: int
    end: int


def _tokens(source):
    tokens = []
    position = 0
    while position < len(source):
        character = source[position]
        if character in " \t":
            position += 1
            continue
        if character == "%":
            break
        if character == "'" and tokens and (
            tokens[-1].kind in {"name", "number", "text"}
            or tokens[-1].text in {")", "]", "'", ".'"}
        ):
            token = _Token("symbol", character, position, position + 1)
        elif character in _QUOTED:
            match = _QUOTED[character].match(source, position)
            if match:
                token = _Token("text", match[0], position, match.end())
            else:
                token = _Token("invalid", character, position, position + 1)
        else:
            match = _TOKEN.match(source, position)
            if match:
                token = _Token(match.lastgroup, match[0], position, match.end())
            else:
                token = _Token("invalid", character, position, position + 1)
        tokens.append(token)
        position = token.end
    tokens.append(_Token("end", "", position, position))
    return tokens, source[position:] if position < len(source) else ""


def _number(source):
    # Untyped numeric literals of .m scripts are doubles, even without a decimal point.
    imaginary = source.endswith(("i", "j"))
    digits = source[:-1] if imaginary else source
    if digits.isdecimal():
        digits += ".0"
    return digits + "j" if imaginary else digits


def _function(name, *arguments):
    return f"{name}({', '.join(arguments)})"


class _Line:
    def __init__(self, source, filename, line, defined):
        self.tokens, self.comment = _tokens(source)
        self.filename = filename
        self.line = line
        self.defined = defined
        self.position = 0

    @property
    def token(self):
        return self.tokens[self.position]

    def advance(self):
        token = self.token
        if token.kind != "end":
            self.position += 1
        return token

    def take(self, text):
        if self.token.text == text:
            self.advance()
            return True
        return False

    def expect(self, text):
        if not self.take(text):
            self.error(f"Expected {text!r}")

    def error(self, message, token=None):
        token = self.token if token is None else token
        if token.text == "...":
            message = "Line continuations are outside the supported .m subset"
        raise MScriptImportError(self.filename, self.line, token.start + 1, message)

    def name(self, token):
        if token.text in _M_KEYWORDS or keyword.iskeyword(token.text):
            self.error(f"Unsupported keyword or identifier {token.text!r}", token)
        return token.text

    def statement(self):
        first = self.token
        generated = ""
        if first.kind == "name" and self.tokens[1].text == "=":
            name = self.name(self.advance())
            if name in _RESERVED_NAMES:
                self.error(f"{name!r} is reserved by the .m importer", first)
            self.advance()
            generated = f"{name} = {self.expression()}"
            self.defined.add(name)
        elif first.kind == "name" and first.text in _EXTENDED_STATEMENTS and first.text not in self.defined:
            name = self.advance().text
            generated = self.call(name, first, _EXTENDED_CALLS[name])
        elif first.kind == "name" and first.text in _STATEMENTS:
            name = self.advance().text
            if name in _BARE_CALLS and (self.token.kind == "end" or self.token.text == ";"):
                generated = _function(f"__mscript_{name}")
            elif self.token.kind == "name" and self.token.text in _COMMAND_STATES.get(name, ()):
                generated = _function(f"__mscript_{name}", repr(self.advance().text))
            else:
                generated = self.call(name, first, _STATEMENTS[name])
        elif first.kind != "end":
            if first.kind == "name":
                self.name(first)
            self.error("Expected a single assignment or a supported statement call")
        self.take(";")
        if self.token.kind != "end":
            self.error("Unexpected token after statement")
        if self.comment:
            comment = self.comment[1:]
            if self.line <= 2 and not generated:
                # Keep .m comments from becoming Python source-encoding declarations.
                comment = re.sub(r"coding(?=[:=])", "Coding", comment)
            generated += ("  " if generated else "") + "#" + comment
        return generated

    def expression(self, minimum=0):
        left = self.operand()
        saw_power_or_transpose = False
        while _PRECEDENCE.get(self.token.text, -1) >= minimum:
            token = self.advance()
            operator = token.text
            precedence = _PRECEDENCE[operator]
            if operator in _TRANSPOSES:
                left = _function("__mscript_transpose", left, str(operator == "'"))
                saw_power_or_transpose = True
                continue
            signed_exponent = operator in _POWERS and self.token.text in {"+", "-"}
            if signed_exponent:
                if saw_power_or_transpose:
                    self.error("Parenthesize chained powers or transposes with a signed exponent", token)
                right = self.operand(precedence + 1)
            else:
                right = self.expression(precedence + 1)
            if signed_exponent and self.token.text in _POWERS | _TRANSPOSES:
                self.error("Parenthesize chained powers or transposes with a signed exponent")
            saw_power_or_transpose = operator in _POWERS
            if operator == ":":
                if self.take(":"):
                    left = _function("__mscript_range", left, right, self.expression(precedence + 1))
                else:
                    left = _function("__mscript_range", left, "1.0", right)
                if self.token.text == ":":
                    self.error("A range takes two or three operands")
            elif operator in _BINARY_FUNCTIONS:
                left = _function(_BINARY_FUNCTIONS[operator], left, right)
            else:
                python_operator = "*" if operator == ".*" else operator
                left = f"({left} {python_operator} {right})"
        return left

    def operand(self, unary_precedence=40):
        token = self.advance()
        if token.kind == "number":
            return _number(token.text)
        if token.text in {"+", "-"}:
            return f"({token.text}{self.expression(unary_precedence)})"
        if token.text == "(":
            value = self.expression()
            self.expect(")")
            return value
        if token.text == "[":
            return self.matrix()
        if token.kind == "name":
            name = self.name(token)
            if self.token.text == "(":
                if name in self.defined:
                    return self.call(name, token, (1, 2), indexing=True)
                if name in _CALLS:
                    return self.call(name, token, _CALLS[name])
                if name in _EXTENDED_CALLS:
                    return self.call(name, token, _EXTENDED_CALLS[name])
                self.error(f"Unsupported function or array indexing {name!r}", token)
            if name in self.defined:
                return name
            if name in _CONSTANTS:
                return _CONSTANTS[name]
            self.error(f"Unknown variable {name!r}; define it before using it", token)
        self.error("Expected a supported numeric expression", token)

    def call(self, name, token, arity, *, indexing=False):
        self.expect("(")
        arguments = []
        if not self.take(")"):
            while True:
                argument = self.token
                accepts_text = (not indexing and (name in _EXTENDED_CALLS
                                or len(arguments) in _TEXT_ARGUMENTS.get(name, ())
                                or name == "legend" or name in _PLOT_LINES and bool(arguments)))
                if argument.kind == "text" and accepts_text:
                    self.advance()
                    quote = argument.text[0]
                    value = argument.text[1:-1].replace(quote * 2, quote)
                    if name in {"mean", "sum"} and value != "all":
                        self.error(f"{name!r} accepts only 'all' as a text argument", argument)
                    if name == "hold" and value not in {"on", "off"}:
                        self.error("'hold' accepts only 'on' or 'off' as a text argument", argument)
                    if name == "close" and value != "all":
                        self.error("'close' accepts only 'all' as a text argument", argument)
                    if name == "sprintf" and not arguments and quote == "'":
                        arguments.append(_function("__mscript_char", repr(value)))
                    else:
                        arguments.append(repr(value))
                else:
                    if name in _TEXT_ONLY:
                        self.error(f"{name!r} requires a literal text argument", argument)
                    arguments.append(self.expression())
                if not self.take(","):
                    self.expect(")")
                    break
        if len(arguments) < arity[0] or arity[1] is not None and len(arguments) > arity[1]:
            self.error(f"Unsupported argument count for {name!r}", token)
        if indexing:
            return _function("__mscript_index", name, *arguments)
        return _function(f"__mscript_{name}", *arguments)

    def matrix(self):
        if self.take("]"):
            return "__mscript_zeros(0)"
        rows = []
        width = None
        while True:
            first = self.token
            row = [self.matrix_entry()]
            while self.token.text not in {";", "]"}:
                previous = self.tokens[self.position - 1]
                if not self.take(","):
                    if self.token.kind == "end" or self.token.start == previous.end:
                        self.error("Expected a matrix entry separator or closing ']'")
                row.append(self.matrix_entry())
            if width is None:
                width = len(row)
            elif len(row) != width:
                self.error("Matrix literal rows must have the same length", first)
            rows.append("[" + ", ".join(row) + "]")
            if self.take("]"):
                return "__mscript_array([" + ", ".join(rows) + "])"
            self.expect(";")

    def matrix_entry(self):
        sign = ""
        if self.token.text in {"+", "-"}:
            prefix = self.advance()
            if self.token.start != prefix.end:
                self.error("A matrix literal sign must touch its numeric entry", prefix)
            sign = prefix.text
        token = self.advance()
        if token.kind != "number":
            self.error("Matrix literals accept only numeric entries", token)
        value = sign + _number(token.text)
        if self.token.text in {"+", "-"} and self.token.start == token.end:
            imaginary = self.tokens[self.position + 1]
            if (
                not token.text.endswith(("i", "j")) and imaginary.kind == "number"
                and imaginary.text.endswith(("i", "j")) and imaginary.start == self.token.end
            ):
                value += " " + self.advance().text + " " + _number(self.advance().text)
        return value


_SUPPORTED_FUNCTIONS = _CALLS.keys() | _EXTENDED_CALLS.keys() | _STATEMENTS.keys()
# Session commands that exist only as methods of a running session (see Session.commands).
_SESSION_COMMANDS = frozenset("""
    clear cd pwd addpath rmpath path genpath which save load savemat loadmat help syms
""".split())


def _plural(count, word):
    return f"{count} {word}" + ("" if count == 1 else "s")


def _line_list(lines):
    shown = ", ".join(map(str, lines[:8])) + (", …" if len(lines) > 8 else "")
    return ("line " if len(lines) == 1 else "lines ") + shown


def _entries(entries, limit=15):
    shown = [f"  • {entry['name']} ({_line_list(entry['lines'])})" for entry in entries[:limit]]
    if len(entries) > limit:
        shown.append(f"  • … and {len(entries) - limit} more")
    return shown


def _function_report(functions):
    missing = [entry for entry in functions if not entry["available"]]
    untranslated = [entry for entry in functions if entry["available"]]
    parts = []
    if missing:
        parts.append(f"The script uses {_plural(len(missing), 'function')} that PyKalkyl does not provide "
                     "and that the script does not define:")
        parts += _entries(missing)
    if untranslated:
        parts.append(f"{_plural(len(untranslated), 'function').capitalize()} "
                     f"{'exists' if len(untranslated) == 1 else 'exist'} in PyKalkyl "
                     "but cannot be translated from .m code yet:")
        parts += _entries(untranslated)
    advice = []
    if missing:
        advice.append("Replace the missing functions with available commands (search them in Help), "
                      "or, if they are your own functions from other files, provide them as Python functions.")
    if untranslated:
        advice.append("Remove the untranslatable calls before importing and add them to the generated "
                      "Python afterwards, where every PyKalkyl command can be called directly.")
    return "\n".join(parts + [" ".join(advice)])


def _default_available():
    from . import catalog, data_import
    from .model_api import ModelRegistry
    from .plots import PlotStore
    from .studio_api import StudioRegistry

    return frozenset(catalog.numeric_functions()) | PlotStore().commands().keys() \
        | data_import.commands().keys() | ModelRegistry().commands().keys() \
        | StudioRegistry().commands().keys() | _SESSION_COMMANDS


def _statement_starts(tokens):
    """Indices of tokens that begin a statement: the first token and those after a top-level ',' or ';'."""
    depth = 0
    starts = [0]
    for index, token in enumerate(tokens):
        if token.text in {"(", "[", "{"}:
            depth += 1
        elif token.text in {")", "]", "}"}:
            depth = max(0, depth - 1)
        elif token.text in {",", ";"} and depth == 0:
            starts.append(index + 1)
    return set(starts)


def _function_uses(lines):
    """Map each name used like a function call to its first column and lines, ignoring names the script defines.

    A script defines a name by assigning it (``x = ...``, ``[a, b] = ...``, ``for k = ...``), by declaring it
    (``global``/``persistent``) or in a ``function`` line (name, inputs and outputs).
    """
    defined = set()
    scanned = []
    for line in lines:
        tokens, _ = _tokens(line)
        if any(token.text == "..." for token in tokens):
            tokens = tokens[:next(i for i, token in enumerate(tokens) if token.text == "...")]
            tokens.append(_Token("end", "", len(line), len(line)))
        scanned.append(tokens)
        names = [token for token in tokens if token.kind == "name"]
        if names and names[0].text in {"function", "global", "persistent"}:
            defined.update(token.text for token in names[1:])
            continue
        for index, token in enumerate(tokens[:-1]):
            following = tokens[index + 1]
            if token.kind == "name" and following.text == "=" and tokens[index + 2].text != "=" and (
                index == 0 or tokens[index - 1].text != "="
            ):
                defined.add(token.text)
        # Outputs of a multiple assignment: [a, b] = ...
        for index, token in enumerate(tokens):
            if token.text == "]" and tokens[index + 1].text == "=" and tokens[index + 2].text != "=":
                opening = max((i for i in range(index) if tokens[i].text == "["), default=None)
                if opening is not None:
                    defined.update(t.text for t in tokens[opening:index] if t.kind == "name")
    uses = {}
    for number, tokens in enumerate(scanned, 1):
        names = [token for token in tokens if token.kind == "name"]
        if names and names[0].text in {"function", "global", "persistent"}:
            continue
        starts = _statement_starts(tokens)
        literal = False  # inside the text arguments of command syntax
        for index, token in enumerate(tokens):
            if index in starts:
                literal = False
            name = token.text
            if literal or token.kind != "name" or name in _M_KEYWORDS:
                continue
            following = tokens[index + 1]
            command = index in starts and name not in defined and (
                following.kind == "end" or following.text in {";", ","} or (
                    following.kind in {"name", "number", "text"} and following.start > token.end
                    and tokens[index + 2].text != "="
                )
            )
            if command and following.kind != "end" and following.text not in {";", ","}:
                # Command syntax such as "format long" or "axis equal": the arguments are text.
                literal = True
            if name in defined or name in _CONSTANTS:
                continue
            previous = tokens[index - 1] if index else None
            if previous is not None and previous.kind == "invalid" and previous.text != "@" \
                    and previous.end == token.start:
                continue  # field or method after ".", or the tail of a name the importer cannot read
            called = command or following.text == "(" or previous is not None and previous.text == "@"
            uses.setdefault(name, [token.start + 1, [], called])
            entry = uses[name]
            entry[2] = entry[2] or called
            if not entry[1] or entry[1][-1] != number:
                entry[1].append(number)
    return {name: (column, numbers, called) for name, (column, numbers, called) in uses.items()}


def _check_functions(lines, filename, available):
    """Raise ``MScriptFunctionError`` listing every function the import cannot handle."""
    uses = {name: use for name, use in _function_uses(lines).items() if name not in _SUPPORTED_FUNCTIONS}
    if not uses:
        return
    if available is None:
        available = _default_available()
    functions = []
    first = None
    for name, (column, numbers, called) in uses.items():
        known = name in available
        # A bare name that is not a command is left to the "Unknown variable" diagnostic.
        if not called and not known:
            continue
        functions.append({"name": name, "available": known, "lines": numbers})
        if first is None:
            first = numbers[0], column
    if functions:
        raise MScriptFunctionError(filename, *first, functions)


def translate(source: str, filename: str = "<m-script>", available=None) -> str:
    """Convert the supported subset, keeping generated lines aligned with the original.

    ``available`` is the collection of command names of the target session; by default the commands
    of a new session. Before any translation every function call is checked against it.
    """
    if not isinstance(source, str):
        raise TypeError(".m source must be text")
    normalized = source.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    for number, line in enumerate(lines, 1):
        if "\x00" in line:
            raise MScriptImportError(filename, number, line.index("\x00") + 1, "Unexpected NUL character")
        if line.strip() in {"%{", "%}"}:
            column = line.index("%") + 1
            raise MScriptImportError(filename, number, column, "Block comments are outside the supported .m subset")
    _check_functions(lines, filename, available)
    output = []
    defined = set()
    for number, line in enumerate(lines, 1):
        parser = _Line(line, filename, number, defined)
        try:
            output.append(parser.statement())
        except RecursionError:
            parser.error("Expression is nested too deeply")
    python = "\n".join(output)
    try:
        compile(python, filename, "exec", dont_inherit=True)
    except (SyntaxError, RecursionError) as error:
        number = getattr(error, "lineno", None) or 1
        column = len(lines[number - 1]) - len(lines[number - 1].lstrip(" \t")) + 1
        raise MScriptImportError(filename, number, column, "Expression is too complex to translate") from None
    return python


def _matrix(value):
    import numpy as np

    array = np.atleast_2d(value)
    if array.ndim != 2 or array.dtype.kind not in "buifc":
        raise ValueError(".m imports operate on numeric scalars and 2D arrays")
    return array


def _scalar(value):
    array = _matrix(value)
    if array.size != 1:
        raise ValueError("Scalar in the imported .m expression is required")
    return array.item()


def _m_mtimes(left, right):
    left, right = _matrix(left), _matrix(right)
    if left.size == 1:
        return left.item() * (right.item() if right.size == 1 else right)
    if right.size == 1:
        return left * right.item()
    return left @ right


def _m_rdivide(left, right):
    import numpy as np

    return np.divide(left, right)


def _m_ldivide(left, right):
    return _m_rdivide(right, left)


def _m_mldivide(left, right):
    from . import catalog

    left, right = _matrix(left), _matrix(right)
    if left.size == 1:
        return _m_ldivide(left.item(), right)
    if left.shape[0] != left.shape[1]:
        raise ValueError("Imported .m matrix division requires a square coefficient matrix")
    return catalog.linsolve(left, right)


def _m_mrdivide(left, right):
    if _matrix(right).size == 1:
        return _m_rdivide(left, _scalar(right))
    return _m_mldivide(_matrix(right).T, _matrix(left).T).T


def _m_power(base, exponent):
    import numpy as np

    base, exponent = np.asarray(base), np.asarray(exponent)
    real_inputs = not np.iscomplexobj(base) and not np.iscomplexobj(exponent)
    if real_inputs:
        with np.errstate(invalid="ignore"):
            fractional = np.isfinite(exponent) & (np.trunc(exponent) != exponent)
        if np.any((base < 0) & fractional):
            base = base.astype(complex)
    result = np.power(base, exponent)
    if real_inputs:
        # .m arithmetic propagates real NaNs even when the other operand is a unit base or a zero exponent.
        missing = np.isnan(base) | np.isnan(exponent)
        if np.any(missing):
            result = np.where(missing, np.nan, result)
    return result


def _m_mpower(base, exponent):
    import numpy as np

    base = _matrix(base)
    exponent = _scalar(exponent)
    if base.size == 1:
        return _m_power(base.item(), exponent)
    return np.linalg.matrix_power(base, _signed_integer(exponent, "Matrix exponent"))


def _m_transpose(value, conjugate):
    matrix = _matrix(value)
    return matrix.conj().T if conjugate else matrix.T


def _signed_integer(value, label):
    from math import isfinite
    from numbers import Real

    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or int(value) != value:
        raise ValueError(f"{label} must be a finite real integer in an .m import")
    return int(value)


def _m_range(start, step, stop):
    import numpy as np

    first = _signed_integer(_scalar(start), "Range start")
    increment = _signed_integer(_scalar(step), "Range step")
    last = _signed_integer(_scalar(stop), "Range end")
    if max(abs(first), abs(increment), abs(last)) > 2**53:
        raise ValueError(".m import range operands must be exactly representable as doubles")
    count = max(0, (last - first) // increment + 1) if increment else 0
    return (first + increment * np.arange(count, dtype=np.int64)).astype(float).reshape(1, -1)


def _m_index(value, *indices):
    from .catalog import _integer

    matrix = _matrix(value)
    offsets = tuple(_integer(_scalar(index), 1, ".m index") - 1 for index in indices)
    if len(offsets) == 1:
        row_count, column_count = matrix.shape
        if offsets[0] >= row_count * column_count:
            raise IndexError("Linear .m index exceeds the array bounds")
        column, row = divmod(offsets[0], row_count)
        offsets = row, column
    return matrix[offsets]


def _m_linspace(start, stop, n=100):
    from . import catalog

    return catalog.linspace(_scalar(start), _scalar(stop), _scalar(n)).reshape(1, -1)


def _m_size(value, dim=None):
    from . import catalog

    matrix = _matrix(value)
    if dim is None:
        return catalog.array([matrix.shape], dtype=float)
    return float(catalog.size(matrix, _scalar(dim)))


def _m_reshape(value, rows, columns):
    from . import catalog

    matrix = _matrix(value)
    dimensions = []
    for size in (rows, columns):
        array = _matrix(size)
        if array.shape == (0, 0):
            dimensions.append(-1)
        else:
            dimensions.append(catalog._integer(_scalar(size), 0, "Reshape size"))
    return catalog.reshape(matrix, *dimensions)


def _m_reduce(operation, value, dim=None):
    matrix = _matrix(value)
    if dim is None:
        if matrix.shape == (0, 0):
            return operation(matrix, "all")
        return operation(matrix)
    return operation(matrix, dim if isinstance(dim, str) else _scalar(dim))


def _m_fft(value, n=None, dim=None):
    from . import catalog

    matrix = _matrix(value)
    if n is not None:
        n = None if _matrix(n).shape == (0, 0) else _scalar(n)
    if dim is not None:
        dim = _scalar(dim)
    return catalog.fft(matrix, n, dim)


def runtime_functions(plots):
    """Return the reserved aliases used by generated code in a PyKalkyl session."""
    from functools import partial

    from . import catalog

    commands = {
        "float": float, "disp": print, "array": catalog.array,
        "linspace": _m_linspace, "size": _m_size, "reshape": _m_reshape,
        "numel": _m_numel,
        "sum": partial(_m_reduce, catalog.sum), "mean": partial(_m_reduce, catalog.mean),
        "fft": _m_fft,
        "mtimes": _m_mtimes, "mldivide": _m_mldivide, "mrdivide": _m_mrdivide,
        "rdivide": _m_rdivide, "ldivide": _m_ldivide, "power": _m_power,
        "mpower": _m_mpower, "transpose": _m_transpose, "range": _m_range,
        "index": _m_index,
    }
    numeric = catalog.numeric_functions()
    commands.update({name: numeric[name] for name in _EXTENDED_CALLS})
    commands["char"] = numeric["char"]
    commands["fileparts"] = partial(numeric["fileparts"], nargout=1)
    for name in ("sin", "cos", "sqrt", "peaks"):
        commands[name] = numeric[name]
    for name in ("zeros", "ones", "eye"):
        commands[name] = _scalar_arguments(numeric[name])
    commands["logspace"] = _scalar_arguments(numeric["logspace"])
    commands.update({name: command for name, command in plots.commands().items() if name in _STATEMENTS})
    commands["figure"] = _scalar_arguments(plots.figure)
    commands["close"] = _close_figure(plots.close)
    return {f"__mscript_{name}": function for name, function in commands.items()}


def _m_numel(value):
    return float(_matrix(value).size)


def _scalar_arguments(function):
    def invoke(*arguments):
        return function(*(_scalar(argument) for argument in arguments))

    return invoke


def _close_figure(close):
    def invoke(figure=None):
        return close(figure if figure is None or isinstance(figure, str) else _scalar(figure))

    return invoke
