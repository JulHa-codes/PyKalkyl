"""Numeric text formatting and a restricted scalar-expression parser."""

import re

import numpy as np

from .catalog import _integer
from .text_chars_m26 import _from_rows, _strings, ischar
from .text_split_m25 import _DELIMITER_ESCAPES, _ESCAPE


_NUMBER = re.compile(r"(?:[0-9]+(?:\.(?![*/^\\])[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?(?:[ij](?![A-Za-z0-9_]))?")
_TOKEN = re.compile(
    rf"(?P<num>{_NUMBER.pattern})|(?P<name>[A-Za-z][A-Za-z0-9_]*)"
    r"|(?P<op>\.[*/^\\]|[()+\-*/\\^,;\[\]\n])|(?P<space>[^\S\n]+)"
)
_PRECEDENCE = {
    "+": 10, "-": 10, "*": 20, "/": 20, "\\": 20, ".*": 20, "./": 20, ".\\": 20,
    "^": 40, ".^": 40,
}
_CONSTANTS = {
    "pi": np.pi, "eps": np.finfo(float).eps, "i": 1j, "j": 1j,
    "inf": np.inf, "Inf": np.inf, "nan": np.nan, "NaN": np.nan, "true": 1.0, "false": 0.0,
}
_FUNCTIONS = {
    "abs": np.abs, "exp": np.exp, "log": np.lib.scimath.log, "log10": np.lib.scimath.log10,
    "sqrt": np.lib.scimath.sqrt, "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "real": np.real, "imag": np.imag, "conj": np.conj,
}


def _tokens(text):
    tokens = []
    index = 0
    while index < len(text):
        match = _TOKEN.match(text, index)
        if match is None:
            raise ValueError("Invalid notation in numeric text")
        if match.lastgroup != "space":
            tokens.append((match[0], match.start(), match.end()))
        index = match.end()
    return [*tokens, ("", index, index)]


def _calculate(first, operation, second):
    if operation in ("^", ".^"):
        return np.lib.scimath.power(first, second)
    return {
        "+": np.add, "-": np.subtract, "*": np.multiply, ".*": np.multiply,
        "/": np.divide, "./": np.divide,
        "\\": lambda a, b: np.divide(b, a), ".\\": lambda a, b: np.divide(b, a),
    }[operation](first, second)


class _NumericText:
    def __init__(self, text):
        self.tokens = _tokens(text)
        self.index = 0

    @property
    def token(self):
        return self.tokens[self.index][0]

    def advance(self):
        current = self.token
        self.index += 1
        return current

    def take(self, expected):
        if self.token != expected:
            return False
        self.advance()
        return True

    def expect(self, expected):
        if not self.take(expected):
            raise ValueError(f"Missing {expected!r}")

    def _starts_signed_entry(self):
        _, start, end = self.tokens[self.index]
        previous_end = self.tokens[self.index - 1][2]
        return self.token in ("+", "-") and previous_end < start and end == self.tokens[self.index + 1][1]

    def expression(self, minimum=0, *, in_row=False):
        current = self.advance()
        if current in ("+", "-"):
            value = self.expression(30, in_row=in_row)
            left = value if current == "+" else -value
        elif current == "(":
            left = self.expression()
            self.expect(")")
        elif _NUMBER.fullmatch(current):
            left = float(current) if current[-1] not in "ij" else complex(0, float(current[:-1]))
        elif current in _FUNCTIONS and self.take("("):
            left = _FUNCTIONS[current](self.expression())
            self.expect(")")
        elif current in _CONSTANTS:
            left = _CONSTANTS[current]
        else:
            raise ValueError("A scalar number or a permitted arithmetic function is required")
        while self.token in _PRECEDENCE and _PRECEDENCE[self.token] >= minimum:
            if in_row and self._starts_signed_entry():
                break
            operation = self.advance()
            right = self.expression(_PRECEDENCE[operation] + 1, in_row=in_row)
            left = _calculate(left, operation, right)
        return left

    def matrix(self):
        bracketed = self.take("[")
        end = "]" if bracketed else ""
        rows = []
        while self.take("\n"):
            pass
        while self.token != end:
            row = []
            while True:
                row.append(self.expression(in_row=True))
                if self.token in (end, ";", "\n"):
                    break
                if self.take(","):
                    continue
                if self.tokens[self.index - 1][2] >= self.tokens[self.index][1]:
                    raise ValueError("Matrix entry separator is required")
            if rows and len(row) != len(rows[0]):
                raise ValueError("Matrix rows must have the same length")
            rows.append(row)
            if self.token != end:
                self.advance()
                while self.take("\n"):
                    pass
        if bracketed:
            self.expect("]")
            while self.take("\n"):
                pass
        if self.token:
            raise ValueError("Unexpected text after number or matrix")
        return np.asarray(rows) if rows else np.empty((0, 0))


def str2num(text, option=None, method=None, *, Evaluation="restricted", nargout=1):
    """Parse a rectangular numeric matrix with restricted scalar arithmetic.

    Supports literals, complex numbers, parentheses and common scalar math
    functions. Malformed input yields an empty matrix. With nargout=2, also
    returns a success flag. Evaluation='restricted' is the supported mode.

    Example: str2num('[1 -2; 3+2i sqrt(16)]', nargout=2)
    """
    if nargout not in (1, 2):
        raise ValueError("str2num supports one or two outputs")
    if option is not None:
        if option != "Evaluation" or method != "restricted":
            raise ValueError("Use Evaluation='restricted'")
    if Evaluation != "restricted" or (option is None and method is not None):
        raise ValueError("Use Evaluation='restricted'")
    source = _strings(text)
    if source.size != 1:
        raise ValueError("Supply a character vector or a string scalar")
    try:
        with np.errstate(all="ignore"):
            result = _NumericText(source.item().strip()).matrix()
    except (ValueError, ArithmeticError, RecursionError):
        result, success = np.empty((0, 0)), False
    else:
        success = True
    return (result, success) if nargout == 2 else result


def _numeric_matrix(value):
    data = np.asarray(value)
    if data.dtype.kind not in "biufc" or data.ndim > 2:
        raise ValueError("Numeric scalar, vector, or matrix is required")
    return np.atleast_2d(data)


def _float_text(value, precision):
    if np.isnan(value):
        return "NaN"
    if np.isinf(value):
        return "-Inf" if value < 0 else "Inf"
    return format(value, f".{precision}g")


def _complex_text(value, component):
    real = component(value.real)
    sign = "-" if np.signbit(value.imag) else "+"
    return f"{real}{sign}{component(abs(value.imag))}i"


def _fields(value, formatter):
    data = _numeric_matrix(value)
    rows = [[formatter(item) for item in row] for row in data]
    if not data.size:
        return _from_rows([])
    width = [max(map(len, col)) for col in zip(*rows)]
    return _from_rows(["  ".join(word.rjust(w) for word, w in zip(row, width)) for row in rows])


def _rounded_integer_text(value):
    if isinstance(value, (np.integer, np.bool_)):
        return str(int(value))
    if not np.isfinite(value):
        return _float_text(value, 5)
    magnitude = abs(value)
    whole = int(magnitude)
    rounded = whole + (magnitude - whole >= 0.5)
    return str(-int(rounded) if value < 0 else int(rounded))


def int2str(value):
    """Format integers in aligned character rows, rounding real fractions to nearest.

    Example: int2str([[1.5, -3.5], [20, 0]])
    """
    return _fields(np.asarray(value).real, _rounded_integer_text)


_FORMAT = re.compile(r"%(?:[-+ #0]*[0-9]*(?:\.[0-9]+)?[diuoxXfFeEgG]|%)")


def _explicit_format(value, template):
    directives = list(_FORMAT.finditer(template))
    residue = _FORMAT.sub("", template)
    conversions = [match[0] for match in directives if match[0] != "%%"]
    if "%" in residue or len(conversions) != 1:
        raise ValueError("Supply a format with exactly one numeric conversion per value")
    template = _ESCAPE.sub(lambda match: _DELIMITER_ESCAPES[match[1]], template)

    def convert(item):
        return template % (int(item) if conversions[0][-1] in "diuoxX" else item)

    result = [[convert(item) if not np.iscomplexobj(item) else _complex_text(item, convert)
               for item in row] for row in value]
    return _from_rows(["".join(row).lstrip(" ") for row in result])


def num2str(value, formatSpec=None):
    """Format numbers into character rows using significant digits or one printf conversion.

    Use padding or separators in a custom format to delimit consecutive values.

    Example: num2str([[1.234567, 0.009645]], 4)
    """
    data = _numeric_matrix(value)
    if not data.size:
        return _from_rows([])
    if isinstance(formatSpec, str) or ischar(formatSpec):
        template = _strings(formatSpec)
        if template.size != 1:
            raise ValueError("Use a single text format")
        return _explicit_format(data, template.item())
    precision = 5 if formatSpec is None else _integer(formatSpec, 1, "Precision")

    def convert(item):
        if np.iscomplexobj(item):
            return _complex_text(item, lambda component: _float_text(component, precision))
        if formatSpec is None and isinstance(item, (np.integer, np.bool_)):
            return str(int(item))
        return _float_text(item, precision)

    return _fields(data, convert)


def mat2str(value, n=15, option=None):
    """Write a numeric matrix as matrix literal text, with optional class constructor.

    Example: mat2str([[1.5, 2], [3.75, -4]], 5)
    """
    if isinstance(n, str):
        if option is not None:
            raise TypeError("The class option was supplied twice")
        n, option = 15, n
    if option not in (None, "class"):
        raise ValueError("The supported option is 'class'")
    precision = _integer(n, 1, "Precision")
    data = _numeric_matrix(value)

    def convert(item):
        if isinstance(item, np.bool_):
            return ("1" if item else "0") if option else ("true" if item else "false")
        if isinstance(item, np.integer):
            return str(int(item))
        if np.iscomplexobj(item):
            return _complex_text(item, lambda component: _float_text(component, precision))
        return _float_text(item, precision)

    if data.size == 1:
        flattened = convert(data.item(0) if data.dtype.kind not in "biu" else data.flat[0])
    else:
        flattened = "[" + ";".join(" ".join(convert(item) for item in row) for row in data) + "]" if data.size else "[]"
    if option:
        if data.dtype.kind == "b":
            typename = "logical"
        elif isinstance(value, (np.ndarray, np.generic)) and data.dtype.kind in "iu":
            typename = data.dtype.name
        elif data.dtype.type in (np.float32, np.complex64):
            typename = "single"
        else:
            typename = "double"
        flattened = f"{typename}({flattened})"
    return _from_rows([flattened])
