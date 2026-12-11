"""Export a compiled block model as a dependency-free Python module.

The module is translated from the C11 code of :mod:`model_c`, so it has the same structure (``PyKalkylModel``
state, ``pykalkyl_init``, ``pykalkyl_step``, solver stages) and the same arithmetic, operation by operation.
Python floats are IEEE-754 doubles and the ``math`` functions call the same libm, so on the platform that ran
the engine the exported module reproduces the engine's results bit for bit (the tests check this against the
C parity suites).

The translator understands exactly the C subset the generator emits: ``enum``/``#define`` constants, one
``typedef struct``, functions over ``double``, ``int``, ``long long`` and ``unsigned long long`` locals and
arrays, ``if``/``else``, ``for``, ``while``, ``do``/``while``, the ternary operator, casts, ``memcpy``/``memmove``/
``memset`` and the ``<math.h>`` functions. C semantics that differ in Python are kept with small helpers in the
generated module: IEEE division (``c_div``), the C99 results of math domain and range errors, ``round`` half
away from zero, truncating integer ``/`` and ``%`` and 64-bit unsigned wrap-around. Anything else raises
``ModelError`` naming the construct, so an export never silently changes behaviour.

Generated API (mirrors the C API)::

    model = PyKalkylModel(); pykalkyl_init(model)
    pykalkyl_step(model, inputs, outputs)      # outputs: list of PYKALKYL_OUTPUT_COUNT floats, filled in place
    PYKALKYL_LOG = callback                    # optional callback(name, value) for logging blocks

plus a convenience class ``Model`` (``step``, ``run``, ``reset``).
"""

from __future__ import annotations

import keyword
import math
import re
from dataclasses import dataclass, field

from .model_blocks import ModelError

__all__ = ["generate_python", "translate_c"]


# ---------------------------------------------------------------------------------------------------------
# Tokens

_PUNCT = sorted(["<<=", ">>=", "...", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=",
                 "-=", "*=", "/=", "%=", "&=", "|=", "^=", "{", "}", "(", ")", "[", "]", ";", ",", "?", ":",
                 "=", "<", ">", "+", "-", "*", "/", "%", "&", "|", "^", "!", "~", "."], key=len, reverse=True)
_NUMBER = re.compile(
    r"0[xX](?:[0-9a-fA-F]*\.[0-9a-fA-F]*|[0-9a-fA-F]+)[pP][+-]?[0-9]+[fFlL]?"  # hex float
    r"|0[xX][0-9a-fA-F]+[uUlL]*"  # hex integer
    r"|(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[fFlL]?"  # decimal float
    r"|[0-9]+[eE][+-]?[0-9]+[fFlL]?"
    r"|[0-9]+[uUlL]*")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"')


@dataclass
class _Tok:
    kind: str  # ident number string punct pp comment log_begin log_end eof
    text: str
    line: int


def _tokenize(source: str) -> list[_Tok]:
    tokens, i, line, n = [], 0, 1, len(source)
    at_line_start = True
    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            i += 1
            at_line_start = True
            continue
        if ch in " \t\r":
            i += 1
            continue
        if ch == "#" and at_line_start:
            end = source.find("\n", i)
            end = n if end < 0 else end
            tokens.append(_Tok("pp", source[i:end].strip(), line))
            i = end
            continue
        at_line_start = False
        if source.startswith("/*", i):
            end = source.find("*/", i + 2)
            if end < 0:
                raise ModelError("Python export: unterminated comment in the generated C code")
            text = source[i + 2:end]
            tokens.append(_Tok("comment", " ".join(text.split()), line))
            line += text.count("\n")
            i = end + 2
            continue
        if source.startswith("//", i):
            end = source.find("\n", i)
            end = n if end < 0 else end
            tokens.append(_Tok("comment", source[i + 2:end].strip(), line))
            i = end
            continue
        match = _NUMBER.match(source, i)
        if match and (ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit())):
            tokens.append(_Tok("number", match.group(), line))
            i = match.end()
            continue
        match = _IDENT.match(source, i)
        if match:
            tokens.append(_Tok("ident", match.group(), line))
            i = match.end()
            continue
        match = _STRING.match(source, i)
        if match:
            tokens.append(_Tok("string", match.group(), line))
            i = match.end()
            continue
        for punct in _PUNCT:
            if source.startswith(punct, i):
                tokens.append(_Tok("punct", punct, line))
                i += len(punct)
                break
        else:
            raise ModelError(f"Python export: unexpected character {ch!r} in line {line} of the generated C code")
    return tokens


def _preprocess(tokens: list[_Tok]) -> tuple[list[_Tok], list[tuple[str, list[_Tok], int]]]:
    """Resolve conditionals; ``#ifdef PYKALKYL_LOG`` regions become log markers. Returns tokens and defines."""
    out, defines, stack = [], [], []  # stack entries: (kind, active, taken)
    defined = set()

    def active():
        return all(entry[1] for entry in stack)

    for tok in tokens:
        if tok.kind != "pp":
            if active():
                out.append(tok)
            continue
        directive = tok.text[1:].strip()
        word, _, rest = directive.partition(" ")
        rest = rest.strip()
        if word in ("include", "pragma"):
            continue
        if word == "define":
            if not active():
                continue
            body = _tokenize(rest)
            if not body or body[0].kind != "ident":
                raise ModelError(f"Python export: unsupported #define in line {tok.line}")
            name = body[0].text
            if len(body) > 1 and body[1].kind == "punct" and body[1].text == "(" and \
                    rest[len(name):].startswith("("):
                raise ModelError(f"Python export: function-like macro {name} is not supported")
            defined.add(name)
            defines.append((name, body[1:], tok.line))
            continue
        if word in ("ifdef", "ifndef") and rest == "PYKALKYL_LOG":
            if word == "ifndef":
                raise ModelError("Python export: #ifndef PYKALKYL_LOG is not supported")
            stack.append(("log", True, True))
            if active():
                out.append(_Tok("log_begin", "", tok.line))
            continue
        if word in ("if", "ifdef", "ifndef"):
            if word == "if":
                value = _pp_condition(rest, defined)
            else:
                value = (rest in defined) == (word == "ifdef")
            stack.append(("if", value, value))
            continue
        if word == "elif":
            if not stack or stack[-1][0] != "if":
                raise ModelError(f"Python export: unexpected #elif in line {tok.line}")
            _, _, taken = stack.pop()
            value = not taken and _pp_condition(rest, defined)
            stack.append(("if", value, taken or value))
            continue
        if word == "else":
            if not stack or stack[-1][0] != "if":
                raise ModelError(f"Python export: unsupported #else in line {tok.line}")
            _, _, taken = stack.pop()
            stack.append(("if", not taken, True))
            continue
        if word == "endif":
            if not stack:
                raise ModelError(f"Python export: unbalanced #endif in line {tok.line}")
            kind = stack[-1][0]
            stack.pop()
            if kind == "log" and active():
                out.append(_Tok("log_end", "", tok.line))
            continue
        raise ModelError(f"Python export: unsupported preprocessor directive #{word} in line {tok.line}")
    if stack:
        raise ModelError("Python export: unterminated #if in the generated C code")
    out.append(_Tok("eof", "", tokens[-1].line if tokens else 1))
    return out, defines


def _pp_condition(text: str, defined: set[str]) -> bool:
    match = re.fullmatch(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)|defined\s+([A-Za-z_]\w*)", text.strip())
    if not match:
        raise ModelError(f"Python export: unsupported #if condition {text!r}")
    return (match.group(1) or match.group(2)) in defined


# ---------------------------------------------------------------------------------------------------------
# AST

@dataclass
class _Type:
    base: str  # double int u64 void bool or struct:<Name>
    pointer: bool = False


_TYPE_WORDS = {"static", "const", "volatile", "inline", "unsigned", "signed", "long", "int", "double", "float",
               "void", "char", "short", "struct", "extern", "register", "_Bool"}
_TYPEDEF_INTS = {"uint64_t": "u64", "uint32_t": "u64", "int64_t": "int", "int32_t": "int", "size_t": "u64"}


@dataclass
class _Node:
    op: str
    args: tuple = ()
    value: object = None


@dataclass
class _Decl:
    name: str
    type: _Type
    dims: list = field(default_factory=list)  # list of expression nodes
    init: object = None  # node or list (initializer list)


class _Parser:
    def __init__(self, tokens: list[_Tok], typedefs: set[str]):
        self.tokens, self.pos, self.typedefs = tokens, 0, typedefs

    # -- helpers
    def peek(self, offset=0) -> _Tok:
        return self.tokens[min(self.pos + offset, len(self.tokens) - 1)]

    def next(self) -> _Tok:
        tok = self.peek()
        self.pos += 1
        return tok

    def at(self, text, offset=0) -> bool:
        tok = self.peek(offset)
        return tok.kind in ("punct", "ident") and tok.text == text

    def expect(self, text) -> _Tok:
        tok = self.next()
        if tok.text != text or tok.kind not in ("punct", "ident"):
            raise ModelError(f"Python export: expected {text!r} in line {tok.line}, got {tok.text!r}")
        return tok

    def skip_comments(self):
        while self.peek().kind == "comment":
            self.pos += 1

    def fail(self, what) -> ModelError:
        tok = self.peek()
        return ModelError(f"Python export: {what} in line {tok.line} (near {tok.text!r}) is not supported")

    def is_type_start(self, offset=0) -> bool:
        tok = self.peek(offset)
        return tok.kind == "ident" and (tok.text in _TYPE_WORDS or tok.text in self.typedefs
                                        or tok.text in _TYPEDEF_INTS)

    # -- types and declarations
    def type_spec(self) -> tuple[_Type, set[str]]:
        words, qualifiers = [], set()
        struct = None
        while self.is_type_start():
            word = self.next().text
            if word in ("static", "const", "volatile", "inline", "extern", "register"):
                qualifiers.add(word)
            elif word == "struct":
                struct = self.next().text
            else:
                words.append(word)
        if struct is not None and not words:
            return _Type(f"struct:{struct}"), qualifiers
        if not words:
            raise self.fail("declaration without a type")
        if len(words) == 1 and words[0] in self.typedefs:
            return _Type(f"struct:{words[0]}"), qualifiers
        if len(words) == 1 and words[0] in _TYPEDEF_INTS:
            return _Type(_TYPEDEF_INTS[words[0]]), qualifiers
        if "double" in words or "float" in words:
            return _Type("double"), qualifiers
        if "void" in words:
            return _Type("void"), qualifiers
        if "unsigned" in words:
            return _Type("u64"), qualifiers
        return _Type("int"), qualifiers

    def declarators(self, base: _Type, single: bool = False) -> list[_Decl]:
        decls = []
        while True:
            pointer = False
            while self.at("*"):
                self.next()
                pointer = True
                while self.at("const"):
                    self.next()
            name = self.next()
            if name.kind != "ident":
                raise self.fail("declarator")
            dims = []
            while self.at("["):
                self.next()
                dims.append(None if self.at("]") else self.expression())
                self.expect("]")
            init = None
            if self.at("="):
                self.next()
                init = self.initializer()
            decls.append(_Decl(name.text, _Type(base.base, pointer), dims, init))
            if self.at(",") and not single:
                self.next()
                continue
            return decls

    def initializer(self):
        if self.at("{"):
            self.next()
            items = []
            while not self.at("}"):
                self.skip_comments()
                items.append(self.initializer())
                self.skip_comments()
                if self.at(","):
                    self.next()
            self.expect("}")
            return items
        return self.assignment()

    # -- statements
    def statement(self):
        tok = self.peek()
        if tok.kind == "comment":
            self.next()
            return _Node("comment", value=tok.text)
        if tok.kind == "log_begin":
            self.next()
            body = []
            while self.peek().kind != "log_end":
                if self.peek().kind == "eof":
                    raise self.fail("unterminated #ifdef PYKALKYL_LOG")
                body.append(self.statement())
            self.next()
            return _Node("log", (body,))
        if tok.kind == "punct" and tok.text == "{":
            return self.block()
        if tok.kind == "punct" and tok.text == ";":
            self.next()
            return _Node("block", ([],))
        if self.is_type_start():
            base, _ = self.type_spec()
            decls = self.declarators(base)
            self.expect(";")
            return _Node("decl", (decls,))
        if tok.kind == "ident":
            word = tok.text
            if word == "if":
                self.next()
                self.expect("(")
                cond = self.expression()
                self.expect(")")
                then = self.statement()
                other = None
                self.skip_comments_before_else()
                if self.at("else"):
                    self.next()
                    other = self.statement()
                return _Node("if", (cond, then, other))
            if word == "while":
                self.next()
                self.expect("(")
                cond = self.expression()
                self.expect(")")
                return _Node("while", (cond, self.statement()))
            if word == "do":
                self.next()
                body = self.statement()
                self.expect("while")
                self.expect("(")
                cond = self.expression()
                self.expect(")")
                self.expect(";")
                return _Node("do", (body, cond))
            if word == "for":
                self.next()
                self.expect("(")
                init = None
                if self.is_type_start():
                    base, _ = self.type_spec()
                    init = _Node("decl", (self.declarators(base),))
                elif not self.at(";"):
                    init = _Node("expr", (self.expression(),))
                self.expect(";")
                cond = None if self.at(";") else self.expression()
                self.expect(";")
                step = None if self.at(")") else self.expression()
                self.expect(")")
                return _Node("for", (init, cond, step, self.statement()))
            if word == "return":
                self.next()
                value = None if self.at(";") else self.expression()
                self.expect(";")
                return _Node("return", (value,))
            if word in ("break", "continue"):
                self.next()
                self.expect(";")
                return _Node(word)
            if word in ("switch", "goto", "case", "default"):
                raise self.fail(f"'{word}'")
        expr = self.expression()
        self.expect(";")
        return _Node("expr", (expr,))

    def skip_comments_before_else(self):
        offset = 0
        while self.peek(offset).kind == "comment":
            offset += 1
        if offset and self.peek(offset).kind == "ident" and self.peek(offset).text == "else":
            self.pos += offset

    def block(self):
        self.expect("{")
        body = []
        while not self.at("}"):
            if self.peek().kind == "eof":
                raise self.fail("unterminated block")
            body.append(self.statement())
        self.expect("}")
        return _Node("block", (body,))

    # -- expressions (C precedence)
    def expression(self):
        node = self.assignment()
        if self.at(","):
            raise self.fail("comma operator")
        return node

    def assignment(self):
        left = self.conditional()
        tok = self.peek()
        if tok.kind == "punct" and tok.text in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="):
            self.next()
            right = self.assignment()
            return _Node("assign", (left, right), tok.text)
        return left

    def conditional(self):
        cond = self.binary(0)
        if self.at("?"):
            self.next()
            then = self.assignment()
            self.expect(":")
            other = self.conditional()
            return _Node("?:", (cond, then, other))
        return cond

    _LEVELS = (("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="), ("<", "<=", ">", ">="), ("<<", ">>"),
               ("+", "-"), ("*", "/", "%"))

    def binary(self, level):
        if level == len(self._LEVELS):
            return self.unary()
        node = self.binary(level + 1)
        while self.peek().kind == "punct" and self.peek().text in self._LEVELS[level]:
            op = self.next().text
            node = _Node("bin", (node, self.binary(level + 1)), op)
        return node

    def unary(self):
        tok = self.peek()
        if tok.kind == "punct" and tok.text in ("-", "+", "!", "~"):
            self.next()
            return _Node("unary", (self.unary(),), tok.text)
        if tok.kind == "punct" and tok.text in ("++", "--"):
            self.next()
            return _Node("preinc", (self.unary(),), tok.text)
        if tok.kind == "punct" and tok.text == "&":
            self.next()
            return _Node("addr", (self.unary(),))
        if tok.kind == "punct" and tok.text == "*":
            self.next()
            return _Node("deref", (self.unary(),))
        if tok.kind == "ident" and tok.text == "sizeof":
            self.next()
            if self.at("(") and self.is_type_start(1):
                self.next()
                kind, _ = self.type_spec()
                while self.at("*"):
                    self.next()
                self.expect(")")
                return _Node("sizeof_type", value=kind)
            return _Node("sizeof", (self.unary(),))
        if tok.kind == "punct" and tok.text == "(" and self.is_type_start(1):
            self.next()
            kind, _ = self.type_spec()
            pointer = False
            while self.at("*"):
                self.next()
                pointer = True
            self.expect(")")
            return _Node("cast", (self.unary(),), _Type(kind.base, pointer))
        return self.postfix()

    def postfix(self):
        node = self.primary()
        while True:
            if self.at("["):
                self.next()
                index = self.expression()
                self.expect("]")
                node = _Node("index", (node, index))
            elif self.at("("):
                self.next()
                args = []
                while not self.at(")"):
                    args.append(self.assignment())
                    if self.at(","):
                        self.next()
                self.expect(")")
                node = _Node("call", (node, args))
            elif self.at("->") or self.at("."):
                self.next()
                member = self.next()
                node = _Node("member", (node,), member.text)
            elif self.at("++") or self.at("--"):
                op = self.next().text
                node = _Node("postinc", (node,), op)
            else:
                return node

    def primary(self):
        tok = self.next()
        if tok.kind == "number":
            return _Node("num", value=tok.text)
        if tok.kind == "ident":
            return _Node("name", value=tok.text)
        if tok.kind == "string":
            return _Node("str", value=tok.text)
        if tok.kind == "punct" and tok.text == "(":
            node = self.expression()
            self.expect(")")
            return node
        self.pos -= 1
        raise self.fail("expression")


# ---------------------------------------------------------------------------------------------------------
# Python emission

_M64 = (1 << 64) - 1
_PY_RESERVED = set(keyword.kwlist) | set(keyword.softkwlist) | {
    "math", "float", "int", "len", "range", "abs", "bool", "list", "print", "min", "max", "round", "sum",
    "object", "type", "self", "INF", "NAN", "M64", "Model", "PYKALKYL_LOG"}

_HELPERS = {
    "c_div": '''def c_div(a, b):
    """IEEE-754 division (Python raises ZeroDivisionError instead)."""
    try:
        return a / b
    except ZeroDivisionError:
        return NAN if a != a or a == 0 else math.copysign(INF, a) * math.copysign(1.0, b)''',
    "c_idiv": '''def c_idiv(a, b):
    """C integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q''',
    "c_imod": '''def c_imod(a, b):
    """C integer remainder (sign of the dividend)."""
    return a - c_idiv(a, b) * b''',
    "c_floor": '''def c_floor(x):
    return x if x != x or x == 0 or x in (INF, -INF) else float(math.floor(x))''',
    "c_ceil": '''def c_ceil(x):
    if x != x or x == 0 or x in (INF, -INF):
        return x
    r = float(math.ceil(x))
    return -0.0 if r == 0 else r''',
    "c_trunc": '''def c_trunc(x):
    if x != x or x == 0 or x in (INF, -INF):
        return x
    r = float(math.trunc(x))
    return math.copysign(0.0, x) if r == 0 else r''',
    "c_round": '''def c_round(x):
    """C round: half away from zero."""
    if x != x or x == 0 or x in (INF, -INF):
        return x
    a = abs(x)
    f = float(math.floor(a))
    return math.copysign(f + 1.0 if a - f >= 0.5 else f, x)''',
    "c_nearbyint": '''def c_nearbyint(x):
    """Round half to even (default rounding mode)."""
    if x != x or x == 0 or x in (INF, -INF):
        return x
    r = float(round(x))
    return math.copysign(0.0, x) if r == 0 else r''',
    "c_fmod": '''def c_fmod(a, b):
    try:
        return math.fmod(a, b)
    except ValueError:
        return NAN''',
    "c_pow": '''def c_pow(a, b):
    def odd(y):
        return math.isfinite(y) and y == math.floor(y) and math.fmod(y, 2.0) != 0
    try:
        return math.pow(a, b)
    except OverflowError:
        return -INF if a < 0 and odd(b) else INF
    except ValueError:
        if a == 0:
            return math.copysign(INF, a) if odd(b) else INF
        return NAN''',
    "c_fmin": '''def c_fmin(a, b):
    return b if b < a or a != a else a''',
    "c_fmax": '''def c_fmax(a, b):
    return b if b > a or a != a else a''',
    "c_signbit": '''def c_signbit(x):
    return math.copysign(1.0, x) < 0''',
}
_LIBM = ("sqrt", "exp", "expm1", "log", "log10", "log2", "log1p", "sin", "cos", "tan", "asin", "acos", "atan",
         "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "cbrt")
_LIBM_HELPER = '''def _libm(function, odd=False):
    """Wrap a math function so that domain and range errors give the C99 results."""
    def call(x):
        try:
            return function(x)
        except OverflowError:
            return math.copysign(INF, x) if odd else INF
        except ValueError:
            if x == 0 and function in (math.log, math.log10, math.log2):
                return -INF
            if function is math.log1p and x == -1:
                return -INF
            if function is math.atanh and x in (1.0, -1.0):
                return math.copysign(INF, x)
            return NAN
    return call'''
_ODD = {"sinh", "asinh", "atanh", "tan", "expm1", "cbrt"}
_DIRECT = {"fabs": ("abs", "double"), "copysign": ("math.copysign", "double"), "atan2": ("math.atan2", "double"),
           "isfinite": ("math.isfinite", "bool"), "isnan": ("math.isnan", "bool"), "isinf": ("math.isinf", "bool"),
           "hypot": ("math.hypot", "double")}
_HELPER_CALLS = {"floor": "c_floor", "ceil": "c_ceil", "trunc": "c_trunc", "round": "c_round", "fmod": "c_fmod",
                 "pow": "c_pow", "fmin": "c_fmin", "fmax": "c_fmax", "nearbyint": "c_nearbyint",
                 "rint": "c_nearbyint", "signbit": "c_signbit"}
_CONSTANTS = {"HUGE_VAL": ("INF", "double"), "INFINITY": ("INF", "double"), "NAN": ("NAN", "double"),
              "M_PI": ("math.pi", "double"), "M_E": ("math.e", "double"),
              "DBL_EPSILON": ("2.220446049250313e-16", "double"), "DBL_MAX": ("1.7976931348623157e+308", "double"),
              "DBL_MIN": ("2.2250738585072014e-308", "double"), "NULL": ("None", "int")}


@dataclass
class _Var:
    py: str
    type: _Type
    dims: list  # evaluated array dimensions (ints) or [] for scalars


class _Emitter:
    def __init__(self):
        self.lines: list[str] = []
        self.helpers: set[str] = set()
        self.libm: set[str] = set()
        self.constants: dict[str, tuple[str, str, object]] = {}  # C name -> (py, type, int value or None)
        self.structs: dict[str, list[_Decl]] = {}
        self.functions: dict[str, _Type] = {}
        self.globals: dict[str, _Var] = {}
        self.scopes: list[dict[str, _Var]] = []
        self.used: set[str] = set()
        self.function_type: _Type | None = None

    # -- names and scopes
    def declare(self, name: str, kind: _Type, dims: list) -> _Var:
        py = name if name not in _PY_RESERVED and not name.startswith("c_") else f"{name}_"
        live = {var.py for scope in self.scopes for var in scope.values()}
        taken = live | set(self.constants) | set(self.functions) | set(self.globals)
        candidate, number = py, 2
        while candidate in taken:
            candidate = f"{py}_{number}"
            number += 1
        var = _Var(candidate, kind, dims)
        self.scopes[-1][name] = var
        return var

    def lookup(self, name: str) -> tuple[str, _Type, list]:
        for scope in reversed(self.scopes):
            if name in scope:
                var = scope[name]
                return var.py, var.type, var.dims
        if name in self.globals:
            var = self.globals[name]
            return var.py, var.type, var.dims
        if name in self.constants:
            py, kind, _ = self.constants[name]
            return py, _Type(kind), []
        if name in _CONSTANTS:
            py, kind = _CONSTANTS[name]
            return py, _Type(kind), []
        raise ModelError(f"Python export: unknown identifier {name!r} in the generated C code")

    # -- constant evaluation (array sizes, enum values)
    def const_value(self, node) -> int:
        if node.op == "num":
            value = _literal(node.value)[0]
            if not isinstance(value, int):
                raise ModelError("Python export: array sizes must be integers")
            return value
        if node.op == "name":
            if node.value in self.constants and self.constants[node.value][2] is not None:
                return self.constants[node.value][2]
            raise ModelError(f"Python export: {node.value} is not an integer constant")
        if node.op == "?:":
            return self.const_value(node.args[1]) if self.const_value(node.args[0]) else self.const_value(node.args[2])
        if node.op == "bin":
            a, b = self.const_value(node.args[0]), self.const_value(node.args[1])
            ops = {"+": a + b, "-": a - b, "*": a * b, "<": int(a < b), ">": int(a > b), "==": int(a == b),
                   "!=": int(a != b), "<=": int(a <= b), ">=": int(a >= b), "&&": int(bool(a and b)),
                   "||": int(bool(a or b))}
            if node.value in ops:
                return ops[node.value]
            if node.value == "/" and b:
                return int(a / b)
        if node.op == "unary" and node.value == "-":
            return -self.const_value(node.args[0])
        raise ModelError("Python export: unsupported constant expression")

    # -- expressions: returns (code, type) where type is double int u64 bool void str or struct:X
    def expr(self, node) -> tuple[str, str]:
        op = node.op
        if op == "num":
            value, kind = _literal(node.value)
            return _py_number(value, node.value), kind
        if op == "str":
            return node.value, "str"
        if op == "name":
            py, kind, _ = self.lookup(node.value)
            return py, kind.base
        if op == "member":
            target, kind = self.expr(node.args[0])
            return f"{target}.{node.value}", self._member_type(kind, node.value)
        if op == "index":
            target, kind = self.expr(node.args[0])
            index, index_kind = self.expr(node.args[1])
            if index_kind == "double":
                raise ModelError("Python export: array index of type double")
            return f"{target}[{_strip(index)}]", kind
        if op == "call":
            return self.call(node)
        if op == "cast":
            return self.cast(node.args[0], node.value)
        if op == "unary":
            operand, kind = self.expr(node.args[0])
            if node.value == "!":
                return f"(not {operand})" if kind == "bool" else f"({operand} == 0)", "bool"
            if node.value == "+":
                return operand, ("int" if kind == "bool" else kind)
            if node.value == "-":
                if kind == "u64":
                    return f"((-{operand}) & M64)", "u64"
                return f"(-{operand})", ("int" if kind == "bool" else kind)
            if node.value == "~":
                if kind == "double":
                    raise ModelError("Python export: ~ applied to a double")
                return (f"((~{operand}) & M64)", "u64") if kind == "u64" else (f"(~{operand})", "int")
        if op == "?:":
            cond = self.condition(node.args[0])
            then, then_kind = self.expr(node.args[1])
            other, other_kind = self.expr(node.args[2])
            kind = _common(then_kind, other_kind)
            if kind == "double":
                then, other = self.convert(then, then_kind, "double"), self.convert(other, other_kind, "double")
            return f"({then} if {cond} else {other})", kind
        if op == "bin":
            return self.binary(node)
        if op == "assign":
            raise ModelError("Python export: assignment inside an expression is not supported")
        if op in ("preinc", "postinc"):
            raise ModelError("Python export: ++/-- inside an expression is not supported")
        if op in ("addr", "deref", "sizeof", "sizeof_type"):
            raise ModelError(f"Python export: {op} outside memcpy/memmove/memset is not supported")
        raise ModelError(f"Python export: unsupported expression {op}")

    def _member_type(self, kind: str, member: str) -> str:
        if not kind.startswith("struct:"):
            raise ModelError(f"Python export: member access on {kind}")
        for decl in self.structs.get(kind[7:], []):
            if decl.name == member:
                return decl.type.base
        raise ModelError(f"Python export: unknown struct member {member!r}")

    def condition(self, node) -> str:
        code, kind = self.expr(node)
        return _strip(code) if kind == "bool" else f"{code} != 0"

    def truth(self, node) -> str:
        code, kind = self.expr(node)
        return code if kind == "bool" else f"({code} != 0)"

    def convert(self, code: str, source: str, target: str) -> str:
        if source == target or target in ("void", "str") or target.startswith("struct:"):
            return code
        if target == "double":
            if source in ("int", "u64", "bool"):
                if re.fullmatch(r"-?[0-9]+", code):
                    return f"{int(code)}.0"
                return f"float({_strip(code)})"
            return code
        if target == "int":
            if source == "double":
                return f"int({_strip(code)})"
            if source == "bool":
                return f"int({_strip(code)})"
            return code
        if target == "u64":
            if source == "double":
                return f"(int({_strip(code)}) & M64)"
            if source in ("int", "bool"):
                if re.fullmatch(r"[0-9]+|0x[0-9A-Fa-f]+", code):
                    return code
                return f"({code} & M64)"
            return code
        if target == "bool":
            return code if source == "bool" else f"({code} != 0)"
        return code

    def cast(self, operand, kind: _Type) -> tuple[str, str]:
        code, source = self.expr(operand)
        if kind.pointer:
            return code, source
        target = kind.base
        if target == "void":
            return code, "void"
        if target == "double":
            return self.convert(code, source, "double"), "double"
        if target == "int":
            return self.convert(code, source, "int"), "int"
        if target == "u64":
            return self.convert(code, source, "u64"), "u64"
        return code, target

    def binary(self, node) -> tuple[str, str]:
        op = node.value
        if op in ("&&", "||"):
            word = "and" if op == "&&" else "or"
            return f"({self.truth(node.args[0])} {word} {self.truth(node.args[1])})", "bool"
        left, left_kind = self.expr(node.args[0])
        right, right_kind = self.expr(node.args[1])
        if op in ("==", "!=", "<", "<=", ">", ">="):
            return f"({left} {op} {right})", "bool"
        kind = _common(left_kind, right_kind)
        if op in ("<<", ">>"):
            kind = "u64" if left_kind == "u64" else "int"
            if left_kind == "double" or right_kind == "double":
                raise ModelError("Python export: shift of a double")
            return (f"(({left} << {right}) & M64)" if op == "<<" and kind == "u64" else f"({left} {op} {right})"), kind
        if op in ("&", "|", "^"):
            if kind == "double":
                raise ModelError(f"Python export: bitwise {op} on a double")
            return f"({left} {op} {right})", kind
        if op == "/":
            if kind == "double":
                if _nonzero_literal(node.args[1]):
                    return f"({left} / {right})", "double"
                self.helpers.add("c_div")
                return f"c_div({_strip(left)}, {_strip(right)})", "double"
            if kind == "u64":
                return f"({left} // {right})", "u64"
            self.helpers.add("c_idiv")
            return f"c_idiv({_strip(left)}, {_strip(right)})", "int"
        if op == "%":
            if kind == "double":
                raise ModelError("Python export: % on a double")
            if kind == "u64":
                return f"({left} % {right})", "u64"
            self.helpers.update(("c_idiv", "c_imod"))
            return f"c_imod({_strip(left)}, {_strip(right)})", "int"
        if op in ("+", "-", "*"):
            if kind == "u64":
                return f"(({left} {op} {right}) & M64)", "u64"
            return f"({left} {op} {right})", kind
        raise ModelError(f"Python export: unsupported operator {op}")

    def call(self, node) -> tuple[str, str]:
        function, args = node.args
        if function.op != "name":
            raise ModelError("Python export: indirect function call")
        name = function.value
        if name in ("memcpy", "memmove"):
            return self.copy(args), "void"
        if name == "memset":
            return self.fill(args), "void"
        if name == "PYKALKYL_LOG":
            parts = [self.expr(arg)[0] for arg in args]
            return f"PYKALKYL_LOG({', '.join(_strip(part) for part in parts)})", "void"
        codes = [self.expr(arg) for arg in args]
        if name in self.functions:
            return f"{name}({', '.join(_strip(code) for code, _ in codes)})", self.functions[name].base
        doubles = [_strip(self.convert(code, kind, "double")) for code, kind in codes]
        if name in _LIBM:
            self.libm.add(name)
            return f"c_{name}({', '.join(doubles)})", "double"
        if name in _HELPER_CALLS:
            helper = _HELPER_CALLS[name]
            self.helpers.add(helper)
            return f"{helper}({', '.join(doubles)})", "bool" if name == "signbit" else "double"
        if name in _DIRECT:
            target, kind = _DIRECT[name]
            return f"{target}({', '.join(doubles)})", kind
        raise ModelError(f"Python export: unsupported function {name}()")

    def _pointer(self, node) -> tuple[str, str]:
        """(array code, offset code) of a memcpy/memset pointer argument."""
        if node.op == "addr" and node.args[0].op == "index":
            target, _ = self.expr(node.args[0].args[0])
            offset, _ = self.expr(node.args[0].args[1])
            return target, _strip(offset)
        if node.op == "cast":
            return self._pointer(node.args[0])
        code, _ = self.expr(node)
        return code, "0"

    def _count(self, node) -> str:
        """Element count of a byte size expression (sizeof array, n * sizeof(double))."""
        if node.op == "sizeof":
            target = node.args[0]
            if target.op == "name":
                py, _, dims = self.lookup(target.value)
                return str(dims[0]) if dims else f"len({py})"
            raise ModelError("Python export: unsupported sizeof operand")
        if node.op == "bin" and node.value == "*":
            left, right = node.args
            if right.op in ("sizeof_type",) or (right.op == "sizeof" and right.args[0].op == "index"):
                return _strip(self.expr(left)[0])
            if left.op in ("sizeof_type",) or (left.op == "sizeof" and left.args[0].op == "index"):
                return _strip(self.expr(right)[0])
        if node.op == "sizeof_type":
            return "1"
        raise ModelError("Python export: unsupported memcpy/memset size")

    def copy(self, args) -> str:
        if len(args) != 3:
            raise ModelError("Python export: memcpy needs three arguments")
        (dst, a), (src, b), n = self._pointer(args[0]), self._pointer(args[1]), self._count(args[2])
        return f"{dst}[{_slice(a, n)}] = {src}[{_slice(b, n)}]"

    def fill(self, args) -> str:
        if len(args) != 3:
            raise ModelError("Python export: memset needs three arguments")
        dst, a = self._pointer(args[0])
        value, _ = self.expr(args[1])
        if value not in ("0", "0.0"):
            raise ModelError("Python export: memset with a non-zero value")
        n = self._count(args[2])
        kind = self._element_kind(args[0])
        zero = "0.0" if kind == "double" else "0"
        return f"{dst}[{_slice(a, n)}] = [{zero}] * {n}"

    def _element_kind(self, node) -> str:
        base = node.args[0].args[0] if node.op == "addr" and node.args[0].op == "index" else node
        _, kind = self.expr(base)
        return kind

    # -- statements
    def emit(self, text: str, indent: int):
        self.lines.append("    " * indent + text)

    def statements(self, nodes, indent: int):
        start = len(self.lines)
        for node in nodes:
            self.statement(node, indent)
        if not any(line.strip() and not line.strip().startswith("#") for line in self.lines[start:]):
            self.emit("pass", indent)

    def statement(self, node, indent: int):
        op = node.op
        if op == "comment":
            for part in _comment_lines(node.value):
                self.emit(f"# {part}" if part else "#", indent)
            return
        if op == "block":
            self.scopes.append({})
            for child in node.args[0]:
                self.statement(child, indent)
            self.scopes.pop()
            return
        if op == "decl":
            for decl in node.args[0]:
                self.declaration(decl, indent)
            return
        if op == "expr":
            self.expression_statement(node.args[0], indent)
            return
        if op == "if":
            cond, then, other = node.args
            self.emit(f"if {self.condition(cond)}:", indent)
            self.body(then, indent + 1)
            while other is not None:
                if other.op == "if":
                    self.emit(f"elif {self.condition(other.args[0])}:", indent)
                    self.body(other.args[1], indent + 1)
                    other = other.args[2]
                    continue
                if other.op == "block" and len(other.args[0]) == 1 and other.args[0][0].op == "if":
                    other = other.args[0][0]
                    continue
                self.emit("else:", indent)
                self.body(other, indent + 1)
                break
            return
        if op == "while":
            cond, body = node.args
            self.emit(f"while {self.condition(cond)}:", indent)
            self.body(body, indent + 1)
            return
        if op == "do":
            body, cond = node.args
            if _contains(body, "continue"):
                raise ModelError("Python export: continue inside do/while is not supported")
            self.emit("while True:", indent)
            self.body(body, indent + 1)
            self.emit(f"if not ({self.condition(cond)}):", indent + 1)
            self.emit("break", indent + 2)
            return
        if op == "for":
            self.for_loop(node, indent)
            return
        if op == "return":
            value = node.args[0]
            if value is None:
                self.emit("return", indent)
            else:
                code, kind = self.expr(value)
                target = self.function_type.base if self.function_type else kind
                self.emit(f"return {_strip(self.convert(code, kind, target))}", indent)
            return
        if op in ("break", "continue"):
            self.emit(op, indent)
            return
        if op == "log":
            self.emit("if PYKALKYL_LOG is not None:", indent)
            self.scopes.append({})
            self.statements(node.args[0], indent + 1)
            self.scopes.pop()
            return
        raise ModelError(f"Python export: unsupported statement {op}")

    def body(self, node, indent: int):
        self.scopes.append({})
        start = len(self.lines)
        if node.op == "block":
            for child in node.args[0]:
                self.statement(child, indent)
        else:
            self.statement(node, indent)
        if not any(line.strip() and not line.strip().startswith("#") for line in self.lines[start:]):
            self.emit("pass", indent)
        self.scopes.pop()

    def declaration(self, decl: _Decl, indent: int):
        dims = [self.const_value(d) if d is not None else (len(decl.init) if isinstance(decl.init, list) else 0)
                for d in decl.dims]
        if decl.type.pointer and not dims:
            # pointer alias of an array (double *v = model->values;)
            init_code, init_kind = self.expr(decl.init) if decl.init is not None else ("None", decl.type.base)
            var = self.declare(decl.name, _Type(decl.type.base), [])
            self.emit(f"{var.py} = {_strip(init_code)}", indent)
            return
        if dims:
            if len(dims) > 1:
                raise ModelError("Python export: multidimensional arrays are not supported")
            var = self.declare(decl.name, decl.type, dims)
            zero = "0.0" if decl.type.base == "double" else "0"
            if isinstance(decl.init, list):
                items = [self.convert(*self.expr(item), decl.type.base) for item in decl.init]
                items += [zero] * (dims[0] - len(items))
                self.emit_list(var.py, [_strip(item) for item in items], indent)
            else:
                self.emit(f"{var.py} = [{zero}] * {dims[0]}", indent)
            return
        if decl.init is not None:
            code, kind = self.expr(decl.init)
            var = self.declare(decl.name, decl.type, [])
            self.emit(f"{var.py} = {_strip(self.convert(code, kind, decl.type.base))}", indent)
            return
        var = self.declare(decl.name, decl.type, [])
        self.emit(f"{var.py} = {'0.0' if decl.type.base == 'double' else '0'}", indent)

    def emit_list(self, name: str, items: list[str], indent: int):
        text = f"{name} = [{', '.join(items)}]"
        if len(text) + 4 * indent <= 110:
            self.emit(text, indent)
            return
        self.emit(f"{name} = [", indent)
        row: list[str] = []
        for item in items:
            if row and len(", ".join(row + [item])) + 4 * (indent + 1) > 108:
                self.emit(", ".join(row) + ",", indent + 1)
                row = []
            row.append(item)
        if row:
            self.emit(", ".join(row) + ",", indent + 1)
        self.emit("]", indent)

    def expression_statement(self, node, indent: int):
        if node.op == "cast" and node.value.base == "void":
            return  # (void)x;
        if node.op in ("preinc", "postinc"):
            target, kind = self.expr(node.args[0])
            step = "+" if node.value == "++" else "-"
            if kind == "u64":
                self.emit(f"{target} = ({target} {step} 1) & M64", indent)
            else:
                self.emit(f"{target} {step}= 1", indent)
            return
        if node.op == "assign":
            self.assign(node, indent)
            return
        if node.op == "call":
            code, _ = self.expr(node)
            self.emit(_strip(code), indent)
            return
        raise ModelError("Python export: expression statement without effect")

    def assign(self, node, indent: int):
        target_node, value_node = node.args
        if value_node.op == "assign":
            raise ModelError("Python export: chained assignment is not supported")
        target, target_kind = self.expr(target_node)
        if node.value == "=":
            code, kind = self.expr(value_node)
        else:
            code, kind = self.binary(_Node("bin", (target_node, value_node), node.value[:-1]))
        self.emit(f"{target} = {_strip(self.convert(code, kind, target_kind))}", indent)

    def for_loop(self, node, indent: int):
        init, cond, step, body = node.args
        self.scopes.append({})
        simple = self._range(init, cond, step, body)
        if simple is not None:
            var, start, stop, increment = simple
            if init.op == "decl":
                decl = init.args[0][0]
                py = self.declare(decl.name, decl.type, []).py
            else:
                py = var
            self.emit(f"for {py} in range({start}, {stop}{'' if increment == 1 else f', {increment}'}):", indent)
            self.body(body, indent + 1)
            self.scopes.pop()
            return
        if _contains(body, "continue"):
            raise ModelError("Python export: continue inside a general for loop is not supported")
        if init is not None:
            self.statement(init, indent)
        self.emit(f"while {self.condition(cond) if cond is not None else 'True'}:", indent)
        self.scopes.append({})
        start = len(self.lines)
        self.body(body, indent + 1)
        if step is not None:
            self.expression_statement(step, indent + 1)
        del start
        self.scopes.pop()
        self.scopes.pop()

    def _range(self, init, cond, step, body):
        """Match ``for (i = a; i < b; ++i)`` (also <=, >, >=, --, += k, -= k) when the body leaves i alone."""
        if init is None or cond is None or step is None:
            return None
        if init.op == "decl":
            decls = init.args[0]
            if len(decls) != 1 or decls[0].init is None or decls[0].dims or decls[0].type.base == "double":
                return None
            name, start_node = decls[0].name, decls[0].init
        elif init.op == "expr" and init.args[0].op == "assign" and init.args[0].value == "=" \
                and init.args[0].args[0].op == "name":
            name, start_node = init.args[0].args[0].value, init.args[0].args[1]
            if self.lookup(name)[1].base == "double":
                return None
        else:
            return None
        if cond.op != "bin" or cond.value not in ("<", "<=", ">", ">=") or cond.args[0].op != "name" \
                or cond.args[0].value != name or _uses(cond.args[1], name):
            return None
        increment = None
        if step.op in ("preinc", "postinc") and step.args[0].op == "name" and step.args[0].value == name:
            increment = 1 if step.value == "++" else -1
        elif step.op == "assign" and step.value in ("+=", "-=") and step.args[0].op == "name" \
                and step.args[0].value == name and step.args[1].op == "num":
            amount = _literal(step.args[1].value)[0]
            if isinstance(amount, int) and amount > 0:
                increment = amount if step.value == "+=" else -amount
        if increment is None or _assigns(body, name) or _contains(body, "continue_unsafe"):
            return None
        if (increment > 0) != (cond.value in ("<", "<=")):
            return None
        start = _strip(self.expr(start_node)[0])
        bound = _strip(self.expr(cond.args[1])[0])
        if cond.value == "<=":
            bound = f"{bound} + 1"
        elif cond.value == ">=":
            bound = f"{bound} - 1"
        var = self.lookup(name)[0] if init.op != "decl" else name
        return var, start, bound, increment


def _literal(text: str):
    """(value, kind) of a C number literal."""
    lower = text.lower()
    if lower.startswith("0x") and "p" in lower:
        return float.fromhex(text.rstrip("fFlL")), "double"
    if lower.startswith("0x"):
        digits = text.rstrip("uUlL")
        value = int(digits, 16)
        unsigned = "u" in lower[len(digits):] or value > (1 << 63) - 1
        return value, "u64" if unsigned else "int"
    if any(ch in lower for ch in ".e") and not lower.rstrip("ul").isdigit():
        return float(text.rstrip("fFlL")), "double"
    digits = text.rstrip("uUlL")
    return int(digits), "u64" if "u" in lower[len(digits):] else "int"


def _py_number(value, text: str) -> str:
    if isinstance(value, float):
        if value == math.inf:
            return "INF"
        if value == -math.inf:
            return "(-INF)"
        if value != value:
            return "NAN"
        return repr(value)
    if text.lower().startswith("0x"):
        return "0x" + text[2:].rstrip("uUlL").upper()
    return str(value)


def _nonzero_literal(node) -> bool:
    if node.op == "num":
        value = _literal(node.value)[0]
        return isinstance(value, float) and value != 0 and math.isfinite(value)
    if node.op == "unary" and node.value == "-":
        return _nonzero_literal(node.args[0])
    return False


def _common(a: str, b: str) -> str:
    if "double" in (a, b):
        return "double"
    if "u64" in (a, b):
        return "u64"
    return "int"


def _strip(code: str) -> str:
    """Remove one pair of enclosing parentheses when they wrap the whole expression."""
    if not (code.startswith("(") and code.endswith(")")):
        return code
    depth = 0
    for index, ch in enumerate(code):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and index != len(code) - 1:
                return code
    return code[1:-1]


def _slice(start: str, count: str) -> str:
    if start == "0":
        return f":{count}"
    if re.fullmatch(r"[0-9]+", start) and re.fullmatch(r"[0-9]+", count):
        return f"{start}:{int(start) + int(count)}"
    return f"{start}:{start} + {count}"


def _walk(node):
    if isinstance(node, _Node):
        yield node
        for arg in node.args:
            yield from _walk(arg)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk(item)
    elif isinstance(node, _Decl):
        yield from _walk(node.init)


def _contains(node, op: str) -> bool:
    return any(child.op == op for child in _walk(node))


def _uses(node, name: str) -> bool:
    return any(child.op == "name" and child.value == name for child in _walk(node))


def _assigns(node, name: str) -> bool:
    for child in _walk(node):
        if child.op in ("assign", "preinc", "postinc") and child.args[0].op == "name" and child.args[0].value == name:
            return True
        if child.op == "addr" and _uses(child, name):
            return True
    for child in _walk(node):
        if child.op == "decl" and any(decl.name == name for decl in child.args[0]):
            return True
    return False


def _comment_lines(text: str) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > 100:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        lines.append(current)
    return lines or [""]


# ---------------------------------------------------------------------------------------------------------
# Translation unit

def translate_c(source: str, *, title: str = "PyKalkyl block model") -> str:
    """Translate a C translation unit produced by :mod:`model_c` into a Python module (see module docstring)."""
    tokens, defines = _preprocess(_tokenize(source))
    typedefs = set()
    # Pre-scan typedef struct names so declarations of the struct type parse.
    for i, tok in enumerate(tokens):
        if tok.kind == "ident" and tok.text == "typedef":
            depth, j = 0, i + 1
            while j < len(tokens):
                if tokens[j].text == "{":
                    depth += 1
                elif tokens[j].text == "}":
                    depth -= 1
                elif tokens[j].text == ";" and depth == 0:
                    typedefs.add(tokens[j - 1].text)
                    break
                j += 1
    parser = _Parser(tokens, typedefs)
    emitter = _Emitter()
    header: list[str] = []
    body: list[str] = []
    functions: list[tuple[str, _Type, list[_Decl], _Node, list[str]]] = []
    pending_comments: list[str] = []
    globals_code: list[str] = []
    struct_code: list[str] = []

    for name, value_tokens, line in defines:
        sub = _Parser(value_tokens + [_Tok("eof", "", line)], typedefs)
        node = sub.expression() if value_tokens else _Node("num", value="1")
        try:
            code, kind = emitter.expr(node)
        except ModelError:
            raise ModelError(f"Python export: unsupported #define {name}") from None
        try:
            int_value = emitter.const_value(node) if kind in ("int", "u64") else None
        except ModelError:
            int_value = None
        emitter.constants[name] = (name, kind, int_value)
        body.append(f"{name} = {_strip(code)}")

    seen_code = False
    while parser.peek().kind != "eof":
        tok = parser.peek()
        if tok.kind == "comment":
            parser.next()
            (pending_comments if seen_code else header).append(tok.text)
            continue
        seen_code = True
        if tok.kind == "ident" and tok.text == "enum":
            parser.next()
            if parser.peek().kind == "ident":
                parser.next()
            parser.expect("{")
            while not parser.at("}"):
                parser.skip_comments()
                name = parser.next().text
                if parser.at("="):
                    parser.next()
                    node = parser.conditional()
                    value = emitter.const_value(node)
                else:
                    value = 0
                emitter.constants[name] = (name, "int", value)
                body.append(f"{name} = {value}")
                parser.skip_comments()
                if parser.at(","):
                    parser.next()
                parser.skip_comments()
            parser.expect("}")
            parser.expect(";")
            continue
        if tok.kind == "ident" and tok.text == "typedef":
            parser.next()
            parser.expect("struct")
            if parser.peek().kind == "ident":
                parser.next()
            parser.expect("{")
            fields: list[_Decl] = []
            while not parser.at("}"):
                parser.skip_comments()
                base, _ = parser.type_spec()
                fields.extend(parser.declarators(base))
                parser.expect(";")
                parser.skip_comments()
            parser.expect("}")
            alias = parser.next().text
            parser.expect(";")
            emitter.structs[alias] = fields
            struct_code += _struct_class(alias, fields, emitter, pending_comments)
            pending_comments = []
            continue
        kind, qualifiers = parser.type_spec()
        while parser.at("*"):
            parser.next()
        name_tok = parser.next()
        if name_tok.kind != "ident":
            raise parser.fail("top-level declaration")
        if parser.at("("):
            parser.next()
            params: list[_Decl] = []
            if parser.at("void") and parser.peek(1).text == ")":
                parser.next()
            while not parser.at(")"):
                base, _ = parser.type_spec()
                params.extend(parser.declarators(base, single=True))
                if parser.at(","):
                    parser.next()
            parser.expect(")")
            if parser.at(";"):
                parser.next()
                emitter.functions[name_tok.text] = kind
                continue
            emitter.functions[name_tok.text] = kind
            functions.append((name_tok.text, kind, params, parser.block(), pending_comments))
            pending_comments = []
            continue
        # global variable / static table
        parser.pos -= 1
        decls = parser.declarators(kind)
        parser.expect(";")
        for decl in decls:
            emitter.scopes = [{}]
            emitter.lines = []
            emitter.declaration(decl, 0)
            var = emitter.scopes[0][decl.name]
            emitter.globals[decl.name] = var
            globals_code += [f"# {c}" for c in pending_comments] + emitter.lines
            pending_comments = []
        del qualifiers

    function_code: list[str] = []
    for name, kind, params, block, comments in functions:
        emitter.lines = []
        emitter.scopes = [{}]
        emitter.function_type = kind
        names = []
        for param in params:
            dims = []
            var = emitter.declare(param.name, _Type(param.type.base), dims)
            names.append(var.py)
        for comment in comments:
            for part in _comment_lines(comment):
                emitter.lines.append(f"# {part}")
        emitter.lines.append(f"def {name}({', '.join(names)}):")
        emitter.scopes.append({})
        emitter.statements(block.args[0], 1)
        emitter.scopes = []
        function_code += emitter.lines + ["", ""]

    out = ['"""' + title.replace('"""', "'''") + "."]
    out.append("")
    out.append("Generated by PyKalkyl from the C11 code of the model (same structure and arithmetic).")
    out.append("Requires only the Python standard library.")
    header = [comment for comment in header if "FMA" not in comment and not comment.startswith("Generated by")]
    if header:
        out.append("")
    for comment in header:
        out += _comment_lines(comment)
    out.append('"""')
    out += ["", "import math", "", "INF = math.inf", "NAN = math.nan", f"M64 = {hex(_M64).upper().replace('0X', '0x')}",
            "", "# Optional logging hook: PYKALKYL_LOG(name, value) is called for every logged element.",
            "PYKALKYL_LOG = None", ""]
    helper_code = []
    if emitter.libm:
        helper_code.append(_LIBM_HELPER)
        for name in sorted(emitter.libm):
            odd = ", odd=True" if name in _ODD else ""
            target = f"math.{name}" if hasattr(math, name) else None
            if target is None:
                raise ModelError(f"Python export: math.{name} is unavailable")
            helper_code.append(f"c_{name} = _libm({target}{odd})")
    if "c_imod" in emitter.helpers:
        emitter.helpers.add("c_idiv")
    for name in _HELPERS:
        if name in emitter.helpers:
            helper_code.append(_HELPERS[name])
    if helper_code:
        out += ["", "# C99 semantics where Python's math differs (domain errors, rounding, integer division)."]
        for code in helper_code:
            out += [""] + code.split("\n")
        out.append("")
    out += [""] + body + [""]
    if globals_code:
        out += [""] + globals_code + [""]
    out += [""] + struct_code + [""]
    out += function_code
    out += _wrapper(emitter, {name for name, *_ in functions})
    text = "\n".join(out)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.rstrip() + "\n"


def _struct_class(alias: str, fields: list[_Decl], emitter: _Emitter, comments: list[str]) -> list[str]:
    lines = [f"class {alias}:"]
    doc = " ".join(comments) if comments else f"State of the model (C struct {alias})."
    lines.append(f'    """{doc}"""')
    lines.append("")
    lines.append(f"    __slots__ = ({', '.join(repr(f.name) for f in fields)}{',' if len(fields) == 1 else ''})")
    lines.append("")
    lines.append("    def __init__(self):")
    for decl in fields:
        zero = "0.0" if decl.type.base == "double" else "0"
        if decl.dims:
            size = emitter.const_value(decl.dims[0])
            lines.append(f"        self.{decl.name} = [{zero}] * {size}")
        else:
            lines.append(f"        self.{decl.name} = {zero}")
    return lines + ["", ""]


def _wrapper(emitter: _Emitter, functions: set[str]) -> list[str]:
    if not {"pykalkyl_init", "pykalkyl_step"} <= functions:
        return []
    status = emitter.functions["pykalkyl_step"].base == "int"
    consts = emitter.constants
    n_out = "PYKALKYL_OUTPUT_COUNT"
    has_grid = all(name in consts for name in ("PYKALKYL_STEPS", "PYKALKYL_FIXED_STEP", "PYKALKYL_START_TIME"))
    lines = [
        "class Model:",
        '    """Convenience interface: step(inputs) returns the outputs of one major step."""',
        "",
        "    def __init__(self):",
        "        self.data = PyKalkylModel()",
        "        self.stopped = False",
        "        pykalkyl_init(self.data)",
        "",
        "    def reset(self):",
        "        self.data = PyKalkylModel()",
        "        self.stopped = False",
        "        pykalkyl_init(self.data)",
        "",
        "    def step(self, inputs=()):",
        f'        """Perform one major step; inputs holds PYKALKYL_INPUT_COUNT values in Input order."""',
        "        inputs = [float(value) for value in inputs]",
        "        if len(inputs) != PYKALKYL_INPUT_COUNT:",
        '            raise ValueError(f"expected {PYKALKYL_INPUT_COUNT} inputs, got {len(inputs)}")',
        f"        outputs = [0.0] * {n_out}",
    ]
    if status:
        lines += [
            "        status = pykalkyl_step(self.data, inputs, outputs)",
            "        if status == 2:",
            '            raise RuntimeError("An assertion failed in this step")',
            "        if status == 1:",
            "            self.stopped = True",
        ]
    else:
        lines.append("        pykalkyl_step(self.data, inputs, outputs)")
    lines += ["        return outputs", ""]
    if has_grid:
        lines += [
            "    def run(self, inputs=None, steps=PYKALKYL_STEPS + 1):",
            '        """Run from the start time; inputs is None, rows per step or a function f(t). Returns (t, y)."""',
            "        times, rows = [], []",
            "        for index in range(steps):",
            "            t = PYKALKYL_START_TIME + float(self.data.tick) * PYKALKYL_FIXED_STEP",
            "            if inputs is None:",
            "                row = [0.0] * PYKALKYL_INPUT_COUNT",
            "            elif callable(inputs):",
            "                value = inputs(t)",
            "                row = list(value) if hasattr(value, '__iter__') else [value]",
            "            else:",
            "                row = list(inputs[index]) if PYKALKYL_INPUT_COUNT != 1 or hasattr(inputs[index], '__iter__') \\",
            "                    else [inputs[index]]",
            "            times.append(t)",
            "            rows.append(self.step(row))",
            "            if self.stopped:",
            "                break",
            "        return times, rows",
            "",
        ]
    lines += [
        "",
        'if __name__ == "__main__":',
        "    model = Model()",
    ]
    if has_grid:
        lines += [
            "    for t, y in zip(*model.run()):",
            "        print(t, *y)",
        ]
    else:
        lines += ["    print(model.step([0.0] * PYKALKYL_INPUT_COUNT))"]
    return lines


def generate_python(plan) -> str:
    """Return a dependency-free Python module for a compiled model (translated from its C11 code)."""
    from .model_c import generate_c

    source = generate_c(plan)
    name = None
    for line in source.splitlines()[:4]:
        match = re.match(r"/\* Model: ([A-Za-z_]\w*);", line)
        if match:
            name = match.group(1)
    title = f"PyKalkyl block model {name}" if name else "PyKalkyl block model"
    return translate_c(source, title=title)
