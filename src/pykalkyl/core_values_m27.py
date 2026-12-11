"""Data classes, names, constants, arithmetic and file paths."""

import inspect
import os
from pathlib import Path
import re
import sys

import numpy as np
from scipy import sparse

from .cast_m24 import _numeric_array
from .catalog import _shape
from .container_types_m26 import CellArray, TableArray, StructArray
from .elementary_m24 import _compatible_shapes
from .numeric_storage_m26 import _format
from .text_chars_m26 import CharArray, _unit_matrix, char
from .text_values_m25 import _each, _map, _text_array, string


_KEYWORDS = tuple(sorted("""
    break case catch classdef continue else elseif end for function global
    if otherwise parfor persistent return spmd switch try while
""".split()))
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_BUILTINS = {
    "b": "logical", "i": "int64", "u": "uint64", "f": "double", "c": "double",
    "U": "string", "M": "datetime", "m": "duration",
}


def _class_name(value):
    if isinstance(value, CharArray):
        return "char"
    if isinstance(value, CellArray):
        return "cell"
    if isinstance(value, TableArray):
        return "table"
    if isinstance(value, StructArray) or isinstance(value, dict):
        if isinstance(value, dict):
            for key, permitted in (
                ("GraphType", ("graph", "digraph")), ("type", ("timetable", "categorical", "calendarDuration")),
            ):
                tag = value.get(key)
                if isinstance(tag, str) and tag in permitted:
                    return tag
        return "struct"
    if isinstance(value, str):
        return "string"
    if type(value) in (int, float, complex):
        return "double"
    if isinstance(value, (np.ndarray, np.generic, list, tuple, bool)) or sparse.issparse(value):
        dtype = value.dtype if sparse.issparse(value) else np.asarray(value).dtype
        if dtype.kind in "iu":
            return "double" if isinstance(value, (list, tuple)) else dtype.name
        if dtype in (np.float32, np.complex64):
            return "single"
        return _BUILTINS.get(dtype.kind, "object")
    return type(value).__name__


def _class_is(value, name):
    kind = _class_name(value)
    if name == kind:
        return True
    if name == "float":
        return kind in ("single", "double")
    if name == "integer":
        return kind in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
    if name == "numeric":
        return _class_is(value, "float") or _class_is(value, "integer")
    if name == "tabular":
        return kind in ("table", "timetable")
    if _is_user_object(value):
        return any(parent.__name__ == name for parent in type(value).__mro__)
    return False


def _text_scalar(value, label):
    result = _text_array(value)
    if result.size != 1:
        raise ValueError(f"{label} must be scalar text")
    return str(result.flat[0])


def isa(value, classname):
    """Check the value's built-in class, class group or Python base class.

    Example: isa(single([1, 2]), 'float')
    """
    return _class_is(value, _text_scalar(classname, "Class name"))


def _is_user_object(value):
    return type(value).__module__ != "builtins" and not isinstance(value, (np.ndarray, np.generic))


def isobject(value):
    """Identify structured model objects and instances of user-defined Python classes.

    Example: isobject(table([1, 2]))
    """
    kind = _class_name(value)
    return kind in ("table", "timetable", "categorical", "calendarDuration", "graph", "digraph",
                    "datetime", "duration", "string", "alphaShape", "polyshape") or (
        kind not in ("struct", "cell", "char") and _is_user_object(value) and not sparse.issparse(value))


def ismethod(value, name):
    """Test for a named method on a model or Python object without invoking it.

    Example: ismethod(table([1, 2]), '__getitem__')
    """
    member = inspect.getattr_static(value, _text_scalar(name, "Method"), None)
    return isobject(value) and (inspect.isroutine(member) or isinstance(member, (staticmethod, classmethod)))


def isprop(value, name):
    """Check for a named property on an object or an explicit graph model.

    Example: isprop(table([1, 2]), 'names')
    """
    name = _text_scalar(name, "Property")
    if isobject(value) and isinstance(value, dict):
        return name in value
    sentinel = object()
    member = inspect.getattr_static(value, name, sentinel)
    return isobject(value) and member is not sentinel and not inspect.isroutine(member)


def iskeyword(value=None):
    """Return the language keywords, or test whether supplied scalar text is a keyword.

    Example: iskeyword('while')
    """
    if value is None:
        return CellArray((len(_KEYWORDS), 1), (char(word) for word in _KEYWORDS))
    return _text_scalar(value, "Keyword") in _KEYWORDS


def namelengthmax():
    """Return the maximum variable name length.

    Example: namelengthmax()
    """
    return 2048


def isvarname(value):
    """Test for a valid variable name and exclude reserved keywords.

    Example: isvarname('sample_count')
    """
    try:
        name = _text_scalar(value, "Name")
    except (TypeError, ValueError):
        return False
    return len(name) <= namelengthmax() and bool(_IDENTIFIER.fullmatch(name)) and name not in _KEYWORDS


def _inst_shape(dimensions):
    return _shape(dimensions[0], dimensions[1:], square=True) if dimensions else ()


def true(*dimensions):
    """Create logical true values. One size creates a square array.

    Example: true(2, 3)
    """
    return np.ones(_inst_shape(dimensions), dtype=bool)[()]


def false(*dimensions):
    """Create logical false values. One size creates a square array.

    Example: false([2, 1, 3])
    """
    return np.zeros(_inst_shape(dimensions), dtype=bool)[()]


def _floating_constant(value, dimensions, typename, like):
    if dimensions and isinstance(dimensions[-1], str):
        if typename is not None:
            raise TypeError("Specify the precision once")
        dimensions, typename = dimensions[:-1], dimensions[-1]
    if like is not None:
        if typename is not None:
            raise TypeError("Choose typename or like")
        dtype = np.asarray(like).dtype
        if dtype not in (np.float32, np.float64, np.complex64, np.complex128):
            raise ValueError("Choose a floating-point prototype")
    else:
        if typename not in (None, "single", "double"):
            raise ValueError("Use 'single' or 'double'")
        dtype = np.float32 if typename == "single" else np.float64
    return np.full(_inst_shape(dimensions), value, dtype=dtype)[()]


def Inf(*dimensions, typename=None, like=None):
    """Create infinity values in the requested dimensions and floating precision.

    Example: Inf(2, 1, 'single')
    """
    return _floating_constant(np.inf, dimensions, typename, like)


def NaN(*dimensions, typename=None, like=None):
    """Create floating missing values in the requested size and precision.

    Example: NaN(2, 3)
    """
    return _floating_constant(np.nan, dimensions, typename, like)


def NaT(*dimensions):
    """Create missing datetime values using PyKalkyl's microsecond storage.

    Example: NaT(2, 1)
    """
    return np.full(_inst_shape(dimensions), "NaT", dtype="datetime64[us]")[()]


def pi():
    """Return the double-precision ratio of a circle's circumference to its diameter.

    Example: pi()
    """
    return np.float64(np.pi)


def i():
    """Return the imaginary unit.

    Example: i()
    """
    return np.complex128(1j)


def _implicit_values(value):
    data = _numeric_array(value)
    if data.dtype.kind == "b" or type(value) is int or (isinstance(value, (list, tuple)) and data.dtype.kind in "iu"):
        return data.astype(float)
    return data


def _integer_sum(left, right, dtype):
    limits = np.iinfo(dtype)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Integer addition requires finite operands")
    left, right = np.broadcast_arrays(left, right)
    def clipped(x, y):
        x, y = x.item(), y.item()
        if isinstance(x, int) and isinstance(y, int):
            total = x + y
        else:
            a, b = x.as_integer_ratio()
            c, d = y.as_integer_ratio()
            numerator, denominator = a*d + c*b, b*d
            quotient, remainder = divmod(abs(numerator), denominator)
            total = (-1 if numerator < 0 else 1) * (quotient + (2*remainder >= denominator))
        return min(limits.max, max(limits.min, total))
    values = (clipped(x, y) for x, y in zip(left.flat, right.flat))
    return np.fromiter(values, dtype=dtype, count=left.size).reshape(left.shape)[()]


def plus(a, b):
    """Add dense numbers with singleton expansion or append compatible strings.

    Fixed-width integer sums saturate at the class limits. Character operands
    use their numeric code units unless an operand is a string.

    Example: plus([[1], [2]], [10, 20, 30])
    """
    if _class_name(a) == "string" or _class_name(b) == "string":
        return _each(lambda left, right: str(left) + str(right),
                     _text_array(string(a)), _text_array(string(b)))
    left, right = (_unit_matrix(x).astype(float) if isinstance(x, CharArray) else _implicit_values(x)
                   for x in (a, b))
    left, right = _compatible_shapes(left, right)
    fixed = {array.dtype for array in (left, right) if array.dtype.kind in "iu"}
    if len(fixed) > 1:
        raise ValueError("Integer operands must have the same storage class")
    if fixed:
        extra = [array for array in (left, right) if array.dtype.kind not in "iu"]
        if any(array.size != 1 or np.iscomplexobj(array) for array in extra):
            raise ValueError("Mix integer arrays only with a real scalar")
        return _integer_sum(left, right, fixed.pop())
    return np.add(left, right)[()]


def uplus(a):
    """Apply unary plus to a dense numeric array, promoting logical data to doubles.

    Example: uplus([True, False])
    """
    return _implicit_values(a).copy()[()]


def uminus(a, *, typename=None):
    """Negate each value using saturating sign changes for built-in integer classes.

    Over MCP, use typename to supply an explicit numeric storage class.

    Example: uminus([-128, 2, -9], typename='int8')
    """
    value = _implicit_values(a) if typename is None else _format(a, typename)
    if value.dtype.kind == "u":
        return np.zeros_like(value)[()]
    if value.dtype.kind == "i":
        info = np.iinfo(value.dtype)
        return np.where(value == info.min, info.max, np.negative(value))[()]
    return np.negative(value)[()]


def xor(a, b):
    """Compute logical exclusive OR on two compatible dense arrays.

    Example: xor([[0], [3]], [1, 0, 2])
    """
    return np.logical_xor(*_compatible_shapes(_numeric_array(a), _numeric_array(b)))[()]


def isfile(path):
    """Test whether each given filesystem path names a regular file.

    Example: isfile(fullfile('samples', 'trial.mat'))
    """
    return _map(lambda name: bool(name) and Path(name).is_file(), path, dtype=bool)


def isfolder(path):
    """Test whether each given filesystem path names a directory.

    Example: isfolder('.')
    """
    return _map(lambda name: bool(name) and Path(name).is_dir(), path, dtype=bool)


def fullfile(*parts):
    """Build a path from scalar or broadcast-compatible text components on the host OS.

    Example: fullfile('samples', '2026', 'result.csv')
    """
    if not parts:
        return ""
    return _each(os.path.join, *map(_text_array, parts))


def fileparts(path, *, nargout=3):
    """Return directory, basename and extension of scalar path text.

    Example: fileparts('samples/trial.mat')
    """
    from .statistical_learning import _outputs

    folder, filename = os.path.split(_text_scalar(path, "Path"))
    stem, suffix = os.path.splitext(filename)
    return _outputs(nargout, folder, stem, suffix)


def filesep():
    """Return the current platform's directory separator.

    Example: filesep()
    """
    return os.sep


def ismac():
    """Test whether the executing runtime is on macOS.

    Example: ismac()
    """
    return sys.platform == "darwin"


def isunix():
    """Test whether the executing runtime is on a Unix-style platform.

    Example: isunix()
    """
    return os.name == "posix"
