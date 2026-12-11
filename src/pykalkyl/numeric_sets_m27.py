"""Elementwise numeric helpers, tolerances, and assignment."""

from fractions import Fraction
from math import floor
from numbers import Real

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from .array_ordering_m23 import unique
from .array_tools import _entries
from .cast_m24 import _cast_integer, double, logical, single
from .elementary_m24 import acot
from .elementary_math import deg2rad
from .statistical_learning import _outputs
from .text_chars_m26 import char


def acotd(x):
    """Evaluate the real or complex inverse cotangent in degrees.

    Example: acotd([-1, 0, 1])
    """
    return acot(x) * (180 / np.pi)


def _broadcast(a, b):
    left, right = np.asarray(a), np.asarray(b)
    rank = max(left.ndim, right.ndim)
    if rank <= 1:
        return np.broadcast_arrays(left, right)
    left, right = np.atleast_2d(left), np.atleast_2d(right)
    return np.broadcast_arrays(left.reshape(left.shape + (1,) * (rank - left.ndim)),
                               right.reshape(right.shape + (1,) * (rank - right.ndim)))


def bsxfun(fun, a, b):
    """Apply an elementwise operation after singleton expansion.

    Accept a Python callable or a named arithmetic, comparison or logical operation.

    Example: bsxfun("plus", [[1], [2]], [10, 20, 30])
    """
    actions = {
        "plus": np.add, "minus": np.subtract, "times": np.multiply,
        "rdivide": np.divide, "ldivide": lambda x, y: np.divide(y, x),
        "power": np.power, "max": np.maximum, "min": np.minimum,
        "eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal,
        "gt": np.greater, "ge": np.greater_equal, "and": np.logical_and,
        "or": np.logical_or, "xor": np.logical_xor, "atan2": np.arctan2,
        "hypot": np.hypot, "mod": np.mod, "rem": np.fmod,
    }
    operation = actions.get(fun) if isinstance(fun, str) else fun
    if not callable(operation):
        raise ValueError("Supported operation name or a callable is required")
    x, y = _broadcast(a, b)
    return operation(x, y)


def cast(a, newtype=None, prototype=None, *, like=None):
    """Convert built-in numeric and logical arrays, with saturation for integers.

    Use a named type or cast(a, "like", p). A sparse prototype retains sparsity.

    Example: cast([-2.5, 1.5, 280], "uint8")
    """
    if isinstance(newtype, str) and newtype.casefold() == "like":
        if like is not None or prototype is None:
            raise ValueError("Provide one prototype")
        like, newtype = prototype, None
    elif prototype is not None:
        raise ValueError("An extra operand is accepted only after 'like'")
    if (newtype is None) == (like is None):
        raise ValueError("Choose either a named type or a prototype")
    sparsity = sparse.issparse(a) if like is None else sparse.issparse(like)
    value = a.data if sparsity and sparse.issparse(a) else (a.toarray() if sparse.issparse(a) else a)
    if like is not None:
        target = like.dtype if sparse.issparse(like) else np.asarray(like).dtype
        name = {"f": "single" if target.itemsize <= 4 else "double",
                "c": "single" if target.itemsize <= 8 else "double",
                "b": "logical", "U": "char"}.get(target.kind, target.name)
        if target.kind == "c" and not np.iscomplexobj(value):
            value = np.asarray(value).astype(target)
    else:
        if not isinstance(newtype, str):
            raise TypeError("The class name must be text")
        name = newtype.casefold()
    if name in ("double", "single", "logical", "char"):
        result = {"double": double, "single": single, "logical": logical, "char": char}[name](value)
    elif name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
        result = _cast_integer(value, np.dtype(name))
    else:
        raise ValueError("Unsupported cast class")
    if sparsity:
        if np.asarray(result).dtype.kind not in "bfc":
            raise ValueError("Sparse storage supports floating-point and logical classes")
        if sparse.issparse(a):
            out = a.copy()
            out.data = np.asarray(result)
            out.eliminate_zeros()
            return out
        return sparse.csc_matrix(np.atleast_2d(result))
    return result


def _real_scalar(value, name, *, finite=True):
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "buif":
        raise ValueError(f"{name} must be a real scalar")
    number = float(array.item())
    if np.isnan(number) or (finite and not np.isfinite(number)):
        raise ValueError(f"Invalid {name}")
    return number


def colon(start, step, stop=None):
    """Create a row vector with a signed stride, or a unit stride for two operands.

    Example: colon(0, 0.1, 0.3)
    """
    if stop is None:
        step, stop = 1, step
    first, delta, last = [_real_scalar(value, name) for value, name in
                          zip((start, step, stop), ("start", "step", "stop"))]
    if delta == 0 or (last - first) / delta < 0:
        return np.empty((1, 0))
    count = (last - first) / delta
    if not np.isfinite(count):
        raise ValueError("Range exceeds the representable size")
    nearest_count = round(count)
    roundoff = 2 * np.finfo(float).eps * max(abs(count), 1)
    exact_end = abs(count - nearest_count) <= roundoff
    count = nearest_count if exact_end else floor(count)
    result = first + delta * np.arange(count + 1)
    if exact_end and count:
        result[-1] = last
    dtype = np.result_type(start, step, stop)
    if dtype == np.float32:
        result = result.astype(dtype)
    return result.reshape(1, -1)


def isapprox(a, b, tol=None, *, RelativeTolerance=None, AbsoluteTolerance=None):
    """Compare numeric elements with a symmetric relative or absolute tolerance.

    Specify a shared tolerance, or use RelativeTolerance and AbsoluteTolerance.

    Example: isapprox([1, 2.00001], [1, 2], AbsoluteTolerance=0.0001)
    """
    x, y = _broadcast(a, b)
    if x.dtype.kind not in "buifc" or y.dtype.kind not in "buifc":
        raise TypeError("Numeric data is required")
    if tol is not None:
        if RelativeTolerance is not None or AbsoluteTolerance is not None:
            raise ValueError("Supply positional or named tolerances")
        RelativeTolerance = AbsoluteTolerance = tol
    if RelativeTolerance is None and AbsoluteTolerance is None:
        relative = absolute = 5e-7 if any(z.dtype in ("float32", "complex64") for z in (x, y)) else 1e-15
    else:
        relative = _real_scalar(0 if RelativeTolerance is None else RelativeTolerance, "relative tolerance")
        absolute = _real_scalar(0 if AbsoluteTolerance is None else AbsoluteTolerance, "absolute tolerance")
    if min(relative, absolute) < 0:
        raise ValueError("Tolerances must be nonnegative")
    exact = x == y
    x, y = x.astype(np.result_type(x, y, float)), y.astype(np.result_type(x, y, float))
    with np.errstate(invalid="ignore", over="ignore"):
        radius = np.maximum(absolute, relative * np.maximum(np.abs(x), np.abs(y)))
        close = np.isfinite(x) & np.isfinite(y) & (np.abs(x - y) <= radius)
    return (exact | close)[()]


def cplxpair(z, tol=None, dim=None):
    """Sort conjugate pairs by real part, with negative imaginary members first.

    Nearly real entries follow the pairs. Operate along a 1-based dimension.

    Example: cplxpair([1+2j, -3, 0.5+1j, 1-2j, 0.5-1j])
    """
    from .catalog import _working_array

    original, values, axis = _working_array(z, dim)
    if values.dtype.kind not in "buifc" or not np.isfinite(values).all():
        raise ValueError("Finite numeric data is required")
    tol = 100 * np.finfo(values.real.dtype if values.dtype.kind in "fc" else float).eps if tol is None else _real_scalar(tol, "tolerance")
    if tol < 0:
        raise ValueError("Tolerance must be nonnegative")
    if axis >= values.ndim:
        if np.any(np.abs(values.imag) > tol * np.abs(values)):
            raise ValueError("Complex entries lack conjugate partners along the dimension")
        return original.real.copy()
    if not np.iscomplexobj(values):
        return np.sort(values, axis=axis).reshape(original.shape)
    moved = np.moveaxis(values, axis, -1)
    out = np.empty_like(moved)
    for i in np.ndindex(moved.shape[:-1]):
        row = moved[i]
        real = np.abs(row.imag) <= tol * np.abs(row)
        neg = sorted(row[~real & (row.imag < 0)], key=lambda item: (item.real, item.imag))
        pos = row[~real & (row.imag > 0)]
        if len(neg) != len(pos):
            raise ValueError("Complex entries lack conjugate partners")
        available = np.ones(pos.size, dtype=bool)
        paired = []
        for value in neg:
            distance = np.where(available, np.abs(pos - value.conjugate()), np.inf)
            j = int(np.argmin(distance))
            if distance[j] > tol * max(abs(value), abs(pos[j])):
                raise ValueError("Complex entries lack conjugate partners")
            center = (value + pos[j].conjugate()) * 0.5
            paired.extend((center, center.conjugate()))
            available[j] = False
        out[i] = [*paired, *np.sort(row[real].real)]
    return np.moveaxis(out, -1, axis).reshape(original.shape)


def uniquetol(a, tol=None, occurrence="lowest", *, ByRows=False, DataScale=None,
              OutputAllIndices=False, nargout=1):
    """Select sorted numeric representatives within a scaled tolerance.

    Use ByRows for row comparison, DataScale for explicit column scales,
    and nargout=2 or 3 for 1-based representative or group indices.

    Example: uniquetol([1.0, 1.0001, 3], 0.001, nargout=3)
    """
    if isinstance(tol, str):
        occurrence, tol = tol, None
    original = np.asarray(a)
    if original.dtype.kind not in "buif" or (ByRows and original.ndim != 2):
        raise TypeError("Supply real numeric input; ByRows needs a matrix")
    tolerance = (1e-6 if original.dtype == np.float32 else 1e-12) if tol is None else _real_scalar(tol, "tolerance")
    if tolerance < 0 or occurrence not in ("lowest", "highest"):
        raise ValueError("Use a nonnegative tolerance and lowest or highest occurrence")
    values = original if ByRows else original.ravel(order="F").reshape(-1, 1)
    finite = np.where(np.isfinite(values), np.abs(values.astype(float)), 0)
    scale = np.max(finite, axis=0, initial=0) if DataScale is None else np.asarray(DataScale, dtype=float)
    if scale.ndim > 1 or scale.size not in (1, values.shape[1]) or np.isnan(scale).any() or np.any(scale < 0):
        raise ValueError("DataScale must be scalar or one nonnegative value per column")
    with np.errstate(invalid="ignore"):
        threshold = np.where(np.isinf(scale), np.inf, tolerance * scale)
    order = np.lexsort(values.T[::-1]) if values.shape[1] else np.arange(len(values))
    representatives = []
    mapping = np.zeros(len(values), dtype=np.int64)
    for i in (order if occurrence == "lowest" else order[::-1]):
        with np.errstate(invalid="ignore", over="ignore"):
            distance = np.abs(values - values[i]) if values.dtype.kind == "f" else np.abs(values.astype(float) - values[i].astype(float))
        near = np.all((distance <= threshold) | (values == values[i]), axis=1)
        near[i] = True
        if not mapping[i]:
            representatives.append((int(i), np.flatnonzero(near) + 1))
            mapping[near & (mapping == 0)] = len(representatives)
    if occurrence == "highest":
        representatives.reverse()
        mapping = len(representatives) + 1 - mapping
    indices = np.array([i for i, _ in representatives], dtype=np.int64)
    result = values[indices]
    if not ByRows:
        row = original.ndim == 2 and original.shape[0] == 1
        result = result.T if row else (result.ravel() if original.ndim <= 1 else result)
    groups = [ids for _, ids in representatives] if OutputAllIndices else (indices + 1)[:, None]
    return _outputs(nargout, result, groups, mapping[:, None])


def numunique(a, occurrence=None):
    """Count distinct numeric, logical, or text values, or distinct matrix rows.

    Example: numunique([[1, 2], [1, 2], [3, 4]], "rows")
    """
    if occurrence not in (None, "rows"):
        raise ValueError("Choose 'rows' or omit the occurrence option")
    result = unique(a, *(() if occurrence is None else (occurrence,)))
    return int(result.shape[0] if occurrence else result.size)


def _cf(value, tolerance):
    if not np.isfinite(value):
        raise ValueError("Rational conversion requires finite values")
    if tolerance == 0:
        ratio = Fraction(float(value))
        return ratio.numerator, ratio.denominator, [float(value)]
    target = Fraction(float(value))
    x = target
    p0, q0, p1, q1 = 0, 1, 1, 0
    cf = []
    while True:
        term = x.numerator // x.denominator
        cf.append(term)
        p0, p1 = p1, term * p1 + p0
        q0, q1 = q1, term * q1 + q0
        if abs(target - Fraction(p1, q1)) <= tolerance or x == term:
            return p1, q1, cf
        x = 1 / (x - term)


def rat(a, tol=None, *, nargout=1):
    """Approximate real values with continued fractions or numerator/denominator arrays.

    Example: rat([0.5, 0.3333333333, 3.14159265], nargout=2)
    """
    values = np.asarray(a)
    if values.dtype.kind not in "buif" or nargout not in (1, 2):
        raise ValueError("Use real values and one or two outputs")
    tolerance = 1e-6 * np.abs(values.astype(float)).sum() if tol is None else _real_scalar(tol, "tolerance")
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("Tolerance must be finite and nonnegative")
    converted = [_cf(value, tolerance) for value in values.ravel(order="F")]
    if nargout == 2:
        return tuple(np.array([term[i] for term in converted], dtype=float).reshape(values.shape, order="F")[()]
                     for i in range(2))
    rows = []
    for _, _, terms in converted:
        result = str(terms[-1])
        for j in reversed(terms[:-1]):
            result = f"{j} + 1/({result})"
        rows.append(result)
    return char(rows)


def rats(a, strlen=13):
    """Format real values as fixed-width rational text rows.

    Fractions that cannot be represented to tolerance in the width are shown as asterisks.

    Example: rats([0.125, 3.141592653589793], 12)
    """
    from .catalog import _integer

    length = _integer(strlen, 1, "String length")
    values = np.atleast_2d(a)
    if values.ndim != 2 or values.dtype.kind not in "buif":
        raise ValueError("Real matrix is required")
    tolerance = 1e-6 * np.sum(np.abs(values[np.isfinite(values)]), dtype=float)
    rows = []
    for row in values:
        fields = []
        for value in row:
            if np.isfinite(value):
                n, d, _ = _cf(value, tolerance)
                formatted = str(n) if d == 1 else f"{n}/{d}"
            else:
                formatted = "NaN" if np.isnan(value) else ("Inf" if value > 0 else "-Inf")
            fields.append((formatted if len(formatted) <= length else "*").center(length))
        rows.append("".join(fields))
    return char(rows)


def matchpairs(cost, costUnmatched, goal="min", *, nargout=1):
    """Solve minimum-cost or maximum-score assignment with an unmatched-entry cost.

    Return one-based row/column matches, and optionally unmatched row and column indices.

    Example: matchpairs([[2, 9, 7], [8, 1, 6]], 4, nargout=3)
    """
    matrix = np.asarray(cost, dtype=float)
    penalty = _real_scalar(costUnmatched, "unmatched cost")
    if matrix.ndim != 2 or goal not in ("min", "max") or not np.isfinite(matrix).all():
        raise ValueError("Use a finite cost matrix and a min/max goal")
    rows, cols = matrix.shape
    augmented = np.zeros((rows + cols, rows + cols))
    augmented[:rows, :cols] = matrix
    augmented[:rows, cols:] = penalty
    augmented[rows:, :cols] = penalty
    i, j = linear_sum_assignment(augmented, maximize=goal == "max")
    keep = (i < rows) & (j < cols)
    pairs = np.column_stack((i[keep] + 1, j[keep] + 1))
    pairs = pairs[np.argsort(pairs[:, 1])]
    row_unmatched = np.setdiff1d(np.arange(1, rows + 1), pairs[:, 0])[:, None]
    col_unmatched = np.setdiff1d(np.arange(1, cols + 1), pairs[:, 1])[:, None]
    return _outputs(nargout, pairs, row_unmatched, col_unmatched)
