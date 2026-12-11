"""Special functions, integer arithmetic, finite permutations and inverse transforms."""

from itertools import chain, permutations
from math import factorial as _factorial, gcd as _gcd, lcm as _lcm

import numpy as np
from scipy import fft, signal, special

from .array_tools import _entries
from .bitwise_m25 import _integer_storage
from .cast_m24 import _numeric_array, _real_array
from .catalog import _integer, _working_array


def ifft(y, n=None, dim=None, symflag=None):
    """Apply a 1-D inverse DFT with optional length, 1-based dimension and symmetry.

    'symmetric' reads the nonnegative frequencies and returns real samples.

    Example: ifft(fft([1, 3, 2, -1]), 'symmetric')
    """
    if isinstance(n, str) and dim is None and symflag is None:
        n, symflag = None, n
    elif isinstance(dim, str) and symflag is None:
        dim, symflag = None, dim
    if symflag not in (None, "symmetric", "nonsymmetric"):
        raise ValueError("Symmetry must be 'symmetric' or 'nonsymmetric'")
    original, work, axis = _working_array(_numeric_array(y), dim)
    if n is None or np.size(n) == 0:
        length = work.shape[axis] if axis < work.ndim else 1
    else:
        length = _integer(n, 0, "FFT length")
    if axis >= work.ndim and length != 1:
        work = work.reshape(work.shape + (1,) * (axis + 1 - work.ndim))
    if axis >= work.ndim:
        return original.real[()] if symflag == "symmetric" else original[()]
    if length == 0 or any(d == 0 for i, d in enumerate(work.shape) if i != axis):
        shape = list(work.shape)
        shape[axis] = length
        output = np.float32 if work.dtype in (np.float32, np.complex64) else np.float64
        if symflag != "symmetric":
            output = np.result_type(output, np.complex64)
        result = np.empty(shape, dtype=output)
    elif symflag == "symmetric":
        result = fft.irfft(work, n=length, axis=axis)
    else:
        result = fft.ifft(work, n=length, axis=axis)
        if not np.any(result.imag):
            result = result.real
    if original.ndim == 0 and result.size == 1:
        return result.ravel()[0]
    if original.ndim == 1 and result.ndim == 2 and result.shape[0] == 1:
        return result[0]
    return result


def _real_float(x):
    values = _real_array(x)
    return values if values.dtype in (np.float32, np.float64) else values.astype(np.float64)


def gamma(x):
    """Evaluate the gamma function elementwise for real values.

    Example: gamma([0.5, 1, 4, -0.5])
    """
    return special.gamma(_real_float(x))


def gammaln(x):
    """Evaluate log(gamma(x)) for nonnegative real inputs without overflow.

    Example: gammaln([0.5, 4, 1000])
    """
    values = _real_float(x)
    if np.any(values < 0):
        raise ValueError("The argument must be nonnegative")
    return special.gammaln(values)


def psi(k, x=None):
    """Evaluate the real digamma, or the polygamma function of nonnegative order k.

    Example: psi(1, [1, 2, 3])
    """
    order = 0 if x is None else _integer(k, 0, "Derivative order")
    if order >= (1 << 31) - 1:
        raise ValueError("Derivative order must be smaller than 2^31 - 1")
    values = _real_float(k if x is None else x)
    if np.any(values < 0):
        raise ValueError("The argument must be nonnegative")
    if order == 0:
        return special.digamma(values)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return np.asarray(special.polygamma(order, values), dtype=values.dtype)[()]


def _integer_values(value):
    values = _real_array(value)
    if values.dtype.kind == "b" or not np.isfinite(values).all() or np.any(values != np.trunc(values)):
        raise ValueError("Inputs must contain finite, real integers")
    return values


def _bounded(value, output):
    if output.kind in "iu":
        bounds = np.iinfo(output)
        return max(bounds.min, min(bounds.max, value))
    limit = np.finfo(output).max
    return value if abs(value) <= float(limit) else (-np.inf if value < 0 else np.inf)


def factorial(n):
    """Compute elementwise factorials, saturating at the output type's range.

    Example: factorial([0, 4, 7, 171])
    """
    data = _integer_values(n)
    if np.any(data < 0):
        raise ValueError("Factorials require nonnegative integers")
    output = data.dtype if _integer_storage(n) or data.dtype == np.float32 else np.dtype(float)
    upper = 170 if output == np.float64 else (34 if output == np.float32 else 20)
    final = np.inf if output.kind == "f" else np.iinfo(output).max
    table = np.asarray([_bounded(_factorial(k), output) for k in range(upper + 1)] + [final], dtype=output)
    return table[np.minimum(data, upper + 1).astype(np.intp)][()]


def _pair(a, b):
    first, second = _integer_values(a), _integer_values(b)
    typed = [x.dtype for x in (a, b) if _integer_storage(x)]
    if typed and (any(x != typed[0] for x in typed)
                  or (len(typed) == 1 and (second if _integer_storage(a) else first).size != 1)):
        raise ValueError("Integer inputs must have a common type or pair with a scalar")
    if first.shape != second.shape:
        if first.size == 1:
            first = first.reshape(())
        elif second.size == 1:
            second = second.reshape(())
        else:
            raise ValueError("Input sizes must agree unless an input is a scalar")
    first, second = np.broadcast_arrays(first, second)
    output = typed[0] if typed else np.dtype(np.float32 if np.float32 in (first.dtype, second.dtype) else float)
    return first, second, output


def _bezout(a, b):
    r, next_r = abs(a), abs(b)
    u, next_u, v, next_v = 1, 0, 0, 1
    while next_r:
        quotient, remainder = divmod(r, next_r)
        r, next_r = next_r, remainder
        u, next_u = next_u, u - quotient * next_u
        v, next_v = next_v, v - quotient * next_v
    return r, u if a >= 0 else -u, v if b >= 0 else -v


def gcd(a, b, *, nargout=1):
    """Get nonnegative common divisors, optionally with signed Bézout coefficients.

    Example: g, u, v = gcd(30, 56, nargout=3)
    """
    first, second, output = _pair(a, b)
    if nargout not in (1, 2, 3) or (nargout > 1 and output.kind == "u"):
        raise ValueError("Bézout coefficients require signed inputs")
    data = ((int(x), int(y)) for x, y in zip(first.flat, second.flat))
    if nargout == 1:
        return np.fromiter((_bounded(_gcd(x, y), output) for x, y in data),
                           dtype=output, count=first.size).reshape(first.shape)[()]
    values = np.empty((3, first.size), dtype=output)
    for i, (x, y) in enumerate(data):
        values[:, i] = [_bounded(value, output) for value in _bezout(x, y)]
    return tuple(value.reshape(first.shape)[()] for value in values[:nargout])


def lcm(a, b):
    """Get least common multiples of positive integers using their numeric class.

    Example: lcm([6, 14, 25], 10)
    """
    first, second, output = _pair(a, b)
    if np.any(first <= 0) or np.any(second <= 0):
        raise ValueError("Inputs must be positive integers")
    values = (_bounded(_lcm(int(x), int(y)), output) for x, y in zip(first.flat, second.flat))
    return np.fromiter(values, dtype=output, count=first.size).reshape(first.shape)[()]


def residue(b, a, k=None, *, tol=1e-3):
    """Decompose a ratio of descending-power polynomials, or reconstruct one.

    Call residue(b,a) for residues, poles and direct coefficients.
    Call residue(r,p,k) for the numerator and denominator. Near-equal poles
    within tol are grouped before expansion.

    Example: r, p, k = residue([1, 3], [1, 3, 2])
    """
    if np.ndim(tol) != 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Pole grouping tolerance must be positive and finite")
    b = _entries(_numeric_array(b), "Numerator or residues")
    a = _entries(_numeric_array(a), "Denominator or poles")
    if k is not None:
        k = _entries(_numeric_array(k), "Direct coefficients")
        if len(a) != len(b):
            raise ValueError("Each pole needs a residue")
        if not all(np.isfinite(array).all() for array in (a, b, k)):
            raise ValueError("Coefficients must be finite")
        if not len(a):
            return k.copy(), np.ones(1)
        return signal.invres(b, a, k, tol=tol)
    if not a.size or not np.any(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Supply a finite numerator and a nonzero finite denominator")
    return signal.residue(b if b.size else [0], a, tol=tol)


def perms(v):
    """Enumerate permutations of a vector in reverse lexicographic index order.

    Example: perms([10, 20, 30])
    """
    values = _entries(v, "Vector")
    if values.dtype.kind not in "buifcUSMm":
        raise TypeError("Numeric, text or temporal vector is required")
    width = len(values)
    rows = _factorial(width)
    order = chain.from_iterable(permutations(range(width - 1, -1, -1)))
    indices = np.fromiter(order, dtype=np.intp, count=rows * width)
    return values[indices].reshape(rows, width)


def magic(n):
    """Build a normal magic square of positive integer order other than two.

    Example: magic(4)
    """
    n = _integer(n, 1, "Order")
    if n == 2:
        raise ValueError("A normal magic square of order two does not exist")
    row, column = np.ogrid[1:n + 1, 1:n + 1]
    if n % 2:
        return (n * ((row + column - (n + 3) // 2) % n) + (row + 2 * column - 2) % n + 1).astype(float)
    if n % 4 == 0:
        result = np.arange(1, n*n + 1, dtype=float).reshape(n, n)
        u, v = (row - 1) % 4, (column - 1) % 4
        return np.where((u == v) | (u + v == 3), n*n + 1 - result, result)
    m = n // 2
    small = magic(m)
    block = m*m
    result = np.block([[small, small + 2*block], [small + 3*block, small + block]])
    k = (m - 1) // 2
    columns = np.r_[0:k, n - k + 1:n]
    result[:m, columns], result[m:, columns] = result[m:, columns].copy(), result[:m, columns].copy()
    result[k, [0, k]], result[m + k, [0, k]] = result[m + k, [0, k]], result[k, [0, k]]
    return result
