"""Structural predicates for dense matrices and numeric data types."""

import numpy as np

from .array_binning_m23 import _numeric
from .array_ordering_m23 import _matrix
from .catalog import _integer, size
from .statistical_learning import _outputs


def isbanded(a, lower, upper):
    """Test a dense matrix for zeros outside its requested band.

    The lower and upper bandwidths are nonnegative integers.

    Example: isbanded([[1, 2, 0], [3, 4, 5]], 1, 1)
    """
    matrix = _matrix(a)
    lower = _integer(lower, 0, "Lower bandwidth")
    upper = _integer(upper, 0, "Upper bandwidth")
    return not np.any(np.tril(matrix, -lower - 1)) and not np.any(np.triu(matrix, upper + 1))


def isdiag(a):
    """Test for zeros off the main diagonal of a dense matrix.

    Example: isdiag([[1, 0], [0, 2]])
    """
    return isbanded(a, 0, 0)


def istril(a):
    """Test a dense matrix for zeros above the main diagonal.

    Example: istril([[1, 0], [2, 3]])
    """
    return not bool(np.any(np.triu(_matrix(a), 1)))


def istriu(a):
    """Test a dense matrix for zeros below the main diagonal.

    Example: istriu([[1, 2], [0, 3]])
    """
    return not bool(np.any(np.tril(_matrix(a), -1)))


def _transpose_match(a, mode, conjugate):
    value = _matrix(a)
    if mode not in ("nonskew", "skew"):
        raise ValueError("Mode must be 'nonskew' or 'skew'")
    if value.shape[0] != value.shape[1]:
        return False
    target = value.conj().T if conjugate else value.T
    if mode == "nonskew":
        return np.array_equal(value, target)
    if value.dtype.kind in "bu":
        return not np.any(value)
    if value.dtype.kind == "i":
        # Negating the smallest signed integer would wrap to the same value.
        if np.any(value == np.iinfo(value.dtype).min):
            return False
    return np.array_equal(value, -target)


def ishermitian(a, mode="nonskew"):
    """Test for exact equality to the conjugate transpose.

    Use 'skew' to test equality to the negated conjugate transpose.

    Example: ishermitian([[1, 2j], [-2j, 3]])
    """
    return _transpose_match(a, mode, True)


def issymmetric(a, mode="nonskew"):
    """Test for exact equality to the ordinary transpose.

    Use 'skew' to test equality to the negated ordinary transpose.

    Example: issymmetric([[0, 5], [-5, 0]], 'skew')
    """
    return _transpose_match(a, mode, False)


def _equal(left, others, equal_nan):
    left = np.asarray(left)
    for entry in others:
        right = np.asarray(entry)
        if size(left) != size(right):
            return False
        if left.dtype.kind in "buifc" and right.dtype.kind in "buifc":
            first, second = left.ravel(), right.ravel()
            if left.dtype.kind in "iu" or right.dtype.kind in "iu":
                # Python scalar equality avoids rounding a large integer during promotion.
                comparison = first.astype(object) == second.astype(object)
            else:
                comparison = first == second
            if equal_nan and first.dtype.kind in "fc" and second.dtype.kind in "fc":
                real_equal = (first.real == second.real) | (np.isnan(first.real) & np.isnan(second.real))
                imag_equal = (first.imag == second.imag) | (np.isnan(first.imag) & np.isnan(second.imag))
                comparison = real_equal & imag_equal
            if not np.all(comparison):
                return False
        elif not np.array_equal(left.ravel(), right.ravel()):
            return False
    return True


def isequal(a, b, *others):
    """Test exact dense values and shape for two or more arrays.

    Native vectors are rows. Numeric storage types may differ.

    Example: isequal([1, 2], [[1.0, 2.0]], [1, 2])
    """
    return _equal(a, (b, *others), False)


def isequaln(a, b, *others):
    """Test exact dense values and shape, treating paired numeric NaNs as equal.

    Native vectors are rows. Numeric storage types may differ.

    Example: isequaln([1, float('nan')], [1, float('nan')])
    """
    return _equal(a, (b, *others), True)


def isfloat(a):
    """Check for floating-point or complex floating-point storage.

    Example: isfloat([2.0, 4.0])
    """
    try:
        return np.asarray(a).dtype.kind in "fc"
    except (ValueError, TypeError):
        return False


def isinteger(a):
    """Check for a signed or unsigned integer storage type.

    Example: isinteger(array([1, 2], dtype='int16'))
    """
    try:
        return np.asarray(a).dtype.kind in "iu"
    except (ValueError, TypeError):
        return False


def islogical(a):
    """Check whether the supplied value uses boolean storage.

    Example: islogical([True, False])
    """
    try:
        return np.asarray(a).dtype.kind == "b"
    except (ValueError, TypeError):
        return False


def isuniform(v, *, nargout=1):
    """Test whether a finite real vector has uniform nonzero spacing.

    Use nargout=2 for the signed spacing, zero for a singleton and NaN for
    a nonuniform vector. Floating-point spacing permits round-off error.

    Example: isuniform([0.0, 0.1, 0.2, 0.3], nargout=2)
    """
    vector = _numeric(v, "Input")
    if np.iscomplexobj(vector) or sum(length > 1 for length in vector.shape) > 1:
        raise ValueError("Real vector is required")
    vector = vector.ravel()
    if not np.isfinite(vector).all() or not vector.size:
        return _outputs(nargout, False, np.nan)
    if vector.size == 1:
        return _outputs(nargout, True, 0)
    if vector.dtype.kind in "bui":
        differences = np.diff(vector.astype(object))
        step = int(differences[0])
        uniform = step != 0 and bool(np.all(differences == step))
    else:
        with np.errstate(over="ignore"):
            differences = np.diff(vector)
            step = np.mean(differences)
            magnitude = np.max(np.abs(vector))
            tolerance = 4 * (magnitude - np.nextafter(magnitude, np.zeros_like(magnitude)))
            uniform = bool(np.isfinite(step) and abs(step) > tolerance and
                           np.all(np.abs(differences - step) <= tolerance))
    return _outputs(nargout, uniform, step if uniform else np.nan)
