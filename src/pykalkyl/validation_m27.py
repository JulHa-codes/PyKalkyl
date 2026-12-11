"""Argument, array, text and file validators."""

import operator

import numpy as np
from scipy import sparse

from .array_missing_m24 import _missing
from .array_ordering_m23 import issorted
from .array_tools import iscolumn, ismatrix, isrow, isvector
from .cast_m24 import _numeric_array
from .catalog import _integer, size
from .core_values_m27 import _class_is, _class_name, _text_scalar, isfile, isfolder, isvarname
from .container_types_m26 import CellArray
from .elementary_m24 import _compatible_shapes
from .text_chars_m26 import CharArray, char
from .text_values_m25 import _text_array


def _require(condition, reason):
    if not np.all(condition):
        raise ValueError(reason)


def _stored(value):
    if not sparse.issparse(value):
        return np.asarray(value)
    matrix = value.tocoo(copy=True)
    matrix.sum_duplicates()
    if matrix.nnz < _count(value):
        return np.append(matrix.data, np.asarray(0, dtype=matrix.dtype))
    return matrix.data


def _numeric(value):
    return _numeric_array(_stored(value))


def _real(value):
    data = _numeric(value)
    _require(not np.iscomplexobj(data), "Values must be real")
    return data


def _count(value):
    return int(np.prod(np.shape(value), dtype=object))


def mustBeA(value, classes):
    """Fail unless the value belongs to at least one specified class.

    Example: mustBeA(single([1, 2]), ['single', 'double'])
    """
    names = _text_options(classes)
    _require(any(_class_is(value, name) for name in names), "Value must belong to a permitted class")


def _compare(value, bound, operation, message):
    left, right = _real(value), _real(bound)
    if (sparse.issparse(value) or sparse.issparse(bound)) and min(_count(value), _count(bound)) != 1:
        raise ValueError("Sparse comparisons require one scalar operand")
    _require(operation(*_compatible_shapes(left, right)), message)


def mustBeBetween(value, lower, upper, boundary="inclusive"):
    """Require every real value to lie between the supplied bounds.

    Choose inclusive, exclusive, exclude-lower, or exclude-upper comparisons.

    Example: mustBeBetween([0, 0.5, 1], 0, 1)
    """
    aliases = {"excludeLower": "exclude-lower", "excludeUpper": "exclude-upper"}
    boundary = aliases.get(boundary, boundary)
    if boundary not in ("inclusive", "exclusive", "exclude-lower", "exclude-upper"):
        raise ValueError("Unknown boundary inclusion rule")
    _compare(value, lower, operator.gt if boundary in ("exclusive", "exclude-lower") else operator.ge,
             "Values violate the lower bound")
    _compare(value, upper, operator.lt if boundary in ("exclusive", "exclude-upper") else operator.le,
             "Values violate the upper bound")


def mustBeColumn(value):
    """Require an array with exactly one column and no additional dimensions.

    Example: mustBeColumn([[1], [2]])
    """
    _require(iscolumn(value), "Values must form a column")


def mustBeFinite(value):
    """Require all numeric values to be finite, including both complex components.

    Example: mustBeFinite([1, 2+3j])
    """
    _require(np.isfinite(_numeric(value)), "Values must be finite")


def mustBeFloat(value):
    """Require a value in the single- or double-precision class group.

    Example: mustBeFloat(single([1, 2]))
    """
    _require(_class_is(value, "float"), "Values must use floating-point storage")


def mustBeGreaterThan(value, bound):
    """Require all real values to exceed the specified scalar or compatible bound.

    Example: mustBeGreaterThan([2, 3, 4], 1)
    """
    _compare(value, bound, operator.gt, "Values must exceed the bound")


def mustBeGreaterThanOrEqual(value, bound):
    """Require all real values to be at least the bound.

    Example: mustBeGreaterThanOrEqual([0, 1, 2], 0)
    """
    _compare(value, bound, operator.ge, "Values must be at least the bound")


def mustBeLessThan(value, bound):
    """Require all real values to be less than the bound.

    Example: mustBeLessThan([1, 2, 3], 4)
    """
    _compare(value, bound, operator.lt, "Values must be less than the bound")


def mustBeLessThanOrEqual(value, bound):
    """Require all real values to be at most the bound.

    Example: mustBeLessThanOrEqual([1, 2, 3], 3)
    """
    _compare(value, bound, operator.le, "Values must be at most the bound")


def mustBeInteger(value):
    """Require real, finite integer-valued numeric elements.

    Example: mustBeInteger([-2.0, 1, 5])
    """
    data = _real(value)
    _require(np.isfinite(data) & (data == np.trunc(data)), "Values must be finite integers")


def mustBeMatrix(value):
    """Require two array dimensions, including native scalars and vectors.

    Example: mustBeMatrix([[1, 2], [3, 4]])
    """
    _require(ismatrix(value), "Values must form a matrix")


def mustBeMember(value, options):
    """Require every numeric or textual value to occur in the specified set.

    Example: mustBeMember(['red', 'blue'], ['red', 'green', 'blue'])
    """
    try:
        left, right = _text_array(value), _text_array(options)
    except (TypeError, ValueError):
        left, right = _stored(value), _stored(options)
    _require(np.isin(left, right), "Every value must be a member of the allowed set")


def mustBeNegative(value):
    """Require real values strictly below zero.

    Example: mustBeNegative([-5, -1])
    """
    _require(_real(value) < 0, "Values must be negative")


def mustBeNonnegative(value):
    """Require real values at or above zero.

    Example: mustBeNonnegative([0, 5])
    """
    _require(_real(value) >= 0, "Values must be nonnegative")


def mustBeNonpositive(value):
    """Require real values at or below zero.

    Example: mustBeNonpositive([-1, 0])
    """
    _require(_real(value) <= 0, "Values must be nonpositive")


def mustBePositive(value):
    """Require real values strictly above zero.

    Example: mustBePositive([1, 4])
    """
    _require(_real(value) > 0, "Values must be positive")


def mustBeNonempty(value):
    """Require at least one array element.

    Example: mustBeNonempty([1, 2])
    """
    _require(_count(value) > 0, "Value must not be empty")


def mustBeNonmissing(value):
    """Disallow NaN, NaT and other standard missing values in the array.

    Example: mustBeNonmissing(datetime('2026-03-21'))
    """
    kind = _class_name(value)
    if kind == "categorical":
        from .categorical_m27 import isundefined

        missing = isundefined(value)
    elif kind == "calendarDuration":
        from .calendar_duration_m27 import _calendar_parts

        months, days, time = _calendar_parts(value)
        missing = np.isnan(months) | np.isnan(days) | np.isnat(time)
    else:
        missing = _missing(_stored(value))
    _require(not np.any(missing), "Values must not be missing")


def mustBeNonNan(value):
    """Require numeric elements without NaNs.

    Example: mustBeNonNan([0, Inf()])
    """
    _require(~np.isnan(_numeric(value)), "Values must not contain NaN")


def mustBeNonsparse(value):
    """Require dense storage or a nonarray value.

    Example: mustBeNonsparse([[0, 1]])
    """
    _require(not sparse.issparse(value), "Values must use nonsparse storage")


def mustBeSparse(value):
    """Require a sparse matrix.

    Example: mustBeSparse(speye(2))
    """
    _require(sparse.issparse(value), "Values must use sparse storage")


def mustBeNonzero(value):
    """Require every numeric element to be nonzero.

    Example: mustBeNonzero([1, -2, 3j])
    """
    if sparse.issparse(value):
        _require(value.count_nonzero() == _count(value), "Values must be nonzero")
    else:
        _require(_numeric(value) != 0, "Values must be nonzero")


def mustBeNumeric(value):
    """Require a numeric class, including integer or complex arrays.

    Example: mustBeNumeric([1, 2+3j])
    """
    _require(_class_is(value, "numeric"), "Values must be numeric")


def mustBeNumericOrLogical(value):
    """Require numeric or logical storage.

    Example: mustBeNumericOrLogical([True, False])
    """
    _require(_class_is(value, "numeric") or _class_is(value, "logical"), "Values must be numeric or logical")


def mustBeReal(value):
    """Require numeric storage without an imaginary component type.

    Example: mustBeReal([1, 2])
    """
    _real(value)


def mustBeRow(value):
    """Require an array with exactly one row and no additional dimensions.

    Example: mustBeRow([1, 2, 3])
    """
    _require(isrow(value), "Values must form a row")


def mustBeScalar(value):
    """Require exactly one array element.

    Example: mustBeScalar([[7]])
    """
    _require(_count(value) == 1, "Value must be scalar")


def mustBeScalarOrEmpty(value):
    """Require zero or one array element.

    Example: mustBeScalarOrEmpty([])
    """
    _require(_count(value) <= 1, "Value must be scalar or empty")


def mustBeVector(value):
    """Require a row or column vector.

    Example: mustBeVector([[1], [2]])
    """
    _require(isvector(value), "Values must form a vector")


def mustBeVectorOrEmpty(value):
    """Require a row vector, column vector, or empty array.

    Example: mustBeVectorOrEmpty(zeros(0, 0))
    """
    _require(_count(value) == 0 or isvector(value), "Values must form a vector or be empty")


def mustBeSorted(value, direction="ascend", dim=None):
    """Require sorted numeric slices along a 1-based dimension.

    Example: mustBeSorted([9, 4, 1], 'descend')
    """
    _require(issorted(value, dim, direction), "Values must be sorted")


def mustBeText(value):
    """Require a string or an array of strings and characters.

    Example: mustBeText(['alpha', 'beta'])
    """
    if isinstance(value, CellArray):
        for item in value.ravel(order="F"):
            _require(isinstance(item, CharArray), "Text cells must contain character vectors")
            _text_scalar(item, "Text cell")
    else:
        _text_array(value)


def mustBeTextScalar(value):
    """Require one string or character row.

    Example: mustBeTextScalar(char('alpha'))
    """
    _text_scalar(value, "Value")


def mustBeNonzeroLengthText(value):
    """Require text values of length one or greater.

    Example: mustBeNonzeroLengthText(['a', 'beta'])
    """
    mustBeText(value)
    text = _text_options(value)
    _require(all(len(item) > 0 for item in text), "Text values must have nonzero length")


def mustBeValidVariableName(value):
    """Require text matching identifier rules.

    Example: mustBeValidVariableName('waveform_1')
    """
    _require(isvarname(value), "A valid variable name is required")


def mustBeFile(path):
    """Require every given path to name an existing regular file.

    Example: mustBeFile('/etc/hosts' if isunix() else 'C:/Windows/System32/drivers/etc/hosts')
    """
    _require(isfile(path), "All paths must name existing files")


def mustBeFolder(path):
    """Require every given path to name an existing directory.

    Example: mustBeFolder('.')
    """
    _require(isfolder(path), "All paths must name existing directories")


_ATTRIBUTES = {
    "2d": mustBeMatrix, "row": mustBeRow, "column": mustBeColumn,
    "vector": mustBeVector, "scalar": mustBeScalar, "nonempty": mustBeNonempty,
    "nonsparse": mustBeNonsparse, "real": mustBeReal, "finite": mustBeFinite,
    "nonnan": mustBeNonNan, "integer": mustBeInteger,
    "nonnegative": mustBeNonnegative, "nonpositive": mustBeNonpositive,
    "positive": mustBePositive, "negative": mustBeNegative, "nonzero": mustBeNonzero,
}
_RELATIONS = {
    ">": mustBeGreaterThan, ">=": mustBeGreaterThanOrEqual,
    "<": mustBeLessThan, "<=": mustBeLessThanOrEqual,
}
_SORT = {
    "increasing": "strictascend", "decreasing": "strictdescend",
    "nonincreasing": "descend", "nondecreasing": "ascend",
}


def _elements(values):
    if isinstance(values, (str, CharArray)):
        return [values]
    if isinstance(values, np.ndarray):
        return list(values.ravel(order="F"))
    return list(values)


def _remaining_attribute(value, attribute, options):
    dimensions = size(value)
    if attribute == "scalartext":
        mustBeTextScalar(value)
    elif attribute == "square":
        _require(len(dimensions) <= 2 and dimensions[0] == dimensions[1], "A square matrix is required")
    elif attribute == "diag":
        mustBeMatrix(value)
        data = _real(value)
        if not sparse.issparse(value):
            data = data.reshape(dimensions)
            _require(np.count_nonzero(data) == np.count_nonzero(np.diag(data)), "A diagonal matrix is required")
        else:
            _require(value.count_nonzero() == np.count_nonzero(value.diagonal()), "A diagonal matrix is required")
    elif attribute in ("binary", "even", "odd"):
        data = _real(value)
        if attribute == "binary":
            _require((data == 0) | (data == 1), "Values must be binary")
        else:
            mustBeInteger(value)
            _require(data % 2 == int(attribute == "odd"), f"Values must be {attribute}")
            if attribute == "odd" and sparse.issparse(value):
                mustBeNonzero(value)
    elif attribute in _SORT:
        mustBeSorted(value, _SORT[attribute])
    elif attribute == "3d":
        _require(len(dimensions) <= 3, "At most three dimensions are allowed")
    elif attribute in ("size", "numel", "ndims", "nrows", "ncols"):
        bound = next(options)
        if attribute == "size":
            requested = np.atleast_1d(_real(bound)).ravel()
            axis_count = max(len(requested), len(dimensions))
            requested = np.pad(requested, (0, axis_count - len(requested)), constant_values=1)
            dims = dimensions + (1,) * (axis_count - len(dimensions))
            _require(np.isnan(requested) | (requested == dims), "The array size is incompatible")
        else:
            actual = {"numel": _count(value), "ndims": len(dimensions), "nrows": dimensions[0],
                      "ncols": dimensions[1]}[attribute]
            _require(actual == _integer(bound, 0, "Attribute value"), f"The {attribute} attribute is incompatible")
    else:
        raise ValueError(f"Unsupported validation attribute {attribute!r}")


def validateattributes(value, classes, attributes, function_name=None, variable_name=None, argument_position=None):
    """Check built-in classes and ordered numeric, size, shape or text attributes.

    For options such as size, nrows, ncols, ndims, numel or comparisons,
    place the required value immediately after the attribute. Labels are optional.

    Example: validateattributes([[2.0, 3.0]], ['double'], ['row', 'finite', '>=', 2])
    """
    options = iter(_elements(attributes))
    try:
        mustBeA(value, classes)
        for item in options:
            attribute = _text_scalar(item, "Attribute")
            if attribute in _ATTRIBUTES:
                _ATTRIBUTES[attribute](value)
            elif attribute in _RELATIONS:
                _RELATIONS[attribute](value, next(options))
            else:
                _remaining_attribute(value, attribute, options)
    except StopIteration:
        raise ValueError("An attribute is missing its required value") from None
    except ValueError as error:
        labels = list(filter(None, (function_name, variable_name)))
        if argument_position is not None:
            labels.append(f"argument {argument_position}")
        if labels:
            raise ValueError(f"{', '.join(map(str, labels))}: {error}") from None
        raise


def _text_options(options):
    if isinstance(options, CellArray):
        return [_text_scalar(item, "Option") for item in options.ravel(order="F")]
    return [str(item) for item in _text_array(options).flat]


def validatestring(value, options, function_name=None, variable_name=None, argument_position=None):
    """Resolve a case-insensitive exact or unambiguous prefix match.

    When all candidates extend the same shortest match, choose that match.
    Return the original spelling in options.

    Example: validatestring('lin', ['Linear', 'spline'])
    """
    text = _text_scalar(value, "Value").casefold()
    choices = _text_options(options)
    exact = next((choice for choice in choices if choice.casefold() == text), None)
    if exact is None:
        candidates = sorted((item for item in choices if item.casefold().startswith(text)), key=len)
        if not candidates or not all(item.casefold().startswith(candidates[0].casefold()) for item in candidates):
            owner = variable_name or function_name or (f"argument {argument_position}" if argument_position else "Value")
            raise ValueError(f"{owner} must match an unambiguous option")
        exact = candidates[0]
    return char(exact) if isinstance(options, (CharArray, CellArray)) else exact
