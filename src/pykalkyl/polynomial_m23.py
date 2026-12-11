"""Evaluate, manipulate and fit dense polynomials in descending power order."""

import warnings

import numpy as np
from scipy import linalg

from .catalog import _integer
from .matrix_algebra import _floating_matrix
from .matrix_generators_m23 import _numeric_array, _numeric_vector


def _coefficients(p):
    values = _numeric_vector(p, "Coefficients")
    if not values.size:
        raise ValueError("Supply at least one polynomial coefficient")
    return values


def polyvalm(p, x):
    """Evaluate descending polynomial coefficients at a dense square matrix.

    The constant term multiplies the identity and powers are matrix products.

    Example: polyvalm([2, 1, 3], [[1, 2], [0, 1]])
    """
    coefficients = _coefficients(p)
    matrix = _floating_matrix(x, square=True)
    identity = np.eye(matrix.shape[0], dtype=np.result_type(matrix, coefficients))
    value = coefficients[0] * identity
    for coefficient in coefficients[1:]:
        value = value @ matrix + coefficient * identity
    return value


def polyfit(x, y, n, *, Normalize=None, nargout=1):
    """Fit a least-squares polynomial of degree n in descending power order.

    Use paired samples and a degree below their count; NaN samples give NaN coefficients. nargout=2 adds
    the QR fit statistics. nargout=3 also returns [center, scale] and
    defaults to sample standard deviation scaling, controlled by Normalize.

    Example: polyfit([10, 11, 12, 13], [4, 6, 8, 10], 1, nargout=3)
    """
    n = _integer(n, 0, "Degree")
    if nargout not in (1, 2, 3) or (
        Normalize is not None and (np.ndim(Normalize) or Normalize not in (True, False))
    ):
        raise ValueError("Choose one to three outputs and a Boolean Normalize option")
    normalize = nargout == 3 if Normalize is None else bool(Normalize)
    sites = _numeric_array(x, "x").ravel(order="F")
    observations = _numeric_array(y, "y").ravel(order="F")
    if sites.size != observations.size or sites.size <= n:
        raise ValueError("Supply paired samples and a degree below their count")
    if np.any(np.isinf(sites)) or np.any(np.isinf(observations)):
        raise ValueError("Fit samples must not be infinite")
    if np.any(np.isnan(sites)) or np.any(np.isnan(observations)):
        # Return all-NaN coefficients when x or y contain NaN.
        row = np.full((1, n + 1), np.nan)
        if nargout == 1:
            return row
        stats = {"R": np.full((n + 1, n + 1), np.nan), "df": sites.size - n - 1, "normr": np.nan, "rsquared": np.nan}
        center_scale = np.array([[np.nan, np.nan]])
        return (row, stats, center_scale) if nargout == 3 else (row, stats)
    if sites.dtype.kind in "bui":
        sites = sites.astype(np.float64)
    if observations.dtype.kind in "bui":
        observations = observations.astype(np.float64)
    dtype = np.result_type(sites, observations, np.float32)
    sites, observations = sites.astype(dtype, copy=False), observations.astype(dtype, copy=False)
    center, scale = (0, 1)
    if normalize:
        center = sites.mean()
        scale = sites.std(ddof=1) if sites.size > 1 else 0.0
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("Normalization requires sites with a positive finite standard deviation")
        sites = (sites - center) / scale
    vandermonde = np.vander(sites, n + 1).astype(dtype, copy=False)
    q, r = linalg.qr(vandermonde, mode="economic")
    coefficients, _, rank, _ = linalg.lstsq(r, q.conj().T @ observations)
    if rank < n + 1:
        warnings.warn("The polynomial fit is rank deficient", RuntimeWarning, stacklevel=2)
    row = coefficients.reshape(1, -1)
    if nargout == 1:
        return row
    residual_norm = float(linalg.norm(observations - vandermonde @ coefficients))
    total_norm = float(linalg.norm(observations - observations.mean()))
    rsquared = 1 - (residual_norm / total_norm) ** 2 if total_norm else np.nan
    stats = {"R": r, "df": sites.size - n - 1, "normr": residual_norm, "rsquared": rsquared}
    return (row, stats, np.array([[center, scale]])) if nargout == 3 else (row, stats)


def polyval(p, x, fitStats=None, centerScale=None, *, nargout=1):
    """Evaluate a polynomial at each point, preserving the shape of the points.

    Supply centerScale from polyfit for a normalized fit. With fitStats and
    nargout=2, also return the prediction standard error at each point.
    Prediction errors are infinite for fits with zero residual degrees of freedom.

    Example: polyval([3, 2, 1], [5, 7, 9])
    """
    if nargout not in (1, 2):
        raise ValueError("Choose one output or request prediction standard errors")
    coefficients = _coefficients(p)
    pts = _numeric_array(x, "Points")
    if centerScale is not None:
        parameters = _numeric_vector(centerScale, "Center and scale")
        if parameters.size != 2 or not np.all(np.isfinite(parameters)) or parameters[1] == 0:
            raise ValueError("Supply a finite center and a nonzero finite scale")
        pts = (pts - parameters[0]) / parameters[1]
    values = np.polyval(coefficients, pts)
    if nargout == 1:
        return values
    if not isinstance(fitStats, dict) or not {"R", "df", "normr"}.issubset(fitStats):
        raise ValueError("Prediction standard errors require fit statistics from polyfit")
    r = _floating_matrix(fitStats["R"], square=True)
    dof = _integer(fitStats["df"], 0, "Degrees of freedom")
    residual = np.asarray(fitStats["normr"])
    if r.shape != (coefficients.size, coefficients.size):
        raise ValueError("Fit statistics must match the polynomial degree")
    if residual.ndim != 0 or residual.dtype.kind not in "uif" or residual < 0 or not np.isfinite(residual):
        raise ValueError("Residual norm must be a finite nonnegative scalar")
    if dof == 0:
        return values, np.full(pts.shape, np.inf)
    vandermonde = np.vander(pts.reshape(-1), coefficients.size)
    transformed = linalg.solve_triangular(r.T, vandermonde.T, lower=True)
    deviation = (float(residual) / np.sqrt(dof)) * np.sqrt(1 + np.sum(np.abs(transformed) ** 2, axis=0))
    return values, deviation.reshape(pts.shape)


def roots(p):
    """Find polynomial roots from descending coefficients and return a column vector.

    Leading zeros are ignored. Trailing zeros produce roots at zero.

    Example: roots([1, 0, -4])
    """
    coefficients = _numeric_vector(p, "Coefficients")
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Root finding requires finite polynomial coefficients")
    return np.roots(coefficients).reshape(-1, 1)


def poly(r):
    """Return row coefficients from a vector of roots or a square matrix.

    A square matrix of order two or greater produces its characteristic polynomial.

    Example: poly([[0, -1], [1, 0]])
    """
    matrix = _floating_matrix(r)
    if matrix.size == 0 or 1 in matrix.shape:
        source = matrix.ravel()
    elif matrix.shape[0] == matrix.shape[1]:
        source = matrix
    else:
        raise ValueError("Supply a root vector or a square matrix")
    if not np.all(np.isfinite(source)):
        raise ValueError("Polynomial construction requires finite numeric values")
    return np.asarray(np.poly(source)).reshape(1, -1)


def _differentiate(coefficients):
    if coefficients.size == 1:
        return np.zeros_like(coefficients)
    powers = np.arange(coefficients.size - 1, 0, -1, dtype=coefficients.real.dtype)
    return coefficients[:-1] * powers


def polyder(p, b=None, *, nargout=1):
    """Differentiate one polynomial, a product, or a quotient.

    Two polynomials with one output differentiate the product. With
    nargout=2, return the numerator and denominator of the quotient derivative.

    Example: polyder([1, 0, -3, 0, -1], [1, 4], nargout=2)
    """
    first = _coefficients(p)
    if nargout == 1:
        product = first if b is None else np.convolve(first, _coefficients(b))
        return _differentiate(product).reshape(1, -1)
    if nargout != 2 or b is None:
        raise ValueError("The quotient derivative needs two polynomials and two outputs")
    second = _coefficients(b)
    if not np.any(second):
        raise ValueError("The denominator polynomial must be nonzero")
    numerator = np.polysub(
        np.convolve(_differentiate(first), second),
        np.convolve(first, _differentiate(second)),
    )
    numerator = np.trim_zeros(numerator, "f")
    if not numerator.size:
        numerator = np.zeros(1, dtype=np.result_type(first, second))
    return numerator.reshape(1, -1), np.convolve(second, second).reshape(1, -1)


def polyint(p, k=0):
    """Integrate descending polynomial coefficients with integration constant k.

    Example: polyint([3, 0, -2], 1)
    """
    coefficients = _coefficients(p)
    constant = _numeric_array(k, "Integration constant")
    if constant.size != 1:
        raise ValueError("Integration constant must be scalar")
    powers = np.arange(coefficients.size, 0, -1, dtype=coefficients.real.dtype)
    integrated = np.empty(coefficients.size + 1, dtype=np.result_type(coefficients, constant.item()))
    integrated[:-1], integrated[-1] = coefficients / powers, constant.item()
    return integrated.reshape(1, -1)
