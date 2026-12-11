"""Univariate polynomial curve fitting and inference."""

from dataclasses import dataclass
import re

import numpy as np

from .catalog import _integer
from .curve_fitting import _real_array, _vector
from .optimization import _finite_scalar


@dataclass(frozen=True, slots=True)
class PolynomialFitType:
    degree: int


@dataclass(frozen=True, slots=True, eq=False)
class PolynomialCurve:
    model: PolynomialFitType
    coefficients: np.ndarray
    unscaled_covariance: np.ndarray
    center: float
    scale: float
    mse: float
    dof: int

    def __call__(self, x):
        points = _real_array(x, "Evaluation points")
        return np.polyval(self.coefficients, (points - self.center) / self.scale)


def fittype(model):
    """Create a reusable polynomial curve specification 'poly1' to 'poly9'.

    Example: polynomial = fittype('poly2')
    """
    if isinstance(model, PolynomialFitType):
        return model
    if isinstance(model, PolynomialCurve):
        return model.model
    if not isinstance(model, str) or not re.fullmatch(r"poly[1-9]", model.lower()):
        raise ValueError("Supported fit types are 'poly1' through 'poly9'")
    return PolynomialFitType(int(model[-1]))


def coeffnames(fun):
    """Return the ordered p1, p2, ... coefficient names for a polynomial fit.

    Example: names = coeffnames(fittype('poly3'))
    """
    return [f"p{i}" for i in range(1, fittype(fun).degree + 2)]


def _curve(fun):
    if not isinstance(fun, PolynomialCurve):
        raise ValueError("Supply a fitted polynomial from fit")
    return fun


def coeffvalues(fun):
    """Return a copy of the fitted coefficients in descending power order.

    Example: coefficients = coeffvalues(fit([0, 1, 2], [1, 3, 5], 'poly1'))
    """
    return _curve(fun).coefficients.copy()


def _excluded(values, count):
    if values is None or np.size(values) == 0:
        return np.zeros(count, dtype=bool)
    if np.asarray(values).dtype.kind == "b":
        mask = np.asarray(values, dtype=bool).reshape(-1)
        if mask.size != count:
            raise ValueError("Exclude mask must match the data length")
        return mask
    indices = [_integer(value, 1, "Excluded site") - 1 for value in _vector(values, "Exclude")]
    if any(i >= count for i in indices):
        raise ValueError("Excluded indices must lie within the supplied observations")
    excluded = np.zeros(count, dtype=bool)
    excluded[indices] = True
    return excluded


def fit(x, y, fitType, *, Weights=None, Normalize="off", Exclude=None, nargout=1):
    """Fit a weighted least-squares polynomial to real univariate observations.

    Supports poly1 through poly9, positive observation weights (zero omits
    a site), optional centering/scaling, and a logical exclusion mask or
    1-based indices. The fitted result can be evaluated as f(x). With
    nargout=2 or 3, also return fit statistics and solver details.

    Example: f, gof = fit([0, 1, 2, 3], [1, 2, 5, 10], 'poly2', nargout=2)
    """
    from scipy.linalg import solve_triangular

    model = fittype(fitType)
    outputs = _integer(nargout, 1, "Number of outputs")
    if outputs > 3 or Normalize not in ("on", "off"):
        raise ValueError("Use nargout from 1 to 3 and Normalize='on' or 'off'")
    x, y = _vector(x, "x"), _vector(y, "y")
    w = np.ones(x.size) if Weights is None else _vector(Weights, "Weights")
    if not x.size == y.size == w.size or np.any(w < 0):
        raise ValueError("Supply equal-length data and optional nonnegative weights")
    keep = (~_excluded(Exclude, x.size)) & (w > 0)
    x, y, w = x[keep], y[keep], w[keep]
    p = model.degree + 1
    if np.unique(x).size < p:
        raise ValueError("There are too few distinct sites for the requested polynomial")
    center, scale = (x.mean(), x.std(ddof=1)) if Normalize == "on" else (0., 1.)
    design = np.vander((x - center) / scale, p)
    weights = np.sqrt(w)
    basis = weights[:, None] * design
    if not np.isfinite(basis).all() or np.linalg.matrix_rank(basis) < p:
        raise ValueError("Polynomial design is numerically rank deficient")
    q, r = np.linalg.qr(basis, mode="reduced")
    coefficients = solve_triangular(r, q.T @ (y * weights))
    inverse = solve_triangular(r, np.eye(p))
    covariance = inverse @ inverse.T
    residual = y - design @ coefficients
    sse = float(np.sum(w * residual**2))
    dof = len(y) - p
    mse = sse / dof if dof else np.nan
    coefficients.flags.writeable = covariance.flags.writeable = False
    fitted = PolynomialCurve(model, coefficients, covariance, float(center), float(scale), mse, dof)
    if outputs == 1:
        return fitted
    sst = float(np.sum(w * (y - np.average(y, weights=w))**2))
    ratio = sse / sst if sst else np.nan
    gof = {"sse": sse, "rsquare": 1 - ratio, "dfe": dof,
           "adjrsquare": 1 - ratio * (len(y) - 1) / dof if dof else np.nan,
           "rmse": np.sqrt(mse)}
    if outputs == 2:
        return fitted, gof
    return fitted, gof, {"numobs": len(y), "numparam": p, "residuals": residual,
                         "Jacobian": design, "exitflag": 1}


def _confidence(level):
    probability = _finite_scalar(level, "Confidence level")
    if not 0 < probability < 1:
        raise ValueError("Confidence level must be between 0 and 1")
    return probability


def confint(fun, level=0.95):
    """Return lower and upper pointwise confidence limits for coefficients.

    Example: bounds = confint(fit([0, 1, 2, 3], [1, 3, 4, 8], 'poly1'))
    """
    from scipy.stats import t

    model = _curve(fun)
    probability = _confidence(level)
    scale = t.isf((1 - probability) / 2, model.dof)
    delta = scale * np.sqrt(model.mse * model.unscaled_covariance.diagonal())
    return model.coefficients + np.array([-delta, delta])


def predint(fun, x, level=0.95, intopt="observation", simopt="off", *, return_values=False):
    """Return prediction bands at each site for a fitted polynomial.

    Use 'functional' for the fitted mean or 'observation' for a new
    unit-weight observation. 'on' enables simultaneous F-based bands.
    Optional second result returns the predicted responses as a column.

    Example: bounds = predint(fit([0, 1, 2, 3], [1, 3, 4, 8], 'poly1'), [0, 1])
    """
    from scipy.stats import f, t

    model = _curve(fun)
    probability = _confidence(level)
    points = _vector(x, "Prediction sites")
    if intopt not in ("observation", "functional") or simopt not in ("on", "off"):
        raise ValueError("Choose 'observation' or 'functional' and 'on' or 'off'")
    p = model.model.degree + 1
    design = np.vander((points - model.center) / model.scale, p)
    estimate = design @ model.coefficients
    variance = np.einsum("ij,ij->i", design @ model.unscaled_covariance, design)
    dof = model.dof
    critical = (np.sqrt(p * f.isf(1 - probability, p, dof)) if simopt == "on"
                else t.isf((1 - probability) / 2, dof))
    delta = critical * np.sqrt(model.mse * (np.maximum(variance, 0) + (intopt == "observation")))
    bands = np.column_stack((estimate - delta, estimate + delta))
    return (bands, estimate[:, None]) if return_values else bands
