"""Multivariate normal and Student t probabilities and sampling."""

import numpy as np

from .catalog import _integer
from .statistical_descriptive import _symmetric_matrix, cholcov, corrcov
from .statistical_learning import _sample_vector
from .statistics import _numeric_array


def _rows(value, name):
    data = np.atleast_2d(_numeric_array(value, name)).astype(float, copy=False)
    if data.ndim != 2 or data.shape[1] == 0:
        raise ValueError(f"{name} must have observations in rows and variables in columns")
    return data


def _covariance(matrix, dimensions, *, diagonal=False, semidefinite=False):
    if matrix is None:
        return np.eye(dimensions)
    values = _numeric_array(matrix, "Covariance")
    if diagonal and (values.ndim <= 1 or values.shape == (1, dimensions)):
        values = np.diag(values.ravel())
    covariance = _symmetric_matrix(values, "Covariance")
    if covariance.shape != (dimensions, dimensions):
        raise ValueError("Covariance size must match the number of variables")
    _, status = cholcov(covariance, semidefinite, nargout=2)
    if status:
        requirement = "positive semidefinite" if semidefinite else "positive definite"
        raise ValueError(f"Covariance must be {requirement}")
    return covariance


def _normal_rows(x, mu):
    points = _rows(x, "X")
    means = np.zeros((1, points.shape[1])) if mu is None else _rows(mu, "Mu")
    if means.shape[1] != points.shape[1] or not np.isfinite(means).all():
        raise ValueError("Mu must supply finite means for the same number of variables as X")
    if points.shape[0] != means.shape[0] and 1 not in (points.shape[0], means.shape[0]):
        raise ValueError("X and Mu must have equal row counts or one must have one row")
    return points - means


def mvnpdf(x, mu=None, sigma=None):
    """Evaluate normal joint densities as a column, with one shared covariance.

    X and Mu are observation rows. One row broadcasts across the other input.
    Sigma can be positive definite covariance or its diagonal variances.

    Example: mvnpdf([[0, 0], [1, 0]])
    """
    from scipy.stats import multivariate_normal

    centered = _normal_rows(x, mu)
    covariance = _covariance(sigma, centered.shape[1], diagonal=True)
    finite = np.isfinite(centered).all(axis=1)
    output = np.zeros(len(centered))
    output[np.isnan(centered).any(axis=1)] = np.nan
    output[finite] = multivariate_normal.pdf(centered[finite], cov=covariance)
    return output[:, None]


def _bounds(upper, lower):
    if lower is None:
        return np.full_like(upper, -np.inf)
    lower = _rows(lower, "Lower limits")
    if lower.shape[1] != upper.shape[1] or lower.shape[0] not in (1, len(upper)):
        raise ValueError("Lower limits must match the shape of X or have a single row")
    if np.any(lower > upper):
        raise ValueError("Lower limits must not exceed upper limits")
    return np.broadcast_to(lower, upper.shape)


def _integration_data(points, lower):
    missing = (np.isnan(points) | np.isnan(lower)).any(axis=1)
    interior = ~missing & (points > lower).all(axis=1)
    output = np.zeros(len(points))
    output[missing] = np.nan
    return interior, output


def _rng(seed):
    return np.random.default_rng(None if seed is None else _integer(seed, 0, "Seed"))


def mvncdf(x, mu=None, sigma=None, *, lower=None, seed=0):
    """Evaluate normal rectangle probabilities for a shared covariance matrix.

    Rows of X are upper limits. Give finite or infinite lower limits with
    lower. Correlated dimensions use SciPy's numerical integration.

    Example: mvncdf([[0, 0], [1, 1]])
    """
    from scipy.special import ndtr
    from scipy.stats import multivariate_normal

    centered = _normal_rows(x, mu)
    covariance = _covariance(sigma, centered.shape[1], diagonal=True)
    bounds = _bounds(centered, None) if lower is None else _bounds(centered, _normal_rows(lower, mu))
    inside, output = _integration_data(centered, bounds)
    up, low = centered[inside], bounds[inside]
    variance = np.diag(covariance)
    if np.array_equal(covariance, np.diag(variance)):
        scale = np.sqrt(variance)
        up, low = up / scale, low / scale
        interval = np.where(low > 0, ndtr(-low) - ndtr(-up), ndtr(up) - ndtr(low))
        output[inside] = interval.prod(axis=1)
    elif inside.any():
        output[inside] = multivariate_normal.cdf(
            up, cov=covariance, lower_limit=low, abseps=1e-8, releps=1e-8, rng=_rng(seed)
        )
    return output[:, None]


def mvnrnd(mu, sigma, n=None, *, seed=None):
    """Draw multivariate normal rows using a shared semidefinite covariance.

    When n is omitted, each row of Mu gives the mean of one sample.

    Example: mvnrnd([1, 2], [[1, 0.3], [0.3, 1]], 4, seed=3)
    """
    means = _rows(mu, "Mu")
    if not np.isfinite(means).all():
        raise ValueError("Mu must be finite")
    covariance = _covariance(sigma, means.shape[1], diagonal=True, semidefinite=True)
    factor = cholcov(covariance)
    count = len(means) if n is None else _integer(n, 0, "Sample count")
    if len(means) not in (1, count):
        raise ValueError("Mu must have one row or n rows")
    return means + _rng(seed).standard_normal((count, len(factor))) @ factor


def _correlation(c, dimensions, *, semidefinite=False):
    covariance = _covariance(c, dimensions, semidefinite=semidefinite)
    if (np.diag(covariance) <= 0).any():
        raise ValueError("C must have a strictly positive diagonal")
    return corrcov(covariance)


def _degrees_of_freedom(nu, count):
    degrees = _sample_vector(nu, "Degrees of freedom").astype(float)
    if degrees.size not in (1, count) or not np.all(degrees > 0):
        raise ValueError("Use a positive degrees-of-freedom value or one per row")
    return np.broadcast_to(degrees, (count,))


def mvtpdf(x, c, nu):
    """Evaluate joint Student t densities after rescaling C to correlation form.

    The degrees of freedom can be scalar or one per row of X.

    Example: mvtpdf([[0, 0], [1, 0]], [[1, 0.5], [0.5, 1]], 3)
    """
    from scipy.stats import multivariate_t

    points = _rows(x, "X")
    correlation = _correlation(c, points.shape[1])
    degrees = _degrees_of_freedom(nu, len(points))
    finite = np.isfinite(points).all(axis=1)
    output = np.zeros(len(points))
    output[np.isnan(points).any(axis=1)] = np.nan
    for df in np.unique(degrees[finite]):
        rows = finite & (degrees == df)
        output[rows] = multivariate_t.pdf(points[rows], shape=correlation, df=df)
    return output[:, None]


def mvtcdf(x, c, nu, *, lower=None, max_points=None, seed=0):
    """Integrate Student t rectangle probabilities with optional lower limits.

    C is converted to correlation form. The degrees of freedom can be a
    scalar or one per row. A seed makes SciPy integration reproducible.

    Example: mvtcdf([[0, 0]], [[1, 0.5], [0.5, 1]], 5)
    """
    from scipy.special import ndtr, stdtr
    from scipy.stats import multivariate_normal, multivariate_t

    points = _rows(x, "X")
    correlation = _correlation(c, points.shape[1])
    degrees = _degrees_of_freedom(nu, len(points))
    bounds = _bounds(points, lower)
    inside, output = _integration_data(points, bounds)
    generator = _rng(seed)
    budget = 10000 * points.shape[1] if max_points is None else _integer(max_points, 1, "Max points")
    if points.shape[1] == 1:
        a, b, df = bounds[inside, 0], points[inside, 0], degrees[inside]
        def evaluate(x):
            return np.where(np.isinf(df), ndtr(x), stdtr(df, x))

        output[inside] = np.where(a > 0, evaluate(-a) - evaluate(-b), evaluate(b) - evaluate(a))
    else:
        for df in np.unique(degrees[inside]):
            rows = inside & (degrees == df)
            if np.isinf(df):
                output[rows] = multivariate_normal.cdf(
                    points[rows], cov=correlation, lower_limit=bounds[rows], maxpts=budget, rng=generator
                )
            else:
                output[rows] = multivariate_t.cdf(
                    points[rows], shape=correlation, df=df, lower_limit=bounds[rows],
                    maxpts=budget, random_state=generator,
                )
    return output[:, None]


def mvtrnd(c, nu, n=None, *, seed=None):
    """Draw Student t vectors with shared correlation and positive degrees of freedom.

    Supply n or a vector of degrees of freedom to choose the number of rows.

    Example: mvtrnd([[1, 0.5], [0.5, 1]], 3, 4, seed=3)
    """
    matrix = _symmetric_matrix(c, "C")
    correlation = _correlation(matrix, len(matrix), semidefinite=True)
    factor = cholcov(correlation)
    count = _sample_vector(nu, "Degrees of freedom").size if n is None else _integer(n, 0, "Sample count")
    degrees = _degrees_of_freedom(nu, count)
    generator = _rng(seed)
    normal = generator.standard_normal((count, len(factor))) @ factor
    finite = np.isfinite(degrees)
    scale = np.ones(count)
    scale[finite] = np.sqrt(generator.chisquare(degrees[finite]) / degrees[finite])
    with np.errstate(divide="ignore", invalid="ignore"):
        return normal / scale[:, None]
