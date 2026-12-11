"""Distribution fits and Wishart random measures."""

import numpy as np

from .statistical_descriptive import _symmetric_matrix
from .statistical_fit_diagnostics import _complete_sample, _significance
from .statistical_learning import _outputs
from .statistical_probability import gamrnd
from .statistics import _numeric_array


def _wishart_factor(matrix, given, inverse):
    scale = _symmetric_matrix(np.atleast_2d(matrix), "Scale matrix")
    if not scale.size:
        raise ValueError("Supply a nonempty scale matrix")
    if given is not None:
        factor = _numeric_array(given, "Triangular factor").astype(float, copy=False)
        valid = np.tril(factor) if inverse else np.triu(factor)
        if (factor.shape != scale.shape or not np.array_equal(factor, valid)
                or not np.all(np.isfinite(factor)) or np.any(np.diag(factor) <= 0)):
            raise ValueError("Supply the corresponding triangular factor with positive diagonal")
        return factor
    try:
        factor = np.linalg.cholesky(scale)
    except np.linalg.LinAlgError as error:
        raise ValueError("The scale matrix must be positive definite") from error
    return np.linalg.solve(factor, np.eye(len(scale))) if inverse else factor.T


def _wishart_draw(upper, degrees, seed, inverse):
    rank = len(upper)
    df = float(np.asarray(degrees).item())
    if not np.isfinite(df) or df <= 0 or (df <= rank - 1 and (inverse or df != int(df))):
        raise ValueError("Use positive degrees of freedom, greater than dimension minus one for this draw")
    generator = np.random.default_rng(seed)
    if df <= rank - 1:
        norms = generator.standard_normal((int(df), rank)) @ upper
        return norms.T @ norms
    triangular = np.tril(generator.standard_normal((rank, rank)), -1)
    triangular[np.diag_indices(rank)] = np.sqrt(generator.chisquare(df - np.arange(rank)))
    norms = upper.T @ triangular
    if inverse:
        product = np.linalg.solve(norms, np.eye(rank))
        return product.T @ product
    return norms @ norms.T


def wishrnd(Sigma, nu, D=None, *, seed=None, nargout=1):
    """Draw a Wishart matrix and optionally return its upper scale factor.

    Positive integer nu may yield a singular sample when it is less
    than the dimension. Noninteger nu must exceed dimension minus one.

    Example: wishrnd([[2, .5], [.5, 1]], 4, seed=7, nargout=2)
    """
    upper = _wishart_factor(Sigma, D, False)
    return _outputs(nargout, _wishart_draw(upper, nu, seed, False), upper)


def iwishrnd(Tau, nu, DInv=None, *, seed=None, nargout=1):
    """Draw an inverse Wishart matrix and optionally return the lower factor.

    The saved factor satisfies DInv.T @ DInv = inv(Tau).

    Example: iwishrnd([[2, .5], [.5, 1]], 5, seed=7, nargout=2)
    """
    lower = _wishart_factor(Tau, DInv, True)
    return _outputs(nargout, _wishart_draw(lower, nu, seed, True), lower)


def randg(A=1, *dimensions, seed=None):
    """Draw Gamma random numbers with unit scale and optional dimensions.

    Example: randg(2.5, 2, 3, seed=8)
    """
    return gamrnd(A, 1, *dimensions, seed=seed)


def _normal_fit_intervals(objective, internal, unpack, alpha, nargout):
    estimate = unpack(internal)
    level = _significance(alpha)
    if nargout == 1:
        return estimate[None, :]
    from scipy.special import ndtri

    steps = np.maximum(1, np.abs(internal)) * np.finfo(float).eps**.25
    offsets = np.diag(steps)
    hessian = np.empty((len(internal), len(internal)))
    center = objective(internal)
    for i, di in enumerate(offsets):
        for j, dj in enumerate(offsets[:i + 1]):
            if i == j:
                value = objective(internal + di) - 2 * center + objective(internal - di)
                divisor = di[i]**2
            else:
                value = (objective(internal + di + dj) + objective(internal - di - dj)
                         - objective(internal - di + dj) - objective(internal + di - dj))
                divisor = 4 * di[i] * dj[j]
            hessian[i, j] = hessian[j, i] = value / divisor
    valid = np.all(np.isfinite(hessian))
    if valid and np.min(np.linalg.eigvalsh(hessian)) > 0:
        limits = -ndtri(level / 2) * np.sqrt(np.diag(np.linalg.inv(hessian)))
        interval = np.stack((unpack(internal - limits), unpack(internal + limits)))
    else:
        interval = np.full((2, len(internal)), np.nan)
    return _outputs(nargout, estimate[None, :], interval)


def gevfit(x, alpha=.05, *, nargout=1):
    """Fit GEV shape, scale and location to an uncensored sample.

    Request optional approximate Wald intervals based on local curvature.

    Example: gevfit([.3, .8, 1.4, 1.5, 2.4, 3.1, 3.2, 4.1, 7.9])
    """
    from scipy.stats import genextreme

    data = _complete_sample(x)
    shift, spread = data.mean(), data.std()
    scaled = (data - shift) / spread
    scipy_shape, location, scale = genextreme.fit(scaled)
    internal = np.asarray([-scipy_shape, np.log(scale), location])

    def evaluate(params):
        shape, logs, loc = params
        return -np.sum(genextreme.logpdf(scaled, -shape, loc=loc, scale=np.exp(logs)))

    def unpack(params):
        shape, logs, loc = params
        return np.asarray([shape, spread * np.exp(logs), shift + spread * loc])

    return _normal_fit_intervals(evaluate, internal, unpack, alpha, nargout)


def gpfit(x, alpha=.05, *, nargout=1):
    """Fit generalized Pareto shape and scale with location fixed at zero.

    Request optional approximate Wald intervals based on local curvature.

    Example: gpfit([.1, .2, .4, .45, .5, .9, 1.3, 1.9, 6])
    """
    from scipy.stats import genpareto

    data = _complete_sample(x)
    if np.any(data < 0):
        raise ValueError("Subtract the threshold before supplying nonnegative exceedances")
    norm = data.mean()
    scaled = data / norm
    shape, _, scale = genpareto.fit(scaled, floc=0)
    internal = np.asarray([shape, np.log(scale)])

    def evaluate(params):
        return -np.sum(genpareto.logpdf(scaled, params[0], scale=np.exp(params[1])))

    def unpack(params):
        return np.asarray([params[0], norm * np.exp(params[1])])

    return _normal_fit_intervals(evaluate, internal, unpack, alpha, nargout)


def nbinfit(data, alpha=.05, *, nargout=1):
    """Fit negative binomial size and success probability to count data.

    A finite maximum-likelihood estimate requires overdispersed data.
    Request nargout=2 for approximate Wald intervals.

    Example: nbinfit([0, 0, 1, 2, 6, 0, 1, 11, 3], nargout=2)
    """
    from scipy.optimize import brentq
    from scipy.special import digamma, expit, logit
    from scipy.stats import nbinom

    values = _complete_sample(data, 2)
    if np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError("Supply nonnegative integer counts")
    mean = values.mean()
    if values.var() <= mean:
        raise ValueError("The count sample does not have a finite negative-binomial size estimate")

    def profile_score(size):
        return np.mean(digamma(values + size) - digamma(size)) - np.log1p(mean / size)

    moment = mean**2 / (values.var() - mean)
    bound = max(1., 4 * moment)
    while profile_score(bound) > 0 and bound < 1e12:
        bound *= 4
    size = brentq(profile_score, np.finfo(float).eps, bound)
    internal = np.asarray([np.log(size), logit(size / (size + mean))])

    def evaluate(params):
        return -np.sum(nbinom.logpmf(values, np.exp(params[0]), expit(params[1])))

    def unpack(params):
        return np.asarray([np.exp(params[0]), expit(params[1])])

    return _normal_fit_intervals(evaluate, internal, unpack, alpha, nargout)
