"""Numerical portfolio risk, performance and return moments."""

import numpy as np

from .financial_cashflows import _cash_flows
from .robotics_transforms import _real
from .statistical_descriptive import _symmetric_matrix
from .statistical_learning import _outputs, _sample_vector


def _covariance(value):
    matrix = _symmetric_matrix(value, "Covariance")
    if not matrix.size:
        raise ValueError("Supply a nonempty square covariance matrix")
    return .5 * matrix + .5 * matrix.T


def _return_moments(mu, cov, t):
    mu = _real(mu, "Expected returns")
    cov = _covariance(cov)
    if mu.ndim > 2 or (mu.ndim == 2 and 1 not in mu.shape) or mu.size != len(cov):
        raise ValueError("Supply one expected return per asset as a vector")
    t = float(_real(t, "Time ratio").item())
    if t <= 0:
        raise ValueError("The period ratio must be positive")
    eigenvalues = np.linalg.eigvalsh(cov)
    if eigenvalues[0] < -1e-12 * max(0.0, eigenvalues[-1]):
        raise ValueError("Covariance must be positive semidefinite")
    return mu, cov, t


def corr2cov(ExpSigma, ExpCorrC=None):
    """Convert standard deviations and optional correlations to covariance.

    Example: corr2cov([2, 3], [[1, .5], [.5, 1]])
    """
    sigma = _sample_vector(ExpSigma, "Standard deviations").astype(float)
    if not sigma.size or not np.all(np.isfinite(sigma) & (sigma >= 0)):
        raise ValueError("Supply finite nonnegative standard deviations")
    if ExpCorrC is None:
        return np.diag(sigma**2)
    cor = _covariance(ExpCorrC)
    if len(cor) != len(sigma) or np.any(np.abs(cor) > 1 + 1e-12) or not np.allclose(np.diag(cor), 1):
        raise ValueError("Supply a correlation matrix matching the vector of standard deviations")
    return cor * np.outer(sigma, sigma)


def cov2corr(ExpCovariance, *, nargout=1):
    """Return standard deviations and optionally their correlation matrix.

    Example: cov2corr([[4, 3], [3, 9]], nargout=2)
    """
    covariance = _covariance(ExpCovariance)
    variances = np.diag(covariance)
    if np.any(variances < 0):
        raise ValueError("Variances must be nonnegative")
    deviations = np.sqrt(variances)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = covariance / np.outer(deviations, deviations)
    return _outputs(nargout, deviations[None, :], correlation)


def arith2geom(ma, Ca, t=1, *, nargout=1):
    """Convert normal arithmetic returns to lognormal geometric moments.

    Pass t as the ratio of geometric to arithmetic periods. Request the
    covariance along with the mean using nargout=2.

    Example: arith2geom([.01, .03], [[.01, .002], [.002, .02]], 2, nargout=2)
    """
    mean, covariance, scale = _return_moments(ma, Ca, t)
    log_mean = scale * (mean.ravel() + np.diag(covariance) / 2)
    gross = np.exp(log_mean)
    return _outputs(nargout, np.expm1(log_mean).reshape(mean.shape),
                    np.outer(gross, gross) * np.expm1(scale * covariance))


def geom2arith(mg, Cg, t=1, *, nargout=1):
    """Convert lognormal geometric returns to normal arithmetic moments.

    Pass t as the ratio of arithmetic to geometric periods. Request the
    covariance along with the mean using nargout=2.

    Example: geom2arith([.04, .05], [[.01, 0], [0, .02]], nargout=2)
    """
    mean, covariance, scale = _return_moments(mg, Cg, t)
    gross = 1 + mean.ravel()
    if np.any(gross <= 0):
        raise ValueError("Geometric means must be greater than -1")
    scaled_covariance = covariance / np.outer(gross, gross)
    if np.any(scaled_covariance <= -1):
        raise ValueError("The input moments do not admit real logarithms")
    result = scale * np.log1p(scaled_covariance)
    return _outputs(nargout, (scale * np.log(gross) - np.diag(result) / 2).reshape(mean.shape), result)


def maxdrawdown(Data, Format="return", *, nargout=1):
    """Calculate peak-to-trough drawdown, optionally with one-based endpoints.

    Each column is a price series. Formats are 'return' for a percentage
    drop as a fraction, 'arithmetic' for a price drop, and 'geometric'
    for a log-price drop.

    Example: maxdrawdown([80, 100, 85, 110, 77, 121], nargout=2)
    """
    values = _cash_flows(Data)
    mode = str(Format).casefold()
    if mode not in ("return", "arithmetic", "geometric"):
        raise ValueError("Use return, arithmetic, or geometric as the format")
    if mode != "arithmetic" and np.any(values <= 0):
        raise ValueError("Relative and log drawdown require positive values")
    if mode == "geometric":
        values = np.log(values)
    peaks = np.maximum.accumulate(values, axis=0)
    losses = peaks - values
    if mode == "return":
        losses /= peaks
    columns = np.arange(values.shape[1])
    ends = np.argmax(losses, axis=0)
    starts = np.argmax((values == peaks[ends, columns]) & (np.arange(len(values))[:, None] <= ends), axis=0)
    return _outputs(nargout, losses[ends, columns][None, :], np.stack((starts + 1, ends + 1)))


def _asset_returns(value):
    assets = np.asarray(value)
    if assets.dtype.kind not in "iuf" or assets.ndim > 2 or not assets.size or np.isinf(assets).any():
        raise ValueError("Supply real asset returns as a vector or a matrix of columns")
    assets = assets.astype(float, copy=False)
    return assets.reshape(-1, 1) if assets.ndim < 2 else assets


def _mean_std(values):
    valid = ~np.isnan(values)
    counts = np.sum(valid, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        center = np.nansum(values, axis=0) / counts
        sd = np.sqrt(np.nansum((values - center)**2, axis=0) / (counts - 1))
    return center, np.where(counts > 1, sd, 0)


def sharpe(Asset, Cash=0):
    """Compute mean excess return divided by asset volatility per column.

    Cash is a scalar or a reference series whose mean is subtracted.
    Missing returns are omitted independently in each series.

    Example: sharpe([[.02, .01], [.05, .02], [-.01, .03]], .005)
    """
    assets = _asset_returns(Asset)
    cash = _asset_returns(Cash)
    if 1 not in cash.shape:
        raise ValueError("Cash must be scalar or a vector")
    mean, sd = _mean_std(assets)
    cash_mean, _ = _mean_std(cash.reshape(-1, 1))
    return np.divide(mean - cash_mean, sd, out=np.full_like(mean, np.nan), where=sd > 0)[None, :]


def inforatio(Asset, Benchmark, *, nargout=1):
    """Compute active return divided by tracking error per asset column.

    Omit missing pairs. Use nargout=2 to also return tracking errors.

    Example: inforatio([.02, .05, -.01], [.01, .03, -.02], nargout=2)
    """
    assets = _asset_returns(Asset)
    reference = _asset_returns(Benchmark)
    if 1 not in reference.shape or reference.size != len(assets):
        raise ValueError("Supply one benchmark return per observation")
    mean, error = _mean_std(assets - reference.reshape(-1, 1))
    ratio = np.divide(mean, error, out=np.full_like(mean, np.nan), where=error > 0)
    return _outputs(nargout, ratio[None, :], error[None, :])


def portstats(ExpReturn, ExpCovariance, Wts=None, *, nargout=1):
    """Return portfolio standard deviations and optionally expected returns.

    Supply one weight row per portfolio. The default is equal allocation.

    Example: portstats([.1, .2], [[.04, .03], [.03, .09]], [.6, .4], nargout=2)
    """
    means, covariance, _ = _return_moments(ExpReturn, ExpCovariance, 1)
    weights = np.full((1, means.size), 1 / means.size) if Wts is None else np.atleast_2d(_real(Wts, "Weights"))
    if weights.ndim != 2 or weights.shape[1] != means.size:
        raise ValueError("Each row of weights must contain one entry per asset")
    variances = np.sum((weights @ covariance) * weights, axis=1)
    return _outputs(nargout, np.sqrt(np.maximum(variances, 0))[:, None], (weights @ means.ravel())[:, None])
