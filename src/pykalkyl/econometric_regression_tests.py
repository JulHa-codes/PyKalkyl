"""Regression diagnostics for serial correlation and structural breaks."""

import numpy as np

from .catalog import _integer
from .econometric_series import _series_matrix, _series_vector
from .econometric_stationarity import _ADF, _complete_series, _fit
from .econometric_tests import _alpha, _integers, _test_settings
from .statistical_learning import _outputs


def collintest(X, *, nargout=3):
    """Return Belsley singular values, condition indices and variance proportions.

    Centering is omitted and columns are scaled to unit Euclidean length.
    Missing rows are omitted before analysis.

    Example: collintest([[1, 1], [1, 3], [1, 4], [1, 7]])
    """
    design = _series_matrix(X)
    design = design[~np.isnan(design).any(axis=1)]
    lengths = np.linalg.norm(design, axis=0)
    if len(design) < design.shape[1] or np.any(lengths == 0):
        raise ValueError("Supply enough complete rows and no all-zero columns")
    _, singular, factors = np.linalg.svd(design / lengths, full_matrices=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        condition = singular[0] / singular
        safe = np.maximum(singular, np.finfo(float).tiny**.25)
        components = (factors / safe[:, None])**2
    return _outputs(nargout, singular[:, None], condition[:, None], components / components.sum(axis=0))


def _regression_error(design, target):
    parameters, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("The regression design is rank-deficient")
    errors = target - design @ parameters
    return errors @ errors


def chowtest(X, y, bp, *, Alpha=.05, Intercept=True, Test="breakpoint", Coeffs=None, nargout=1):
    """Test coefficient stability at one or more breakpoints in numeric data.

    Each index is the last row before the break, counting from one among
    complete rows. Choose breakpoint F-tests or one-sided forecast tests.
    Coeffs can identify a common subset of coefficients for breakpoint tests.

    Example: chowtest([0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3.5, 3.8, 8, 10, 12.5, 14], 4, nargout=4)
    """
    from scipy.stats import f

    design, response = _series_matrix(X), _series_vector(y, "Response")
    if len(response) != len(design):
        raise ValueError("Supply one response per predictor row")
    keep = ~np.isnan(response) & ~np.isnan(design).any(axis=1)
    response, design = response[keep], design[keep]
    if not isinstance(Intercept, (bool, np.bool_)):
        raise ValueError("Intercept must be boolean")
    if Intercept:
        design = np.column_stack((np.ones(len(design)), design))
    if Test not in ("breakpoint", "forecast"):
        raise ValueError("Use breakpoint or forecast as Test")
    if not design.shape[1]:
        raise ValueError("Supply at least one regression coefficient")
    _, (splits, levels) = _test_settings(((bp, "Breakpoints"), (Alpha, "Alpha")))
    _alpha(levels)
    count, width = design.shape
    _integers(splits, width + 1, "Breakpoints")
    if np.any(splits >= count) or (Test == "breakpoint" and np.any(count - splits <= width)):
        raise ValueError("Not enough complete rows in one of the subsamples")
    columns = np.ones(width, dtype=bool) if Coeffs is None else np.asarray(Coeffs).ravel()
    if columns.size != width or columns.dtype.kind != "b" or not columns.any():
        raise ValueError("Supply one boolean flag per coefficient and test at least one")
    if Test == "forecast" and not columns.all():
        raise ValueError("Forecast tests require all coefficients")
    statistics, numerator_df, denominator_df = (np.empty(splits.shape) for _ in range(3))
    for point in np.unique(splits.astype(int)):
        second = np.arange(count) >= point
        if Test == "breakpoint":
            segregated = design * second[:, None]
            full = _regression_error(np.column_stack((design, segregated)), response)
            constrained = _regression_error(np.column_stack((design, segregated[:, ~columns])), response)
            num, den = int(columns.sum()), count - 2 * width
        else:
            full = _regression_error(design[:point], response[:point])
            constrained = _regression_error(design, response)
            num, den = count - point, point - width
        higher = max(constrained - full, 0.)
        statistic = (higher / num) / (full / den) if full else (np.inf if higher else np.nan)
        indices = splits == point
        statistics[indices], numerator_df[indices], denominator_df[indices] = statistic, num, den
    probabilities = f.sf(statistics, numerator_df, denominator_df)
    critical = f.isf(levels, numerator_df, denominator_df)
    return _outputs(nargout, probabilities < levels, probabilities, statistics[()], critical)


def pptest(y, *, Lags=0, Model="AR", Alpha=.05, nargout=1):
    """Run the Phillips-Perron t1 unit-root test for AR, ARD or TS models.

    Use Bartlett-weighted residual autocovariances and MacKinnon t-test
    approximations. Critical value interpolation covers 1% through 10%.

    Example: pptest([2, 1, 4, 1, 5, 1, 4, 2, 5, 0], Lags=2, Model="ARD", nargout=4)
    """
    from scipy.special import ndtr

    if not isinstance(Model, str) or Model not in _ADF:
        raise ValueError("Use AR, ARD, or TS as Model")
    data = _complete_series(y)
    count = len(data) - 1
    steps = _integer(Lags, 0, "Lags")
    level = float(_alpha(np.asarray(Alpha, dtype=float)).item())
    if not .01 <= level <= .10 or steps >= count:
        raise ValueError("Use Alpha from 0.01 through 0.10 and fewer lags than effective observations")
    regressors = [data[:-1]]
    if Model != "AR":
        regressors.append(np.ones(count))
    if Model == "TS":
        regressors.append(np.arange(1, count + 1))
    beta, se, errors, info = _fit(np.column_stack(regressors), np.diff(data))
    autocovariance = np.array([errors[:count - i] @ errors[i:] / count for i in range(steps + 1)])
    weights = 1 - np.arange(1, steps + 1) / (steps + 1)
    long_variance = autocovariance[0] + 2 * weights @ autocovariance[1:]
    if long_variance <= 0 or se[0] <= 0:
        raise ValueError("The test requires positive long-run variance and standard error")
    short_variance = autocovariance[0]
    statistic = np.sqrt(short_variance / long_variance) * beta[0] / se[0]
    statistic -= (long_variance - short_variance) * count * se[0] / (2 * np.sqrt(info["MSE"] * long_variance))
    switch, minimum, maximum, lower, upper, surfaces = _ADF[Model]
    coeff = lower if statistic <= switch else upper
    p = (0. if statistic <= minimum else 1. if statistic >= maximum
         else ndtr(np.polynomial.polynomial.polyval(statistic, coeff)))
    cutoff = np.polynomial.polynomial.polyval(1 / count, np.asarray(surfaces).T)
    critical = np.interp(level, [.01, .05, .1], cutoff)
    info.update({"autoCov": autocovariance[:, None], "NWEst": long_variance})
    return _outputs(nargout, statistic < critical, p, statistic, critical, info)
