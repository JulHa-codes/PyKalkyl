"""Unit-root and random-walk diagnostics for univariate numeric series."""

import numpy as np

from .catalog import _integer
from .econometric_series import _series_vector
from .econometric_tests import _alpha, _integers, _test_settings
from .statistical_learning import _outputs


# MacKinnon (1994) normal-CDF response surfaces and MacKinnon (2010) critical
# surfaces for a single series, evaluated at inverse effective sample size.
_ADF = {
    "AR": (-1.04, -19.04, np.inf, (0.6344, 1.2378, 0.032496), (0.4797, 0.93557, -0.06999, 0.033066),
           ((-2.56574, -2.2358, -3.627, 0), (-1.941, -0.2686, -3.365, 31.223), (-1.61682, 0.2656, -2.714, 25.364))),
    "ARD": (-1.61, -18.83, 2.74, (2.1659, 1.4412, 0.038269), (1.7339, 0.93202, -0.12745, -0.010368),
            ((-3.43035, -6.5393, -16.786, -79.433), (-2.86154, -2.8903, -4.234, -40.04), (-2.56677, -1.5384, -2.809, 0))),
    "TS": (-2.89, -16.18, 0.7, (3.2512, 1.6047, 0.049588), (2.5261, 0.61654, -0.37956, -0.060285),
           ((-3.95877, -9.0531, -28.428, -134.155), (-3.41049, -4.3904, -9.036, -45.374), (-3.12705, -2.5856, -3.925, -22.38))),
}


def _complete_series(y):
    data = _series_vector(y)
    data = data[~np.isnan(data)]
    if len(data) < 4 or np.ptp(data) == 0:
        raise ValueError("At least four varying observations are required")
    return data


def _fit(design, target):
    if len(design) <= design.shape[1]:
        raise ValueError("Too few observations for the fitted regressors")
    beta, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("The regression design is rank-deficient")
    _, r = np.linalg.qr(design, mode="reduced")
    inverse = np.linalg.solve(r, np.eye(len(r)))
    residual = target - design @ beta
    mse = residual @ residual / (len(target) - rank)
    se = np.sqrt(mse * np.sum(inverse**2, axis=1))
    diagnostics = {"coeff": beta[:, None], "se": se[:, None], "res": residual[:, None], "MSE": mse, "size": len(target)}
    return beta, se, residual, diagnostics


def adftest(y, *, lags=0, model="AR", alpha=0.05, nargout=1):
    """Run the t-statistic ADF test with no drift, drift, or trend (AR/ARD/TS).

    Uses MacKinnon's asymptotic p-value approximation and finite-sample
    critical surfaces, interpolating between 1%, 5%, and 10%.

    Example: h, p, t, c = adftest([2, 1, 4, 1, 5, 1, 4, 2, 5, 0], model='ARD', nargout=4)
    """
    from scipy.special import ndtr

    if not isinstance(model, str) or model not in _ADF:
        raise ValueError("Model must be 'AR', 'ARD', or 'TS'")
    data = _complete_series(y)
    lag = _integer(lags, 0, "Lags")
    level = float(_alpha(np.asarray(alpha, dtype=float)))
    if not 0.01 <= level <= 0.1 or lag + 2 >= len(data):
        raise ValueError("Use alpha from 0.01 through 0.10 and fewer lags than observations minus two")
    delta = np.diff(data)
    windows = np.lib.stride_tricks.sliding_window_view(delta, lag + 1)
    regressors = [data[lag:-1], windows[:, :-1][:, ::-1]]
    if model != "AR":
        regressors.append(np.ones(len(windows)))
    if model == "TS":
        regressors.append(np.arange(1, len(windows) + 1))
    beta, se, _, info = _fit(np.column_stack(regressors), windows[:, -1])
    if se[0] == 0:
        raise ValueError("The coefficient standard error is zero")
    statistic = beta[0] / se[0]
    switch, minimum, maximum, lower, upper, surfaces = _ADF[model]
    coefficients = lower if statistic <= switch else upper
    p = (0.0 if statistic <= minimum else 1.0 if statistic >= maximum
         else ndtr(np.polynomial.polynomial.polyval(statistic, coefficients)))
    cutoffs = np.polynomial.polynomial.polyval(1 / len(windows), np.asarray(surfaces).T)
    critical = np.interp(level, [0.01, 0.05, 0.1], cutoffs)
    return _outputs(nargout, statistic < critical, p, statistic, critical, info)


def kpsstest(y, *, lags=0, trend=True, alpha=0.05, nargout=1):
    """Test level or trend stationarity with the KPSS statistic and Bartlett lags.

    P-values and cutoffs are linearly interpolated from asymptotic tables.
    Select alpha between 0.01 and 0.10 and set trend=False for level stationarity.

    Example: h, p, statistic = kpsstest([2, 1, 4, 1, 5, 1, 4, 2, 5, 0], trend=False, nargout=3)
    """
    if not isinstance(trend, (bool, np.bool_)):
        raise ValueError("Trend must be boolean")
    data = _complete_series(y)
    shape, (lags, levels) = _test_settings(((lags, "Lags"), (alpha, "Alpha")))
    _integers(lags, 0, "Lags")
    if np.any((levels < 0.01) | (levels > 0.1) | ~np.isfinite(levels)) or np.any(lags >= len(data)):
        raise ValueError("Use alpha from 0.01 through 0.10 and lags smaller than the number of observations")
    time = np.arange(len(data), dtype=float)
    design = np.column_stack((np.ones(len(data)), time)) if trend else np.ones((len(data), 1))
    _, _, residual, info = _fit(design, data)
    numerator = np.sum(np.cumsum(residual)**2) / len(data)**2
    variance = np.empty(shape)
    statistics = np.empty(shape)
    for k in np.unique(lags.astype(np.intp)):
        nw = residual @ residual
        for lag in range(1, k + 1):
            nw += 2 * (1 - lag / (k + 1)) * (residual[:-lag] @ residual[lag:])
        nw /= len(data)
        if nw <= 0:
            raise ValueError("The estimated long-run variance must be positive")
        variance[lags == k] = nw
        statistics[lags == k] = numerator / nw
    table = [0.119, 0.146, 0.176, 0.216] if trend else [0.347, 0.463, 0.574, 0.739]
    sizes = [0.1, 0.05, 0.025, 0.01]
    critical = np.interp(levels, sizes[::-1], table[::-1])
    p = np.interp(statistics, table, sizes)
    info["NWEst"] = variance[()]
    return _outputs(nargout, statistics > critical, p, statistics[()], critical, info)


def vratiotest(y, *, period=2, iid=False, alpha=0.05, nargout=1):
    """Apply the Lo-MacKinlay overlapping variance-ratio random-walk test.

    Uses the heteroskedasticity-robust statistic by default. Optional outputs
    give p-value, standardized statistic, cutoff and the variance ratio.

    Example: h, p, z, c, ratio = vratiotest([1, 3, 2, 5, 7, 6, 10], nargout=5)
    """
    from scipy.special import ndtr, ndtri

    if not isinstance(iid, (bool, np.bool_)):
        raise ValueError("IID must be boolean")
    data = _complete_series(y)
    shape, (periods, levels) = _test_settings(((period, "Period"), (alpha, "Alpha")))
    _integers(periods, 2, "Period")
    _alpha(levels)
    delta = np.diff(data)
    count = len(delta)
    if np.any(periods >= count):
        raise ValueError("Period must be smaller than the number of increments")
    centered = delta - delta.mean()
    energy = centered @ centered
    if energy == 0:
        raise ValueError("The return increments must vary")
    squared = centered**2
    cumulative = np.r_[0, np.cumsum(centered)]
    ratio, statistic = np.empty(shape), np.empty(shape)
    for q in np.unique(periods.astype(np.intp)):
        aggregate = cumulative[q:] - cumulative[:-q]
        normalizer = q * (count - q + 1) * (1 - q / count)
        width_ratio = ((aggregate @ aggregate) / normalizer) / (energy / (count - 1))
        if iid:
            avar = 2 * (2 * q - 1) * (q - 1) / (3 * q * count)
        else:
            avar = sum((2 * (1 - k / q))**2 * (squared[:-k] @ squared[k:]) / energy**2
                        for k in range(1, q))
        if avar <= 0:
            raise ValueError("The variance of the test statistic must be positive")
        ratio[periods == q] = width_ratio
        statistic[periods == q] = (width_ratio - 1) / np.sqrt(avar)
    p = 2 * ndtr(-abs(statistic))
    return _outputs(nargout, p <= levels, p, statistic[()], -ndtri(levels / 2), ratio[()])
