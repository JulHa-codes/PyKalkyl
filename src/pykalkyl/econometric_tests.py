"""Model specification and time series disturbance tests."""

import numpy as np

from .econometric_series import _acf, _series_vector
from .statistical_descriptive import _symmetric_matrix
from .statistical_learning import _density_result, _distribution_data, _outputs
from .statistics import _numeric_array


def _test_settings(values):
    shape, _, parameters = _distribution_data(values)
    return shape, [np.broadcast_to(value, shape) for value in parameters]


def _integers(values, minimum, label):
    if not np.all(np.isfinite(values) & (values >= minimum) & (values == np.floor(values))):
        raise ValueError(f"{label} must contain integers greater than or equal to {minimum}")
    return values


def _alpha(values):
    if not np.all((values > 0) & (values < 1)):
        raise ValueError("Alpha must be between zero and one")
    return values


def _chi2_outputs(statistic, dof, alpha, nargout):
    from scipy.stats import chi2

    _integers(dof, 1, "Degrees of freedom")
    _alpha(alpha)
    probability = chi2.sf(statistic, dof)
    critical = chi2.isf(alpha, dof)
    return _outputs(nargout, probability <= alpha, probability, statistic, critical)


def lbqtest(res, *, lags=None, dof=None, alpha=0.05, nargout=1):
    """Test residual serial correlation with Ljung-Box's portmanteau statistic.

    Use scalar or equal-sized lag, degrees-of-freedom and significance settings.

    Example: h, p, q = lbqtest([1, -1, 1, -1, 1, -1], lags=2, nargout=3)
    """
    data = _series_vector(res, "Residuals")
    count = np.count_nonzero(~np.isnan(data))
    steps = min(20, count - 1) if lags is None else lags
    _, (steps, degrees, level) = _test_settings(((steps, "Lags"), (steps if dof is None else dof, "DoF"), (alpha, "Alpha")))
    _integers(steps, 1, "Lags")
    if steps.size == 0 or steps.max() >= count or np.any(degrees > steps):
        raise ValueError("Require 1 <= DoF <= Lags < effective sample size")
    max_lag = int(steps.max())
    rho = _acf(data, max_lag)[1:]
    values = count * (count + 2) * np.cumsum(rho**2 / (count - np.arange(1, max_lag + 1)))
    return _chi2_outputs(values[steps.astype(np.intp) - 1], degrees, level, nargout)


def archtest(res, *, lags=1, alpha=0.05, nargout=1):
    """Test for ARCH effects using a lagged regression of squared residuals.

    Outputs are rejection, p-value, LM statistic and chi-square cutoff.

    Example: archtest([0.1, 2, 3, 1, 0.1, 0.2, 5, 4], lags=1)
    """
    data = _series_vector(res, "Residuals")
    data = data[~np.isnan(data)]
    shape, (steps, levels) = _test_settings(((lags, "Lags"), (alpha, "Alpha")))
    _integers(steps, 1, "Lags")
    if not steps.size or steps.max() >= len(data) - 2:
        raise ValueError("Lags must be smaller than the effective sample size minus two")
    scale = np.max(abs(data))
    if scale == 0:
        raise ValueError("Squared residuals must vary")
    squares = (data / scale)**2
    statistics = np.empty(shape)
    for lag in np.unique(steps.astype(np.intp)):
        windows = np.lib.stride_tricks.sliding_window_view(squares, lag + 1)
        response = windows[:, -1]
        total = np.sum((response - response.mean())**2)
        if total == 0:
            raise ValueError("Squared residuals must vary after lag adjustment")
        design = np.column_stack((np.ones(len(windows)), windows[:, :-1]))
        beta = np.linalg.lstsq(design, response, rcond=None)[0]
        unexplained = np.sum((response - design @ beta)**2)
        statistics[steps == lag] = len(response) * np.clip(1 - unexplained / total, 0, 1)
    return _chi2_outputs(statistics[()], steps, levels, nargout)


def lratiotest(u_log_l, r_log_l, dof, alpha=0.05, *, nargout=1):
    """Likelihood-ratio test from unrestricted and restricted log likelihoods.

    Example: h, p, statistic = lratiotest(-10, -15, 2, nargout=3)
    """
    _, (u, r, df, levels) = _test_settings(((u_log_l, "Unrestricted log likelihood"),
                                          (r_log_l, "Restricted log likelihood"), (dof, "DoF"), (alpha, "Alpha")))
    if not np.all(np.isfinite(u) & np.isfinite(r) & (u >= r)):
        raise ValueError("Log likelihoods must be finite with unrestricted at least restricted")
    return _chi2_outputs(2 * (u - r), df, levels, nargout)


def lmtest(score, param_cov, dof, alpha=0.05, *, nargout=1):
    """Score test using an evaluated score vector and parameter covariance.

    Example: h, p, statistic = lmtest([1, 2], [[2, 0], [0, 1]], 1, nargout=3)
    """
    vector = _series_vector(score, "Score", missing=False)
    cov = _symmetric_matrix(param_cov, "Parameter covariance")
    if cov.shape != (len(vector),) * 2:
        raise ValueError("Covariance and score dimensions must agree")
    if not np.all(np.linalg.eigvalsh(cov) >= -np.finfo(float).eps * np.linalg.norm(cov)):
        raise ValueError("Parameter covariance must be positive semidefinite")
    _, (df, levels) = _test_settings(((dof, "DoF"), (alpha, "Alpha")))
    if np.any(df > len(vector)):
        raise ValueError("Degrees of freedom cannot exceed the number of parameters")
    statistic = np.maximum(0, vector @ cov @ vector)
    return _chi2_outputs(np.broadcast_to(statistic, df.shape)[()], df, levels, nargout)


def waldtest(r, jacobian, est_cov, alpha=0.05, *, nargout=1):
    """Wald test for evaluated restrictions and their Jacobian.

    Example: h, p, statistic = waldtest([2], [[1, 0]], [[0.5, 0], [0, 1]], nargout=3)
    """
    from scipy.linalg import solve_triangular

    restriction = _series_vector(r, "Restrictions", missing=False)
    derivative = np.atleast_2d(_numeric_array(jacobian, "Jacobian"))
    cov = _symmetric_matrix(est_cov, "Estimate covariance")
    if not len(restriction) or derivative.shape != (len(restriction), len(cov)) or not np.isfinite(derivative).all():
        raise ValueError("Jacobian dimensions must match restrictions and parameters")
    try:
        factor = np.linalg.cholesky(derivative @ cov @ derivative.T)
    except np.linalg.LinAlgError:
        raise ValueError("Restrictions must have positive definite covariance") from None
    normalized = solve_triangular(factor, restriction, lower=True)
    levels = _numeric_array(alpha, "Alpha")
    stat = np.broadcast_to(normalized @ normalized, levels.shape)[()]
    return _chi2_outputs(stat, np.asarray(len(restriction)), levels, nargout)


def aicbic(log_l, num_param, num_obs=None, *, normalize=False, nargout=1):
    """Return AIC, optional BIC and optional information criteria structure.

    Includes AICc, CAIC and HQC when the number of observations is supplied.

    Example: aic, bic, ic = aicbic(-40, 3, 60, nargout=3)
    """
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("Normalize must be boolean")
    if num_obs is None and (normalize or nargout != 1):
        raise ValueError("Supply observation counts for normalization, BIC, or multiple criteria")
    shape, dtype, (likelihood, params, count) = _distribution_data(
        ((log_l, "Log likelihood"), (num_param, "Parameter count"), (1 if num_obs is None else num_obs, "Observation count"))
    )
    _integers(params, 0, "Parameter count")
    _integers(count, 1, "Observation count")
    if np.isnan(likelihood).any() or np.isposinf(likelihood).any():
        raise ValueError("Log likelihood must be finite or negative infinity")
    likelihood_term = -2 * likelihood
    aic = likelihood_term + 2 * params
    scale = count if normalize else 1

    def cast(value):
        return _density_result(np.broadcast_to(value / scale, shape), shape, dtype)

    if num_obs is None:
        return cast(aic)
    bic = likelihood_term + np.log(count) * params
    aic_value, bic_value = cast(aic), cast(bic)
    with np.errstate(divide="ignore", invalid="ignore"):
        aicc = np.where(count > params + 1, aic + 2 * params * (params + 1) / (count - params - 1), np.inf)
        hqc = likelihood_term + np.where(params > 0, 2 * np.log(np.log(count)) * params, 0)
    return _outputs(nargout, aic_value, bic_value, {"aic": aic_value, "bic": bic_value,
                    "aicc": cast(aicc), "caic": cast(bic + params), "hqc": cast(hqc)})
