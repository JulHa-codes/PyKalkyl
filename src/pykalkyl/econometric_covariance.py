"""Heteroskedasticity and autocorrelation consistent OLS covariance."""

import numpy as np

from .econometric_series import _finite_scalar, _series_matrix, _series_vector
from .statistical_learning import _outputs


def hac(x, y, *, type="HAC", weights=None, bandwidth=None, intercept=True, small_t=None, nargout=1):
    """Fit OLS and estimate coefficient covariance with HC or Bartlett HAC weights.

    HC0/1/2/3/4 and CLM are available. HAC bandwidth is explicit or uses a
    sample-size rule. Outputs are covariance, standard errors, coefficients.

    Example: cov, se, b = hac([0, 1, 2, 3, 4], [1, 3, 4, 5, 10], nargout=3)
    """
    if not isinstance(type, str) or type not in ("HC", "HAC"):
        raise ValueError("Type must be 'HC' or 'HAC'")
    if not isinstance(intercept, (bool, np.bool_)) or (small_t is not None and not isinstance(small_t, (bool, np.bool_))):
        raise ValueError("Intercept and SmallT must be booleans")
    if small_t is None:
        small_t = type == "HAC"
    matrix = _series_matrix(x, "Predictors")
    response = _series_vector(y, "Response")
    if len(response) != len(matrix):
        raise ValueError("Supply one response per observation")
    keep = ~(np.isnan(matrix).any(axis=1) | np.isnan(response))
    X, y = matrix[keep], response[keep]
    if intercept:
        X = np.column_stack((np.ones(len(X)), X))
    n, p = X.shape
    if n <= p:
        raise ValueError("More complete observations than coefficients are required")
    coefficients, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank != p:
        raise ValueError("The OLS design is rank-deficient")
    Q, R = np.linalg.qr(X, mode="reduced")
    inverse = np.linalg.solve(R, np.eye(p))
    residual = y - X @ coefficients
    scores = Q * residual[:, None]
    if type == "HC":
        method = "HC0" if weights is None else weights
        if not isinstance(method, str) or method not in ("CLM", "HC0", "HC1", "HC2", "HC3", "HC4"):
            raise ValueError("Unsupported HC covariance weighting scheme")
        if method == "CLM":
            estimate = (residual @ residual) / (n - p) * np.eye(p)
        else:
            factors = np.full(n, n / (n - p) if method == "HC1" else 1.0)
            if method in ("HC2", "HC3", "HC4"):
                leverage = np.sum(Q**2, axis=1)
                exponent = {"HC2": 1, "HC3": 2, "HC4": np.minimum(4, leverage / (p / n))}[method]
                if np.any(1 - leverage <= np.finfo(float).eps):
                    raise ValueError("Leverage-adjusted covariance is undefined for leverage one")
                factors /= (1 - leverage)**exponent
            estimate = scores.T @ (scores * factors[:, None])
    else:
        if weights is not None and (not isinstance(weights, str) or weights not in ("BT", "bartlett")):
            raise ValueError("HAC covariance uses the Bartlett kernel")
        bw = 1 + np.floor(4 * (n / 100)**(2 / 9)) if bandwidth is None else _finite_scalar(bandwidth, "Bandwidth")
        if bw <= 0:
            raise ValueError("Bandwidth must be positive")
        estimate = scores.T @ scores
        for lag in range(1, min(int(np.ceil(bw)), n)):
            covariance = scores[lag:].T @ scores[:-lag]
            estimate += (1 - lag / bw) * (covariance + covariance.T)
    estimate = estimate * (n / (n - p)) if small_t else estimate
    covariance = inverse @ estimate @ inverse.T
    se = np.sqrt(np.maximum(0, np.diag(covariance)))
    return _outputs(nargout, covariance, se[:, None], coefficients[:, None])
