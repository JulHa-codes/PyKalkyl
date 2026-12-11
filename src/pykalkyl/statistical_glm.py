"""Generalized linear regression with dense predictors and canonical links."""

import numpy as np

from .catalog import _integer
from .statistical_descriptive import corrcov
from .statistical_learning import _hypothesis_options, _observations, _outputs, _sample_vector
from .statistics import _numeric_array


def _design(x, constant):
    if not isinstance(constant, str) or constant not in ("on", "off"):
        raise ValueError("Constant must be 'on' or 'off'")
    data = _observations(x, column_vector=True)
    return np.column_stack((np.ones(len(data)), data)) if constant == "on" else data


def _row_parameter(value, default, count, label):
    vector = _sample_vector(default if value is None else value, label).astype(float)
    if vector.size not in (1, count) or np.isinf(vector).any():
        raise ValueError(f"{label} must be scalar or have one value per row, without infinities")
    return np.broadcast_to(vector, (count,))


def _response(y, distr, count):
    values = _numeric_array(y, "Response").astype(float, copy=False)
    if values.shape == (count, 2) and distr == "binomial":
        return values[:, 0], values[:, 1]
    values = _sample_vector(values, "Response")
    if len(values) != count:
        raise ValueError("Supply a response for each predictor row")
    return values, np.ones(count)


def _glm_state(eta, y, count, family):
    from scipy.special import expit, xlog1py, xlogy

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if family == "binomial":
            fitted = count * expit(eta)
            variance = count * expit(eta) * expit(-eta)
            failure = count - y
            deviance = 2 * (xlogy(y, y / count) + xlog1py(failure, -y / count)
                            + y * np.logaddexp(0, -eta) + failure * np.logaddexp(0, eta))
            return fitted, variance, deviance
        if family == "poisson":
            fitted = np.exp(eta)
            deviance = 2 * (xlogy(y, y) - y * eta - y + fitted)
            return fitted, fitted, deviance
        return eta, np.ones_like(eta), (y - eta)**2


def _fit_glm(design, y, count, offset, weights, family, max_iter, tolerance):
    weighted = design * np.sqrt(weights)[:, None]
    if family == "normal":
        coefficients, _, rank, _ = np.linalg.lstsq(weighted, (y - offset) * np.sqrt(weights), rcond=None)
        if rank < design.shape[1]:
            raise ValueError("Predictors must have full column rank")
        return coefficients
    if np.linalg.matrix_rank(weighted) < design.shape[1]:
        raise ValueError("Predictors must have full column rank")
    has_constant = np.any(np.all(design == design[0], axis=0) & (design[0] != 0))
    if has_constant and (not (y > 0).any() or (family == "binomial" and not (y < count).any())):
        raise ValueError("The response has no finite maximum-likelihood fit")
    coefficients = np.zeros(design.shape[1])
    for _ in range(max_iter):
        eta = design @ coefficients + offset
        mean, variance, deviance = _glm_state(eta, y, count, family)
        working_weight = np.sqrt(weights * np.maximum(variance, np.finfo(float).tiny))
        if not np.isfinite(working_weight).all():
            raise ValueError("The initial fitted means are outside the numerical range")
        step, _, _, _ = np.linalg.lstsq(design * working_weight[:, None],
                                        weights * (y - mean) / working_weight, rcond=None)
        loss = weights @ deviance
        for _ in range(40):
            candidate = coefficients + step
            _, _, updated = _glm_state(design @ candidate + offset, y, count, family)
            new_loss = weights @ updated
            if np.isfinite(new_loss) and new_loss <= loss + 16 * np.finfo(float).eps * (1 + abs(loss)):
                break
            step *= 0.5
        else:
            raise RuntimeError("GLM iteration could not find a descent step")
        if np.linalg.norm(step, ord=np.inf) <= tolerance * (1 + np.linalg.norm(candidate, ord=np.inf)):
            return candidate
        coefficients = candidate
    raise RuntimeError("GLM iteration did not converge")


def glmfit(x, y, distr, *, link=None, constant="on", offset=None, weights=None,
           max_iter=100, tolerance=1e-8, nargout=1):
    """Fit normal/identity, binomial/logit, or Poisson/log regression.

    Binomial responses can be success/trial columns. Supports weights,
    offsets, and an optional intercept. Outputs are coefficients, deviance,
    and diagnostics including coefficient covariance for glmval.

    Example: b, dev, stats = glmfit([0, 1, 2, 3], [1, 3, 5, 7], 'normal', nargout=3)
    """
    from scipy.special import ndtr, stdtr

    links = {"normal": "identity", "binomial": "logit", "poisson": "log"}
    if not isinstance(distr, str) or distr not in links or (link is not None and link != links[distr]):
        raise ValueError("Use normal/identity, binomial/logit, or poisson/log")
    limit = _integer(max_iter, 1, "Maximum iterations")
    tolerance = _numeric_array(tolerance, "Tolerance")
    if tolerance.ndim != 0 or not 0 < tolerance < np.inf:
        raise ValueError("Tolerance must be finite and positive")
    design = _design(x, constant)
    size = len(design)
    response, trials = _response(y, distr, size)
    offsets = _row_parameter(offset, 0, size, "Offset")
    weight = _row_parameter(weights, 1, size, "Weights")
    if np.isinf(response).any() or np.isinf(trials).any() or np.any(weight < 0):
        raise ValueError("Response and trial counts must be finite or missing and weights nonnegative")
    keep = ((weight > 0) & ~np.isnan(design).any(axis=1) & ~np.isnan(response)
            & ~np.isnan(trials) & ~np.isnan(offsets))
    design, response, trials, offsets, weight = (value[keep] for value in (design, response, trials, offsets, weight))
    if len(design) < design.shape[1]:
        raise ValueError("Too few complete observations for the model")
    if distr == "binomial" and np.any((trials <= 0) | (response < 0) | (response > trials)):
        raise ValueError("Binomial successes must lie between zero and the positive trial count")
    if distr == "poisson" and np.any(response < 0):
        raise ValueError("Poisson responses must be nonnegative")
    beta = _fit_glm(design, response, trials, offsets, weight, distr, limit, float(tolerance))
    fitted, variance, losses = _glm_state(design @ beta + offsets, response, trials, distr)
    losses = np.maximum(losses, 0)
    deviance = float(weight @ losses)
    if nargout != 3:
        return _outputs(nargout, beta[:, None], deviance)

    dfe = len(design) - design.shape[1]
    raw = response - fitted
    with np.errstate(divide="ignore", invalid="ignore"):
        pearson = raw / np.sqrt(variance)
        dispersion = np.sqrt(weight @ (pearson**2) / dfe) if dfe > 0 else np.nan
        sigma = dispersion if distr == "normal" else 1.0
        _, r = np.linalg.qr(design * np.sqrt(weight * variance)[:, None])
        inv_r = np.linalg.solve(r, np.eye(len(r)))
        covb = sigma**2 * (inv_r @ inv_r.T)
        se = np.sqrt(np.diag(covb))
        statistic = beta / se
        p = 2 * (stdtr(dfe, -abs(statistic)) if distr == "normal" else ndtr(-abs(statistic)))
        correlation = (inv_r @ inv_r.T)
        stats = {"beta": beta[:, None], "dfe": dfe, "sfit": dispersion,
                 "s": sigma, "estdisp": distr == "normal", "covb": covb,
                 "se": se[:, None], "coeffcorr": corrcov(correlation),
                 "t": statistic[:, None], "p": p[:, None]}
    for key, values in (("resid", raw), ("residp", pearson), ("residd", np.sign(raw) * np.sqrt(losses))):
        stats[key] = np.full((size, 1), np.nan)
        stats[key][keep, 0] = values
    return beta[:, None], deviance, stats


def glmval(b, xnew, link, stats=None, *, constant="on", offset=None,
           binomial_size=1, confidence=0.95, nargout=1):
    """Evaluate a fitted GLM and optional pointwise confidence half-widths.

    Supports identity, log, logit, probit, comploglog, and reciprocal links.
    Use a glmfit diagnostics structure for lower and upper differences.

    Example: glmval([1, 2], [5, 6], 'identity')
    """
    from scipy.special import expit, ndtr, ndtri, stdtrit

    inverse = {"identity": lambda t: t, "log": np.exp, "logit": expit, "probit": ndtr,
               "comploglog": lambda t: -np.expm1(-np.exp(t)), "reciprocal": lambda t: 1 / t}
    if not isinstance(link, str) or link not in inverse:
        raise ValueError("Unsupported GLM link")
    nargout = _integer(nargout, 1, "nargout")
    if nargout > 3:
        raise ValueError("nargout must be between 1 and 3")
    design = _design(xnew, constant)
    coefficients = _sample_vector(b, "Coefficients")
    if coefficients.size != design.shape[1] or not np.isfinite(coefficients).all():
        raise ValueError("Supply finite coefficients matching the design")
    offsets = _row_parameter(offset, 0, len(design), "Offset")
    trials = _row_parameter(binomial_size, 1, len(design), "Binomial size")
    if not np.all(np.isfinite(trials) & (trials >= 0)):
        raise ValueError("Binomial size must be finite and nonnegative")
    alpha = 1 - _hypothesis_options(confidence, "both")
    eta = design @ coefficients + offsets
    evaluate = inverse[link]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prediction = trials * evaluate(eta)
        if nargout == 1:
            return prediction[:, None]
        if not isinstance(stats, dict) or "covb" not in stats:
            raise ValueError("Supply GLM fit diagnostics to compute confidence bounds")
        covb = _numeric_array(stats["covb"], "Covb")
        if covb.shape != (len(coefficients),) * 2:
            raise ValueError("Covb must match the coefficient dimensions")
        critical = (-stdtrit(stats["dfe"], alpha / 2) if stats.get("estdisp", False)
                    else -ndtri(alpha / 2))
        variance = np.einsum("ij,jk,ik->i", design, covb, design)
        margin = critical * np.sqrt(np.maximum(variance, 0))
        low_eta, high_eta = eta - margin, eta + margin
        low, high = trials * evaluate(low_eta), trials * evaluate(high_eta)
        if link == "reciprocal":
            crosses_zero = (low_eta <= 0) & (high_eta >= 0)
            low, high = np.where(crosses_zero, np.nan, high), np.where(crosses_zero, np.nan, low)
        lower, upper = prediction - low, high - prediction
    return _outputs(nargout, prediction[:, None], lower[:, None], upper[:, None])
