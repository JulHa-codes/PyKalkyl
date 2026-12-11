"""Mean-variance and scenario-based portfolio construction and risk decomposition (M34).

Portfolios are fully invested (weights sum to one) with scalar or per-asset LowerBound/UpperBound.
"""

import numpy as np
from scipy.optimize import linprog, minimize

from .finance_util_m34 import matrix, real, scalar, vector


def _moments(AssetMean, AssetCovar):
    mu = vector(AssetMean, "AssetMean")
    cov = matrix(AssetCovar, "AssetCovar")
    n = mu.size
    if cov.shape != (n, n) or not np.allclose(cov, cov.T, atol=1e-10 * max(1.0, np.abs(cov).max())):
        raise ValueError("AssetCovar must be a symmetric matrix matching AssetMean")
    if np.linalg.eigvalsh((cov + cov.T) / 2).min() < -1e-10 * max(1.0, np.abs(cov).max()):
        raise ValueError("AssetCovar must be positive semidefinite")
    return mu, (cov + cov.T) / 2


def _bounds(n, lower, upper):
    lo = np.broadcast_to(real(lower, "LowerBound").ravel(), (n,)).copy() if np.size(lower) in (1, n) else None
    hi = np.broadcast_to(real(upper, "UpperBound").ravel(), (n,)).copy() if np.size(upper) in (1, n) else None
    if lo is None or hi is None:
        raise ValueError("LowerBound and UpperBound must be scalars or have one value per asset")
    if np.any(lo > hi) or lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12:
        raise ValueError("The bounds leave no fully invested portfolio")
    return lo, hi


def _solve_qp(cov, lo, hi, target=None, mean=None, start=None):
    n = cov.shape[0]
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]
    if target is not None:
        constraints.append({"type": "eq", "fun": lambda w: mean @ w - target, "jac": lambda w: mean})
    x0 = np.clip(np.full(n, 1 / n) if start is None else start, lo, hi)
    res = minimize(lambda w: 0.5 * w @ cov @ w, x0, jac=lambda w: cov @ w, bounds=list(zip(lo, hi)),
                   constraints=constraints, method="SLSQP", options={"ftol": 1e-15, "maxiter": 500})
    if not res.success and abs(res.x.sum() - 1) > 1e-6:
        raise ValueError("No feasible portfolio found for the requested target")
    return res.x


def _max_return(mean, lo, hi):
    n = mean.size
    res = linprog(-mean, A_eq=np.ones((1, n)), b_eq=[1], bounds=list(zip(lo, hi)), method="highs")
    if not res.success:
        raise ValueError("No fully invested portfolio satisfies the bounds")
    return res.x


def estimateFrontierLimits(AssetMean, AssetCovar, *, LowerBound=0, UpperBound=1):
    """Weights of the two ends of the efficient frontier as an assets-by-2 matrix: [minimum risk, maximum return].

    Example: estimateFrontierLimits([0.08, 0.10, 0.12], [[0.04, 0.01, 0.0], [0.01, 0.06, 0.02], [0.0, 0.02, 0.09]])
    """
    mu, cov = _moments(AssetMean, AssetCovar)
    lo, hi = _bounds(mu.size, LowerBound, UpperBound)
    return np.column_stack([_solve_qp(cov, lo, hi), _max_return(mu, lo, hi)])


def estimateFrontierByReturn(AssetMean, AssetCovar, TargetReturn, *, LowerBound=0, UpperBound=1):
    """Minimum-variance weights for each target return (assets-by-targets matrix).

    A target outside the attainable return range raises an error.

    Example: estimateFrontierByReturn([0.08, 0.10, 0.12], [[0.04, 0.01, 0.0], [0.01, 0.06, 0.02], [0.0, 0.02, 0.09]], [0.09, 0.11])
    """
    mu, cov = _moments(AssetMean, AssetCovar)
    lo, hi = _bounds(mu.size, LowerBound, UpperBound)
    targets = vector(TargetReturn, "TargetReturn")
    top = mu @ _max_return(mu, lo, hi)
    bottom = mu @ _max_return(-mu, lo, hi)
    if np.any(targets < bottom - 1e-12) or np.any(targets > top + 1e-12):
        raise ValueError("TargetReturn lies outside the attainable range")
    return np.column_stack([_solve_qp(cov, lo, hi, float(t), mu) for t in targets])


def portopt(ExpReturn, ExpCovariance, NumPorts=10, PortReturn=None, *, LowerBound=0, UpperBound=1):
    """Efficient frontier by mean-variance optimization; returns (PortRisk, PortReturn, PortWts).

    NumPorts equally spaced returns between the minimum-risk portfolio and the maximum-return portfolio are used,
    or the explicit PortReturn targets. Risk is the standard deviation; PortWts has one portfolio per row.

    Example: portopt([0.08, 0.10, 0.12], [[0.04, 0.01, 0.0], [0.01, 0.06, 0.02], [0.0, 0.02, 0.09]], 5)
    """
    mu, cov = _moments(ExpReturn, ExpCovariance)
    lo, hi = _bounds(mu.size, LowerBound, UpperBound)
    if PortReturn is None:
        count = int(scalar(NumPorts, "NumPorts"))
        if count < 1:
            raise ValueError("NumPorts must be at least 1")
        first = mu @ _solve_qp(cov, lo, hi)
        last = mu @ _max_return(mu, lo, hi)
        targets = np.linspace(first, last, count) if count > 1 else np.array([first])
    else:
        targets = vector(PortReturn, "PortReturn")
    weights = estimateFrontierByReturn(mu, cov, targets, LowerBound=LowerBound, UpperBound=UpperBound).T
    return np.sqrt(np.einsum("ij,jk,ik->i", weights, cov, weights)), weights @ mu, weights


def estimateMaxSharpeRatio(AssetMean, AssetCovar, RiskFreeRate=0, *, LowerBound=0, UpperBound=1):
    """Weights of the maximum Sharpe ratio portfolio (convex reformulation), fully invested within the bounds.

    The ratio is (portfolio mean - RiskFreeRate) / standard deviation; at least one asset must beat the risk-free rate.

    Example: estimateMaxSharpeRatio([0.08, 0.10, 0.12], [[0.04, 0.01, 0.0], [0.01, 0.06, 0.02], [0.0, 0.02, 0.09]], 0.03)
    """
    mu, cov = _moments(AssetMean, AssetCovar)
    rf = scalar(RiskFreeRate, "RiskFreeRate")
    lo, hi = _bounds(mu.size, LowerBound, UpperBound)
    excess = mu - rf
    if np.all(excess @ _max_return(excess, lo, hi) <= 0):
        raise ValueError("No attainable portfolio beats the risk-free rate")
    n = mu.size
    # variables (y, kappa): minimise y'Cy with excess'y = 1, sum(y) = kappa, kappa*lo <= y <= kappa*hi
    big = np.zeros((n + 1, n + 1))
    big[:n, :n] = cov
    cons = [{"type": "eq", "fun": lambda x: excess @ x[:n] - 1}, {"type": "eq", "fun": lambda x: x[:n].sum() - x[n]},
            {"type": "ineq", "fun": lambda x: x[:n] - x[n] * lo}, {"type": "ineq", "fun": lambda x: x[n] * hi - x[:n]}]
    w0 = _max_return(excess, lo, hi)
    scale = 1 / max(excess @ w0, 1e-12)
    x0 = np.concatenate((w0 * scale, [scale]))
    res = minimize(lambda x: 0.5 * x @ big @ x, x0, jac=lambda x: big @ x, constraints=cons, method="SLSQP",
                   bounds=[(None, None)] * n + [(0, None)], options={"ftol": 1e-15, "maxiter": 500})
    if res.x[n] <= 0:
        raise ValueError("The optimization did not converge")
    return res.x[:n] / res.x[n]


def portfolioRiskContribution(Weights, AssetCovar):
    """Risk decomposition of a portfolio: returns (Contribution, PercentContribution).

    Contribution_i = w_i (C w)_i / sqrt(w' C w); contributions add up to the portfolio standard deviation.

    Example: portfolioRiskContribution([0.5, 0.3, 0.2], [[0.04, 0.01, 0.0], [0.01, 0.06, 0.02], [0.0, 0.02, 0.09]])
    """
    w = vector(Weights, "Weights")
    cov = matrix(AssetCovar, "AssetCovar")
    if cov.shape != (w.size, w.size):
        raise ValueError("AssetCovar must be square with one row per weight")
    var = float(w @ cov @ w)
    if var <= 0:
        raise ValueError("The portfolio variance must be positive")
    contribution = w * (cov @ w) / np.sqrt(var)
    return contribution, contribution / np.sqrt(var)


def riskBudgetingPortfolio(AssetCovar, Budget=None):
    """Long-only portfolio whose asset risk contributions are proportional to a budget (default: equal).

    Minimises 0.5 y'Cy - sum(b_i ln y_i) over y > 0 and normalises; the first-order condition makes
    y_i (Cy)_i proportional to b_i.

    Example: riskBudgetingPortfolio([[0.04, 0.01, 0.0], [0.01, 0.06, 0.02], [0.0, 0.02, 0.09]], [0.5, 0.3, 0.2])
    """
    cov = matrix(AssetCovar, "AssetCovar")
    n = cov.shape[0]
    if cov.shape != (n, n):
        raise ValueError("AssetCovar must be square")
    budget = np.full(n, 1 / n) if Budget is None else vector(Budget, "Budget")
    if budget.size != n or np.any(budget <= 0):
        raise ValueError("Budget must be positive with one entry per asset")
    budget = budget / budget.sum()
    scale = float(np.sqrt(np.mean(np.diag(cov))))
    y0 = budget / scale

    def objective(y):
        return 0.5 * y @ cov @ y - budget @ np.log(y), cov @ y - budget / y

    res = minimize(objective, y0, jac=True, method="L-BFGS-B", bounds=[(1e-12, None)] * n,
                   options={"ftol": 1e-16, "gtol": 1e-12, "maxiter": 2000})
    return res.x / res.x.sum()


def PortfolioCVaR(Scenarios, ProbabilityLevel=0.95, *, TargetReturn=None, LowerBound=0, UpperBound=1):
    """Minimum conditional value-at-risk portfolio from equally likely return scenarios (linear program).

    CVaR is the mean loss in the worst (1 - ProbabilityLevel) tail with fractional boundary weight
    (Rockafellar-Uryasev). With TargetReturn the mean scenario return must reach it. Returns a dict with Weights,
    CVaR, VaR and ExpectedReturn.

    Example: PortfolioCVaR([[0.02, 0.01], [-0.03, 0.00], [0.04, 0.02], [-0.06, 0.01], [0.01, -0.01], [0.03, 0.02], [-0.02, 0.00], [0.05, 0.03]], 0.75)
    """
    sc = matrix(Scenarios, "Scenarios", 2)
    n_obs, n = sc.shape
    level = scalar(ProbabilityLevel, "ProbabilityLevel")
    if not 0 < level < 1:
        raise ValueError("ProbabilityLevel must lie strictly between 0 and 1")
    lo, hi = _bounds(n, LowerBound, UpperBound)
    cost = np.concatenate((np.zeros(n), [1.0], np.full(n_obs, 1 / ((1 - level) * n_obs))))
    # u_i >= -r_i w - zeta  ->  -r_i w - zeta - u_i <= 0
    a_ub = np.hstack([-sc, -np.ones((n_obs, 1)), -np.eye(n_obs)])
    b_ub = np.zeros(n_obs)
    if TargetReturn is not None:
        a_ub = np.vstack([a_ub, np.concatenate((-sc.mean(axis=0), np.zeros(1 + n_obs)))])
        b_ub = np.concatenate((b_ub, [-scalar(TargetReturn, "TargetReturn")]))
    a_eq = np.concatenate((np.ones(n), np.zeros(1 + n_obs)))[None, :]
    bounds = list(zip(lo, hi)) + [(None, None)] + [(0, None)] * n_obs
    res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=[1], bounds=bounds, method="highs")
    if not res.success:
        raise ValueError("No portfolio satisfies the constraints")
    w = res.x[:n]
    return {"Weights": w, "CVaR": float(res.fun), "VaR": float(res.x[n]), "ExpectedReturn": float(sc.mean(axis=0) @ w)}


def covarianceShrinkage(Returns):
    """Ledoit-Wolf shrinkage of the sample covariance towards a scaled identity; returns (Covariance, Intensity).

    The intensity is the estimated optimal weight on the target mu*I (mu the mean variance), clipped to [0, 1];
    the sample covariance divides by the number of observations.

    Example: covarianceShrinkage([[0.01, 0.02, -0.01], [0.03, 0.01, 0.02], [-0.01, 0.0, 0.01], [0.02, 0.03, -0.02], [0.0, -0.01, 0.03], [0.015, 0.02, 0.0]])
    """
    x = matrix(Returns, "Returns", 3, 2)
    n, p = x.shape
    x = x - x.mean(axis=0)
    s = x.T @ x / n
    mu = np.trace(s) / p
    d2 = np.sum((s - mu * np.eye(p)) ** 2) / p
    b2 = min(np.sum([np.sum((np.outer(r, r) - s) ** 2) for r in x]) / (n * n * p), d2)
    shrink = 0.0 if d2 == 0 else b2 / d2
    return shrink * mu * np.eye(p) + (1 - shrink) * s, float(shrink)


def simulateNormalScenariosByMoments(Mean, Covariance, NumScenarios=1000, *, seed=0):
    """Draw multivariate normal return scenarios (rows) with the given mean vector and covariance matrix.

    The generator is numpy's default_rng(seed), so results are reproducible; the covariance must be positive
    semidefinite.

    Example: simulateNormalScenariosByMoments([0.01, 0.02], [[0.04, 0.01], [0.01, 0.09]], 5, seed=3)
    """
    mu, cov = _moments(Mean, Covariance)
    count = int(scalar(NumScenarios, "NumScenarios"))
    if count < 1:
        raise ValueError("NumScenarios must be at least 1")
    vals, vecs = np.linalg.eigh(cov)
    root = vecs * np.sqrt(np.clip(vals, 0, None))
    return mu + np.random.default_rng(seed).standard_normal((count, mu.size)) @ root.T


def numeric_portfolio_m34():
    return (estimateFrontierLimits, estimateFrontierByReturn, portopt, estimateMaxSharpeRatio,
            portfolioRiskContribution, riskBudgetingPortfolio, PortfolioCVaR, covarianceShrinkage,
            simulateNormalScenariosByMoments)
