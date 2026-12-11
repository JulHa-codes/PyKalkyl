"""Credit curves and CDS, loss measures and backtests, structural default models, rating transitions,
claims reserving and scorecard building blocks (M34)."""

import numpy as np
from scipy import stats
from scipy.linalg import expm
from scipy.optimize import brentq, fsolve
from scipy.special import ndtr

from .finance_rates_m34 import _disc
from .finance_util_m34 import choice, matrix, positive, real, scalar, shaped, vector


# ---- hazard rates and CDS ---------------------------------------------------------------------
def _hazard_curve(times, rates):
    t, lam = vector(times, "HazardTimes"), vector(rates, "HazardRates")
    if t.size != lam.size or np.any(t <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError("HazardTimes must be positive, increasing and match HazardRates in length")
    if np.any(lam < 0):
        raise ValueError("HazardRates must be nonnegative")
    return t, lam


def _survival(t_nodes, lam, t):
    """Survival probability for piecewise-constant hazards (flat beyond the last node)."""
    t = np.asarray(t, dtype=float)
    knots = np.concatenate(([0.0], t_nodes))
    cumulative = np.concatenate(([0.0], np.cumsum(lam * np.diff(knots))))
    idx = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, lam.size - 1)
    return np.exp(-(cumulative[idx] + lam[idx] * (t - knots[idx])))


def hazardrates(Times, SurvProbs):
    """Piecewise-constant hazard rates between successive times from survival probabilities.

    Times are positive and increasing; the first interval starts at time 0 with survival 1. Probabilities must be
    positive and nonincreasing.

    Example: hazardrates([1, 2, 3, 5], [0.98, 0.955, 0.925, 0.86])
    """
    t, q = vector(Times, "Times"), vector(SurvProbs, "SurvProbs")
    if t.size != q.size or np.any(t <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError("Times must be positive, increasing and match SurvProbs in length")
    if np.any(q <= 0) or np.any(q > 1) or np.any(np.diff(np.concatenate(([1.0], q))) > 1e-15):
        raise ValueError("SurvProbs must lie in (0, 1] and be nonincreasing")
    return -np.diff(np.log(np.concatenate(([1.0], q)))) / np.diff(np.concatenate(([0.0], t)))


def survprobs(HazardTimes, HazardRates, Times=None):
    """Survival probabilities from piecewise-constant hazard rates (at the node times or at given Times).

    Hazard i applies on (HazardTimes[i-1], HazardTimes[i]]; the last hazard is extended beyond the last node.

    Example: survprobs([1, 3, 5], [0.01, 0.02, 0.03], [0.5, 2, 4, 7])
    """
    t, lam = _hazard_curve(HazardTimes, HazardRates)
    query = t if Times is None else vector(Times, "Times")
    if np.any(query < 0):
        raise ValueError("Times must be nonnegative")
    return shaped(_survival(t, lam, query))


def _cds_legs(curve, maturity, ht, lam, period, recovery):
    n = maturity * period
    if maturity <= 0 or abs(n - round(n)) > 1e-8:
        raise ValueError("Maturity must be a positive multiple of 1/Period")
    dt = 1 / period
    pay = (np.arange(int(round(n))) + 1) * dt
    prev, mid = pay - dt, pay - dt / 2
    q_prev, q_pay = _survival(ht, lam, prev), _survival(ht, lam, pay)
    d_pay, d_mid = _disc(curve, pay), _disc(curve, mid)
    default = q_prev - q_pay
    rpv01 = float(np.sum(dt * d_pay * q_pay) + np.sum(0.5 * dt * d_mid * default))
    protection = float((1 - recovery) * np.sum(d_mid * default))
    return protection, rpv01


def _cds_args(Maturity, Period, Recovery):
    period = scalar(Period, "Period")
    if period <= 0 or period != int(period):
        raise ValueError("Period must be a positive integer")
    rec = scalar(Recovery, "Recovery")
    if not 0 <= rec < 1:
        raise ValueError("Recovery must lie in [0, 1)")
    return scalar(Maturity, "Maturity"), int(period), rec


def cdsrpv01(Curve, Maturity, HazardTimes, HazardRates, Period=4):
    """Risky present value of one unit of annual premium (RPV01) of a credit default swap.

    Premiums fall every 1/Period years while the name survives, with half an accrual paid on default in a period.
    Curve is a discount curve dict; the hazard curve is piecewise constant.

    Example: cdsrpv01(IRDataCurve("Zero", [1, 5], [0.03, 0.035]), 5, [1, 5], [0.01, 0.02], 4)
    """
    ht, lam = _hazard_curve(HazardTimes, HazardRates)
    mat, period, _ = _cds_args(Maturity, Period, 0.4)
    return _cds_legs(Curve, mat, ht, lam, period, 0.4)[1]


def cdsprice(Curve, Maturity, Spread, HazardTimes, HazardRates, Recovery=0.4, Period=4, Notional=1):
    """Value to the protection buyer of a CDS paying a running Spread (decimal per year) on Notional.

    Value = Notional * (protection leg - Spread * RPV01); the protection leg pays (1 - Recovery) at default,
    discounted at mid-period.

    Example: cdsprice(IRDataCurve("Zero", [1, 5], [0.03, 0.035]), 5, 0.01, [1, 5], [0.01, 0.02], 0.4, 4, 1000000)
    """
    ht, lam = _hazard_curve(HazardTimes, HazardRates)
    mat, period, rec = _cds_args(Maturity, Period, Recovery)
    protection, rpv01 = _cds_legs(Curve, mat, ht, lam, period, rec)
    return float(scalar(Notional, "Notional") * (protection - scalar(Spread, "Spread") * rpv01))


def cdsspread(Curve, Maturity, HazardTimes, HazardRates, Recovery=0.4, Period=4):
    """Par spread (decimal per year) of a CDS: protection leg divided by RPV01.

    Example: cdsspread(IRDataCurve("Zero", [1, 5], [0.03, 0.035]), 5, [1, 5], [0.01, 0.02], 0.4, 4)
    """
    ht, lam = _hazard_curve(HazardTimes, HazardRates)
    mat, period, rec = _cds_args(Maturity, Period, Recovery)
    protection, rpv01 = _cds_legs(Curve, mat, ht, lam, period, rec)
    return float(protection / rpv01)


def cdsbootstrap(Curve, Maturities, Spreads, Recovery=0.4, Period=4):
    """Bootstrap piecewise-constant hazard rates from par CDS spreads; returns (Maturities, HazardRates, SurvProbs).

    One hazard per maturity interval is solved so each quoted CDS prices at par under the cdsprice conventions.

    Example: cdsbootstrap(IRDataCurve("Zero", [1, 5], [0.03, 0.035]), [1, 3, 5], [0.008, 0.011, 0.013], 0.4, 4)
    """
    mats, spreads = vector(Maturities, "Maturities"), vector(Spreads, "Spreads")
    if mats.size != spreads.size or np.any(mats <= 0) or np.any(np.diff(mats) <= 0) or np.any(spreads < 0):
        raise ValueError("Maturities must be positive, increasing and match nonnegative Spreads")
    period, rec = _cds_args(1, Period, Recovery)[1:]
    lam = []
    for i, (m, s) in enumerate(zip(mats, spreads)):
        def gap(h, i=i, m=m, s=s):
            protection, rpv01 = _cds_legs(Curve, m, mats[:i + 1], np.array(lam + [h]), period, rec)
            return protection - s * rpv01

        try:
            lam.append(brentq(gap, 0.0, 20.0, xtol=1e-14, rtol=1e-13))
        except ValueError:
            raise ValueError("A spread cannot be matched by a hazard rate in the search range") from None
    lam = np.array(lam)
    return mats, lam, _survival(mats, lam, mats)


# ---- loss measures and backtests ---------------------------------------------------------------------
def _level(value, name="Level"):
    level = scalar(value, name)
    if not 0 < level < 1:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return level


def _returns(Returns):
    r = vector(Returns, "Returns", 2)
    return r


def valueAtRisk(Returns, Level=0.95, *, Method="historical", PortfolioValue=1):
    """Value-at-risk (a positive loss) of a return sample at the given confidence Level.

    Method 'historical' uses the interpolated empirical quantile, 'normal' the fitted normal, 't' a maximum-likelihood
    Student-t. The result is scaled by PortfolioValue.

    Example: valueAtRisk([0.01, -0.02, 0.005, -0.035, 0.012, -0.001, 0.02, -0.015, 0.003, -0.008], 0.9, Method="normal")
    """
    r, lev = _returns(Returns), _level(Level)
    method = choice(Method, ("historical", "normal", "t"), "Method")
    if method == "historical":
        var = -np.quantile(r, 1 - lev)
    elif method == "normal":
        var = -(r.mean() + r.std(ddof=1) * stats.norm.ppf(1 - lev))
    else:
        df, loc, scale = stats.t.fit(r)
        var = -(loc + scale * stats.t.ppf(1 - lev, df))
    return float(var * scalar(PortfolioValue, "PortfolioValue"))


def expectedShortfall(Returns, Level=0.95, *, Method="historical", PortfolioValue=1):
    """Expected shortfall (mean loss beyond the value-at-risk, a positive number) of a return sample.

    Historical uses the average of the worst (1-Level) share of observations with a fractional weight on the
    boundary observation; 'normal' and 't' use closed forms for the fitted distribution (t needs df > 1).

    Example: expectedShortfall([0.01, -0.02, 0.005, -0.035, 0.012, -0.001, 0.02, -0.015, 0.003, -0.008], 0.9)
    """
    r, lev = _returns(Returns), _level(Level)
    method = choice(Method, ("historical", "normal", "t"), "Method")
    alpha = 1 - lev
    if method == "historical":
        ordered, k = np.sort(r), alpha * r.size
        full = int(np.floor(k + 1e-12))
        tail = ordered[:full].sum() + ((k - full) * ordered[full] if full < r.size else 0.0)
        es = -tail / k
    elif method == "normal":
        z = stats.norm.ppf(alpha)
        es = -r.mean() + r.std(ddof=1) * stats.norm.pdf(z) / alpha
    else:
        df, loc, scale = stats.t.fit(r)
        if df <= 1:
            raise ValueError("The fitted t distribution has no finite expectation")
        q = stats.t.ppf(alpha, df)
        es = -loc + scale * stats.t.pdf(q, df) * (df + q * q) / ((df - 1) * alpha)
    return float(es * scalar(PortfolioValue, "PortfolioValue"))


def _paired(Returns, Bound, name):
    r = vector(Returns, "Returns", 2)
    b = real(Bound, name).ravel()
    if b.size == 1:
        b = np.full(r.size, b[0])
    if b.size != r.size:
        raise ValueError(f"{name} must be a scalar or match Returns in length")
    return r, b


def varbacktest(Returns, VaR, VaRLevel=0.95):
    """Coverage backtests of value-at-risk forecasts (VaR given as positive losses).

    An exception is a return below -VaR. Returns a dict with Observations, Failures, Expected, FailureRatio, the
    Kupiec proportion-of-failures statistic and p-value, the Christoffersen independence and conditional-coverage
    statistics with p-values, and the Basel traffic-light Zone from the binomial distribution.

    Example: varbacktest([0.01, -0.03, 0.005, -0.05, 0.012, -0.001, 0.02, -0.015, 0.003, -0.008, 0.01, -0.04], 0.03, 0.9)
    """
    r, var = _paired(Returns, VaR, "VaR")
    level = _level(VaRLevel, "VaRLevel")
    hit = (r < -var).astype(int)
    n, x, p = hit.size, int(hit.sum()), 1 - level

    def loglik(prob, count, total):
        out = 0.0
        if count:
            out += count * np.log(prob)
        if total - count:
            out += (total - count) * np.log(1 - prob)
        return out

    phat = x / n
    lr_pof = float(-2 * (loglik(p, x, n) - loglik(phat, x, n)))
    pairs = list(zip(hit[:-1], hit[1:]))
    n00, n01, n10, n11 = (sum(1 for a, b in pairs if (a, b) == c) for c in ((0, 0), (0, 1), (1, 0), (1, 1)))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / max(len(pairs), 1)

    def cell(prob, ones, total):
        return loglik(prob, ones, total) if total else 0.0

    lr_ind = float(-2 * (cell(pi, n01 + n11, len(pairs)) - cell(pi01, n01, n00 + n01) - cell(pi11, n11, n10 + n11)))
    lr_ind = max(lr_ind, 0.0)
    cumulative = stats.binom.cdf(x, n, p)
    zone = "green" if cumulative < 0.95 else ("yellow" if cumulative < 0.9999 else "red")
    return {"Observations": n, "Failures": x, "Expected": n * p, "FailureRatio": phat,
            "KupiecStatistic": lr_pof, "KupiecPValue": float(stats.chi2.sf(lr_pof, 1)),
            "IndependenceStatistic": lr_ind, "IndependencePValue": float(stats.chi2.sf(lr_ind, 1)),
            "ConditionalCoverageStatistic": lr_pof + lr_ind,
            "ConditionalCoveragePValue": float(stats.chi2.sf(lr_pof + lr_ind, 2)), "Zone": zone}


def esbacktest(Returns, VaR, ES, VaRLevel=0.975):
    """Expected-shortfall backtest statistics Z1 and Z2 (VaR and ES given as positive losses).

    Z1 averages return/ES over VaR exceptions; Z2 sums return/ES over exceptions scaled by Observations*(1-VaRLevel);
    both are shifted by 1 so that an adequate model gives values near zero and negative values signal understated
    risk. Z1 is NaN without exceptions.

    Example: esbacktest([0.01, -0.06, 0.005, -0.07, 0.012, -0.001, 0.02, -0.015, 0.003, -0.008], 0.04, 0.055, 0.8)
    """
    r, var = _paired(Returns, VaR, "VaR")
    _, es = _paired(Returns, ES, "ES")
    if np.any(es <= 0):
        raise ValueError("ES must be positive")
    level = _level(VaRLevel, "VaRLevel")
    hit = r < -var
    n = r.size
    z1 = float(np.mean(r[hit] / es[hit]) + 1) if hit.any() else float("nan")
    z2 = float(np.sum(r[hit] / es[hit]) / (n * (1 - level)) + 1)
    return {"Observations": n, "Failures": int(hit.sum()), "Z1": z1, "Z2": z2}


# ---- structural / factor default models --------------------------------------------------------------
def asrf(PD, LGD, Correlation, ConfidenceLevel=0.999, *, EAD=1):
    """Asymptotic single-factor (Vasicek) capital per exposure: returns (UnexpectedLoss, ConditionalPD).

    ConditionalPD = N((N^-1(PD) + sqrt(rho) N^-1(q)) / sqrt(1 - rho)) at confidence q; UnexpectedLoss =
    EAD * LGD * (ConditionalPD - PD). Inputs broadcast.

    Example: asrf([0.01, 0.02], 0.45, 0.15, 0.999, EAD=1000)
    """
    pd_, lgd, rho, ead = np.broadcast_arrays(real(PD, "PD"), real(LGD, "LGD"), real(Correlation, "Correlation"),
                                             real(EAD, "EAD"))
    q = _level(ConfidenceLevel, "ConfidenceLevel")
    if np.any((pd_ <= 0) | (pd_ >= 1)) or np.any((lgd < 0) | (lgd > 1)) or np.any((rho < 0) | (rho >= 1)):
        raise ValueError("PD must lie in (0, 1), LGD in [0, 1] and Correlation in [0, 1)")
    cond = ndtr((stats.norm.ppf(pd_) + np.sqrt(rho) * stats.norm.ppf(q)) / np.sqrt(1 - rho))
    return shaped(ead * lgd * (cond - pd_)), shaped(cond)


def mertonmodel(Equity, EquityVol, Liability, Rate, Time=1):
    """Invert the Merton structural model: returns (AssetValue, AssetVol, DistanceToDefault, DefaultProbability).

    Equity is a call on the assets struck at the Liability (face debt due at Time); the two equations for equity value
    and equity volatility are solved for asset value and volatility. DistanceToDefault is d2 and the probability
    N(-d2) is risk-neutral.

    Example: mertonmodel(30, 0.5, 70, 0.03, 1)
    """
    e, ev, debt, r, t = (scalar(x, n) for x, n in ((Equity, "Equity"), (EquityVol, "EquityVol"),
                                                   (Liability, "Liability"), (Rate, "Rate"), (Time, "Time")))
    if min(e, ev, debt, t) <= 0:
        raise ValueError("Equity, EquityVol, Liability and Time must be positive")

    def parts(v, s):
        d1 = (np.log(v / debt) + (r + 0.5 * s * s) * t) / (s * np.sqrt(t))
        return d1, d1 - s * np.sqrt(t)

    def equations(x):
        v, s = np.exp(x)
        d1, d2 = parts(v, s)
        return [(v * ndtr(d1) - debt * np.exp(-r * t) * ndtr(d2)) / e - 1, ndtr(d1) * s * v / (ev * e) - 1]

    start = np.log([e + debt * np.exp(-r * t), ev * e / (e + debt)])
    sol, _, ok, _ = fsolve(equations, start, full_output=True, xtol=1e-13)
    if ok != 1 or max(abs(np.array(equations(sol)))) > 1e-8:
        raise ValueError("The Merton equations could not be solved for these inputs")
    v, s = np.exp(sol)
    d2 = parts(v, s)[1]
    return float(v), float(s), float(d2), float(ndtr(-d2))


def creditDefaultCopula(EAD, PD, LGD, Weights, NumScenarios=10000, *, seed=0, Level=0.99):
    """One-factor Gaussian copula simulation of portfolio credit losses.

    Obligor i defaults when w_i*Z + sqrt(1 - w_i^2)*e_i < N^-1(PD_i) with Z a common factor; Weights are the factor
    loadings (scalar or per obligor, in [0, 1)). Returns a dict with ExpectedLoss, LossStd, VaR and ES at Level
    (VaR/ES of the loss distribution), and MeanDefaults, from NumScenarios draws.

    Example: creditDefaultCopula([100, 200, 150], [0.02, 0.05, 0.03], 0.45, 0.4, 20000, seed=1, Level=0.95)
    """
    ead, pd_, lgd, w = np.broadcast_arrays(vector(EAD, "EAD"), vector(PD, "PD"), real(LGD, "LGD").ravel(),
                                           real(Weights, "Weights").ravel())
    n = int(scalar(NumScenarios, "NumScenarios"))
    level = _level(Level)
    if n < 10 or np.any(ead < 0) or np.any((pd_ <= 0) | (pd_ >= 1)) or np.any((lgd < 0) | (lgd > 1)) \
            or np.any((w < 0) | (w >= 1)):
        raise ValueError("Use NumScenarios >= 10, EAD >= 0, PD in (0, 1), LGD in [0, 1], Weights in [0, 1)")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 1))
    eps = rng.standard_normal((n, ead.size))
    defaults = (w * z + np.sqrt(1 - w * w) * eps) < stats.norm.ppf(pd_)
    loss = defaults @ (ead * lgd)
    cutoff = np.quantile(loss, level)
    tail = loss[loss >= cutoff]
    return {"ExpectedLoss": float(loss.mean()), "LossStd": float(loss.std(ddof=1)), "VaR": float(cutoff),
            "ES": float(tail.mean()), "MeanDefaults": float(defaults.sum(axis=1).mean())}


# ---- rating transitions ----------------------------------------------------------------------------------
def transprobbytotals(Totals, *, Absorbing=False):
    """Transition probabilities from a matrix of observed transition counts (rows: from, columns: to).

    Each row is divided by its total; rows without observations stay zero unless Absorbing is true, in which case
    the last state is made absorbing (a row of zeros with a one in the last column).

    Example: transprobbytotals([[90, 8, 2], [5, 85, 10], [0, 0, 0]], Absorbing=True)
    """
    counts = matrix(Totals, "Totals")
    if counts.shape[0] != counts.shape[1] or np.any(counts < 0):
        raise ValueError("Totals must be a square matrix of nonnegative counts")
    sums = counts.sum(axis=1, keepdims=True)
    out = np.divide(counts, sums, out=np.zeros_like(counts), where=sums > 0)
    if Absorbing and sums[-1, 0] == 0:
        out[-1] = 0.0
        out[-1, -1] = 1.0
    return out


def _check_stochastic(p):
    if p.shape[0] != p.shape[1] or np.any(p < -1e-12) or np.any(np.abs(p.sum(axis=1) - 1) > 1e-8):
        raise ValueError("TransMat must be a square row-stochastic matrix")


def transprobtothresholds(TransMat):
    """Gaussian-copula (asset-return) thresholds from a transition matrix with states ordered best to worst.

    Entry (i, j-1) is N^-1 of the probability of ending in state j or worse starting from state i, for j = 2..n;
    cumulative probabilities are clipped to [1e-16, 1 - 1e-16] before inversion.

    Example: transprobtothresholds([[0.9, 0.08, 0.02], [0.05, 0.85, 0.10], [0.0, 0.0, 1.0]])
    """
    p = matrix(TransMat, "TransMat")
    _check_stochastic(p)
    worse = np.cumsum(p[:, ::-1], axis=1)[:, ::-1][:, 1:]
    return stats.norm.ppf(np.clip(worse, 1e-16, 1 - 1e-16))


def transprobfromthresholds(Thresholds):
    """Transition matrix from thresholds as returned by transprobtothresholds (n rows, n-1 columns).

    Example: transprobfromthresholds([[-1.2816, -2.0537], [1.6449, -1.2816], [8.2, 8.2]])
    """
    t = matrix(Thresholds, "Thresholds")
    if t.shape[1] != t.shape[0] - 1:
        raise ValueError("Thresholds must have one column fewer than rows")
    worse = ndtr(t)
    if np.any(np.diff(worse, axis=1) > 1e-12):
        raise ValueError("Thresholds must be nonincreasing along each row")
    cum = np.hstack([np.ones((t.shape[0], 1)), worse, np.zeros((t.shape[0], 1))])
    return cum[:, :-1] - cum[:, 1:]


def transprob(Ids, Dates, Ratings, *, Algorithm="cohort", Labels=None, Horizon=1, EndDate=None):
    """Estimate a rating transition matrix from a rating history; returns (TransMat, Labels).

    Ids, Dates (year numbers) and Ratings (integers or strings) describe rating observations. 'cohort' compares the
    rating of each obligor at yearly-spaced snapshots (every Horizon years from the earliest date, ratings carried
    forward, the last label treated as absorbing); 'duration' estimates a continuous-time generator from transition
    counts divided by time at risk until EndDate (default: latest date) and returns expm(generator*Horizon).

    Example: transprob([1, 1, 1, 2, 2, 3, 3], [2000, 2001, 2003, 2000, 2002, 2000, 2001], ["A", "B", "D", "A", "A", "B", "B"], Algorithm="duration")
    """
    ids = np.asarray(Ids).ravel()
    dates = real(Dates, "Dates").ravel()
    ratings = np.asarray(Ratings, dtype=object).ravel()
    if not (ids.size == dates.size == ratings.size) or ids.size < 2:
        raise ValueError("Ids, Dates and Ratings must be equally long with at least two rows")
    algo = choice(Algorithm, ("cohort", "duration"), "Algorithm")
    horizon = scalar(Horizon, "Horizon")
    if horizon <= 0:
        raise ValueError("Horizon must be positive")
    labels = list(Labels) if Labels is not None else sorted(set(ratings.tolist()))
    index = {lab: i for i, lab in enumerate(labels)}
    if any(r not in index for r in ratings.tolist()) or len(index) < 2:
        raise ValueError("Every rating must appear in Labels and at least two states are needed")
    n = len(labels)
    end = float(dates.max()) if EndDate is None else scalar(EndDate, "EndDate")
    histories = {}
    for oid, d, r in zip(ids.tolist(), dates, ratings.tolist()):
        histories.setdefault(oid, []).append((d, index[r]))
    for h in histories.values():
        h.sort()
    if algo == "duration":
        counts, exposure = np.zeros((n, n)), np.zeros(n)
        for h in histories.values():
            for (d0, s0), (d1, s1) in zip(h, h[1:]):
                exposure[s0] += d1 - d0
                if s1 != s0:
                    counts[s0, s1] += 1
            last_d, last_s = h[-1]
            if last_s != n - 1 and end > last_d:
                exposure[last_s] += end - last_d
        generator = np.divide(counts, exposure[:, None], out=np.zeros((n, n)), where=exposure[:, None] > 0)
        np.fill_diagonal(generator, -generator.sum(axis=1))
        return np.clip(expm(generator * horizon), 0, 1), labels
    counts = np.zeros((n, n))
    start = float(dates.min())
    snaps = np.arange(start, end + 1e-9, horizon)

    def state_at(h, when):
        state = None
        for d, s in h:
            if d <= when + 1e-12:
                state = s
            else:
                break
        if state is not None and h and any(s == n - 1 for d, s in h if d <= when + 1e-12):
            return n - 1
        return state

    for h in histories.values():
        for a, b in zip(snaps[:-1], snaps[1:]):
            s0, s1 = state_at(h, a), state_at(h, b)
            if s0 is not None and s1 is not None:
                counts[s0, s1] += 1
    sums = counts.sum(axis=1, keepdims=True)
    probs = np.divide(counts, sums, out=np.zeros_like(counts), where=sums > 0)
    if sums[-1, 0] == 0:
        probs[-1, -1] = 1.0
    return probs, labels


# ---- claims reserving ----------------------------------------------------------------------------------------
def _triangle(Triangle):
    if isinstance(Triangle, np.ndarray):
        tri = real_nan_matrix(Triangle)
    else:
        rows = [list(r) for r in Triangle]
        n = max(len(r) for r in rows)
        tri = np.full((len(rows), n), np.nan)
        for i, r in enumerate(rows):
            tri[i, :len(r)] = [np.nan if v is None else float(v) for v in r]
    n = tri.shape[0]
    if tri.shape[1] != n or n < 2:
        raise ValueError("Triangle must have as many development periods as origin periods (at least 2)")
    for i in range(n):
        known = ~np.isnan(tri[i])
        if known.sum() != n - i or not known[:n - i].all():
            raise ValueError("Row i of Triangle must hold exactly n - i cumulative values (the rest unknown)")
    if np.any(tri[~np.isnan(tri)] < 0):
        raise ValueError("Cumulative claims must be nonnegative")
    return tri


def real_nan_matrix(array):
    arr = np.asarray(array, dtype=float)
    if arr.ndim != 2 or np.any(np.isinf(arr)):
        raise ValueError("Triangle must be a two-dimensional array")
    return arr


def linkRatios(Triangle):
    """Age-to-age development ratios C[i, j+1] / C[i, j] of a cumulative claims triangle.

    Triangle rows are origin periods, each listing its observed cumulative values (a ragged list is accepted, or a
    square array with NaN below the diagonal). Returns a list with one list of ratios per origin period.

    Example: linkRatios([[100, 150, 170], [110, 168], [120]])
    """
    tri = _triangle(Triangle)
    n = tri.shape[0]
    return [[float(tri[i, j + 1] / tri[i, j]) for j in range(n - i - 1)] for i in range(n)]


def _factors(tri, average, tail):
    n = tri.shape[0]
    out = []
    for j in range(n - 1):
        rows = range(n - j - 1)
        num = np.array([tri[i, j + 1] for i in rows])
        den = np.array([tri[i, j] for i in rows])
        if average == "volume":
            out.append(num.sum() / den.sum())
        elif average == "simple":
            out.append(np.mean(num / den))
        else:
            out.append(np.exp(np.mean(np.log(num / den))))
    return np.array(out + [tail])


def _reserve(Triangle, Average, Tail):
    tri = _triangle(Triangle)
    average = choice(Average, ("volume", "simple", "geometric"), "Average")
    tail = scalar(Tail, "Tail")
    if tail < 1:
        raise ValueError("Tail must be at least 1")
    factors = _factors(tri, average, tail)
    n = tri.shape[0]
    cdf = np.cumprod(factors[::-1])[::-1]
    latest = np.array([tri[i, n - i - 1] for i in range(n)])
    return tri, factors, cdf, latest


def chainLadder(Triangle, *, Average="volume", Tail=1):
    """Chain-ladder reserving of a cumulative claims triangle.

    Development factors use the 'volume' (weighted), 'simple' or 'geometric' average of link ratios; Tail extends the
    last development. Returns a dict with Factors, CumulativeFactors, Latest, Ultimate, Reserves (ultimate minus
    latest per origin period) and TotalReserve.

    Example: chainLadder([[100, 150, 170], [110, 168], [120]])
    """
    _, factors, cdf, latest = _reserve(Triangle, Average, Tail)
    n = latest.size
    ultimate = latest * cdf[n - 1 - np.arange(n)]
    return {"Factors": factors, "CumulativeFactors": cdf, "Latest": latest, "Ultimate": ultimate,
            "Reserves": ultimate - latest, "TotalReserve": float((ultimate - latest).sum())}


def bornhuetterFerguson(Triangle, ExpectedUltimate, *, Average="volume", Tail=1):
    """Bornhuetter-Ferguson reserving: latest + (1 - 1/CDF) * a-priori expected ultimate claims.

    ExpectedUltimate has one a-priori ultimate per origin period (or one value for all). Returns the same dict
    layout as chainLadder.

    Example: bornhuetterFerguson([[100, 150, 170], [110, 168], [120]], [180, 190, 200])
    """
    _, factors, cdf, latest = _reserve(Triangle, Average, Tail)
    n = latest.size
    prior = real(ExpectedUltimate, "ExpectedUltimate").ravel()
    if prior.size == 1:
        prior = np.full(n, prior[0])
    if prior.size != n or np.any(prior < 0):
        raise ValueError("ExpectedUltimate must be nonnegative with one value per origin period")
    unreported = 1 - 1 / cdf[n - 1 - np.arange(n)]
    reserves = prior * unreported
    return {"Factors": factors, "CumulativeFactors": cdf, "Latest": latest, "Ultimate": latest + reserves,
            "Reserves": reserves, "TotalReserve": float(reserves.sum())}


# ---- scorecard building blocks -----------------------------------------------------------------------------------
def _binary(x, y):
    xv, yv = vector(x, "x", 2), vector(y, "y", 2)
    if xv.size != yv.size or not np.all(np.isin(yv, (0, 1))):
        raise ValueError("x and y must match in length and y must hold 0 (good) and 1 (bad)")
    if yv.sum() == 0 or yv.sum() == yv.size:
        raise ValueError("y must contain both good and bad cases")
    return xv, yv


def _bin_counts(x, y, cuts):
    idx = np.searchsorted(cuts, x, side="right")
    k = len(cuts) + 1
    bad = np.bincount(idx, weights=y, minlength=k)
    total = np.bincount(idx, minlength=k).astype(float)
    return total - bad, bad


def _woe(good, bad):
    g, b = good + 0.5, bad + 0.5
    return np.log((g / g.sum()) / (b / b.sum()))


def autobinning(x, y, *, MaxBins=5, Monotone=True):
    """Choose interior cut points for a numeric predictor against a 0/1 bad flag by merging quantile bins.

    Starts from up to 20 equal-frequency bins and repeatedly merges the adjacent pair with the closest weight of
    evidence until at most MaxBins remain and, if Monotone, the weight of evidence is monotone. Bin i holds
    cuts[i-1] <= x < cuts[i].

    Example: autobinning([21, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 28, 33, 38, 43, 48, 53, 58, 63, 68], [1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0], MaxBins=3)
    """
    xv, yv = _binary(x, y)
    max_bins = int(scalar(MaxBins, "MaxBins"))
    if max_bins < 2:
        raise ValueError("MaxBins must be at least 2")
    cuts = list(np.unique(np.quantile(xv, np.linspace(0, 1, 21)[1:-1], method="lower")))
    cuts = [c for c in cuts if c > xv.min()]

    def monotone(w):
        d = np.diff(w)
        return bool(np.all(d >= -1e-12) or np.all(d <= 1e-12))

    while len(cuts) >= 1:
        good, bad = _bin_counts(xv, yv, np.array(cuts))
        woe = _woe(good, bad)
        if len(woe) <= max_bins and (not Monotone or monotone(woe)):
            break
        pos = int(np.argmin(np.abs(np.diff(woe))))
        if Monotone and len(woe) <= max_bins:
            d = np.diff(woe)
            sign = 1 if d.sum() >= 0 else -1
            bad_pairs = [i for i, v in enumerate(d) if v * sign < 0]
            pos = bad_pairs[int(np.argmin([abs(d[i]) for i in bad_pairs]))]
        cuts.pop(pos)
    return np.array(cuts, dtype=float)


def bininfo(x, y, Cuts):
    """Bin statistics for a predictor: counts, bad rates, weight of evidence (WOE) and information value.

    WOE = ln((good_i/good)/(bad_i/bad)) with a 0.5 continuity correction on every bin count, so empty bins stay
    finite. Cuts are interior cut points (bin i holds cuts[i-1] <= x < cuts[i]). Returns a dict.

    Example: bininfo([20, 30, 40, 50, 60, 25, 35, 45, 55, 65], [1, 1, 0, 0, 0, 1, 0, 1, 0, 0], [35, 50])
    """
    xv, yv = _binary(x, y)
    cuts = np.sort(real(Cuts, "Cuts").ravel())
    good, bad = _bin_counts(xv, yv, cuts)
    woe = _woe(good, bad)
    g, b = good + 0.5, bad + 0.5
    iv = (g / g.sum() - b / b.sum()) * woe
    return {"Cuts": cuts, "Good": good, "Bad": bad, "Count": good + bad,
            "BadRate": np.divide(bad, good + bad, out=np.zeros_like(bad), where=(good + bad) > 0),
            "WOE": woe, "IV": iv, "TotalIV": float(iv.sum())}


def fitmodel(Woe, y, *, MaxIterations=50):
    """Logistic regression of the log-odds of being GOOD (y = 0) on weight-of-evidence columns.

    Woe is observations by predictors; y is the 0/1 bad flag. Newton-Raphson iterations (IRLS) fit Intercept and
    Coefficients. Returns a dict with Intercept, Coefficients, LogLikelihood and Iterations.

    Example: fitmodel([[-0.8], [-0.5], [0.1], [0.4], [0.9], [-0.7], [0.0], [0.6], [0.8], [-0.2]], [1, 1, 0, 0, 0, 1, 1, 0, 0, 0])
    """
    w = matrix(Woe, "Woe")
    yv = vector(y, "y", 2)
    if w.shape[0] != yv.size or not np.all(np.isin(yv, (0, 1))):
        raise ValueError("Woe rows must match y, which must hold 0/1 values")
    good = 1 - yv
    design = np.column_stack([np.ones(w.shape[0]), w])
    beta = np.zeros(design.shape[1])
    for it in range(1, int(scalar(MaxIterations, "MaxIterations")) + 1):
        p = 1 / (1 + np.exp(-design @ beta))
        weight = np.maximum(p * (1 - p), 1e-12)
        step = np.linalg.solve(design.T @ (design * weight[:, None]) + 1e-12 * np.eye(design.shape[1]),
                               design.T @ (good - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    eta = design @ beta
    loglik = float(np.sum(good * eta - np.logaddexp(0, eta)))
    return {"Intercept": float(beta[0]), "Coefficients": beta[1:], "LogLikelihood": loglik, "Iterations": it}


def score(Model, Woe, *, BasePoints=500, BaseOdds=50, PDO=20):
    """Scorecard points and default probabilities from a fitmodel dict and WOE rows; returns (Points, PD).

    Points = BasePoints + PDO/ln 2 * (ln(good odds) - ln(BaseOdds)): a score of BasePoints means odds of BaseOdds to 1
    and every PDO points doubles the odds. PD is the model probability of being bad.

    Example: score(fitmodel([[-0.8], [-0.5], [0.1], [0.4], [0.9], [-0.7], [0.0], [0.6], [0.8], [-0.2]], [1, 1, 0, 0, 0, 1, 1, 0, 0, 0]), [[-0.5], [0.5]])
    """
    if not isinstance(Model, dict) or "Intercept" not in Model or "Coefficients" not in Model:
        raise ValueError("Model must be a dict returned by fitmodel")
    w = matrix(Woe, "Woe")
    coef = np.atleast_1d(np.asarray(Model["Coefficients"], dtype=float))
    if w.shape[1] != coef.size:
        raise ValueError("Woe needs one column per model coefficient")
    base_odds, pdo = scalar(BaseOdds, "BaseOdds"), scalar(PDO, "PDO")
    if base_odds <= 0 or pdo <= 0:
        raise ValueError("BaseOdds and PDO must be positive")
    log_odds = float(Model["Intercept"]) + w @ coef
    factor = pdo / np.log(2)
    return scalar(BasePoints, "BasePoints") + factor * (log_odds - np.log(base_odds)), 1 / (1 + np.exp(log_odds))


def numeric_credit_m34():
    return (hazardrates, survprobs, cdsrpv01, cdsprice, cdsspread, cdsbootstrap, valueAtRisk, expectedShortfall,
            varbacktest, esbacktest, asrf, mertonmodel, creditDefaultCopula, transprob, transprobbytotals,
            transprobtothresholds, transprobfromthresholds, linkRatios, chainLadder, bornhuetterFerguson,
            autobinning, bininfo, fitmodel, score)
