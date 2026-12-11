"""M34 econometrics helpers: frequency conversion of dated series, structural-change test, lag polynomials."""

import math

import numpy as np
from scipy import optimize, stats

from .stats_util_m34 import alpha_value, mat, num, scalar, vec

# ------------------------------------------------------------------ frequency conversion

_AGG = {
    "mean": np.nanmean, "sum": np.nansum, "min": np.nanmin, "max": np.nanmax, "median": np.nanmedian,
    "first": lambda v: v[~np.isnan(v)][0] if np.any(~np.isnan(v)) else np.nan,
    "last": lambda v: v[~np.isnan(v)][-1] if np.any(~np.isnan(v)) else np.nan,
}


def _dated(data, times):
    values = num(data, "data")
    one_dim = values.ndim == 1
    values = values.reshape(values.shape[0], -1) if values.ndim <= 2 else None
    if values is None:
        raise ValueError("data must be a vector or a matrix with one row per date")
    try:
        days = np.asarray(times, dtype="datetime64[D]").ravel()
    except (ValueError, TypeError):
        raise ValueError("times must be ISO dates such as '2024-03-31'")
    if days.size != values.shape[0]:
        raise ValueError("times must have one date per row of data")
    order = np.argsort(days, kind="stable")
    days, values = days[order], values[order]
    if np.any(days[1:] == days[:-1]):
        raise ValueError("times must not contain duplicate dates")
    return values, days, one_dim


def _regroup(data, times, key_fn, label_fn, aggregation):
    key = str(aggregation).lower()
    if key not in _AGG:
        raise ValueError("Aggregation must be mean, sum, min, max, median, first or last")
    values, days, one_dim = _dated(data, times)
    keys = key_fn(days)
    uniq = np.unique(keys)
    out = np.empty((uniq.size, values.shape[1]))
    for i, k in enumerate(uniq):
        block = values[keys == k]
        for c in range(values.shape[1]):
            out[i, c] = _AGG[key](block[:, c])
    labels = [str(label_fn(k)) for k in uniq]
    return (out[:, 0] if one_dim else out), labels


def _month_index(days):
    months = days.astype("datetime64[M]")
    return months.astype(int)


def convert2monthly(data, times, *, Aggregation="mean"):
    """Aggregate dated observations to calendar months.

    data has one row per date (vector or matrix) and times lists the dates as ISO strings. Observations of the same month are combined by Aggregation ('mean', 'sum', 'min', 'max', 'median', 'first' or 'last'; NaN values are skipped). Returns (values, periods) where periods are the first days of the months as ISO strings.

    Example: convert2monthly([1, 2, 3, 4, 5], ["2024-01-10", "2024-01-20", "2024-02-05", "2024-02-25", "2024-03-01"])
    """
    return _regroup(data, times, _month_index, lambda k: np.datetime64(int(k), "M").astype("datetime64[D]"), Aggregation)


def convert2quarterly(data, times, *, Aggregation="mean"):
    """Aggregate dated observations to calendar quarters.

    Same inputs as convert2monthly; quarters start in January, April, July and October. Returns (values, periods) with the first day of each quarter as an ISO string.

    Example: convert2quarterly([1, 2, 3, 4, 5], ["2024-01-10", "2024-02-20", "2024-04-05", "2024-06-25", "2024-07-01"], Aggregation="sum")
    """
    return _regroup(data, times, lambda d: _month_index(d) // 3,
                    lambda k: np.datetime64(int(k) * 3, "M").astype("datetime64[D]"), Aggregation)


def convert2semiannual(data, times, *, Aggregation="mean"):
    """Aggregate dated observations to half years (January-June and July-December).

    Same inputs as convert2monthly. Returns (values, periods) with the first day of each half year as an ISO string.

    Example: convert2semiannual([1, 2, 3, 4], ["2024-02-10", "2024-05-20", "2024-08-05", "2025-01-25"], Aggregation="last")
    """
    return _regroup(data, times, lambda d: _month_index(d) // 6,
                    lambda k: np.datetime64(int(k) * 6, "M").astype("datetime64[D]"), Aggregation)


def convert2annual(data, times, *, Aggregation="mean"):
    """Aggregate dated observations to calendar years.

    Same inputs as convert2monthly. Returns (values, periods) with the first day of each year as an ISO string.

    Example: convert2annual([1, 2, 3, 4], ["2023-02-10", "2023-11-20", "2024-03-05", "2024-12-25"])
    """
    return _regroup(data, times, lambda d: d.astype("datetime64[Y]").astype(int),
                    lambda k: np.datetime64(int(k), "Y").astype("datetime64[D]"), Aggregation)


def convert2weekly(data, times, *, Aggregation="mean"):
    """Aggregate dated observations to weeks starting on Monday.

    Same inputs as convert2monthly. Returns (values, periods) with the Monday of each week as an ISO string.

    Example: convert2weekly([1, 2, 3, 4], ["2024-01-01", "2024-01-03", "2024-01-08", "2024-01-14"], Aggregation="max")
    """
    return _regroup(data, times, lambda d: (d.astype(int) + 3) // 7,
                    lambda k: np.datetime64(int(k) * 7 - 3, "D"), Aggregation)


def convert2daily(data, times, *, Method="previous"):
    """Expand dated observations to every calendar day between the first and the last date.

    Missing days are filled by Method: 'previous' (carry the last observation forward), 'next', 'nearest' (ties go to the earlier date) or 'linear' interpolation. Returns (values, days) with ISO date strings.

    Example: convert2daily([1.0, 4.0, 5.0], ["2024-01-01", "2024-01-04", "2024-01-05"], Method="linear")
    """
    values, days, one_dim = _dated(data, times)
    method = str(Method).lower()
    if method not in ("previous", "next", "nearest", "linear"):
        raise ValueError("Method must be previous, next, nearest or linear")
    grid = np.arange(days[0], days[-1] + np.timedelta64(1, "D"))
    gi, di = grid.astype(int), days.astype(int)
    out = np.empty((grid.size, values.shape[1]))
    for c in range(values.shape[1]):
        if method == "linear":
            out[:, c] = np.interp(gi, di, values[:, c])
        else:
            prev = np.searchsorted(di, gi, side="right") - 1
            nxt = np.minimum(np.searchsorted(di, gi, side="left"), di.size - 1)
            if method == "previous":
                pick = prev
            elif method == "next":
                pick = nxt
            else:
                pick = np.where(gi - di[prev] <= di[nxt] - gi, prev, nxt)
            out[:, c] = values[pick, c]
    return (out[:, 0] if one_dim else out), [str(d) for d in grid]


# ------------------------------------------------------------------ structural change

def _recursive_residuals(design, y):
    n, k = design.shape
    w = np.empty(n - k)
    for t in range(k, n):
        Xt = design[:t]
        gram = Xt.T @ Xt
        beta = np.linalg.solve(gram, Xt.T @ y[:t])
        x = design[t]
        w[t - k] = (y[t] - x @ beta) / math.sqrt(1.0 + x @ np.linalg.solve(gram, x))
    return w


def _cusum_constant(alpha):
    def tail(a):
        return 2 * (stats.norm.sf(3 * a) + math.exp(-4 * a * a) * stats.norm.cdf(a)) - alpha

    return optimize.brentq(tail, 0.05, 5.0)


def cusumtest(X, y, *, Test="cusum", Alpha=0.05, Intercept=True):
    """Test the stability of linear-regression coefficients with recursive residuals.

    X holds regressors in rows (a vector is one regressor) and y the response, ordered in time. Recursive residuals are the standardized one-step prediction errors from fits on growing samples. Test 'cusum' tracks their scaled cumulative sum against the boundary a*sqrt(m)*(1+2(r-k)/m) (m = n-k, a solved from the asymptotic crossing probability for Alpha); 'cusumsq' tracks the cumulative sum of squares against its straight-line expectation and uses a Kolmogorov-Smirnov critical value on (m-2)/2 points as an approximation. Returns (h, stat, crit): h is true when stability is rejected, stat the largest scaled deviation and crit its critical value.

    Example: cusumtest([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], [0.6, 1.1, 1.4, 2.1, 2.4, 3.1, 3.4, 4.1, 9.8, 11.5, 13.1, 14.4, 16.2, 17.6, 19.1, 20.7])
    """
    A = mat(X, "X")
    yv = vec(y, "y")
    if yv.size != A.shape[0]:
        raise ValueError("y must have one entry per row of X")
    a = alpha_value(Alpha)
    design = np.column_stack((np.ones(A.shape[0]), A)) if Intercept else A
    n, k = design.shape
    m = n - k
    if m < 4:
        raise ValueError("At least four observations beyond the number of coefficients are required")
    if np.linalg.matrix_rank(design[:k]) < k:
        raise ValueError("The first observations do not determine the coefficients")
    w = _recursive_residuals(design, yv)
    kind = str(Test).lower()
    if kind == "cusum":
        sigma = math.sqrt(float(w @ w) / m)
        W = np.cumsum(w) / sigma
        r = np.arange(1, m + 1)
        scaled = np.abs(W) / (math.sqrt(m) * (1 + 2 * r / m))
        stat = float(scaled.max())
        crit = _cusum_constant(a)
    elif kind == "cusumsq":
        S = np.cumsum(w**2) / float(w @ w)
        stat = float(np.max(np.abs(S - np.arange(1, m + 1) / m)))
        crit = float(stats.kstwo.ppf(1 - a, max(int(round((m - 2) / 2)), 1)))
    else:
        raise ValueError("Test must be 'cusum' or 'cusumsq'")
    return bool(stat > crit), stat, crit


# ------------------------------------------------------------------ lag polynomials

def LagOp(coefficients, *, Lags=None):
    """Create a lag-operator polynomial A(L) = sum_k A_k L^k as a dict.

    coefficients lists one scalar (or square matrix) per stored lag. Lags gives the lag of each coefficient (nonnegative integers, default 0, 1, 2, ...). The dict holds Coefficients, Lags, Degree (largest lag) and Dimension.

    Example: LagOp([1, -0.5, 0.25])
    """
    c = num(coefficients, "coefficients")
    if c.ndim == 1:
        c = c.reshape(-1, 1, 1)
    elif c.ndim == 2 and c.shape[0] != c.shape[1]:
        c = c.reshape(-1, 1, 1) if c.shape[1] == 1 else None
    elif c.ndim == 2:
        c = c.reshape(1, *c.shape)
    if c is None or c.ndim != 3 or c.shape[1] != c.shape[2] or c.shape[0] == 0:
        raise ValueError("coefficients must be a list of scalars or of equally sized square matrices")
    lags = np.arange(c.shape[0]) if Lags is None else vec(Lags, "Lags")
    if lags.size != c.shape[0] or np.any(lags < 0) or np.any(lags != np.round(lags)) or np.unique(lags).size != lags.size:
        raise ValueError("Lags must be distinct nonnegative integers, one per coefficient")
    order = np.argsort(lags)
    lags = lags[order].astype(int)
    c = c[order]
    return {"Coefficients": c.tolist() if c.shape[1] > 1 else c[:, 0, 0].tolist(), "Lags": lags.tolist(),
            "Degree": int(lags[-1]), "Dimension": int(c.shape[1])}


def _lag_parts(A):
    if isinstance(A, dict) and "Coefficients" in A and "Lags" in A and "Dimension" in A:
        c = np.asarray(A["Coefficients"], float)
        d = int(A["Dimension"])
        c = c.reshape(-1, d, d)
        return np.asarray(A["Lags"], int), c
    if isinstance(A, dict) and A.get("Type") in ("arima", "varm") and A.get("AR") is not None:
        ar = np.asarray(A["AR"], float)
        if A["Type"] == "arima":
            ar = ar.reshape(-1, 1, 1)
        d = ar.shape[1] if ar.size else 1
        coefs = np.concatenate([np.eye(d)[None], -ar]) if ar.size else np.eye(d)[None]
        return np.arange(coefs.shape[0]), coefs
    raise TypeError("A must be a lag polynomial created by LagOp (or an arima / varm model with AR set)")


def _dense(lags, c):
    d = c.shape[1]
    out = np.zeros((int(lags.max()) + 1, d, d))
    for lag, m in zip(lags, c):
        out[lag] = m
    return out


def isStable(A):
    """Check whether the inverse of a lag polynomial has a convergent expansion (all roots outside the unit circle).

    A is a LagOp dict, or an arima / varm model dict with AR coefficients set (the polynomial is I - sum AR_k L^k). The test uses the eigenvalues of the companion matrix of the normalized autoregressive form (lag-0 coefficient must be invertible); stable means spectral radius below 1. Returns a bool.

    Example: isStable(LagOp([1, -0.5, 0.2]))
    """
    lags, c = _lag_parts(A)
    dense = _dense(lags, c)
    d = dense.shape[1]
    p = dense.shape[0] - 1
    if p == 0:
        return True
    if np.linalg.cond(dense[0]) > 1e12:
        raise ValueError("The lag-0 coefficient must be invertible")
    inv0 = np.linalg.inv(dense[0])
    phi = [-inv0 @ dense[k] for k in range(1, p + 1)]
    comp = np.zeros((d * p, d * p))
    comp[:d, :] = np.hstack(phi)
    if p > 1:
        comp[d:, :-d] = np.eye(d * (p - 1))
    return bool(np.max(np.abs(np.linalg.eigvals(comp))) < 1 - 1e-12)


def isNonZero(A):
    """List the lags of a lag polynomial whose coefficient is not identically zero.

    A is a LagOp dict. Returns the nonzero lags as a list of integers in increasing order.

    Example: isNonZero(LagOp([1, 0, 0.3, 0]))
    """
    lags, c = _lag_parts(A)
    return [int(l) for l, m in zip(lags, c) if np.any(m != 0)]


def isEqLagOp(A, B, *, Tolerance=0.0):
    """Compare two lag polynomials, ignoring explicitly stored zero coefficients.

    A and B are LagOp dicts of the same dimension. Coefficients at each lag must agree within the absolute Tolerance (default exact). Returns a bool.

    Example: isEqLagOp(LagOp([1, 0, 0.3]), LagOp([1, 0.3], Lags=[0, 2]))
    """
    tol = scalar(Tolerance, "Tolerance", nonnegative=True)
    la, ca = _lag_parts(A)
    lb, cb = _lag_parts(B)
    if ca.shape[1] != cb.shape[1]:
        return False
    top = int(max(la.max(), lb.max())) + 1
    da, db = np.zeros((top,) + ca.shape[1:]), np.zeros((top,) + cb.shape[1:])
    da[: int(la.max()) + 1], db[: int(lb.max()) + 1] = _dense(la, ca), _dense(lb, cb)
    return bool(np.max(np.abs(da - db)) <= tol)


def toCellArray(A):
    """Expand a lag polynomial into a list of coefficients for lags 0, 1, ..., Degree.

    A is a LagOp dict. Lags without a stored coefficient give zeros. Scalar polynomials return a list of numbers, matrix polynomials a list of matrices.

    Example: toCellArray(LagOp([1, 0.3], Lags=[0, 2]))
    """
    lags, c = _lag_parts(A)
    dense = _dense(lags, c)
    return dense[:, 0, 0].tolist() if dense.shape[1] == 1 else dense.tolist()
