"""Portfolio statistics, weight/holding conversions and rolling price indicators (M32)."""

import numpy as np
from scipy import stats
from scipy.special import ndtr

from .geo_common_m32 import real, real_nan, scalar, shaped
from .statistical_learning import _outputs


def _matrix(value, name, minimum_rows=1):
    arr = real(value, name)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < minimum_rows:
        raise ValueError(f"{name} must be a matrix with at least {minimum_rows} rows")
    return arr


def _positive_int(value, name):
    number = scalar(value, name)
    if number != int(number) or number < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def ewstats(RetSeries, DecayFactor=1, WindowLength=None, *, nargout=1):
    """Exponentially weighted mean, covariance and effective observation count of return columns.

    The newest row has weight 1, the row k steps back has DecayFactor**k; covariance is the weighted
    (biased) estimate divided by the effective count. WindowLength keeps only the latest rows.

    Example: ewstats([[0.01, 0.02], [0.03, 0.01], [-0.01, 0.0], [0.02, 0.03]], 0.9)
    """
    data = _matrix(RetSeries, "RetSeries", 2)
    w = scalar(DecayFactor, "DecayFactor")
    if not 0 < w <= 1:
        raise ValueError("DecayFactor must satisfy 0 < DecayFactor <= 1")
    if WindowLength is not None:
        data = data[-min(_positive_int(WindowLength, "WindowLength"), data.shape[0]):]
    n = data.shape[0]
    weights = w ** np.arange(n - 1, -1, -1)
    effective = weights.sum()
    mean = weights @ data / effective
    centered = data - mean
    cov = (centered * weights[:, None]).T @ centered / effective
    return _outputs(nargout, mean[None, :], cov, float(effective))


def elpm(Mean, Sigma, MAR=0, Order=0):
    """Lower partial moments of normally distributed returns around a minimum acceptable return.

    Order 0 is the shortfall probability; order n is E[max(MAR - R, 0)**n]. Rows follow Order, columns follow
    the assets. Orders must be nonnegative integers.

    Example: elpm([0.1, 0.05], [0.2, 0.1], 0.0, [0, 1, 2])
    """
    mean, sigma = np.broadcast_arrays(np.atleast_1d(real(Mean, "Mean")), np.atleast_1d(real(Sigma, "Sigma")))
    if mean.ndim != 1 or np.any(sigma <= 0):
        raise ValueError("Mean and Sigma must be vectors with positive Sigma")
    mar = scalar(MAR, "MAR")
    orders = np.atleast_1d(real(Order, "Order")).ravel()
    if np.any(orders < 0) or np.any(orders != np.round(orders)):
        raise ValueError("Order must contain nonnegative integers")
    z = (mar - mean) / sigma
    phi = np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    top = int(orders.max())
    moments = [ndtr(z)]
    if top >= 1:
        moments.append(z * ndtr(z) + phi)
    for n in range(1, top):
        moments.append(z * moments[n] + n * moments[n - 1])
    out = np.array([sigma ** int(k) * moments[int(k)] for k in orders])
    return shaped(out) if out.size == 1 else out


def portvar(Asset, Weight=None):
    """Variance of portfolios built from the sample covariance of asset return columns.

    Weight rows are portfolios; omitted weights mean an equal-weight portfolio. Sample covariance uses N - 1.

    Example: portvar([[0.01, 0.02], [0.03, 0.01], [-0.01, 0.0], [0.02, 0.03]], [[0.5, 0.5], [1, 0]])
    """
    asset = _matrix(Asset, "Asset", 2)
    cov = np.atleast_2d(np.cov(asset, rowvar=False))
    if Weight is None:
        w = np.full((1, asset.shape[1]), 1 / asset.shape[1])
    else:
        w = np.atleast_2d(real(Weight, "Weight"))
        if w.ndim != 2 or w.shape[1] != asset.shape[1]:
            raise ValueError("Weight needs one column per asset")
    variance = np.einsum("ij,jk,ik->i", w, cov, w)
    return float(variance[0]) if Weight is None else variance[:, None]


def holdings2weights(Holdings, Prices, Budget=1):
    """Convert unit holdings into weights that sum to a budget (default 1).

    Holdings is portfolios by assets; Prices has one entry per asset; Budget is a nonzero scalar or one value per
    portfolio. A portfolio whose market value is zero is rejected.

    Example: holdings2weights([[10, 20], [5, 5]], [2, 3])
    """
    h = np.atleast_2d(real(Holdings, "Holdings"))
    p = real(Prices, "Prices").ravel()
    if h.ndim != 2 or h.shape[1] != p.size:
        raise ValueError("Prices needs one entry per holdings column")
    budget = real(Budget, "Budget").ravel()
    if budget.size not in (1, h.shape[0]) or np.any(budget == 0):
        raise ValueError("Budget must be nonzero: a scalar or one value per portfolio")
    values = h * p
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals == 0):
        raise ValueError("A portfolio has zero total value")
    return values / totals * budget[:, None] if budget.size > 1 else values / totals * budget[0]


def weights2holdings(Values, Weights, Prices):
    """Turn portfolio values and weights into unit holdings (value * weight / price).

    Values is a scalar or one value per portfolio; Weights is portfolios by assets; Prices must be positive.

    Example: weights2holdings([1000, 500], [[0.5, 0.5], [0.2, 0.8]], [2, 4])
    """
    w = np.atleast_2d(real(Weights, "Weights"))
    p = real(Prices, "Prices").ravel()
    v = real(Values, "Values").ravel()
    if w.shape[1] != p.size or v.size not in (1, w.shape[0]):
        raise ValueError("Values, Weights and Prices have inconsistent sizes")
    if np.any(p <= 0):
        raise ValueError("Prices must be positive")
    return v[:, None] * w / p


def _constraint_set(value, index, name):
    cons = np.atleast_2d(real(value, name))
    idx = real(index, "Index").ravel()
    if cons.shape[1] != idx.size + 1:
        raise ValueError(f"{name} must be [A b] with one column per index weight plus the bound column")
    return cons, idx


def abs2active(AbsConSet, Index):
    """Rewrite absolute-weight constraints [A b] as constraints on active weights relative to an index.

    Active weights w_a satisfy A w_a <= b - A*index; A is unchanged.

    Example: abs2active([[1, 0, 0.9], [0, 1, 0.8]], [0.1, 0.55])
    """
    cons, idx = _constraint_set(AbsConSet, Index, "AbsConSet")
    return np.column_stack((cons[:, :-1], cons[:, -1] - cons[:, :-1] @ idx))


def active2abs(ActiveConSet, Index):
    """Rewrite constraints on active weights [A b] as constraints on absolute weights (inverse of abs2active).

    Absolute weights satisfy A w <= b + A*index.

    Example: active2abs([[1, 0, 0.8], [0, 1, 0.25]], [0.1, 0.55])
    """
    cons, idx = _constraint_set(ActiveConSet, Index, "ActiveConSet")
    return np.column_stack((cons[:, :-1], cons[:, -1] + cons[:, :-1] @ idx))


def boxcox(first, second=None):
    """Box-Cox transform. boxcox(data) returns (transformed, lambda) with lambda by maximum likelihood.

    boxcox(lambda, data) applies a given scalar lambda and returns only the transformed values. Data must be positive.

    Example: transformed, lam = boxcox([1, 2, 4, 8, 16, 40])
    """
    if second is None:
        data = real(first, "data")
        if np.any(data <= 0) or data.size < 2:
            raise ValueError("data must hold at least two positive values")
        transformed, lam = stats.boxcox(data.ravel())
        return transformed.reshape(data.shape), float(lam)
    lam = scalar(first, "lambda")
    data = real(second, "data")
    if np.any(data <= 0):
        raise ValueError("data must be positive")
    return shaped(np.log(data) if lam == 0 else (data ** lam - 1) / lam)


def _columns(data, name):
    arr = real_nan(data, name)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a vector or matrix")
    return arr


def _rolling_extreme(data, periods, fn):
    arr = _columns(data, "Data")
    n = _positive_int(periods, "NumPeriods")
    out = np.full(arr.shape, np.nan)
    if arr.shape[0] >= n:
        windows = np.lib.stride_tricks.sliding_window_view(arr, n, axis=0)
        out[n - 1:] = fn(windows, axis=-1)
    return out


def hhigh(Data, NumPeriods=14):
    """Highest value over a trailing window for each column of high prices; leading rows are NaN.

    Example: hhigh([3, 5, 4, 6, 2, 7], 3)
    """
    return _rolling_extreme(Data, NumPeriods, np.max)


def llow(Data, NumPeriods=14):
    """Lowest value over a trailing window for each column of low prices; leading rows are NaN.

    Example: llow([3, 5, 4, 6, 2, 7], 3)
    """
    return _rolling_extreme(Data, NumPeriods, np.min)


def _price_columns(data, count, label):
    arr = real(data, "Data")
    if arr.ndim != 2 or arr.shape[1] != count or arr.shape[0] < 1:
        raise ValueError(f"Data needs {count} columns: {label}")
    return [arr[:, i] for i in range(count)]


def willad(Data):
    """Williams accumulation/distribution line from [High Low Close] columns.

    With true high/low taken against the previous close, the daily move is Close - TrueLow on up closes,
    Close - TrueHigh on down closes and 0 otherwise; the line is the running sum, starting at 0.

    Example: willad([[3, 1, 2], [4, 2, 3.5], [5, 2, 2.5], [4, 1, 3]])
    """
    high, low, close = _price_columns(Data, 3, "High, Low, Close")
    move = np.zeros(len(close))
    if len(close) > 1:
        prev = close[:-1]
        true_high = np.maximum(high[1:], prev)
        true_low = np.minimum(low[1:], prev)
        up, down = close[1:] > prev, close[1:] < prev
        move[1:] = np.where(up, close[1:] - true_low, np.where(down, close[1:] - true_high, 0.0))
    return np.cumsum(move)[:, None]


def onbalvol(Data):
    """On-balance volume from [Close Volume] columns: add volume on up closes, subtract on down closes.

    The first value equals the first volume.

    Example: onbalvol([[10, 100], [11, 150], [10.5, 120], [10.5, 90]])
    """
    close, volume = _price_columns(Data, 2, "Close, Volume")
    sign = np.sign(np.diff(close, prepend=close[0]))
    sign[0] = 1.0
    return np.cumsum(sign * volume)[:, None]


def _momentum(arr, n):
    out = np.full(arr.shape, np.nan)
    if arr.shape[0] > n:
        out[n:] = arr[n:] - arr[:-n]
    return out


def tsmom(Data, NumPeriods=12):
    """Momentum: the value minus the value NumPeriods rows earlier, column by column; leading rows are NaN.

    Example: tsmom([1, 2, 4, 7, 11, 16], 2)
    """
    original = real_nan(Data, "Data")
    n = _positive_int(NumPeriods, "NumPeriods")
    result = _momentum(_columns(original, "Data"), n)
    return result.reshape(original.shape)


def tsaccel(Data, NumPeriods=12, Datatype=0):
    """Acceleration: momentum minus its value NumPeriods rows earlier.

    Datatype 0 takes prices (momentum is computed first); Datatype 1 takes momentum values directly.

    Example: tsaccel([1, 2, 4, 7, 11, 16, 22], 2)
    """
    original = real_nan(Data, "Data")
    n = _positive_int(NumPeriods, "NumPeriods")
    if Datatype not in (0, 1):
        raise ValueError("Datatype must be 0 (prices) or 1 (momentum)")
    arr = _columns(original, "Data")
    if Datatype == 0:
        arr = _momentum(arr, n)
    return _momentum(arr, n).reshape(original.shape)


def numeric_portfolio_m32():
    return (ewstats, elpm, portvar, holdings2weights, weights2holdings, abs2active, active2abs, boxcox,
            hhigh, llow, willad, onbalvol, tsmom, tsaccel)
