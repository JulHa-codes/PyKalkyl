"""Return conversions and technical-analysis indicators (M28)."""

import numpy as np
from scipy.special import ndtri

from .statistical_learning import _outputs


def _num(value, name):
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be numeric")
    return arr.astype(float)


def _columns(value, name):
    arr = _num(value, name)
    if arr.ndim == 0 or arr.ndim > 2:
        raise ValueError(f"{name} must be a vector or matrix")
    return arr.reshape(-1, 1) if arr.ndim == 1 else arr


def _window(n, label="NumPeriods"):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer, float, np.floating)) \
            or n != int(n) or n < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(n)


def _restore(result, original):
    arr = np.asarray(original)
    return result[:, 0] if arr.ndim == 1 else result


def _method(method):
    if not isinstance(method, str) or method.lower() not in ("simple", "continuous"):
        raise ValueError("Method must be 'Simple' or 'Continuous'")
    return method.lower()


def tick2ret(TickSeries, TickTimes=None, Method="Simple", *, nargout=1):
    """Convert price series to simple or continuously compounded returns.

    Columns are assets; a vector is one series. Irregular TickTimes are not supported;
    nargout=2 also returns unit return intervals.

    Example: tick2ret([100, 105, 102], None, "Continuous")
    """
    if TickTimes is not None and np.size(TickTimes):
        raise ValueError("TickTimes is not supported; use evenly spaced observations")
    ticks = _columns(TickSeries, "TickSeries")
    if len(ticks) < 2:
        raise ValueError("TickSeries needs at least two observations")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = ticks[1:] / ticks[:-1]
        out = ratio - 1 if _method(Method) == "simple" else np.log(ratio)
    return _outputs(nargout, _restore(out, TickSeries), np.ones(len(out)))


def ret2tick(RetSeries, StartPrice=None, RetIntervals=None, StartTime=None, Method="Simple", *, nargout=1):
    """Convert returns to a price series starting at StartPrice (default 1).

    Columns are assets; irregular RetIntervals and StartTime are not supported. nargout=2 also
    returns integer tick times 0..N.

    Example: ret2tick([0.05, -0.02, 0.01], 100)
    """
    if RetIntervals is not None and np.size(RetIntervals) or StartTime is not None:
        raise ValueError("RetIntervals and StartTime are not supported")
    rets = _columns(RetSeries, "RetSeries")
    start = np.ones(rets.shape[1]) if StartPrice is None else np.broadcast_to(_num(StartPrice, "StartPrice").ravel(),
                                                                              (rets.shape[1],))
    growth = np.cumprod(1 + rets, axis=0) if _method(Method) == "simple" else np.exp(np.cumsum(rets, axis=0))
    ticks = np.vstack([np.ones((1, rets.shape[1])), growth]) * start
    return _outputs(nargout, _restore(ticks, RetSeries), np.arange(len(ticks), dtype=float))


def lpm(Data, MAR=0, Order=0):
    """Return lower partial moments of order Order below the minimum acceptable return.

    LPM = mean(max(MAR - x, 0)^Order) over all samples; Order 0 is the fraction of samples below MAR.
    Columns are assets.

    Example: lpm([0.1, -0.02, 0.03, -0.05], 0, 2)
    """
    data = _columns(Data, "Data")
    mar = float(_num(MAR, "MAR"))
    order = _num(Order, "Order")
    if order.size != 1 or order < 0 or order != int(order):
        raise ValueError("Order must be a nonnegative integer")
    shortfall = np.maximum(mar - data, 0)
    below = shortfall > 0
    moment = np.where(below, shortfall ** float(order), 0.0) if order == 0 else shortfall ** float(order)
    result = moment.mean(axis=0)
    return result[0] if np.asarray(Data).ndim == 1 else result[None, :]


def portvrisk(PortReturn, PortRisk, RiskThreshold=0.05, PortValue=1):
    """Return the parametric (normal) value at risk of a portfolio over one period.

    VaR = -PortValue * (PortReturn + PortRisk * norminv(RiskThreshold)).

    Example: portvrisk(0.002, 0.01, 0.05, 1e6)
    """
    r, s, a, v = np.broadcast_arrays(_num(PortReturn, "PortReturn"), _num(PortRisk, "PortRisk"),
                                     _num(RiskThreshold, "RiskThreshold"), _num(PortValue, "PortValue"))
    if np.any(s < 0) or np.any((a <= 0) | (a >= 1)):
        raise ValueError("PortRisk must be nonnegative and RiskThreshold within (0, 1)")
    out = -v * (r + s * ndtri(a))
    return out[()]


# ---- moving averages --------------------------------------------------------------------

def _trailing(data, n, weights):
    out = np.full(data.shape, np.nan)
    if len(data) >= n:
        view = np.lib.stride_tricks.sliding_window_view(data, n, axis=0)  # (T-n+1, cols, n)
        out[n - 1:] = view @ weights
    return out


def _ema(values, alpha, seed=None):
    out = np.empty_like(values)
    out[0] = values[0] if seed is None else seed
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def movavg(Asset, Type, WindowSize):
    """Compute trailing simple, linear or exponential moving averages of columns.

    The first WindowSize-1 rows are NaN. Exponential uses alpha = 2/(n+1) seeded with the first
    n-sample mean; linear weights recent samples n, n-1, ..., 1.

    Example: movavg([1, 2, 3, 4, 5], "simple", 3)
    """
    data = _columns(Asset, "Asset")
    n = _window(WindowSize, "WindowSize")
    kind = str(Type).lower()
    if kind in ("simple", "s"):
        out = _trailing(data, n, np.full(n, 1 / n))
    elif kind in ("linear", "l"):
        out = _trailing(data, n, np.arange(1, n + 1) / (n * (n + 1) / 2))
    elif kind in ("exponential", "e"):
        out = np.full(data.shape, np.nan)
        if len(data) >= n:
            seed = data[:n].mean(axis=0)
            out[n - 1:] = _ema(data[n - 1:], 2 / (n + 1), seed)
            out[n - 1] = seed
    else:
        raise ValueError("Type must be 'simple', 'linear' or 'exponential'")
    return _restore(out, Asset)


def bollinger(Data, WindowSize=10, WindowType=0, NumStd=2, *, nargout=1):
    """Return Bollinger bands: middle moving average and bands at NumStd standard deviations.

    The default window is 10 rows. Rectangular windows only (WindowType 0); the deviation is the population standard deviation
    of each window. nargout=3 returns [Mid, Upper, Lower]; the first WindowSize-1 rows are NaN.

    Example: bollinger([1, 2, 4, 3, 5, 6, 8], 3, 0, 2, nargout=3)
    """
    if WindowType not in (0, "rectangular", "simple"):
        raise ValueError("Only WindowType 0 (rectangular) is supported")
    data = _columns(Data, "Data")
    n = _window(WindowSize, "WindowSize")
    k = float(_num(NumStd, "NumStd"))
    mid = _trailing(data, n, np.full(n, 1 / n))
    sd = np.full(data.shape, np.nan)
    if len(data) >= n:
        sd[n - 1:] = np.lib.stride_tricks.sliding_window_view(data, n, axis=0).std(axis=-1)
    return _outputs(nargout, *(_restore(a, Data) for a in (mid, mid + k * sd, mid - k * sd)))


def macd(Data, *, nargout=1):
    """Return the MACD line (EMA12 - EMA26) and its 9-period EMA signal line.

    Exponential averages use alpha = 2/(n+1) seeded with the first observation. nargout=2 adds the signal.

    Example: macd([0.0, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 0.7, 1.8, 2.9, 4.0, 5.1, 6.2, 7.3, 1.4, 2.5, 3.6, 4.7, 5.8, 6.9, 8.0, 2.1, 3.2, 4.3, 5.4, 6.5, 7.6, 8.7, 2.8, 3.9], nargout=2)
    """
    data = _columns(Data, "Data")
    line = _ema(data, 2 / 13) - _ema(data, 2 / 27)
    return _outputs(nargout, _restore(line, Data), _restore(_ema(line, 2 / 10), Data))


def rsindex(Data, NumPeriods=14):
    """Compute the Relative Strength Index with Wilder smoothing of gains and losses.

    The first average is the simple mean of the first NumPeriods changes; earlier rows are NaN.

    Example: rsindex([44, 44.3, 44.1, 43.6, 44.3, 44.8, 45.1, 45.4, 45.8, 46.1, 45.9, 46.0], 5)
    """
    prices = _columns(Data, "Data")
    n = _window(NumPeriods)
    out = np.full(prices.shape, np.nan)
    if len(prices) > n:
        delta = np.diff(prices, axis=0)
        gain, loss = np.maximum(delta, 0), np.maximum(-delta, 0)
        up, down = gain[:n].mean(axis=0), loss[:n].mean(axis=0)
        for row in range(n, len(prices)):
            if row > n:
                up = (up * (n - 1) + gain[row - 1]) / n
                down = (down * (n - 1) + loss[row - 1]) / n
            with np.errstate(divide="ignore", invalid="ignore"):
                out[row] = np.where(down == 0, np.where(up == 0, 50.0, 100.0), 100 - 100 / (1 + up / down))
    return _restore(out, Data)


def _hlc(data, columns, names):
    arr = _num(data, "Data")
    if arr.ndim != 2 or arr.shape[1] != columns:
        raise ValueError(f"Data must have {columns} columns: {names}")
    return [arr[:, i] for i in range(columns)]


def _rolling(values, n, fn):
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        out[n - 1:] = fn(np.lib.stride_tricks.sliding_window_view(values, n), axis=-1)
    return out


def stochosc(Data, NumPeriodsK=10, NumPeriodsD=3, *, nargout=1):
    """Compute the fast stochastic oscillator %K and its moving average %D.

    Data columns are [High Low Close]. %K = 100 (C - lowest low) / (highest high - lowest low) over
    NumPeriodsK; %D is the simple average of %K. nargout=2 returns both as columns.

    Example: stochosc([[3, 1, 2], [4, 2, 3], [5, 2, 4], [4, 1, 2]], 2, 2, nargout=2)
    """
    high, low, close = _hlc(Data, 3, "High, Low, Close")
    k, d = _window(NumPeriodsK, "NumPeriodsK"), _window(NumPeriodsD, "NumPeriodsD")
    hh, ll = _rolling(high, k, np.max), _rolling(low, k, np.min)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_k = np.where(hh > ll, 100 * (close - ll) / (hh - ll), np.where(np.isnan(hh), np.nan, 50.0))
    pct_d = np.full(len(pct_k), np.nan)
    valid = ~np.isnan(pct_k)
    start = int(np.argmax(valid)) if valid.any() else len(pct_k)
    tail = _rolling(pct_k[start:], d, np.mean)
    pct_d[start:] = tail
    return _outputs(nargout, pct_k[:, None], pct_d[:, None])


def willpctr(Data, NumPeriods=14):
    """Compute Williams %R from [High Low Close] columns.

    %R = -100 (highest high - Close) / (highest high - lowest low) over NumPeriods; NaN before a full window.

    Example: willpctr([[3, 1, 2], [4, 2, 3], [5, 2, 4], [4, 1, 2]], 2)
    """
    high, low, close = _hlc(Data, 3, "High, Low, Close")
    n = _window(NumPeriods)
    hh, ll = _rolling(high, n, np.max), _rolling(low, n, np.min)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(hh > ll, -100 * (hh - close) / (hh - ll), np.where(np.isnan(hh), np.nan, -50.0))
    return out[:, None]


def adline(Data):
    """Compute the accumulation/distribution line from [High Low Close Volume] columns.

    Cumulative sum of ((C - L) - (H - C)) / (H - L) * Volume; flat bars contribute zero.

    Example: adline([[3, 1, 2, 100], [4, 2, 3.5, 150], [5, 2, 2.5, 120]])
    """
    high, low, close, volume = _hlc(Data, 4, "High, Low, Close, Volume")
    span = high - low
    with np.errstate(divide="ignore", invalid="ignore"):
        flow = np.where(span > 0, ((close - low) - (high - close)) / span * volume, 0.0)
    return np.cumsum(flow)[:, None]


def chaikosc(Data):
    """Compute the Chaikin oscillator: EMA3 minus EMA10 of the accumulation/distribution line.

    Data columns are [High Low Close Volume]; EMAs use alpha = 2/(n+1) seeded with the first value.

    Example: chaikosc([[3, 1, 2, 100], [4, 2, 3.5, 150], [5, 2, 2.5, 120], [6, 3, 5, 90]])
    """
    line = adline(Data)[:, 0]
    return (_ema(line, 2 / 4) - _ema(line, 2 / 11))[:, None]


def _price_columns(first, rest, count, names):
    if all(r is None for r in rest):
        return _hlc(first, count, names)
    return [_num(v, n).ravel() for v, n in zip((first, *rest), names.split(", "))]


def medprice(High, Low=None):
    """Return the median price (High + Low) / 2 from separate vectors or a two-column matrix.

    Example: medprice([3, 4, 5], [1, 2, 2])
    """
    high, low = _price_columns(High, (Low,), 2, "High, Low")
    return ((high + low) / 2)[:, None]


def typprice(High, Low=None, Close=None):
    """Return the typical price (High + Low + Close) / 3 from vectors or a three-column matrix.

    Example: typprice([3, 4, 5], [1, 2, 2], [2, 3, 4])
    """
    high, low, close = _price_columns(High, (Low, Close), 3, "High, Low, Close")
    return ((high + low + close) / 3)[:, None]


def wclose(High, Low=None, Close=None):
    """Return the weighted close (High + Low + 2 Close) / 4 from vectors or a three-column matrix.

    Example: wclose([3, 4, 5], [1, 2, 2], [2, 3, 4])
    """
    high, low, close = _price_columns(High, (Low, Close), 3, "High, Low, Close")
    return ((high + low + 2 * close) / 4)[:, None]


def _volume_index(data, rising):
    close, volume = _hlc(data, 2, "Close, Volume")
    out = np.empty(len(close))
    out[0] = 100.0
    for i in range(1, len(close)):
        move = volume[i] > volume[i - 1] if rising else volume[i] < volume[i - 1]
        out[i] = out[i - 1] * (1 + (close[i] - close[i - 1]) / close[i - 1]) if move else out[i - 1]
    return out[:, None]


def negvolidx(Data):
    """Compute the Negative Volume Index (start 100) from [Close Volume] columns.

    The index changes by the percentage price change only when volume falls from the prior bar.

    Example: negvolidx([[10, 100], [11, 80], [12, 90], [11, 70]])
    """
    return _volume_index(Data, False)


def posvolidx(Data):
    """Compute the Positive Volume Index (start 100) from [Close Volume] columns.

    The index changes by the percentage price change only when volume rises from the prior bar.

    Example: posvolidx([[10, 100], [11, 80], [12, 90], [11, 70]])
    """
    return _volume_index(Data, True)


def _roc(values, n):
    arr = _columns(values, "Data")
    out = np.full(arr.shape, np.nan)
    if len(arr) > n:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[n:] = 100 * (arr[n:] - arr[:-n]) / arr[:-n]
    return _restore(out, values)


def prcroc(Data, NumPeriods=12):
    """Compute the price rate of change, 100 (P(t) - P(t-N)) / P(t-N), with NaN for the first N rows.

    Example: prcroc([10, 11, 12, 11, 13], 2)
    """
    return _roc(Data, _window(NumPeriods))


def volroc(Data, NumPeriods=12):
    """Compute the volume rate of change, 100 (V(t) - V(t-N)) / V(t-N), with NaN for the first N rows.

    Example: volroc([100, 110, 90, 130], 2)
    """
    return _roc(Data, _window(NumPeriods))


def pvtrend(Data):
    """Compute the Price and Volume Trend from [Close Volume] columns (first value 0).

    PVT(t) = PVT(t-1) + (C(t) - C(t-1)) / C(t-1) * Volume(t).

    Example: pvtrend([[10, 100], [11, 80], [12, 90], [11, 70]])
    """
    close, volume = _hlc(Data, 2, "Close, Volume")
    change = np.r_[0.0, np.diff(close) / close[:-1] * volume[1:]]
    return np.cumsum(change)[:, None]
