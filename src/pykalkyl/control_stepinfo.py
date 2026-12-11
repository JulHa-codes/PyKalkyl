"""Sampled linear response characteristics."""

import numpy as np

from .control import TransferFunction, _vector
from .linear_systems import StateSpace, _poles, _state, freqresp, isstable, lsim
from .optimization import _finite_scalar


def _levels(values, default, shape, label):
    if values is None:
        return np.broadcast_to(default, shape)
    values = np.asarray(values)
    if values.dtype.kind not in "iufc" or not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must contain finite numeric values")
    if values.size == 1:
        return np.full(shape, values.item())
    if values.size != np.prod(shape):
        raise ValueError(f"{label} must have one value per output channel")
    return values.reshape(shape, order="F")


def _samples(y, t, final, initial, is_step):
    times = _vector(t, "Time", kinds="iuf").astype(float)
    values = np.asarray(y)
    if (values.dtype.kind not in "iufc" or not np.all(np.isfinite(values))
            or not np.all(np.isfinite(times)) or times.size == 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("Supply finite response data and an increasing finite time vector")
    if values.ndim <= 2 and values.size == times.size:
        values = values.reshape(-1, 1)
    if values.ndim not in ((2, 3) if is_step else (2,)) or values.shape[0] != times.size:
        raise ValueError("Supply one response row per time")
    shape = values.shape[1:]
    initial = _levels(initial, 0, shape, "Initial response")
    final = _levels(final, values[-1], shape, "Final response")
    return values.astype(np.result_type(values, float)), times, final, initial


def _settled(error, t, threshold, interpolate):
    outside = np.flatnonzero(error > threshold)
    if not outside.size:
        return float(t[0])
    i = int(outside[-1])
    if i == t.size - 1:
        return np.nan
    return float(np.interp(threshold, error[[i + 1, i]], t[[i + 1, i]])) if interpolate else float(t[i + 1])


def _common(y, t, final, initial, threshold, interpolate):
    error = np.abs(y - final)
    span = abs(final - initial)
    magnitude = np.abs(y - initial)
    peak = magnitude.argmax()
    return {
        "TransientTime": _settled(error, t, threshold * error.max(), interpolate),
        "SettlingTime": _settled(error, t, threshold * span, interpolate) if span else np.nan,
        "Peak": float(magnitude[peak]),
        "PeakTime": float(t[peak]),
    }


def _crossing(response, t, level, interpolate):
    crossed = np.flatnonzero(response >= level)
    if not crossed.size:
        return np.nan, t.size
    i = int(crossed[0])
    if i and interpolate:
        return float(np.interp(level, response[i - 1:i + 1], t[i - 1:i + 1])), i
    return float(t[i]), i


def _step_characteristics(y, t, final, initial, threshold, rise, interpolate):
    result = _common(y, t, final, initial, threshold, interpolate)
    gap = final - initial
    extrema = np.abs(y) if np.iscomplexobj(y) else y
    if gap:
        profile = ((y - initial) / gap).real
        low, _ = _crossing(profile, t, rise[0], interpolate)
        high, end = _crossing(profile, t, rise[1], interpolate)
        rise_time = high - low
        overshoot = 100 * max(0., float(profile.max()) - 1)
        undershoot = 100 * max(0., -float(profile.min()))
    else:
        rise_time, end = 0., 0
        overshoot = undershoot = np.inf if np.any(y != initial) else 0.
    late = extrema[end:]
    result.update(RiseTime=rise_time, Overshoot=overshoot, Undershoot=undershoot,
                  SettlingMin=float(late.min()) if late.size else np.nan,
                  SettlingMax=float(late.max()) if late.size else np.nan)
    return result


def _lsim_characteristics(y, t, final, initial, threshold):
    result = _common(y, t, final, initial, threshold, True)
    values = np.abs(y) if np.iscomplexobj(y) else y
    lo, hi = values.argmin(), values.argmax()
    result.update(Min=float(values[lo]), MinTime=float(t[lo]), Max=float(values[hi]), MaxTime=float(t[hi]))
    return result


def _channel_result(results, shape):
    if len(results) == 1:
        return results[0]
    if len(shape) == 1:
        return results
    return [results[i:i + shape[1]] for i in range(0, len(results), shape[1])]


def _threshold(value):
    result = _finite_scalar(value, "Settling time threshold")
    if not 0 < result < 1:
        raise ValueError("Settling time threshold must be between 0 and 1")
    return result


def lsiminfo(y, t, yfinal=None, yinit=None, *, settling_time_threshold=0.02):
    """Measure settling, transient decay, peak and extrema from response samples.

    Pass one column per channel. Returns one dictionary per channel, or a
    single dictionary for a vector. Threshold times use linear interpolation.

    Example: info = lsiminfo([0, 0.5, 1, 1], [0, 1, 2, 3])
    """
    threshold = _threshold(settling_time_threshold)
    y, t, final, initial = _samples(y, t, yfinal, yinit, False)
    results = [_lsim_characteristics(y[:, i], t, final[i], initial[i], threshold)
               for i in range(y.shape[1])]
    return _channel_result(results, y.shape[1:])


def _model_samples(model, threshold):
    roots = _poles(model)
    cycles = max(10., -np.log(threshold) + 5)
    if model.Ts:
        limit = np.max(np.abs(roots), initial=0.)
        count = int(np.clip(np.ceil(-cycles / np.log(limit)), 2, 10000)) if limit > 0 else 2
        times = model.Ts * np.arange(count)
    else:
        duration = cycles / -roots.real.max() if roots.size else 1.
        fastest = float(np.max(np.abs(roots), initial=0.))
        count = int(np.clip(np.ceil(20 * duration * fastest), 1001, 10000))
        times = np.linspace(0, duration, count)
    no, ni = model.D.shape
    values = np.empty((times.size, no, ni), dtype=np.result_type(model.A, model.B, model.C, model.D))
    for i in range(ni):
        inputs = np.zeros((times.size, ni))
        inputs[:, i] = 1
        values[:, :, i] = lsim(model, inputs, times, method="zoh")[0]
    steady = np.real_if_close(freqresp(model, [0])[0][:, :, 0])
    return values, times, steady


def stepinfo(y, t=None, yfinal=None, yinit=None, *, settling_time_threshold=0.02,
             rise_time_limits=(0.1, 0.9)):
    """Measure step-response characteristics for sampled data or a tf/ss model.

    Numeric response data is time-by-output-by-input. Supply the time vector
    and optionally initial/final levels. Returns dictionaries per channel.
    Continuous models are evaluated on a generated time grid.

    Example: info = stepinfo(tf(1, [1, 1]))
    """
    threshold = _threshold(settling_time_threshold)
    rise = _vector(rise_time_limits, "Rise time limits", kinds="iuf")
    if rise.size != 2 or not 0 <= rise[0] < rise[1] <= 1:
        raise ValueError("Supply two increasing rise time fractions in [0, 1]")
    interpolate = True
    if isinstance(y, (TransferFunction, StateSpace)):
        if t is not None or yfinal is not None or yinit is not None:
            raise ValueError("For a model, supply only the response threshold options")
        model = _state(y)
        shape = model.D.shape
        if not isstable(model):
            keys = ("RiseTime", "TransientTime", "SettlingTime", "SettlingMin", "SettlingMax",
                    "Overshoot", "Undershoot")
            results = [dict.fromkeys(keys, np.nan) | {"Peak": np.inf, "PeakTime": np.inf}
                       for _ in range(model.D.size)]
            return _channel_result(results, shape)
        interpolate = not model.Ts
        y, t, yfinal = _model_samples(model, threshold)
    y, t, final, initial = _samples(y, t, yfinal, yinit, True)
    results = [_step_characteristics(y[(slice(None),) + i], t, final[i], initial[i],
                                     threshold, rise, interpolate) for i in np.ndindex(final.shape)]
    return _channel_result(results, final.shape)
