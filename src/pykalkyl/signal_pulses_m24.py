"""Pulse synthesis and measurement for dense sampled waveforms."""

import numpy as np
from scipy import interpolate

from .array_tools import _array, ndims
from .catalog import _integer
from .convolution_m23 import conv2
from .noise import _real_scalar
from .signal_matrix_transforms import rectpuls, tripuls
from .signal_response import _response_filter
from .signal_transforms import gauspuls


def _vector(values, label):
    values = np.asarray(values)
    if (not values.size or values.ndim > 2 or values.ndim == 2 and 1 not in values.shape
            or values.dtype.kind not in "biuf" or not np.isfinite(values).all()):
        raise ValueError(f"{label} must be a nonempty real finite vector")
    return values.astype(float, copy=False).ravel()


def filter2(H, X, shape="same"):
    """Apply a 2-D correlation kernel without conjugation, with zero padding.

    Example: filter2([[1, 0, -1]], [[1, 2, 3], [4, 5, 6]], "valid")
    """
    if ndims(H) != 2:
        raise ValueError("Filter kernel must be two-dimensional")
    kernel = _array(H)
    return conv2(X, kernel.reshape(kernel.shape[:2])[::-1, ::-1], shape=str(shape).lower())


def isfir(d, a=None):
    """Identify a finite impulse response from a numerator and denominator or filter pair.

    A coefficient vector represents an FIR numerator. A dictionary with b and a,
    a pair of coefficient vectors, or a matrix of second-order sections can
    describe a complete digital filter.

    Example: isfir(([0.25, 0.5, 0.25], [1]))
    """
    if isinstance(d, dict) and a is None:
        if "b" not in d or "a" not in d:
            raise ValueError("Digital filter dictionary requires b and a")
        d, a = d["b"], d["a"]
    elif a is None and isinstance(d, (list, tuple)) and len(d) == 2 and np.ndim(d[0]) and np.ndim(d[1]):
        d, a = d
    num, den = _response_filter(d, a)
    if den is None:
        return bool(np.all(num[:, 4:] == 0))
    return bool(np.all(den[1:] == 0))


def pulstran(t, d, func, fs=None, *parameters, intfunc="linear"):
    """Sum delayed, weighted analytic pulses or interpolated prototype samples.

    Supply rectpuls, tripuls, or gauspuls by name, or a numeric prototype
    starting at zero. For a named pulse all positional arguments following
    the name are pulse parameters. Set the sample rate for numeric prototypes.

    Example: pulstran([0, 0.5, 1, 1.5, 2], [[0, 1], [1, 2]], [0, 1, 0], 2)
    """
    time = _vector(t, "Time values")
    delays = np.asarray(d)
    if delays.ndim == 2 and delays.shape[1] == 2 and delays.shape[0] != 1:
        offsets, amplitudes = (_vector(delays[:, i], "Delays and gains") for i in range(2))
    else:
        offsets = _vector(delays, "Delays")
        amplitudes = np.ones(len(offsets))
    modes = {"linear", "nearest", "next", "previous", "pchip", "spline", "makima"}
    functions = {"rectpuls": rectpuls, "tripuls": tripuls, "gauspuls": gauspuls}
    if isinstance(func, str):
        name = func.lower()
        if name not in functions:
            raise ValueError("Supported named pulses are rectpuls, tripuls and gauspuls")
        params = () if fs is None else (fs, *parameters)
        evaluate = lambda times: functions[name](times, *params)
    elif callable(func):
        params = () if fs is None else (fs, *parameters)
        evaluate = lambda times: func(times, *params)
    else:
        if isinstance(fs, str):
            fs, intfunc = 1, fs
        if parameters:
            if len(parameters) != 1 or not isinstance(parameters[0], str):
                raise ValueError("Specify one interpolation method")
            intfunc = parameters[0]
        method = str(intfunc).lower()
        if method not in modes:
            raise ValueError(f"Interpolation method must be one of {sorted(modes)}")
        rate = _real_scalar(1 if fs is None else fs, "Prototype sample rate")
        if rate <= 0:
            raise ValueError("Prototype sample rate must be positive")
        pulse = _vector(func, "Pulse prototype")
        grid = np.arange(len(pulse)) / rate
        if len(pulse) == 1:
            evaluate = lambda times: np.where(times == 0, pulse[0], 0)
        elif method == "pchip":
            evaluate = interpolate.PchipInterpolator(grid, pulse, extrapolate=False)
        elif method == "spline":
            evaluate = interpolate.CubicSpline(grid, pulse, extrapolate=False)
        elif method == "makima":
            evaluate = interpolate.Akima1DInterpolator(grid, pulse, method="makima", extrapolate=False)
        else:
            kind = "nearest-up" if method == "nearest" else method
            evaluate = interpolate.interp1d(grid, pulse, kind=kind, bounds_error=False, fill_value=0)
        analytic = evaluate
        evaluate = lambda times: np.nan_to_num(analytic(times), nan=0)
    values = sum(a * np.asarray(evaluate(time - shift)) for shift, a in zip(offsets, amplitudes))
    return values.reshape(np.shape(t))


def statelevels(x, nbins=100, method="mode", bounds=None, *, nargout=1):
    """Estimate the low and high waveform levels from histogram modes or means.

    Example: statelevels([0, 0, 1, 1, 0, 1], 10, "mode", nargout=3)
    """
    data = _vector(x, "Waveform")
    size = _integer(nbins, 1, "Number of bins")
    output = _integer(nargout, 1, "Output count")
    method = str(method).lower()
    if output > 3 or method not in {"mode", "mean"}:
        raise ValueError("Use method mode or mean and one to three outputs")
    limits = (np.min(data), np.max(data)) if bounds is None else _vector(bounds, "Bounds")
    if len(limits) != 2 or limits[0] > limits[1] or bounds is not None and limits[0] == limits[1]:
        raise ValueError("Histogram bounds must be an increasing pair")
    if limits[0] == limits[1]:
        count = np.zeros(size, dtype=int)
        count[size // 2] = len(data)
        centers = np.full(size, limits[0])
        levels = np.repeat(limits[0], 2)
    else:
        count, edges = np.histogram(data, bins=size, range=limits)
        centers = (edges[:-1] + edges[1:]) / 2
        occupied = np.flatnonzero(count)
        if not occupied.size:
            raise ValueError("No waveform samples are within the histogram bounds")
        first, last = occupied[[0, -1]]
        cut = (first + last) // 2
        low = slice(first, cut + 1)
        high = slice(min(cut + 1, last), last + 1)
        if method == "mode":
            levels = np.array([centers[span][np.argmax(count[span])] for span in (low, high)])
        else:
            levels = np.array([np.average(centers[span], weights=count[span]) for span in (low, high)])
    outputs = (levels, count[:, None], centers[:, None])
    return levels if output == 1 else outputs[:output]


def _transitions(x, sample, levels, tolerance):
    x = _vector(x, "Waveform")
    if sample is None:
        t = np.arange(len(x), dtype=float)
    elif np.ndim(sample) == 0:
        rate = _real_scalar(sample, "Sample rate")
        if rate <= 0:
            raise ValueError("Sample rate must be positive")
        t = np.arange(len(x)) / rate
    else:
        t = _vector(sample, "Sample instants")
        if len(t) != len(x) or np.any(np.diff(t) <= 0):
            raise ValueError("Sample instants must be strictly increasing and match the waveform")
    values = statelevels(x) if levels is None else _vector(levels, "State levels")
    if len(values) != 2 or values[1] < values[0] or levels is not None and values[1] == values[0]:
        raise ValueError("State levels must be an increasing pair")
    fraction = _real_scalar(tolerance, "Tolerance") / 100
    if not 0 <= fraction < 0.5:
        raise ValueError("Tolerance must be between zero inclusive and 50 percent exclusive")
    if values[0] == values[1]:
        return x, t, values, []
    low, high = values + (values[1] - values[0]) * np.array([fraction, -fraction])
    states = np.where(x <= low, -1, np.where(x >= high, 1, 0))
    stable = np.flatnonzero(states)
    switches = np.flatnonzero(np.diff(states[stable]) != 0)
    changes = [(stable[i], stable[i + 1], int(states[stable[i + 1]])) for i in switches]
    return x, t, values, changes


def _reference(levels, percent):
    return levels[0] + (levels[1] - levels[0]) * np.asarray(percent) / 100


def _cross(x, t, first, last, direction, level):
    segment = x[first:last + 1]
    upper = direction * (segment - level) >= 0
    hits = np.flatnonzero(~upper[:-1] & upper[1:])
    if not hits.size:
        distances = np.abs(segment - level)
        return t[first + int(np.argmin(distances))]
    idx = first + hits[-1]
    return t[idx] + (t[idx + 1] - t[idx]) * (level - x[idx]) / (x[idx + 1] - x[idx])


def _percent_pair(values):
    percent = _vector(values, "Reference percentages")
    if len(percent) != 2 or not 0 <= percent[0] < percent[1] <= 100:
        raise ValueError("Reference percentages must form an increasing pair in [0, 100]")
    return percent


def _edge_times(x, sample, states, tolerance, percents, direction):
    x, time, states, changes = _transitions(x, sample, states, tolerance)
    low, high = _reference(states, _percent_pair(percents))
    intervals = [(_cross(x, time, first, last, sign, low),
                  _cross(x, time, first, last, sign, high))
                 for first, last, sign in changes if not direction or sign == direction]
    times = np.asarray(intervals, dtype=float).reshape(-1, 2)
    return times[:, 0], times[:, 1], low, high


def _duration_outputs(low_times, high_times, low, high, direction, nargout):
    differences = high_times - low_times
    result = (high - low) / differences if direction == 0 else direction * differences
    outputs = (result, low_times, high_times, float(low), float(high))
    count = _integer(nargout, 1, "Output count")
    if count > len(outputs):
        raise ValueError("More outputs were requested than this command returns")
    return outputs[0] if count == 1 else outputs[:count]


def risetime(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, PercentReferenceLevels=(10, 90), nargout=1):
    """Measure positive-going transition durations with interpolated crossings.

    Example: risetime([0, 0, 0.5, 1, 1], 10, StateLevels=[0, 1], nargout=3)
    """
    edges = _edge_times(x, Fs_or_t, StateLevels, Tolerance, PercentReferenceLevels, 1)
    return _duration_outputs(*edges, 1, nargout)


def falltime(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, PercentReferenceLevels=(10, 90), nargout=1):
    """Measure negative-going transition durations with interpolated crossings.

    Example: falltime([1, 1, 0.5, 0, 0], 10, StateLevels=[0, 1], nargout=3)
    """
    edges = _edge_times(x, Fs_or_t, StateLevels, Tolerance, PercentReferenceLevels, -1)
    return _duration_outputs(*edges, -1, nargout)


def slewrate(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, PercentReferenceLevels=(10, 90), nargout=1):
    """Measure signed slopes between reference crossings on each transition.

    Example: slewrate([0, 0, 0.5, 1, 1, 0.5, 0], 10, StateLevels=[0, 1])
    """
    edges = _edge_times(x, Fs_or_t, StateLevels, Tolerance, PercentReferenceLevels, 0)
    return _duration_outputs(*edges, 0, nargout)


def _mid_transitions(x, sample, states, tolerance, percent):
    x, time, levels, changes = _transitions(x, sample, states, tolerance)
    percent = _real_scalar(percent, "Mid-reference percentage")
    if not 0 < percent < 100:
        raise ValueError("Mid-reference percentage must be between zero and 100")
    level = float(_reference(levels, percent))
    crossings = np.asarray([_cross(x, time, a, b, sign, level) for a, b, sign in changes])
    return crossings, np.asarray([sign for _, _, sign in changes]), level


def midcross(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, MidPercentReferenceLevel=50, nargout=1):
    """Find interpolated mid-reference crossings of full bilevel transitions.

    Example: midcross([0, 0, 1, 1, 0], 10, StateLevels=[0, 1], nargout=2)
    """
    times, _, level = _mid_transitions(x, Fs_or_t, StateLevels, Tolerance, MidPercentReferenceLevel)
    if nargout not in {1, 2}:
        raise ValueError("Request one or two outputs")
    return times if nargout == 1 else (times, level)


def _pulse_details(x, sample, states, tolerance, percent, polarity, metric, nargout):
    polarity = str(polarity).lower()
    if polarity not in ("positive", "negative"):
        raise ValueError("Polarity must be positive or negative")
    times, signs, level = _mid_transitions(x, sample, states, tolerance, percent)
    direction = 1 if polarity == "positive" else -1
    starts = np.flatnonzero(signs[:-1] == direction)
    if metric != "width":
        starts = starts[starts + 2 < times.size]
    initial, final = times[starts], times[starts + 1]
    width = final - initial
    if metric == "width":
        outputs = (width, initial, final, level)
    else:
        following = times[starts + 2]
        period = following - initial
        if metric == "period":
            result = period
        elif metric == "separation":
            result = following - final
        else:
            result = width / period
        outputs = (result, initial, final, following, level)
    count = _integer(nargout, 1, "Output count")
    if count > len(outputs):
        raise ValueError("More outputs were requested than this command returns")
    return outputs[0] if count == 1 else outputs[:count]


def pulsewidth(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, MidPercentReferenceLevel=50,
               Polarity="positive", nargout=1):
    """Measure widths of completed positive or negative pulses at the mid reference.

    Example: pulsewidth([0, 0, 1, 1, 0, 0], 10, StateLevels=[0, 1])
    """
    return _pulse_details(x, Fs_or_t, StateLevels, Tolerance, MidPercentReferenceLevel, Polarity, "width", nargout)


def pulseperiod(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, MidPercentReferenceLevel=50,
                Polarity="positive", nargout=1):
    """Measure periods between successive selected-polarity pulse starts.

    Example: pulseperiod([0, 1, 1, 0, 0, 1, 1, 0], 10, StateLevels=[0, 1])
    """
    return _pulse_details(x, Fs_or_t, StateLevels, Tolerance, MidPercentReferenceLevel, Polarity, "period", nargout)


def pulsesep(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, MidPercentReferenceLevel=50,
             Polarity="positive", nargout=1):
    """Measure pulse separation from each final crossing to the next initial crossing.

    Example: pulsesep([0, 1, 1, 0, 0, 1, 1, 0], 10, StateLevels=[0, 1])
    """
    return _pulse_details(x, Fs_or_t, StateLevels, Tolerance, MidPercentReferenceLevel, Polarity, "separation", nargout)


def dutycycle(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, MidPercentReferenceLevel=50,
              Polarity="positive", nargout=1):
    """Measure pulse width over period or multiply scalar width by repetition frequency.

    Example: dutycycle([0, 1, 1, 0, 0, 1, 1, 0], 10, StateLevels=[0, 1])
    """
    if np.ndim(x) == 0 and Fs_or_t is not None and np.ndim(Fs_or_t) == 0:
        width = _real_scalar(x, "Pulse width")
        rate = _real_scalar(Fs_or_t, "Repetition frequency")
        if width < 0 or rate <= 0 or width * rate > 1 or nargout != 1:
            raise ValueError("Scalar width and repetition frequency must give a duty cycle in [0, 1]")
        return width * rate
    return _pulse_details(x, Fs_or_t, StateLevels, Tolerance, MidPercentReferenceLevel, Polarity, "duty", nargout)


def _aberration(x, sample, states, tolerance, percent, region, seek, nargout, sense):
    x, time, levels, changes = _transitions(x, sample, states, tolerance)
    low, high = _reference(levels, _percent_pair(percent))
    seek = _real_scalar(seek, "Seek factor")
    region = str(region).lower()
    if region not in {"postshoot", "preshoot"} or seek < 0 or nargout not in {1, 2, 3}:
        raise ValueError("Specify a valid aberration region, seek factor and output count")
    post = region == "postshoot"
    deviations, peaks, instants = [], [], []
    for j, (first, last, direction) in enumerate(changes):
        duration = abs(_cross(x, time, first, last, direction, high) - _cross(x, time, first, last, direction, low))
        if post:
            stop = np.searchsorted(time, time[last] + duration * seek, side="right")
            stop = min(stop, changes[j + 1][0] + 1) if j + 1 < len(changes) else stop
            window = slice(last, stop)
        else:
            begin = np.searchsorted(time, time[first] - duration * seek, side="left")
            begin = max(begin, changes[j - 1][1]) if j > 0 else begin
            window = slice(begin, first + 1)
        state = direction if post else -direction
        baseline = levels[1] if state > 0 else levels[0]
        k = window.start + int(np.argmax(sense * x[window]))
        deviations.append(max(0., 100 * sense * (x[k] - baseline) / (levels[1] - levels[0])))
        peaks.append(x[k])
        instants.append(k + 1 if sample is None else time[k])
    outputs = tuple(np.asarray(v) for v in (deviations, peaks, instants))
    return outputs[0] if nargout == 1 else outputs[:nargout]


def overshoot(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, PercentReferenceLevels=(10, 90),
              Region="postshoot", SeekFactor=3, nargout=1):
    """Measure upward pretransition or posttransition aberration as a percentage.

    Example: overshoot([0, 0, 0.5, 1.2, 1, 1], StateLevels=[0, 1])
    """
    return _aberration(x, Fs_or_t, StateLevels, Tolerance, PercentReferenceLevels, Region, SeekFactor, nargout, 1)


def undershoot(x, Fs_or_t=None, *, StateLevels=None, Tolerance=2, PercentReferenceLevels=(10, 90),
               Region="postshoot", SeekFactor=3, nargout=1):
    """Measure downward pretransition or posttransition aberration as a percentage.

    Example: undershoot([0, 0, 0.5, 1, 0.8, 1, 1], StateLevels=[0, 1])
    """
    return _aberration(x, Fs_or_t, StateLevels, Tolerance, PercentReferenceLevels, Region, SeekFactor, nargout, -1)
