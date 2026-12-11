"""Audio conversion, Fourier grids, nonuniform transforms and vector fields."""

from math import prod

import numpy as np
from scipy import interpolate

from .array_tools import _entries
from .catalog import _integer, _working_array
from .numeric_sets_m27 import _broadcast, _real_scalar
from .statistical_learning import _outputs


def lin2mu(y):
    """Encode finite linear amplitudes in [-1, 1] as G.711 mu-law byte codes.

    Example: lin2mu([-1, -0.25, 0, 0.25, 1])
    """
    value = np.asarray(y)
    if value.dtype.kind not in "buif" or not np.all(np.isfinite(value) & (np.abs(value) <= 1)):
        raise ValueError("Real amplitudes in [-1,1] is required")
    pcm = np.minimum(np.floor(np.abs(value) * 8192).astype(int) + 33, 8191)
    exponent = np.frexp(pcm)[1] - 6
    mantissa = (pcm >> (exponent + 1)) & 15
    code = exponent * 16 + mantissa + np.where(value < 0, 128, 0)
    return (255 - code).astype(float)[()]


def mu2lin(mu):
    """Decode G.711 mu-law byte codes into double-precision amplitudes.

    Example: mu2lin([0, 127, 128, 255])
    """
    value = np.asarray(mu)
    if value.dtype.kind not in "buif" or not np.all(np.isfinite(value) & (value >= 0) & (value <= 255) & (value == np.trunc(value))):
        raise ValueError("Integer codes from 0 to 255 is required")
    code = 255 - value.astype(int)
    magnitude = (((code & 15) * 2 + 33) << ((code >> 4) & 7)) - 33
    return (np.where(code & 128, -magnitude, magnitude) / 8192)[()]


def freqspace(size, flag=None, *, nargout=1):
    """Construct normalized FFT frequency bins or two gridded frequency axes.

    Use 'whole' for the complete one-dimensional range, or 'meshgrid' for grids.

    Example: freqspace([3, 5], "meshgrid", nargout=2)
    """
    values = _entries(size, "size")
    if values.size not in (1, 2):
        raise ValueError("Size must contain one or two positive lengths")
    shape = tuple(_integer(v, 1, "frequency length") for v in values)
    if flag == "whole" and len(shape) == 1 and nargout == 1:
        return 2.0 * np.arange(shape[0]) / shape[0]
    if flag is None and nargout == 1 and len(shape) == 1:
        return 2.0 * np.arange(shape[0]//2 + 1) / shape[0]
    if flag not in (None, "meshgrid") or nargout not in (1, 2):
        raise ValueError("Choose normalized frequency vectors, 'whole', or a meshgrid")
    nrow, ncol = shape if len(shape) == 2 else (shape[0], shape[0])
    x, y = (2 * np.fft.fftshift(np.fft.fftfreq(n)) for n in (ncol, nrow))
    if flag == "meshgrid":
        x, y = np.meshgrid(x, y)
    return _outputs(nargout, x, y)


def _coordinate_vector(value, count, name):
    result = _entries(value, name)
    if result.dtype.kind not in "buif" or (count is not None and result.size != count) or not np.isfinite(result).all():
        raise ValueError(f"Invalid real {name} coordinates")
    return result.astype(float)


def nufft(x, t=None, f=None, dim=None):
    """Evaluate the nonuniform Fourier sum along a one-based dimension.

    Specify sample times and optionally output frequencies. The direct
    nonuniform sum is exact to floating-point roundoff and uses bounded blocks.

    Example: nufft([1, 2, 3], [0, 0.4, 1.3], [0, 0.5, 1])
    """
    from .catalog import fft

    if t is None and f is None:
        return fft(x, dim=dim)
    original, values, axis = _working_array(x, dim)
    if values.dtype.kind not in "buifc" or not np.isfinite(values).all():
        raise ValueError("Finite numeric data is required")
    if axis >= values.ndim:
        values = values.reshape(values.shape + (1,) * (axis + 1 - values.ndim))
    moved = np.moveaxis(values, axis, 0)
    n = moved.shape[0]
    times = np.arange(n, dtype=float) if t is None else _coordinate_vector(t, n, "sample")
    freq = np.arange(n) / max(n, 1) if f is None else _coordinate_vector(f, None, "frequency")
    coefficients = moved.reshape(n, prod(moved.shape[1:]))
    out = np.empty((len(freq), coefficients.shape[1]), dtype=np.result_type(values, complex))
    chunk = max(1, 262144 // max(n, 1))
    for start in range(0, len(freq), chunk):
        indices = slice(start, start + chunk)
        out[indices] = np.exp(-2j * np.pi * np.outer(freq[indices], times)) @ coefficients
    restored = np.moveaxis(out.reshape((len(freq), *moved.shape[1:])), 0, axis)
    if original.ndim < 2 and restored.ndim == 2 and restored.shape[0] == 1:
        return restored.ravel()
    return restored


def nufftn(x, t=None, f=None):
    """Evaluate an N-D nonuniform Fourier sum at coordinate rows.

    Give one row of sample coordinates per coefficient in column-major
    order and one row per requested frequency. Omit both for an ordinary FFT.

    Example: nufftn([[1, 2], [3, 4]], [[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 0], [0.5, 0]])
    """
    from .fourier_m23 import fftn

    data = np.asarray(x)
    if t is None and f is None:
        return fftn(data)
    if data.dtype.kind not in "buifc" or not np.isfinite(data).all():
        raise ValueError("Finite numeric data is required")
    if t is None:
        data = np.atleast_1d(data)
        t = np.column_stack([grid.ravel(order="F") for grid in np.indices(data.shape)])
    coords = np.asarray(t)
    if coords.ndim == 1:
        coords = coords[:, None]
    if coords.ndim != 2 or coords.shape[0] != data.size or coords.dtype.kind not in "buif" or not np.isfinite(coords).all():
        raise ValueError("Sample coordinates must contain one finite real row per coefficient")
    grid = f is None
    if grid:
        if coords.shape[1] != data.ndim:
            raise ValueError("Supply explicit frequencies when coordinate rank differs from array rank")
        mesh = np.meshgrid(*(np.arange(n)/max(n, 1) for n in data.shape), indexing="ij")
        f = np.column_stack([axis.ravel(order="F") for axis in mesh])
    frequencies = np.asarray(f)
    if frequencies.ndim == 1:
        frequencies = frequencies[:, None]
    if frequencies.ndim != 2 or frequencies.shape[1] != coords.shape[1] or frequencies.dtype.kind not in "buif" or not np.isfinite(frequencies).all():
        raise ValueError("Frequency coordinates must have the same rank as sample coordinates")
    values = data.ravel(order="F")
    out = np.empty(len(frequencies), dtype=np.result_type(data, complex))
    chunk = max(1, 262144 // max(len(coords), 1))
    for start in range(0, len(frequencies), chunk):
        indices = slice(start, start + chunk)
        out[indices] = np.exp(-2j * np.pi * (frequencies[indices].astype(float) @ coords.T)) @ values
    return out.reshape(data.shape, order="F") if grid else out[:, None]


def idealfilter(tsin, interval, filtertype, ind=None):
    """Filter uniformly sampled timeseries channels by an exact FFT band mask.

    The timeseries dictionary contains increasing seconds in Time and samples
    along the first axis of Data. Choose pass or notch and optional 1-based channel IDs.

    Example: idealfilter({"Time": [0, 0.25, 0.5, 0.75], "Data": [0, 1, 0, -1]}, [0.5, 1.5], "pass")
    """
    if not isinstance(tsin, dict) or not {"Time", "Data"} <= tsin.keys():
        raise ValueError("Supply a timeseries structure with Time and Data")
    values = np.asarray(tsin["Data"])
    if values.ndim not in (1, 2) or values.dtype.kind not in "buifc" or not np.isfinite(values).all():
        raise ValueError("Data must be a finite vector or matrix of sample rows")
    time = _coordinate_vector(tsin["Time"], values.shape[0], "time")
    gap = np.diff(time)
    if not gap.size or np.any(gap <= 0) or not np.allclose(gap, gap[0], rtol=1e-8, atol=0):
        raise ValueError("Time samples must be uniformly spaced and increasing")
    bands = np.atleast_2d(np.asarray(interval, dtype=float))
    if bands.ndim != 2 or bands.shape[1] != 2 or not np.all(np.isfinite(bands) & (bands >= 0)) or np.any(bands[:, 0] > bands[:, 1]):
        raise ValueError("Interval must contain ordered pairs of nonnegative frequencies")
    freq = np.abs(np.fft.fftfreq(len(time), gap[0]))
    passes = np.any((freq[:, None] >= bands[:, 0]) & (freq[:, None] <= bands[:, 1]), axis=1)
    if filtertype == "notch":
        passes = ~passes
    elif filtertype != "pass":
        raise ValueError("Choose pass or notch filtering")
    output = values.reshape(len(time), -1).astype(np.result_type(values, float), copy=True)
    channels = np.arange(output.shape[1]) if ind is None else np.array([_integer(k, 1, "channel index") - 1 for k in _entries(ind, "indices")], dtype=int)
    if np.any(channels >= output.shape[1]):
        raise ValueError("Channel index exceeds the data width")
    transformed = np.fft.fft(output[:, channels], axis=0)
    samples = np.fft.ifft(transformed * passes[:, None], axis=0)
    output[:, channels] = samples if np.iscomplexobj(values) else samples.real
    return {**tsin, "Time": time, "Data": output.reshape(values.shape)}


def stream2(*args):
    """Trace 2-D streamlines by midpoint integration on a rectangular vector grid.

    Use U,V and seed coordinates, or include meshgrid X,Y. Optional
    [step,maxvert] controls the step size and number of returned vertices.

    Example: stream2([[1,1,1],[1,1,1],[1,1,1]], [[0,0,0],[0,0,0],[0,0,0]], [1], [2], [0.5, 8])
    """
    if len(args) not in (4, 5, 6, 7):
        raise ValueError("Supply fields, seed coordinates and optional grid or tracing options")
    given = len(args) >= 6
    u, v, start_x, start_y = args[2:6] if given else args[:4]
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if u.ndim != 2 or u.shape != v.shape or any(k < 2 for k in u.shape):
        raise ValueError("Velocity fields must be equally sized 2-D arrays")
    if given:
        x, y = (np.asarray(a, dtype=float) for a in args[:2])
        if x.shape != u.shape or y.shape != u.shape or np.any(x != x[:1]) or np.any(y != y[:, :1]):
            raise ValueError("X and Y must be rectangular meshgrid coordinates")
        x, y = x[0], y[:, 0]
    else:
        x, y = np.arange(1., u.shape[1] + 1), np.arange(1., u.shape[0] + 1)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("Grid coordinates must be finite and strictly increasing")
    step, maximum = .1, 10000
    if len(args) in (5, 7):
        settings = _entries(args[-1], "options")
        if settings.size not in (1, 2):
            raise ValueError("Options must contain step or [step,maxvert]")
        step = _real_scalar(settings[0], "step")
        if settings.size == 2:
            maximum = _integer(settings[1], 1, "maximum vertices")
    if step <= 0:
        raise ValueError("Step must be positive")
    field = interpolate.RegularGridInterpolator((y, x), np.stack((u, v), axis=-1), bounds_error=False, fill_value=np.nan)
    sx, sy = _broadcast(start_x, start_y)
    result = []
    for px, py in zip(sx.ravel(order="F"), sy.ravel(order="F")):
        position = np.array([px, py], dtype=float)
        curve = []
        for _ in range(maximum):
            if not np.isfinite(position).all() or not (x[0] <= position[0] <= x[-1] and y[0] <= position[1] <= y[-1]):
                break
            curve.append(position)
            now = field(position[::-1])[0]
            norm = np.linalg.norm(now)
            if not np.isfinite(norm) or norm == 0:
                break
            mid = position + step * now / (2 * norm)
            tangent = field(mid[::-1])[0]
            speed = np.linalg.norm(tangent)
            if not np.isfinite(speed) or speed == 0:
                break
            position = position + step * tangent / speed
        result.append(np.asarray(curve).reshape(-1, 2))
    return result
