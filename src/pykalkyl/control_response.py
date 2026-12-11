"""Numerical frequency-domain analyses for dense control systems."""

import numpy as np

from .catalog import _integer
from .constrained_optimization import _count, _outputs
from .control import TransferFunction, _vector
from .control_models import _model
from .linear_systems import StateSpace, _poles, bode, freqresp
from .optimization import _finite_scalar
from .system_design import tf2zp, tfdata


def damp(sys, *, nargout=3):
    """Return natural frequencies, damping ratios and poles as columns.

    Discrete poles are mapped using log(z)/Ts. Results are ordered by
    increasing natural frequency.

    Example: wn, damping, poles = damp(tf(1, [1, 2, 9]))
    """
    count = _count(nargout, 3)
    p = _poles(_model(sys))
    equivalent = p
    if isinstance(sys, StateSpace) and sys.Ts:
        with np.errstate(divide="ignore", invalid="ignore"):
            equivalent = np.log(p.astype(complex)) / sys.Ts
    frequency = np.abs(equivalent)
    with np.errstate(divide="ignore", invalid="ignore"):
        damping = -equivalent.real / frequency
    damping = np.where(np.isneginf(equivalent.real), 1.0, damping)
    order = np.argsort(frequency, kind="stable")
    return _outputs(count, *(values[order, None] for values in (frequency, damping, p)))


def pzmap(sys):
    """Return (poles, zeros) as columns for a single-input/single-output model.

    The selected transfer path keeps common factors. Results are numeric data
    suitable for plotting on the complex plane.

    Example: p, z = pzmap(tf([1, 1], [1, 2, 3]))
    """
    z, p, _ = tf2zp(*tfdata(_model(sys), "v"))
    return p, z


def nichols(sys, w=None):
    """Return absolute magnitude, phase in degrees and radian frequencies.

    Magnitude and phase use (output, input, frequency) dimensions. Use
    20*log10(magnitude) to draw a Nichols chart.

    Example: magnitude, phase, w = nichols(tf(1, [1, 1]), [0.1, 1, 10])
    """
    return bode(sys, None if w is None or not np.size(w) else w)


def nyquist(sys, w=None):
    """Return real and imaginary frequency response arrays and their radian grid.

    The two response arrays have dimensions (output, input, frequency).

    Example: real, imag, w = nyquist(tf(1, [1, 1]), [0, 1])
    """
    response, frequencies = freqresp(sys, None if w is None or not np.size(w) else w)
    return response.real, response.imag, frequencies


def sigma(sys, w=None, kind=0):
    """Return singular values of a model frequency response and its radian grid.

    Singular values are sorted largest first within each frequency column.
    For square models, kind 1 uses inv(H), 2 uses I+H, and 3 uses I+inv(H).

    Example: values, w = sigma(ss([[2, 0], [0, 1]]), [0, 1])
    """
    choice = _integer(kind, 0, "Response type")
    response, frequencies = freqresp(sys, None if w is None or not np.size(w) else w)
    samples = np.moveaxis(response, -1, 0)
    if choice:
        if choice > 3 or response.shape[0] != response.shape[1]:
            raise ValueError("Response type must be 0, or 1 through 3 for square systems")
        if choice in (1, 3):
            samples = np.linalg.inv(samples)
        if choice in (2, 3):
            samples = samples + np.eye(samples.shape[-1])
    return np.linalg.svd(samples, compute_uv=False).T, frequencies


def _transfer_response(sys):
    b, a = (values.ravel() for values in tfdata(sys, "v"))
    dt = sys.Ts if isinstance(sys, StateSpace) else 0

    def evaluate(w):
        point = np.exp(1j * np.asarray(w) * dt) if dt else 1j * np.asarray(w)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.polyval(b, point) / np.polyval(a, point)

    if dt:
        upper = np.pi / dt
        samples = np.r_[0.0, np.geomspace(upper * 1e-8, upper, 8192)]
    else:
        scales = abs(np.r_[np.roots(b), np.roots(a)])
        scales = scales[scales > 0]
        lo, hi = (scales.min() * 1e-5, scales.max() * 1e5) if scales.size else (1e-5, 1e5)
        samples = np.r_[0.0, np.geomspace(max(lo, np.finfo(float).tiny), min(hi, np.finfo(float).max), 4096)]
    return evaluate, samples


def bandwidth(sys, dbdrop=-3):
    """Return the first SISO frequency where gain drops by dbdrop dB from DC.

    Checks the nonnegative frequency grid and refines a bracketed crossing.
    Returns infinity when no crossing is found. The frequency is rad/s.

    Example: w = bandwidth(tf(1, [1, 1]))
    """
    from scipy.optimize import brentq

    drop = _finite_scalar(dbdrop, "dbdrop")
    if drop >= 0:
        raise ValueError("dbdrop must be negative")
    evaluate, grid = _transfer_response(_model(sys))
    magnitude = np.abs(evaluate(grid))
    if not np.isfinite(magnitude[0]) or magnitude[0] == 0:
        return np.inf
    target = magnitude[0] * 10 ** (drop / 20)
    below = np.flatnonzero(magnitude < target)
    if not below.size:
        return np.inf
    stop = below[0]
    return float(brentq(lambda w: abs(evaluate(w)) - target, grid[stop - 1], grid[stop]))


def _crossings(values, target, grid):
    offsets = values - target
    found = []
    for i in range(len(grid) - 1):
        y0, y1 = offsets[i:i + 2]
        if not (np.isfinite(y0) and np.isfinite(y1)) or (y0 == y1 == 0):
            continue
        if y0 == 0 or y1 == 0 or np.signbit(y0) != np.signbit(y1):
            fraction = -y0 / (y1 - y0)
            point = grid[i] + fraction * (grid[i + 1] - grid[i])
            if not found or point != found[-1][0]:
                found.append((point, i))
    return found


def margin(sys_or_magnitude, phase=None, w=None):
    """Return (gain margin, phase margin, phase crossover, gain crossover).

    Supply a dense SISO model or vectors of absolute magnitude, phase in
    degrees and increasing rad/s. Among multiple crossings, choose the
    gain margin closest to one and the phase margin closest to zero.
    Model analysis samples a wide grid and refines bracketed crossings.

    Example: gain, phase, wg, wp = margin(tf(2, [1, 1]))
    """
    from scipy.optimize import brentq

    evaluate = None
    if phase is None and w is None:
        evaluate, grid = _transfer_response(_model(sys_or_magnitude))
        response = evaluate(grid)
        valid = np.isfinite(response)
        grid, response = grid[valid], response[valid]
        magnitude = np.abs(response)
        phases = np.rad2deg(np.unwrap(np.angle(response)))
    else:
        magnitude, phases, grid = (_vector(value, label, kinds="iuf")
                                   for value, label in ((sys_or_magnitude, "Magnitude"),
                                                        (phase, "Phase"), (w, "Frequency")))
        if (not len(grid) == len(phases) == len(magnitude) or len(grid) < 2
                or not all(np.isfinite(v).all() for v in (magnitude, phases, grid))
                or np.any(magnitude < 0) or np.any(grid < 0) or np.any(np.diff(grid) <= 0)):
            raise ValueError("Supply matching finite vectors and a strictly increasing nonnegative frequency grid")
        phases = np.rad2deg(np.unwrap(np.deg2rad(phases)))

    gain_candidates, phase_candidates = [], []
    if not len(grid):
        return np.inf, np.inf, np.nan, np.nan
    for sample, i in _crossings(magnitude, 1, grid):
        if evaluate is not None:
            sample = brentq(lambda v: abs(evaluate(v)) - 1, grid[i], grid[i + 1], xtol=1e-14)
            angle = np.angle(evaluate(sample), deg=True)
        else:
            angle = np.interp(sample, grid, phases)
        clearance = angle % 360 - 180
        phase_candidates.append((abs(clearance), clearance, sample))

    phase_min, phase_max = np.min(phases), np.max(phases)
    first, last = int(np.ceil((phase_min + 180) / 360)), int(np.floor((phase_max + 180) / 360))
    for crossing in range(first, last + 1):
        for sample, i in _crossings(phases, 360 * crossing - 180, grid):
            if evaluate is not None:
                left, right = evaluate(grid[i]), evaluate(grid[i + 1])
                if left.imag * right.imag <= 0:
                    sample = brentq(lambda v: evaluate(v).imag, grid[i], grid[i + 1], xtol=1e-14)
                value = abs(evaluate(sample))
            else:
                value = np.interp(sample, grid, magnitude)
            if value > 0:
                gain_candidates.append((abs(np.log(value)), 1 / value, sample))
    _, gm, wg = min(gain_candidates, default=(np.inf, np.inf, np.nan))
    _, pm, wp = min(phase_candidates, default=(np.inf, np.inf, np.nan))
    return gm, pm, wg, wp


def pade(T, N):
    """Approximate a nonnegative continuous delay with equal-order polynomials.

    Returns monic-denominator coefficient rows in descending powers of s.
    A zero delay or zero order returns unit gain.

    Example: num, den = pade(0.1, 3)
    """
    delay, degree = _finite_scalar(T, "T"), _integer(N, 0, "N")
    if delay < 0:
        raise ValueError("Delay must be nonnegative")
    if delay == 0 or degree == 0:
        return np.ones((1, 1)), np.ones((1, 1))
    coefficients = np.ones(degree + 1)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, degree + 1):
            coefficients[k] = coefficients[k - 1] * ((degree + k) / delay) * ((degree - k + 1) / k)
    if not np.isfinite(coefficients).all():
        raise ValueError("Delay and order exceed the representable coefficient range")
    numerator = coefficients * (-1.0) ** np.arange(degree, -1, -1)
    return numerator[None, :], coefficients[None, :]
