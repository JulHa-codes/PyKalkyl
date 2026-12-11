"""Dense linear time-invariant models and response calculations."""

from dataclasses import dataclass

import numpy as np

from .control import TransferFunction, _step_times, _vector, dcgain, tf
from .optimization import _finite_scalar


def _matrix(value, label, *, column=False):
    values = np.asarray(value)
    if values.ndim > 2 or values.dtype.kind not in "iufc":
        raise ValueError(f"{label} must be a numeric matrix")
    values = np.asarray(values, dtype=complex if np.iscomplexobj(values) else float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must contain finite values")
    if column and values.ndim < 2:
        return values.reshape(-1, 1)
    return np.atleast_2d(values)


@dataclass(frozen=True, slots=True, eq=False)
class StateSpace:
    """Explicit state-space matrices and sample time in seconds."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    Ts: float

    def __post_init__(self):
        a = _matrix(self.A, "A")
        b = _matrix(self.B, "B", column=True)
        c = _matrix(self.C, "C")
        d = _matrix(self.D, "D")
        if not a.size and not b.size and not c.size:
            a, b, c = np.empty((0, 0)), np.empty((0, d.shape[1])), np.empty((d.shape[0], 0))
        n = a.shape[0]
        if (a.shape != (n, n) or b.shape[0] != n or c.shape[1] != n
                or d.shape != (c.shape[0], b.shape[1]) or not d.size):
            raise ValueError("A, B, C and D must have compatible state, input and output dimensions")
        sample_time = _finite_scalar(self.Ts, "Ts")
        if sample_time < 0:
            raise ValueError("Ts must be zero (continuous) or a positive sample time")
        for name, value in zip(("A", "B", "C", "D"), (a, b, c, d)):
            owned = value.copy()
            owned.flags.writeable = False
            object.__setattr__(self, name, owned)
        object.__setattr__(self, "Ts", sample_time)


def ss(A, B=None, C=None, D=None, Ts=0):
    """Create a dense continuous or discrete state-space model.

    Supply A, B, C, D and optionally a positive sample time Ts in seconds.
    A single matrix denotes a static gain. A single tf model converts a proper
    continuous SISO transfer function to controller canonical form. Pass a
    flat B as a column and a flat C as a row.

    Example: sys = ss([[-1, 0], [0, -2]], [1, 1], [1, 1], 0)
    """
    if B is C is D is None:
        if Ts != 0:
            raise ValueError("Supply A, B, C, D for a discrete-time model")
        if isinstance(A, StateSpace):
            return A
        if isinstance(A, TransferFunction):
            numerator = np.asarray(A.numerator)
            denominator = np.asarray(A.denominator)
            if numerator.size > denominator.size:
                raise ValueError("State-space conversion requires a proper transfer function")
            order = denominator.size - 1
            if order == 0 or not np.any(numerator):
                return ss(numerator[-1] / denominator[0] if order == 0 else 0)
            coefficients = np.pad(numerator / denominator[0], (order + 1 - numerator.size, 0))
            a = np.eye(order, k=-1, dtype=np.result_type(numerator, denominator))
            a[0] = -denominator[1:] / denominator[0]
            b = np.eye(order, 1)
            c = coefficients[1:] + coefficients[0] * a[0]
            return StateSpace(a, b, c, coefficients[0], 0)
        return StateSpace([], [], [], A, 0)
    if B is None or C is None or D is None:
        raise ValueError("Supply all four state-space matrices")
    return StateSpace(A, B, C, D, Ts)


def zpk(z, p, k):
    """Create a continuous-time SISO tf model from zeros, poles and scalar gain.

    Empty vectors denote no zeros or poles. Coefficients are generated in
    descending powers. The returned transfer function works with pole, zero
    and the other continuous SISO tf commands.

    Example: sys = zpk([-2], [-1, -3], 4)
    """
    zeros = _vector(z, "Zeros", allow_empty=True)
    poles = _vector(p, "Poles", allow_empty=True)
    gain = _vector(k, "Gain")
    if gain.size != 1 or not all(np.all(np.isfinite(v)) for v in (zeros, poles, gain)):
        raise ValueError("Supply finite zeros and poles and one finite gain")
    return tf(gain[0] * np.poly(zeros), np.poly(poles))


def _state(sys):
    if not isinstance(sys, (TransferFunction, StateSpace)):
        raise TypeError("Supply a model created with tf, zpk, ss or c2d")
    return ss(sys)


def c2d(sys, Ts, method="zoh"):
    """Discretize a proper continuous tf or ss model and return a state-space model.

    Ts is a positive sample time in seconds. Supported methods are 'zoh'
    (zero-order hold), 'foh' (first-order hold), and 'tustin' (bilinear).

    Example: sd = c2d(tf(1, [1, 1]), 0.1)
    """
    from scipy.signal import cont2discrete

    model = _state(sys)
    dt = _finite_scalar(Ts, "Ts")
    if model.Ts or dt <= 0:
        raise ValueError("c2d requires a continuous model and a positive sample time")
    if method not in ("zoh", "foh", "tustin"):
        raise ValueError("c2d method must be 'zoh', 'foh' or 'tustin'")
    if not model.A.size:
        return StateSpace(model.A, model.B, model.C, model.D, dt)
    mapped = "bilinear" if method == "tustin" else method
    return StateSpace(*cont2discrete((model.A, model.B, model.C, model.D), dt, method=mapped))


def _poles(sys):
    if isinstance(sys, TransferFunction):
        return np.roots(sys.denominator)
    return np.linalg.eigvals(_state(sys).A)


def isstable(sys):
    """Test whether all continuous poles are in the open left half-plane.

    For a discrete system, test whether all poles are inside the open unit disk.
    A static gain is stable. Accepts models created by tf, zpk, ss and c2d.

    Example: isstable(tf(1, [1, 2, 1]))
    """
    roots = _poles(sys)
    if isinstance(sys, StateSpace) and sys.Ts:
        return bool(np.all(np.abs(roots) < 1))
    return bool(np.all(roots.real < 0))


def ctrb(A, B=None):
    """Build the controllability matrix [B, A B, ..., A^(n-1) B].

    Supply A and B or a state-space model. A flat B represents a single input.

    Example: ctrb([[0, 1], [0, 0]], [0, 1])
    """
    if B is None:
        model = _state(A)
        A, B = model.A, model.B
    a, b = _matrix(A, "A"), _matrix(B, "B", column=True)
    n = a.shape[0]
    if a.shape != (n, n) or b.shape[0] != n:
        raise ValueError("A must be square with one row per row of B")
    result = np.empty((n, n * b.shape[1]), dtype=np.result_type(a, b))
    block = b
    for i in range(0, result.shape[1], b.shape[1] or 1):
        result[:, i:i + b.shape[1]] = block
        if i + b.shape[1] < result.shape[1]:
            block = a @ block
    return result


def obsv(A, C=None):
    """Stack C, C A, ..., C A^(n-1) into the observability matrix.

    Supply A and C or a state-space model. A flat C represents a single output.

    Example: obsv([[0, 1], [0, 0]], [1, 0])
    """
    if C is None:
        model = _state(A)
        A, C = model.A, model.C
    return ctrb(_matrix(A, "A").T, _matrix(C, "C").T).T


def _frequency_grid(sys):
    roots = _poles(sys)
    scales = np.abs(roots)
    if isinstance(sys, StateSpace) and sys.Ts:
        upper = np.pi / sys.Ts
        return np.geomspace(upper / 1000, upper, 100)
    if np.any(scales > 0):
        positive = scales[scales > 0]
        lower = max(positive.min() / 10, np.finfo(float).tiny)
        upper = min(positive.max(), np.finfo(float).max / 10) * 10
        return np.geomspace(lower, upper, 100)
    return np.geomspace(0.1, 10, 100)


def freqresp(sys, w=None, units="rad/s"):
    """Return (H, wout) for a dense state-space or continuous tf model.

    H has shape (outputs, inputs, frequencies). Real w accepts rad/s, rad/TimeUnit,
    Hz, cycles/TimeUnit, kHz, MHz, GHz or rpm. Returned wout is a rad/s column.
    Omit w for an automatic grid. Nonreal complex arrays give s or z points
    directly. A singular state-space evaluation raises a linear-algebra error.

    Example: H, w = freqresp(tf(1, [1, 1]), [0, 1, 10])
    """
    if not isinstance(sys, (TransferFunction, StateSpace)):
        raise TypeError("Supply a model created with tf, zpk, ss or c2d")
    scales = {"rad/s": 1, "rad/TimeUnit": 1, "Hz": 2 * np.pi,
              "cycles/TimeUnit": 2 * np.pi, "kHz": 2e3 * np.pi,
              "MHz": 2e6 * np.pi, "GHz": 2e9 * np.pi, "rpm": np.pi / 30}
    if not isinstance(units, str) or units not in scales:
        raise ValueError("Unsupported frequency unit")
    dt = sys.Ts if isinstance(sys, StateSpace) else 0
    if w is None:
        frequencies = _frequency_grid(sys)
        points = np.exp(1j * dt * frequencies) if dt else 1j * frequencies
    else:
        samples = _vector(w, "Frequencies")
        if not np.all(np.isfinite(samples)):
            raise ValueError("Frequencies must be finite")
        if np.any(samples.imag != 0):
            points = samples.astype(complex)
            with np.errstate(divide="ignore", invalid="ignore"):
                frequencies = np.log(points) / (1j * dt) if dt else points / 1j
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                frequencies = samples.real.astype(float) * scales[units]
                points = np.exp(1j * (dt * frequencies)) if dt else 1j * frequencies
            if not np.all(np.isfinite(points)):
                raise ValueError("Frequency is out of range after unit conversion")
    if isinstance(sys, TransferFunction):
        with np.errstate(divide="ignore", invalid="ignore"):
            h = np.polyval(sys.numerator, points) / np.polyval(sys.denominator, points)
        if np.any(points == 0):
            h[points == 0] = dcgain(sys)
        return h.reshape(1, 1, -1), frequencies.reshape(-1, 1)

    if sys.A.size:
        resolvent = points[:, None, None] * np.eye(sys.A.shape[0]) - sys.A
        h = sys.C @ np.linalg.solve(resolvent, np.broadcast_to(sys.B, resolvent.shape[:1] + sys.B.shape))
        h += sys.D
    else:
        h = np.broadcast_to(sys.D.astype(complex), (len(points), *sys.D.shape)).copy()
    return np.moveaxis(h, 0, -1), frequencies.reshape(-1, 1)


def bode(sys, w=None):
    """Return (magnitude, phase, w) for a dense state-space or continuous tf model.

    Magnitudes are absolute ratios and phase is unwrapped in degrees along
    the supplied real frequency grid in rad/s. The two response arrays have
    shape (outputs, inputs, frequencies). Results are numerical plot data.

    Example: mag, phase, w = bode(tf(1, [1, 1]), [0.1, 1, 10])
    """
    if w is not None:
        w = _vector(w, "Frequencies", kinds="iuf")
    response, frequencies = freqresp(sys, w)
    return np.abs(response), np.rad2deg(np.unwrap(np.angle(response), axis=-1)), frequencies


def _response_times(sys, t):
    if not sys.Ts:
        times = _step_times(t)
        if times is not None:
            return times
        decay = np.abs(_poles(sys).real)
        positive = decay[decay > 0]
        end = 7 / positive.min() if positive.size else 7
        return np.linspace(0, end, 100)
    if t is None or not np.size(t):
        return sys.Ts * np.arange(100)
    values = _vector(t, "Time", kinds="iuf").astype(float)
    if values.size <= 2:
        start = 0 if values.size == 1 else values[0]
        steps = (values[-1] - start) / sys.Ts
        if not np.isfinite(steps) or steps < 0:
            raise ValueError("Time must specify a finite nondecreasing interval")
        return start + sys.Ts * np.arange(int(np.nextafter(steps, np.inf)) + 1)
    _uniform_time(values, sys.Ts)
    return values


def _uniform_time(t, period=0):
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Time values must be finite and strictly increasing")
    if t.size < 2:
        return
    interval = period or (t[-1] - t[0]) / (t.size - 1)
    with np.errstate(over="ignore", invalid="ignore"):
        steps = np.diff(t)
    tolerance = 8 * np.finfo(float).eps * max(abs(t[0]), abs(t[-1]))
    if not np.isfinite(interval) or not np.allclose(steps, interval, rtol=1e-7, atol=tolerance):
        raise ValueError("Time grid must be evenly spaced and match Ts for a discrete model")


def impulse(sys, t=None):
    """Return (y, t) for one unit-area impulse per input of a proper tf or ss model.

    Time is an evenly spaced vector, an end time, or a start/end interval.
    The impulse is applied at the first sample. Continuous responses omit
    the instantaneous feedthrough impulse. Discrete impulses have height
    1/Ts. SISO output is a column. Other outputs have shape (time, outputs, inputs).

    Example: y, t = impulse(tf(1, [1, 1]), linspace(0, 3, 31))
    """
    from scipy.linalg import expm

    model = _state(sys)
    times = _response_times(model, t)
    dtype = np.result_type(model.A, model.B, model.C, model.D)
    response = np.zeros((len(times), *model.D.shape), dtype=dtype)
    if model.Ts:
        response[0] = model.D / model.Ts
        state = model.B / model.Ts
        first = 1
        transition = model.A
    else:
        state = model.B
        first = 0
        transition = expm(model.A * (times[-1] - times[0]) / max(times.size - 1, 1))
    for index in range(first, times.size):
        response[index] = model.C @ state
        if index + 1 < times.size:
            state = transition @ state
    if model.D.shape == (1, 1):
        response = response[:, :, 0]
    return response, times.reshape(-1, 1)


def lsim(sys, u, t, x0=None, method="foh", *, return_state=False):
    """Simulate a proper tf or ss model for one input row per sample time.

    Supply evenly spaced times and optional x0 at the first time. Use
    'foh' (linear interpolation, default) or 'zoh' (constant between samples)
    for continuous models. Discrete models use their sample time Ts.
    Return (y, t), or (y, t, x) with return_state=True.

    Example: y, t = lsim(tf(1, [1, 1]), ones(11, 1), linspace(0, 1, 11))
    """
    from scipy.signal import lsim as simulate

    model = _state(sys)
    if method not in ("zoh", "foh"):
        raise ValueError("lsim method must be 'foh' or 'zoh'")
    if not isinstance(return_state, (bool, np.bool_)):
        raise ValueError("return_state must be boolean")
    times = _vector(t, "Time", kinds="iuf").astype(float)
    _uniform_time(times, model.Ts)
    if model.B.shape[1] == 1:
        u = _vector(u, "Input signal")
    inputs = _matrix(u, "Input signal", column=True)
    if inputs.shape != (times.size, model.D.shape[1]):
        raise ValueError("Supply one input row per time and one column per input channel")
    n = model.A.shape[0]
    initial = np.zeros(n) if x0 is None else _vector(x0, "Initial state", allow_empty=True)
    if initial.size != n or not np.all(np.isfinite(initial)):
        raise ValueError("Supply one finite initial value per state")
    dtype = np.result_type(model.A, model.B, model.C, model.D, inputs, initial)
    if not n:
        states = np.empty((times.size, 0), dtype=dtype)
        outputs = inputs @ model.D.T
    elif model.Ts:
        states = np.empty((times.size, n), dtype=dtype)
        states[0] = initial
        for index in range(1, times.size):
            states[index] = model.A @ states[index - 1] + model.B @ inputs[index - 1]
        outputs = states @ model.C.T + inputs @ model.D.T
    else:
        matrices = tuple(value.astype(dtype) for value in (model.A, model.B, model.C, model.D))
        elapsed = np.linspace(0, times[-1] - times[0], times.size)
        _, outputs, states = simulate(matrices, inputs, elapsed, X0=initial, interp=method == "foh")
        states = np.asarray(states).reshape(times.size, n)
        outputs = np.asarray(outputs).reshape(times.size, model.D.shape[0])
    result = outputs, times.reshape(-1, 1)
    return (*result, states) if return_state else result
