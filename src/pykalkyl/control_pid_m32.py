"""PID controller construction, parameter extraction and frequency-based tuning (M32)."""

import numpy as np

from .control import TransferFunction
from .control_models import pid
from .linear_systems import StateSpace, _state, freqresp, ss
from .optimization import _finite_scalar
from .system_design import tfdata


def _scalar(value, name):
    return _finite_scalar(value, name)


def _positive_or_inf(value, name):
    arr = np.asarray(value)
    if arr.size == 1 and arr.dtype.kind in "fiu" and float(arr.item()) == np.inf:
        return np.inf
    v = _scalar(value, name)
    if v <= 0:
        raise ValueError(f"{name} must be positive or Inf")
    return v


def pid2(Kp=0, Ki=0, Kd=0, Tf=0, b=1, c=1, Ts=0):
    """Create a continuous two-degree-of-freedom parallel PID controller with inputs [r; y].

    u = Kp*(b*r - y) + Ki/s*(r - y) + Kd*s/(Tf*s + 1)*(c*r - y). b and c weight the
    reference in the proportional and derivative paths. A derivative gain needs Tf > 0.
    Only continuous time is supported (Ts must be 0).

    Example: C = pid2(2, 1, 0.5, 0.1, 0.8, 0.5)
    """
    kp, ki, kd, tf_, wb, wc = (_scalar(v, n) for v, n in zip((Kp, Ki, Kd, Tf, b, c),
                                                              ("Kp", "Ki", "Kd", "Tf", "b", "c")))
    if _scalar(Ts, "Ts") != 0:
        raise ValueError("Only continuous-time pid2 controllers are supported")
    if tf_ < 0:
        raise ValueError("Tf must be nonnegative")
    if kd and tf_ == 0:
        raise ValueError("A derivative gain requires Tf > 0")
    d = np.array([[kp * wb, -kp]])
    states_a, states_b, states_c = [], [], []
    if ki:
        states_a.append(0.0)
        states_b.append([1.0, -1.0])
        states_c.append(ki)
    if kd:
        states_a.append(-1.0 / tf_)
        states_b.append([wc / tf_, -1.0 / tf_])
        states_c.append(-kd / tf_)
        d = d + (kd / tf_) * np.array([[wc, -1.0]])
    if not states_a:
        return ss(d)
    return ss(np.diag(states_a), np.array(states_b), np.array([states_c]), d)


def pidstd2(Kp=0, Ti=np.inf, Td=0, N=np.inf, b=1, c=1, Ts=0):
    """Create a continuous two-degree-of-freedom standard-form PID controller with inputs [r; y].

    Equivalent to pid2(Kp, Kp/Ti, Kp*Td, Td/N, b, c). Ti = Inf drops the integrator
    and N = Inf requires Td = 0 (no filtered derivative can be built then).

    Example: C = pidstd2(2, 4, 0.3, 10, 0.8, 0.5)
    """
    kp = _scalar(Kp, "Kp")
    ti = _positive_or_inf(Ti, "Ti")
    td = _scalar(Td, "Td")
    n = _positive_or_inf(N, "N")
    if td < 0:
        raise ValueError("Td must be nonnegative")
    return pid2(kp, 0.0 if ti == np.inf else kp / ti, kp * td, 0.0 if n == np.inf else td / n, b, c, Ts)


def _siso_rational(model):
    if isinstance(model, TransferFunction):
        b, a = np.asarray(model.numerator, float), np.asarray(model.denominator, float)
        ts = 0.0
    elif isinstance(model, StateSpace):
        if model.D.shape != (1, 1):
            raise ValueError("Supply a single-input, single-output controller")
        b, a = (np.asarray(v, float).ravel() for v in tfdata(model, "v"))
        ts = model.Ts
    else:
        raise TypeError("Supply a model created by tf, pid or ss")
    if ts:
        raise ValueError("Only continuous-time controllers are supported")
    return b / a[0], a / a[0]


def _fit_pid(b, a, tol=1e-6):
    """Fit Kp + Ki/s + Kd*s/(Tf*s + 1) to the rational function b/a."""
    roots = np.roots(a) if a.size > 1 else np.empty(0)
    scale = max(1.0, np.abs(b).max())
    integ = [r for r in roots if abs(r) < 1e-9]
    other = [r for r in roots if abs(r) >= 1e-9]
    if len(integ) > 1 or len(other) > 1 or any(abs(complex(r).imag) > 1e-9 for r in other) \
            or any(complex(r).real > 0 for r in other):
        raise ValueError("The controller does not have PID structure")
    tf_ = -1.0 / other[0].real if other else 0.0
    pts = 1j * np.array([0.37, 1.3, 4.1, 11.0])
    h = np.polyval(b, pts) / np.polyval(a, pts)
    cols = [np.ones_like(pts), 1 / pts, pts / (tf_ * pts + 1)]
    mat = np.column_stack(cols)
    x = np.linalg.lstsq(np.vstack((mat.real, mat.imag)), np.r_[h.real, h.imag], rcond=None)[0]
    if np.linalg.norm(np.vstack((mat.real, mat.imag)) @ x - np.r_[h.real, h.imag]) > tol * scale * 10:
        raise ValueError("The controller does not have PID structure")
    if not integ and abs(x[1]) > 1e-9 * scale:
        raise ValueError("The controller does not have PID structure")
    return float(x[0]), float(x[1] if integ else 0.0), float(x[2]), float(tf_)


def piddata(sys):
    """Extract (Kp, Ki, Kd, Tf) from a continuous PID-structured controller model.

    The model must equal Kp + Ki/s + Kd*s/(Tf*s + 1); Tf = 0 means an ideal derivative.
    A model with another structure raises an error.

    Example: Kp, Ki, Kd, Tf = piddata(pid(2, 1, 0.5, 0.1))
    """
    b, a = _siso_rational(sys)
    return _fit_pid(b, a)


def pidstddata(sys):
    """Extract the standard-form parameters (Kp, Ti, Td, N) of a PID-structured controller.

    Ti is Inf without an integrator; N is Inf without derivative filtering. Kp must be nonzero.

    Example: Kp, Ti, Td, N = pidstddata(pidstd(2, 4, 0.3, 10))
    """
    kp, ki, kd, tf_ = piddata(sys)
    if kp == 0:
        raise ValueError("The standard form needs a nonzero proportional gain")
    td = kd / kp
    return kp, (np.inf if ki == 0 else kp / ki), td, (np.inf if tf_ == 0 else td / tf_)


def _channel(model, j):
    m = _state(model)
    if m.D.shape != (1, 2) or m.Ts:
        raise ValueError("Supply a continuous controller with one output and two inputs [r; y]")
    num, den = tfdata(model, "cell")
    return np.asarray(num[0][j], float).ravel(), np.asarray(den[0][j], float).ravel()


def piddata2(sys):
    """Extract (Kp, Ki, Kd, Tf, b, c) from a two-input PID controller with inputs [r; y].

    The y channel must be -(Kp + Ki/s + Kd*s/(Tf*s + 1)). Weights default to 1 when
    the corresponding gain is zero.

    Example: Kp, Ki, Kd, Tf, b, c = piddata2(pid2(2, 1, 0.5, 0.1, 0.8, 0.5))
    """
    by, ay = _channel(sys, 1)
    br, ar = _channel(sys, 0)
    kp, ki, kd, tf_ = _fit_pid(-by / ay[0], ay / ay[0])
    pts = 1j * np.array([0.37, 1.3, 4.1, 11.0])
    h = np.polyval(br, pts) / np.polyval(ar, pts)
    mat = np.column_stack((np.ones_like(pts), 1 / pts, pts / (tf_ * pts + 1)))
    x = np.linalg.lstsq(np.vstack((mat.real, mat.imag)), np.r_[h.real, h.imag], rcond=None)[0]
    weight_b = x[0] / kp if kp else 1.0
    weight_c = x[2] / kd if kd else 1.0
    return kp, ki, kd, tf_, float(weight_b), float(weight_c)


def pidstddata2(sys):
    """Extract (Kp, Ti, Td, N, b, c) from a two-input standard-form PID controller.

    Example: Kp, Ti, Td, N, b, c = pidstddata2(pidstd2(2, 4, 0.3, 10, 0.8, 0.5))
    """
    kp, ki, kd, tf_, wb, wc = piddata2(sys)
    if kp == 0:
        raise ValueError("The standard form needs a nonzero proportional gain")
    td = kd / kp
    return kp, (np.inf if ki == 0 else kp / ki), td, (np.inf if tf_ == 0 else td / tf_), wb, wc


def _plant_response(model, w):
    m = _state(model)
    if m.D.shape != (1, 1) or m.Ts:
        raise ValueError("Supply a continuous single-input, single-output plant")
    return np.asarray(freqresp(model, np.atleast_1d(w))[0]).reshape(-1)


def _default_crossover(model):
    grid = np.geomspace(1e-4, 1e4, 2001)
    gain = np.abs(_plant_response(model, grid))
    idx = np.nonzero(np.diff(np.sign(gain - 1.0)))[0]
    if idx.size:
        return float(grid[idx[0]])
    dc = gain[0]
    if np.isfinite(dc) and dc > 0:
        below = np.nonzero(gain < dc / np.sqrt(2))[0]
        if below.size:
            return float(grid[below[0]])
    return 1.0


def pidtune(sys, type="PI", wc=None, PM=60, *, nargout=2):
    """Tune a PID controller of a given type for a continuous SISO plant by phase-margin shaping.

    type is one of P, I, PI, PD, PDF, PID, PIDF. The loop crossover wc defaults to the
    plant's unity-gain frequency (or its -3 dB point, else 1 rad/s) and the requested
    phase margin PM (degrees, default 60) is reduced when the type cannot reach it.
    Ideal PID uses Ti = 4*Td; filtered types use Tf = 0.1/wc. Returns the controller tf and a
    dictionary with Kp, Ki, Kd, Tf, wc, PhaseMargin (achieved, degrees) and Stable.
    This is a simple loop-shaping rule, not an optimizing tuner.

    Example: C, info = pidtune(tf(1, [1, 2, 1]), 'PI', 1.5, nargout=2)
    """
    from scipy.optimize import brentq

    kinds = ("P", "I", "PI", "PD", "PDF", "PID", "PIDF")
    kind = str(type).upper()
    if kind not in kinds:
        raise ValueError("type must be one of " + ", ".join(kinds))
    pm = _scalar(PM, "PM")
    if not 0 <= pm < 90:
        raise ValueError("PM must be in [0, 90) degrees")
    w0 = _default_crossover(sys) if wc is None else _scalar(wc, "wc")
    if w0 <= 0:
        raise ValueError("wc must be positive")
    g = _plant_response(sys, w0)[0]
    if not np.isfinite(g) or abs(g) == 0:
        raise ValueError("The plant has zero or infinite gain at the crossover frequency")
    mag = 1.0 / abs(g)
    phi = -np.pi + np.radians(pm) - np.angle(g)
    phi = (phi + np.pi) % (2 * np.pi) - np.pi
    limit = np.radians(89.0)
    kp = ki = kd = tf_ = 0.0
    if kind == "P":
        kp = mag
    elif kind == "I":
        ki = mag * w0
    elif kind == "PI":
        phi = np.clip(phi, -limit, 0.0)
        kp, ki = mag * np.cos(phi), -mag * np.sin(phi) * w0
    elif kind in ("PD", "PDF"):
        phi = np.clip(phi, 0.0, limit)
        if kind == "PD":
            kp, kd = mag * np.cos(phi), mag * np.sin(phi) / w0
        else:
            tf_ = 0.1 / w0
            kd = mag * np.sin(phi) * (1 + (w0 * tf_) ** 2) / w0
            kp = mag * np.cos(phi) - kd * w0 ** 2 * tf_ / (1 + (w0 * tf_) ** 2)
    else:
        phi = np.clip(phi, -limit, limit)
        tf_ = 0.0 if kind == "PID" else 0.1 / w0

        def shape(x):  # controller / Kp at wc for Td = x/wc and Ti = 4*Td
            return 1 - 1j / (4 * x) + 1j * x / (1 + 1j * w0 * tf_)

        def residual(x):
            s = shape(x)
            return np.arctan2(s.imag, s.real) - phi

        x = brentq(residual, 1e-6, 1e6)
        s = abs(shape(x))
        kp = mag / s
        td = x / w0
        ki, kd = kp / (4 * td), kp * td
    ctrl = pid(kp, ki, kd, tf_)
    loop = np.polyval(ctrl.numerator, 1j * w0) / np.polyval(ctrl.denominator, 1j * w0) * g
    margin = float(np.degrees(np.angle(loop)) + 180.0)
    margin = (margin + 180.0) % 360.0 - 180.0
    closed = _closed_loop_stable(sys, ctrl)
    info = {"Kp": float(kp), "Ki": float(ki), "Kd": float(kd), "Tf": float(tf_), "wc": float(w0),
            "PhaseMargin": margin, "Stable": bool(closed)}
    if nargout == 1:
        return ctrl
    if nargout != 2:
        raise ValueError("nargout must be 1 or 2")
    return ctrl, info


def _closed_loop_stable(plant, ctrl):
    p = np.asarray(tfdata(plant, "v")[0], float).ravel(), np.asarray(tfdata(plant, "v")[1], float).ravel()
    cn, cd = np.asarray(ctrl.numerator, float), np.asarray(ctrl.denominator, float)
    char = np.polyadd(np.convolve(p[1], cd), np.convolve(p[0], cn))
    char = np.trim_zeros(char, "f")
    if char.size < 2:
        return True
    return bool(np.all(np.roots(char).real < 0))


PID_COMMANDS = (pid2, pidstd2, piddata, pidstddata, piddata2, pidstddata2, pidtune)
