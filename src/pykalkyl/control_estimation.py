"""Steady-state Kalman estimation and integral or observer state feedback."""

import numpy as np

from .constrained_optimization import _count, _outputs
from .control_design_extensions import _indices
from .control_equations import _riccati
from .linear_systems import _matrix, _state, ss
from .system_design import lqr


def _noise_matrix(value, label):
    matrix = _matrix(value, label)
    if (not matrix.size or matrix.shape[0] != matrix.shape[1]
            or not np.allclose(matrix, matrix.conj().T, rtol=1e-12, atol=0)):
        raise ValueError(f"{label} must be a nonempty Hermitian covariance matrix")
    return (matrix + matrix.conj().T) / 2


def kalman(sys, Q, R, N=None, sensors=None, known=None, type="delayed", *, nargout=3):
    """Design a continuous or delayed discrete steady-state Kalman estimator.

    Treat the last len(Q) inputs as process noise, or supply 1-based known
    input indices. Select measured outputs with sensors. N is the optional
    process/measurement noise cross covariance. Outputs are the filter,
    predictor gain L and state-error covariance P.

    Example: estimator, L, P = kalman(ss(-1, [[1, 1]], 1, [[0, 0]]), 1, 1)
    """
    outputs = _count(nargout, 3)
    if type != "delayed":
        raise ValueError("Supported estimator type is 'delayed' for discrete systems")
    model = _state(sys)
    a, b, c, d = model.A, model.B, model.C, model.D
    if not a.size:
        raise ValueError("The plant must have at least one state")
    q = _noise_matrix(Q, "Q")
    r = _noise_matrix(R, "R")
    sensors = _indices(sensors, d.shape[0], "Sensors", True)
    controls = (np.arange(b.shape[1] - len(q)) if known is None
                else _indices(known, b.shape[1], "Known inputs", False))
    noise = np.setdiff1d(np.arange(b.shape[1]), controls)
    if len(noise) != len(q) or not sensors.size:
        raise ValueError("The number of unknown inputs must match Q and at least one sensor is required")
    if r.shape[0] == d.shape[0]:
        r = r[np.ix_(sensors, sensors)]
    if r.shape != (sensors.size, sensors.size):
        raise ValueError("R must match the number of measured outputs")
    if N is None or (np.size(N) == 1 and np.asarray(N).item() == 0):
        cross = np.zeros((len(noise), len(sensors)))
    else:
        cross = _matrix(N, "Cross covariance", column=sensors.size == 1)
        if cross.shape == (len(noise), d.shape[0]):
            cross = cross[:, sensors]
        if cross.shape != (len(noise), len(sensors)):
            raise ValueError("N must have one row per process input and one column per measured output")
    joint = np.block([[q, cross], [cross.conj().T, r]])
    tolerance = 32 * np.finfo(float).eps * np.linalg.norm(joint, 2)
    if np.linalg.eigvalsh(joint)[0] < -tolerance:
        raise ValueError("Joint process and measurement covariance must be positive semidefinite")
    bw = b[:, noise]
    h = d[np.ix_(sensors, noise)]
    cy = c[sensors]
    dw = h @ cross
    effective_r = r + h @ q @ h.conj().T + dw + dw.conj().T
    if np.linalg.eigvalsh(effective_r)[0] <= 0:
        raise ValueError("Effective measurement covariance must be positive definite")
    effective_q = bw @ q @ bw.conj().T
    effective_n = bw @ (q @ h.conj().T + cross)
    p, dual_gain, _ = _riccati(a.conj().T, cy.conj().T, effective_q, effective_r, effective_n,
                                None, discrete=bool(model.Ts), balanced=True)
    gain = dual_gain.conj().T
    measured_feedthrough = d[np.ix_(sensors, controls)]
    observer_b = np.hstack((b[:, controls] - gain @ measured_feedthrough, gain))
    observer_c = np.vstack((c, np.eye(len(a))))
    observer_d = np.zeros((observer_c.shape[0], observer_b.shape[1]), dtype=np.result_type(d, c))
    observer_d[:len(c), :len(controls)] = d[:, controls]
    estimator = ss(a - gain @ cy, observer_b, observer_c, observer_d, model.Ts)
    return _outputs(outputs, estimator, gain, p)


def lqgreg(kest, k, controls=None):
    """Connect a Kalman state estimator and the feedback law u = -k*xhat.

    The estimator's last outputs supply the state estimate. Controlled
    inputs default to the first len(k) input channels. Remaining inputs
    supply disturbances and measurements. Explicit indices are 1-based.

    Example: ctl = lqgreg(kalman(ss(-1, [[1, 1]], 1, [[0, 0]]), 1, 1, nargout=1), 2)
    """
    estimate = _state(kest)
    a, b, c, d = estimate.A, estimate.B, estimate.C, estimate.D
    if not len(a) or c.shape[0] < len(a):
        raise ValueError("Estimator must expose its state estimates as the last outputs")
    k = _matrix(k, "Feedback gain", column=len(a) == 1)
    if k.shape[1] != len(a):
        raise ValueError("Feedback gain needs one column per estimated state")
    chosen = (np.arange(k.shape[0]) if controls is None
              else _indices(controls, b.shape[1], "Controls", False))
    remaining = np.setdiff1d(np.arange(b.shape[1]), chosen)
    if len(chosen) != k.shape[0] or np.any(chosen >= b.shape[1]) or not remaining.size:
        raise ValueError("Controlled input indices must match feedback rows and leave measurement inputs")
    cx, dx = c[-len(a):], d[-len(a):]
    loop = np.eye(len(chosen)) + k @ dx[:, chosen]
    cr = -np.linalg.solve(loop, k @ cx)
    dr = -np.linalg.solve(loop, k @ dx[:, remaining])
    return ss(a + b[:, chosen] @ cr, b[:, remaining] + b[:, chosen] @ dr, cr, dr, estimate.Ts)


def lqi(sys, Q, R, N=None, *, nargout=1):
    """Estimate optimal gains for plant states and integrated tracking errors.

    Use state and output-integrator weights Q, input weights R and optional
    cross weight N. Discrete output integrators use forward Euler.

    Example: K = lqi(ss(-1, 1, 1, 0), eye(2), 1)
    """
    model = _state(sys)
    a, b, c, d = model.A, model.B, model.C, model.D
    n, p = len(a), d.shape[0]
    duration = model.Ts if model.Ts else 1.
    integrator = np.eye(p) if model.Ts else np.zeros((p, p))
    aa = np.block([[a, np.zeros((n, p))], [-duration * c, integrator]])
    bb = np.vstack((b, -duration * d))
    augmented = ss(aa, bb, np.zeros((p, n + p)), np.zeros_like(d), model.Ts)
    return lqr(augmented, Q, R, N=N, nargout=nargout)
