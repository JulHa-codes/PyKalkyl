"""Linear system conversions, interconnections and state-feedback design."""

import numpy as np

from .catalog import _integer
from .constrained_optimization import _count, _outputs
from .control import TransferFunction, _coefficients, _vector, tf
from .linear_systems import StateSpace, _matrix, _response_times, _state, lsim, ss


def tf2ss(b, a):
    """Convert a proper transfer function to explicit controller-canonical matrices.

    Use descending powers of s or z. Rows of a numerator matrix represent
    outputs with a common denominator and a single input. Static gains have
    zero states. State coordinates depend on the chosen realization.

    Example: A, B, C, D = tf2ss([1, 2], [1, 3, 2])
    """
    denominator = np.asarray(_coefficients(a, "Denominator"))
    numerator = _matrix(b, "Numerator")
    if denominator[0] == 0 or not numerator.size:
        raise ValueError("Supply nonempty coefficients with a nonzero denominator")
    nonzero = np.flatnonzero(np.any(numerator != 0, axis=0))
    numerator = numerator[:, nonzero[0]:] if nonzero.size else numerator[:, :1]
    order = denominator.size - 1
    if numerator.shape[1] > denominator.size:
        raise ValueError("State-space conversion requires a proper transfer function")
    if order == 0:
        return (np.empty((0, 0)), np.empty((0, 1)), np.empty((numerator.shape[0], 0)),
                numerator / denominator[0])

    numerators = np.pad(numerator / denominator[0], ((0, 0), (order + 1 - numerator.shape[1], 0)))
    state = np.eye(order, k=-1, dtype=np.result_type(numerator, denominator))
    state[0] = -denominator[1:] / denominator[0]
    inputs = np.eye(order, 1)
    feedthrough = numerators[:, :1]
    outputs = numerators[:, 1:] + feedthrough * state[0]
    return state, inputs, outputs, feedthrough


def _transfer_coefficients(model, channel):
    if model.A.shape[0]:
        denominator = np.poly(model.A)
    else:
        denominator = np.ones(1)
    direct = model.D[:, channel]
    coefficients = np.zeros((direct.size, len(denominator)),
                            dtype=np.result_type(denominator, model.A, model.B, model.C, model.D))
    # Match the first n impulse coefficients of D + C (sI - A)^(-1) B.
    impulse = coefficients.copy()
    impulse[:, 0] = direct
    state = model.B[:, channel]
    for index in range(1, len(denominator)):
        impulse[:, index] = model.C @ state
        if index + 1 < len(denominator):
            state = model.A @ state
    for row, samples in zip(coefficients, impulse):
        row[:] = np.convolve(denominator, samples)[:len(denominator)]
    return coefficients, denominator


def ss2tf(A, B, C, D, ni=1):
    """Return numerator rows and a shared denominator from state-space matrices.

    The optional ni chooses a 1-based input. Rows of b correspond to outputs.
    Coefficients are in descending powers and include leading zero terms.

    Example: b, a = ss2tf(-2, 3, 4, 0)
    """
    model = ss(A, B, C, D)
    channel = _integer(ni, 1, "Input index")
    if channel > model.B.shape[1]:
        raise ValueError("Input index exceeds the number of input channels")
    numerator, denominator = _transfer_coefficients(model, channel - 1)
    return numerator, denominator.reshape(1, -1)


def tf2zp(b, a):
    """Return the zeros, poles and gain of SISO transfer coefficients.

    Use descending powers of s or z. Poles and zeros are columns. Common
    factors are kept. A zero numerator gives no zeros and gain zero.

    Example: z, p, k = tf2zp([2, 4], [1, 4, 3])
    """
    numerator = _coefficients(b, "Numerator")
    denominator = _coefficients(a, "Denominator")
    if denominator[0] == 0:
        raise ValueError("Denominator must have a nonzero coefficient")
    return (np.roots(numerator).reshape(-1, 1), np.roots(denominator).reshape(-1, 1),
            numerator[0] / denominator[0])


def zp2tf(z, p, k):
    """Convert SISO zeros, poles and gain into two polynomial coefficient rows.

    Supply finite roots and a finite scalar gain. Empty root arrays give
    constant polynomials.

    Example: b, a = zp2tf([-2], [-1, -3], 2)
    """
    zeros = _vector(z, "Zeros", allow_empty=True)
    poles = _vector(p, "Poles", allow_empty=True)
    gain = _vector(k, "Gain")
    if gain.size != 1 or not all(np.isfinite(v).all() for v in (zeros, poles, gain)):
        raise ValueError("Supply real or complex finite roots and scalar gain")
    return np.asarray(gain.item() * np.poly(zeros)).reshape(1, -1), np.asarray(np.poly(poles)).reshape(1, -1)


def zp2ss(z, p, k):
    """Convert a proper SISO zero-pole-gain system to four state-space matrices.

    State coordinates follow tf2ss. Supply finite roots and scalar gain.

    Example: A, B, C, D = zp2ss([], [-1, -2], 3)
    """
    return tf2ss(*zp2tf(z, p, k))


def ss2zp(A, B, C, D, ni=1):
    """Convert a single-output state-space system to zeros, poles and gain.

    Use ni for a 1-based input channel. Root vectors are returned as columns.

    Example: z, p, k = ss2zp(-2, 3, 4, 0)
    """
    b, a = ss2tf(A, B, C, D, ni)
    if b.shape[0] != 1:
        raise ValueError("ss2zp supports single-output models")
    return tf2zp(b, a)


def _with_time(values, model, requested):
    if not isinstance(requested, (bool, np.bool_)):
        raise ValueError("return_sample_time must be boolean")
    return (*values, model.Ts if isinstance(model, StateSpace) else 0.0) if requested else values


def tfdata(sys, mode=None, *, return_sample_time=False):
    """Extract descending numerator and denominator coefficient rows from a model.

    SISO models return two rows directly ('v'). For MIMO state-space models,
    return nested tuples of coefficient rows, indexed by output and input.
    Use 'cell' to request this layout for SISO too. The optional third result
    is the sample time in seconds. Common factors are kept.

    Example: b, a = tfdata(tf([2, 1], [3, 2, 1]), 'v')
    """
    if mode not in (None, "v", "cell"):
        raise ValueError("Mode must be 'v' or 'cell'")
    if isinstance(sys, TransferFunction):
        b = np.asarray(sys.numerator).reshape(1, -1)
        a = np.asarray(sys.denominator).reshape(1, -1)
        values = (((b,),), ((a,),)) if mode == "cell" else (b, a)
    else:
        model = _state(sys)
        siso = model.D.shape == (1, 1)
        if mode == "v" and not siso:
            raise ValueError("The 'v' mode requires a SISO model")
        channels = [_transfer_coefficients(model, j) for j in range(model.D.shape[1])]
        if siso and mode != "cell":
            numerator, denominator = channels[0]
            values = (_trim_numerator(numerator[0]), denominator.reshape(1, -1))
        else:
            numerator = tuple(tuple(_trim_numerator(b[i]) for b, _ in channels)
                              for i in range(model.D.shape[0]))
            denominator = tuple(tuple(a.reshape(1, -1).copy() for _, a in channels)
                                for _ in range(model.D.shape[0]))
            values = (numerator, denominator)
    return _with_time(values, sys, return_sample_time)


def _trim_numerator(row):
    trimmed = np.trim_zeros(row, trim="f")
    return (trimmed if trimmed.size else row[:1]).reshape(1, -1)


def ssdata(sys, *, return_sample_time=False):
    """Extract copies of A, B, C and D from a dense model.

    A proper tf or zpk model is first converted to state space. Set
    return_sample_time=True to append the sample time in seconds.

    Example: A, B, C, D, Ts = ssdata(c2d(tf(1, [1, 1]), 0.1), return_sample_time=True)
    """
    system = _state(sys)
    values = tuple(x.copy() for x in (system.A, system.B, system.C, system.D))
    return _with_time(values, system, return_sample_time)


def zpkdata(sys, mode="v", *, return_sample_time=False):
    """Extract zeros, poles and gain from a SISO model.

    Use the direct vector mode 'v'. Optional output Ts is zero for a
    continuous model and positive for a sampled state-space model.

    Example: z, p, k = zpkdata(tf(2, [1, 3, 2]))
    """
    if mode != "v":
        raise ValueError("zpkdata uses the 'v' mode for SISO models")
    return _with_time(tf2zp(*tfdata(sys, "v")), sys, return_sample_time)


def _scalar_model(value):
    return value if isinstance(value, (TransferFunction, StateSpace)) else tf(value)


def _sample_time(first, second):
    if first.Ts == second.Ts:
        return first.Ts
    if first.Ts == 0 and not first.A.size:
        return second.Ts
    if second.Ts == 0 and not second.A.size:
        return first.Ts
    raise ValueError("Dynamic models must have the same sample time")


def series(sys1, sys2):
    """Connect sys1's outputs to sys2's inputs.

    Accepts continuous TF, compatible dense state-space models, or scalar
    gains. Two TF inputs produce a TF. Other combinations produce state space.

    Example: plant = series(tf(1, [1, 1]), tf(3, [1, 3]))
    """
    first, second = _scalar_model(sys1), _scalar_model(sys2)
    if isinstance(first, TransferFunction) and isinstance(second, TransferFunction):
        return tf(np.polymul(first.numerator, second.numerator),
                  np.polymul(first.denominator, second.denominator))
    first, second = _state(first), _state(second)
    if first.C.shape[0] != second.B.shape[1]:
        raise ValueError("The first output count must equal the second input count")
    a = np.block([[first.A, np.zeros((first.A.shape[0], second.A.shape[0]))],
                  [second.B @ first.C, second.A]])
    b = np.vstack((first.B, second.B @ first.D))
    c = np.hstack((second.D @ first.C, second.C))
    return ss(a, b, c, second.D @ first.D, _sample_time(first, second))


def parallel(sys1, sys2):
    """Sum the outputs of sys1 and sys2 on their common input.

    Accepts continuous TF, matching dense state-space models, or scalar gains.
    Two TF inputs produce a TF.

    Example: combined = parallel(tf(1, [1, 1]), tf(1, [1, 2]))
    """
    from scipy.linalg import block_diag

    first, second = _scalar_model(sys1), _scalar_model(sys2)
    if isinstance(first, TransferFunction) and isinstance(second, TransferFunction):
        numerator = np.polyadd(np.polymul(first.numerator, second.denominator),
                               np.polymul(second.numerator, first.denominator))
        return tf(numerator, np.polymul(first.denominator, second.denominator))
    first, second = _state(first), _state(second)
    if first.D.shape != second.D.shape:
        raise ValueError("Parallel models must have matching input and output counts")
    return ss(block_diag(first.A, second.A), np.vstack((first.B, second.B)),
              np.hstack((first.C, second.C)), first.D + second.D, _sample_time(first, second))


def append(*systems):
    """Group models into a state-space system with independent inputs and outputs.

    The arrays for each system form diagonal blocks. Inputs can be dense
    state-space models, proper continuous TF models, or scalar gains.

    Example: bank = append(tf(1, [1, 1]), 2, tf(3, [1, 4]))
    """
    from scipy.linalg import block_diag

    if not systems:
        raise ValueError("Supply at least one model")
    models = [_state(_scalar_model(system)) for system in systems]
    time_reference = next((system for system in models if system.Ts), models[0])
    for model in models:
        _sample_time(time_reference, model)
    matrices = [block_diag(*[getattr(model, name) for model in models]) for name in ("A", "B", "C", "D")]
    return ss(*matrices, time_reference.Ts)


def feedback(sys1, sys2, sign=-1):
    """Connect the output of sys1 back through sys2 to the input of sys1.

    sign=-1 gives negative feedback and sign=1 gives positive feedback.
    Supports full-channel dense connections and proper continuous SISO TF
    models. Singular algebraic loops raise an error.

    Example: closed_loop = feedback(tf(2, [1, 1]), 1)
    """
    if isinstance(sign, (bool, np.bool_)) or np.ndim(sign) != 0 or sign not in (-1, 1):
        raise ValueError("Feedback sign must be -1 or 1")
    first, second = _scalar_model(sys1), _scalar_model(sys2)
    if isinstance(first, TransferFunction) and isinstance(second, TransferFunction):
        if any(len(s.numerator) > len(s.denominator) for s in (first, second)):
            raise ValueError("Feedback requires proper transfer functions")
        open_denominator = np.polymul(first.denominator, second.denominator)
        numerator = np.polymul(first.numerator, second.denominator)
        denominator = np.polysub(open_denominator, sign * np.polymul(first.numerator, second.numerator))
        if denominator[0] == 0 or len(denominator) < len(open_denominator):
            raise ValueError("The feedback connection has a singular algebraic loop")
        return tf(numerator, denominator)
    first, second = _state(first), _state(second)
    if first.D.shape != second.D.T.shape:
        raise ValueError("Forward and feedback channel dimensions must agree")
    identity = np.eye(first.D.shape[1])
    loop = identity - sign * second.D @ first.D
    try:
        gains = np.linalg.solve(loop, np.hstack((sign * second.D @ first.C, sign * second.C, identity)))
    except np.linalg.LinAlgError as error:
        raise ValueError("The feedback connection has a singular algebraic loop") from error
    e1, e2, feed = np.split(gains, (first.A.shape[0], first.A.shape[0] + second.A.shape[0]), axis=1)
    c1 = first.C + first.D @ e1
    c2 = first.D @ e2
    d = first.D @ feed
    a = np.block([[first.A + first.B @ e1, first.B @ e2],
                  [second.B @ c1, second.A + second.B @ c2]])
    b = np.vstack((first.B @ feed, second.B @ d))
    return ss(a, b, np.hstack((c1, c2)), d, _sample_time(first, second))


def _state_input(A, B):
    a, b = _matrix(A, "A"), _matrix(B, "B", column=True)
    if not a.size or a.shape[0] != a.shape[1] or b.shape[0] != a.shape[0] or not b.shape[1]:
        raise ValueError("Supply square A and a compatible B with at least one input")
    return a, b


def place(A, B, p, *, return_precision=False):
    """Compute real state-feedback gain K with eigenvalues of A - B K near p.

    Supply real A and B, and one desired pole per state. Complex poles must
    form conjugate pairs. Optional precision estimates the number of accurate
    decimal digits of the worst matched pole.

    Example: K = place([[0, 1], [0, 0]], [0, 1], [-1, -2])
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.signal import place_poles

    a, b = _state_input(A, B)
    poles = _vector(p, "Poles")
    if (np.iscomplexobj(a) or np.iscomplexobj(b)
            or poles.size != a.shape[0] or not np.isfinite(poles).all()):
        raise ValueError("Supply real A and B and one finite desired pole per state")
    if not isinstance(return_precision, (bool, np.bool_)):
        raise ValueError("return_precision must be boolean")
    result = place_poles(a, b, poles)
    if not return_precision:
        return result.gain_matrix
    errors = np.abs(result.computed_poles[:, None] - poles) / np.where(poles != 0, np.abs(poles), 1)
    rows, columns = linear_sum_assignment(errors)
    accuracy = np.clip(-np.log10(max(np.finfo(float).eps, errors[rows, columns].max())), 0, 16)
    return result.gain_matrix, float(accuracy)


def _lqr(a, b, Q, R, N, discrete, nargout):
    from scipy.linalg import solve_continuous_are, solve_discrete_are

    count = _count(nargout, 3)
    q, r = _matrix(Q, "Q"), _matrix(R, "R")
    cross = np.zeros_like(b) if N is None or not np.size(N) else _matrix(N, "N", column=b.shape[1] == 1)
    if q.shape != a.shape or r.shape != (b.shape[1], b.shape[1]) or cross.shape != b.shape:
        raise ValueError("Q, R and N must have compatible state and input dimensions")
    if not np.allclose(q, q.conj().T) or not np.allclose(r, r.conj().T):
        raise ValueError("Q and R must be Hermitian")
    if np.any(np.linalg.eigvalsh(r) <= 0):
        raise ValueError("R must be positive definite")
    reduced_weight = q - cross @ np.linalg.solve(r, cross.conj().T)
    if np.min(np.linalg.eigvalsh(reduced_weight)) < -1e-10 * max(1, np.linalg.norm(q, 2)):
        raise ValueError("The joint state and input cost must be positive semidefinite")
    riccati = solve_discrete_are if discrete else solve_continuous_are
    s = riccati(a, b, q, r, s=cross)
    bh = b.conj().T
    k = np.linalg.solve(r + bh @ s @ b, bh @ s @ a + cross.conj().T) if discrete else np.linalg.solve(
        r, bh @ s + cross.conj().T)
    poles = np.linalg.eigvals(a - b @ k).reshape(-1, 1)
    return _outputs(count, k, s, poles)


def lqr(A, B, Q, R=None, N=None, *, nargout=1):
    """Design a linear-quadratic regulator, with control law u = -K x.

    Use (A, B, Q, R[, N]) for continuous matrices or (sys, Q, R[, N])
    for a continuous or discrete state-space model. Optional cross weight N
    defaults to zero. nargout in 1..3 returns K, Riccati solution and poles.

    Example: K, S, p = lqr([[0, 1], [0, 0]], [0, 1], eye(2), 1, nargout=3)
    """
    if isinstance(A, StateSpace):
        if R is not None and N is not None:
            raise ValueError("Supply at most one cross weight")
        return _lqr(A.A, A.B, B, Q, R if N is None else N, bool(A.Ts), nargout)
    return _lqr(*_state_input(A, B), Q, R, N, False, nargout)


def dlqr(A, B, Q, R, N=None, *, nargout=1):
    """Design state feedback for a discrete system x[k+1] = A x[k] + B u[k].

    Supply state and input weights Q and R and optional cross weight N.
    nargout in 1..3 returns K, Riccati solution and closed-loop poles.

    Example: K = dlqr([[1, 1], [0, 1]], [0, 1], eye(2), 1)
    """
    return _lqr(*_state_input(A, B), Q, R, N, True, nargout)


def initial(sys, x0, t=None, *, return_state=False):
    """Simulate the unforced initial-condition response of a proper LTI model.

    Time can specify a stop time, an interval, or an evenly spaced grid.
    Return output and time columns, with one output column per channel.
    Set return_state=True for a third result with the state trajectory.

    Example: y, t = initial(ss(-2, 1, 1, 0), [3], linspace(0, 2, 21))
    """
    model = _state(sys)
    if x0 is None:
        raise ValueError("Supply initial state values")
    times = _response_times(model, t)
    signal = np.zeros((times.size, model.D.shape[1]))
    return lsim(model, signal, times, x0, return_state=return_state)
