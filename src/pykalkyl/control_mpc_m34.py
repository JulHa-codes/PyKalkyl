"""Linear model predictive control with constraints (M34).

A controller is a dictionary describing the discretized plant, horizons, weights, limits and the
estimator. Setters return modified copies. mpcmove solves one constrained quadratic program for the
inputs u(k..k+M-1) with an observer that includes an output-disturbance model (integrators by default),
which removes steady-state offset for constant references and disturbances.
"""

import copy

import numpy as np

from .control_util_m34 import as_float, as_int, as_matrix, as_positive, as_vector, real_state
from .linear_systems import StateSpace, c2d, ss

_CHANNEL_KEYS = {"MV": ("Min", "Max", "RateMin", "RateMax", "Target", "Name"), "OV": ("Min", "Max", "Name")}


def _check(mpcobj):
    if not isinstance(mpcobj, dict) or mpcobj.get("Type") != "mpc":
        raise TypeError("Supply a controller created by mpc")
    return mpcobj


def _bound(value, default, name):
    if value is None:
        return default
    v = as_float(value, name) if np.isfinite(np.asarray(value, dtype=float)).all() else float(np.asarray(value).item())
    return v


def _channel(spec, kind, index):
    spec = {} if spec is None else spec
    if not isinstance(spec, dict):
        raise TypeError(f"{kind} entries must be dictionaries")
    unknown = sorted(set(spec) - set(_CHANNEL_KEYS[kind]))
    if unknown:
        raise ValueError(f"{kind} does not accept the field {unknown[0]}")
    ch = {"Min": -np.inf, "Max": np.inf, "Name": f"{'u' if kind == 'MV' else 'y'}{index + 1}"}
    if kind == "MV":
        ch.update({"RateMin": -np.inf, "RateMax": np.inf, "Target": 0.0})
    for key, value in spec.items():
        if key == "Name":
            if not isinstance(value, str):
                raise ValueError("Name must be a text value")
            ch[key] = value
        elif value is not None:
            ch[key] = float(np.asarray(value, dtype=float).item())
    if ch["Min"] > ch["Max"]:
        raise ValueError(f"{kind} {index + 1}: Min must not exceed Max")
    if kind == "MV":
        if ch["RateMin"] > 0 or ch["RateMax"] < 0 or ch["RateMin"] > ch["RateMax"]:
            raise ValueError(f"MV {index + 1}: RateMin must be <= 0 <= RateMax")
    return ch


def _channels(specs, kind, count):
    if specs is None:
        specs = [None] * count
    elif isinstance(specs, dict):
        specs = [specs]
    elif not isinstance(specs, (list, tuple)):
        raise TypeError(f"{kind} must be a dictionary or a list of dictionaries")
    if len(specs) != count:
        raise ValueError(f"{kind} needs one entry per channel ({count})")
    return [_channel(s, kind, i) for i, s in enumerate(specs)]


def _weights(spec, m, p):
    spec = {} if spec is None else spec
    if not isinstance(spec, dict):
        raise TypeError("Weights must be a dictionary")
    allowed = ("ManipulatedVariables", "ManipulatedVariablesRate", "OutputVariables", "ECR")
    unknown = sorted(set(spec) - set(allowed))
    if unknown:
        raise ValueError(f"Weights does not accept the field {unknown[0]}")

    def vec(key, size, default):
        if key not in spec:
            return np.full(size, default)
        v = np.asarray(spec[key], dtype=float).ravel()
        v = np.full(size, v[0]) if v.size == 1 else v
        if v.size != size or not np.all(np.isfinite(v)) or np.any(v < 0):
            raise ValueError(f"Weights.{key} must contain {size} nonnegative values")
        return v

    ecr = as_positive(spec["ECR"], "Weights.ECR") if "ECR" in spec else 1e5
    return {"ManipulatedVariables": vec("ManipulatedVariables", m, 0.0),
            "ManipulatedVariablesRate": vec("ManipulatedVariablesRate", m, 0.1),
            "OutputVariables": vec("OutputVariables", p, 1.0), "ECR": ecr}


def _discretize(plant, ts):
    model = real_state(plant, "plant")
    if model.Ts:
        if abs(model.Ts - ts) > 1e-9 * max(1.0, ts):
            raise ValueError("The plant sample time must equal Ts")
    else:
        model = c2d(model, ts)
    if np.abs(model.D).max(initial=0.0) > 0:
        raise ValueError("The plant must not have direct feedthrough")
    return model


def _augmented(obj):
    plant = obj["Plant"]
    n, p = plant.A.shape[0], plant.D.shape[0]
    dist = obj["OutputDisturbance"]
    if dist is None:
        ad, bd, cd = np.eye(p), np.eye(p), np.eye(p)
    else:
        ad, bd, cd = dist.A, dist.B, dist.C
    nd = ad.shape[0]
    a = np.block([[plant.A, np.zeros((n, nd))], [np.zeros((nd, n)), ad]])
    b = np.vstack((plant.B, np.zeros((nd, plant.B.shape[1]))))
    c = np.hstack((plant.C, cd))
    bw = np.vstack((np.zeros((n, bd.shape[1])), bd))
    return a, b, c, bw, n, nd


def _kalman_gain(obj, qx, qd, r):
    from scipy.linalg import solve_discrete_are

    a, _, c, bw, n, nd = _augmented(obj)
    p = c.shape[0]
    q = bw @ bw.T * qd
    q[:n, :n] += qx * np.eye(n)
    cov = solve_discrete_are(a.T, c.T, q, r * np.eye(p))
    return cov @ c.T @ np.linalg.inv(c @ cov @ c.T + r * np.eye(p))


def _refresh_estimator(obj):
    est = obj["Estimator"]
    if est["Mode"] == "kalman":
        est["M"] = _kalman_gain(obj, est["StateNoise"], est["DisturbanceNoise"], est["MeasurementNoise"])
    return obj


def mpc(plant, Ts, P=10, M=2, Weights=None, MV=None, OV=None, Nominal=None):
    """Create a linear model predictive controller for a model with unmeasured offsets.

    plant is a tf/ss model without direct feedthrough; continuous models are discretized (zero-order hold) at Ts.
    P and M are the prediction and control horizons. Weights is a dictionary with ManipulatedVariables (default 0),
    ManipulatedVariablesRate (0.1), OutputVariables (1) and ECR (1e5, penalty of the soft output-constraint slack).
    MV and OV are lists of dictionaries with the fields Min, Max, Name (and RateMin, RateMax, Target for MV).
    Nominal = {'U': .., 'Y': ..} gives the operating point. Costs use (weight*error)^2. Returns a dictionary.

    Example: c = mpc(ss(-1, 1, 1, 0), 0.1, 10, 3, {'ManipulatedVariablesRate': 0.05}, {'Min': -1, 'Max': 1})
    """
    ts = as_positive(Ts, "Ts")
    horizon, control = as_int(P, 1, "P"), as_int(M, 1, "M")
    if control > horizon:
        raise ValueError("M must not exceed P")
    model = _discretize(plant, ts)
    p, m = model.D.shape
    nom = {"U": np.zeros(m), "Y": np.zeros(p)}
    if Nominal is not None:
        if not isinstance(Nominal, dict) or set(Nominal) - {"U", "Y"}:
            raise ValueError("Nominal may contain the fields U and Y")
        for key, size in (("U", m), ("Y", p)):
            if key in Nominal:
                nom[key] = as_vector(Nominal[key], f"Nominal.{key}", size=size)
    obj = {"Type": "mpc", "Ts": ts, "Plant": model, "PredictionHorizon": horizon, "ControlHorizon": control,
           "Weights": _weights(Weights, m, p), "MV": _channels(MV, "MV", m), "OV": _channels(OV, "OV", p),
           "Nominal": nom, "OutputDisturbance": None, "Terminal": {"Y": None, "U": None},
           "Estimator": {"Mode": "kalman", "StateNoise": 1e-4, "DisturbanceNoise": 1.0, "MeasurementNoise": 1.0}}
    return _refresh_estimator(obj)


def mpcstate(mpcobj, Plant=None, Disturbance=None, LastMove=None):
    """Create the dynamic state of a controller: plant states, disturbance states and the last input.

    Defaults: zero deviation states and the nominal input as the last move. The plant states are in deviation
    coordinates; LastMove is in engineering units. Returns a dictionary for mpcmove.

    Example: st = mpcstate(mpc(ss(-1, 1, 1, 0), 0.1), Plant=[0.2])
    """
    obj = _check(mpcobj)
    _, _, _, _, n, nd = _augmented(obj)
    m = obj["Plant"].D.shape[1]
    return {"Plant": (np.zeros(n) if Plant is None else as_vector(Plant, "Plant", size=n)).reshape(-1, 1),
            "Disturbance": (np.zeros(nd) if Disturbance is None
                            else as_vector(Disturbance, "Disturbance", size=nd)).reshape(-1, 1),
            "LastMove": (obj["Nominal"]["U"] if LastMove is None
                         else as_vector(LastMove, "LastMove", size=m)).reshape(-1, 1)}


def mpcmoveopt(**options):
    """Create a dictionary of per-call overrides for mpcmove.

    Allowed fields: OutputWeights, MVWeights, MVRateWeights, OutputMin, OutputMax, MVMin, MVMax, MVRateMin,
    MVRateMax, MVTarget (vectors with one entry per channel) and ECR (a positive scalar).

    Example: opt = mpcmoveopt(MVMax=[0.5], OutputWeights=[2])
    """
    allowed = ("OutputWeights", "MVWeights", "MVRateWeights", "OutputMin", "OutputMax", "MVMin", "MVMax",
               "MVRateMin", "MVRateMax", "MVTarget", "ECR")
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise ValueError(f"mpcmoveopt does not accept the option {unknown[0]}")
    return {k: (as_positive(v, "ECR") if k == "ECR" else np.asarray(v, dtype=float).ravel())
            for k, v in options.items()}


def _limits(obj, options):
    mv, ov, w = obj["MV"], obj["OV"], obj["Weights"]
    m, p = len(mv), len(ov)

    def pick(key, base, size):
        if key in options:
            v = np.asarray(options[key], dtype=float).ravel()
            v = np.full(size, v[0]) if v.size == 1 else v
            if v.size != size:
                raise ValueError(f"{key} must have {size} entries")
            return v
        return np.asarray(base, dtype=float)

    out = {"wy": pick("OutputWeights", w["OutputVariables"], p), "wu": pick("MVWeights", w["ManipulatedVariables"], m),
           "wdu": pick("MVRateWeights", w["ManipulatedVariablesRate"], m),
           "ymin": pick("OutputMin", [c["Min"] for c in ov], p), "ymax": pick("OutputMax", [c["Max"] for c in ov], p),
           "umin": pick("MVMin", [c["Min"] for c in mv], m), "umax": pick("MVMax", [c["Max"] for c in mv], m),
           "dumin": pick("MVRateMin", [c["RateMin"] for c in mv], m),
           "dumax": pick("MVRateMax", [c["RateMax"] for c in mv], m),
           "target": pick("MVTarget", [c["Target"] for c in mv], m), "ecr": options.get("ECR", w["ECR"])}
    return out


def _prediction(a, b, c, horizon, control):
    """Matrices with stacked outputs Y = Psi z0 + Theta U for inputs held after the control horizon."""
    p, m = c.shape[0], b.shape[1]
    psi = np.zeros((horizon * p, a.shape[0]))
    theta = np.zeros((horizon * p, control * m))
    powers = [np.eye(a.shape[0])]
    for _ in range(horizon):
        powers.append(a @ powers[-1])
    for i in range(1, horizon + 1):
        psi[(i - 1) * p:i * p] = c @ powers[i]
        for t in range(i):
            j = min(t, control - 1)
            theta[(i - 1) * p:i * p, j * m:(j + 1) * m] += c @ powers[i - 1 - t] @ b
    return psi, theta


def _reference(r, horizon, p, nominal_y):
    if r is None:
        return np.zeros((horizon, p))
    arr = np.asarray(r, dtype=float)
    if arr.ndim <= 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != p or not np.all(np.isfinite(arr)):
        raise ValueError(f"r must have {p} columns (one per output)")
    if arr.shape[0] >= horizon:
        arr = arr[:horizon]
    else:
        arr = np.vstack((arr, np.repeat(arr[-1:], horizon - arr.shape[0], axis=0)))
    return arr - nominal_y


def _solve_qp(h, f, a_ub, b_ub):
    if not a_ub.shape[0]:
        try:
            return np.linalg.solve(h, -f), True
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(h, -f, rcond=None)[0], True
    from scipy.optimize import minimize

    x0 = np.linalg.lstsq(h + 1e-12 * np.eye(h.shape[0]), -f, rcond=None)[0]
    result = minimize(lambda x: 0.5 * x @ h @ x + f @ x, x0, jac=lambda x: h @ x + f, method="SLSQP",
                      constraints=[{"type": "ineq", "fun": lambda x: b_ub - a_ub @ x, "jac": lambda x: -a_ub}],
                      options={"ftol": 1e-13, "maxiter": 500})
    feasible = bool(np.all(a_ub @ result.x - b_ub <= 1e-6 * (1 + np.abs(b_ub))))
    return result.x, bool(result.success or feasible) and feasible


def _move(obj, state, y, r, options):
    obj = _check(obj)
    if not isinstance(state, dict) or not {"Plant", "Disturbance", "LastMove"} <= state.keys():
        raise TypeError("state must be created by mpcstate")
    a, b, c, _, n, nd = _augmented(obj)
    p, m = c.shape[0], b.shape[1]
    horizon, control = obj["PredictionHorizon"], obj["ControlHorizon"]
    nom = obj["Nominal"]
    lim = _limits(obj, options or {})
    yv = as_vector(y, "y", size=p) - nom["Y"]
    z = np.concatenate((as_vector(state["Plant"], "state.Plant", size=n), as_vector(state["Disturbance"],
                                                                                    "state.Disturbance", size=nd)))
    last = as_vector(state["LastMove"], "state.LastMove", size=m) - nom["U"]
    zc = z + obj["Estimator"]["M"] @ (yv - c @ z)
    psi, theta = _prediction(a, b, c, horizon, control)
    ref = _reference(r, horizon, p, nom["Y"]).reshape(-1)
    free = psi @ zc - ref
    wy2 = np.tile(lim["wy"] ** 2, horizon)
    term = obj["Terminal"]
    if term["Y"] is not None:
        wy2[-p:] += term["Y"] ** 2
    nu = control * m
    # Input-target and rate terms.
    su = np.zeros((horizon * m, nu))
    for t in range(horizon):
        j = min(t, control - 1)
        su[t * m:(t + 1) * m, j * m:(j + 1) * m] = np.eye(m)
    tgt = np.tile(lim["target"] - nom["U"], horizon)
    wu2 = np.tile(lim["wu"] ** 2, horizon)
    if term["U"] is not None:
        wu2[-m:] += term["U"] ** 2
    diff = np.eye(nu) - np.eye(nu, k=-m)
    base = np.zeros(nu)
    base[:m] = last
    wdu2 = np.tile(lim["wdu"] ** 2, control)
    h = 2 * (theta.T @ (wy2[:, None] * theta) + su.T @ (wu2[:, None] * su) + diff.T @ (wdu2[:, None] * diff))
    f = 2 * (theta.T @ (wy2 * free) - su.T @ (wu2 * tgt) - diff.T @ (wdu2 * base))
    rows, rhs = [], []

    def add(row, bound):
        rows.append(row)
        rhs.append(bound)

    for j in range(control):
        for k in range(m):
            e = np.zeros(nu)
            e[j * m + k] = 1.0
            if np.isfinite(lim["umax"][k]):
                add(e, lim["umax"][k] - nom["U"][k])
            if np.isfinite(lim["umin"][k]):
                add(-e, -(lim["umin"][k] - nom["U"][k]))
            d = diff[j * m + k]
            offset = last[k] if j == 0 else 0.0
            if np.isfinite(lim["dumax"][k]):
                add(d, lim["dumax"][k] + (offset if j == 0 else 0.0))
            if np.isfinite(lim["dumin"][k]):
                add(-d, -(lim["dumin"][k]) - (offset if j == 0 else 0.0))
    soft = []
    pred_free = psi @ zc
    for i in range(horizon):
        for k in range(p):
            row = theta[i * p + k]
            if np.isfinite(lim["ymax"][k]):
                soft.append((row, lim["ymax"][k] - nom["Y"][k] - pred_free[i * p + k]))
            if np.isfinite(lim["ymin"][k]):
                soft.append((-row, -(lim["ymin"][k] - nom["Y"][k]) + pred_free[i * p + k]))
    has_slack = bool(soft)
    a_ub = np.array(rows).reshape(-1, nu)
    b_ub = np.array(rhs)
    if has_slack:
        a_ub = np.vstack((np.hstack((a_ub, np.zeros((a_ub.shape[0], 1)))),
                          np.array([np.append(r_, -1.0) for r_, _ in soft]),
                          np.append(np.zeros(nu), -1.0).reshape(1, -1)))
        b_ub = np.concatenate((b_ub, [bound for _, bound in soft], [0.0]))
        hh = np.zeros((nu + 1, nu + 1))
        hh[:nu, :nu] = h
        hh[nu, nu] = 2 * lim["ecr"]
        h, f = hh, np.append(f, 0.0)
    h = h + 1e-10 * np.eye(h.shape[0])
    sol, ok = _solve_qp(h, f, a_ub, b_ub)
    flag = 1
    if not ok:
        flag = -1
        sol = np.zeros(nu + int(has_slack))
        sol[:nu] = np.tile(np.clip(last, lim["umin"] - nom["U"], lim["umax"] - nom["U"]), control)
    useq = sol[:nu].reshape(control, m)
    ypred = (pred_free + theta @ sol[:nu]).reshape(horizon, p) + nom["Y"]
    cost = float(0.5 * sol @ h @ sol + f @ sol)
    u0 = useq[0]
    znew = a @ zc + b @ u0
    new_state = {"Plant": znew[:n].reshape(-1, 1), "Disturbance": znew[n:].reshape(-1, 1),
                 "LastMove": (u0 + nom["U"]).reshape(-1, 1)}
    info = {"Uopt": useq + nom["U"], "Yopt": ypred, "Topt": (obj["Ts"] * np.arange(horizon)).reshape(-1, 1),
            "Cost": cost, "ExitFlag": flag, "Slack": float(sol[nu]) if has_slack else 0.0}
    return (u0 + nom["U"]).reshape(-1, 1), new_state, info


def mpcmove(mpcobj, state, y, r=None, options=None):
    """Compute the next control move of a linear predictive controller.

    state comes from mpcstate; y is the measured output and r the reference (a vector, or one row per
    future step; default: nominal output). The observer corrects the stored prior state with y, a quadratic
    program over the control horizon is solved with all limits (output limits are soft, slack penalty ECR) and the
    prior state for the next step is returned. Returns (u, new_state, info) with info fields Uopt, Yopt, Topt,
    Cost, ExitFlag (1 = solved, -1 = infeasible; the clipped last move is applied) and Slack.

    Example: u, st, info = mpcmove(mpc(ss(-1, 1, 1, 0), 0.1, 10, 3), mpcstate(mpc(ss(-1, 1, 1, 0), 0.1, 10, 3)), [0.0], [1.0])
    """
    return _move(mpcobj, state, y, r, options)


def mpcmoveAdaptive(mpcobj, state, plant, nominal, y, r=None, options=None):
    """Compute a control move after replacing the plant model (adaptive prediction).

    plant is the model to use for this step (same state dimension; discretized with the controller's sample time if
    continuous) and nominal = {'U': .., 'Y': ..} is its operating point. The estimator gain is recomputed
    for the new model. Returns (u, new_state, info) as mpcmove.

    Example: u, st, info = mpcmoveAdaptive(mpc(ss(-1, 1, 1, 0), 0.1), mpcstate(mpc(ss(-1, 1, 1, 0), 0.1)), ss(-2, 1, 1, 0), {'U': 0, 'Y': 0}, [0.0], [1.0])
    """
    obj = copy.deepcopy(_check(mpcobj))
    new_plant = _discretize(plant, obj["Ts"])
    if new_plant.A.shape != obj["Plant"].A.shape or new_plant.D.shape != obj["Plant"].D.shape:
        raise ValueError("The new plant must have the same numbers of states, inputs and outputs")
    obj["Plant"] = new_plant
    if not isinstance(nominal, dict) or set(nominal) - {"U", "Y"}:
        raise ValueError("nominal may contain the fields U and Y")
    m, p = new_plant.D.shape[1], new_plant.D.shape[0]
    for key, size in (("U", m), ("Y", p)):
        if key in nominal:
            obj["Nominal"][key] = as_vector(nominal[key], f"nominal.{key}", size=size)
    _refresh_estimator(obj)
    return _move(obj, state, y, r, options)


def _channel_ref(obj, kind, index):
    key = kind.upper()
    if key not in ("MV", "OV"):
        raise ValueError("type must be 'MV' or 'OV'")
    channels = obj[key]
    if index is None:
        return key, None
    i = as_int(index, 1, "index")
    if i > len(channels):
        raise ValueError("index exceeds the number of channels")
    return key, i - 1


def getconstraint(mpcobj, type, index=None):
    """Return the limits of one manipulated or output channel (or a list for all channels).

    type is 'MV' or 'OV'; index is 1-based. The dictionary has Min, Max and Name (plus RateMin, RateMax and
    Target for MV).

    Example: lim = getconstraint(mpc(ss(-1, 1, 1, 0), 0.1, 10, 3, None, {'Min': -2, 'Max': 2}), 'MV', 1)
    """
    obj = _check(mpcobj)
    key, i = _channel_ref(obj, type, index)
    return copy.deepcopy(obj[key]) if i is None else dict(obj[key][i])


def setconstraint(mpcobj, type, index, **limits):
    """Return a controller copy with changed limits for one channel.

    type is 'MV' or 'OV'; index is 1-based; keyword fields are Min, Max (and RateMin, RateMax, Target for MV).
    Use Inf or -Inf to remove a limit.

    Example: c = setconstraint(mpc(ss(-1, 1, 1, 0), 0.1), 'MV', 1, Min=-1, Max=1)
    """
    obj = copy.deepcopy(_check(mpcobj))
    key, i = _channel_ref(obj, type, index)
    if i is None:
        raise ValueError("index is required")
    if not limits:
        raise ValueError("Supply at least one limit")
    spec = dict(obj[key][i])
    spec.update(limits)
    obj[key][i] = _channel(spec, key, i)
    return obj


def getname(mpcobj, type, index):
    """Return the name of an input or output channel of a controller.

    type is 'MV' or 'OV' (also 'input'/'output'); index is 1-based.

    Example: name = getname(mpc(ss(-1, 1, 1, 0), 0.1), 'OV', 1)
    """
    obj = _check(mpcobj)
    alias = {"input": "MV", "output": "OV"}
    key, i = _channel_ref(obj, alias.get(str(type).lower(), type), index)
    if i is None:
        raise ValueError("index is required")
    return obj[key][i]["Name"]


def setname(mpcobj, type, index, name):
    """Return a controller copy in which a channel has a new name.

    type is 'MV' or 'OV' (also 'input'/'output'); index is 1-based.

    Example: c = setname(mpc(ss(-1, 1, 1, 0), 0.1), 'MV', 1, 'valve')
    """
    obj = copy.deepcopy(_check(mpcobj))
    alias = {"input": "MV", "output": "OV"}
    key, i = _channel_ref(obj, alias.get(str(type).lower(), type), index)
    if i is None or not isinstance(name, str) or not name:
        raise ValueError("index and a nonempty name are required")
    obj[key][i]["Name"] = name
    return obj


def setterminal(mpcobj, Y=None, U=None):
    """Return a controller copy with extra weights on the last prediction step.

    Y adds terminal output weights (one per output) and U terminal input weights (one per input); both are
    nonnegative and are added to the running weights of the final step. Pass empty lists to remove them.

    Example: c = setterminal(mpc(ss(-1, 1, 1, 0), 0.1), Y=[5.0])
    """
    obj = copy.deepcopy(_check(mpcobj))
    p, m = len(obj["OV"]), len(obj["MV"])
    for key, size, value in (("Y", p, Y), ("U", m, U)):
        if value is None:
            continue
        arr = np.asarray(value, dtype=float).ravel()
        if arr.size == 0:
            obj["Terminal"][key] = None
            continue
        arr = np.full(size, arr[0]) if arr.size == 1 else arr
        if arr.size != size or not np.all(np.isfinite(arr)) or np.any(arr < 0):
            raise ValueError(f"{key} must contain {size} nonnegative values")
        obj["Terminal"][key] = arr
    return obj


def setoutdist(mpcobj, model=None):
    """Return a controller copy with a different output-disturbance model.

    model is a sampled state-space model with as many outputs as the plant, driven by white noise and without
    direct feedthrough; omit it (or pass None) to restore the default integrators. The estimator gain is recomputed.

    Example: c = setoutdist(mpc(ss(-1, 1, 1, 0), 0.1), ss(0.9, 1, 1, 0, 0.1))
    """
    obj = copy.deepcopy(_check(mpcobj))
    if model is None:
        obj["OutputDisturbance"] = None
    else:
        d = real_state(model, "model")
        if d.Ts and abs(d.Ts - obj["Ts"]) > 1e-9 * max(1.0, obj["Ts"]):
            raise ValueError("The disturbance model sample time must equal the controller sample time")
        if not d.Ts:
            d = c2d(d, obj["Ts"])
        if d.D.shape[0] != len(obj["OV"]) or np.abs(d.D).max(initial=0.0) > 0 or d.A.shape[0] < 1:
            raise ValueError("The disturbance model needs one output per plant output, states and no feedthrough")
        obj["OutputDisturbance"] = d
    _refresh_estimator(obj)
    return obj


def getoutdist(mpcobj):
    """Return the output-disturbance model of a controller as a sampled state-space model.

    The default is one integrator per output, driven by unit white noise.

    Example: d = getoutdist(mpc(ss(-1, 1, 1, 0), 0.1))
    """
    obj = _check(mpcobj)
    if obj["OutputDisturbance"] is not None:
        return obj["OutputDisturbance"]
    p = len(obj["OV"])
    return ss(np.eye(p), np.eye(p), np.eye(p), np.zeros((p, p)), obj["Ts"])


def getEstimator(mpcobj):
    """Return the estimator matrices (L, M, A, C) of the augmented plant-and-disturbance model.

    The observer is z+ = A z + B u + L (y - C z) with the correction M = A \\ L applied to the current sample:
    z_corrected = z + M (y - C z). A and C describe the states [plant; disturbance].

    Example: L, M, A, C = getEstimator(mpc(ss(-1, 1, 1, 0), 0.1))
    """
    obj = _check(mpcobj)
    a, _, c, _, _, _ = _augmented(obj)
    mg = obj["Estimator"]["M"]
    return a @ mg, mg.copy(), a, c


def setEstimator(mpcobj, L=None, M=None, StateNoise=None, DisturbanceNoise=None, MeasurementNoise=None):
    """Return a controller copy with a different observer.

    Supply the correction gain M (one row per augmented state, one column per output) together with L = A*M, or
    omit both to use the steady-state Kalman gain computed from the variances StateNoise (default 1e-4),
    DisturbanceNoise (1) and MeasurementNoise (1).

    Example: c = setEstimator(mpc(ss(-1, 1, 1, 0), 0.1), MeasurementNoise=0.1)
    """
    obj = copy.deepcopy(_check(mpcobj))
    a, _, c, _, n, nd = _augmented(obj)
    if L is not None or M is not None:
        if L is None or M is None:
            raise ValueError("Supply both L and M, or neither")
        mg = as_matrix(M, "M", column=True)
        lg = as_matrix(L, "L", column=True)
        if mg.shape != (n + nd, c.shape[0]) or lg.shape != mg.shape:
            raise ValueError("L and M must have one row per augmented state and one column per output")
        if not np.allclose(lg, a @ mg, atol=1e-8 * max(1.0, np.abs(lg).max())):
            raise ValueError("L must equal A*M for the current-sample correction form")
        if np.abs(np.linalg.eigvals(a - lg @ c)).max() >= 1:
            raise ValueError("The observer gain does not give a stable estimator")
        obj["Estimator"] = {"Mode": "custom", "M": mg}
        return obj
    est = {"Mode": "kalman", "StateNoise": 1e-4 if StateNoise is None else as_float(StateNoise, "StateNoise"),
           "DisturbanceNoise": 1.0 if DisturbanceNoise is None else as_float(DisturbanceNoise, "DisturbanceNoise"),
           "MeasurementNoise": 1.0 if MeasurementNoise is None else as_positive(MeasurementNoise, "MeasurementNoise")}
    if est["StateNoise"] < 0 or est["DisturbanceNoise"] < 0:
        raise ValueError("Noise variances must be nonnegative")
    obj["Estimator"] = est
    return _refresh_estimator(obj)


def mpcprops(mpcobj):
    """Summarize a controller as a dictionary of sizes, horizons, weights and constraint counts.

    Example: info = mpcprops(mpc(ss(-1, 1, 1, 0), 0.1, 10, 3, None, {'Min': -1, 'Max': 1}))
    """
    obj = _check(mpcobj)
    plant = obj["Plant"]
    count = lambda chans, keys: int(sum(np.isfinite(c[k]) for c in chans for k in keys))  # noqa: E731
    return {"Ts": obj["Ts"], "PredictionHorizon": obj["PredictionHorizon"], "ControlHorizon": obj["ControlHorizon"],
            "PlantStates": plant.A.shape[0], "Inputs": plant.D.shape[1], "Outputs": plant.D.shape[0],
            "DisturbanceStates": _augmented(obj)[5], "Weights": copy.deepcopy(obj["Weights"]),
            "MVConstraints": count(obj["MV"], ("Min", "Max", "RateMin", "RateMax")),
            "OVConstraints": count(obj["OV"], ("Min", "Max")), "Estimator": obj["Estimator"]["Mode"]}


def review(mpcobj):
    """Check a controller for common design problems and report them in a dictionary.

    Reported: Errors and Warnings (lists of messages) and Status ('ok', 'warning' or 'error'). Checks cover
    detectability of the augmented model, stability of the observer, weights and constraint consistency.

    Example: report = review(mpc(ss(-1, 1, 1, 0), 0.1, 10, 3))
    """
    obj = _check(mpcobj)
    errors, warnings = [], []
    a, b, c, _, n, nd = _augmented(obj)
    w = obj["Weights"]
    if not np.any(w["OutputVariables"] > 0):
        errors.append("All output weights are zero, so no output is controlled.")
    if np.any(w["OutputVariables"] == 0):
        warnings.append("Some outputs have zero weight and are not tracked.")
    if np.all(w["ManipulatedVariablesRate"] == 0) and np.all(w["ManipulatedVariables"] == 0):
        warnings.append("No input or input-rate weights: moves may be aggressive.")
    ctrb = np.hstack([np.linalg.matrix_power(obj["Plant"].A, k) @ obj["Plant"].B for k in range(n)]) if n else np.zeros((0, 0))
    if n and np.linalg.matrix_rank(ctrb) < n:
        warnings.append("The plant is not controllable; some states cannot be influenced by the inputs.")
    obs = np.vstack([c @ np.linalg.matrix_power(a, k) for k in range(n + nd)])
    if np.linalg.matrix_rank(obs) < n + nd:
        errors.append("The augmented model is not observable with the output disturbance model.")
    else:
        m = obj["Estimator"]["M"]
        if np.abs(np.linalg.eigvals(a - a @ m @ c)).max() >= 1 - 1e-12:
            errors.append("The estimator is not asymptotically stable.")
    if np.abs(np.linalg.eigvals(obj["Plant"].A)).max(initial=0.0) >= 1:
        warnings.append("The plant has marginally stable or unstable modes.")
    for k, ch in enumerate(obj["MV"]):
        if np.isfinite(ch["Min"]) and np.isfinite(ch["Max"]) and ch["Min"] == ch["Max"]:
            warnings.append(f"MV {k + 1} is fixed because Min equals Max.")
    status = "error" if errors else ("warning" if warnings else "ok")
    return {"Status": status, "Errors": errors, "Warnings": warnings}


MPC_COMMANDS = (mpc, mpcstate, mpcmove, mpcmoveopt, mpcmoveAdaptive, getconstraint, setconstraint, getname, setname,
                setterminal, setoutdist, getoutdist, getEstimator, setEstimator, mpcprops, review)
