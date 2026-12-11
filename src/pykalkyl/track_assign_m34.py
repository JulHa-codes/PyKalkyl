"""M34 tracking commands: covariance-intersection fusion, track assignment and polynomial trajectories."""

import heapq
import math

import numpy as np
from scipy import optimize
from scipy.optimize import linear_sum_assignment

from .comms_util_m28 import real, scalar
from .statistical_learning import _outputs


# ---------------------------------------------------------------- covariance fusion

def fusecovint(trackState, trackCov, minProp="det"):
    """Covariance-intersection fusion of M estimates; returns (fused state, fused covariance).

    trackState is N-by-M (one column per track) and trackCov is N-by-N-by-M. The inverse fused covariance is a convex
    combination of the inverse track covariances, with weights minimising the determinant ('det') or trace ('trace').

    Example: fusecovint([[1, 2], [2, 2]], [[[10, 10], [5, -5]], [[5, -5], [10, 10]]])
    """
    x = real(trackState, "trackState")
    p = real(trackCov, "trackCov")
    if x.ndim != 2:
        raise ValueError("trackState must be an N-by-M matrix")
    n, m = x.shape
    p = p.reshape(n, n, 1) if p.ndim == 2 else p
    if p.shape != (n, n, m):
        raise ValueError("trackCov must be N-by-N-by-M")
    kind = str(minProp).lower()
    if kind not in ("det", "trace"):
        raise ValueError("minProp must be 'det' or 'trace'")
    try:
        inv = [np.linalg.inv(p[:, :, k]) for k in range(m)]
    except np.linalg.LinAlgError:
        raise ValueError("Track covariances must be nonsingular") from None

    def fused(w):
        return np.linalg.inv(sum(wk * ik for wk, ik in zip(w, inv)))

    def cost(w):
        c = fused(np.abs(w) / np.sum(np.abs(w)))
        return math.log(np.linalg.det(c)) if kind == "det" else float(np.trace(c))

    if m == 1:
        w = np.ones(1)
    else:
        best = None
        starts = [np.full(m, 1.0 / m)] + [np.where(np.arange(m) == k, 0.7, 0.3 / (m - 1)) for k in range(m)]
        for w0 in starts:
            res = optimize.minimize(cost, w0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
            if best is None or res.fun < best.fun:
                best = res
        w = np.abs(best.x) / np.sum(np.abs(best.x))
    pf = fused(w)
    xf = pf @ sum(wk * ik @ x[:, k] for k, (wk, ik) in enumerate(zip(w, inv)))
    return xf, (pf + pf.T) / 2


# ---------------------------------------------------------------- track assignment

_BIG = 1e12


def _costs(cost, nonassign):
    c = real(cost, "costmatrix") if not np.any(np.isinf(np.asarray(cost, float))) else np.asarray(cost, float)
    if c.ndim != 2 or np.any(np.isnan(c)):
        raise ValueError("costmatrix must be a two-dimensional matrix without NaN")
    v = np.atleast_1d(real(nonassign, "costofnonassignment")).reshape(-1)
    if v.size == 1:
        cd = ct = v[0]
    elif v.size == 2:
        cd, ct = v
    else:
        raise ValueError("costofnonassignment must be a scalar or a [detections tracks] pair")
    return c, np.full(c.shape[0], float(ct)), np.full(c.shape[1], float(cd))


def _solve(cost, ct, cd, fixed_rows=(), forbid_rows=()):
    """Optimal assignment of the rows not in fixed_rows; returns (value, {row: col or None}) or None."""
    m, n = cost.shape
    fixed_cols = {c for r, c in fixed_rows if c is not None}
    rows = [i for i in range(m) if i not in {r for r, _ in fixed_rows}]
    cols = [j for j in range(n) if j not in fixed_cols]
    base = sum(cost[r, c] if c is not None else ct[r] for r, c in fixed_rows)
    nr, nc = len(rows), len(cols)
    if nr + nc == 0:
        return base, {r: c for r, c in fixed_rows}
    full = np.full((nr + nc, nr + nc), _BIG)
    sub = cost[np.ix_(rows, cols)] if nr and nc else np.zeros((nr, nc))
    full[:nr, :nc] = np.where(np.isfinite(sub), sub, _BIG)
    for a, r in enumerate(rows):
        full[a, nc + a] = _BIG if r in forbid_rows else ct[r]
    for b, c in enumerate(cols):
        full[nr + b, b] = cd[c]
    full[nr:, nc:] = 0
    ri, ci = linear_sum_assignment(full)
    total = full[ri, ci].sum()
    if total >= _BIG / 2:
        return None
    decision = {r: c for r, c in fixed_rows}
    for a, b in zip(ri, ci):
        if a < nr:
            decision[rows[a]] = cols[b] if b < nc else None
    return base + total, decision


def _format(decision, m, n):
    pairs = sorted((r, c) for r, c in decision.items() if c is not None)
    used = {c for _, c in pairs}
    asg = np.array([[r + 1, c + 1] for r, c in pairs], float).reshape(-1, 2)
    ur = np.array([r + 1 for r in range(m) if decision[r] is None], float).reshape(-1, 1)
    uc = np.array([c + 1 for c in range(n) if c not in used], float).reshape(-1, 1)
    return asg, ur, uc


def _assign_one(cost, nonassign, nargout):
    c, ct, cd = _costs(cost, nonassign)
    res = _solve(c, ct, cd)
    if res is None:
        raise ValueError("No feasible assignment exists")
    return _outputs(nargout, *_format(res[1], *c.shape))


def assignmunkres(costmatrix, costofnonassignment, *, nargout=1):
    """Globally optimal track-to-detection assignment (Hungarian method) with a cost for leaving rows or columns unassigned.

    costmatrix is tracks-by-detections (Inf forbids a pair); costofnonassignment is half the largest acceptable pair cost.
    Outputs: one-based [track detection] rows, unassigned tracks, unassigned detections.

    Example: assignmunkres([[0.1414, 1.5556, 2.0616], [1.2728, 0.1414, 1.118]], 0.2, nargout=3)
    """
    return _assign_one(costmatrix, costofnonassignment, nargout)


def assignjv(costmatrix, costofnonassignment, *, nargout=1):
    """Optimal track-to-detection assignment by the Jonker-Volgenant family of shortest-augmenting-path solvers.

    Arguments and outputs as in assignmunkres; both return a minimum-cost assignment.

    Example: assignjv([[1, 9], [8, 2]], 5, nargout=3)
    """
    return _assign_one(costmatrix, costofnonassignment, nargout)


def assignauction(costmatrix, costofnonassignment, *, nargout=1):
    """Optimal track-to-detection assignment (exact solution; an auction solver would reach the same minimum).

    Arguments and outputs as in assignmunkres.

    Example: assignauction([[1, 9], [8, 2]], 5, nargout=3)
    """
    return _assign_one(costmatrix, costofnonassignment, nargout)


def assignkbest(costmatrix, costofnonassignment, k=1, algorithm="jv", *, nargout=1):
    """The k lowest-cost assignments (Murty's ranking); each solution lists pairs, unassigned tracks and detections.

    costofnonassignment is a scalar or a [detections tracks] pair. algorithm is accepted and ignored: it does not
    change the (exact) result. Outputs: list of assignment matrices, list of unassigned tracks, list of unassigned
    detections and the vector of total costs.

    Example: assignkbest([[10, 5, 8, 9], [7, 99, 20, 99], [99, 21, 99, 99]], 100, 2, nargout=4)
    """
    if str(algorithm).lower() not in ("jv", "munkres", "auction", "matchpair"):
        raise ValueError("algorithm must be 'jv', 'munkres', 'auction' or 'matchpair'")
    kk = scalar(k, "k")
    if kk != int(kk) or kk < 1:
        raise ValueError("k must be a positive integer")
    c, ct, cd = _costs(costmatrix, costofnonassignment)
    return _kbest_exact(c, ct, cd, int(kk), nargout)


def _kbest_exact(cost, ct, cd, k, nargout):
    """Murty partitioning with explicit exclusion sets (authoritative result for assignkbest)."""
    m, n = cost.shape

    def solve(fixed, excluded):
        masked = cost.copy()
        forbid = set()
        for r, c in excluded:
            if c is None:
                forbid.add(r)
            else:
                masked[r, c] = np.inf
        return _solve(masked, ct, cd, tuple(fixed), tuple(forbid))

    root = solve((), ())
    if root is None:
        raise ValueError("No feasible assignment exists")
    heap = [(root[0], 0, (), (), root[1])]
    counter = 1
    results = []
    while heap and len(results) < k:
        value, _, fixed, excluded, decision = heapq.heappop(heap)
        results.append((value, decision))
        fixed_rows = {r for r, _ in fixed}
        accum = list(fixed)
        for r in [i for i in range(m) if i not in fixed_rows]:
            ex = tuple(excluded) + ((r, decision[r]),)
            child = solve(accum, ex)
            if child is not None:
                heapq.heappush(heap, (child[0], counter, tuple(accum), ex, child[1]))
                counter += 1
            accum.append((r, decision[r]))
    formatted = [_format(d, m, n) for _, d in results]
    costs = np.array([v for v, _ in results], float).reshape(-1, 1)
    return _outputs(nargout, [f[0] for f in formatted], [f[1] for f in formatted], [f[2] for f in formatted], costs)


# ---------------------------------------------------------------- polynomial trajectories

def _boundary(value, name, n, p):
    if value is None:
        return np.zeros(n), np.zeros(n)
    a = np.asarray(value, float)
    if a.shape != (n, p):
        raise ValueError(f"{name} must be {n}-by-{p}")
    if p > 2 and not np.all(np.isnan(a[:, 1:-1])):
        raise ValueError(f"{name} may only constrain the first and last waypoint")
    return np.nan_to_num(a[:, 0], nan=0.0), np.nan_to_num(a[:, -1], nan=0.0)


def _poly_traj(waypoints, timepoints, numsamples, s, bcs, nargout):
    w = real(waypoints, "waypoints")
    if w.ndim != 2 or w.shape[1] < 2:
        raise ValueError("waypoints must be an n-by-p matrix with at least two waypoints")
    n, p = w.shape
    t = real(timepoints, "timepoints").reshape(-1)
    if t.size != p or np.any(np.diff(t) <= 0):
        raise ValueError("timepoints must be strictly increasing with one entry per waypoint")
    ns = scalar(numsamples, "numSamples")
    if ns != int(ns) or ns < 2:
        raise ValueError("numSamples must be an integer >= 2")
    ns = int(ns)
    deg = 2 * s - 1
    k = deg + 1
    seg = p - 1
    dur = np.diff(t)
    a = np.zeros((k * seg, k * seg))
    rhs = np.zeros((k * seg, n))
    row = 0
    fact = [math.factorial(i) for i in range(k + 1)]

    def deriv_row(i, order, at_end):
        r = np.zeros(k * seg)
        for j in range(order, k):
            r[i * k + j] = fact[j] / fact[j - order] / dur[i] ** order * (1.0 if at_end else (1.0 if j == order else 0.0))
        return r

    for i in range(seg):
        a[row, i * k] = 1
        rhs[row] = w[:, i]
        row += 1
        a[row, i * k:(i + 1) * k] = 1
        rhs[row] = w[:, i + 1]
        row += 1
    for i in range(1, seg):
        for d in range(1, 2 * s - 1):
            a[row] = deriv_row(i - 1, d, True) - deriv_row(i, d, False)
            row += 1
    for d in range(1, s):
        start, end = bcs[d - 1]
        a[row] = deriv_row(0, d, False)
        rhs[row] = start
        row += 1
        a[row] = deriv_row(seg - 1, d, True)
        rhs[row] = end
        row += 1
    try:
        coef = np.linalg.solve(a, rhs).reshape(seg, k, n)
    except np.linalg.LinAlgError:
        raise ValueError("The trajectory problem is singular for these time points") from None
    ts = np.linspace(t[0], t[-1], ns)
    idx = np.clip(np.searchsorted(t, ts, side="right") - 1, 0, seg - 1)
    tau = (ts - t[idx]) / dur[idx]
    outs = []
    for d in range(4):
        v = np.zeros((n, ns))
        for j in range(d, k):
            v += (coef[idx, j, :].T * (fact[j] / fact[j - d]) * tau ** (j - d)) / dur[idx] ** d
        outs.append(v)
    local = np.zeros((seg * n, k))
    for i in range(seg):
        for dim in range(n):
            local[i * n + dim] = (coef[i, :, dim] / dur[i] ** np.arange(k))[::-1]
    pp = {"form": "pp", "breaks": t.copy(), "coefs": local, "pieces": seg, "order": k, "dim": n}
    return _outputs(nargout, outs[0], outs[1], outs[2], outs[3], pp, t.copy(), ts)


def minjerkpolytraj(waypoints, timePoints, numSamples, *, VelocityBoundaryCondition=None,
                    AccelerationBoundaryCondition=None, JerkBoundaryCondition=None, nargout=1):
    """Piecewise quintic trajectory through waypoints (n-by-p) at timePoints that minimises the integrated squared jerk.

    Velocity and acceleration are zero at both ends unless the boundary-condition arguments (n-by-p, only first and last
    column used) say otherwise. Outputs: q, qd, qdd, qddd (n-by-numSamples), pp (piecewise polynomial dict), tPoints, tSamples.

    Example: minjerkpolytraj([[0, 1, 3], [0, 2, 0]], [0, 1, 3], 7, nargout=2)
    """
    if JerkBoundaryCondition is not None and np.any(np.asarray(JerkBoundaryCondition, float)[~np.isnan(np.asarray(JerkBoundaryCondition, float))] != 0):
        raise ValueError("A nonzero JerkBoundaryCondition is not supported for the minimum-jerk quintic")
    w = real(waypoints, "waypoints")
    n, p = (w.shape if w.ndim == 2 else (0, 0))
    bcs = [_boundary(VelocityBoundaryCondition, "VelocityBoundaryCondition", n, p),
           _boundary(AccelerationBoundaryCondition, "AccelerationBoundaryCondition", n, p)]
    return _poly_traj(waypoints, timePoints, numSamples, 3, bcs, nargout)


def minsnappolytraj(waypoints, timePoints, numSamples, *, VelocityBoundaryCondition=None,
                    AccelerationBoundaryCondition=None, JerkBoundaryCondition=None, nargout=1):
    """Piecewise degree-7 trajectory through waypoints (n-by-p) at timePoints that minimises the integrated squared snap.

    Velocity, acceleration and jerk are zero at both ends unless the boundary-condition arguments are given (n-by-p, only
    first and last column used). Outputs as in minjerkpolytraj.

    Example: minsnappolytraj([[0, 1, 3], [0, 2, 0]], [0, 1, 3], 7, nargout=2)
    """
    w = real(waypoints, "waypoints")
    n, p = (w.shape if w.ndim == 2 else (0, 0))
    bcs = [_boundary(VelocityBoundaryCondition, "VelocityBoundaryCondition", n, p),
           _boundary(AccelerationBoundaryCondition, "AccelerationBoundaryCondition", n, p),
           _boundary(JerkBoundaryCondition, "JerkBoundaryCondition", n, p)]
    return _poly_traj(waypoints, timePoints, numSamples, 4, bcs, nargout)
