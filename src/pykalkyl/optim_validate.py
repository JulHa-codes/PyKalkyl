"""Validation of Optimizer Studio results: report, profiles and figures (see STUDIO.md).

`report` computes the statistics the desktop shows after a run: goodness of
fit per split, the parameter covariance s²(JᵀJ)⁺ with standard errors,
t-based confidence intervals and p values, correlations, residual tests and
local sensitivities in fit mode; active constraints with estimated
multipliers, the gradient and the Hessian spectrum in minimize mode.
`profiles` traces the objective along one parameter and `figures` draws the
standard plots into the session's figure collection.
"""

import math
import sys

import numpy as np

from .optim_studio import HISTORY_POINTS, _jacobian, _thin, build_problem, solve, solver_entry
from .studio_files import json_safe

FIGURES = ("parity", "residuals", "histogram", "fit", "convergence", "correlation", "profiles", "multistart")
# Relative singular value below which a parameter direction counts as not identifiable.
RANK_TOL = 1e-8
# Relative slack below which an inequality counts as active.
ACTIVE_TOL = 1e-5
SERIES_POINTS = 2000

_FALLBACK_STORE = None


def _float(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


# Fit statistics

def covariance(result):
    """Parameter covariance s²(JᵀJ)⁺ of a fit result with rank diagnostics.

    Returns {names, cov, se, dof, s2, sse, identifiable, condition, involved,
    warnings}; `involved` lists parameters in rank-deficient directions.
    """
    problem = result.problem
    names = list(problem.free_names)
    jac = np.zeros((0, len(names))) if result.jacobian is None else np.asarray(result.jacobian, float)
    residual = problem.raw_residuals(result.x)
    m, p = jac.shape
    sse = float(np.sum(residual[np.isfinite(residual)] ** 2))
    dof = m - p
    s2 = sse / dof if dof > 0 else math.nan
    warnings = []
    out = {"names": names, "cov": np.full((p, p), np.nan), "se": np.full(p, np.nan), "dof": dof, "s2": s2,
           "sse": sse, "identifiable": True, "condition": None, "involved": [], "warnings": warnings}
    if p == 0:
        return out
    if not np.isfinite(jac).all():
        out["identifiable"] = False
        warnings.append("The model is not finite near the optimum; the covariance is unavailable")
        return out
    norms = np.linalg.norm(jac, axis=0)
    safe = np.where(norms > 0, norms, 1.0)
    _, sv, vt = np.linalg.svd(jac / safe, full_matrices=True)
    sv = np.concatenate((sv, np.zeros(p - sv.size)))
    tol = RANK_TOL * sv[0] if sv[0] > 0 else math.inf
    keep = sv > tol
    rank = int(keep.sum())
    out["condition"] = float(sv[0] / sv[-1]) if sv[-1] > 0 else math.inf
    inverse = (vt[keep].T / sv[keep] ** 2) @ vt[keep]
    cov = s2 * inverse / np.outer(safe, safe)
    involved = set(np.flatnonzero(norms == 0))
    for row in vt[~keep]:
        involved.update(np.flatnonzero(np.abs(row) > 0.1))
    involved = sorted(involved)
    se = np.sqrt(np.where(np.diag(cov) >= 0, np.diag(cov), np.nan))
    if rank < p or involved:
        out["identifiable"] = False
        se[involved] = np.nan
        cov[involved, :] = np.nan
        cov[:, involved] = np.nan
        listed = ", ".join(names[i] for i in involved)
        warnings.append(f"The parameters {listed} cannot be determined independently from the data (rank "
                        f"{rank} of {p}); their standard errors are not meaningful")
    elif out["condition"] > 1e8:
        warnings.append(f"The fit is ill-conditioned (condition number {out['condition']:.3g}); standard errors "
                        "may be unreliable")
    if dof <= 0:
        warnings.append("Not more observations than free parameters; standard errors are unavailable")
    if problem.loss != "linear":
        warnings.append("Standard errors assume the linear loss; they are approximate for robust losses")
    out.update(cov=cov, se=se, involved=[names[i] for i in involved])
    return out


def _metrics(problem, full, mask, n_free):
    if mask is None or not np.any(mask):
        return None
    prediction = problem._model_matrix(full)[mask]
    observed, weights = problem.Y[mask], problem.W[mask]
    error = observed - prediction
    ok = np.isfinite(error) & (weights > 0)
    n = int(ok.sum())
    if n == 0:
        return None
    ss_res = float(np.sum(error[ok] ** 2))
    ss_tot = 0.0
    for j in range(observed.shape[1]):
        column = observed[ok[:, j], j]
        if column.size:
            ss_tot += float(np.sum((column - column.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    adj = 1.0 - (1.0 - r2) * (n - 1) / (n - n_free - 1) if r2 is not None and n - n_free - 1 > 0 else None
    sse_w = float(np.sum((weights * error ** 2)[ok]))
    k = n_free + 1
    aic = bic = None
    if sse_w > 0:
        base = n * math.log(sse_w / n)
        aic, bic = base + 2 * k, base + k * math.log(n)
    return {"n": n, "r2": r2, "adj_r2": adj, "rmse": math.sqrt(ss_res / n), "mae": float(np.mean(np.abs(error[ok]))),
            "aic": aic, "bic": bic}


def _durbin_watson(problem, full):
    residual = (problem._sqrtw * (problem.Y - problem._model_matrix(full)))[problem.train_mask]
    values = []
    for column in residual.T:
        column = column[np.isfinite(column)]
        denominator = float(np.sum(column ** 2))
        if column.size > 2 and denominator > 0:
            values.append(float(np.sum(np.diff(column) ** 2)) / denominator)
    return float(np.mean(values)) if values else None


def _shapiro(residual):
    from scipy import stats

    residual = residual[np.isfinite(residual)]
    if not 3 <= residual.size <= 5000 or np.ptp(residual) == 0:
        return None
    return _float(stats.shapiro(residual).pvalue)


def _series(problem, full):
    rows = np.flatnonzero(problem.valid_mask)
    prediction = problem._model_matrix(full)
    observed, predicted, labels = [], [], []
    for j in range(problem.n_outputs):
        observed.append(problem.Y[rows, j])
        predicted.append(prediction[rows, j])
        labels.extend("validation" if problem.val_mask[i] else "train" for i in rows)
    observed = np.concatenate(observed) if observed else np.zeros(0)
    predicted = np.concatenate(predicted) if predicted else np.zeros(0)
    index = np.arange(observed.size)
    if observed.size > SERIES_POINTS:
        index = np.unique(np.linspace(0, observed.size - 1, SERIES_POINTS).round().astype(int))
    return {"observed": observed[index], "predicted": predicted[index],
            "residuals": (observed - predicted)[index], "split": [labels[i] for i in index]}


# Constraints and optimality

def _constraint_gradients(problem, z):
    """Gradients (rows) of every constraint value w.r.t. the unscaled free parameters."""
    rows = []
    if problem.has_linear:
        rows.append(problem.lin_full[:, problem.free])
    if problem.has_nonlinear:
        p = problem.full(z)[problem.free]

        def values(q):
            return problem.nonlinear_values(q / problem.free_scale)

        rows.append(_jacobian(values, p, problem.lower[problem.free], problem.upper[problem.free],
                              problem.free_scale))
    return np.vstack(rows) if rows else np.zeros((0, problem.free.size))


def _constraint_table(result, z):
    problem = result.problem
    rows = problem.constraint_rows(z)
    if not rows:
        return [], []
    gradient = problem.gradient(z) if problem.free.size else np.zeros(0)
    jac = _constraint_gradients(problem, z)
    active_rows, directions = [], []
    for index, row in enumerate(rows):
        slack = abs(row["value"] - row["rhs"])
        active = row["sense"] == "==" or slack <= ACTIVE_TOL * (1.0 + abs(row["rhs"])) or row["violation"] > 0
        row["active"] = bool(active)
        if active:
            active_rows.append(index)
            directions.append(-jac[index] if row["sense"] == ">=" else jac[index])
    p = problem.full(z)
    for side, bounds, sign in (("lower", problem.lower, -1.0), ("upper", problem.upper, 1.0)):
        for k, i in enumerate(problem.free):
            if result.active.get(problem.names[i]) == side:
                direction = np.zeros(problem.free.size)
                direction[k] = sign
                directions.append(direction)
    multipliers = np.zeros(len(directions))
    if directions and gradient.size:
        matrix = np.array(directions).T
        multipliers = np.linalg.lstsq(matrix, -gradient, rcond=None)[0]
    for k, index in enumerate(active_rows):
        rows[index]["multiplier"] = float(multipliers[k])
    for row in rows:
        row.setdefault("multiplier", 0.0)
    table = [{"label": row["label"], "value": row["value"], "rhs": row["rhs"], "sense": row["sense"],
              "active": row["active"], "violation": row["violation"], "multiplier": row["multiplier"]}
             for row in rows]
    return table, [row["label"] for row in rows if row["active"]]


def _distinct_optima(result):
    """Label multi-start results with the index of their distinct optimum (ordered by value)."""
    starts = result.multistart or []
    if not starts:
        return [], 0
    problem = result.problem
    scales = problem.scales
    order = sorted(range(len(starts)), key=lambda k: (not starts[k].get("feasible", True), starts[k]["fun"]))
    centers, labels = [], {}
    for k in order:
        point = np.array([starts[k]["params"][name] for name in problem.names])
        for label, center in enumerate(centers):
            if np.all(np.abs(point - center) <= 1e-3 * np.maximum(scales, np.abs(center))):
                labels[k] = label
                break
        else:
            labels[k] = len(centers)
            centers.append(point)
    table = [{"start": item["start"], "fun": item["fun"], "status": item["status"], "params": item["params"],
              "optimum": labels[k], "nfev": item.get("nfev"), "feasible": item.get("feasible", True)}
             for k, item in enumerate(starts)]
    return table, len(centers)


# Report

def report(result, figures=(), plots=None):
    """Optimizer report of an `OptimResult` (STUDIO.md "Optimizer report"), JSON-safe.

    `figures` names figures to draw as well (see `FIGURES`); their ids are in
    the "figures" field. `plots` is a PlotStore or Session (default: the
    current session's figures).
    """
    from scipy import stats

    problem = result.problem
    spec = result.spec
    fit = problem.mode == "fit"
    confidence = spec["validation"]["confidence"]
    z = problem.pack(result.x)
    full = np.asarray(result.x, float)
    free_names = list(problem.free_names)
    warnings = list(result.warnings)
    diagnostics = {"identifiable": None, "condition": None, "durbin_watson": None, "shapiro_p": None,
                   "gradient_norm": None, "hessian_eigenvalues": None, "warnings": warnings}
    metrics = {"train": None, "validation": None}
    correlation = {"names": free_names, "matrix": None}
    sensitivity = []
    series = {"observed": [], "predicted": [], "residuals": [], "split": []}
    estimates = {name: {"se": None, "ci_low": None, "ci_high": None, "t": None, "p": None} for name in problem.names}

    if fit:
        n_free = problem.free.size
        metrics = {"train": _metrics(problem, full, problem.train_mask, n_free),
                   "validation": _metrics(problem, full, problem.val_mask, n_free)}
        stat = covariance(result)
        warnings.extend(stat["warnings"])
        diagnostics.update(identifiable=stat["identifiable"], condition=_float(stat["condition"]))
        dof = stat["dof"]
        tcrit = float(stats.t.ppf(0.5 + confidence / 2, dof)) if dof > 0 else math.nan
        for k, name in enumerate(free_names):
            estimate, se = result.params[name], stat["se"][k]
            if np.isfinite(se) and se > 0:
                tvalue = estimate / se
                estimates[name] = {"se": se, "ci_low": estimate - tcrit * se, "ci_high": estimate + tcrit * se,
                                   "t": tvalue, "p": float(2 * stats.t.sf(abs(tvalue), dof))}
            elif np.isfinite(se):
                estimates[name]["se"] = se
        se = stat["se"]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = stat["cov"] / np.outer(se, se)
        if corr.size:
            np.fill_diagonal(corr, np.where(np.isfinite(se), 1.0, np.nan))
            correlation["matrix"] = np.clip(corr, -1.0, 1.0)
        diagnostics["durbin_watson"] = _durbin_watson(problem, full)
        diagnostics["shapiro_p"] = _shapiro(problem.raw_residuals(full))
        jac = np.asarray(result.jacobian, float)
        residual = problem.raw_residuals(full)
        if jac.size and np.isfinite(jac).all() and np.isfinite(residual).all():
            diagnostics["gradient_norm"] = float(np.linalg.norm(2 * jac.T @ residual))
            diagnostics["hessian_eigenvalues"] = np.linalg.eigvalsh(2 * jac.T @ jac)
            fitted = problem._sqrtw * problem._model_matrix(full)
            norm = float(np.linalg.norm(fitted[problem.train_mask]))
            for k, name in enumerate(free_names):
                typical = abs(result.params[name]) or problem.free_scale[k]
                value = typical * float(np.linalg.norm(jac[:, k])) / norm if norm > 0 else None
                sensitivity.append({"name": name, "value": value})
        series = _series(problem, full)
        if diagnostics["durbin_watson"] is not None and not 1.0 <= diagnostics["durbin_watson"] <= 3.0:
            warnings.append(f"The residuals are autocorrelated (Durbin–Watson {diagnostics['durbin_watson']:.2f}); "
                            "the model may miss a systematic trend")
    elif problem.free.size:
        gradient = problem.gradient(z)
        diagnostics["gradient_norm"] = float(np.linalg.norm(gradient))
        if problem.free.size <= 30:
            hessian = problem.hessian(z)
            if np.isfinite(hessian).all():
                eigen = np.linalg.eigvalsh(hessian)
                diagnostics["hessian_eigenvalues"] = eigen
                largest = float(np.max(np.abs(eigen)))
                smallest = float(np.min(np.abs(eigen)))
                diagnostics["condition"] = largest / smallest if smallest > 0 else None
                if eigen[0] < -1e-6 * max(largest, 1e-300) and not any(result.active.values()):
                    warnings.append("The Hessian has a negative eigenvalue: the point may be a saddle, not a "
                                    "minimum")
        value = result.fun
        for k, name in enumerate(free_names):
            typical = abs(result.params[name]) or problem.free_scale[k]
            sensitivity.append({"name": name, "value": abs(gradient[k]) * typical / abs(value) if value else None})

    constraints, active = _constraint_table(result, z) if problem.constraint_info else ([], [])
    multistart, distinct = _distinct_optima(result)
    if distinct > 1:
        warnings.append(f"Multi-start found {distinct} distinct optima; the best one is reported")
    fixed = set(problem.names[i] for i in np.flatnonzero(problem.fixed_mask))
    params = []
    for name in problem.names:
        entry = {"name": name, "estimate": result.params[name], **estimates[name], "fixed": name in fixed,
                 "at_bound": result.active.get(name)}
        params.append(entry)
    bounded = [name for name, side in result.active.items() if side]
    if bounded and fit:
        warnings.append("At a bound: " + ", ".join(bounded) + "; their confidence intervals ignore the bound")
    history = result.history if len(result.history) <= HISTORY_POINTS else \
        [dict(item) for item in _thin(result.history, HISTORY_POINTS)]
    out = {"mode": problem.mode, "status": result.status, "message": result.message, "solver": result.solver,
           "nfev": result.nfev, "elapsed": result.elapsed, "fun": result.fun, "params": params, "metrics": metrics,
           "correlation": correlation, "diagnostics": diagnostics, "constraints": constraints,
           "sensitivity": sensitivity, "history": history, "multistart": multistart, "series": series}
    out = json_safe(out)
    out["figures"] = _draw(result, figures, plots) if figures else []
    return out


# Profiles

def _profile_solver(result):
    entry = solver_entry(result.solver)
    problem = result.problem
    if entry["family"] == "least_squares":
        return "least_squares"
    if entry["family"] == "local" and result.solver != "fminbnd":
        return result.solver
    return "slsqp" if problem.constraint_info else "lbfgsb"


def profiles(result, parameter, points=21, job=None):
    """Objective profile along one free parameter.

    Fit mode: profile likelihood, re-optimizing the other free parameters
    with a solver of the same family at each value; `threshold` is the
    F-based confidence limit SSE·(1 + F(conf; 1, n−p)/(n−p)). Minimize mode:
    a 1-D slice with the other parameters at the optimum (threshold None).
    Returns {parameter, estimate, values, objective, threshold, status}.
    """
    from scipy import stats

    from .jobs import JobStopped

    problem = result.problem
    if parameter not in problem.free_names:
        raise ValueError(f"{parameter!r} is not a free parameter of this result")
    k = problem.free_names.index(parameter)
    index = int(problem.free[k])
    points = max(int(points), 3)
    estimate = result.params[parameter]
    scale = problem.scales[index]
    fit = problem.mode == "fit"
    half = None
    threshold = None
    if fit:
        stat = covariance(result)
        se = stat["se"][k]
        if np.isfinite(se) and se > 0:
            half = 3.0 * se
        if stat["dof"] > 0:
            confidence = result.spec["validation"]["confidence"]
            threshold = result.fun * (1.0 + float(stats.f.ppf(confidence, 1, stat["dof"])) / stat["dof"])
    if half is None:
        half = 0.2 * max(abs(estimate), scale)
    low = max(estimate - half, problem.lower[index])
    high = min(estimate + half, problem.upper[index])
    if high <= low:
        low, high = estimate - half, estimate + half
    values = np.linspace(low, high, points)
    centre = int(np.argmin(np.abs(values - estimate)))
    objective = np.full(points, np.nan)
    others = problem.free.size > 1 and fit
    solver_id = _profile_solver(result) if others else None
    options = result.spec["solver"]["options"] if solver_id == result.solver else None
    status = "finished"
    done = 0

    def evaluate(value, warm):
        if not others:
            params = dict(result.params)
            params[parameter] = value
            return problem.objective(problem.pack(params)), warm
        spec = dict(result.spec)
        spec["parameters"] = []
        for item in result.spec["parameters"]:
            item = dict(item)
            if item["name"] == parameter:
                item.update(initial=float(value), fixed=True)
            elif not item["fixed"]:
                start = warm[item["name"]]
                if item["lower"] is not None:
                    start = max(start, item["lower"])
                if item["upper"] is not None:
                    start = min(start, item["upper"])
                item["initial"] = float(start)
            spec["parameters"].append(item)
        spec["solver"] = {**result.spec["solver"], "multistart": {"count": 0, "seed": 0}}
        sub = build_problem(spec, problem.data, model=problem.model_function)
        solved = solve(sub, solver_id, options, problem.loss)
        return solved.fun, solved.params

    try:
        warm = dict(result.params)
        for order in (range(centre, points), range(centre - 1, -1, -1)):
            if order.start != centre:
                warm = start_warm
            for i in order:
                objective[i], warm = evaluate(values[i], warm)
                if i == centre:
                    start_warm = warm
                done += 1
                if job is not None:
                    job.report(done, parameter=parameter, value=float(values[i]), objective=float(objective[i]))
    except JobStopped:
        status = "stopped"
        if job is not None:
            job.finish("stopped", {"parameter": parameter, "points": done})
    keep = np.isfinite(objective) if status == "stopped" else np.ones(points, bool)
    out = json_safe({"parameter": parameter, "estimate": estimate, "values": values[keep],
                     "objective": objective[keep], "threshold": threshold, "status": status})
    if status == "finished":
        result.profiles[parameter] = out
    return out


# Figures

def _plot_store(plots):
    """The PlotStore to draw into: explicit, the calling session's, or a private fallback."""
    global _FALLBACK_STORE
    if plots is not None:
        return getattr(plots, "plots", plots)
    frame = sys._getframe(1)
    while frame is not None:
        session = getattr(frame.f_globals, "session", None)
        if session is None:
            candidate = frame.f_locals.get("self")
            if hasattr(candidate, "plots") and hasattr(candidate, "namespace"):
                session = candidate
        if session is not None and hasattr(session, "plots"):
            return session.plots
        frame = frame.f_back
    if _FALLBACK_STORE is None:
        from .plots import PlotStore

        _FALLBACK_STORE = PlotStore()
    return _FALLBACK_STORE


def _colors():
    from .plot_types import LINE_COLORS

    return LINE_COLORS


def _fit_rows(problem, full):
    prediction = problem._model_matrix(full)
    observed = problem.Y
    rows = np.flatnonzero(problem.valid_mask)
    return rows, observed, prediction


def _figure_parity(store, result):
    problem = result.problem
    if problem.mode != "fit":
        return None
    colors = _colors()
    rows, observed, prediction = _fit_rows(problem, result.x)
    number = store.figure()
    store.hold("on")
    values = []
    for label, mask, color in (("Training", problem.train_mask, colors[0]),
                               ("Validation", problem.val_mask, colors[1])):
        if mask.any():
            obs, pred = observed[mask].ravel(), prediction[mask].ravel()
            ok = np.isfinite(obs) & np.isfinite(pred)
            store.scatter(obs[ok], pred[ok], 24, color, "filled", DisplayName=label)
            values.append(np.concatenate((obs[ok], pred[ok])))
    if values:
        joined = np.concatenate(values)
        lo, hi = float(joined.min()), float(joined.max())
        store.plot([lo, hi], [lo, hi], "--", Color=colors[6], DisplayName="Ideal")
    store.xlabel("Observed")
    store.ylabel("Predicted")
    store.title(f"Predicted vs. observed ({result.name})")
    store.legend(Location="northwest")
    store.grid("on")
    return number


def _figure_residuals(store, result):
    problem = result.problem
    if problem.mode != "fit":
        return None
    colors = _colors()
    rows, observed, prediction = _fit_rows(problem, result.x)
    number = store.figure()
    residual = observed - prediction
    store.subplot(2, 1, 1)
    store.hold("on")
    labels = []
    for label, mask, color in (("Training", problem.train_mask, colors[0]),
                               ("Validation", problem.val_mask, colors[1])):
        if mask.any():
            pred, res = prediction[mask].ravel(), residual[mask].ravel()
            ok = np.isfinite(pred) & np.isfinite(res)
            store.scatter(pred[ok], res[ok], 20, color, "filled", DisplayName=label)
            labels.append(label)
    store.yline(0, "--k")
    store.xlabel("Predicted")
    store.ylabel("Residual")
    store.title("Residuals vs. predicted")
    store.legend(labels)
    store.subplot(2, 1, 2)
    store.hold("on")
    index = np.arange(problem.n_rows)
    for label, mask, color in (("Training", problem.train_mask, colors[0]),
                               ("Validation", problem.val_mask, colors[1])):
        if mask.any():
            for j in range(problem.n_outputs):
                res = residual[mask, j]
                ok = np.isfinite(res)
                store.plot(index[mask][ok], res[ok], "o", Color=color, MarkerSize=4)
    store.yline(0, "--k")
    store.xlabel("Row")
    store.ylabel("Residual")
    store.title("Residuals vs. row")
    return number


def _figure_histogram(store, result):
    problem = result.problem
    if problem.mode != "fit":
        return None
    rows, observed, prediction = _fit_rows(problem, result.x)
    residual = (observed - prediction)[problem.train_mask].ravel()
    residual = residual[np.isfinite(residual)]
    if not residual.size:
        return None
    number = store.figure()
    store.histogram(residual, "auto")
    store.xlabel("Residual (observed − predicted)")
    store.ylabel("Count")
    store.title("Residual distribution (training rows)")
    return number


def _figure_fit(store, result):
    from scipy import stats

    problem = result.problem
    if problem.mode != "fit" or len(problem.input_names) != 1:
        return None
    name = problem.input_names[0]
    x = problem.inputs[name]
    if x.ndim != 1:
        return None
    colors = _colors()
    valid = problem.valid_mask
    grid = np.linspace(float(x[valid].min()), float(x[valid].max()), 200)
    full = np.asarray(result.x, float)

    def curve(params_free):
        values = full.copy()
        values[problem.free] = params_free
        return np.asarray(problem.predict(values, inputs={name: grid}), float).reshape(grid.size, -1)

    predicted = curve(full[problem.free])
    band = None
    stat = covariance(result)
    if problem.free.size and stat["dof"] > 0 and np.isfinite(stat["cov"]).all():
        jac = _jacobian(lambda p: curve(p).ravel(), full[problem.free], problem.lower[problem.free],
                        problem.upper[problem.free], problem.free_scale)
        variance = np.einsum("ij,jk,ik->i", jac, stat["cov"], jac).reshape(predicted.shape)
        noise = stat["s2"] / float(np.mean(problem.W[problem.train_mask]))
        tcrit = float(stats.t.ppf(0.5 + result.spec["validation"]["confidence"] / 2, stat["dof"]))
        band = tcrit * np.sqrt(np.maximum(variance, 0.0) + noise)
    number = store.figure()
    store.hold("on")
    labels = []
    confidence = int(round(100 * result.spec["validation"]["confidence"]))
    for j in range(problem.n_outputs):
        color = colors[j % len(colors)]
        label = problem.output_labels[j]
        for split, mask, filled in (("training", problem.train_mask, "filled"), ("validation", problem.val_mask,
                                                                                False)):
            if mask.any():
                store.scatter(x[mask], problem.Y[mask, j], 20, color, filled)
                labels.append(f"{label} ({split})")
        store.plot(grid, predicted[:, j], "-", Color=color, LineWidth=1.8)
        labels.append(f"{label} model")
        if band is not None:
            store.plot(grid, predicted[:, j] + band[:, j], "--", Color=color)
            labels.append(f"{confidence} % prediction band")
    if band is not None:  # lower band edges last so the legend skips them
        for j in range(problem.n_outputs):
            store.plot(grid, predicted[:, j] - band[:, j], "--", Color=colors[j % len(colors)])
    store.xlabel(name)
    store.ylabel(", ".join(problem.output_names))
    store.title(f"Model fit ({result.name})")
    store.legend(labels)
    store.grid("on")
    return number


def _figure_convergence(store, result):
    points = [(item["step"], item["best"]) for item in result.history if item["best"] is not None]
    if not points:
        return None
    steps, best = (np.array(values, float) for values in zip(*points))
    number = store.figure()
    if np.all(best > 0):
        store.semilogy(steps, best, "-", Color=_colors()[0], LineWidth=1.5)
    else:
        store.plot(steps, best, "-", Color=_colors()[0], LineWidth=1.5)
    store.xlabel("Objective evaluations")
    store.ylabel("Best objective")
    store.title(f"Convergence ({result.solver_label})")
    store.grid("on")
    return number


def _figure_correlation(store, result):
    problem = result.problem
    if problem.mode != "fit" or problem.free.size < 2:
        return None
    stat = covariance(result)
    se = stat["se"]
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = stat["cov"] / np.outer(se, se)
    np.fill_diagonal(corr, 1.0)
    corr = np.where(np.isfinite(corr), np.clip(corr, -1, 1), 0.0)
    number = store.figure()
    store.imagesc(corr, [-1, 1])
    store.colorbar()
    ticks = list(range(1, problem.free.size + 1))
    store.xticks(ticks)
    store.yticks(ticks)
    store.xticklabels(problem.free_names)
    store.yticklabels(problem.free_names)
    store.title("Parameter correlation")
    return number


def _figure_profiles(store, result):
    problem = result.problem
    names = problem.free_names[:9]
    if not names:
        return None
    curves = [result.profiles.get(name) or profiles(result, name, points=15) for name in names]
    columns = int(math.ceil(math.sqrt(len(names))))
    rows = int(math.ceil(len(names) / columns))
    number = store.figure()
    color = _colors()[0]
    for position, (name, data) in enumerate(zip(names, curves), start=1):
        store.subplot(rows, columns, position)
        store.hold("on")
        values = np.asarray(data["values"], float)
        objective = np.array([np.nan if v is None else v for v in data["objective"]], float)
        store.plot(values, objective, "-o", Color=color, MarkerSize=3)
        if data["threshold"] is not None:
            store.yline(data["threshold"], "--", Color=_colors()[1])
        store.xline(data["estimate"], ":k")
        store.xlabel(name)
        store.ylabel("Objective")
    store.sgtitle("Objective profiles")
    return number


def _figure_multistart(store, result):
    if not result.multistart:
        return None
    values = np.array([item["fun"] for item in result.multistart], float)
    ok = np.isfinite(values)
    if not ok.any():
        return None
    ranked = np.sort(values[ok])
    number = store.figure()
    store.bar(np.arange(1, ranked.size + 1), ranked)
    store.xlabel("Start (ranked by objective)")
    store.ylabel("Final objective")
    store.title(f"Multi-start results ({ranked.size} starts)")
    store.grid("on")
    return number


_FIGURE_FUNCTIONS = {"parity": _figure_parity, "residuals": _figure_residuals, "histogram": _figure_histogram,
                     "fit": _figure_fit, "convergence": _figure_convergence, "correlation": _figure_correlation,
                     "profiles": _figure_profiles, "multistart": _figure_multistart}


def figures(result, names=FIGURES, plots=None):
    """Draw validation figures for a result; return the new figure ids.

    Names: parity, residuals, histogram, fit, convergence, correlation,
    profiles, multistart. Figures that do not apply (e.g. "fit" without a
    single 1-D input, "multistart" without starts) are skipped. `plots` is a
    PlotStore or Session; by default the figures go to the calling session.
    """
    if isinstance(names, str):
        names = [names]
    unknown = [name for name in names if name not in _FIGURE_FUNCTIONS]
    if unknown:
        raise ValueError(f"Unknown figure {unknown[0]!r}; choose from {', '.join(FIGURES)}")
    store = _plot_store(plots)
    numbers = []
    for name in names:
        number = _FIGURE_FUNCTIONS[name](store, result)
        if number is not None:
            numbers.append(int(number))
    return numbers


_draw = figures
