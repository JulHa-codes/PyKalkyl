"""Console API of Optimizer Studio (catalog group "Optimizer Studio", see STUDIO.md).

`optimizer_solve` fits model parameters to data or minimizes an objective
from an Optimizer Studio specification; `optimizer_report` prints and returns
the validation report of the result. The scripts the tool generates use the
same two functions, so they run in PyKalkyl and in plain Python alike.
"""

import os
import sys
from pathlib import Path


def _definition(path):
    """Globals of a definition script <name>_problem.py."""
    import runpy

    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"No problem definition script at {path}")
    definition = runpy.run_path(str(path.resolve()))
    if not isinstance(definition.get("PROBLEM"), dict):
        raise ValueError(f"{path.name} is not an Optimizer Studio definition script (it defines no PROBLEM)")
    return definition


def _default_data(spec, caller):
    """Data of a specification when none is given: the data file or the caller's workspace."""
    from .optim_studio import _data_names, load_data, normalize

    spec = normalize(spec)
    if not _data_names(spec):
        return {}
    if spec["data"]["source"] == "workspace":
        return load_data(spec, namespace=caller)
    path = Path.cwd() / f"{spec['name']}_data.npz"
    if not path.is_file():
        raise FileNotFoundError(f"The problem {spec['name']!r} stores its data in {path.name}, which is not in the "
                                f"working directory {Path.cwd()}; pass the data as a dict")
    return load_data(spec, path=path)


def optimizer_solve(spec, data=None, model=None, objective=None, *, verbose=False):
    """Fit model parameters to data or minimize an objective from an Optimizer Studio problem.

    `spec` is the problem specification (a dict with name, mode, data, model
    or objective, parameters, constraints and solver) or the path of a
    definition script <name>_problem.py written by Optimizer Studio. `data`
    maps the data variable names to arrays or is the path of an .npz file.
    Without `data` the values come from the definition script, from
    <name>_data.npz in the working directory (data source "file") or from
    the calling workspace (data source "workspace"). `model` and `objective`
    are functions that replace the expression or code of the specification;
    they take the inputs and then the parameters (`objective` only the
    parameters) positionally in spec order. `verbose` prints the progress.
    Returns an OptimResult with params, fun, status, message and history; a
    stopped run keeps the best point found so far.

    Example: r = optimizer_solve({"name": "line", "data": {"inputs": ["x"], "outputs": ["y"]}, "model": {"expression": "a*x + b"}, "parameters": [{"name": "a"}, {"name": "b"}]}, {"x": [0, 1, 2, 3], "y": [1, 3, 5, 7]})
    """
    from .optim_studio import normalize, run
    from .studio_files import load_arrays

    caller = sys._getframe(1).f_globals
    if isinstance(spec, (str, os.PathLike)):
        definition = _definition(spec)
        spec = definition["PROBLEM"]
        model = model if model is not None else definition.get("model")
        objective = objective if objective is not None else definition.get("objective")
        if data is None:
            load = definition["load_data"]
            data = load(caller) if normalize(spec)["data"]["source"] == "workspace" else load()
    elif not isinstance(spec, dict):
        raise TypeError("spec must be a specification dict or the path of a definition script")
    if isinstance(data, (str, os.PathLike)):
        data = load_arrays(Path(data).expanduser())
    elif data is None:
        data = _default_data(spec, caller)
    elif not isinstance(data, dict):
        raise TypeError("data must be a dict of arrays, the path of an .npz file or None")
    return run(spec, data, model=model, objective=objective, verbose=verbose)


# Report text

def _number(value, digits=6):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}g}"


def _p_value(value):
    if value is None:
        return "-"
    return "<1e-10" if value < 1e-10 else f"{value:.3g}"


def _table(header, rows, indent="  "):
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows)]
    lines = []
    for row in (header, *rows):
        cells = [str(cell).ljust(width) if index == 0 else str(cell).rjust(width)
                 for index, (cell, width) in enumerate(zip(row, widths))]
        lines.append(indent + "  ".join(cells).rstrip())
    return lines


def format_report(report, name="", confidence=0.95):
    """Readable text of an optimizer report (the dict of `optimizer_report`)."""
    from .optim_studio import solver_entry

    try:
        solver = solver_entry(report["solver"])["label"]
    except Exception:  # an unknown id is shown as it is
        solver = report.get("solver", "")
    title = f"Optimizer report{' ' + name if name else ''} ({report['mode']}, {solver})"
    lines = [title, "=" * len(title),
             f"  status       {report['status']}" + (f": {report['message']}" if report.get("message") else ""),
             f"  objective    {_number(report['fun'], 8)}    evaluations {report['nfev']}    "
             f"elapsed {_number(report['elapsed'], 3)} s", ""]
    percent = f"{100 * confidence:g} %"
    rows = []
    for item in report["params"]:
        note = "fixed" if item["fixed"] else (f"at {item['at_bound']} bound" if item.get("at_bound") else "")
        interval = "-" if item["ci_low"] is None else f"[{_number(item['ci_low'])}, {_number(item['ci_high'])}]"
        rows.append((item["name"], _number(item["estimate"], 8), _number(item["se"], 4), interval,
                     _p_value(item["p"]), note))
    lines += ["Parameters"] + _table(("name", "estimate", "std. error", f"{percent} interval", "p value", ""),
                                     rows) + [""]
    metrics = report.get("metrics") or {}
    rows = []
    for split in ("train", "validation"):
        values = metrics.get(split)
        if values:
            rows.append((split, values["n"], _number(values["r2"], 5), _number(values["adj_r2"], 5),
                         _number(values["rmse"], 5), _number(values["mae"], 5), _number(values["aic"], 5),
                         _number(values["bic"], 5)))
    if rows:
        lines += ["Goodness of fit"] + _table(("rows", "n", "R2", "adj. R2", "RMSE", "MAE", "AIC", "BIC"),
                                              rows) + [""]
    diagnostics = report.get("diagnostics") or {}
    labels = (("identifiable", "identifiable"), ("condition", "condition number"),
              ("durbin_watson", "Durbin-Watson"), ("shapiro_p", "normality p (Shapiro-Wilk)"),
              ("gradient_norm", "gradient norm"))
    items = [f"  {label:<28} {_number(diagnostics[key], 4)}" for key, label in labels
             if diagnostics.get(key) is not None]
    if items:
        lines += ["Diagnostics"] + items + [""]
    constraints = report.get("constraints") or []
    if constraints:
        rows = [(item["label"], _number(item["value"]), item["sense"], _number(item["rhs"]),
                 "yes" if item["active"] else "no", _number(item["violation"], 3), _number(item["multiplier"], 4))
                for item in constraints]
        lines += ["Constraints"] + _table(("constraint", "value", "", "rhs", "active", "violation", "multiplier"),
                                          rows) + [""]
    warnings = diagnostics.get("warnings") or []
    if warnings:
        lines += ["Warnings"] + [f"  - {text}" for text in warnings] + [""]
    if report.get("figures"):
        lines += [f"Figures: {', '.join(str(number) for number in report['figures'])}", ""]
    return "\n".join(lines).rstrip() + "\n"


def optimizer_report(result, figures=(), *, show=True):
    """Validation report of an optimizer result: parameter table, metrics, diagnostics and constraints.

    `result` is an OptimResult from optimizer_solve. The report holds the
    estimates with standard errors, confidence intervals and p values (fit
    mode), goodness of fit for the training and validation rows, residual
    and identifiability diagnostics, the constraint table with multipliers,
    the solver history and the observed and predicted series. `figures`
    names figures to draw into the figure window ("parity", "residuals",
    "histogram", "fit", "convergence", "correlation", "profiles",
    "multistart", or "all"); their numbers are in report["figures"]. `show`
    prints the report as text. Returns the report dict.

    Example: rep = optimizer_report(optimizer_solve({"name": "line", "data": {"inputs": ["x"], "outputs": ["y"]}, "model": {"expression": "a*x + b"}, "parameters": [{"name": "a"}, {"name": "b"}]}, {"x": [0, 1, 2, 3], "y": [1.1, 2.9, 5.2, 6.8]}), show=False)
    """
    from . import optim_validate
    from .optim_studio import OptimResult

    if not isinstance(result, OptimResult):
        raise TypeError("result must be an OptimResult from optimizer_solve")
    if isinstance(figures, str):
        figures = optim_validate.FIGURES if figures == "all" else (figures,)
    report = optim_validate.report(result, figures=tuple(figures or ()))
    if show:
        print(format_report(report, result.name, result.spec["validation"]["confidence"]), end="")
    return report
