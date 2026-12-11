"""Optimizer Studio: problem specification, solver adapters and runs (see STUDIO.md).

A specification describes either a fit of model parameters to measured data
(mode "fit") or the minimization of an objective under bounds and constraints
(mode "minimize"). `normalize` checks it and fills defaults, `analyze` reports
problems as diagnostics for the desktop, `build_problem` turns a specification
and its data into a `Problem` in scaled solver variables, `solve` runs one
library solver through an adapter while an `EvaluationRecorder` reports the
progress, and `run` does all of this inside a job.

Solver variables are the free parameters divided by their `scale`. Fixed
parameters keep their initial value. In fit mode the objective is the sum of
loss(r_i**2) over the weighted residuals r_i = sqrt(w_i) * (model_i - y_i) of
the training rows; with the linear loss this is the weighted sum of squares.
"""

import ast
import builtins
import copy
import json
import keyword
import math
import time
import warnings

import numpy as np

from . import jobs
from .jobs import JobStopped
from .studio_files import json_safe, load_arrays, save_arrays

VERSION = 1
KIND = "pykalkyl-optimizer"
HISTORY_POINTS = 2000
# A point is feasible when every bound and constraint holds within this relative tolerance.
FEASIBILITY_TOL = 1e-6
# Unbounded parameters get this many scale units on each side for global solvers and multi-start.
DEFAULT_SPAN = 10.0

MODES = ("fit", "minimize")
SOURCES = ("file", "workspace")
SPLITS = ("none", "random", "tail")
FORMS = ("expression", "code")
SENSES = ("<=", "==", ">=")
LOSSES = ("linear", "soft_l1", "huber", "cauchy", "arctan")
STATUSES = ("converged", "stopped", "max_iter", "failed")


class StudioSpecError(ValueError):
    """The optimizer specification is invalid at `path` (e.g. "parameters[1].lower")."""

    def __init__(self, path, message):
        super().__init__(f"{path}: {message}" if path else message)
        self.path = path
        self.message = message


# Names usable in expressions

def _math_names():
    from scipy import special

    names = {
        "exp": np.exp, "log": np.log, "log10": np.log10, "log2": np.log2, "log1p": np.log1p,
        "expm1": np.expm1, "sqrt": np.sqrt, "cbrt": np.cbrt, "square": np.square, "power": np.power,
        "hypot": np.hypot, "sin": np.sin, "cos": np.cos, "tan": np.tan, "arcsin": np.arcsin,
        "arccos": np.arccos, "arctan": np.arctan, "arctan2": np.arctan2, "asin": np.arcsin,
        "acos": np.arccos, "atan": np.arctan, "atan2": np.arctan2, "sinh": np.sinh, "cosh": np.cosh,
        "tanh": np.tanh, "arcsinh": np.arcsinh, "arccosh": np.arccosh, "arctanh": np.arctanh,
        "abs": np.abs, "sign": np.sign, "floor": np.floor, "ceil": np.ceil, "round": np.round,
        "where": np.where, "maximum": np.maximum, "minimum": np.minimum, "clip": np.clip,
        "sum": np.sum, "mean": np.mean, "prod": np.prod, "cumsum": np.cumsum, "diff": np.diff,
        "dot": np.dot, "heaviside": np.heaviside, "sinc": np.sinc, "deg2rad": np.deg2rad,
        "rad2deg": np.rad2deg, "erf": special.erf, "erfc": special.erfc, "gamma": special.gamma,
        "gammaln": special.gammaln, "sigmoid": special.expit,
        "pi": np.pi, "e": np.e, "inf": np.inf,
    }
    return names


MATH = _math_names()
MODULES = {"np": np, "numpy": np}
FUNCTIONS = sorted(MATH)

_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "complex", "dict", "divmod", "enumerate", "filter", "float", "int",
    "isinstance", "iter", "len", "list", "map", "max", "min", "next", "pow", "print", "range",
    "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "True", "False",
    "None", "ArithmeticError", "Exception", "FloatingPointError", "IndexError", "KeyError",
    "RuntimeError", "TypeError", "ValueError", "ZeroDivisionError",
)
_IMPORTABLE = ("numpy", "math", "cmath", "scipy")


def _limited_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in _IMPORTABLE:
        raise ImportError(f"Model code may import only {', '.join(_IMPORTABLE)}")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
SAFE_BUILTINS["__import__"] = _limited_import


# Solver library

def _prop(name, kind, default, label, help=None, **extra):
    entry = {"name": name, "kind": kind, "default": default, "label": label}
    entry.update({key: value for key, value in extra.items() if value is not None})
    if help:
        entry["help"] = help
    return entry


def _max_evals(default=0):
    return _prop("max_evaluations", "int", default, "Max. evaluations", "0 chooses the solver's default",
                 min=0)


def _max_iter(default=0):
    return _prop("max_iterations", "int", default, "Max. iterations", "0 chooses the solver's default",
                 min=0)


def _tol(name, default, label, help=None):
    return _prop(name, "float", default, label, help, min=0.0)


def _seed():
    return _prop("seed", "int", 0, "Random seed", "Same seed, same run", min=0)


def _supports(bounds=True, linear=False, nonlinear=False, fit=True, minimize=True, derivative_free=False,
              seed=False):
    return {"bounds": bounds, "linear": linear, "nonlinear": nonlinear, "fit": fit, "minimize": minimize,
            "derivative_free": derivative_free, "seed": seed}


_LEAST_SQUARES_ONLY = dict(minimize=False)

_SOLVERS = (
    {"id": "least_squares", "label": "Trust-region least squares", "family": "least_squares",
     "supports": _supports(**_LEAST_SQUARES_ONLY),
     "options": [_prop("method", "choice", "trf", "Method", "trf: trust-region reflective, dogbox: "
                       "rectangular trust region, lm: Levenberg–Marquardt (no bounds, linear loss only)",
                       choices=["trf", "dogbox", "lm"]),
                 _max_evals(), _tol("ftol", 1e-8, "Function tolerance"),
                 _tol("xtol", 1e-8, "Step tolerance"), _tol("gtol", 1e-8, "Gradient tolerance")],
     "help": "Minimizes the sum of (robust) squared residuals with a trust-region method. The default "
             "choice for fitting a model to data; supports bounds and robust losses."},
    {"id": "lsqcurvefit", "label": "Bounded nonlinear curve fit", "family": "least_squares",
     "supports": _supports(**_LEAST_SQUARES_ONLY),
     "options": [_max_evals(), _tol("tolerance", 1e-8, "Tolerance")],
     "help": "PyKalkyl's bounded least-squares curve fit (trust-region reflective, or a rectangular "
             "trust region when a start value lies on a bound)."},
    {"id": "lsqnonlin", "label": "Bounded nonlinear least squares (residual form)",
     "family": "least_squares", "supports": _supports(**_LEAST_SQUARES_ONLY),
     "options": [_max_evals(), _tol("tolerance", 1e-8, "Tolerance")],
     "help": "PyKalkyl's bounded nonlinear least squares on the residual vector."},
    {"id": "nelder_mead", "label": "Nelder–Mead simplex", "family": "local",
     "supports": _supports(derivative_free=True),
     "options": [_max_iter(), _max_evals(), _tol("x_tol", 1e-6, "Step tolerance"),
                 _tol("f_tol", 1e-8, "Function tolerance"),
                 _prop("adaptive", "bool", False, "Adapt to dimension",
                       "Adapts the simplex parameters to the number of variables")],
     "help": "Derivative-free simplex search; robust for small, noisy or non-smooth problems. Bounds "
             "are respected by clipping."},
    {"id": "fminsearch", "label": "Nelder–Mead simplex (unbounded)", "family": "local",
     "supports": _supports(bounds=False, derivative_free=True),
     "options": [_max_iter(), _max_evals(), _tol("x_tol", 1e-6, "Step tolerance"),
                 _tol("f_tol", 1e-8, "Function tolerance")],
     "help": "PyKalkyl's classic unconstrained simplex search. Defaults to 200 iterations and "
             "evaluations per variable."},
    {"id": "powell", "label": "Powell conjugate directions", "family": "local",
     "supports": _supports(derivative_free=True),
     "options": [_max_iter(), _max_evals(), _tol("x_tol", 1e-6, "Step tolerance"),
                 _tol("f_tol", 1e-8, "Function tolerance")],
     "help": "Derivative-free line searches along conjugate directions; supports bounds."},
    {"id": "lbfgsb", "label": "Limited-memory BFGS with bounds", "family": "local",
     "supports": _supports(),
     "options": [_max_iter(), _max_evals(), _tol("f_tol", 1e-10, "Function tolerance"),
                 _tol("g_tol", 1e-6, "Projected gradient tolerance")],
     "help": "Quasi-Newton method with finite-difference gradients and simple bounds; efficient for "
             "smooth problems with many parameters."},
    {"id": "tnc", "label": "Truncated Newton with bounds", "family": "local",
     "supports": _supports(),
     "options": [_max_evals(), _tol("tolerance", 1e-8, "Tolerance")],
     "help": "Newton–conjugate-gradient method with simple bounds and finite-difference gradients."},
    {"id": "fminunc", "label": "Quasi-Newton BFGS (unbounded)", "family": "local",
     "supports": _supports(bounds=False),
     "options": [_tol("tolerance", 1e-6, "Gradient tolerance"),
                 _prop("max_iterations", "int", 1000, "Max. iterations", min=1)],
     "help": "PyKalkyl's unconstrained quasi-Newton (BFGS) minimization with finite-difference gradients."},
    {"id": "slsqp", "label": "Sequential quadratic programming", "family": "local",
     "supports": _supports(linear=True, nonlinear=True),
     "options": [_prop("max_iterations", "int", 200, "Max. iterations", min=1),
                 _tol("f_tol", 1e-10, "Function tolerance")],
     "help": "Sequential least-squares quadratic programming; handles bounds, linear and nonlinear "
             "equality and inequality constraints."},
    {"id": "fmincon", "label": "Constrained local minimization (SQP)", "family": "local",
     "supports": _supports(linear=True, nonlinear=True),
     "options": [_tol("tolerance", 1e-8, "Tolerance"),
                 _prop("max_iterations", "int", 1000, "Max. iterations", min=1)],
     "help": "PyKalkyl's constrained local minimization (SQP) with bounds, linear and nonlinear "
             "constraints, and a feasibility check of the result."},
    {"id": "trust_constr", "label": "Trust-region constrained", "family": "local",
     "supports": _supports(linear=True, nonlinear=True),
     "options": [_prop("max_iterations", "int", 1000, "Max. iterations", min=1),
                 _tol("g_tol", 1e-8, "Gradient tolerance"), _tol("x_tol", 1e-8, "Step tolerance")],
     "help": "Interior-point / equality-constrained SQP trust-region method; robust for constrained "
             "problems."},
    {"id": "cobyqa", "label": "Derivative-free quadratic models (COBYQA)", "family": "local",
     "supports": _supports(linear=True, nonlinear=True, derivative_free=True),
     "options": [_max_evals(), _tol("initial_radius", 1.0, "Initial trust radius"),
                 _tol("final_radius", 1e-6, "Final trust radius")],
     "help": "Constrained optimization by quadratic approximations without derivatives; bounds, "
             "linear and nonlinear constraints."},
    {"id": "fminbnd", "label": "Bounded scalar minimization (Brent)", "family": "local",
     "supports": _supports(derivative_free=True),
     "options": [_tol("tolerance", 1e-6, "Position tolerance"),
                 _prop("max_evaluations", "int", 500, "Max. evaluations", min=1)],
     "max_free": 1,
     "help": "Golden-section search with parabolic interpolation for exactly one free parameter "
             "between two bounds (unbounded sides use initial ± 10·scale)."},
    {"id": "patternsearch", "label": "Pattern search", "family": "local",
     "supports": _supports(derivative_free=True),
     "options": [_tol("mesh_size", 1.0, "Initial mesh size", "In scale units"),
                 _tol("mesh_tolerance", 1e-6, "Mesh tolerance"),
                 _prop("max_evaluations", "int", 2000, "Max. evaluations", min=1)],
     "help": "Polls the coordinate directions on an adaptive mesh; derivative-free, supports bounds."},
    {"id": "differential_evolution", "label": "Differential evolution", "family": "global",
     "supports": _supports(linear=True, nonlinear=True, derivative_free=True, seed=True),
     "options": [_prop("max_iterations", "int", 200, "Max. generations", min=1),
                 _prop("population", "int", 15, "Population factor", "Population = factor × variables",
                       min=1),
                 _tol("tolerance", 0.01, "Relative tolerance"),
                 _prop("polish", "bool", True, "Polish result", "Refines the best member locally"),
                 _seed()],
     "help": "Population-based global search inside the bounds (unbounded sides use initial ± "
             "10·scale); supports linear and nonlinear constraints."},
    {"id": "dual_annealing", "label": "Dual annealing", "family": "global",
     "supports": _supports(derivative_free=True, seed=True),
     "options": [_prop("max_iterations", "int", 300, "Max. iterations", min=1), _max_evals(),
                 _prop("local_search", "bool", True, "Local search"), _seed()],
     "help": "Generalized simulated annealing combined with local searches inside the bounds."},
    {"id": "shgo", "label": "Simplicial homology global search", "family": "global",
     "supports": _supports(linear=True, nonlinear=True),
     "options": [_prop("samples", "int", 64, "Sampling points", min=1),
                 _prop("iterations", "int", 1, "Refinements", min=1),
                 _prop("sampling", "choice", "simplicial", "Sampling", choices=["simplicial", "sobol",
                                                                               "halton"]),
                 _prop("polish", "bool", True, "Polish result", "Refines the best point over the whole domain")],
     "help": "Deterministic global search that samples the bounded domain and polishes the "
             "candidate minima locally; supports constraints."},
    {"id": "direct", "label": "Dividing rectangles (DIRECT)", "family": "global",
     "supports": _supports(derivative_free=True),
     "options": [_max_evals(), _prop("max_iterations", "int", 1000, "Max. iterations", min=1),
                 _tol("eps", 1e-4, "Improvement threshold"),
                 _prop("locally_biased", "bool", True, "Locally biased"),
                 _tol("len_tol", 1e-6, "Side length tolerance")],
     "help": "Deterministic global search that repeatedly divides the most promising rectangles of "
             "the bounded domain."},
    {"id": "basinhopping", "label": "Basin hopping", "family": "global",
     "supports": _supports(seed=True),
     "options": [_prop("iterations", "int", 30, "Hops", min=1),
                 _tol("step", 0.5, "Step size", "In scale units"),
                 _tol("temperature", 1.0, "Temperature"), _seed()],
     "help": "Random hops followed by bounded local minimizations; escapes shallow local minima."},
    {"id": "ga", "label": "Genetic algorithm", "family": "global",
     "supports": _supports(derivative_free=True, seed=True),
     "options": [_prop("population", "int", 50, "Population size", min=4),
                 _prop("generations", "int", 150, "Max. generations", min=1), _seed()],
     "help": "PyKalkyl's genetic algorithm (tournament selection, crossover, mutation, elitism) "
             "inside the bounds."},
    {"id": "particleswarm", "label": "Particle swarm", "family": "global",
     "supports": _supports(derivative_free=True, seed=True),
     "options": [_prop("swarm_size", "int", 40, "Swarm size", min=2),
                 _prop("max_iterations", "int", 150, "Max. iterations", min=1), _seed()],
     "help": "PyKalkyl's global-best particle swarm inside the bounds."},
    {"id": "simulannealbnd", "label": "Simulated annealing", "family": "global",
     "supports": _supports(seed=True),
     "options": [_prop("max_iterations", "int", 150, "Max. iterations", min=1), _seed()],
     "help": "PyKalkyl's bounded annealing search with local refinement."},
    {"id": "surrogateopt", "label": "Radial-basis surrogate search", "family": "global",
     "supports": _supports(linear=True, derivative_free=True, seed=True),
     "options": [_max_evals(), _seed()],
     "help": "Builds a cubic radial-basis model of an expensive objective and samples where it "
             "promises improvement. Linear inequalities only (no equalities); uses the whole "
             "evaluation budget."},
)

_SOLVER_INDEX = {entry["id"]: entry for entry in _SOLVERS}
# Deterministic solvers that ignore the start point: multi-start would repeat the same run.
_NO_START = ("shgo", "direct", "fminbnd")


def library():
    """Return the solver library for the desktop: solvers, expression functions and version."""
    return json_safe({"solvers": copy.deepcopy(list(_SOLVERS)), "functions": list(FUNCTIONS),
                      "version": VERSION})


def solver_entry(solver_id):
    """Return the library entry of a solver id; raise StudioSpecError for unknown ids."""
    entry = _SOLVER_INDEX.get(solver_id)
    if entry is None:
        raise StudioSpecError("solver.id", f"Unknown solver {solver_id!r}")
    return entry


def solver_options(solver_id, options=None, path="solver.options"):
    """Validate solver options against the library schema and fill the defaults."""
    errors = []
    result = _options(solver_id, options, path, errors)
    if errors:
        raise errors[0]
    return result


def _options(solver_id, options, path, errors):
    entry = _SOLVER_INDEX.get(solver_id)
    if entry is None:
        return dict(options or {})
    if options is None:
        options = {}
    if not isinstance(options, dict):
        errors.append(StudioSpecError(path, "Solver options must be an object"))
        options = {}
    schema = {prop["name"]: prop for prop in entry["options"]}
    result = {}
    for name in options:
        if name not in schema:
            errors.append(StudioSpecError(f"{path}.{name}", f"{entry['label']} has no option {name!r}"))
    for name, prop in schema.items():
        value = options.get(name, prop["default"])
        where = f"{path}.{name}"
        kind = prop["kind"]
        try:
            if kind == "int":
                if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
                        or not float(value).is_integer():
                    raise ValueError("must be an integer")
                value = int(value)
            elif kind == "float":
                if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) \
                        or not math.isfinite(float(value)):
                    raise ValueError("must be a finite number")
                value = float(value)
            elif kind == "bool":
                if not isinstance(value, (bool, np.bool_)):
                    raise ValueError("must be true or false")
                value = bool(value)
            elif kind == "choice":
                if value not in prop["choices"]:
                    raise ValueError("must be one of " + ", ".join(prop["choices"]))
            else:
                value = str(value)
            if "min" in prop and value < prop["min"]:
                raise ValueError(f"must be at least {prop['min']}")
            if "max" in prop and value > prop["max"]:
                raise ValueError(f"must be at most {prop['max']}")
        except ValueError as error:
            errors.append(StudioSpecError(where, f"{prop['label']} {error}"))
            value = prop["default"]
        result[name] = value
    return result


# Specification

def _is_name(value):
    return (isinstance(value, str) and value.isidentifier() and not keyword.iskeyword(value)
            and not value.startswith("__"))


def _number(value):
    return (not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.integer, np.floating))
            and math.isfinite(float(value)))


def _bound(value, path, errors, label):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        errors.append(StudioSpecError(path, f"{label} must be a number or null"))
        return None
    value = float(value)
    if math.isnan(value):
        errors.append(StudioSpecError(path, f"{label} must be a number or null"))
        return None
    return None if math.isinf(value) else value


def _names(value, path, errors, label):
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        errors.append(StudioSpecError(path, f"{label} must be a list of variable names"))
        return []
    result = []
    for index, name in enumerate(value):
        if not _is_name(name):
            errors.append(StudioSpecError(f"{path}[{index}]", f"{name!r} is not a valid variable name"))
        elif name in result:
            errors.append(StudioSpecError(f"{path}[{index}]", f"{name!r} is listed twice"))
        else:
            result.append(name)
    return result


def _section(spec, key, errors):
    value = spec.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        errors.append(StudioSpecError(key, f"{key} must be an object"))
        return {}
    return value


def _function_section(section, key, errors):
    form = section.get("form", "expression")
    if form not in FORMS:
        errors.append(StudioSpecError(f"{key}.form", "form must be 'expression' or 'code'"))
        form = "expression"
    result = {"form": form}
    for field in ("expression", "code"):
        text = section.get(field, "")
        if text is None:
            text = ""
        if not isinstance(text, str):
            errors.append(StudioSpecError(f"{key}.{field}", f"{field} must be text"))
            text = ""
        result[field] = text
    return result


def _normalize(spec):
    """Return (normalized spec, list of StudioSpecError); never raises for user errors."""
    errors = []
    if not isinstance(spec, dict):
        errors.append(StudioSpecError("", "The specification must be an object"))
        spec = {}
    out = {key: copy.deepcopy(value) for key, value in spec.items() if key != "checksum"}
    out["kind"] = KIND
    out["version"] = VERSION

    name = spec.get("name", "problem")
    if not _is_name(name):
        errors.append(StudioSpecError("name", f"{name!r} is not a valid name; use letters, digits and _"))
        name = "problem"
    out["name"] = name
    mode = spec.get("mode", "fit")
    if mode not in MODES:
        errors.append(StudioSpecError("mode", "mode must be 'fit' or 'minimize'"))
        mode = "fit"
    out["mode"] = mode

    data = _section(spec, "data", errors)
    source = data.get("source", "file")
    if source not in SOURCES:
        errors.append(StudioSpecError("data.source", "source must be 'file' or 'workspace'"))
        source = "file"
    inputs = _names(data.get("inputs"), "data.inputs", errors, "Inputs")
    outputs = _names(data.get("outputs"), "data.outputs", errors, "Outputs")
    for index, item in enumerate(outputs):
        if item in inputs:
            errors.append(StudioSpecError(f"data.outputs[{index}]", f"{item!r} is also an input"))
    weights = data.get("weights")
    if weights is not None and not _is_name(weights) and not _number(weights):
        if isinstance(weights, (list, tuple)) and weights and all(_number(item) for item in weights):
            weights = [float(item) for item in weights]
        else:
            errors.append(StudioSpecError("data.weights", "weights must be null, a variable name, a number "
                                                          "or one number per output"))
            weights = None
    if _number(weights) and float(weights) <= 0:
        errors.append(StudioSpecError("data.weights", "A constant weight must be positive"))
    split = data.get("split") or {}
    if not isinstance(split, dict):
        errors.append(StudioSpecError("data.split", "split must be an object"))
        split = {}
    method = split.get("method", "none")
    if method not in SPLITS:
        errors.append(StudioSpecError("data.split.method", "method must be 'none', 'random' or 'tail'"))
        method = "none"
    fraction = split.get("validation", 0.2)
    if not _number(fraction) or not 0 <= float(fraction) < 1:
        errors.append(StudioSpecError("data.split.validation", "The validation fraction must be in [0, 1)"))
        fraction = 0.2
    seed = split.get("seed", 0)
    if not _number(seed) or not float(seed).is_integer() or seed < 0:
        errors.append(StudioSpecError("data.split.seed", "seed must be a nonnegative integer"))
        seed = 0
    out["data"] = {**{k: v for k, v in data.items() if k not in ("source", "inputs", "outputs", "weights",
                                                                   "split")},
                   "source": source, "inputs": inputs, "outputs": outputs, "weights": weights,
                   "split": {"method": method, "validation": float(fraction), "seed": int(seed)}}

    out["model"] = _function_section(_section(spec, "model", errors), "model", errors)
    out["objective"] = _function_section(_section(spec, "objective", errors), "objective", errors)
    active = out["model"] if mode == "fit" else out["objective"]
    key = "model" if mode == "fit" else "objective"
    if not active[active["form"]].strip():
        what = "a model expression" if active["form"] == "expression" else "the model code"
        if mode == "minimize":
            what = what.replace("model", "objective")
        errors.append(StudioSpecError(f"{key}.{active['form']}", f"Enter {what}"))
    if mode == "fit" and not outputs:
        errors.append(StudioSpecError("data.outputs", "Choose at least one output variable to fit"))

    parameters = spec.get("parameters") or []
    if not isinstance(parameters, (list, tuple)):
        errors.append(StudioSpecError("parameters", "parameters must be a list"))
        parameters = []
    out["parameters"] = []
    seen = set()
    data_names = set(inputs) | set(outputs) | ({weights} if isinstance(weights, str) else set())
    for index, item in enumerate(parameters):
        path = f"parameters[{index}]"
        if not isinstance(item, dict):
            errors.append(StudioSpecError(path, "A parameter must be an object"))
            continue
        pname = item.get("name")
        if not _is_name(pname):
            errors.append(StudioSpecError(f"{path}.name", f"{pname!r} is not a valid parameter name"))
            pname = f"p{index + 1}"
        elif pname in seen:
            errors.append(StudioSpecError(f"{path}.name", f"Parameter {pname!r} is defined twice"))
        elif pname in data_names:
            errors.append(StudioSpecError(f"{path}.name", f"Parameter {pname!r} has the name of a data "
                                                          "variable"))
        seen.add(pname)
        lower = _bound(item.get("lower"), f"{path}.lower", errors, "lower")
        upper = _bound(item.get("upper"), f"{path}.upper", errors, "upper")
        if lower is not None and upper is not None and lower > upper:
            errors.append(StudioSpecError(f"{path}.lower", f"lower ({lower:g}) is greater than upper "
                                                           f"({upper:g})"))
            lower, upper = upper, lower
        initial = item.get("initial")
        if initial is None:
            initial = 1.0
            if lower is not None and upper is not None:
                initial = 0.5 * (lower + upper)
            elif lower is not None:
                initial = max(initial, lower)
            elif upper is not None:
                initial = min(initial, upper)
        elif not _number(initial):
            errors.append(StudioSpecError(f"{path}.initial", "initial must be a finite number"))
            initial = 1.0
        initial = float(initial)
        if lower is not None and initial < lower:
            errors.append(StudioSpecError(f"{path}.initial", f"initial ({initial:g}) is below lower "
                                                             f"({lower:g})"))
        if upper is not None and initial > upper:
            errors.append(StudioSpecError(f"{path}.initial", f"initial ({initial:g}) is above upper "
                                                             f"({upper:g})"))
        fixed = item.get("fixed", False)
        if not isinstance(fixed, (bool, np.bool_)):
            errors.append(StudioSpecError(f"{path}.fixed", "fixed must be true or false"))
            fixed = False
        if lower is not None and upper is not None and lower == upper:
            fixed = True
        scale = item.get("scale", 1.0)
        if scale is None:
            scale = 1.0
        if not _number(scale) or float(scale) <= 0:
            errors.append(StudioSpecError(f"{path}.scale", "scale must be a positive number"))
            scale = 1.0
        entry = {k: copy.deepcopy(v) for k, v in item.items()
                 if k not in ("name", "initial", "lower", "upper", "fixed", "scale")}
        entry.update(name=pname, initial=initial, lower=lower, upper=upper, fixed=bool(fixed),
                     scale=float(scale))
        out["parameters"].append(entry)
    if not out["parameters"]:
        errors.append(StudioSpecError("parameters", "Define at least one parameter"))
    names = [item["name"] for item in out["parameters"]]

    constraints = _section(spec, "constraints", errors)
    linear = constraints.get("linear") or []
    nonlinear = constraints.get("nonlinear") or []
    out["constraints"] = {"linear": [], "nonlinear": []}
    if not isinstance(linear, (list, tuple)):
        errors.append(StudioSpecError("constraints.linear", "linear constraints must be a list"))
        linear = []
    for index, item in enumerate(linear):
        path = f"constraints.linear[{index}]"
        if not isinstance(item, dict):
            errors.append(StudioSpecError(path, "A constraint must be an object"))
            continue
        coefficients = item.get("coefficients") or {}
        clean = {}
        if not isinstance(coefficients, dict) or not coefficients:
            errors.append(StudioSpecError(f"{path}.coefficients", "Give at least one coefficient"))
            coefficients = {}
        for pname, value in coefficients.items():
            if pname not in names:
                errors.append(StudioSpecError(f"{path}.coefficients.{pname}", f"{pname!r} is not a parameter"))
            elif not _number(value):
                errors.append(StudioSpecError(f"{path}.coefficients.{pname}", "Coefficients must be numbers"))
            else:
                clean[pname] = float(value)
        sense = item.get("sense", "<=")
        if sense not in SENSES:
            errors.append(StudioSpecError(f"{path}.sense", "sense must be '<=', '==' or '>='"))
            sense = "<="
        rhs = item.get("rhs", 0.0)
        if not _number(rhs):
            errors.append(StudioSpecError(f"{path}.rhs", "rhs must be a finite number"))
            rhs = 0.0
        out["constraints"]["linear"].append({"coefficients": clean, "sense": sense, "rhs": float(rhs)})
    if not isinstance(nonlinear, (list, tuple)):
        errors.append(StudioSpecError("constraints.nonlinear", "nonlinear constraints must be a list"))
        nonlinear = []
    for index, item in enumerate(nonlinear):
        path = f"constraints.nonlinear[{index}]"
        if not isinstance(item, dict):
            errors.append(StudioSpecError(path, "A constraint must be an object"))
            continue
        expression = item.get("expression", "")
        if not isinstance(expression, str) or not expression.strip():
            errors.append(StudioSpecError(f"{path}.expression", "Enter the constraint expression"))
            expression = ""
        sense = item.get("sense", "<=")
        if sense not in SENSES:
            errors.append(StudioSpecError(f"{path}.sense", "sense must be '<=', '==' or '>='"))
            sense = "<="
        rhs = item.get("rhs", 0.0)
        if not _number(rhs):
            errors.append(StudioSpecError(f"{path}.rhs", "rhs must be a finite number"))
            rhs = 0.0
        out["constraints"]["nonlinear"].append({"expression": expression, "sense": sense, "rhs": float(rhs)})

    solver = _section(spec, "solver", errors)
    solver_id = solver.get("id") or ("least_squares" if mode == "fit" else "slsqp")
    if solver_id not in _SOLVER_INDEX:
        errors.append(StudioSpecError("solver.id", f"Unknown solver {solver_id!r}"))
        solver_id = "least_squares" if mode == "fit" else "slsqp"
    entry = _SOLVER_INDEX[solver_id]
    if not entry["supports"][mode]:
        errors.append(StudioSpecError("solver.id", f"{entry['label']} cannot be used in {mode} mode"))
    options = _options(solver_id, solver.get("options"), "solver.options", errors)
    loss = solver.get("loss", "linear") or "linear"
    if loss not in LOSSES:
        errors.append(StudioSpecError("solver.loss", "loss must be one of " + ", ".join(LOSSES)))
        loss = "linear"
    multistart = solver.get("multistart") or {}
    if _number(multistart):
        multistart = {"count": multistart}
    if not isinstance(multistart, dict):
        errors.append(StudioSpecError("solver.multistart", "multistart must be an object"))
        multistart = {}
    count = multistart.get("count", 0)
    if not _number(count) or not float(count).is_integer() or count < 0:
        errors.append(StudioSpecError("solver.multistart.count", "count must be a nonnegative integer"))
        count = 0
    mseed = multistart.get("seed", 0)
    if not _number(mseed) or not float(mseed).is_integer() or mseed < 0:
        errors.append(StudioSpecError("solver.multistart.seed", "seed must be a nonnegative integer"))
        mseed = 0
    out["solver"] = {"id": solver_id, "options": options, "loss": loss,
                     "multistart": {"count": int(count), "seed": int(mseed)}}

    validation = _section(spec, "validation", errors)
    confidence = validation.get("confidence", 0.95)
    if not _number(confidence) or not 0 < float(confidence) < 1:
        errors.append(StudioSpecError("validation.confidence", "confidence must be between 0 and 1"))
        confidence = 0.95
    out["validation"] = {**validation, "confidence": float(confidence)}
    return out, errors


def normalize(spec):
    """Check an optimizer specification, fill defaults and return the normalized copy.

    Raises StudioSpecError (with `.path` and `.message`) for the first problem.
    """
    result, errors = _normalize(spec)
    if errors:
        raise errors[0]
    return result


# Data

def _data_names(spec):
    data = spec["data"]
    names = list(data["inputs"]) + [name for name in data["outputs"] if name not in data["inputs"]]
    if isinstance(data["weights"], str) and data["weights"] not in names:
        names.append(data["weights"])
    return names


def _data_path(spec, name):
    data = spec["data"]
    for key in ("inputs", "outputs"):
        if name in data[key]:
            return f"data.{key}[{data[key].index(name)}]"
    return "data.weights"


def load_data(spec, namespace=None, path=None):
    """Read the data variables (inputs, outputs, weights) of a specification.

    Source "workspace" reads `namespace`; source "file" reads the .npz file at
    `path` (falling back to `namespace` when no path is given). Returns a dict
    name -> ndarray and raises StudioSpecError for missing variables.
    """
    spec = normalize(spec)
    names = _data_names(spec)
    if spec["data"]["source"] == "file" and path is not None:
        stored = load_arrays(path)
        where = f"the data file {path}"
    else:
        if namespace is None:
            if names:
                raise StudioSpecError("data.source", "Give the data file path or a namespace")
            return {}
        stored = namespace
        where = "the workspace"
    result = {}
    for name in names:
        if name not in stored:
            raise StudioSpecError(_data_path(spec, name), f"Variable {name!r} is not in {where}")
        result[name] = np.asarray(stored[name])
    return result


# Expressions and code

def _check_tree(tree, path):
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise StudioSpecError(path, f"Attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise StudioSpecError(path, f"Name {node.id!r} is not allowed")


def _parse_expression(text, path):
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as error:
        raise StudioSpecError(path, f"Syntax error: {error.msg}") from None
    _check_tree(tree, path)
    return tree


def _parse_code(text, path):
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        raise StudioSpecError(path, f"Syntax error in line {error.lineno}: {error.msg}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise StudioSpecError(path, f"Attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise StudioSpecError(path, f"Name {node.id!r} is not allowed")
    return tree


def _free_names(tree):
    """Names read by a tree that it does not define itself, in source order."""
    loads, stores = [], set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                loads.append(node)
            else:
                stores.add(node.id)
        elif isinstance(node, ast.arg):
            stores.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stores.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            stores.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    loads.sort(key=lambda node: (node.lineno, node.col_offset))
    result = []
    for node in loads:
        if node.id not in stores and node.id not in result:
            result.append(node.id)
    return result


def _expression_function(tree, arg_names, constants, label):
    code = compile(tree, f"<{label}>", "eval")
    base = {"__builtins__": {}, **MATH, **MODULES, **constants}

    def function(*args):
        scope = dict(base)
        scope.update(zip(arg_names, args))
        return eval(code, scope)

    function.__name__ = label
    return function


def _code_function(text, name, constants, path):
    tree = _parse_code(text, path)
    scope = {"__builtins__": SAFE_BUILTINS, "__name__": f"pykalkyl_{name}", **MATH, **MODULES, **constants}
    try:
        exec(compile(tree, f"<{name}>", "exec"), scope)
    except Exception as error:
        raise StudioSpecError(path, f"Running the code failed: {type(error).__name__}: {error}") from None
    function = scope.get(name)
    if not callable(function):
        raise StudioSpecError(path, f"The code must define a function {name}(...)")
    return function


def _function_args(text):
    """Argument names of `def model`/`def objective` in code, or None."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("model", "objective"):
            return [arg.arg for arg in node.args.args]
    return None


# Robust losses (SciPy's definitions with f_scale = 1), applied to z = r**2

def _rho(loss, z):
    if loss == "linear":
        return z
    if loss == "soft_l1":
        return 2.0 * (np.sqrt(1.0 + z) - 1.0)
    if loss == "huber":
        return np.where(z <= 1.0, z, 2.0 * np.sqrt(z) - 1.0)
    if loss == "cauchy":
        return np.log1p(z)
    return np.arctan(z)


def _numeric(value, label, path):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise StudioSpecError(path, f"{label} must be numeric (got {array.dtype})")
    return array.astype(float)


def _as_matrix(value, rows, outputs, label):
    """Bring a model result to shape (rows, outputs) or raise a helpful ValueError."""
    expected = f"({rows},)" if outputs == 1 else f"({rows}, {outputs})"
    if isinstance(value, (tuple, list)):
        columns = []
        for item in value:
            column = np.asarray(item)
            if column.dtype.kind == "c":
                raise ValueError(f"The {label} returns complex values")
            column = column.astype(float)
            if column.ndim == 2 and 1 in column.shape:
                column = column.ravel()
            if column.ndim == 0:
                column = np.full(rows, float(column))
            if column.shape != (rows,):
                raise ValueError(f"Each element of the {label} result must have {rows} values; one has shape "
                                 f"{column.shape}")
            columns.append(column)
        if len(columns) != outputs:
            raise ValueError(f"The {label} returns {len(columns)} outputs, but the data has {outputs}")
        return np.column_stack(columns) if columns else np.empty((rows, 0))
    array = np.asarray(value)
    if array.dtype.kind == "c":
        raise ValueError(f"The {label} returns complex values")
    if array.dtype.kind not in "biuf":
        raise ValueError(f"The {label} must return numbers, not {array.dtype}")
    array = array.astype(float)
    if array.ndim == 0:
        return np.full((rows, outputs), float(array))
    if array.ndim == 1:
        if array.size == rows and outputs == 1:
            return array[:, None]
        if array.size == outputs and rows != outputs and array.size > 1:
            return np.broadcast_to(array, (rows, outputs)).copy()
    if array.ndim == 2:
        if array.shape == (rows, outputs):
            return array
        if array.shape == (outputs, rows):
            return array.T.copy()
        if outputs == 1 and array.size == rows and 1 in array.shape:
            return array.reshape(rows, 1)
    raise ValueError(f"The {label} returns an array of shape {array.shape}, but the data has {rows} rows and "
                     f"{outputs} output(s); return an array of shape {expected}")


def _as_scalar(value, label):
    array = np.asarray(value)
    if array.dtype.kind == "c":
        raise ValueError(f"The {label} returns a complex value")
    if array.dtype.kind not in "biuf" or array.size != 1:
        raise ValueError(f"The {label} must return one real number, not an array of shape {array.shape}")
    return float(array.reshape(-1)[0])


def _jacobian(function, p, lower, upper, scale):
    """Finite-difference Jacobian of a vector function of the unscaled free parameters."""
    p = np.asarray(p, float)
    f0 = np.asarray(function(p), float)
    jac = np.empty((f0.size, p.size))
    eps = np.finfo(float).eps
    for j in range(p.size):
        typical = max(abs(p[j]), scale[j])
        h = eps ** (1 / 3) * typical
        up, down = p[j] + h <= upper[j], p[j] - h >= lower[j]
        step = p.copy()
        if up and down:
            step[j] = p[j] + h
            plus = np.asarray(function(step), float)
            step[j] = p[j] - h
            minus = np.asarray(function(step), float)
            jac[:, j] = (plus - minus) / (2 * h)
            continue
        h = np.sqrt(eps) * typical
        width = upper[j] - lower[j]
        if width < 2 * h:
            h = 0.5 * width
        if h <= 0:
            jac[:, j] = 0.0
            continue
        sign = 1.0 if p[j] + h <= upper[j] else -1.0
        step[j] = p[j] + sign * h
        jac[:, j] = sign * (np.asarray(function(step), float) - f0) / h
    return jac


# Problem

class Problem:
    """A specification bound to its data, in scaled solver variables `z = p / scale`.

    Attributes: `spec`, `mode`, `names` (all parameters), `free_names`, `x0`
    and `bounds` (scaled free variables), `inputs`, `outputs`, `Y`, `W`,
    `train_mask`, `val_mask`, linear constraints `A_ineq @ z <= b_ineq` and
    `A_eq @ z == b_eq`, and nonlinear constraints `nonlinear_ineq(z) <= 0`,
    `nonlinear_eq(z) == 0`.
    """

    def __init__(self, spec, data, model=None, objective=None):
        spec = normalize(spec)
        self.spec = spec
        self.name = spec["name"]
        self.mode = spec["mode"]
        self.loss = spec["solver"]["loss"]
        self.data = {name: np.asarray(value) for name, value in (data or {}).items()}
        self.warnings = []
        self.nonfinite = 0
        params = spec["parameters"]
        self.names = [item["name"] for item in params]
        self.initial = np.array([item["initial"] for item in params], float)
        self.lower = np.array([-np.inf if item["lower"] is None else item["lower"] for item in params], float)
        self.upper = np.array([np.inf if item["upper"] is None else item["upper"] for item in params], float)
        self.scales = np.array([item["scale"] for item in params], float)
        self.fixed_mask = np.array([item["fixed"] for item in params], bool)
        self.free = np.flatnonzero(~self.fixed_mask)
        self.free_names = [self.names[i] for i in self.free]
        self.free_scale = self.scales[self.free]
        self.x0 = self.initial[self.free] / self.free_scale
        self.bounds = (self.lower[self.free] / self.free_scale, self.upper[self.free] / self.free_scale)
        self.has_bounds = bool(np.isfinite(self.bounds[0]).any() or np.isfinite(self.bounds[1]).any())
        self.model_function = None
        self.objective_function = None
        self._nl_cache = (None, None)
        constants = {}
        for name, value in self.data.items():
            if _is_name(name) and np.asarray(value).dtype.kind in "biuf":
                constants[name] = np.asarray(value)
        if self.mode == "fit":
            self._setup_fit(model)
        else:
            self._setup_minimize(objective, constants)
        self._setup_constraints(constants)

    # Parameters

    def full(self, z):
        """Full unscaled parameter vector (spec order) for scaled free variables z."""
        full = self.initial.copy()
        if self.free.size:
            full[self.free] = np.asarray(z, float).reshape(-1) * self.free_scale
        return full

    def unpack(self, z):
        """Dict parameter name -> value for scaled free variables z."""
        return {name: float(value) for name, value in zip(self.names, self.full(z))}

    def pack(self, params):
        """Scaled free variables from a dict (missing names keep initial) or a full vector."""
        return self._vector(params)[self.free] / self.free_scale

    def _vector(self, params):
        if params is None:
            return self.initial.copy()
        if isinstance(params, dict):
            full = self.initial.copy()
            for index, name in enumerate(self.names):
                if name in params:
                    full[index] = float(params[name])
            return full
        full = np.asarray(params, float).reshape(-1)
        if full.size != len(self.names):
            raise ValueError(f"Expected {len(self.names)} parameter values, got {full.size}")
        return full.copy()

    def box(self):
        """Finite scaled bounds: unbounded sides use the initial value ± 10 scale units."""
        lo, hi = self.bounds
        return (np.where(np.isfinite(lo), lo, self.x0 - DEFAULT_SPAN),
                np.where(np.isfinite(hi), hi, self.x0 + DEFAULT_SPAN))

    # Fit mode

    def _setup_fit(self, model):
        spec = self.spec
        data = spec["data"]
        self.inputs = {}
        self.input_names = list(data["inputs"])
        self.output_names = list(data["outputs"])
        rows = None
        reference = None
        columns, labels = [], []
        for key in ("outputs", "inputs"):
            for index, name in enumerate(data[key]):
                path = f"data.{key}[{index}]"
                if name not in self.data:
                    raise StudioSpecError(path, f"Variable {name!r} is missing from the data")
                array = _numeric(self.data[name], f"Variable {name!r}", path)
                if array.ndim == 2 and array.shape[0] == 1 and array.shape[1] > 1:
                    array = array.ravel()
                if array.ndim == 0 or array.ndim > 2:
                    raise StudioSpecError(path, f"Variable {name!r} must be a 1-D or 2-D array with one row per "
                                                f"observation, not shape {array.shape}")
                if rows is None:
                    rows, reference = array.shape[0], name
                elif array.shape[0] != rows:
                    raise StudioSpecError(path, f"Variable {name!r} has {array.shape[0]} rows, but {reference!r} "
                                                f"has {rows}")
                if key == "inputs":
                    self.inputs[name] = array
                elif array.ndim == 1:
                    columns.append(array)
                    labels.append(name)
                else:
                    columns.extend(array.T)
                    labels.extend(f"{name}[{j}]" for j in range(array.shape[1]))
        if not rows:
            raise StudioSpecError("data.outputs", "The data has no rows")
        self.n_rows = rows
        self.Y = np.column_stack(columns)
        self.output_labels = labels
        self.n_outputs = self.Y.shape[1]
        self.W = self._weights()
        valid = np.isfinite(self.Y).all(axis=1) & np.isfinite(self.W).all(axis=1)
        for array in self.inputs.values():
            valid &= np.isfinite(array.reshape(rows, -1)).all(axis=1)
        ignored = int(rows - valid.sum())
        if ignored:
            self.warnings.append(("data", f"{ignored} row(s) with missing or non-finite values are ignored"))
        self.valid_mask = valid
        self.train_mask, self.val_mask = self._split(valid)
        if not self.train_mask.any():
            raise StudioSpecError("data.split", "No rows are left for fitting")
        self.n_residuals = int(self.train_mask.sum()) * self.n_outputs
        if self.n_residuals < self.free.size:
            self.warnings.append(("parameters", f"Only {self.n_residuals} observations for {self.free.size} free "
                                                "parameters; the fit is underdetermined"))
        self._sqrtw = np.sqrt(np.where(np.isfinite(self.W), self.W, 0.0))
        scaled = np.abs(self._sqrtw * np.where(np.isfinite(self.Y), self.Y, 0.0))[valid]
        self._penalty = 1e6 * (1.0 + (float(scaled.max()) if scaled.size else 0.0))
        path = f"model.{spec['model']['form']}"
        if model is not None:
            if not callable(model):
                raise StudioSpecError(path, "model must be a callable")
            self.model_function = model
        elif spec["model"]["form"] == "expression":
            tree = _parse_expression(spec["model"]["expression"], path)
            self.model_function = _expression_function(tree, self.input_names + self.names, {}, "model")
        else:
            self.model_function = _code_function(spec["model"]["code"], "model", {}, path)
        try:
            first = self._model_matrix(self.initial)
        except Exception as error:
            raise StudioSpecError(path, f"Evaluating the model at the initial values failed: "
                                        f"{type(error).__name__}: {error}") from None
        bad = int((~np.isfinite(first[valid])).any(axis=1).sum())
        if bad:
            self.warnings.append((path, f"The model returns NaN or inf at the initial values for {bad} row(s)"))

    def _weights(self):
        weights = self.spec["data"]["weights"]
        shape = (self.n_rows, self.n_outputs)
        if weights is None:
            return np.ones(shape)
        if isinstance(weights, str):
            if weights not in self.data:
                raise StudioSpecError("data.weights", f"Variable {weights!r} is missing from the data")
            array = _numeric(self.data[weights], f"Weights {weights!r}", "data.weights")
            if array.ndim == 2 and array.shape[0] == 1 and self.n_rows > 1:
                array = array.ravel()
            if array.ndim == 1 and array.size == self.n_rows:
                array = np.repeat(array[:, None], self.n_outputs, axis=1)
            elif array.shape != shape:
                raise StudioSpecError("data.weights", f"Weights must have shape ({self.n_rows},) or "
                                                      f"({self.n_rows}, {self.n_outputs}), not {array.shape}")
        elif isinstance(weights, list):
            if len(weights) != self.n_outputs:
                raise StudioSpecError("data.weights", f"Give one weight per output ({self.n_outputs})")
            array = np.broadcast_to(np.asarray(weights, float), shape).copy()
        else:
            array = np.full(shape, float(weights))
        if np.any(array[np.isfinite(array)] < 0):
            raise StudioSpecError("data.weights", "Weights must not be negative")
        return array

    def _split(self, valid):
        split = self.spec["data"]["split"]
        indices = np.flatnonzero(valid)
        val = np.zeros(self.n_rows, bool)
        if split["method"] != "none" and split["validation"] > 0 and indices.size > 1:
            count = int(round(split["validation"] * indices.size))
            count = min(max(count, 1), indices.size - 1)
            if split["method"] == "tail":
                chosen = indices[indices.size - count:]
            else:
                chosen = np.random.default_rng(split["seed"]).choice(indices, count, replace=False)
            val[chosen] = True
        return valid & ~val, val

    def _model_matrix(self, full, inputs=None, rows=None):
        inputs = self.inputs if inputs is None else inputs
        rows = self.n_rows if rows is None else rows
        args = [inputs[name] for name in self.input_names] + [np.float64(value) for value in full]
        try:
            with np.errstate(all="ignore"):
                value = self.model_function(*args)
        except ArithmeticError:
            return np.full((rows, self.n_outputs), np.nan)
        return _as_matrix(value, rows, self.n_outputs, "model")

    def raw_residuals(self, full):
        """Weighted residuals sqrt(w)*(model - y) of the training rows (may contain NaN)."""
        prediction = self._model_matrix(full)
        with np.errstate(all="ignore"):
            residual = (self._sqrtw * (prediction - self.Y))[self.train_mask]
        return residual.ravel(order="F")

    def residuals(self, z):
        """Weighted training residuals; non-finite entries are replaced by a large penalty."""
        if self.mode != "fit":
            raise ValueError("Residuals exist in fit mode only")
        residual = self.raw_residuals(self.full(z))
        bad = ~np.isfinite(residual)
        if bad.any():
            self.nonfinite += 1
            residual = np.where(bad, self._penalty, residual)
        return residual

    def loss_value(self, residual):
        """Sum of loss(r**2) over residuals (the weighted SSE for the linear loss)."""
        with np.errstate(over="ignore"):
            return float(np.sum(_rho(self.loss, residual * residual)))

    def transformed_residuals(self, residual):
        """Residuals whose squares sum to the robust loss (for plain least-squares solvers)."""
        if self.loss == "linear":
            return residual
        return np.sign(residual) * np.sqrt(_rho(self.loss, residual * residual))

    def predict(self, params=None, rows=None, inputs=None):
        """Model prediction for a parameter dict or full vector.

        `rows` selects rows (None for all, "train", "validation", a mask or
        indices). `inputs` (dict) replaces input arrays, e.g. a dense grid.
        Returns shape (n,) for one output, else (n, n_outputs).
        """
        if self.mode != "fit":
            raise ValueError("predict is available in fit mode only")
        full = self._vector(params)
        if inputs is None:
            matrix = self._model_matrix(full)[self._rows(rows)]
        else:
            merged = dict(self.inputs)
            merged.update({name: np.asarray(value, float) for name, value in inputs.items()})
            count = np.asarray(merged[self.input_names[0]]).shape[0] if self.input_names else self.n_rows
            matrix = self._model_matrix(full, merged, count)
            if rows is not None:
                matrix = matrix[self._rows(rows)]
        return matrix[:, 0] if self.n_outputs == 1 else matrix

    def _rows(self, rows):
        if rows is None:
            return slice(None)
        if isinstance(rows, str):
            if rows == "train":
                return self.train_mask
            if rows == "validation":
                return self.val_mask
            raise ValueError("rows must be None, 'train', 'validation', a mask or indices")
        return np.asarray(rows)

    # Minimize mode

    def _setup_minimize(self, objective, constants):
        spec = self.spec
        path = f"objective.{spec['objective']['form']}"
        self.inputs, self.input_names, self.output_names = {}, [], []
        if objective is not None:
            if not callable(objective):
                raise StudioSpecError(path, "objective must be a callable")
            self.objective_function = objective
        elif spec["objective"]["form"] == "expression":
            tree = _parse_expression(spec["objective"]["expression"], path)
            self.objective_function = _expression_function(tree, self.names, constants, "objective")
        else:
            self.objective_function = _code_function(spec["objective"]["code"], "objective", constants, path)
        try:
            with np.errstate(all="ignore"):
                first = _as_scalar(self.objective_function(*map(np.float64, self.initial)), "objective")
        except Exception as error:
            raise StudioSpecError(path, f"Evaluating the objective at the initial values failed: "
                                        f"{type(error).__name__}: {error}") from None
        if not math.isfinite(first):
            self.warnings.append((path, "The objective is NaN or inf at the initial values"))
        self._penalty_value = 1e10 * (1.0 + abs(first)) if math.isfinite(first) else 1e20

    def objective(self, z):
        """Scalar objective at scaled free variables z (penalized when not finite)."""
        if self.mode == "fit":
            return self.loss_value(self.residuals(z))
        try:
            with np.errstate(all="ignore"):
                value = _as_scalar(self.objective_function(*map(np.float64, self.full(z))), "objective")
        except ArithmeticError:
            value = math.nan
        if not math.isfinite(value):
            self.nonfinite += 1
            value = self._penalty_value
        return value

    # Constraints

    def _setup_constraints(self, constants):
        spec = self.spec
        info = []
        rows, rhs, senses = [], [], []
        for item in spec["constraints"]["linear"]:
            row = np.zeros(len(self.names))
            for name, value in item["coefficients"].items():
                row[self.names.index(name)] = value
            rows.append(row)
            rhs.append(item["rhs"])
            senses.append(item["sense"])
            label = " + ".join(f"{value:g}*{name}" for name, value in item["coefficients"].items())
            info.append({"label": label.replace("+ -", "- "), "sense": item["sense"], "rhs": item["rhs"],
                         "kind": "linear"})
        self.lin_full = np.array(rows, float).reshape(len(rows), len(self.names))
        self.lin_rhs = np.array(rhs, float)
        self.lin_sense = np.array(senses, dtype=object)
        offset = self.lin_full[:, self.fixed_mask] @ self.initial[self.fixed_mask] if rows else np.zeros(0)
        scaled = self.lin_full[:, self.free] * self.free_scale
        target = self.lin_rhs - offset
        ineq, eq = self.lin_sense != "==", self.lin_sense == "=="
        sign = np.where(self.lin_sense == ">=", -1.0, 1.0)
        self.A_ineq = (scaled * sign[:, None])[ineq] if rows else np.zeros((0, self.free.size))
        self.b_ineq = (target * sign)[ineq] if rows else np.zeros(0)
        self.A_eq = scaled[eq] if rows else np.zeros((0, self.free.size))
        self.b_eq = target[eq] if rows else np.zeros(0)
        for index, row in enumerate(self.lin_full):
            if self.fixed_mask.all() or not np.any(row[self.free]):
                self.warnings.append((f"constraints.linear[{index}]", "The constraint involves only fixed "
                                                                       "parameters"))

        self.nl_functions = []
        nl_rhs, nl_sense = [], []
        for index, item in enumerate(spec["constraints"]["nonlinear"]):
            path = f"constraints.nonlinear[{index}].expression"
            tree = _parse_expression(item["expression"], path)
            function = _expression_function(tree, self.names, constants, f"constraint{index + 1}")
            try:
                with np.errstate(all="ignore"):
                    value = np.asarray(function(*map(np.float64, self.initial)), float).reshape(-1)
            except Exception as error:
                raise StudioSpecError(path, f"Evaluating the constraint at the initial values failed: "
                                            f"{type(error).__name__}: {error}") from None
            if not value.size:
                raise StudioSpecError(path, "The constraint expression returns no value")
            self.nl_functions.append((function, value.size))
            for k in range(value.size):
                suffix = f"[{k}]" if value.size > 1 else ""
                info.append({"label": item["expression"] + suffix, "sense": item["sense"], "rhs": item["rhs"],
                             "kind": "nonlinear"})
                nl_rhs.append(item["rhs"])
                nl_sense.append(item["sense"])
        self.nl_rhs = np.array(nl_rhs, float)
        self.nl_sense = np.array(nl_sense, dtype=object)
        self.n_nl_ineq = int(np.sum(self.nl_sense != "=="))
        self.n_nl_eq = int(np.sum(self.nl_sense == "=="))
        self.constraint_info = info
        self.has_linear = bool(len(rows))
        self.has_nonlinear = bool(self.nl_functions)
        self.has_linear_equality = bool(self.A_eq.shape[0])

    def nonlinear_values(self, z):
        """Raw values of the nonlinear constraint expressions (original units)."""
        if not self.nl_functions:
            return np.zeros(0)
        z = np.asarray(z, float).reshape(-1)
        key = z.tobytes()
        if self._nl_cache[0] == key:
            return self._nl_cache[1]
        full = self.full(z)
        parts = []
        for function, size in self.nl_functions:
            try:
                with np.errstate(all="ignore"):
                    value = np.asarray(function(*map(np.float64, full)), float).reshape(-1)
            except ArithmeticError:
                value = np.full(size, np.nan)
            if value.size != size:
                raise ValueError("The number of values of a nonlinear constraint must stay constant")
            parts.append(value)
        values = np.concatenate(parts)
        self._nl_cache = (key, values)
        return values

    def _signed_nonlinear(self, z):
        values = self.nonlinear_values(z)
        signed = np.where(self.nl_sense == ">=", self.nl_rhs - values, values - self.nl_rhs)
        return np.where(np.isfinite(signed), signed, 1e10)

    def nonlinear_ineq(self, z):
        """Nonlinear inequalities in the form g(z) <= 0."""
        return self._signed_nonlinear(z)[self.nl_sense != "=="]

    def nonlinear_eq(self, z):
        """Nonlinear equalities in the form h(z) == 0."""
        return self._signed_nonlinear(z)[self.nl_sense == "=="]

    def constraint_values(self, z):
        """Values of all constraints (linear first, then nonlinear) in original units."""
        linear = self.lin_full @ self.full(z) if self.has_linear else np.zeros(0)
        return np.concatenate((linear, self.nonlinear_values(z)))

    def constraint_rows(self, z):
        """List of {label, kind, value, rhs, sense, violation} for every constraint."""
        values = self.constraint_values(z)
        result = []
        for item, value in zip(self.constraint_info, values):
            result.append({**item, "value": float(value),
                           "violation": float(_violation(value, item["rhs"], item["sense"]))})
        return result

    def violation(self, z):
        """Return (largest raw violation of bounds and constraints, feasible flag)."""
        if not self.has_bounds and not self.constraint_info:
            return 0.0, True
        worst, feasible = 0.0, True
        if self.has_bounds and self.free.size:
            p = self.full(z)[self.free]
            lower, upper = self.lower[self.free], self.upper[self.free]
            with np.errstate(invalid="ignore"):
                below = np.where(np.isfinite(lower), lower - p, 0.0)
                above = np.where(np.isfinite(upper), p - upper, 0.0)
            amount = np.maximum(np.maximum(below, above), 0.0)
            if amount.size:
                worst = float(amount.max())
                limit = FEASIBILITY_TOL * np.maximum(self.free_scale, np.maximum(
                    np.where(np.isfinite(lower), np.abs(lower), 0), np.where(np.isfinite(upper), np.abs(upper), 0)))
                feasible = bool(np.all(amount <= limit))
        if self.constraint_info:
            values = self.constraint_values(z)
            senses = np.array([item["sense"] for item in self.constraint_info], dtype=object)
            rhs = np.array([item["rhs"] for item in self.constraint_info], float)
            amount = _violation(values, rhs, senses)
            amount = np.where(np.isfinite(amount), amount, np.inf)
            worst = max(worst, float(amount.max()))
            feasible = feasible and bool(np.all(amount <= FEASIBILITY_TOL * (1.0 + np.abs(rhs))))
        return worst, feasible

    # Derivatives with respect to the unscaled free parameters

    def jacobian(self, z):
        """Finite-difference Jacobian d(weighted residuals)/d(free parameters) (fit mode)."""
        free = self.free

        def residual(p):
            full = self.initial.copy()
            full[free] = p
            return self.raw_residuals(full)

        p = self.full(z)[free]
        return _jacobian(residual, p, self.lower[free], self.upper[free], self.free_scale)

    def gradient(self, z):
        """Finite-difference gradient of the objective w.r.t. the free parameters."""
        p = self.full(z)[self.free]

        def value(q):
            return np.array([self.objective(q / self.free_scale)])

        return _jacobian(value, p, self.lower[self.free], self.upper[self.free], self.free_scale)[0]

    def hessian(self, z):
        """Finite-difference Hessian of the objective w.r.t. the free parameters."""
        p = self.full(z)[self.free]

        def gradient(q):
            return self.gradient(q / self.free_scale)

        hess = _jacobian(gradient, p, self.lower[self.free], self.upper[self.free], self.free_scale)
        return 0.5 * (hess + hess.T)


def _violation(value, rhs, sense):
    value = np.asarray(value, float)
    with np.errstate(invalid="ignore"):
        return np.where(sense == "<=", np.maximum(value - rhs, 0.0),
                        np.where(sense == ">=", np.maximum(rhs - value, 0.0), np.abs(value - rhs)))


def build_problem(spec, data, model=None, objective=None):
    """Bind a specification to its data and return a `Problem`.

    `model(*inputs, *parameters)` and `objective(*parameters)` callables
    replace the expression or code of the specification (generated scripts
    pass their own functions). Raises StudioSpecError for invalid input.
    """
    return Problem(spec, data, model=model, objective=objective)


def check_solver(problem, solver_id, options=None):
    """List (path, message) reasons why a solver (with `options`) cannot handle the problem."""
    entry = _SOLVER_INDEX.get(solver_id)
    if entry is None:
        return [("solver.id", f"Unknown solver {solver_id!r}")]
    if options is None:
        options = problem.spec["solver"]["options"] if problem.spec["solver"]["id"] == solver_id else {}
    supports, label = entry["supports"], entry["label"]
    issues = []
    if not supports[problem.mode]:
        issues.append(("solver.id", f"{label} cannot be used in {problem.mode} mode"))
    if problem.has_bounds and not supports["bounds"]:
        issues.append(("solver.id", f"{label} does not support bounds; remove them or choose another solver"))
    if problem.has_linear and not supports["linear"]:
        issues.append(("constraints.linear", f"{label} does not support linear constraints"))
    if solver_id == "surrogateopt" and problem.has_linear_equality:
        issues.append(("constraints.linear", f"{label} supports linear inequalities only, not equalities"))
    if problem.has_nonlinear and not supports["nonlinear"]:
        issues.append(("constraints.nonlinear", f"{label} does not support nonlinear constraints"))
    if entry.get("max_free") and problem.free.size > entry["max_free"]:
        issues.append(("solver.id", f"{label} needs exactly one free parameter ({problem.free.size} are free)"))
    if solver_id == "least_squares" and options.get("method") == "lm":
        if problem.has_bounds:
            issues.append(("solver.options.method", "Levenberg–Marquardt does not support bounds"))
        if problem.loss != "linear":
            issues.append(("solver.loss", "Levenberg–Marquardt supports the linear loss only"))
        if problem.mode == "fit" and problem.n_residuals < problem.free.size:
            issues.append(("solver.options.method", "Levenberg–Marquardt needs at least as many "
                                                    "observations as free parameters"))
    return issues


# Progress recording

class EvaluationRecorder:
    """Count objective evaluations, track the best feasible point and report progress.

    `objective(z)` and `residuals(z)` wrap the problem's functions. Every
    evaluation calls `job.report(nfev, fun=…, best=…, violation=…, params=…,
    start=k)` when a job is given (which may raise `JobStopped`).
    """

    def __init__(self, problem, job=None):
        self.problem = problem
        self.job = job
        self.nfev = 0
        self.start = 0
        self.best = None          # best feasible value
        self.best_x = None
        self.best_violation = math.inf
        self._history = []
        self.begin_start(0)

    def begin_start(self, start):
        """Start a new multi-start run (keeps the global best and the counter)."""
        self.start = start
        self.start_nfev = 0
        self.start_best = None
        self.start_best_x = None
        self.start_best_violation = math.inf

    def objective(self, z):
        z = np.array(z, float).reshape(-1)
        value = self.problem.objective(z)
        self._record(z, value)
        return value

    def residuals(self, z):
        z = np.array(z, float).reshape(-1)
        residual = self.problem.residuals(z)
        self._record(z, self.problem.loss_value(residual))
        return residual

    @staticmethod
    def _better(value, violation, feasible, best, best_violation):
        if feasible:
            return best is None or value < best
        return best is None and violation < best_violation

    def _record(self, z, value):
        self.nfev += 1
        self.start_nfev += 1
        violation, feasible = self.problem.violation(z)
        if self._better(value, violation, feasible, self.start_best, self.start_best_violation):
            self.start_best_x = z.copy()
            self.start_best_violation = 0.0 if feasible else violation
            if feasible:
                self.start_best = value
        if self._better(value, violation, feasible, self.best, self.best_violation):
            self.best_x = z.copy()
            self.best_violation = 0.0 if feasible else violation
            if feasible:
                self.best = value
        self._history.append((self.nfev, self.best, value))
        if self.job is not None:
            point = self.best_x if self.best_x is not None else z
            self.job.report(self.nfev, fun=value, best=self.best, violation=violation,
                            params=self.problem.unpack(point), start=self.start)

    def history(self, limit=HISTORY_POINTS):
        """Recorded (step, best, fun) points as dicts, thinned to at most `limit`."""
        return [{"step": step, "best": best, "fun": fun} for step, best, fun in _thin(self._history, limit)]


def _thin(points, limit=HISTORY_POINTS):
    if len(points) <= limit:
        return list(points)
    stride = -(-len(points) // (limit - 1))
    result = list(points[::stride])
    if result[-1] is not points[-1]:
        result.append(points[-1])
    return result[-limit:] if len(result) > limit else result


# Solver adapters: each returns (z or None, status, message)

def _message(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return "; ".join(str(item) for item in value)
    return str(value)


def _status(result, converged_messages=()):
    message = _message(getattr(result, "message", ""))
    if getattr(result, "success", False):
        return "converged", message
    text = message.lower()
    if any(item in text for item in converged_messages):
        return "converged", message
    if "max" in text or "limit" in text or "exceed" in text:
        return "max_iter", message
    return "failed", message


def _none_if_zero(value):
    return None if not value else value


def _scipy_bounds(problem):
    from scipy.optimize import Bounds

    return Bounds(*problem.bounds) if problem.has_bounds else None


def _scipy_constraints(problem):
    from scipy.optimize import LinearConstraint, NonlinearConstraint

    constraints = []
    if problem.A_ineq.shape[0]:
        constraints.append(LinearConstraint(problem.A_ineq, -np.inf, problem.b_ineq))
    if problem.A_eq.shape[0]:
        constraints.append(LinearConstraint(problem.A_eq, problem.b_eq, problem.b_eq))
    if problem.n_nl_ineq:
        constraints.append(NonlinearConstraint(problem.nonlinear_ineq, -np.inf, 0.0))
    if problem.n_nl_eq:
        constraints.append(NonlinearConstraint(problem.nonlinear_eq, 0.0, 0.0))
    return constraints


def _flag_status(flag, message):
    if flag > 0:
        return "converged", message
    if flag == 0:
        return "max_iter", message
    return "failed", message


def _run_least_squares(ctx):
    from scipy.optimize import least_squares

    o = ctx.options
    kwargs = {"method": o["method"], "loss": ctx.problem.loss, "ftol": o["ftol"] or None,
              "xtol": o["xtol"] or None, "gtol": o["gtol"] or None, "x_scale": 1.0,
              "max_nfev": _none_if_zero(o["max_evaluations"])}
    if o["method"] != "lm":
        kwargs["bounds"] = ctx.problem.bounds
    result = least_squares(ctx.recorder.residuals, ctx.x0, **kwargs)
    status = "converged" if result.status > 0 else ("max_iter" if result.status == 0 else "failed")
    return result.x, status, str(result.message)


_MINIMIZE_METHODS = {"nelder_mead": "Nelder-Mead", "powell": "Powell", "lbfgsb": "L-BFGS-B", "tnc": "TNC",
                     "slsqp": "SLSQP", "trust_constr": "trust-constr", "cobyqa": "COBYQA"}


def _run_minimize(ctx):
    from scipy.optimize import minimize

    o, problem = ctx.options, ctx.problem
    method = _MINIMIZE_METHODS[ctx.solver]
    tol = None
    if ctx.solver in ("nelder_mead", "powell"):
        options = {"maxiter": _none_if_zero(o["max_iterations"]), "maxfev": _none_if_zero(o["max_evaluations"])}
        if ctx.solver == "nelder_mead":
            options.update(xatol=o["x_tol"], fatol=o["f_tol"], adaptive=o["adaptive"])
        else:
            options.update(xtol=o["x_tol"], ftol=o["f_tol"])
    elif ctx.solver == "lbfgsb":
        options = {"maxiter": _none_if_zero(o["max_iterations"]), "maxfun": _none_if_zero(o["max_evaluations"]),
                   "ftol": o["f_tol"], "gtol": o["g_tol"]}
    elif ctx.solver == "tnc":
        options = {"maxfun": _none_if_zero(o["max_evaluations"])}
        tol = o["tolerance"]
    elif ctx.solver == "slsqp":
        options = {"maxiter": o["max_iterations"], "ftol": o["f_tol"]}
    elif ctx.solver == "trust_constr":
        options = {"maxiter": o["max_iterations"], "gtol": o["g_tol"], "xtol": o["x_tol"]}
    else:
        options = {"maxfev": _none_if_zero(o["max_evaluations"]), "initial_tr_radius": o["initial_radius"],
                   "final_tr_radius": o["final_radius"]}
    options = {key: value for key, value in options.items() if value is not None}
    kwargs = {"method": method, "bounds": _scipy_bounds(problem), "options": options, "tol": tol}
    if ctx.entry["supports"]["nonlinear"]:
        kwargs["constraints"] = _scipy_constraints(problem)
    result = minimize(ctx.recorder.objective, np.clip(ctx.x0, *problem.bounds), **kwargs)
    status, message = _status(result)
    return result.x, status, message


def _run_differential_evolution(ctx):
    from scipy.optimize import differential_evolution

    o = ctx.options
    lo, hi = ctx.box
    result = differential_evolution(
        ctx.recorder.objective, list(zip(lo, hi)), maxiter=o["max_iterations"], popsize=o["population"],
        tol=o["tolerance"], polish=o["polish"], rng=ctx.seed, x0=np.clip(ctx.x0, lo, hi),
        constraints=_scipy_constraints(ctx.problem))
    status, message = _status(result)
    return result.x, status, message


def _run_dual_annealing(ctx):
    from scipy.optimize import dual_annealing

    o = ctx.options
    lo, hi = ctx.box
    result = dual_annealing(ctx.recorder.objective, list(zip(lo, hi)), maxiter=o["max_iterations"],
                            maxfun=o["max_evaluations"] or 1e7, rng=ctx.seed, x0=np.clip(ctx.x0, lo, hi),
                            no_local_search=not o["local_search"])
    status, message = _status(result)
    return result.x, status, message


def _run_shgo(ctx):
    from scipy.optimize import shgo

    o = ctx.options
    lo, hi = ctx.box
    constraints = _scipy_constraints(ctx.problem) or None
    result = shgo(ctx.recorder.objective, list(zip(lo, hi)), constraints=constraints, n=o["samples"],
                  iters=o["iterations"], sampling_method=o["sampling"])
    status, message = _status(result)
    x = result.x
    if o["polish"] and x is not None:
        # Simplicial sampling keeps local searches inside their cell; polish over the whole domain.
        from scipy.optimize import Bounds, minimize

        polished = minimize(ctx.recorder.objective, np.clip(x, lo, hi), method="SLSQP", bounds=Bounds(lo, hi),
                            constraints=constraints or (), options={"ftol": 1e-12, "maxiter": 500})
        if polished.success:
            x = polished.x
    return x, status, message


def _run_direct(ctx):
    from scipy.optimize import Bounds, direct

    o = ctx.options
    lo, hi = ctx.box
    result = direct(ctx.recorder.objective, Bounds(lo, hi), maxfun=_none_if_zero(o["max_evaluations"]),
                    maxiter=o["max_iterations"], eps=o["eps"], locally_biased=o["locally_biased"],
                    len_tol=o["len_tol"])
    status, message = _status(result)
    return result.x, status, message


class _BoundedStep:
    """Random step for basin hopping that stays inside the bounds (step size adapts)."""

    def __init__(self, stepsize, lower, upper, seed):
        self.stepsize = stepsize
        self.lower, self.upper = lower, upper
        self.rng = np.random.default_rng(seed)

    def __call__(self, x):
        step = self.rng.uniform(-self.stepsize, self.stepsize, np.shape(x))
        return np.clip(x + step, self.lower, self.upper)


def _run_basinhopping(ctx):
    from scipy.optimize import basinhopping

    o, problem = ctx.options, ctx.problem
    lo, hi = problem.bounds
    local = {"method": "L-BFGS-B", "bounds": _scipy_bounds(problem)}
    result = basinhopping(ctx.recorder.objective, np.clip(ctx.x0, lo, hi), niter=o["iterations"],
                          T=o["temperature"], stepsize=o["step"], minimizer_kwargs=local,
                          take_step=_BoundedStep(o["step"], lo, hi, ctx.seed), rng=ctx.seed)
    return result.x, "converged", _message(result.message)


def _run_lsqcurvefit(ctx):
    from .constrained_optimization import lsqcurvefit

    o, problem, recorder = ctx.options, ctx.problem, ctx.recorder
    count = problem.n_residuals

    def prediction(z, _xdata):
        return problem.transformed_residuals(recorder.residuals(z))

    x, _, _, flag, info = lsqcurvefit(prediction, np.clip(ctx.x0, *problem.bounds), np.arange(count, dtype=float),
                                      np.zeros(count), problem.bounds[0], problem.bounds[1], nargout=5,
                                      max_evaluations=_none_if_zero(o["max_evaluations"]), tol=o["tolerance"])
    return np.asarray(x, float), *_flag_status(flag, str(info.get("message", "")))


def _run_lsqnonlin(ctx):
    from .constrained_optimization import lsqnonlin

    o, problem, recorder = ctx.options, ctx.problem, ctx.recorder
    x, _, _, flag, info = lsqnonlin(lambda z: problem.transformed_residuals(recorder.residuals(z)),
                                    np.clip(ctx.x0, *problem.bounds), problem.bounds[0], problem.bounds[1],
                                    nargout=5, max_evaluations=_none_if_zero(o["max_evaluations"]),
                                    tol=o["tolerance"])
    return np.asarray(x, float), *_flag_status(flag, str(info.get("message", "")))


def _runtime_failure(error):
    message = str(error)
    return None, ("max_iter" if "maximum" in message.lower() or "limit" in message.lower() else "failed"), message


def _run_fminsearch(ctx):
    from .optimization import fminsearch

    o = ctx.options
    try:
        x = fminsearch(ctx.recorder.objective, ctx.x0, x_tol=o["x_tol"], f_tol=o["f_tol"],
                       max_iterations=_none_if_zero(o["max_iterations"]),
                       max_evaluations=_none_if_zero(o["max_evaluations"]))
    except RuntimeError as error:
        return _runtime_failure(error)
    return np.atleast_1d(np.asarray(x, float)), "converged", "Simplex converged"


def _run_fminbnd(ctx):
    from .optimization import fminbnd

    o = ctx.options
    lo, hi = ctx.box
    try:
        x = fminbnd(lambda t: ctx.recorder.objective(np.array([t])), float(lo[0]), float(hi[0]),
                    tol=o["tolerance"] / ctx.problem.free_scale[0], max_evaluations=o["max_evaluations"])
    except RuntimeError as error:
        return _runtime_failure(error)
    return np.array([x]), "converged", "Bounded search converged"


def _run_fminunc(ctx):
    from .optimization_solvers import fminunc

    o = ctx.options
    x, _, flag, info = fminunc(ctx.recorder.objective, ctx.x0, nargout=4, tol=o["tolerance"],
                               max_iterations=o["max_iterations"])
    message = str(info.get("message", ""))
    if flag < 0 and "precision loss" in message.lower():
        flag = 1  # BFGS often stops at the optimum because finite differences reach their precision
    return np.atleast_1d(np.asarray(x, float)), *_flag_status(flag, message)


def _run_fmincon(ctx):
    from .optimization_solvers import fmincon

    o, problem = ctx.options, ctx.problem
    A = problem.A_ineq if problem.A_ineq.shape[0] else None
    b = problem.b_ineq if problem.A_ineq.shape[0] else None
    Aeq = problem.A_eq if problem.A_eq.shape[0] else None
    beq = problem.b_eq if problem.A_eq.shape[0] else None
    nonlcon = None
    if problem.has_nonlinear:
        def nonlcon(z):
            return problem.nonlinear_ineq(z), problem.nonlinear_eq(z)
    x, _, flag, info = fmincon(ctx.recorder.objective, np.clip(ctx.x0, *problem.bounds), A, b, Aeq, beq,
                               problem.bounds[0], problem.bounds[1], nonlcon, nargout=4, tol=o["tolerance"],
                               max_iterations=o["max_iterations"])
    return np.atleast_1d(np.asarray(x, float)), *_flag_status(flag, str(info.get("message", "")))


def _run_patternsearch(ctx):
    from .optimization_search import patternsearch

    o, problem = ctx.options, ctx.problem
    x, _, flag, info = patternsearch(ctx.recorder.objective, np.clip(ctx.x0, *problem.bounds), lb=problem.bounds[0],
                                     ub=problem.bounds[1], mesh_size=o["mesh_size"],
                                     mesh_tolerance=o["mesh_tolerance"], max_evaluations=o["max_evaluations"],
                                     nargout=4)
    message = "Mesh size below tolerance" if flag else "Evaluation limit reached"
    return np.atleast_1d(np.asarray(x, float)), *_flag_status(flag, message)


def _run_ga(ctx):
    from .optimization_search import ga

    o = ctx.options
    lo, hi = ctx.box
    x, _, flag, info = ga(ctx.recorder.objective, lo.size, lb=lo, ub=hi, seed=ctx.seed,
                          population_size=o["population"], max_generations=o["generations"], nargout=4)
    message = (f"Best value stalled after {info['generations']} generations" if flag
               else f"Generation limit ({info['generations']}) reached")
    return np.asarray(x, float), *_flag_status(flag, message)


def _run_particleswarm(ctx):
    from .optimization_search import particleswarm

    o = ctx.options
    lo, hi = ctx.box
    x, _, flag, info = particleswarm(ctx.recorder.objective, lo.size, lo, hi, seed=ctx.seed,
                                     swarm_size=o["swarm_size"], max_iterations=o["max_iterations"], nargout=4)
    message = (f"Swarm collapsed after {info['iterations']} iterations" if flag
               else f"Iteration limit ({info['iterations']}) reached")
    return np.asarray(x, float), *_flag_status(flag, message)


def _run_simulannealbnd(ctx):
    from .optimization_search import simulannealbnd

    o = ctx.options
    lo, hi = ctx.box
    x, _, flag, info = simulannealbnd(ctx.recorder.objective, np.clip(ctx.x0, lo, hi), lo, hi, seed=ctx.seed,
                                      max_iterations=o["max_iterations"], nargout=4)
    message = _message(info.get("message", "")).strip("[]'\"")
    return np.atleast_1d(np.asarray(x, float)), *_flag_status(flag, message)


def _run_surrogateopt(ctx):
    from .optimization_global_m28 import surrogateopt

    o, problem = ctx.options, ctx.problem
    lo, hi = ctx.box
    A = problem.A_ineq if problem.A_ineq.shape[0] else None
    b = problem.b_ineq if problem.A_ineq.shape[0] else None
    x, _, _, info = surrogateopt(ctx.recorder.objective, lo, hi, None, A, b, seed=ctx.seed,
                                 max_evaluations=_none_if_zero(o["max_evaluations"]), nargout=4)
    return np.asarray(x, float), "converged", f"Evaluation budget used ({info['funccount']} evaluations)"


_ADAPTERS = {
    "least_squares": _run_least_squares, "lsqcurvefit": _run_lsqcurvefit, "lsqnonlin": _run_lsqnonlin,
    **{key: _run_minimize for key in _MINIMIZE_METHODS},
    "differential_evolution": _run_differential_evolution, "dual_annealing": _run_dual_annealing,
    "shgo": _run_shgo, "direct": _run_direct, "basinhopping": _run_basinhopping,
    "fminsearch": _run_fminsearch, "fminbnd": _run_fminbnd, "fminunc": _run_fminunc, "fmincon": _run_fmincon,
    "patternsearch": _run_patternsearch, "ga": _run_ga, "particleswarm": _run_particleswarm,
    "simulannealbnd": _run_simulannealbnd, "surrogateopt": _run_surrogateopt,
}


class _Context:
    def __init__(self, **fields):
        self.__dict__.update(fields)


def latin_hypercube(lower, upper, count, seed):
    """Seeded Latin-hypercube sample of `count` points in the box [lower, upper]."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    rng = np.random.default_rng(seed)
    n = lower.size
    if count <= 0 or n == 0:
        return np.zeros((max(count, 0), n))
    strata = np.array([rng.permutation(count) for _ in range(n)]).T
    unit = (strata + rng.random((count, n))) / count
    return lower + unit * (upper - lower)


def start_points(problem, count, seed=0):
    """Multi-start points (scaled): the initial point, then count-1 Latin-hypercube points."""
    if count <= 1 or not problem.free.size:
        return [problem.x0.copy()]
    lo, hi = problem.box()
    return [problem.x0.copy()] + list(latin_hypercube(lo, hi, count - 1, seed))


# Results

class OptimResult:
    """Result of an Optimizer Studio run.

    Attributes: `spec`, `problem`, `params` (dict), `x` (full parameter vector
    in spec order), `fun`, `status` (converged, stopped, max_iter, failed),
    `message`, `solver`, `nfev`, `elapsed`, `history` (list of {step, best,
    fun}, at most 2000), `jacobian` (weighted residual Jacobian at the optimum
    in fit mode), `multistart` (list of starts or None), `active` (parameter ->
    "lower"/"upper"/None), `train_mask`, `val_mask`, `violation`, `warnings`.
    """

    def __init__(self, **fields):
        self.spec = None
        self.problem = None
        self.params = {}
        self.x = np.zeros(0)
        self.fun = math.nan
        self.status = "failed"
        self.message = ""
        self.solver = ""
        self.nfev = 0
        self.elapsed = 0.0
        self.history = []
        self.jacobian = None
        self.multistart = None
        self.active = {}
        self.train_mask = None
        self.val_mask = None
        self.violation = 0.0
        self.warnings = []
        self.profiles = {}
        self.__dict__.update(fields)

    @property
    def name(self):
        return self.spec["name"] if self.spec else ""

    @property
    def mode(self):
        return self.spec["mode"] if self.spec else ""

    @property
    def solver_label(self):
        entry = _SOLVER_INDEX.get(self.solver)
        return entry["label"] if entry else self.solver

    def __repr__(self):
        lines = [f"OptimResult {self.name} ({self.mode}, {self.solver_label}): {self.status}",
                 f"  fun = {self.fun:.6g}   evaluations = {self.nfev}   elapsed = {self.elapsed:.3g} s"]
        if self.violation:
            lines.append(f"  max. constraint violation = {self.violation:.3g}")
        width = max([len(name) for name in self.params] + [9])
        lines.append(f"  {'parameter'.ljust(width)}  {'value':>14}")
        fixed = set(self.problem.names[i] for i in np.flatnonzero(self.problem.fixed_mask)) if self.problem else set()
        for name, value in self.params.items():
            note = "  (fixed)" if name in fixed else ("  (at %s bound)" % self.active[name]
                                                      if self.active.get(name) else "")
            lines.append(f"  {name.ljust(width)}  {value:>14.8g}{note}")
        if self.message:
            lines.append(f"  {self.message}")
        return "\n".join(lines)

    def summary(self):
        """JSON-safe short summary (used as the job summary)."""
        return json_safe({"status": self.status, "message": self.message, "solver": self.solver,
                          "fun": self.fun, "nfev": self.nfev, "elapsed": self.elapsed, "params": self.params,
                          "violation": self.violation})

    def save(self, path):
        """Write the result (parameters, history, status, ...) to an .npz file; return the path."""
        steps = np.array([item["step"] for item in self.history], float)
        best = np.array([np.nan if item["best"] is None else item["best"] for item in self.history], float)
        funs = np.array([np.nan if item["fun"] is None else item["fun"] for item in self.history], float)
        arrays = {"names": np.array(list(self.params), dtype=str), "values": np.asarray(self.x, float),
                  "fun": np.float64(self.fun), "status": np.str_(self.status), "message": np.str_(self.message),
                  "solver": np.str_(self.solver), "nfev": np.int64(self.nfev),
                  "elapsed": np.float64(self.elapsed), "violation": np.float64(self.violation),
                  "history_step": steps, "history_best": best, "history_fun": funs,
                  "spec": np.str_(json.dumps(json_safe(self.spec)))}
        if self.train_mask is not None:
            arrays["train_mask"] = np.asarray(self.train_mask, bool)
            arrays["val_mask"] = np.asarray(self.val_mask, bool)
        if self.jacobian is not None:
            arrays["jacobian"] = np.asarray(self.jacobian, float)
        if self.multistart:
            arrays["multistart_fun"] = np.array([item["fun"] for item in self.multistart], float)
            arrays["multistart_status"] = np.array([item["status"] for item in self.multistart], dtype=str)
            arrays["multistart_params"] = np.array([[item["params"][name] for name in self.params]
                                                    for item in self.multistart], float)
        return save_arrays(path, arrays)


def _at_bounds(problem, full):
    active = {}
    for index, name in enumerate(problem.names):
        side = None
        if not problem.fixed_mask[index]:
            value, scale = full[index], problem.scales[index]
            for label, bound in (("lower", problem.lower[index]), ("upper", problem.upper[index])):
                if np.isfinite(bound) and abs(value - bound) <= 1e-6 * max(scale, abs(bound)):
                    side = label
        active[name] = side
    return active


def _choose(problem, recorder, z):
    """Pick the solver's point or the recorded best of this start, whichever is better."""
    candidates = []
    if z is not None and np.size(z) == problem.free.size and np.all(np.isfinite(z)):
        z = np.clip(np.asarray(z, float).reshape(-1), *problem.bounds) if problem.has_bounds \
            else np.asarray(z, float).reshape(-1)
        candidates.append(z)
    if recorder.start_best_x is not None:
        candidates.append(recorder.start_best_x)
    best = None
    for candidate in candidates:
        value = problem.objective(candidate)
        violation, feasible = problem.violation(candidate)
        key = (0, value) if feasible else (1, violation)
        if best is None or key < best[0]:
            best = (key, candidate, value, violation, feasible)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def solve(problem, solver_id, options=None, loss="linear", multistart=None, job=None):
    """Run one library solver on a `Problem` and return an `OptimResult`.

    `options` are validated against the library schema. `loss` overrides the
    problem's robust loss (fit mode). `multistart` is {count, seed} or a count:
    the first start is the initial point, the others are seeded
    Latin-hypercube points in the bounds (unbounded: initial ± 10·scale).
    `JobStopped` from the job, solver exceptions for non-convergence and
    iteration limits end the run with the best point found so far.
    """
    entry = solver_entry(solver_id)
    if loss is not None and loss != problem.loss:
        if loss not in LOSSES:
            raise StudioSpecError("solver.loss", "loss must be one of " + ", ".join(LOSSES))
        problem.loss = loss
    if options is None and problem.spec["solver"]["id"] == solver_id:
        options = problem.spec["solver"]["options"]
    options = solver_options(solver_id, options)
    issues = check_solver(problem, solver_id, options)
    if issues:
        raise StudioSpecError(*issues[0])
    if isinstance(multistart, dict):
        count, mseed = int(multistart.get("count", 0) or 0), int(multistart.get("seed", 0) or 0)
    else:
        count, mseed = int(multistart or 0), 0
    started = time.perf_counter()
    recorder = EvaluationRecorder(problem, job)
    problem.nonfinite = 0
    notes = []
    starts = start_points(problem, count, mseed)
    if len(starts) > 1 and solver_id in _NO_START:
        starts = starts[:1]
        notes.append("Multi-start skipped: the solver does not use a start point")
    adapter = _ADAPTERS[solver_id]
    runs = []
    stopped = False
    if not problem.free.size:
        try:
            recorder.objective(np.zeros(0))
        except JobStopped:
            stopped = True
        z = np.zeros(0)
        value = problem.objective(z)
        violation, feasible = problem.violation(z)
        runs.append({"start": 0, "z": z, "fun": value, "violation": violation, "feasible": feasible,
                     "status": "stopped" if stopped else "converged",
                     "message": "All parameters are fixed; nothing to optimize", "nfev": recorder.nfev,
                     "x0": z})
    for index, x0 in enumerate(starts if problem.free.size else ()):
        recorder.begin_start(index)
        seed = options.get("seed", 0) + index
        ctx = _Context(problem=problem, recorder=recorder, x0=np.asarray(x0, float), options=options,
                       solver=solver_id, entry=entry, seed=seed, box=problem.box(), start=index)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                z, status, message = adapter(ctx)
        except JobStopped:
            z, status, message = None, "stopped", "Stopped by the user"
            stopped = True
        except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            if recorder.start_best_x is None:
                raise
            z, status, message = None, "failed", f"{type(error).__name__}: {error}"
        chosen = _choose(problem, recorder, z)
        if chosen is not None:
            z, value, violation, feasible = chosen
            runs.append({"start": index, "z": z, "fun": value, "violation": violation, "feasible": feasible,
                         "status": status, "message": message, "nfev": recorder.start_nfev,
                         "x0": np.asarray(x0, float)})
        if stopped:
            break
    elapsed = time.perf_counter() - started
    if not runs:
        z = problem.x0.copy()
        value = problem.objective(z)
        violation, feasible = problem.violation(z)
        runs.append({"start": 0, "z": z, "fun": value, "violation": violation, "feasible": feasible,
                     "status": "stopped" if stopped else "failed",
                     "message": "Stopped before the first evaluation" if stopped else "No evaluation succeeded",
                     "nfev": recorder.nfev, "x0": z})
    best = min(runs, key=lambda run: (0, run["fun"]) if run["feasible"] else (1, run["violation"]))
    status, message = best["status"], best["message"]
    if stopped:
        status = "stopped"
        message = "Stopped by the user; the best point found so far is kept"
    if not best["feasible"]:
        notes.append(f"No feasible point found (largest violation {best['violation']:.3g})")
        if status == "converged":
            status = "failed"
    if problem.nonfinite:
        notes.append(f"The {'model' if problem.mode == 'fit' else 'objective'} returned NaN or inf in "
                     f"{problem.nonfinite} evaluation(s); these were penalized")
    if notes:
        message = "; ".join([message.rstrip(".")] + notes) if message else "; ".join(notes)
    full = problem.full(best["z"])
    params = {name: float(value) for name, value in zip(problem.names, full)}
    jacobian = None
    if problem.mode == "fit":
        jacobian = problem.jacobian(best["z"]) if problem.free.size else np.zeros((problem.n_residuals, 0))
    table = None
    if len(starts) > 1:
        table = [{"start": run["start"], "fun": run["fun"], "status": run["status"], "message": run["message"],
                  "params": problem.unpack(run["z"]), "initial": problem.unpack(run["x0"]),
                  "nfev": run["nfev"], "violation": run["violation"], "feasible": run["feasible"]}
                 for run in runs]
    return OptimResult(
        spec=problem.spec, problem=problem, params=params, x=full, fun=float(best["fun"]), status=status,
        message=message, solver=solver_id, nfev=recorder.nfev, elapsed=elapsed, history=recorder.history(),
        jacobian=jacobian, multistart=table, active=_at_bounds(problem, full),
        train_mask=getattr(problem, "train_mask", None), val_mask=getattr(problem, "val_mask", None),
        violation=float(best["violation"]), warnings=[message for _, message in problem.warnings])


def run(spec, data, model=None, objective=None, *, verbose=False):
    """Normalize, build and solve a specification inside a job; return an `OptimResult`.

    `data` maps variable names to arrays (see `load_data`). A stop request
    ends the run with status "stopped" and the best point found so far.

    Example: result = run(spec, {"t": t, "y": y})
    """
    spec = normalize(spec)
    problem = build_problem(spec, data, model=model, objective=objective)
    issues = check_solver(problem, spec["solver"]["id"])
    if issues:
        raise StudioSpecError(*issues[0])
    name = spec["name"]
    solver = spec["solver"]
    with jobs.begin("optimizer", f"Optimizing {name}", tag=name, verbose=verbose) as job:
        try:
            result = solve(problem, solver["id"], solver["options"], solver["loss"], solver["multistart"], job=job)
        except JobStopped:  # pragma: no cover - solve keeps partial results itself
            result = OptimResult(spec=spec, problem=problem, status="stopped", message="Stopped by the user",
                                 solver=solver["id"])
        job.summary = result.summary()
        if result.status == "stopped":
            job.finish("stopped", job.summary)
    return result


# Checking a specification for the desktop

def _classify(spec, names, diagnostics):
    mode = spec["mode"]
    params = [item["name"] for item in spec["parameters"]]
    data = spec["data"]
    inputs = list(data["inputs"]) if mode == "fit" else list(data["inputs"]) + list(data["outputs"])
    outputs = list(data["outputs"]) if mode == "fit" else []
    key = "model" if mode == "fit" else "objective"
    section = spec[key]
    sources = []
    if section["form"] == "expression" and section["expression"].strip():
        sources.append((f"{key}.expression", section["expression"], "expression"))
    elif section["form"] == "code" and section["code"].strip():
        sources.append((f"{key}.code", section["code"], "code"))
    for index, item in enumerate(spec["constraints"]["nonlinear"]):
        if item["expression"].strip():
            sources.append((f"constraints.nonlinear[{index}].expression", item["expression"], "constraint"))
    used_params = set()
    for path, text, kind in sources:
        try:
            tree = _parse_code(text, path) if kind == "code" else _parse_expression(text, path)
        except StudioSpecError as error:
            diagnostics.append({"path": error.path, "message": error.message})
            continue
        if kind == "code":
            args = _function_args(text)
            if args is None:
                diagnostics.append({"path": path, "message": f"The code must define a function {key}(...)"})
                continue
            expected = (inputs if mode == "fit" else []) + params
            if len(args) != len(expected):
                diagnostics.append({"path": path, "message": f"{key}() takes {len(args)} arguments but needs "
                                                             f"{len(expected)}: {', '.join(expected)}"})
            for name in args:
                if name in params and name not in names["parameters"]:
                    names["parameters"].append(name)
                elif name in inputs and name not in names["inputs"]:
                    names["inputs"].append(name)
            used_params.update(params)
            free = [name for name in _free_names(tree) if name not in SAFE_BUILTINS]
        else:
            free = _free_names(tree)
        for name in free:
            if name in params:
                bucket = "parameters"
                used_params.add(name)
            elif name in inputs or (kind == "constraint" and name in outputs):
                bucket = "inputs"
            elif name in MATH or name in MODULES:
                bucket = "functions"
            else:
                bucket = "unknown"
                if name in outputs:
                    message = f"{name!r} is an output; the model may use only inputs and parameters"
                else:
                    message = f"Unknown name {name!r}; use an input, a parameter or a math function"
                diagnostics.append({"path": path, "message": message})
            if name not in names[bucket]:
                names[bucket].append(name)
    if sources and spec[key]["form"] == "expression":
        for index, item in enumerate(spec["parameters"]):
            if item["name"] not in used_params and not item["fixed"]:
                diagnostics.append({"path": f"parameters[{index}].name",
                                    "message": f"Parameter {item['name']!r} does not appear in the {key}"})


def analyze(spec, namespace, path=None):
    """Check a specification for the desktop (`optim_check`); never raises for user errors.

    Returns {spec, diagnostics [{path, message}], names {inputs, parameters,
    functions, unknown}, data {name: shape}, preview} where preview holds
    {sse, rms} (fit) or {value} (minimize) at the initial values. Data
    variables come from `namespace`, or from the .npz file at `path`.
    """
    diagnostics = []
    names = {"inputs": [], "parameters": [], "functions": [], "unknown": []}
    shapes, preview = {}, {}
    normalized = spec
    try:
        normalized, errors = _normalize(spec)
        diagnostics.extend({"path": error.path, "message": error.message} for error in errors)
        _classify(normalized, names, diagnostics)
        stored = None
        if path is not None:
            try:
                stored = load_arrays(path)
            except (OSError, ValueError) as error:
                diagnostics.append({"path": "data.source", "message": f"Cannot read the data file: {error}"})
        data = {}
        for name in _data_names(normalized):
            if namespace is not None and name in namespace:
                value = namespace[name]
            elif stored is not None and name in stored:
                value = stored[name]
            else:
                diagnostics.append({"path": _data_path(normalized, name),
                                    "message": f"Variable {name!r} is not in the workspace"})
                continue
            array = np.asarray(value)
            data[name] = array
            shapes[name] = list(array.shape)
        if not diagnostics:
            try:
                problem = build_problem(normalized, data)
            except StudioSpecError as error:
                diagnostics.append({"path": error.path, "message": error.message})
            else:
                diagnostics.extend({"path": where, "message": message} for where, message in problem.warnings)
                diagnostics.extend({"path": where, "message": message}
                                   for where, message in check_solver(problem, normalized["solver"]["id"]))
                if problem.mode == "fit":
                    residual = problem.raw_residuals(problem.initial)
                    sse = float(np.sum(residual * residual))
                    preview = {"sse": sse if math.isfinite(sse) else None,
                               "rms": math.sqrt(sse / residual.size) if math.isfinite(sse) and residual.size
                               else None}
                else:
                    value = problem.objective(problem.x0)
                    preview = {"value": value if not problem.nonfinite else None}
                violation, feasible = problem.violation(problem.x0)
                if not feasible:
                    preview["violation"] = violation
    except Exception as error:  # a checker must not fail on odd input
        diagnostics.append({"path": "", "message": f"{type(error).__name__}: {error}"})
    return json_safe({"spec": normalized, "diagnostics": diagnostics, "names": names, "data": shapes,
                      "preview": preview})
