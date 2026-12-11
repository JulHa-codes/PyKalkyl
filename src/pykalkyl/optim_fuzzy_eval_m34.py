"""Fuzzy system evaluation, surfaces, conversion, comparison and data-driven generation (M34)."""

import copy
import itertools

import numpy as np

from .control_fuzzy_m28 import _MFS, defuzz, subclust
from .optim_fuzzy_m34 import _even_mfs, _fis_check, sugfis
from .optim_util_m34 import choice, integer, merge_options, outputs, real_array, vector

_EVAL_DEFAULTS = {"NumSamplePoints": 101, "OutOfRangeInputValueMessage": "warning"}
_SURF_DEFAULTS = {"InputIndex": [1, 2], "OutputIndex": 1, "NumGridPoints": [15, 15], "ReferenceInputs": None}


def evalfisOptions(**options):
    """Create evaluation settings for evalfis.

    NumSamplePoints (default 101, at least 2) is the resolution of the Mamdani output sets;
    OutOfRangeInputValueMessage is 'warning' (default), 'error' or 'none' - only 'error' changes
    behavior: inputs outside a variable's range then raise an error.

    Example: opts = evalfisOptions(NumSamplePoints=201)
    """
    opts = merge_options(_EVAL_DEFAULTS, options, "evalfisOptions")
    opts["NumSamplePoints"] = integer(opts["NumSamplePoints"], 2, "NumSamplePoints")
    opts["OutOfRangeInputValueMessage"] = choice(opts["OutOfRangeInputValueMessage"],
                                                 ("warning", "error", "none"), "OutOfRangeInputValueMessage")
    return opts


def _mf_values(mf, x):
    return _MFS[mf["Type"]](x, np.asarray(mf["Parameters"], float))


def _firing(fis, x):
    """Firing strength of every rule, shape (N, rules)."""
    and_min = fis["AndMethod"] == "min"
    or_max = fis["OrMethod"] == "max"
    out = np.zeros((x.shape[0], len(fis["Rules"])))
    for r, rule in enumerate(fis["Rules"]):
        terms = []
        for i, entry in enumerate(rule["Antecedent"]):
            if entry == 0:
                continue
            mu = _mf_values(fis["Inputs"][i]["MembershipFunctions"][abs(entry) - 1], x[:, i])
            terms.append(mu if entry > 0 else 1.0 - mu)
        stack = np.vstack(terms)
        if rule["Connection"] == 1:
            value = stack.min(axis=0) if and_min else stack.prod(axis=0)
        else:
            value = stack.max(axis=0) if or_max else 1.0 - (1.0 - stack).prod(axis=0)
        out[:, r] = value * rule["Weight"]
    return out


def _input_matrix(fis, inputs, options):
    nin = len(fis["Inputs"])
    x = real_array(inputs, "inputs")
    if x.ndim == 0:
        x = x.reshape(1, 1)
    elif x.ndim == 1:
        x = x.reshape(-1, 1) if nin == 1 else x.reshape(1, -1)
    if x.ndim != 2 or x.shape[1] != nin:
        raise ValueError(f"inputs must have {nin} column(s), one per input variable")
    if options["OutOfRangeInputValueMessage"] == "error":
        for i, var in enumerate(fis["Inputs"]):
            lo, hi = var["Range"]
            if np.any((x[:, i] < lo) | (x[:, i] > hi)):
                raise ValueError(f"Input '{var['Name']}' lies outside its range")
    return x


def evalfis(fis, inputs, options=None):
    """Evaluate a fuzzy system at crisp inputs.

    inputs is a vector with one value per input (one case), or a matrix with one row per case (a
    single-input system also accepts a plain vector of cases). Mamdani systems clip or scale each
    output set by the rule strength, aggregate and defuzzify on NumSamplePoints samples; Sugeno
    systems return the weighted average (or sum) of the constant or linear rule outputs, 0 when no
    rule fires. A Mamdani output with no active rule defuzzifies the zero set to the range
    midpoint (centroid). Returns an N-by-outputs array. options comes from evalfisOptions.

    Example: y = evalfis(addRule(addOutput(addInput(mamfis(), [0, 10], Name='x', NumMFs=2), [0, 10], Name='y', NumMFs=2), [[1, 1, 1, 1], [2, 2, 1, 1]]), [5])
    """
    _fis_check(fis)
    opts = evalfisOptions(**(options or {}))
    if not fis["Rules"]:
        raise ValueError("The system has no rules")
    if not fis["Outputs"]:
        raise ValueError("The system has no outputs")
    x = _input_matrix(fis, inputs, opts)
    fire = _firing(fis, x)
    result = np.zeros((x.shape[0], len(fis["Outputs"])))
    for k, var in enumerate(fis["Outputs"]):
        mfs = var["MembershipFunctions"]
        active = [(r, rule["Consequent"][k]) for r, rule in enumerate(fis["Rules"]) if rule["Consequent"][k]]
        if fis["Type"] == "sugeno":
            total = np.zeros(x.shape[0])
            weighted = np.zeros(x.shape[0])
            for r, entry in active:
                p = np.asarray(mfs[abs(entry) - 1]["Parameters"], float)
                z = np.full(x.shape[0], p[0]) if mfs[abs(entry) - 1]["Type"] == "constant" \
                    else x @ p[:-1] + p[-1]
                weighted += fire[:, r] * z
                total += fire[:, r]
            if fis["DefuzzificationMethod"] == "wtsum":
                result[:, k] = weighted
            else:
                result[:, k] = np.divide(weighted, total, out=np.zeros_like(total), where=total > 0)
            continue
        grid = np.linspace(var["Range"][0], var["Range"][1], opts["NumSamplePoints"])
        for n in range(x.shape[0]):
            agg = np.zeros(grid.size)
            for r, entry in active:
                mu = _mf_values(mfs[abs(entry) - 1], grid)
                mu = mu if entry > 0 else 1.0 - mu
                shaped = np.minimum(fire[n, r], mu) if fis["ImplicationMethod"] == "min" else fire[n, r] * mu
                if fis["AggregationMethod"] == "max":
                    agg = np.maximum(agg, shaped)
                elif fis["AggregationMethod"] == "sum":
                    agg = agg + shaped
                else:
                    agg = 1.0 - (1.0 - agg) * (1.0 - shaped)
            result[n, k] = defuzz(grid, agg, fis["DefuzzificationMethod"])
    return result


def gensurfOptions(**options):
    """Create grid settings for gensurf.

    InputIndex lists one or two one-based input numbers (default [1, 2]), OutputIndex the output
    (default 1), NumGridPoints the grid size per input (default [15, 15]) and ReferenceInputs the
    fixed values for the remaining inputs (default: range midpoints).

    Example: opts = gensurfOptions(NumGridPoints=[5, 5])
    """
    return merge_options(_SURF_DEFAULTS, options, "gensurfOptions")


def gensurf(fis, options=None):
    """Sample a system's output surface over a grid of one or two inputs.

    Returns (x, y, z) for two inputs (x and y are grid axes as vectors, z has shape
    len(x)-by-len(y)) or (x, z) for one input. options comes from gensurfOptions; the
    inputs not swept stay at ReferenceInputs.

    Example: x, z = gensurf(addRule(addOutput(addInput(mamfis(), [0, 10], Name='x', NumMFs=2), [0, 10], Name='y', NumMFs=2), [[1, 1, 1, 1], [2, 2, 1, 1]]), gensurfOptions(InputIndex=1, NumGridPoints=4))
    """
    _fis_check(fis)
    opts = gensurfOptions(**(options or {}))
    nin = len(fis["Inputs"])
    idx = [integer(i, 1, "InputIndex") - 1 for i in np.ravel(opts["InputIndex"])]
    if len(idx) not in (1, 2) or len(set(idx)) != len(idx) or max(idx) >= nin:
        raise ValueError("InputIndex must name one or two distinct inputs of the system")
    out = integer(opts["OutputIndex"], 1, "OutputIndex") - 1
    if out >= len(fis["Outputs"]):
        raise ValueError("OutputIndex exceeds the number of outputs")
    counts = [integer(n, 2, "NumGridPoints") for n in np.ravel(opts["NumGridPoints"])]
    if len(counts) == 1:
        counts = counts * len(idx)
    if len(counts) != len(idx):
        raise ValueError("NumGridPoints needs one entry per swept input")
    ref = np.array([np.mean(v["Range"]) for v in fis["Inputs"]]) if opts["ReferenceInputs"] is None \
        else vector(opts["ReferenceInputs"], "ReferenceInputs", size=nin)
    axes = [np.linspace(*fis["Inputs"][i]["Range"], n) for i, n in zip(idx, counts)]
    mesh = np.meshgrid(*axes, indexing="ij")
    flat = np.tile(ref, (mesh[0].size, 1))
    for i, grid in zip(idx, mesh):
        flat[:, i] = grid.ravel()
    z = evalfis(fis, flat)[:, out].reshape(mesh[0].shape)
    return (axes[0], z) if len(idx) == 1 else (axes[0], axes[1], z)


def comparefis(fis1, fis2, tol=1e-12, *, nargout=1):
    """Compare two systems structurally, allowing a numeric tolerance on parameters.

    Returns True when type, methods, variables, membership functions and rules agree. With nargout=2
    a list of paths where they differ is returned as well.

    Example: same = comparefis(mamfis(), mamfis(Name='other'))
    """
    _fis_check(fis1)
    _fis_check(fis2)
    diffs = []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                if key not in a or key not in b:
                    diffs.append(f"{path}.{key}")
                else:
                    walk(a[key], b[key], f"{path}.{key}")
        elif isinstance(a, (list, tuple, np.ndarray)) and isinstance(b, (list, tuple, np.ndarray)):
            if len(a) != len(b):
                diffs.append(path)
            else:
                for i, (u, v) in enumerate(zip(a, b)):
                    walk(u, v, f"{path}[{i}]")
        elif isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
            if abs(float(a) - float(b)) > tol:
                diffs.append(path)
        elif a != b:
            diffs.append(path)

    walk({k: v for k, v in fis1.items() if k != "Name"}, {k: v for k, v in fis2.items() if k != "Name"}, "fis")
    return outputs(nargout, not diffs, diffs)


def convertToSugeno(fis):
    """Convert a Mamdani system to a zero-order Sugeno system.

    Each output set becomes a constant equal to its centroid (computed on a 1001-point grid). Rules
    and input variables are kept; implication becomes the product, aggregation the sum and
    defuzzification the weighted average. The results approximate, not equal, the original.

    Example: s = convertToSugeno(addMF(addOutput(mamfis(), [0, 10], Name='y'), 'y', 'trimf', [0, 5, 10], Name='mid'))
    """
    _fis_check(fis)
    if fis["Type"] != "mamdani":
        raise ValueError("Only Mamdani systems can be converted")
    result = copy.deepcopy(fis)
    for var in result["Outputs"]:
        grid = np.linspace(*var["Range"], 1001)
        for mf in var["MembershipFunctions"]:
            mf["Parameters"] = np.array([defuzz(grid, _mf_values(mf, grid), "centroid")])
            mf["Type"] = "constant"
    for rule in result["Rules"]:
        if any(c < 0 for c in rule["Consequent"]):
            raise ValueError("Rules with negated consequents cannot be converted")
    result.update({"Type": "sugeno", "ImplicationMethod": "prod", "AggregationMethod": "sum",
                   "DefuzzificationMethod": "wtaver"})
    return result


_GEN_DEFAULTS = {
    "GridPartition": {"NumMembershipFunctions": 2, "InputMembershipFunctionType": "gbellmf",
                      "OutputMembershipFunctionType": "linear"},
    "SubtractiveClustering": {"ClusterInfluenceRange": 0.5, "OutputMembershipFunctionType": "linear"},
}


def genfisOptions(approach, **options):
    """Create settings for genfis.

    approach is 'GridPartition' (NumMembershipFunctions per input, scalar or vector, default 2;
    InputMembershipFunctionType trimf/trapmf/gaussmf/gbellmf, default gbellmf) or
    'SubtractiveClustering' (ClusterInfluenceRange in (0, 1], default 0.5; Gaussian input sets).
    OutputMembershipFunctionType is 'linear' (default) or 'constant'.

    Example: opts = genfisOptions('GridPartition', NumMembershipFunctions=3, InputMembershipFunctionType='gaussmf')
    """
    name = choice(approach, tuple(_GEN_DEFAULTS), "approach")
    opts = {"Approach": name, **merge_options(_GEN_DEFAULTS[name], options, f"genfisOptions('{name}')")}
    opts["OutputMembershipFunctionType"] = choice(opts["OutputMembershipFunctionType"],
                                                  ("linear", "constant"), "OutputMembershipFunctionType")
    return opts


def genfis(inputData, outputData, options=None):
    """Build a Sugeno system from data.

    inputData is N-by-m and outputData N-by-q (or a vector). Grid partition places evenly spaced
    sets on each input and one rule per combination; subtractive clustering (run on the inputs
    only) creates one Gaussian rule per cluster centre. Rule outputs (constant, or linear in the
    inputs) are fitted by least squares on the normalized rule strengths. Returns a Sugeno system
    with inputs in1..inm and outputs out1..outq. options comes from genfisOptions.

    Example: fis = genfis([[0], [1], [2], [3]], [[1], [3], [5], [7]], genfisOptions('GridPartition', NumMembershipFunctions=2, InputMembershipFunctionType='gaussmf'))
    """
    x = real_array(inputData, "inputData")
    x = x.reshape(-1, 1) if x.ndim == 1 else x
    y = real_array(outputData, "outputData")
    y = y.reshape(-1, 1) if y.ndim == 1 else y
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError("inputData and outputData need the same number (at least 2) of rows")
    opts = genfisOptions("GridPartition") if options is None else dict(options)
    approach = choice(opts.get("Approach", "GridPartition"), tuple(_GEN_DEFAULTS), "Approach")
    full = {**_GEN_DEFAULTS[approach], **opts}
    m, q = x.shape[1], y.shape[1]
    low, high = x.min(axis=0), x.max(axis=0)
    high = np.where(high > low, high, low + 1.0)
    inputs, combos = [], None
    if approach == "GridPartition":
        counts = [integer(n, 1, "NumMembershipFunctions") for n in np.ravel(full["NumMembershipFunctions"])]
        counts = counts * m if len(counts) == 1 else counts
        if len(counts) != m:
            raise ValueError("NumMembershipFunctions needs one entry per input")
        kind = choice(full["InputMembershipFunctionType"], ("trimf", "trapmf", "gaussmf", "gbellmf"),
                      "InputMembershipFunctionType")
        for i in range(m):
            inputs.append({"Name": f"in{i + 1}", "Range": np.array([low[i], high[i]]),
                           "MembershipFunctions": _even_mfs(low[i], high[i], counts[i], kind)})
        combos = list(itertools.product(*[range(1, n + 1) for n in counts]))
    else:
        ra = float(full["ClusterInfluenceRange"])
        centers, sigma = subclust(x, ra, nargout=2)
        sigma = np.ravel(sigma)
        for i in range(m):
            mfs = [{"Name": f"mf{k + 1}", "Type": "gaussmf", "Parameters": np.array([sigma[i], centers[k, i]])}
                   for k in range(centers.shape[0])]
            inputs.append({"Name": f"in{i + 1}", "Range": np.array([low[i], high[i]]), "MembershipFunctions": mfs})
        combos = [(k + 1,) * m for k in range(centers.shape[0])]
    rules_n = len(combos)
    fis = sugfis(Name="genfis_system")
    fis["Inputs"] = inputs
    fis["Outputs"] = [{"Name": f"out{k + 1}", "Range": np.array([y[:, k].min(), max(y[:, k].max(), y[:, k].min() + 1e-12)]),
                       "MembershipFunctions": []} for k in range(q)]
    fis["Rules"] = [{"Antecedent": [int(v) for v in c], "Consequent": [r + 1] * q, "Weight": 1.0, "Connection": 1}
                    for r, c in enumerate(combos)]
    strength = _firing(fis, x)
    norm = strength / np.maximum(strength.sum(axis=1, keepdims=True), 1e-300)
    constant = full["OutputMembershipFunctionType"] == "constant"
    if constant:
        design = norm
    else:
        design = np.hstack([norm * x[:, [i]] for i in range(m)] + [norm])
    for k in range(q):
        coef = np.linalg.lstsq(design, y[:, k], rcond=None)[0]
        for r in range(rules_n):
            if constant:
                params, kind = np.array([coef[r]]), "constant"
            else:
                params = np.array([coef[i * rules_n + r] for i in range(m)] + [coef[m * rules_n + r]])
                kind = "linear"
            fis["Outputs"][k]["MembershipFunctions"].append({"Name": f"mf{r + 1}", "Type": kind, "Parameters": params})
    return fis
