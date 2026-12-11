"""Fuzzy inference systems as plain dicts (M34): construction, editing and rule text."""

import copy
import re

import numpy as np

from .control_fuzzy_m28 import _MFS
from .optim_util_m34 import choice, integer, real_array, vector

_MAMDANI = {"AndMethod": ("min", "prod"), "OrMethod": ("max", "probor"),
            "ImplicationMethod": ("min", "prod"), "AggregationMethod": ("max", "sum", "probor"),
            "DefuzzificationMethod": ("centroid", "bisector", "mom", "lom", "som")}
_SUGENO = {"AndMethod": ("prod", "min"), "OrMethod": ("probor", "max"),
           "DefuzzificationMethod": ("wtaver", "wtsum")}
_AUTO_TYPES = ("trimf", "trapmf", "gaussmf", "gbellmf")


def _fis_check(fis):
    if not isinstance(fis, dict) or fis.get("form") != "fis":
        raise ValueError("fis must come from mamfis or sugfis")
    return fis


def _method(name, value, options):
    return choice(value, options, name)


def mamfis(*, Name="mamdani_fis", AndMethod="min", OrMethod="max", ImplicationMethod="min",
           AggregationMethod="max", DefuzzificationMethod="centroid"):
    """Create an empty Mamdani-type fuzzy system dict.

    AndMethod is 'min' or 'prod'; OrMethod 'max' or 'probor'; ImplicationMethod 'min' or 'prod';
    AggregationMethod 'max', 'sum' or 'probor'; DefuzzificationMethod 'centroid', 'bisector', 'mom',
    'lom' or 'som'. Add variables, membership functions and rules with the add* commands, which
    return updated copies.

    Example: fis = mamfis(Name='tipper', AndMethod='prod')
    """
    given = {"AndMethod": AndMethod, "OrMethod": OrMethod, "ImplicationMethod": ImplicationMethod,
             "AggregationMethod": AggregationMethod, "DefuzzificationMethod": DefuzzificationMethod}
    fis = {"form": "fis", "Name": str(Name), "Type": "mamdani"}
    fis.update({k: _method(k, given[k], _MAMDANI[k]) for k in _MAMDANI})
    fis.update({"Inputs": [], "Outputs": [], "Rules": []})
    return fis


def sugfis(*, Name="sugeno_fis", AndMethod="prod", OrMethod="probor", DefuzzificationMethod="wtaver"):
    """Create an empty Sugeno-type fuzzy system dict.

    AndMethod is 'prod' or 'min'; OrMethod 'probor' or 'max'; DefuzzificationMethod 'wtaver' or
    'wtsum'. Implication is the product and aggregation the sum. Output membership functions are
    'constant' (one parameter) or 'linear' (one coefficient per input plus an offset).

    Example: fis = sugfis(Name='blend', DefuzzificationMethod='wtsum')
    """
    given = {"AndMethod": AndMethod, "OrMethod": OrMethod, "DefuzzificationMethod": DefuzzificationMethod}
    fis = {"form": "fis", "Name": str(Name), "Type": "sugeno"}
    fis.update({k: _method(k, given[k], _SUGENO[k]) for k in _SUGENO})
    fis.update({"ImplicationMethod": "prod", "AggregationMethod": "sum",
                "Inputs": [], "Outputs": [], "Rules": []})
    return fis


def _check_mf(kind, params, sugeno_output=False):
    if kind in ("constant", "linear"):
        if not sugeno_output:
            raise ValueError("'constant' and 'linear' are only valid for Sugeno outputs")
        p = vector(params, "params")
        if kind == "constant" and p.size != 1:
            raise ValueError("A constant membership function has one parameter")
        if kind == "linear" and p.size < 2:
            raise ValueError("A linear membership function needs at least 2 parameters")
        return p
    if sugeno_output:
        raise ValueError("Sugeno outputs use 'constant' or 'linear' membership functions")
    if kind not in _MFS:
        raise ValueError("Membership function type must be one of: " + ", ".join(sorted(_MFS)))
    p = vector(params, "params")
    _MFS[kind](np.array([0.0]), p)
    return p


def fismf(type, params, *, Name="mf"):
    """Describe one membership function by type, parameters and name.

    type is any membership function type such as trimf, trapmf, gaussmf, gbellmf, smf, zmf or
    pimf, and params are validated by trial evaluation. The types 'constant' and 'linear' (for
    Sugeno outputs) are also accepted when used with addMF.

    Example: mf = fismf('trimf', [0, 5, 10], Name='mid')
    """
    if type in ("constant", "linear"):
        p = vector(params, "params")
    else:
        p = _check_mf(type, params)
    return {"Name": str(Name), "Type": type, "Parameters": p}


def fisvar(range, *, Name="var", MembershipFunctions=None):
    """Describe a fuzzy variable by its range, name and optional membership functions.

    Example: v = fisvar([0, 10], Name='temperature', MembershipFunctions=[fismf('trimf', [0, 5, 10], Name='mid')])
    """
    r = vector(range, "range", size=2)
    if not r[0] < r[1]:
        raise ValueError("range must be increasing")
    mfs = [] if MembershipFunctions is None else copy.deepcopy(list(MembershipFunctions))
    return {"Name": str(Name), "Range": r, "MembershipFunctions": mfs}


def _even_mfs(lo, hi, count, kind, sugeno_inputs=None):
    if sugeno_inputs is not None:
        if kind in (None, "constant"):
            vals = np.linspace(lo, hi, count)
            return [{"Name": f"mf{i + 1}", "Type": "constant", "Parameters": np.array([v])}
                    for i, v in enumerate(vals)]
        if kind == "linear":
            return [{"Name": f"mf{i + 1}", "Type": "linear", "Parameters": np.zeros(sugeno_inputs + 1)}
                    for i in range(count)]
        raise ValueError("Sugeno outputs use 'constant' or 'linear' membership functions")
    kind = choice(kind or "trimf", _AUTO_TYPES, "MFType")
    step = (hi - lo) / (count - 1) if count > 1 else (hi - lo) / 2
    centers = np.linspace(lo, hi, count) if count > 1 else np.array([(lo + hi) / 2])
    out = []
    for i, c in enumerate(centers):
        if kind == "trimf":
            p = [c - step, c, c + step]
        elif kind == "trapmf":
            p = [c - step, c - step / 4, c + step / 4, c + step]
        elif kind == "gaussmf":
            p = [step / (2 * np.sqrt(2 * np.log(2))), c]
        else:
            p = [step / 2, 2.0, c]
        out.append({"Name": f"mf{i + 1}", "Type": kind, "Parameters": np.array(p, float)})
    return out


def _new_variable(fis, rng, Name, NumMFs, MFType, output):
    r = vector(rng, "range", size=2)
    if not r[0] < r[1]:
        raise ValueError("range must be increasing")
    group = fis["Outputs"] if output else fis["Inputs"]
    name = f"{'output' if output else 'input'}{len(group) + 1}" if Name is None else str(Name)
    if any(v["Name"] == name for v in fis["Inputs"] + fis["Outputs"]):
        raise ValueError(f"A variable named '{name}' already exists")
    count = integer(NumMFs, 0, "NumMFs")
    sug = len(fis["Inputs"]) if output and fis["Type"] == "sugeno" else None
    mfs = _even_mfs(r[0], r[1], count, MFType, sug) if count else []
    return {"Name": name, "Range": r, "MembershipFunctions": mfs}


def addInput(fis, range, *, Name=None, NumMFs=0, MFType="trimf"):
    """Return a copy of the system with one more input variable.

    range is [low, high]. NumMFs > 0 adds that many evenly spaced membership functions named
    mf1, mf2, ... of type MFType (trimf, trapmf, gaussmf or gbellmf; neighbors cross at 0.5).
    Existing rules receive a zero (unused) entry for the new input; linear Sugeno output
    functions gain a zero coefficient for it.

    Example: fis = addInput(mamfis(), [0, 10], Name='x', NumMFs=3)
    """
    result = copy.deepcopy(_fis_check(fis))
    result["Inputs"].append(_new_variable(result, range, Name, NumMFs, MFType, False))
    for rule in result["Rules"]:
        rule["Antecedent"] = list(rule["Antecedent"]) + [0]
    for var in result["Outputs"] if result["Type"] == "sugeno" else []:
        for mf in var["MembershipFunctions"]:
            if mf["Type"] == "linear":
                mf["Parameters"] = np.concatenate((np.asarray(mf["Parameters"], float)[:-1], [0.0],
                                                   np.asarray(mf["Parameters"], float)[-1:]))
    return result


def addOutput(fis, range, *, Name=None, NumMFs=0, MFType=None):
    """Return a copy of the system with one more output variable.

    NumMFs > 0 adds evenly spaced functions: for Mamdani systems of MFType trimf (default), trapmf,
    gaussmf or gbellmf; for Sugeno systems 'constant' (default; values spread over the range) or
    'linear' (zero coefficients, so add every input first).

    Example: fis = addOutput(addInput(sugfis(), [0, 10], Name='x'), [0, 100], Name='y', NumMFs=3)
    """
    result = copy.deepcopy(_fis_check(fis))
    result["Outputs"].append(_new_variable(result, range, Name, NumMFs, MFType, True))
    for rule in result["Rules"]:
        rule["Consequent"] = list(rule["Consequent"]) + [0]
    return result


def _find(fis, name, kind=None):
    groups = (("input", fis["Inputs"]), ("output", fis["Outputs"]))
    for label, group in groups:
        if kind not in (None, label):
            continue
        for index, var in enumerate(group):
            if var["Name"] == name:
                return label, index
    raise ValueError(f"No variable named '{name}'")


def _locate(fis, which, kind=None):
    if isinstance(which, str):
        return _find(fis, which, kind)
    position = integer(which, 1, "variable index") - 1
    label = kind or "input"
    group = fis["Inputs"] if label == "input" else fis["Outputs"]
    if position >= len(group):
        raise ValueError(f"The system has no {label} number {position + 1}")
    return label, position


def addMF(fis, varName, type, params, *, Name=None, VariableType=None):
    """Return a copy of the system with a membership function added to a variable.

    varName is the variable name (or an index with VariableType 'input'/'output'; without it the
    inputs are searched before the outputs). type and params are validated; Sugeno outputs take
    'constant' or 'linear' (linear needs inputs+1 parameters).

    Example: fis = addMF(addInput(mamfis(), [0, 10], Name='x'), 'x', 'trimf', [0, 5, 10], Name='mid')
    """
    result = copy.deepcopy(_fis_check(fis))
    kind = None if VariableType is None else choice(VariableType, ("input", "output"), "VariableType")
    label, index = _locate(result, varName, kind)
    var = (result["Inputs"] if label == "input" else result["Outputs"])[index]
    sug = label == "output" and result["Type"] == "sugeno"
    p = _check_mf(type, params, sug)
    if sug and type == "linear" and p.size != len(result["Inputs"]) + 1:
        raise ValueError(f"A linear output function needs {len(result['Inputs']) + 1} parameters")
    name = f"mf{len(var['MembershipFunctions']) + 1}" if Name is None else str(Name)
    if any(m["Name"] == name for m in var["MembershipFunctions"]):
        raise ValueError(f"The variable already has a membership function named '{name}'")
    var["MembershipFunctions"].append({"Name": name, "Type": type, "Parameters": p})
    return result


def _clean(rules):
    return [r for r in rules if any(r["Antecedent"]) and any(r["Consequent"])]


def removeInput(fis, which):
    """Return a copy without one input (by name or one-based index); its rule entries are dropped.

    Linear Sugeno coefficients for it are dropped. Rules left without any antecedent are removed.

    Example: fis = removeInput(addInput(addInput(mamfis(), [0, 1], Name='a'), [0, 1], Name='b'), 'a')
    """
    result = copy.deepcopy(_fis_check(fis))
    _, index = _locate(result, which, "input")
    del result["Inputs"][index]
    for var in result["Outputs"] if result["Type"] == "sugeno" else []:
        for mf in var["MembershipFunctions"]:
            if mf["Type"] == "linear":
                mf["Parameters"] = np.delete(np.asarray(mf["Parameters"], float), index)
    for rule in result["Rules"]:
        rule["Antecedent"] = [v for i, v in enumerate(rule["Antecedent"]) if i != index]
    result["Rules"] = _clean(result["Rules"])
    return result


def removeOutput(fis, which):
    """Return a copy without one output (by name or one-based index); its rule entries are dropped.

    Rules left without any consequent are removed.

    Example: fis = removeOutput(addOutput(addOutput(mamfis(), [0, 1], Name='a'), [0, 1], Name='b'), 'b')
    """
    result = copy.deepcopy(_fis_check(fis))
    _, index = _locate(result, which, "output")
    del result["Outputs"][index]
    for rule in result["Rules"]:
        rule["Consequent"] = [v for i, v in enumerate(rule["Consequent"]) if i != index]
    result["Rules"] = _clean(result["Rules"])
    return result


def removeMF(fis, varName, mfName, *, VariableType=None):
    """Return a copy without a membership function (by name or one-based index).

    Rule entries pointing at it become zero, later functions keep their meaning (indices shift
    down by one) and rules left empty are removed.

    Example: fis = removeMF(addInput(mamfis(), [0, 10], Name='x', NumMFs=3), 'x', 'mf2')
    """
    result = copy.deepcopy(_fis_check(fis))
    kind = None if VariableType is None else choice(VariableType, ("input", "output"), "VariableType")
    label, vi = _locate(result, varName, kind)
    var = (result["Inputs"] if label == "input" else result["Outputs"])[vi]
    names = [m["Name"] for m in var["MembershipFunctions"]]
    if isinstance(mfName, str):
        if mfName not in names:
            raise ValueError(f"No membership function named '{mfName}'")
        mi = names.index(mfName)
    else:
        mi = integer(mfName, 1, "mfName") - 1
        if mi >= len(names):
            raise ValueError("The variable has fewer membership functions")
    del var["MembershipFunctions"][mi]
    key = "Antecedent" if label == "input" else "Consequent"
    for rule in result["Rules"]:
        entries = list(rule[key])
        v = entries[vi]
        if abs(v) == mi + 1:
            entries[vi] = 0
        elif abs(v) > mi + 1:
            entries[vi] = v - int(np.sign(v))
        rule[key] = entries
    result["Rules"] = _clean(result["Rules"])
    return result


def fisrule(antecedent, consequent, weight=1.0, connection=1):
    """Create a rule from membership indices.

    antecedent has one entry per input and consequent one per output: a positive one-based index
    selects a membership function, a negative index its complement, zero ignores the variable.
    weight lies in [0, 1]; connection is 1 (AND) or 2 (OR).

    Example: r = fisrule([1, 2], [3], 0.5, 2)
    """
    a, c = vector(antecedent, "antecedent"), vector(consequent, "consequent")
    if np.any(a != np.round(a)) or np.any(c != np.round(c)):
        raise ValueError("Membership indices must be integers")
    w = float(vector(weight, "weight", size=1)[0])
    if not 0 <= w <= 1:
        raise ValueError("weight must lie in [0, 1]")
    if connection not in (1, 2):
        raise ValueError("connection must be 1 (AND) or 2 (OR)")
    return {"Antecedent": [int(v) for v in a], "Consequent": [int(v) for v in c], "Weight": w,
            "Connection": int(connection)}


_WEIGHT = re.compile(r"\(\s*([0-9.]+(?:[eE][-+]?\d+)?)\s*\)\s*$")
_CLAUSE = re.compile(r"^\(?\s*(\S+?)\s*(==|~=|=|\s+is\s+not\s+|\s+is\s+)\s*(\S+?)\s*\)?$")


def _clause(fis, text, group_name):
    match = _CLAUSE.match(text.strip())
    if not match:
        raise ValueError(f"Cannot read the rule clause '{text.strip()}'")
    var, op, mf = match.group(1), match.group(2).strip(), match.group(3)
    label, vi = _find(fis, var, group_name)
    mfs = [m["Name"] for m in (fis["Inputs"] if label == "input" else fis["Outputs"])[vi]["MembershipFunctions"]]
    if mf not in mfs:
        raise ValueError(f"Variable '{var}' has no membership function '{mf}'")
    sign = -1 if op in ("~=", "is not") else 1
    return vi, sign * (mfs.index(mf) + 1)


def _parse_rule(fis, text):
    body = re.sub(r"^\s*\d+\s*\.\s*", "", text.strip())
    weight = 1.0
    match = _WEIGHT.search(body)
    if match:
        weight, body = float(match.group(1)), body[:match.start()].rstrip()
    verbose = re.match(r"(?i)^if\s", body)
    if verbose:
        parts = re.split(r"(?i)\s+then\s+", body[3:].strip(), maxsplit=1)
        splitter, joiners = r"(?i)\s+(and|or)\s+", None
        out_splitter = r"(?i)\s+and\s+|\s*,\s*"
    else:
        parts = body.split("=>", 1)
        splitter, out_splitter = r"\s*([&|])\s*", None
    if len(parts) != 2:
        raise ValueError("A rule needs an antecedent and a consequent ('if ... then ...' or '... => ...')")
    pieces = re.split(splitter, parts[0].strip())
    clauses, joins = pieces[0::2], [j.lower() for j in pieces[1::2]]
    connection = 1
    if joins:
        kinds = {"and": 1, "&": 1, "or": 2, "|": 2}
        found = {kinds[j] for j in joins}
        if len(found) > 1:
            raise ValueError("Mix of AND and OR in one rule is not supported")
        connection = found.pop()
    ant, con = [0] * len(fis["Inputs"]), [0] * len(fis["Outputs"])
    for clause in clauses:
        vi, value = _clause(fis, clause, "input")
        ant[vi] = value
    outs = re.split(out_splitter or r"\s*,\s*", parts[1].strip())
    for clause in outs:
        vi, value = _clause(fis, clause, "output")
        con[vi] = value
    return {"Antecedent": ant, "Consequent": con, "Weight": weight, "Connection": connection}


def addRule(fis, rules):
    """Return a copy of the system with rules appended.

    rules is a matrix with rows [antecedents..., consequents..., weight, connection], a rule dict
    from fisrule, a text rule, or a list mixing these. Text forms: 'x==low & y==high => z==mid (0.5)'
    (use | for OR, ~= for NOT) or 'if x is low and y is high then z is mid (0.5)'. Index entries are
    checked against the number of membership functions.

    Example: fis = addRule(addOutput(addInput(mamfis(), [0, 10], Name='x', NumMFs=2), [0, 10], Name='y', NumMFs=2), 'x==mf1 => y==mf1')
    """
    result = copy.deepcopy(_fis_check(fis))
    nin, nout = len(result["Inputs"]), len(result["Outputs"])
    if isinstance(rules, (str, dict)):
        items = [rules]
    elif isinstance(rules, np.ndarray):
        items = [list(row) for row in np.atleast_2d(real_array(rules, "rules"))]
    elif isinstance(rules, (list, tuple)) and rules and isinstance(rules[0], (int, float, np.number)):
        items = [list(rules)]
    else:
        items = list(rules)
    for item in items:
        if isinstance(item, str):
            rule = _parse_rule(result, item)
        elif isinstance(item, dict):
            rule = fisrule(item["Antecedent"], item["Consequent"], item.get("Weight", 1.0),
                           item.get("Connection", 1))
        else:
            row = vector(item, "rule row")
            if row.size != nin + nout + 2:
                raise ValueError(f"A rule row needs {nin + nout + 2} entries (inputs, outputs, weight, connection)")
            rule = fisrule(row[:nin], row[nin:nin + nout], row[-2], int(row[-1]))
        if len(rule["Antecedent"]) != nin or len(rule["Consequent"]) != nout:
            raise ValueError("The rule must have one entry per input and per output")
        for entries, group in ((rule["Antecedent"], result["Inputs"]), (rule["Consequent"], result["Outputs"])):
            for value, var in zip(entries, group):
                if abs(value) > len(var["MembershipFunctions"]):
                    raise ValueError(f"Rule refers to a missing membership function of '{var['Name']}'")
        if not any(rule["Antecedent"]) or not any(rule["Consequent"]):
            raise ValueError("A rule needs at least one antecedent and one consequent entry")
        result["Rules"].append(rule)
    return result


def showrule(fis, indices=None, *, Format="symbolic"):
    """Return rules as text lines.

    Format 'symbolic' gives '1. (x==low) & (y==high) => (z==mid) (1)', 'verbose' gives
    '1. if x is low and y is high then z is mid (1)' and 'indexed' gives '1 2, 3 (1) : 1'. The
    trailing number is the rule weight (the indexed form adds the connection). Both text forms
    can be fed back to addRule. indices selects rules by one-based number (default all).

    Example: lines = showrule(addRule(addOutput(addInput(mamfis(), [0, 10], Name='x', NumMFs=2), [0, 10], Name='y', NumMFs=2), [1, 1, 1, 1]), Format='verbose')
    """
    _fis_check(fis)
    style = choice(Format, ("symbolic", "verbose", "indexed"), "Format")
    count = len(fis["Rules"])
    chosen = range(1, count + 1) if indices is None else [integer(i, 1, "rule index") for i in np.ravel(indices)]
    lines = []
    for number in chosen:
        if number > count:
            raise ValueError(f"The system has only {count} rules")
        rule = fis["Rules"][number - 1]
        w = f"{rule['Weight']:g}"
        if style == "indexed":
            lines.append(f"{' '.join(str(v) for v in rule['Antecedent'])}, "
                         f"{' '.join(str(v) for v in rule['Consequent'])} ({w}) : {rule['Connection']}")
            continue

        def clause(var, value, symbolic):
            mf = var["MembershipFunctions"][abs(value) - 1]["Name"]
            if symbolic:
                return f"({var['Name']}{'==' if value > 0 else '~='}{mf})"
            return f"{var['Name']} is {'' if value > 0 else 'not '}{mf}"

        sym = style == "symbolic"
        ants = [clause(v, a, sym) for v, a in zip(fis["Inputs"], rule["Antecedent"]) if a]
        cons = [clause(v, c, sym) for v, c in zip(fis["Outputs"], rule["Consequent"]) if c]
        glue = (" & " if rule["Connection"] == 1 else " | ") if sym else (" and " if rule["Connection"] == 1 else " or ")
        if sym:
            lines.append(f"{number}. {glue.join(ants)} => {', '.join(cons)} ({w})")
        else:
            lines.append(f"{number}. if {glue.join(ants)} then {' and '.join(cons)} ({w})")
    return lines
