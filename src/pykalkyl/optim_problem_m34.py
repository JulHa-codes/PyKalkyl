"""Linear and quadratic problem description as plain dicts (M34): variables, expressions, constraints."""

import numpy as np

from .optim_util_m34 import choice, integer, real_array, vector

_SENSES = ("<=", ">=", "==")


def _is(value, form):
    return isinstance(value, dict) and value.get("form") == form


def optimvar(name, n=1, *, LowerBound=None, UpperBound=None, Type="continuous"):
    """Declare a named vector of n decision variables with optional bounds.

    LowerBound and UpperBound are scalars or length-n vectors (default -inf and inf). Type is
    'continuous' or 'integer'. Returns a dict that optimexpr accepts as a term.

    Example: x = optimvar('x', 3, LowerBound=0, UpperBound=[4, 5, 6])
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be nonempty text")
    size = integer(n, 1, "n")
    kind = choice(Type, ("continuous", "integer"), "Type")

    def side(value, default, label):
        if value is None:
            return np.full(size, default)
        v = vector(value, label, allow_inf=True)
        if v.size == 1:
            v = np.full(size, v[0])
        if v.size != size:
            raise ValueError(f"{label} must be a scalar or have {size} elements")
        return v

    low, high = side(LowerBound, -np.inf, "LowerBound"), side(UpperBound, np.inf, "UpperBound")
    if np.any(low > high):
        raise ValueError("LowerBound must not exceed UpperBound")
    return {"form": "optimvar", "Name": name, "Size": size, "LowerBound": low, "UpperBound": high,
            "Type": kind}


def _as_expr(item):
    if _is(item, "optimexpr"):
        return item
    if _is(item, "optimvar"):
        return optimexpr(item, 1)
    raise ValueError("Expected a variable or an expression")


def _add_variable(table, var):
    old = table.get(var["Name"])
    if old is not None and not _same_variable(old, var):
        raise ValueError(f"Two different variables are named '{var['Name']}'")
    table[var["Name"]] = var


def _same_variable(a, b):
    return (a["Size"] == b["Size"] and a["Type"] == b["Type"]
            and np.array_equal(a["LowerBound"], b["LowerBound"])
            and np.array_equal(a["UpperBound"], b["UpperBound"]))


def _coefficient(coef, columns, label, scalar_ok=True):
    c = real_array(coef, label)
    if c.ndim == 0:
        return c.item() * np.eye(columns)
    if c.ndim == 1:
        if c.size != columns:
            raise ValueError(f"{label} must have {columns} elements")
        return c.reshape(1, -1)
    if c.ndim != 2 or c.shape[1] != columns:
        raise ValueError(f"{label} must have {columns} columns")
    return c


def optimexpr(*terms, Constant=0, Quadratic=None):
    """Build the linear (optionally quadratic) expression sum(A_i x_i) + Constant.

    Pass (item, coefficient) pairs; item is an optimvar or another expression. A scalar
    coefficient scales every element, a length-n vector gives a scalar dot product, a matrix with n
    columns maps the item. All terms must produce the same number of rows m. Constant is a
    scalar or length-m vector. Quadratic is a list of (var1, var2, H) triples adding x1' H x2 and
    needs a scalar-valued expression.

    Example: e = optimexpr(optimvar('x', 2), [1, 2], Constant=3)
    """
    if len(terms) % 2 or (not terms and Quadratic is None):
        raise ValueError("Supply (variable, coefficient) pairs")
    variables, mats, rows = {}, {}, None
    for item, coef in zip(terms[0::2], terms[1::2]):
        if _is(item, "optimvar"):
            _add_variable(variables, item)
            matrix = {item["Name"]: _coefficient(coef, item["Size"], "coefficient")}
            const = None
        elif _is(item, "optimexpr"):
            c = real_array(coef, "coefficient")
            if c.ndim == 0:
                left = c.item() * np.eye(item["Size"])
            elif c.ndim == 1:
                if c.size != item["Size"]:
                    raise ValueError(f"coefficient must have {item['Size']} elements")
                left = c.reshape(1, -1)
            else:
                if c.ndim != 2 or c.shape[1] != item["Size"]:
                    raise ValueError(f"coefficient must have {item['Size']} columns")
                left = c
            for var in item["Variables"].values():
                _add_variable(variables, var)
            matrix = {k: left @ np.asarray(v, float) for k, v in item["Terms"].items()}
            const = left @ np.asarray(item["Constant"], float)
        else:
            raise ValueError("Each term must start with an optimvar or optimexpr")
        height = next(iter(matrix.values())).shape[0]
        if rows is None:
            rows, constant = height, np.zeros(height)
        elif rows != height:
            raise ValueError("All terms must have the same number of rows")
        for key, value in matrix.items():
            mats[key] = mats.get(key, 0) + value
        if const is not None:
            constant = constant + const
    quad = []
    if Quadratic is not None:
        if rows is None:
            rows, constant = 1, np.zeros(1)
        if rows != 1:
            raise ValueError("Quadratic terms need a scalar-valued expression")
        for entry in Quadratic:
            if len(entry) != 3:
                raise ValueError("Quadratic entries are (var1, var2, H)")
            v1, v2, h = entry
            if not (_is(v1, "optimvar") and _is(v2, "optimvar")):
                raise ValueError("Quadratic entries must name optimvar items")
            _add_variable(variables, v1)
            _add_variable(variables, v2)
            h = real_array(h, "H")
            if h.shape != (v1["Size"], v2["Size"]):
                raise ValueError("H must be size(var1)-by-size(var2)")
            quad.append({"Row": v1["Name"], "Column": v2["Name"], "H": h})
    const_in = real_array(Constant, "Constant")
    const_in = np.full(rows, const_in.item()) if const_in.size == 1 else const_in.reshape(-1)
    if const_in.size != rows:
        raise ValueError(f"Constant must be a scalar or have {rows} elements")
    return {"form": "optimexpr", "Size": rows, "Variables": variables, "Terms": mats,
            "Constant": constant + const_in, "Quadratic": quad}


def _difference(lhs, rhs):
    left = _as_expr(lhs) if _is(lhs, "optimexpr") or _is(lhs, "optimvar") else None
    if left is None:
        raise ValueError("The left side must be a variable or an expression")
    if _is(rhs, "optimexpr") or _is(rhs, "optimvar"):
        right = _as_expr(rhs)
        if left["Quadratic"] or right["Quadratic"]:
            raise ValueError("Quadratic expressions cannot be used in constraints")
        if right["Size"] != left["Size"]:
            raise ValueError("Both sides must have the same number of rows")
        return optimexpr(left, 1, right, -1)
    if left["Quadratic"]:
        raise ValueError("Quadratic expressions cannot be used in constraints")
    r = real_array(rhs, "right-hand side").reshape(-1)
    if r.size not in (1, left["Size"]):
        raise ValueError(f"The right side must be a scalar or have {left['Size']} elements")
    return optimexpr(left, 1, Constant=-r if r.size > 1 else -r[0])


def optimconstr(lhs, sense, rhs):
    """Create the constraint lhs sense rhs, with sense '<=', '>=' or '=='.

    lhs is an expression or variable; rhs is a number, vector or another expression. The result
    stores the difference lhs - rhs and the sense, one scalar constraint per row.

    Example: c = optimconstr(optimexpr(optimvar('x', 2), [1, 1]), '<=', 4)
    """
    if sense not in _SENSES:
        raise ValueError("sense must be '<=', '>=' or '=='")
    return {"form": "optimconstr", "Sense": sense, "Expression": _difference(lhs, rhs)}


def optimineq(lhs, rhs, sense="<="):
    """Create an inequality lhs <= rhs (or lhs >= rhs with sense='>=').

    Example: c = optimineq(optimexpr(optimvar('x', 2), [1, 1]), 4)
    """
    if sense not in ("<=", ">="):
        raise ValueError("sense must be '<=' or '>='")
    return optimconstr(lhs, sense, rhs)


def optimeq(lhs, rhs):
    """Create an equality constraint lhs == rhs.

    Example: c = optimeq(optimexpr(optimvar('x', 2), [1, 1]), 1)
    """
    return optimconstr(lhs, "==", rhs)


def optimproblem(Objective=None, ObjectiveSense="minimize", Constraints=None, Variables=None):
    """Collect an objective, its sense, constraints and extra variables into a problem dict.

    Objective is a scalar-valued optimexpr (or none for a feasibility problem); Constraints is one
    constraint or a list; Variables lists additional optimvar items that appear only through
    bounds. The variable order (extra variables, objective, then constraints) fixes the layout
    of the stacked decision vector used by prob2struct.

    Example: p = optimproblem(optimexpr(optimvar('x', 2, LowerBound=0), [1, 2]), 'maximize')
    """
    sense = {"min": "minimize", "minimize": "minimize", "max": "maximize", "maximize": "maximize"}.get(
        str(ObjectiveSense).lower())
    if sense is None:
        raise ValueError("ObjectiveSense must be 'minimize' or 'maximize'")
    variables = {}
    for var in (Variables if isinstance(Variables, (list, tuple)) else [] if Variables is None else [Variables]):
        if not _is(var, "optimvar"):
            raise ValueError("Variables must contain optimvar items")
        _add_variable(variables, var)
    obj = None
    if Objective is not None:
        obj = _as_expr(Objective)
        if obj["Size"] != 1:
            raise ValueError("The objective must be scalar-valued")
        for var in obj["Variables"].values():
            _add_variable(variables, var)
    if Constraints is None:
        cons = []
    else:
        cons = [Constraints] if _is(Constraints, "optimconstr") else list(Constraints)
    for con in cons:
        if not _is(con, "optimconstr"):
            raise ValueError("Constraints must be built with optimconstr, optimineq or optimeq")
        for var in con["Expression"]["Variables"].values():
            _add_variable(variables, var)
    if not variables:
        raise ValueError("The problem contains no variables")
    return {"form": "optimproblem", "Objective": obj, "ObjectiveSense": sense, "Constraints": cons,
            "Variables": list(variables.values())}


def _layout(problem):
    if not _is(problem, "optimproblem"):
        raise ValueError("problem must come from optimproblem")
    index, start = {}, 0
    for var in problem["Variables"]:
        index[var["Name"]] = (start, start + var["Size"])
        start += var["Size"]
    return index, start


def varindex(problem):
    """Return each variable's one-based first and last position in the stacked decision vector.

    The result maps variable name to [first, last].

    Example: idx = varindex(optimproblem(optimexpr(optimvar('x', 2), [1, 1])))
    """
    index, _ = _layout(problem)
    return {name: [lo + 1, hi] for name, (lo, hi) in index.items()}


def _rows(expr, index, total):
    m = expr["Size"]
    matrix = np.zeros((m, total))
    for name, block in expr["Terms"].items():
        lo, hi = index[name]
        matrix[:, lo:hi] += np.asarray(block, float)
    return matrix, np.asarray(expr["Constant"], float)


def prob2struct(problem):
    """Convert a problem dict to stacked matrices for the numeric solvers.

    Returns a dict with solver ('linprog', 'quadprog' or 'intlinprog'), f, Aineq, bineq, Aeq, beq,
    lb, ub, ObjectiveConstant, ObjectiveSense and, when present, H (for 0.5 x'Hx + f'x) and
    intcon (one-based). A maximization is returned as minimization of the negated objective.

    Example: s = prob2struct(optimproblem(optimexpr(optimvar('x', 2, LowerBound=0), [1, 2]), 'maximize'))
    """
    index, total = _layout(problem)
    f, const, hessian = np.zeros(total), 0.0, None
    obj = problem["Objective"]
    sign = -1.0 if problem["ObjectiveSense"] == "maximize" else 1.0
    if obj is not None:
        matrix, constant = _rows(obj, index, total)
        f, const = sign * matrix[0], float(constant[0])
        if obj["Quadratic"]:
            q = np.zeros((total, total))
            for entry in obj["Quadratic"]:
                r0, r1 = index[entry["Row"]]
                c0, c1 = index[entry["Column"]]
                q[r0:r1, c0:c1] += np.asarray(entry["H"], float)
            hessian = sign * (q + q.T)
    ineq, eq, bineq, beq = [], [], [], []
    for con in problem["Constraints"]:
        matrix, constant = _rows(con["Expression"], index, total)
        if con["Sense"] == "<=":
            ineq.append(matrix)
            bineq.append(-constant)
        elif con["Sense"] == ">=":
            ineq.append(-matrix)
            bineq.append(constant)
        else:
            eq.append(matrix)
            beq.append(-constant)
    low = np.concatenate([np.asarray(v["LowerBound"], float) for v in problem["Variables"]])
    high = np.concatenate([np.asarray(v["UpperBound"], float) for v in problem["Variables"]])
    intcon = [i + 1 for v in problem["Variables"] if v["Type"] == "integer"
              for i in range(*index[v["Name"]])]
    if intcon and hessian is not None:
        raise ValueError("Integer variables with a quadratic objective are not supported")
    result = {
        "solver": "intlinprog" if intcon else "quadprog" if hessian is not None else "linprog",
        "f": f, "Aineq": np.vstack(ineq) if ineq else np.zeros((0, total)),
        "bineq": np.concatenate(bineq) if bineq else np.zeros(0),
        "Aeq": np.vstack(eq) if eq else np.zeros((0, total)),
        "beq": np.concatenate(beq) if beq else np.zeros(0),
        "lb": low, "ub": high, "ObjectiveConstant": sign * const + 0.0,"ObjectiveSense": problem["ObjectiveSense"]}
    if hessian is not None:
        result["H"] = hessian
    if intcon:
        result["intcon"] = intcon
    return result


def _evaluate(expr, point):
    if not isinstance(point, dict):
        raise ValueError("point must be a dict mapping variable names to values")
    value = np.array(expr["Constant"], float)
    for name, block in expr["Terms"].items():
        if name not in point:
            raise ValueError(f"point has no value for variable '{name}'")
        x = vector(point[name], f"point['{name}']", size=expr["Variables"][name]["Size"])
        value = value + np.asarray(block, float) @ x
    return value


def infeasibility(constraint, point):
    """Return the violation of each constraint row at a point (zero when satisfied).

    point is a dict of variable values; the violation is max(g, 0) for '<=', max(-g, 0) for '>='
    and |g| for '==', where g = lhs - rhs.

    Example: v = infeasibility(optimineq(optimvar('x', 2), 1), {'x': [0.5, 2]})
    """
    if not _is(constraint, "optimconstr"):
        raise ValueError("constraint must come from optimconstr, optimineq or optimeq")
    g = _evaluate(constraint["Expression"], point)
    sense = constraint["Sense"]
    return np.maximum(g, 0) if sense == "<=" else np.maximum(-g, 0) if sense == ">=" else np.abs(g)


def issatisfied(constraint, point, tol=1e-6):
    """Test each constraint row at a point within an absolute tolerance.

    Example: ok = issatisfied(optimineq(optimvar('x', 2), 1), {'x': [0.5, 2]})
    """
    tolerance = vector(tol, "tol", size=1)[0]
    if tolerance < 0:
        raise ValueError("tol must be nonnegative")
    return infeasibility(constraint, point) <= tolerance


def _feasible(a_ub, b_ub, a_eq, b_eq, low, high):
    from scipy.optimize import linprog

    n = low.size
    result = linprog(np.zeros(n), A_ub=a_ub if len(a_ub) else None, b_ub=b_ub if len(a_ub) else None,
                     A_eq=a_eq if len(a_eq) else None, b_eq=b_eq if len(a_eq) else None,
                     bounds=list(zip(np.where(np.isinf(low), None, low), np.where(np.isinf(high), None, high))),
                     method="highs")
    return result.status != 2


def findiis(problem):
    """Find an irreducible infeasible subset of the linear constraints and bounds.

    Uses a deletion filter on the continuous relaxation: items are dropped one by one when the
    rest is still infeasible. Returns a dict with Constraints (one-based [constraint number, row]
    pairs) and Bounds ([variable name, element, 'lower' or 'upper'] triples); both are empty for a
    feasible problem.

    Example: iis = findiis(optimproblem(optimexpr(optimvar('x'), 1), Constraints=[optimineq(optimvar('x'), 1), optimconstr(optimvar('x'), '>=', 2)]))
    """
    index, total = _layout(problem)
    items = []  # (kind, key, row, bound, sign)
    for ci, con in enumerate(problem["Constraints"]):
        matrix, constant = _rows(con["Expression"], index, total)
        for ri in range(matrix.shape[0]):
            items.append(("con", (ci + 1, ri + 1), con["Sense"], matrix[ri], -constant[ri]))
    low = np.concatenate([np.asarray(v["LowerBound"], float) for v in problem["Variables"]])
    high = np.concatenate([np.asarray(v["UpperBound"], float) for v in problem["Variables"]])
    names = [(v["Name"], i + 1) for v in problem["Variables"] for i in range(v["Size"])]
    for i in range(total):
        if np.isfinite(low[i]):
            items.append(("bound", (names[i][0], names[i][1], "lower"), i, None, None))
        if np.isfinite(high[i]):
            items.append(("bound", (names[i][0], names[i][1], "upper"), i, None, None))

    def feasible(active):
        a_ub, b_ub, a_eq, b_eq = [], [], [], []
        lo, hi = np.full(total, -np.inf), np.full(total, np.inf)
        for k in active:
            kind, key, row, vec, rhs = items[k]
            if kind == "con":
                if row == "<=":
                    a_ub.append(vec)
                    b_ub.append(rhs)
                elif row == ">=":
                    a_ub.append(-vec)
                    b_ub.append(-rhs)
                else:
                    a_eq.append(vec)
                    b_eq.append(rhs)
            elif key[2] == "lower":
                lo[row] = low[row]
            else:
                hi[row] = high[row]
        return _feasible(np.array(a_ub), np.array(b_ub), np.array(a_eq), np.array(b_eq), lo, hi)

    active = list(range(len(items)))
    if feasible(active):
        return {"Constraints": [], "Bounds": []}
    for k in list(active):
        trial = [j for j in active if j != k]
        if not feasible(trial):
            active = trial
    return {"Constraints": [list(items[k][1]) for k in active if items[k][0] == "con"],
            "Bounds": [list(items[k][1]) for k in active if items[k][0] == "bound"]}
