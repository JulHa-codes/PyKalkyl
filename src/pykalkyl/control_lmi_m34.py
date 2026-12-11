"""Linear matrix inequality description and solvers (M34).

An LMI system is a dictionary that is passed explicitly (and returned modified) by every builder function:
    lmi = setlmis(); lmi, X, n, sX = lmivar(lmi, 1, [[2, 1]]); lmi, k = newlmi(lmi); lmi = lmiterm(lmi, [k, 1, 1, X], 1, 1)
Each LMI reads  L(x) < R(x);  terms with a negative first index belong to the right-hand side.
All solvers use a barrier (interior-point) method on the decision vector x.
"""

import numpy as np

from .control_util_m34 import as_float, as_int, as_matrix, as_positive, as_vector


def _check(lmisys):
    if not isinstance(lmisys, dict) or lmisys.get("Type") != "lmi":
        raise TypeError("Supply an LMI system created by setlmis")
    return lmisys


def _copy(lmisys):
    return {"Type": "lmi", "NextID": lmisys["NextID"], "Variables": [dict(v) for v in lmisys["Variables"]],
            "LMIs": [{"Terms": list(l["Terms"])} for l in lmisys["LMIs"]], "Evaluated": lmisys.get("Evaluated"),
            "Finalized": False}


def setlmis(lmi0=None):
    """Start the description of an LMI system, optionally extending an existing one.

    Returns a dictionary with the fields Variables and LMIs. All other builders take this dictionary first and
    return a modified copy; nothing is stored globally.

    Example: lmi = setlmis()
    """
    if lmi0 is None or (np.ndim(lmi0) > 0 and np.size(lmi0) == 0):
        return {"Type": "lmi", "NextID": 1, "Variables": [], "LMIs": [], "Evaluated": None, "Finalized": False}
    return _copy(_check(lmi0))


def _basis_type1(struct):
    blocks = as_matrix(struct, "struct")
    if blocks.shape[1] != 2:
        raise ValueError("For type 1, struct needs rows [block size, block type]")
    sizes, kinds = blocks[:, 0], blocks[:, 1]
    if np.any(sizes < 1) or np.any(sizes != np.round(sizes)) or not np.all(np.isin(kinds, (1, 0, -1))):
        raise ValueError("Block sizes must be positive integers and block types 1, 0 or -1")
    total = int(sizes.sum())
    basis, pos = [], 0
    for s, kind in zip(sizes.astype(int), kinds.astype(int)):
        if kind == 1:
            for i in range(s):
                for j in range(i, s):
                    b = np.zeros((total, total))
                    b[pos + i, pos + j] = b[pos + j, pos + i] = 1.0
                    basis.append(b)
        elif kind == 0:
            b = np.zeros((total, total))
            b[pos:pos + s, pos:pos + s] = np.eye(s)
            basis.append(b)
        pos += s
    return basis, total, total


def _basis_type2(struct):
    dims = as_vector(struct, "struct", size=2)
    if np.any(dims < 1) or np.any(dims != np.round(dims)):
        raise ValueError("For type 2, struct must be [rows columns] of positive integers")
    r, c = int(dims[0]), int(dims[1])
    basis = []
    for i in range(r):
        for j in range(c):
            b = np.zeros((r, c))
            b[i, j] = 1.0
            basis.append(b)
    return basis, r, c


def _basis_type3(struct):
    pattern = as_matrix(struct, "struct")
    if np.any(pattern != np.round(pattern)):
        raise ValueError("For type 3, struct entries must be integers")
    count = int(np.abs(pattern).max())
    if count == 0:
        raise ValueError("struct must contain at least one nonzero entry")
    basis = []
    for k in range(1, count + 1):
        b = np.where(np.abs(pattern) == k, np.sign(pattern), 0.0)
        if not np.any(b):
            raise ValueError("The decision-variable indices in struct must run from 1 to the maximum without gaps")
        basis.append(b)
    return basis, pattern.shape[0], pattern.shape[1]


def lmivar(lmisys, type, struct):
    """Declare a matrix variable of an LMI system.

    type 1: symmetric block-diagonal, struct rows [size, kind] with kind 1 (full symmetric), 0 (scalar multiple of
    the identity) or -1 (zero block). type 2: full rectangular, struct = [rows columns]. type 3: arbitrary pattern,
    struct holds integers k (entry equals x_k), -k (equals -x_k) or 0. Returns (lmisys, X, n, sX): the variable
    identifier X (use -X for the transpose), the total number of decision variables n and the matrix sX of
    decision-variable indices for this variable.

    Example: lmi, X, n, sX = lmivar(setlmis(), 1, [[2, 1]])
    """
    sys = _copy(_check(lmisys))
    kind = as_int(type, 1, "type")
    if kind not in (1, 2, 3):
        raise ValueError("type must be 1, 2 or 3")
    basis, rows, cols = {1: _basis_type1, 2: _basis_type2, 3: _basis_type3}[kind](struct)
    var = {"ID": sys["NextID"], "Type": kind, "Rows": rows, "Cols": cols, "Basis": basis}
    sys["NextID"] += 1
    sys["Variables"].append(var)
    offset = sum(len(v["Basis"]) for v in sys["Variables"][:-1])
    sx = np.zeros((rows, cols))
    for k, b in enumerate(basis, start=1):
        sx += b * (offset + k)
    return sys, var["ID"], offset + len(basis), sx


def newlmi(lmisys):
    """Add an empty LMI to the system.

    Returns (lmisys, k) where k is the 1-based number of the new LMI, to be used in lmiterm identifiers.

    Example: lmi, k = newlmi(setlmis())
    """
    sys = _copy(_check(lmisys))
    sys["LMIs"].append({"Terms": []})
    return sys, len(sys["LMIs"])


def _var_by_id(sys, vid):
    for v in sys["Variables"]:
        if v["ID"] == vid:
            return v
    raise ValueError(f"Unknown matrix variable {vid}")


def lmiterm(lmisys, termID, A, B=1, flag=""):
    """Add a term to block (i, j) of an LMI.

    termID = [k i j X]: LMI number k (negative for the right-hand side), block row i, block column j and the
    variable X (0 for a constant term A, X for A*X*B, -X for A*X'*B). A scalar A or B acts as a multiple of the
    identity. flag 's' adds the transpose of the term (diagonal blocks). Off-diagonal blocks are mirrored
    automatically. Outer factors are not supported.

    Example: lmi = lmiterm(newlmi(setlmis())[0], [1, 1, 1, 0], 1)
    """
    sys = _copy(_check(lmisys))
    tid = np.asarray(termID)
    if tid.size != 4 or tid.dtype.kind not in "iuf" or np.any(tid != np.round(tid)):
        raise ValueError("termID must be four integers [k i j X]")
    k, i, j, x = (int(v) for v in tid.ravel())
    if k == 0 or abs(k) > len(sys["LMIs"]):
        raise ValueError("The LMI number in termID does not exist")
    if i == 0 and j == 0:
        raise ValueError("Outer factors are not supported")
    if i < 1 or j < 1:
        raise ValueError("Block indices must be positive")
    if x != 0:
        _var_by_id(sys, abs(x))
    if flag not in ("", "s"):
        raise ValueError("flag must be '' or 's'")
    if flag == "s" and i != j:
        raise ValueError("The symmetrization flag only applies to diagonal blocks")
    for name, v in (("A", A), ("B", B)):
        arr = np.asarray(v)
        if arr.dtype.kind not in "biuf" or arr.ndim > 2 or not arr.size or not np.all(np.isfinite(arr.astype(float))):
            raise ValueError(f"{name} must be a finite real scalar or matrix")
    a, b = np.atleast_2d(np.asarray(A, dtype=float)), np.atleast_2d(np.asarray(B, dtype=float))
    sys["LMIs"][abs(k) - 1]["Terms"].append({"Side": "L" if k > 0 else "R", "i": i, "j": j, "Var": x, "A": a,
                                              "B": b, "Sym": flag == "s"})
    return sys


def _const(a, b):
    if a.shape == (1, 1):
        return a[0, 0] * b
    if b.shape == (1, 1):
        return a * b[0, 0]
    return a @ b


def _term_shape(sys, t):
    """(rows, cols) of a term with None where a scalar identity factor leaves the size open."""
    a, b = t["A"], t["B"]
    if t["Var"] == 0:
        if a.shape == (1, 1) and b.shape == (1, 1):
            return None, None
        return _const(a, b).shape
    v = _var_by_id(sys, abs(t["Var"]))
    r, c = (v["Rows"], v["Cols"]) if t["Var"] > 0 else (v["Cols"], v["Rows"])
    if a.shape != (1, 1) and a.shape[1] != r:
        raise ValueError("Term sizes are inconsistent")
    if b.shape != (1, 1) and b.shape[0] != c:
        raise ValueError("Term sizes are inconsistent")
    return (r if a.shape == (1, 1) else a.shape[0]), (c if b.shape == (1, 1) else b.shape[1])


def _block_sizes(sys, lmi):
    nb = max([max(t["i"], t["j"]) for t in lmi["Terms"]], default=0)
    size = [None] * nb
    for t in lmi["Terms"]:
        r, c = _term_shape(sys, t)
        for idx, val in ((t["i"] - 1, r), (t["j"] - 1, c)):
            if val is None:
                continue
            if size[idx] is not None and size[idx] != val:
                raise ValueError("The block sizes of an LMI are inconsistent")
            size[idx] = val
    return [1 if s is None else s for s in size]


def _xvec(xdec, count, name="xdec"):
    if count == 0 and np.size(xdec) == 0:
        return np.zeros(0)
    return as_vector(xdec, name, size=count)


def _decvars(sys):
    return sum(len(v["Basis"]) for v in sys["Variables"])


def _affine_side(sys, lmi, side):
    sizes = _block_sizes(sys, lmi)
    total, nd = sum(sizes), _decvars(sys)
    starts = np.r_[0, np.cumsum(sizes)]
    f0, fs = np.zeros((total, total)), np.zeros((nd, total, total))
    offsets, pos = {}, 0
    for v in sys["Variables"]:
        offsets[v["ID"]] = pos
        pos += len(v["Basis"])
    for t in lmi["Terms"]:
        if t["Side"] != side:
            continue
        i, j = t["i"] - 1, t["j"] - 1
        a, b = t["A"], t["B"]
        sl_i, sl_j = slice(starts[i], starts[i + 1]), slice(starts[j], starts[j + 1])

        def put(target, block):
            target[sl_i, sl_j] += block
            if t["Sym"]:
                target[sl_i, sl_j] += block.T
            elif i != j:
                target[sl_j, sl_i] += block.T

        if t["Var"] == 0:
            if a.shape == (1, 1) and b.shape == (1, 1):
                if sizes[i] != sizes[j]:
                    raise ValueError("A scalar constant in an off-diagonal block needs blocks of equal size")
                put(f0, a[0, 0] * b[0, 0] * np.eye(sizes[i]))
            else:
                put(f0, _const(a, b))
            continue
        v = _var_by_id(sys, abs(t["Var"]))
        for k, basis in enumerate(v["Basis"]):
            m = basis if t["Var"] > 0 else basis.T
            left = a if a.shape != (1, 1) else a[0, 0] * np.eye(m.shape[0])
            right = b if b.shape != (1, 1) else b[0, 0] * np.eye(m.shape[1])
            put(fs[offsets[v["ID"]] + k], left @ m @ right)
    return f0, fs


def _affine(sys, k, lam=None, which=None):
    """M(x) = L(x) - R(x) as (F0, F stack); with lam, L - lam*R."""
    lmi = sys["LMIs"][k]
    l0, ls = _affine_side(sys, lmi, "L")
    r0, rs = _affine_side(sys, lmi, "R")
    if l0.shape != r0.shape:
        if not np.any(r0) and not np.any(rs):
            r0, rs = np.zeros_like(l0), np.zeros_like(ls)
        elif not np.any(l0) and not np.any(ls):
            l0, ls = np.zeros_like(r0), np.zeros_like(rs)
        else:
            raise ValueError("The two sides of an LMI have different sizes")
    scale = 1.0 if lam is None else lam
    return l0 - scale * r0, ls - scale * rs


def getlmis(lmisys):
    """Validate an LMI description and return the finished system.

    Checks that every LMI has consistent block sizes and that both sides agree. The returned dictionary can be
    passed to the solvers and evaluation functions.

    Example: lmi = getlmis(lmiterm(newlmi(setlmis())[0], [1, 1, 1, 0], 1))
    """
    sys = _copy(_check(lmisys))
    if not sys["LMIs"]:
        raise ValueError("The system contains no LMI")
    for k, lmi in enumerate(sys["LMIs"]):
        if not lmi["Terms"]:
            raise ValueError(f"LMI {k + 1} has no terms")
        _affine(sys, k)
    sys["Finalized"] = True
    return sys


def lminbr(lmisys):
    """Return the number of LMIs of a system.

    Example: n = lminbr(newlmi(setlmis())[0])
    """
    return len(_check(lmisys)["LMIs"])


def matnbr(lmisys):
    """Return the number of matrix variables of a system.

    Example: n = matnbr(lmivar(setlmis(), 1, [[2, 1]])[0])
    """
    return len(_check(lmisys)["Variables"])


def decnbr(lmisys):
    """Return the total number of scalar decision variables of a system.

    Example: n = decnbr(lmivar(setlmis(), 1, [[2, 1]])[0])
    """
    return _decvars(_check(lmisys))


def decinfo(lmisys, X=None):
    """Describe how the decision variables map to matrix variables.

    With a variable identifier X the result is its matrix of decision-variable indices (negative entries mean a
    negated variable). Without X it is a table with one row [first last] of decision indices per matrix variable.

    Example: table = decinfo(lmivar(setlmis(), 2, [2, 2])[0])
    """
    sys = _check(lmisys)
    offsets, pos = {}, 0
    for v in sys["Variables"]:
        offsets[v["ID"]] = pos
        pos += len(v["Basis"])
    if X is None:
        return np.array([[offsets[v["ID"]] + 1, offsets[v["ID"]] + len(v["Basis"])] for v in sys["Variables"]],
                        dtype=float).reshape(-1, 2)
    v = _var_by_id(sys, as_int(X, 1, "X"))
    out = np.zeros((v["Rows"], v["Cols"]))
    for k, b in enumerate(v["Basis"]):
        out += b * (offsets[v["ID"]] + k + 1)
    return out


def dec2mat(lmisys, xdec, X):
    """Return the value of matrix variable X for a vector of decision variables.

    Example: P = dec2mat(lmivar(setlmis(), 1, [[2, 1]])[0], [1, 0.5, 2], 1)
    """
    sys = _check(lmisys)
    x = _xvec(xdec, _decvars(sys))
    pos = 0
    for v in sys["Variables"]:
        if v["ID"] == as_int(X, 1, "X"):
            return sum(x[pos + k] * b for k, b in enumerate(v["Basis"]))
        pos += len(v["Basis"])
    raise ValueError("Unknown matrix variable")


def mat2dec(lmisys, *matrices):
    """Return the decision vector that reproduces given values of the matrix variables.

    The matrices correspond to the variables in the order of their declaration; variables that are not supplied
    are set to zero. A matrix that does not match its variable's structure raises an error.

    Example: x = mat2dec(lmivar(setlmis(), 1, [[2, 1]])[0], [[1, 0.5], [0.5, 2]])
    """
    sys = _check(lmisys)
    if len(matrices) > len(sys["Variables"]):
        raise ValueError("More matrices than matrix variables were supplied")
    x = np.zeros(_decvars(sys))
    pos = 0
    for idx, v in enumerate(sys["Variables"]):
        nb = len(v["Basis"])
        if idx < len(matrices):
            m = as_matrix(matrices[idx], "matrix")
            if m.shape != (v["Rows"], v["Cols"]):
                raise ValueError("A matrix has the wrong size for its variable")
            stack = np.array([b.ravel() for b in v["Basis"]]).T
            sol = np.linalg.lstsq(stack, m.ravel(), rcond=None)[0]
            if np.linalg.norm(stack @ sol - m.ravel()) > 1e-8 * max(1.0, np.abs(m).max()):
                raise ValueError("A matrix does not match the structure of its variable")
            x[pos:pos + nb] = sol
        pos += nb
    return x


def evallmi(lmisys, xdec):
    """Evaluate all LMIs at a decision vector and return the evaluated system.

    The result is a dictionary with the field Values, a list of dictionaries holding the matrices Left and Right of
    each LMI; showlmi reads them. Matrix variables are fixed to the values given by xdec.

    Example: ev = evallmi(getlmis(lmiterm(newlmi(lmivar(setlmis(), 1, [[1, 1]])[0])[0], [1, 1, 1, 1], 1)), [2.0])
    """
    sys = _check(lmisys)
    x = _xvec(xdec, _decvars(sys))
    values = []
    for k, lmi in enumerate(sys["LMIs"]):
        l0, ls = _affine_side(sys, lmi, "L")
        r0, rs = _affine_side(sys, lmi, "R")
        size = max(l0.shape[0], r0.shape[0])
        left = l0 + np.tensordot(x, ls, axes=1) if l0.shape[0] == size else np.zeros((size, size))
        right = r0 + np.tensordot(x, rs, axes=1) if r0.shape[0] == size else np.zeros((size, size))
        values.append({"Left": left, "Right": right})
    out = _copy(sys)
    out["Evaluated"] = values
    return out


def showlmi(evalsys, n):
    """Return the left and right matrices of LMI n from an evaluated system.

    Example: left, right = showlmi(evallmi(getlmis(lmiterm(newlmi(lmivar(setlmis(), 1, [[1, 1]])[0])[0], [1, 1, 1, 1], 1)), [2.0]), 1)
    """
    sys = _check(evalsys)
    if not sys.get("Evaluated"):
        raise ValueError("Supply an evaluated system created by evallmi")
    k = as_int(n, 1, "n")
    if k > len(sys["Evaluated"]):
        raise ValueError("n exceeds the number of LMIs")
    v = sys["Evaluated"][k - 1]
    return v["Left"].copy(), v["Right"].copy()


def lmiinfo(lmisys):
    """Summarize an LMI system as a dictionary.

    Fields: Variables (list of type and size), LMIs (list of block sizes) and DecisionVariables.

    Example: info = lmiinfo(lmivar(setlmis(), 1, [[2, 1]])[0])
    """
    sys = _check(lmisys)
    return {"Variables": [{"ID": v["ID"], "Type": v["Type"], "Rows": v["Rows"], "Cols": v["Cols"],
                           "DecisionVariables": len(v["Basis"])} for v in sys["Variables"]],
            "LMIs": [{"BlockSizes": _block_sizes(sys, l) if l["Terms"] else []} for l in sys["LMIs"]],
            "DecisionVariables": _decvars(sys)}


def dellmi(lmisys, n):
    """Remove LMI number n from the system.

    Example: lmi = dellmi(newlmi(setlmis())[0], 1)
    """
    sys = _copy(_check(lmisys))
    k = as_int(n, 1, "n")
    if k > len(sys["LMIs"]):
        raise ValueError("n exceeds the number of LMIs")
    del sys["LMIs"][k - 1]
    return sys


def delmvar(lmisys, X):
    """Remove a matrix variable and every term that refers to it.

    Example: lmi = delmvar(lmivar(setlmis(), 1, [[2, 1]])[0], 1)
    """
    sys = _copy(_check(lmisys))
    vid = as_int(X, 1, "X")
    _var_by_id(sys, vid)
    sys["Variables"] = [v for v in sys["Variables"] if v["ID"] != vid]
    for lmi in sys["LMIs"]:
        lmi["Terms"] = [t for t in lmi["Terms"] if abs(t["Var"]) != vid]
    return sys


def setmvar(lmisys, X, value):
    """Fix a matrix variable to a constant matrix and drop it from the decision variables.

    Terms A*X*B become constant terms A*value*B. Returns the modified system.

    Example: lmi = setmvar(lmivar(setlmis(), 1, [[2, 1]])[0], 1, [[1, 0], [0, 1]])
    """
    sys = _copy(_check(lmisys))
    vid = as_int(X, 1, "X")
    v = _var_by_id(sys, vid)
    val = as_matrix(value, "value")
    if val.shape != (v["Rows"], v["Cols"]):
        raise ValueError("value has the wrong size for the variable")
    sys["Variables"] = [w for w in sys["Variables"] if w["ID"] != vid]
    for lmi in sys["LMIs"]:
        new = []
        for t in lmi["Terms"]:
            if abs(t["Var"]) == vid:
                m = val if t["Var"] > 0 else val.T
                a = t["A"] if t["A"].shape != (1, 1) else t["A"][0, 0] * np.eye(m.shape[0])
                b = t["B"] if t["B"].shape != (1, 1) else t["B"][0, 0] * np.eye(m.shape[1])
                t = dict(t, Var=0, A=a @ m @ b, B=np.ones((1, 1)))
            new.append(t)
        lmi["Terms"] = new
    return sys


# ---------------------------------------------------------------- barrier solver

def _is_pd(s):
    try:
        np.linalg.cholesky(s)
        return True
    except np.linalg.LinAlgError:
        return False


def _eval_blocks(blocks, y):
    return [s0 + np.tensordot(y, g, axes=1) for s0, g in blocks]


def _objective(c, tau, blocks, y):
    total = tau * float(c @ y)
    for s in _eval_blocks(blocks, y):
        try:
            chol = np.linalg.cholesky(s)
        except np.linalg.LinAlgError:
            return np.inf
        total -= 2 * np.log(np.diag(chol)).sum()
    return total


def _center(c, tau, blocks, y, steps=60, stop=None):
    n = y.size
    for _ in range(steps):
        grad = tau * c.copy()
        hess = np.zeros((n, n))
        for s, (_, g) in zip(_eval_blocks(blocks, y), blocks):
            sinv = np.linalg.inv(s)
            sg = np.einsum("ab,ibc->iac", sinv, g)
            grad -= np.einsum("iaa->i", sg)
            hess += np.einsum("iab,jba->ij", sg, sg)
        hess += 1e-12 * np.eye(n) * max(1.0, np.trace(hess) / n)
        try:
            dy = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            dy = -np.linalg.lstsq(hess, grad, rcond=None)[0]
        decrement = -float(grad @ dy)
        if decrement < 1e-10:
            break
        f0, step = _objective(c, tau, blocks, y), 1.0
        while step > 1e-12:
            if _objective(c, tau, blocks, y + step * dy) <= f0 - 0.25 * step * decrement:
                break
            step *= 0.5
        else:
            break
        y = y + step * dy
        if stop is not None and stop(y):
            break
    return y


def _cap_block(n, bound):
    g = np.zeros((n, n + 1, n + 1))
    for i in range(n):
        g[i, i, n] = g[i, n, i] = 1.0
    s0 = bound * np.eye(n + 1)
    return s0, g


def _minimize(c, blocks, y0, tol, stop=None, max_outer=80):
    y = y0.copy()
    m_total = sum(b[0].shape[0] for b in blocks)
    tau = 1.0 / max(1.0, np.abs(c @ y0))
    for _ in range(max_outer):
        y = _center(c, tau, blocks, y, stop=stop)
        if stop is not None and stop(y):
            return y
        if m_total / tau <= tol * max(1.0, abs(float(c @ y))):
            break
        tau *= 4.0
    return y


def _prepare(sys, lam=None, mode="all"):
    for k, lmi in enumerate(sys["LMIs"]):
        if not lmi["Terms"]:
            raise ValueError(f"LMI {k + 1} has no terms")
    return [_affine(sys, k) for k in range(len(sys["LMIs"]))]


def _feasible(sys_affine, nd, bound, target=0.0):
    """Minimize t with M_k(x) < t I; returns (t, x, best strictly feasible found)."""
    blocks = []
    for f0, fs in sys_affine:
        m = f0.shape[0]
        g = np.zeros((nd + 1, m, m))
        g[:nd] = -fs
        g[nd] = np.eye(m)
        blocks.append((-f0, g))
    cap0, capg = _cap_block(nd, bound)
    capg = np.concatenate((capg, np.zeros((1, nd + 1, nd + 1))))
    blocks.append((cap0, capg))
    t0 = max(np.linalg.eigvalsh(f0)[-1] for f0, _ in sys_affine) + 1.0
    y0 = np.zeros(nd + 1)
    y0[nd] = max(t0, 1.0)
    c = np.zeros(nd + 1)
    c[nd] = 1.0
    y = _minimize(c, blocks, y0, 1e-7, stop=lambda yy: yy[nd] < target - 1e-6)
    return float(y[nd]), y[:nd]


def feasp(lmisys, options=None, target=0.0):
    """Test the feasibility of a system of LMIs by minimizing t in L(x) < R(x) + t*I.

    Returns (tmin, xfeas). The search stops as soon as t falls below target (default 0); a negative tmin proves
    strict feasibility and xfeas is then a feasible point. options may hold M, a bound on the norm of x
    (default 1e4).

    Example: lmi, X, n, sX = lmivar(setlmis(), 1, [[1, 1]]); lmi, k = newlmi(lmi); lmi = lmiterm(lmi, [k, 1, 1, X], 1, 1); lmi = lmiterm(lmi, [-k, 1, 1, 0], 1); tmin, x = feasp(getlmis(lmi))
    """
    sys = getlmis(lmisys)
    bound = 1e4
    if options is not None:
        if not isinstance(options, dict) or set(options) - {"M"}:
            raise ValueError("options may only contain the field M")
        bound = as_positive(options.get("M", bound), "options.M")
    nd = _decvars(sys)
    if nd == 0:
        raise ValueError("The system has no decision variables")
    t, x = _feasible(_prepare(sys), nd, bound, as_float(target, "target"))
    return t, x.reshape(-1, 1)


def mincx(lmisys, c, options=None, xinit=None, target=None):
    """Minimize c'x over the decision vector x subject to all LMIs of the system.

    Returns (copt, xopt). A strictly feasible start is found automatically unless xinit is supplied. options may hold
    RelTol (default 1e-5) and M (bound on the norm of x, default 1e6); a problem whose optimum reaches the bound
    is reported as unbounded. An infeasible system raises an error.

    Example: lmi, X, n, sX = lmivar(setlmis(), 1, [[1, 1]]); lmi, k = newlmi(lmi); lmi = lmiterm(lmi, [k, 1, 1, 0], 1); lmi = lmiterm(lmi, [-k, 1, 1, X], 1, 1); copt, x = mincx(getlmis(lmi), [1.0])
    """
    sys = getlmis(lmisys)
    nd = _decvars(sys)
    cv = as_vector(c, "c", size=nd)
    reltol, bound = 1e-5, 1e6
    if options is not None:
        if not isinstance(options, dict) or set(options) - {"RelTol", "M"}:
            raise ValueError("options may only contain the fields RelTol and M")
        reltol, bound = as_positive(options.get("RelTol", reltol), "RelTol"), as_positive(options.get("M", bound), "M")
    aff = _prepare(sys)
    if xinit is None:
        t, x0 = _feasible(aff, nd, min(bound, 1e4), 0.0)
        if t >= 0:
            raise ValueError("The LMI system is infeasible")
    else:
        x0 = as_vector(xinit, "xinit", size=nd)
        if any(np.linalg.eigvalsh(f0 + np.tensordot(x0, fs, axes=1))[-1] >= 0 for f0, fs in aff):
            raise ValueError("xinit is not strictly feasible")
    blocks = [(-f0, -fs) for f0, fs in aff]
    blocks.append(_cap_block(nd, bound))
    x = _minimize(cv, blocks, x0, reltol)
    if np.linalg.norm(x) > 0.5 * bound:
        raise ValueError("The problem appears to be unbounded")
    return float(cv @ x), x.reshape(-1, 1)


def gevp(lmisys, nlfc, options=None, linit=None, xinit=None, target=None):
    """Minimize the generalized eigenvalue lambda in A_k(x) < lambda*B(x) over the decision vector x.

    The last nlfc LMIs of the system carry the constraints: their left side is A_k(x) and their right side B(x).
    The LMI just before them must state 0 < B(x), and all earlier LMIs are ordinary constraints. The search
    bisects on lambda between linit (default found automatically) and the optimum with relative tolerance
    options['RelTol'] (default 1e-4). Returns (lopt, xopt).

    Example: lmi, X, n, sX = lmivar(setlmis(), 1, [[1, 1]]); lmi, a = newlmi(lmi); lmi = lmiterm(lmi, [a, 1, 1, X], 1, 1); lmi = lmiterm(lmi, [-a, 1, 1, 0], 2); lmi, b = newlmi(lmi); lmi = lmiterm(lmi, [-b, 1, 1, X], 1, 1); lmi, c = newlmi(lmi); lmi = lmiterm(lmi, [c, 1, 1, 0], 1); lmi = lmiterm(lmi, [-c, 1, 1, X], 1, 1); lopt, x = gevp(getlmis(lmi), 1)
    """
    sys = getlmis(lmisys)
    count = as_int(nlfc, 1, "nlfc")
    total = len(sys["LMIs"])
    if count + 1 > total:
        raise ValueError("The system needs the positivity LMI for B(x) before the nlfc generalized LMIs")
    nd = _decvars(sys)
    reltol, bound = 1e-4, 1e4
    if options is not None:
        if not isinstance(options, dict) or set(options) - {"RelTol", "M"}:
            raise ValueError("options may only contain the fields RelTol and M")
        reltol, bound = as_positive(options.get("RelTol", reltol), "RelTol"), as_positive(options.get("M", bound), "M")
    first = total - count

    def attempt(lam):
        aff = [_affine(sys, k, lam if k >= first else None) for k in range(total)]
        t, x = _feasible(aff, nd, bound, 0.0)
        return t < 0, x

    hi = 1.0 if linit is None else as_float(linit, "linit")
    ok, x_hi = attempt(hi)
    lo, delta = hi, max(0.5, 0.5 * abs(hi))
    if ok:
        for _ in range(60):
            lo = hi - delta
            ok_lo, x_lo = attempt(lo)
            if not ok_lo:
                break
            hi, x_hi, delta = lo, x_lo, delta * 2
        else:
            raise ValueError("The generalized eigenvalue is unbounded below")
    else:
        for _ in range(60):
            lo = hi
            hi = lo + delta
            ok, x_hi = attempt(hi)
            if ok:
                break
            delta *= 2
        else:
            raise ValueError("No feasible generalized eigenvalue was found")
    for _ in range(80):
        if hi - lo <= reltol * max(1.0, abs(hi)):
            break
        mid = 0.5 * (lo + hi)
        ok, x_mid = attempt(mid)
        if ok:
            hi, x_hi = mid, x_mid
        else:
            lo = mid
    return float(hi), x_hi.reshape(-1, 1)


LMI_COMMANDS = (setlmis, lmivar, newlmi, lmiterm, getlmis, lminbr, matnbr, decnbr, decinfo, dec2mat, mat2dec, evallmi,
                showlmi, lmiinfo, dellmi, delmvar, setmvar, feasp, mincx, gevp)
