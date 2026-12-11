"""Additional symbolic operations on expressions given as strings (or symbolic objects): polynomial algebra,
equation manipulation, recurrences and vector-field potentials (M34).

Results are returned as strings (or lists/tuples of strings, integer arrays) so they can be passed around freely.
SymPy is imported lazily through the shared helpers of the symbolic module.
"""

import numpy as np

from .symbolic_m33 import _default_variable, _expr, _is_variable, _sp


def _s(value):
    sp = _sp()
    if isinstance(value, sp.MatrixBase):
        return [[str(value[i, j]) for j in range(value.shape[1])] for i in range(value.shape[0])]
    if isinstance(value, (list, tuple)):
        return [_s(v) for v in value]
    return str(value)


def _var(value, expr):
    return _default_variable(expr) if value is None else _expr(value)


def _list(value, label):
    if isinstance(value, (str,)) or not isinstance(value, (list, tuple, np.ndarray)):
        value = [value]
    items = [_expr(v) for v in value]
    if not items:
        raise ValueError(f"{label} must not be empty")
    return items


def _as_expr(eq):
    sp = _sp()
    e = _expr(eq)
    return e.lhs - e.rhs if isinstance(e, sp.Equality) else e


def compose(f, g, x=None, z=None):
    """Composition f(g(z)): the variable x of f is replaced by the expression g, which depends on z.

    Without x the default variable of f is used. The result is returned as a string in terms of z (default: the
    default variable of g).

    Example: compose("x^2 + 1", "sin(t)", "x", "t")
    """
    fe, ge = _expr(f), _expr(g)
    x = _var(x, fe)
    result = fe.subs(x, ge)
    if z is not None:
        result = result.subs(_default_variable(ge), _expr(z)) if z != str(_default_variable(ge)) else result
    return str(result)


def finverse(f, x=None):
    """Inverse function of an expression in x, as a string in the same variable.

    The equation u = f(x) must have exactly one solution in x; otherwise an error is raised.

    Example: finverse("2*x + 3", "x")
    """
    sp = _sp()
    fe = _expr(f)
    x = _var(x, fe)
    u = sp.Dummy("u")
    sols = sp.solve(sp.Eq(u, fe), x)
    if len(sols) != 1:
        raise ValueError("The function has no unique inverse")
    return str(sp.simplify(sols[0].subs(u, x)))


def horner(p, x=None):
    """Horner (nested) form of a polynomial.

    Example: horner("x^3 + 2*x^2 + 3*x + 4", "x")
    """
    sp = _sp()
    pe = _expr(p)
    x = _var(x, pe)
    return str(sp.horner(sp.expand(pe), x))


def resultant(p, q, x=None):
    """Resultant of two polynomials with respect to x; it vanishes exactly when they share a root.

    Example: resultant("x^2 - 1", "x - 1", "x")
    """
    sp = _sp()
    pe, qe = _expr(p), _expr(q)
    x = _var(x, pe + qe)
    return str(sp.resultant(pe, qe, x))


def minpoly(alpha, x="x"):
    """Minimal polynomial over the rationals of an algebraic number, written in the variable x.

    Example: minpoly("sqrt(2) + sqrt(3)", "x")
    """
    sp = _sp()
    var = _expr(x)
    if not _is_variable(var):
        raise ValueError("x must be a variable name")
    try:
        return str(sp.minimal_polynomial(_expr(alpha), var))
    except (NotImplementedError, sp.polys.polyerrors.NotAlgebraic):
        raise ValueError("alpha must be an algebraic number") from None


def polynomialReduce(p, divisors, variables=None):
    """Divide a polynomial by a list of polynomials (multivariate division); returns (quotients, remainder).

    The result satisfies p = sum(quotient_i * divisor_i) + remainder. variables fixes the monomial order
    (lexicographic in the given order); by default all symbols sorted alphabetically.

    Example: polynomialReduce("x^2*y + x*y^2 + y^2", ["x*y - 1", "y^2 - 1"], ["x", "y"])
    """
    sp = _sp()
    pe = _expr(p)
    ds = _list(divisors, "divisors")
    gens = _list(variables, "variables") if variables is not None else sorted(
        set(pe.free_symbols).union(*[d.free_symbols for d in ds]), key=lambda s: s.name)
    quotients, rest = sp.reduced(pe, ds, *gens, order="lex")
    return [str(q) for q in quotients], str(rest)


def gbasis(polys, variables, *, Order="lex"):
    """Groebner basis of a polynomial ideal (reduced), as a list of strings.

    Order is 'lex', 'grlex' or 'grevlex'; variables lists the variables in decreasing priority.

    Example: gbasis(["x^2 + y", "x*y - 1"], ["x", "y"])
    """
    sp = _sp()
    order = str(Order).lower()
    if order not in ("lex", "grlex", "grevlex"):
        raise ValueError("Order must be 'lex', 'grlex' or 'grevlex'")
    gens = _list(variables, "variables")
    basis = sp.groebner([_as_expr(e) for e in _list(polys, "polys")], *gens, order=order)
    return [str(g) for g in basis.exprs]


def equationsToMatrix(eqs, variables):
    """Coefficient matrix A and right-hand side b of linear equations with A*x = b; both as nested lists of strings.

    Example: equationsToMatrix(["x + 2*y = 5", "3*x - y = 1"], ["x", "y"])
    """
    sp = _sp()
    exprs = [_as_expr(e) for e in _list(eqs, "eqs")]
    gens = _list(variables, "variables")
    try:
        a, b = sp.linear_eq_to_matrix(exprs, gens)
    except sp.polys.polyerrors.PolynomialError:
        raise ValueError("The equations are not linear in the variables") from None
    return _s(a), _s(b)


def isolate(eq, x):
    """Rewrite an equation as 'x = expression' for the variable x; the equation must have a single solution for x.

    Example: isolate("a*x + b = c", "x")
    """
    sp = _sp()
    var = _expr(x)
    sols = sp.solve(_as_expr(eq), var)
    if len(sols) != 1:
        raise ValueError("The equation does not have exactly one solution for the variable")
    return f"{var} = {sols[0]}"


def poles(f, x=None):
    """Poles of a rational expression in x: returns (locations, orders) with matching positions.

    Common factors of numerator and denominator are cancelled first. Only poles that can be written in closed
    form are found.

    Example: poles("1/((x - 1)^2*(x + 2))", "x")
    """
    sp = _sp()
    fe = _expr(f)
    x = _var(x, fe)
    num, den = sp.fraction(sp.cancel(sp.together(fe)))
    if den.free_symbols - {x} and not den.has(x):
        return [], np.array([], dtype=int)
    found = sp.roots(sp.Poly(den, x))
    items = sorted(found.items(), key=lambda kv: (str(sp.re(kv[0]) if kv[0].is_number else kv[0]), str(kv[0])))
    items = sorted(items, key=lambda kv: (0, float(sp.re(kv[0]))) if kv[0].is_real else (1, 0.0))
    return [str(k) for k, _ in items], np.array([int(m) for _, m in items], dtype=int)


def solveRecurrence(eq, y="y", n="n", conds=None):
    """Closed form of a linear recurrence with constant or polynomial coefficients, as a string in n.

    eq is an equation such as 'y(n+2) = y(n+1) + y(n)' for the sequence named y; conds is a dict of initial
    values like {'y(0)': 0, 'y(1)': 1}. Without conditions, free constants C0, C1, ... remain.

    Example: solveRecurrence("y(n+2) = y(n+1) + y(n)", "y", "n", {"y(0)": 0, "y(1)": 1})
    """
    sp = _sp()
    from sympy.parsing.sympy_parser import convert_xor, parse_expr, standard_transformations

    fn = sp.Function(str(y))
    nv = _expr(n)
    if not isinstance(nv, sp.Symbol):
        raise ValueError("n must be a variable name")
    local = {str(y): fn, str(nv): nv}

    def read(text):
        if not isinstance(text, str):
            return _expr(text)
        return parse_expr(text, local_dict=local, transformations=standard_transformations + (convert_xor,))

    try:
        if isinstance(eq, str):
            left, found, right = eq.partition("=")
            expr = read(left) - read(right) if found else read(left)
        else:
            expr = _as_expr(eq)
        init = None
        if conds is not None:
            if not isinstance(conds, dict):
                raise ValueError("conds must be a dict such as {'y(0)': 0}")
            init = {read(k): read(v) for k, v in conds.items()}
        sol = sp.rsolve(expr, fn(nv), init)
    except NotImplementedError:
        raise ValueError("The recurrence is not supported") from None
    if sol is None:
        raise ValueError("The recurrence could not be solved")
    return str(sp.simplify(sol))


def potential(field, variables):
    """Scalar potential phi with grad(phi) = field for a conservative vector field (constant of integration 0).

    The field must have as many components as variables; an error is raised when it is not curl-free.

    Example: potential(["2*x*y", "x^2 + 3*y^2"], ["x", "y"])
    """
    sp = _sp()
    comps, gens = _list(field, "field"), _list(variables, "variables")
    if len(comps) != len(gens):
        raise ValueError("field and variables must have the same length")
    for i in range(len(gens)):
        for j in range(i + 1, len(gens)):
            if sp.simplify(sp.diff(comps[i], gens[j]) - sp.diff(comps[j], gens[i])) != 0:
                raise ValueError("The field is not conservative")
    phi = sp.Integer(0)
    for comp, var in zip(comps, gens):
        phi += sp.integrate(sp.expand(comp - sp.diff(phi, var)), var)
    return str(sp.simplify(phi))


def vectorPotential(field, variables):
    """Vector potential A with curl(A) = field for a divergence-free field in three variables; returns a list of three strings.

    The construction uses A = (int_0^z By dz, -int_0^z Bx dz + int_0^x Bz(x, y, 0) dx, 0); an error is raised when the field has divergence.

    Example: vectorPotential(["0", "0", "1"], ["x", "y", "z"])
    """
    sp = _sp()
    b, gens = _list(field, "field"), _list(variables, "variables")
    if len(b) != 3 or len(gens) != 3:
        raise ValueError("field and variables need three entries each")
    x, y, z = gens
    if sp.simplify(sum(sp.diff(c, v) for c, v in zip(b, gens))) != 0:
        raise ValueError("The field is not divergence-free")
    t = sp.Dummy("t")
    ax = sp.integrate(b[1].subs(z, t), (t, 0, z))
    ay = -sp.integrate(b[0].subs(z, t), (t, 0, z)) + sp.integrate(b[2].subs(z, 0).subs(x, t), (t, 0, x))
    a = [sp.simplify(ax), sp.simplify(ay), sp.Integer(0)]
    curl = [sp.diff(a[2], y) - sp.diff(a[1], z), sp.diff(a[0], z) - sp.diff(a[2], x),
            sp.diff(a[1], x) - sp.diff(a[0], y)]
    if any(sp.simplify(c - bi) != 0 for c, bi in zip(curl, b)):
        raise ValueError("No vector potential could be constructed for this field")
    return [str(c) for c in a]


def bernstein(f, n, t=None):
    """Bernstein polynomial of degree n approximating f on [0, 1]: sum f(k/n) C(n,k) t^k (1-t)^(n-k), expanded, as a string.

    f is an expression in its default variable; the result uses the variable t (default: that same variable).

    Example: bernstein("x^2", 2, "t")
    """
    sp = _sp()
    if int(n) != n or n < 1:
        raise ValueError("n must be a positive integer")
    fe = _expr(f)
    x = _default_variable(fe)
    tv = x if t is None else _expr(t)
    total = sum(fe.subs(x, sp.Rational(k, int(n))) * sp.binomial(int(n), k) * tv ** k * (1 - tv) ** (int(n) - k)
                for k in range(int(n) + 1))
    return str(sp.expand(total))


def hermiteForm(A):
    """Row-style Hermite normal form of an integer matrix; returns (H, U) with U*A = H and U unimodular.

    H is upper triangular in echelon form with positive pivots and entries above each pivot reduced
    modulo it.

    Example: hermiteForm([[2, 3, 6], [5, 8, 1]])
    """
    a = np.asarray(A)
    if a.ndim != 2 or a.dtype.kind not in "biuf" or np.any(a != np.round(a)) or not np.all(np.isfinite(a)):
        raise ValueError("A must be a matrix of integers")
    m, n = a.shape
    h = [[int(v) for v in row] for row in a]
    u = [[int(i == j) for j in range(m)] for i in range(m)]
    row = 0
    pivots = []
    for col in range(n):
        if row >= m:
            break
        for r in range(row + 1, m):
            while h[r][col] != 0:
                q = h[row][col] // h[r][col]
                h[row] = [x - q * y for x, y in zip(h[row], h[r])]
                u[row] = [x - q * y for x, y in zip(u[row], u[r])]
                h[row], h[r] = h[r], h[row]
                u[row], u[r] = u[r], u[row]
        if h[row][col] == 0:
            continue
        if h[row][col] < 0:
            h[row] = [-x for x in h[row]]
            u[row] = [-x for x in u[row]]
        pivots.append((row, col))
        row += 1
    for r, col in pivots:
        for above in range(r):
            q = h[above][col] // h[r][col]
            if q:
                h[above] = [x - q * y for x, y in zip(h[above], h[r])]
                u[above] = [x - q * y for x, y in zip(u[above], u[r])]
    return np.array(h, dtype=np.int64).reshape(m, n), np.array(u, dtype=np.int64)


def numeric_bio_sym_m34_functions():
    return (compose, finverse, horner, resultant, minpoly, polynomialReduce, gbasis, equationsToMatrix, isolate,
            poles, solveRecurrence, potential, vectorPotential, bernstein, hermiteForm)
