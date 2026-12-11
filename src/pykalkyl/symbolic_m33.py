"""Symbolic Math commands backed by SymPy (BSD-3-Clause, with its mpmath dependency).

SymPy is imported on first use, so sessions that never touch symbolic values do not
pay for it.  Names that already exist as numerical commands (``diff``, ``det``,
``inv``, ``sin`` ...) keep their numerical behaviour and switch to SymPy only when
an argument is symbolic; see ``OVERLOADS``.
"""

import math
import sys
from functools import lru_cache

import numpy as np

_DIGITS = [32]


@lru_cache(maxsize=1)
def _sp():
    import sympy

    return sympy


def _is_symbolic(value):
    if isinstance(value, (list, tuple)):
        return any(_is_symbolic(item) for item in value)
    if isinstance(value, dict):
        return any(_is_symbolic(item) for item in value.values())
    sympy = sys.modules.get("sympy")
    return sympy is not None and isinstance(value, (sympy.Basic, sympy.MatrixBase))


def _parse(text):
    from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                            parse_expr, standard_transformations)

    text = text.strip()
    for operator in ("==", "<=", ">=", "="):
        left, found, right = text.partition(operator)
        if found and left.strip() and right.strip() and "=" not in right:
            if operator == "=" and text[len(left) - 1:len(left)] in "<>!":
                continue
            return _sp().Eq(_parse(left), _parse(right))
    return parse_expr(text, transformations=standard_transformations
                      + (implicit_multiplication_application, convert_xor))


def _expr(value):
    sp = _sp()
    if isinstance(value, str):
        return _parse(value)
    if isinstance(value, (bool, np.bool_)):
        return sp.true if value else sp.false
    if isinstance(value, (int, np.integer)):
        return sp.Integer(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return sp.nsimplify(number, rational=True) if math.isfinite(number) else sp.sympify(number)
    if isinstance(value, (complex, np.complexfloating)):
        return _expr(value.real) + sp.I * _expr(value.imag)
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value, dtype=object) if not isinstance(value, np.ndarray) else value
        if array.ndim == 0:
            return _expr(array[()])
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2:
            raise ValueError("Symbolic arrays must be at most two-dimensional")
        return sp.Matrix(array.shape[0], array.shape[1], [_expr(item) for item in array.flat])
    return sp.sympify(value)


def _column(value):
    """A list of symbolic entries from a vector, list or single value."""
    sp = _sp()
    value = _expr(value)
    if isinstance(value, sp.MatrixBase):
        if 1 not in value.shape:
            raise ValueError("Expected a vector")
        return list(value)
    return [value]


def _symbols(expr):
    return sorted(_expr(expr).free_symbols, key=lambda s: s.name)


def _default_variable(expr, fallback="x"):
    """Rule: the free symbol closest to x in the alphabet, preferring x itself."""
    free = _symbols(expr)
    free = [s for s in free if len(s.name) >= 1]
    if not free:
        return _sp().Symbol(fallback)
    return min(free, key=lambda s: (abs(ord(s.name[0].lower()) - ord("x")),
                                    -ord(s.name[0]), s.name))


def _variable(value):
    value = _expr(value)
    if not value.is_Symbol and not isinstance(value, _sp().Function) and not value.is_Atom:
        if not getattr(value, "is_Function", False):
            raise ValueError("Expected a symbolic variable")
    return value


def _is_variable(value):
    value = value if _is_symbolic(value) else (_expr(value) if isinstance(value, str) else value)
    return _is_symbolic(value) and (value.is_Symbol or isinstance(value, _sp().Function)
                                    or getattr(value, "is_Function", False))


def _infinity(value):
    sp = _sp()
    if isinstance(value, (float, np.floating)) and math.isinf(value):
        return sp.oo if value > 0 else -sp.oo
    return _expr(value)


def _map(f, fn):
    f = _expr(f)
    if isinstance(f, _sp().MatrixBase):
        return f.applyfunc(fn)
    return fn(f)


def sym(arg, *assumptions):
    """Create a symbolic variable, number or matrix. Names accept 'real', 'positive',
    'integer' or 'rational' assumptions; numbers become exact rationals.

    Example: x = sym('x', 'positive')
    """
    sp = _sp()
    flags = {}
    for name in assumptions:
        if not isinstance(name, str):
            raise TypeError("Assumptions are strings such as 'real' or 'positive'")
        label = name.lower()
        if label == "clear":
            continue
        if label not in {"real", "positive", "integer", "rational", "negative", "nonzero",
                         "complex", "finite", "even", "odd", "prime"}:
            raise ValueError(f"Unknown assumption {name!r}")
        flags[label] = True
    constants = {"pi": sp.pi, "Inf": sp.oo, "inf": sp.oo, "NaN": sp.nan}
    if isinstance(arg, str) and arg in constants and not flags:
        return constants[arg]
    if isinstance(arg, str) and arg.isidentifier():
        return sp.Symbol(arg, **flags)
    return _expr(arg)


def symfun(name, *variables):
    """Create an undefined symbolic function of the given variables, for use with dsolve.

    Example: t = sym('t'); y = symfun('y', t); y
    """
    sp = _sp()
    return sp.Function(name)(*(_variable(v) for v in variables))


def symvar(expr, n=None):
    """List the free symbols of an expression, ordered by closeness to x.

    Example: symvar(sym('a*x + y'))
    """
    free = _symbols(expr)
    ordered = sorted(free, key=lambda s: (abs(ord(s.name[0].lower()) - ord("x")), -ord(s.name[0]), s.name))
    return ordered if n is None else ordered[:n]


def digits(d=None):
    """Return or set the number of significant digits used by vpa.

    Example: digits()
    """
    if d is not None:
        if not isinstance(d, (int, np.integer)) or isinstance(d, bool) or d < 1:
            raise ValueError("Digits must be a positive integer")
        _DIGITS[0] = int(d)
    return _DIGITS[0]


def _eq(a, b):
    """Create a symbolic equation a = b; Python's == only compares structure.

    Example: x = sym('x'); eq(x**2, 4)
    """
    return _sp().Eq(_expr(a), _expr(b))


def _isequal(a, b):
    """Test whether two symbolic expressions are mathematically equal.

    Example: x = sym('x'); isequal((x + 1)**2, x**2 + 2*x + 1)
    """
    sp = _sp()
    a, b = _expr(a), _expr(b)
    if a == b:
        return True
    try:
        return bool(sp.simplify(a - b) == 0)
    except (TypeError, AttributeError):
        return False


def subs(f, old=None, new=None):
    """Substitute values or expressions into a symbolic expression. Accepts old/new
    pairs, lists of each, or a dict.

    Example: x = sym('x'); subs(x**2 + 1, x, 3)
    """
    f = _expr(f)
    if isinstance(old, dict):
        pairs = [(_expr(k), _expr(v)) for k, v in old.items()]
    elif isinstance(old, (list, tuple)) or (_is_symbolic(old) and isinstance(old, _sp().MatrixBase)):
        olds = _column(old)
        news = _column(new) if isinstance(new, (list, tuple, np.ndarray)) or _is_symbolic(new) else [_expr(new)] * len(olds)
        if len(news) != len(olds):
            raise ValueError("Supply one replacement per symbol")
        pairs = list(zip(olds, news))
    elif old is None:
        raise ValueError("Specify what to substitute")
    else:
        pairs = [(_expr(old), _expr(new))]
    return f.subs(pairs)


def _diff_args(f, args):
    sp = _sp()
    args = list(args)
    variable, order = None, 1
    if args and not (isinstance(args[0], (int, np.integer)) and not isinstance(args[0], bool)):
        variable = _expr(args.pop(0))
    if args:
        order = args.pop(0)
        if not isinstance(order, (int, np.integer)) or order < 0:
            raise ValueError("The derivative order must be a non-negative integer")
    if args:
        raise ValueError("Expected diff(f, x, n)")
    if variable is None:
        variable = _default_variable(f)
    return variable, int(order)


def _diff(f, *args):
    f = _expr(f)
    if isinstance(f, _sp().MatrixBase):
        variable, order = _diff_args(f, args)
        return f.diff(variable, order) if order else f
    variable, order = _diff_args(f, args)
    return _sp().diff(f, variable, order) if order else f


def symint(f, *args):
    """Integrate symbolically: symint(f), symint(f, x) or symint(f, x, a, b). Use inf for
    infinite limits. The command is named symint to keep Python's int intact.

    Example: x = sym('x'); symint(x**2, x, 0, 1)
    """
    sp = _sp()
    f = _expr(f)
    args = list(args)
    variable = None
    if args and (_is_symbolic(args[0]) or isinstance(args[0], str)) and _is_variable(args[0]):
        variable = _expr(args.pop(0))
    if variable is None:
        variable = _default_variable(f)
    if len(args) == 0:
        return _map(f, lambda e: sp.integrate(e, variable))
    if len(args) != 2:
        raise ValueError("Expected symint(f, x, a, b)")
    a, b = _infinity(args[0]), _infinity(args[1])
    return _map(f, lambda e: sp.integrate(e, (variable, a, b)))


def limit(f, *args, direction=None):
    """Compute a limit: limit(f, x, a) or limit(f, a), optionally with direction 'left'
    or 'right'.

    Example: x = sym('x'); limit(sin(x)/x, x, 0)
    """
    sp = _sp()
    f = _expr(f)
    args = list(args)
    if args and isinstance(args[-1], str) and args[-1].lower() in ("left", "right"):
        direction = args.pop()
    if len(args) == 1:
        variable, point = _default_variable(f), args[0]
    elif len(args) == 2:
        variable, point = _expr(args[0]), args[1]
    else:
        raise ValueError("Expected limit(f, x, a)")
    sign = {None: "+-", "left": "-", "right": "+"}[direction.lower() if isinstance(direction, str) else direction]
    return _map(f, lambda e: sp.limit(e, variable, _infinity(point), sign))


def taylor(f, x=None, a=0, *, Order=6):
    """Taylor polynomial of f around a, with Order terms (default 6).

    Example: x = sym('x'); taylor(exp(x), x)
    """
    sp = _sp()
    f = _expr(f)
    x = _default_variable(f) if x is None else _expr(x)
    if not isinstance(Order, (int, np.integer)) or Order < 1:
        raise ValueError("Order must be a positive integer")
    return _map(f, lambda e: sp.series(e, x, _expr(a), int(Order)).removeO())


def symsum(f, k, a, b):
    """Symbolic sum of f over k from a to b. Use inf for an infinite upper limit.

    Example: k = sym('k'); symsum(1/k**2, k, 1, float('inf'))
    """
    return _sp().summation(_expr(f), (_expr(k), _infinity(a), _infinity(b)))


def symprod(f, k, a, b):
    """Symbolic product of f over k from a to b.

    Example: k = sym('k'); symprod(k, k, 1, 5)
    """
    return _sp().product(_expr(f), (_expr(k), _infinity(a), _infinity(b)))


def jacobian(f, v):
    """Jacobian matrix of a vector of expressions with respect to a vector of variables.

    Example: x, y = sym('x'), sym('y'); jacobian([x*y, x + y], [x, y])
    """
    sp = _sp()
    return sp.Matrix(_column(f)).jacobian(sp.Matrix(_column(v)))


def hessian(f, v=None):
    """Hessian matrix of a scalar expression.

    Example: x, y = sym('x'), sym('y'); hessian(x**2*y, [x, y])
    """
    sp = _sp()
    f = _expr(f)
    variables = _column(v) if v is not None else symvar(f)
    return sp.hessian(f, variables)


def _gradient(f, v=None, nargout=1):
    sp = _sp()
    f = _expr(f)
    variables = _column(v) if v is not None else symvar(f)
    return sp.Matrix([sp.diff(f, variable) for variable in variables])


def _divergence(V, X, nargout=1):
    sp = _sp()
    return sum((sp.diff(c, x) for c, x in zip(_column(V), _column(X))), sp.Integer(0))


def _curl(V, X, nargout=1):
    sp = _sp()
    v, x = _column(V), _column(X)
    if len(v) != 3 or len(x) != 3:
        raise ValueError("curl requires three components and three variables")
    d = sp.diff
    return sp.Matrix([d(v[2], x[1]) - d(v[1], x[2]), d(v[0], x[2]) - d(v[2], x[0]),
                      d(v[1], x[0]) - d(v[0], x[1])])


def _laplacian(f, X=None, nargout=1):
    sp = _sp()
    f = _expr(f)
    variables = _column(X) if X is not None else symvar(f)
    return sum((sp.diff(f, x, 2) for x in variables), sp.Integer(0))


def _transform_args(f, first, second, default_second):
    f = _expr(f)
    variable = _default_variable(f) if first is None else _expr(first)
    target = _sp().Symbol(default_second) if second is None else _expr(second)
    return f, variable, target


def laplace(f, t=None, s=None):
    """Laplace transform of f(t); the result is a function of s.

    Example: t = sym('t'); laplace(exp(-t), t)
    """
    sp = _sp()
    f, t, s = _transform_args(f, t, s, "s")
    return sp.laplace_transform(f, t, s, noconds=True)


def ilaplace(F, s=None, t=None):
    """Inverse Laplace transform of F(s); the result is a function of t.

    Example: s = sym('s'); ilaplace(1/(s + 1), s)
    """
    sp = _sp()
    F, s, t = _transform_args(F, s, t, "t")
    return sp.inverse_laplace_transform(F, s, t)


def fourier(f, x=None, w=None):
    """Fourier transform with kernel exp(-i*w*x).

    Example: x = sym('x'); fourier(exp(-x**2), x)
    """
    sp = _sp()
    f, x, w = _transform_args(f, x, w, "w")
    k = sp.Dummy("k", real=True)
    return sp.simplify(sp.fourier_transform(f, x, k).subs(k, w / (2 * sp.pi)))


def ifourier(F, w=None, x=None):
    """Inverse Fourier transform with kernel exp(i*w*x)/(2*pi).

    Example: w = sym('w'); ifourier(exp(-w**2), w)
    """
    sp = _sp()
    F, w, x = _transform_args(F, w, x, "x")
    k = sp.Dummy("k", real=True)
    return sp.simplify(sp.inverse_fourier_transform(F.subs(w, 2 * sp.pi * k), k, x))


def ztrans(f, n=None, z=None):
    """One-sided Z-transform of f(n); the result is a function of z.

    Example: n = sym('n'); ztrans(2**n, n)
    """
    sp = _sp()
    f, n, z = _transform_args(f, n, z, "z")
    total = sp.summation(f * z ** (-n), (n, 0, sp.oo))
    if isinstance(total, sp.Piecewise):
        total = total.args[0][0]
    return sp.simplify(total)


def iztrans(F, z=None, n=None):
    """Inverse Z-transform of F(z) for a rational F, using the residue theorem.

    Example: z = sym('z'); iztrans(z/(z - 2), z)
    """
    sp = _sp()
    F, z, n = _transform_args(F, z, n, "n")
    integrand = sp.together(F * z ** (n - 1))
    _, denominator = sp.fraction(integrand)
    result = sp.Integer(0)
    for pole in sp.roots(sp.Poly(denominator, z)):
        if pole == 0 and n.is_integer is not True:
            pass
        result += sp.residue(integrand, z, pole)
    return sp.simplify(result)


def _equations(eqs):
    items = eqs if isinstance(eqs, (list, tuple)) else [eqs]
    return [_expr(item) for item in items]


def solve(eqs, *variables):
    """Solve equations or systems symbolically. One variable gives a list of solutions;
    several give a dict from variable name to solution(s). Equations may be strings.

    Example: x = sym('x'); solve(eq(x**2, 4), x)
    """
    sp = _sp()
    equations = _equations(eqs)
    if variables:
        names = [v for variable in variables for v in _column(variable)]
    else:
        names = sorted(set().union(*(e.free_symbols for e in equations)), key=lambda s: s.name)
    if not names:
        raise ValueError("The equations contain no variables to solve for")
    solutions = sp.solve(equations, names, dict=True)
    if len(names) == 1:
        return [s[names[0]] for s in solutions if names[0] in s]
    result = {}
    for variable in names:
        values = [s[variable] for s in solutions if variable in s]
        result[str(variable)] = values[0] if len(values) == 1 else values
    return result


def vpasolve(eqs, variable=None, start=None):
    """Numerical solution of an equation with variable-precision arithmetic. Without a
    start value, polynomials return all roots.

    Example: x = sym('x'); vpasolve(x**3 - 2, x, 1)
    """
    sp = _sp()
    equation = _equations(eqs)[0]
    equation = equation.lhs - equation.rhs if isinstance(equation, sp.Equality) else equation
    variable = _default_variable(equation) if variable is None else _expr(variable)
    if start is None:
        polynomial = sp.Poly(equation, variable)
        return [r.evalf(_DIGITS[0]) for r in sp.Poly(polynomial).nroots(n=_DIGITS[0])]
    return sp.nsolve(equation, variable, _expr(start), prec=_DIGITS[0])


def dsolve(eqs, conds=None):
    """Solve ordinary differential equations (or systems) for undefined symbolic functions.
    Initial conditions are equations such as eq(y.subs(t, 0), 1).

    Example: t = sym('t'); y = symfun('y', t); dsolve(eq(diff(y, t), y), eq(y.subs(t, 0), 1))
    """
    sp = _sp()
    equations = _equations(eqs)
    initial = {}
    for condition in ([] if conds is None else (conds if isinstance(conds, (list, tuple)) else [conds])):
        condition = _expr(condition)
        if not isinstance(condition, sp.Equality):
            raise ValueError("Initial conditions must be equations")
        initial[condition.lhs] = condition.rhs
    solution = sp.dsolve(equations if len(equations) > 1 else equations[0], ics=initial or None)
    if isinstance(solution, list):
        values = [s.rhs for s in solution]
        return values[0] if len(values) == 1 else values
    return solution.rhs


def _simplify(f, *args, **kwargs):
    kwargs.pop("nargout", None)
    return _map(f, _sp().simplify)


def expand(f):
    """Expand products and powers of a symbolic expression.

    Example: x = sym('x'); expand((x + 1)**3)
    """
    return _map(f, _sp().expand)


def _factor(n, *args, **kwargs):
    sp = _sp()
    return _map(n, lambda e: sp.factor(e, *args))


def collect(f, var=None):
    """Collect terms with the same power of var (default variable if omitted).

    Example: x = sym('x'); collect(x**2 + 3*x**2 + x, x)
    """
    sp = _sp()
    f = _expr(f)
    var = _default_variable(f) if var is None else _expr(var)
    return _map(f, lambda e: sp.collect(sp.expand(e), var))


def partfrac(f, var=None):
    """Partial fraction decomposition with respect to var.

    Example: x = sym('x'); partfrac(1/(x**2 - 1), x)
    """
    sp = _sp()
    f = _expr(f)
    var = _default_variable(f) if var is None else _expr(var)
    return _map(f, lambda e: sp.apart(e, var))


def simplifyFraction(f):
    """Cancel common factors of a rational expression.

    Example: x = sym('x'); simplifyFraction((x**2 - 1)/(x - 1))
    """
    return _map(f, _sp().cancel)


def numden(f):
    """Return the numerator and denominator of a rational expression.

    Example: x = sym('x'); numden(x/2 + 1/3)
    """
    sp = _sp()
    return sp.fraction(sp.together(_expr(f)))


def rewrite(f, target):
    """Rewrite in terms of 'exp', 'sin', 'cos', 'tan', 'log', 'sqrt', 'gamma' or 'sincos'.

    Example: x = sym('x'); rewrite(cos(x), 'exp')
    """
    sp = _sp()
    targets = {"exp": sp.exp, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "log": sp.log,
               "sqrt": sp.sqrt, "gamma": sp.gamma, "sincos": sp.cos, "sinh": sp.sinh,
               "cosh": sp.cosh, "tanh": sp.tanh}
    if target not in targets:
        raise ValueError(f"Unknown rewrite target {target!r}")
    return _map(f, lambda e: e.rewrite(targets[target]))


def coeffs(f, var=None):
    """Coefficients of a polynomial in ascending order of powers; the second output
    lists the matching terms.

    Example: x = sym('x'); coeffs(3*x**2 + x + 5, x)
    """
    sp = _sp()
    f = _expr(f)
    var = _default_variable(f) if var is None else _expr(var)
    terms = sorted(sp.Poly(f, var).terms(), key=lambda item: item[0][0])
    return [c for _, c in terms], [var ** m[0] for m, _ in terms]


def poly2sym(c, x=None):
    """Polynomial expression from coefficients in descending order.

    Example: poly2sym([1, 2, 3], sym('x'))
    """
    sp = _sp()
    values = _column(c)
    x = sp.Symbol("x") if x is None else _expr(x)
    return sum((v * x ** (len(values) - 1 - i) for i, v in enumerate(values)), sp.Integer(0))


def sym2poly(f, x=None):
    """Numeric coefficient vector, in descending order, of a symbolic polynomial.

    Example: x = sym('x'); sym2poly(x**2 + 2*x + 3)
    """
    sp = _sp()
    f = _expr(f)
    x = _default_variable(f) if x is None else _expr(x)
    return np.array([complex(c) if c.has(sp.I) else float(c) for c in sp.Poly(f, x).all_coeffs()])


def latex(f):
    """LaTeX source for a symbolic expression.

    Example: x = sym('x'); latex(x**2/2)
    """
    return _sp().latex(_expr(f))


def pretty(f):
    """Typeset a symbolic expression as text.

    Example: x = sym('x'); print(pretty(x**2/2))
    """
    return _sp().pretty(_expr(f))


def vpa(f, d=None):
    """Evaluate with variable-precision arithmetic (default digits() significant digits).

    Example: vpa(sym('pi'), 20)
    """
    precision = _DIGITS[0] if d is None else d
    return _map(f, lambda e: e.evalf(precision))


def _double(x):
    sp = _sp()
    x = _expr(x)

    def scalar(e):
        value = complex(e)
        return value.real if value.imag == 0 else value

    if isinstance(x, sp.MatrixBase):
        data = [scalar(e) for e in x]
        return np.array(data).reshape(x.shape)
    return scalar(x)


def sym2func(f, vars=None):
    """Convert a symbolic expression into a numerical function of the given variables.

    Example: x = sym('x'); g = sym2func(x**2 + 1, [x]); g(3)
    """
    sp = _sp()
    f = _expr(f)
    variables = symvar(f) if vars is None else _column(vars)
    return sp.lambdify(variables, f, modules="numpy")


def jordan(A):
    """Jordan form of a symbolic square matrix; returns the transformation P and J.

    Example: jordan(sym([[1, 1], [0, 1]]))
    """
    return _expr(A).jordan_form()


def _matrix_op(name):
    def apply(a, *args, nargout=1):
        return getattr(_expr(a), name)(*args)
    return apply


def _det(a):
    return _expr(a).det()


def _inv(a):
    return _expr(a).inv()


def _rank(a, tol=None):
    return _expr(a).rank()


def _trace(a):
    return _expr(a).trace()


def _transpose(a):
    return _expr(a).T


def _eig(a, *args, nargout=1, **kwargs):
    sp = _sp()
    values = []
    for value, multiplicity in _expr(a).eigenvals().items():
        values.extend([value] * multiplicity)
    return sp.Matrix(values)


def _null(a, tol=None):
    sp = _sp()
    basis = _expr(a).nullspace()
    return sp.Matrix.hstack(*basis) if basis else sp.zeros(_expr(a).shape[1], 0)


def _rref(a, tol=None, nargout=1):
    reduced, pivots = _expr(a).rref()
    return (reduced, [p + 1 for p in pivots]) if nargout and nargout >= 2 else reduced


def _charpoly(A, x=None):
    sp = _sp()
    poly = _expr(A).charpoly(sp.Symbol("lambda") if x is None else _expr(x))
    return poly.as_expr() if x is not None else sp.Matrix([poly.all_coeffs()])


def _expm(a):
    return _expr(a).exp()


def _elementwise(name):
    def apply(a):
        function = getattr(_sp(), name)
        return _map(a, function)
    return apply


_ELEMENTWISE = {"sin": "sin", "cos": "cos", "tan": "tan", "exp": "exp", "log": "log",
                "sqrt": "sqrt", "abs": "Abs", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
                "asin": "asin", "acos": "acos", "atan": "atan", "gamma": "gamma", "erf": "erf",
                "factorial": "factorial", "real": "re", "imag": "im", "conj": "conjugate",
                "sign": "sign", "floor": "floor", "ceil": "ceiling"}

_SYMBOLIC_IMPLEMENTATIONS = {
    "diff": _diff, "eq": _eq, "isequal": _isequal, "det": _det, "inv": _inv, "rank": _rank, "trace": _trace,
    "transpose": _transpose, "eig": _eig, "null": _null, "rref": _rref,
    "charpoly": _charpoly, "expm": _expm, "simplify": _simplify, "factor": _factor,
    "double": _double, "gradient": _gradient, "divergence": _divergence,
    "curl": _curl, "laplacian": _laplacian,
    **{name: _elementwise(target) for name, target in _ELEMENTWISE.items()},
}


def _numeric(name):
    from .catalog import numeric_functions

    return numeric_functions()[name]


def _overload(name, symbolic):
    def command(*args, **kwargs):
        if _is_symbolic(args) or _is_symbolic(kwargs):
            return symbolic(*args, **kwargs)
        return _numeric(name)(*args, **kwargs)

    command.__name__ = name
    command.__qualname__ = name
    command.__doc__ = f"Symbolic when an argument is symbolic, otherwise the numerical {name}."
    return command


OVERLOADS = {name: _overload(name, implementation)
             for name, implementation in _SYMBOLIC_IMPLEMENTATIONS.items()}

def symbolic_m33_functions():
    return (sym, symfun, symvar, digits, subs, symint, limit, taylor, symsum,
            symprod, jacobian, hessian, laplace, ilaplace, fourier, ifourier, ztrans, iztrans,
            solve, vpasolve, dsolve, expand, collect, partfrac, simplifyFraction, numden,
            rewrite, coeffs, poly2sym, sym2poly, latex, pretty, vpa, sym2func, jordan)


def numeric_m33_groups():
    return {"Symbolic Math": symbolic_m33_functions()}

