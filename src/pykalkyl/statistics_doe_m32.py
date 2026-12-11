"""M32 design-of-experiments commands: full and two-level fractional factorial designs."""

import itertools
import math

import numpy as np

from .statistical_learning import _outputs

_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_SEARCH_CAP = 400_000


def _int(value, label, minimum=1):
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "iuf" or float(array.item()) != int(array.item()):
        raise ValueError(f"{label} must be an integer scalar")
    value = int(array.item())
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return value


def _factor_levels(args, num_levels):
    """Normalize the n / bounds / level-vectors call forms into a list of level arrays."""
    if not args:
        raise ValueError("At least one argument is required")
    if len(args) == 1:
        arg = np.asarray(args[0])
        if arg.ndim == 0:
            n = _int(arg, "N")
            return [None] * n, None
        if arg.ndim == 2 and arg.shape[0] == 2 and arg.dtype.kind in "iuf":
            return [None] * arg.shape[1], arg.astype(float)
        if arg.ndim == 1 and arg.dtype.kind in "iuf":
            return [arg.astype(float)], None
        raise ValueError("A single argument must be a factor count or a 2-by-N matrix of bounds")
    levels = []
    for a in args:
        v = np.asarray(a).ravel()
        if v.dtype.kind not in "iufb" or v.size < 1:
            raise ValueError("Level vectors must be numeric and nonempty")
        levels.append(v.astype(float))
    return levels, None


def fullFactorialDOE(*args, NumLevelsPerFactor=None):
    """Run matrix of a full factorial experiment, first factor changing slowest.

    D = fullFactorialDOE(n); D = fullFactorialDOE(bounds); D = fullFactorialDOE([1 2 3], [10 20]); NumLevelsPerFactor=3 spreads that many equally spaced levels over each range.
    Returns the numeric run matrix only (no table or object); with n alone the factors run over -1..1, with bounds over [lower, upper].

    Example: fullFactorialDOE([1, 2, 3], [10, 20])
    """
    levels, bounds = _factor_levels(args, NumLevelsPerFactor)
    count = len(levels)
    L = None if NumLevelsPerFactor is None else np.asarray(NumLevelsPerFactor).ravel().astype(int)
    if L is not None:
        if L.size == 1:
            L = np.repeat(L, count)
        if L.size != count or (L < 2).any():
            raise ValueError("NumLevelsPerFactor must hold at least 2 for each factor")
    cols = []
    for i, lv in enumerate(levels):
        if lv is None:
            lo, hi = (-1.0, 1.0) if bounds is None else (bounds[0, i], bounds[1, i])
            k = 2 if L is None else int(L[i])
            lv = np.linspace(lo, hi, k)
        elif L is not None and int(L[i]) != lv.size:
            lv = np.linspace(lv.min(), lv.max(), int(L[i]))
        cols.append(lv)
    grids = np.meshgrid(*cols, indexing="ij")
    return np.column_stack([g.ravel() for g in grids])


def _sign_columns(count):
    base = np.array(list(itertools.product((-1.0, 1.0), repeat=count))).reshape(-1, count)
    return base


def _letters(word):
    if not word or any(c not in _LETTERS for c in word):
        raise ValueError(f"Invalid generator word '{word}'")
    if len(set(word)) != len(word):
        raise ValueError(f"Generator word '{word}' repeats a letter")
    return word


def _resolution(basic, words):
    """Resolution of the design whose added factors are given as products of basic factor indices."""
    n_basic = len(basic)
    relations = []
    for j, subset in enumerate(words):
        vec = 0
        for b in subset:
            vec ^= 1 << b
        vec ^= 1 << (n_basic + j)
        relations.append(vec)
    best, count = None, 0
    for mask in range(1, 1 << len(relations)):
        vec = 0
        for j in range(len(relations)):
            if mask >> j & 1:
                vec ^= relations[j]
        w = bin(vec).count("1")
        if best is None or w < best:
            best, count = w, 1
        elif w == best:
            count += 1
    return best, count


def _try(n, k):
    if k == 0:
        return math.inf, ()
    try:
        return _search(n, k)
    except ValueError:
        return -1, ()


def _search(n, k):
    """Best generators for 2^(n-k): maximal resolution, then minimal aberration."""
    b = n - k
    if k == 0:
        return math.inf, ()
    options = [s for r in range(2, b + 1) for s in itertools.combinations(range(b), r)]
    if len(options) < k:
        raise ValueError("No two-level design with these dimensions exists")
    if math.comb(len(options), k) > _SEARCH_CAP:
        raise ValueError("Search space too large; pass Generators explicitly")
    best = None
    for pick in itertools.combinations(options, k):
        res, cnt = _resolution(range(b), pick)
        key = (-res, cnt)
        if best is None or key < best[0]:
            best = (key, pick)
    return -best[0][0], best[1]


def _words(subsets, b):
    names = [_LETTERS[i] for i in range(b)]
    return names + ["".join(names[i] for i in s) for s in subsets]


def fracfactgen(terms, K=None, Resolution=None):
    """Generator words of a two-level fractional factorial design.

    gen = fracfactgen('a b c d e'); gen = fracfactgen('a b c d', 1, 4) with K the number of added factors and Resolution the target; returns a list with one word per factor.
    Single-letter factor names only. Without K the largest reduction that still reaches Resolution (default 4, relaxed to 3 if impossible) is used; the aliasing choice is the minimum-aberration one found by exhaustive search and may differ from other implementations.

    Example: fracfactgen("a b c d", 1)
    """
    if not isinstance(terms, str):
        raise TypeError("Terms must be a string of space-separated factor letters")
    names = terms.split()
    if not names or any(len(t) != 1 for t in names) or len(set(names)) != len(names):
        raise ValueError("Terms must be distinct single-letter factor names")
    n = len(names)
    target = 4 if Resolution is None else _int(Resolution, "Resolution", 3)
    if K is not None:
        k = _int(K, "K", 0)
        if k >= n:
            raise ValueError("K must be smaller than the number of factors")
        res, pick = _search(n, k)
    else:
        found = None
        for goal in (target, 3):
            for k in range(n - 1, -1, -1):
                res, pick = _try(n, k)
                if res >= goal:
                    found = (res, pick, k)
                    break
            if found:
                break
        res, pick, k = found
    words = _words(pick, n - k)
    return words


def fractionalFactorialDOE(*args, Resolution=None, Generators=None, LogMaxNumRuns=None, nargout=1):
    """Two-level fractional factorial run matrix (coded -1/+1, or bounds if given).

    D = fractionalFactorialDOE(n); D = fractionalFactorialDOE(n, Generators="a b c abc"); [D, res, gens] = fractionalFactorialDOE(n, Resolution=4, nargout=3).
    Options Resolution (>= 3), LogMaxNumRuns (log2 of the desired run count) and Generators (one word per factor). Runs come in standard order with the first basic factor slowest. Returns a numeric matrix, not a table object; the default is the smallest design of resolution IV (or the best smaller resolution), chosen by minimum aberration.

    Example: fractionalFactorialDOE(4, Resolution=4)
    """
    levels, bounds = _factor_levels(args, None)
    n = len(levels)
    if Generators is not None:
        words = Generators.split() if isinstance(Generators, str) else list(Generators)
        if len(words) != n:
            raise ValueError("Generators must hold one word per factor")
        basic = sorted({c for w in words for c in _letters(w)}, key=_LETTERS.index)
        b = len(basic)
        if b > n:
            raise ValueError("Generators use more basic letters than factors")
        sets = [tuple(basic.index(c) for c in w) for w in words]
        columns = _sign_columns(b)
        design = np.column_stack([np.prod(columns[:, list(s)], axis=1) for s in sets])
        added = [(i, s) for i, s in enumerate(sets) if len(s) > 1 or s[0] not in range(b)]
        res = _resolution_of_design(design)
        gens = words
    else:
        floor_b = max(1, math.ceil(math.log2(n + 1)))
        goal = 4 if Resolution is None else _int(Resolution, "Resolution", 3)
        if LogMaxNumRuns is not None:
            b = min(max(_int(LogMaxNumRuns, "LogMaxNumRuns"), floor_b), n)
            res, pick = _search(n, n - b) if b < n else (math.inf, ())
        else:
            chosen = None
            for b in range(floor_b, n + 1):
                res, pick = _try(n, n - b)
                if res < 0:
                    raise ValueError("Too many factors for the automatic generator search; pass Generators or Resolution-specific words")
                if res >= goal:
                    chosen = (b, res, pick)
                    break
            if chosen is None:
                best = None
                for b in range(floor_b, n + 1):
                    res, pick = _try(n, n - b)
                    if res < 0:
                        continue
                    if best is None or res > best[1]:
                        best = (b, res, pick)
                    if res >= 3:
                        best = (b, res, pick)
                        break
                chosen = best
            b, res, pick = chosen
        gens = _words(pick, b)
        columns = _sign_columns(b)
        design = np.column_stack([np.prod(columns[:, [_LETTERS.index(c) for c in w]], axis=1) for w in gens])
    if Resolution is not None and Generators is None and LogMaxNumRuns is None and res < _int(Resolution, "Resolution", 3):
        pass
    actual = np.empty(design.shape)
    for i in range(n):
        if levels[i] is not None:
            lo, hi = levels[i].min(), levels[i].max()
        elif bounds is not None:
            lo, hi = bounds[0, i], bounds[1, i]
        else:
            lo, hi = -1.0, 1.0
        actual[:, i] = np.where(design[:, i] > 0, hi, lo)
    return _outputs(nargout, actual, float(res) if np.isfinite(res) else float(n + 1), gens)


def _resolution_of_design(design):
    """Resolution of a coded two-level design from its smallest aliased word (all products equal to 1)."""
    n = design.shape[1]
    best = math.inf
    for r in range(1, n + 1):
        for cols in itertools.combinations(range(n), r):
            if np.all(np.prod(design[:, list(cols)], axis=1) == 1):
                best = min(best, r)
                break
        if best < math.inf:
            break
    return best


def _levels_from(args, count_default=None):
    levels, bounds = _factor_levels(args, None)
    return levels, bounds


def _scale_columns(coded, levels, bounds):
    """Map coded -1..1 columns onto bounds or explicit level extremes."""
    out = np.empty(coded.shape)
    for i in range(coded.shape[1]):
        if levels[i] is not None:
            lo, hi = levels[i].min(), levels[i].max()
        elif bounds is not None:
            lo, hi = bounds[0, i], bounds[1, i]
        else:
            lo, hi = -1.0, 1.0
        out[:, i] = lo + (coded[:, i] + 1) / 2 * (hi - lo)
    return out


def responseSurfaceDOE(*args, DesignType="box-behnken", CenterPoints=None, Alpha=None):
    """Run matrix of a Box-Behnken or central composite response-surface design.

    D = responseSurfaceDOE(3, DesignType="box-behnken"); D = responseSurfaceDOE(2, DesignType="cc-circumscribed", CenterPoints=4); types: box-behnken, cc-circumscribed, cc-inscribed, cc-faced.
    Rows: cube (full 2-level factorial, half fraction from 5 factors), then axial points -a,+a per factor, then centre points; Box-Behnken uses edge midpoints per factor pair (pairs in lexicographic order) then centres. Circumscribed a = (cube runs)^(1/4); inscribed rescales everything by 1/a; faced a = 1. Default centres: 3 for Box-Behnken, else the count that makes the squared terms orthogonal (at least 1). Numeric matrix only; centre-point and ordering conventions may differ from other implementations.

    Example: responseSurfaceDOE(3, DesignType="box-behnken")
    """
    levels, bounds = _factor_levels(args, None)
    n = len(levels)
    kind = DesignType.lower() if isinstance(DesignType, str) else None
    if kind not in ("box-behnken", "cc-circumscribed", "cc-inscribed", "cc-faced"):
        raise ValueError("Unsupported DesignType")
    if kind == "box-behnken":
        if n < 3:
            raise ValueError("Box-Behnken designs need at least three factors")
        rows = []
        for i, j in itertools.combinations(range(n), 2):
            for a, b in itertools.product((-1.0, 1.0), repeat=2):
                row = np.zeros(n)
                row[i], row[j] = a, b
                rows.append(row)
        centers = 3 if CenterPoints is None else _int(CenterPoints, "CenterPoints", 0)
        rows += [np.zeros(n)] * centers
        return _scale_columns(np.array(rows), levels, bounds)
    if n < 2:
        raise ValueError("Central composite designs need at least two factors")
    if n >= 5:
        cube = fractionalFactorialDOE(n, Resolution=5, LogMaxNumRuns=n - 1) if n <= 7 else None
        if cube is None:
            raise ValueError("Central composite designs support up to 7 factors")
    else:
        cube = fullFactorialDOE(n)
    f = cube.shape[0]
    if kind == "cc-faced":
        alpha = 1.0
    else:
        alpha = f ** 0.25 if Alpha is None else float(Alpha)
    axial = np.zeros((2 * n, n))
    for i in range(n):
        axial[2 * i, i], axial[2 * i + 1, i] = -alpha, alpha
    if CenterPoints is None:
        total = (f + 2 * alpha**2) ** 2 / f
        centers = max(1, int(round(total - f - 2 * n)))
    else:
        centers = _int(CenterPoints, "CenterPoints", 0)
    design = np.vstack([cube, axial, np.zeros((centers, n))])
    if kind == "cc-inscribed":
        design = design / alpha
    if kind == "cc-circumscribed":
        return _scale_cc(design, levels, bounds, alpha)
    return _scale_columns(design, levels, bounds)


def _scale_cc(design, levels, bounds, alpha):
    out = np.empty(design.shape)
    for i in range(design.shape[1]):
        if levels[i] is not None:
            lo, hi = levels[i].min(), levels[i].max()
        elif bounds is not None:
            lo, hi = bounds[0, i], bounds[1, i]
        else:
            lo, hi = -1.0, 1.0
        out[:, i] = (lo + hi) / 2 + design[:, i] * (hi - lo) / 2
    return out


def mixtureDOE(n, Method="simplex-centroid", Degree=None):
    """Run matrix of a simplex-centroid or simplex-lattice mixture design (rows sum to one).

    D = mixtureDOE(3); D = mixtureDOE(3, Method="simplex-lattice", Degree=2).
    Centroid runs: every nonempty subset of at most Degree components in equal shares (default Degree = n), ordered by subset size then lexicographically. Lattice runs: all proportions in multiples of 1/Degree, ordered with the first component descending. Row order may differ from other implementations; no constrained (extreme-vertices) designs.

    Example: mixtureDOE(3, Method="simplex-lattice", Degree=2)
    """
    n = _int(n, "N", 2)
    method = Method.lower() if isinstance(Method, str) else None
    if method == "simplex-centroid":
        deg = n if Degree is None else _int(Degree, "Degree", 1)
        if deg > n:
            raise ValueError("Degree cannot exceed the number of components")
        rows = []
        for r in range(1, deg + 1):
            for subset in itertools.combinations(range(n), r):
                row = np.zeros(n)
                row[list(subset)] = 1.0 / r
                rows.append(row)
        return np.array(rows)
    if method == "simplex-lattice":
        m = n if Degree is None else _int(Degree, "Degree", 1)

        def compositions(total, parts):
            if parts == 1:
                yield (total,)
                return
            for first in range(total, -1, -1):
                for rest in compositions(total - first, parts - 1):
                    yield (first,) + rest

        return np.array(list(compositions(m, n)), dtype=float) / m
    raise ValueError("Method must be 'simplex-centroid' or 'simplex-lattice'")


def _gf_columns(q, k):
    """Normalized nonzero coefficient vectors of GF(q)^k (first nonzero entry equal to 1), standard order."""
    cols = []
    for v in itertools.product(range(q), repeat=k):
        nz = [x for x in v if x]
        if nz and nz[0] == 1:
            cols.append(v)
    return cols


_TAGUCHI = {"L4": (2, 2), "L8": (2, 3), "L16": (2, 4), "L32": (2, 5), "L64": (2, 6),
            "L9": (3, 2), "L27": (3, 3), "L81": (3, 4), "L25": (5, 2)}
_PB12 = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]


def taguchiDOE(*args, DesignType=None):
    """Run matrix of a Taguchi orthogonal array with equal-level factors.

    D = taguchiDOE(3, "L4"); D = taguchiDOE(4, "L9"); D = taguchiDOE([[0, 0], [1, 5]], "L4").
    Arrays: L4, L8, L16, L32, L64 (two levels), L9, L27, L81 (three), L25 (five), L12 (two, Plackett-Burman). The first n columns of the saturated array are used (for the two-level 2^k arrays column j is the product of the basic columns named by the bits of j, bit 0 being the slowest basic column, the usual linear-graph order). Levels map to -1..1 or to the supplied bounds; mixed-level arrays (L18, L36, ...) and noise factors are not supported. Numeric matrix only.

    Example: taguchiDOE(3, "L4")
    """
    if DesignType is None and len(args) >= 2 and isinstance(args[-1], str):
        DesignType, args = args[-1], args[:-1]
    if not isinstance(DesignType, str):
        raise ValueError("A DesignType such as 'L8' is required")
    key = DesignType.upper()
    levels, bounds = _factor_levels(args, None)
    n = len(levels)
    if key == "L12":
        if n > 11:
            raise ValueError("L12 holds at most 11 factors")
        gen = np.array(_PB12)
        rows = [np.roll(gen, i) for i in range(11)] + [-np.ones(11)]
        coded = np.array(rows, dtype=float)[:, :n]
        return _scale_columns(coded, levels, bounds)
    if key not in _TAGUCHI:
        raise ValueError(f"Unsupported DesignType '{DesignType}'")
    q, k = _TAGUCHI[key]
    cols = _gf_columns(q, k)
    if q == 2:
        # standard order: column index j uses basic columns by its bits
        order = [tuple((j >> b) & 1 for b in range(k)) for j in range(1, 2**k)]
        cols = order
    if n > len(cols):
        raise ValueError(f"{key} holds at most {len(cols)} factors")
    base = np.array(list(itertools.product(range(q), repeat=k)))
    levels_idx = np.column_stack([(base @ np.array(cols[j])) % q for j in range(n)])
    coded = -1.0 + 2.0 * levels_idx / (q - 1)
    return _scale_columns(coded, levels, bounds)


def numeric_stats_m32_doe_groups():
    return {"Design of experiments": (fullFactorialDOE, fractionalFactorialDOE, fracfactgen,
                                       responseSurfaceDOE, mixtureDOE, taguchiDOE)}
