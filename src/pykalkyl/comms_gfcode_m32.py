"""M32 algebraic coding helpers: BCH and Reed-Solomon generators, RS codec, field utilities and Huffman coding."""

import heapq
import math

import numpy as np

from .comms_util_m28 import number, positive, real, scalar
from .statistical_learning import _outputs

_DEFAULT_PRIM = {2: 7, 3: 11, 4: 19, 5: 37, 6: 67, 7: 137, 8: 285, 9: 529, 10: 1033, 11: 2053, 12: 4179,
                 13: 8219, 14: 17475, 15: 32771, 16: 65581}


def _tables(m, prim=None):
    p = _DEFAULT_PRIM[m] if prim is None else int(prim)
    if not (1 << m) <= p < (1 << (m + 1)):
        raise ValueError("Primitive polynomial must have degree equal to m")
    size = 1 << m
    exp = np.zeros(2 * size, dtype=np.int64)
    log = np.full(size, -1, dtype=np.int64)
    x = 1
    for i in range(size - 1):
        if log[x] != -1:
            raise ValueError("The polynomial is not primitive")
        exp[i], log[x] = x, i
        x <<= 1
        if x & size:
            x ^= p
    if x != 1:
        raise ValueError("The polynomial is not primitive")
    exp[size - 1:2 * size - 2] = exp[:size - 1]
    return exp, log


def _prim_arg(value, m):
    if value is None or (np.size(value) == 0):
        return None
    v = np.asarray(value)
    if v.size == 1:
        return int(v.reshape(-1)[0])
    bits = real(v, "prim_poly").reshape(-1).astype(int)
    return int("".join(str(b) for b in bits[::-1]), 2)


def _mul(a, b, exp, log):
    if a == 0 or b == 0:
        return 0
    return int(exp[log[a] + log[b]])


def _polymul(p, q, exp, log):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] ^= _mul(a, b, exp, log)
    return out


def _coset(i, n):
    c, j = [], i % n
    while j not in c:
        c.append(j)
        j = (2 * j) % n
    return c


def _mind_for(exps, exp, log, m):
    """Minimal polynomial (ascending, GF(2) coefficients) whose roots are alpha^j for j in a coset."""
    poly = [1]
    for j in exps:
        poly = _polymul(poly, [int(exp[j % ((1 << m) - 1)]), 1], exp, log)
    if any(c > 1 for c in poly):
        raise ValueError("Internal error: minimal polynomial is not binary")
    return poly


def _m_of_n(n, label="N"):
    v = scalar(n, label)
    m = int(round(math.log2(v + 1)))
    if v != int(v) or 2 ** m - 1 != v or not 3 <= m <= 16:
        raise ValueError(f"{label} must equal 2^m-1 with m between 3 and 16")
    return m


def bchgenpoly(n, k, prim_poly=None, *, nargout=1):
    """Narrow-sense binary BCH generator polynomial (descending coefficients) for length n = 2^m-1 and dimension k.

    nargout=2 also returns the error-correction capability.

    Example: bchgenpoly(15, 7)
    """
    m = _m_of_n(n)
    n, k = int(n), int(scalar(k, "K"))
    exp, log = _tables(m, _prim_arg(prim_poly, m))
    if not 0 < k < n:
        raise ValueError("K must satisfy 0 < K < N")
    chosen = None
    for t in range(1, (n - 1) // 2 + 1):
        roots = set()
        for i in range(1, 2 * t + 1):
            roots.update(_coset(i, n))
        if len(roots) == n - k:
            chosen = roots
            break
        if len(roots) > n - k:
            break
    if chosen is None:
        raise ValueError("No narrow-sense BCH code exists for this N and K")
    seen, g = set(), [1]
    for i in sorted(chosen):
        if i in seen:
            continue
        c = _coset(i, n)
        seen.update(c)
        g = _polymul(g, _mind_for(c, exp, log, m), exp, log)
    run = 0
    while (run + 1) in chosen:
        run += 1
    return _outputs(nargout, np.array(g[::-1], dtype=np.int64), run // 2)


def rsgenpoly(n, k, prim_poly=None, b=1, *, nargout=1):
    """Reed-Solomon generator polynomial prod (x - alpha^(b+i)), descending integer coefficients; nargout=2 adds t.

    Example: rsgenpoly(7, 3)
    """
    nn, kk = int(scalar(n, "N")), int(scalar(k, "K"))
    m = max(3, math.ceil(math.log2(nn + 1)))
    if m > 16 or not 0 < kk < nn or (nn - kk) % 2:
        raise ValueError("N and K must differ by a positive even number and N must be below 65536")
    exp, log = _tables(m, _prim_arg(prim_poly, m))
    g = _rs_gen(nn - kk, int(scalar(b, "B")), exp, log, m)
    return _outputs(nargout, np.array(g[::-1], dtype=np.int64), (nn - kk) // 2)


def _rs_gen(nroots, b, exp, log, m):
    g = [1]
    for i in range(nroots):
        g = _polymul(g, [int(exp[(b + i) % ((1 << m) - 1)]), 1], exp, log)
    return g


def _rs_setup(n, k, prim):
    nn, kk = int(scalar(n, "n")), int(scalar(k, "k"))
    m = max(3, math.ceil(math.log2(nn + 1)))
    if m > 16 or not 0 < kk < nn or (nn - kk) % 2:
        raise ValueError("n and k must differ by a positive even number and n must be below 65536")
    exp, log = _tables(m, prim)
    return nn, kk, m, exp, log


def _symbols(x, m, label):
    a = np.asarray(x)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or np.any(a != np.round(a)) \
            or np.any(a < 0) or np.any(a >= (1 << m)):
        raise ValueError(f"{label} must contain integers in 0..{(1 << m) - 1}")
    return a.astype(np.int64)


def rsenc(msg, n, k, genpoly=None, paritypos="end", prim_poly=None):
    """Systematic Reed-Solomon encoding (rows of k symbols become rows of n symbols); parity at the 'end' or 'beginning'.

    Shortened codes are supported when n < 2^m-1.

    Example: rsenc([1, 2, 3], 7, 3)
    """
    nn, kk, m, exp, log = _rs_setup(n, k, _prim_arg(prim_poly, 0))
    a = np.atleast_2d(_symbols(msg, m, "msg"))
    if a.shape[1] != kk:
        raise ValueError("msg must have k columns")
    gen = list(_symbols(genpoly, m, "genpoly").reshape(-1)[::-1]) if genpoly is not None \
        else _rs_gen(nn - kk, 1, exp, log, m)
    if len(gen) != nn - kk + 1 or gen[-1] != 1:
        raise ValueError("genpoly must be monic with degree n-k")
    pos = str(paritypos).lower()
    if pos not in ("end", "beginning"):
        raise ValueError("paritypos must be 'end' or 'beginning'")
    rows = []
    for row in a:
        rem = [0] * (nn - kk)
        for s in row:
            fb = int(s) ^ rem[-1]
            rem = [0] + rem[:-1]
            if fb:
                for i in range(nn - kk):
                    rem[i] ^= _mul(fb, gen[i], exp, log)
        parity = rem[::-1]
        rows.append(list(row) + parity if pos == "end" else parity + list(row))
    out = np.array(rows, dtype=np.int64)
    return out[0] if np.ndim(msg) == 1 else out


def _rs_decode_word(word, nn, kk, m, exp, log):
    big = (1 << m) - 1
    pad = big - nn
    r = [0] * pad + [int(v) for v in word]
    nroots = nn - kk

    def ev(poly_desc, x):
        acc = 0
        for c in poly_desc:
            acc = _mul(acc, x, exp, log) ^ c
        return acc

    syn = [ev(r, int(exp[j % big])) for j in range(1, nroots + 1)]
    if not any(syn):
        return list(word), 0
    lam, prev, ell, mm, bb = [1], [1], 0, 1, 1
    for step in range(nroots):
        d = syn[step]
        for i in range(1, ell + 1):
            if i < len(lam):
                d ^= _mul(lam[i], syn[step - i], exp, log)
        if d == 0:
            mm += 1
            continue
        coef = _mul(d, int(exp[(big - log[bb]) % big]), exp, log)
        new = lam + [0] * max(0, len(prev) + mm - len(lam))
        for i, c in enumerate(prev):
            new[i + mm] ^= _mul(coef, c, exp, log)
        if 2 * ell <= step:
            prev, ell, bb, mm = lam, step + 1 - ell, d, 1
        else:
            mm += 1
        lam = new
    while len(lam) > 1 and lam[-1] == 0:
        lam.pop()
    if ell == 0 or len(lam) - 1 != ell or ell > nroots // 2:
        return None
    locs = []
    for p in range(nn):
        x = int(exp[(big - p) % big])
        acc = 0
        for i, c in enumerate(lam):
            acc ^= _mul(c, int(exp[(log[x] * i) % big]) if x else (1 if i == 0 else 0), exp, log)
        if acc == 0:
            locs.append(p)
    if len(locs) != ell:
        return None
    omega = [0] * nroots
    for i in range(nroots):
        for j, c in enumerate(lam):
            if i - j >= 0:
                omega[i] ^= _mul(c, syn[i - j], exp, log)
    fixed = list(r)
    for p in locs:
        xinv = int(exp[(big - p) % big])
        num = 0
        for i, c in enumerate(omega):
            num ^= _mul(c, int(exp[(log[xinv] * i) % big]) if xinv else 0, exp, log)
        den = 0
        for i in range(1, len(lam), 2):
            den ^= _mul(lam[i], int(exp[(log[xinv] * (i - 1)) % big]), exp, log)
        if den == 0:
            return None
        e = _mul(num, int(exp[(big - log[den]) % big]), exp, log)
        fixed[pad + nn - 1 - p] ^= e
    if any(ev(fixed, int(exp[j % big])) for j in range(1, nroots + 1)):
        return None
    return fixed[pad:], ell


def rsdec(code, n, k, *, nargout=1, prim_poly=None):
    """Decode systematic Reed-Solomon words (parity last): returns messages, error counts (-1 if uncorrectable), corrected words.

    Example: msg, nerr, fixed = rsdec(rsenc([1, 2, 3], 7, 3) ^ [0, 4, 0, 0, 0, 0, 0], 7, 3, nargout=3)
    """
    nn, kk, m, exp, log = _rs_setup(n, k, _prim_arg(prim_poly, 0))
    a = np.atleast_2d(_symbols(code, m, "code"))
    if a.shape[1] != nn:
        raise ValueError("code must have n columns")
    msgs, counts, words = [], [], []
    for row in a:
        res = _rs_decode_word(row, nn, kk, m, exp, log)
        if res is None:
            msgs.append(row[:kk]), counts.append(-1), words.append(row)
        else:
            msgs.append(np.array(res[0][:kk])), counts.append(res[1]), words.append(np.array(res[0]))
    single = np.ndim(code) == 1
    out = (np.array(msgs, dtype=np.int64), np.array(counts), np.array(words, dtype=np.int64))
    if single:
        out = (out[0][0], int(out[1][0]), out[2][0])
    return _outputs(nargout, *out)


# ---------------------------------------------------------------- GF(p) polynomial utilities (ascending coefficients)

def _pmod(a, f, p):
    a = list(a)
    d = len(f) - 1
    inv = pow(f[-1], -1, p)
    for i in range(len(a) - 1, d - 1, -1):
        c = (a[i] * inv) % p
        if c:
            for j in range(d + 1):
                a[i - d + j] = (a[i - d + j] - c * f[j]) % p
    return (a + [0] * d)[:d]


def _pmulmod(a, b, f, p):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] = (out[i + j] + x * y) % p
    return _pmod(out, f, p)


def _ppow(base, e, f, p):
    d = len(f) - 1
    result = [1] + [0] * (d - 1)
    while e:
        if e & 1:
            result = _pmulmod(result, base, f, p)
        base = _pmulmod(base, base, f, p)
        e >>= 1
    return result


def _factors(n):
    out, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            out.add(d)
            n //= d
        d += 1
    if n > 1:
        out.add(n)
    return out


def _is_primitive(f, p):
    d = len(f) - 1
    if d < 1 or f[0] == 0:
        return False
    x = [0, 1] + [0] * max(0, d - 2) if d > 1 else [(-f[0] * pow(f[1], -1, p)) % p]
    x = x[:d]
    order = p ** d - 1
    one = [1] + [0] * (d - 1)
    if _ppow(x, order, f, p) != one:
        return False
    return all(_ppow(x, order // q, f, p) != one for q in _factors(order))


def _is_irreducible(f, p):
    d = len(f) - 1
    if d < 1:
        return False
    for e in range(1, d // 2 + 1):
        for code in range(p ** e):
            g = [(code // p ** i) % p for i in range(e)] + [1]
            rem = _pmod(f, g, p)
            if not any(rem):
                return False
    return True


def _prime_arg(p):
    v = int(scalar(p, "p"))
    if v < 2 or any(v % q == 0 for q in range(2, int(v ** .5) + 1)):
        raise ValueError("p must be prime")
    return v


def gfprimck(a, p=2):
    """Classify a monic-izable ascending polynomial over GF(p): 1 primitive, 0 irreducible only, -1 reducible.

    Example: gfprimck([1, 1, 0, 1])
    """
    pp = _prime_arg(p)
    arr = np.asarray(a)
    if arr.dtype.kind not in "biuf" or np.any(arr != np.round(arr)) or arr.ndim > 1 or arr.size < 2:
        raise ValueError("a must be a vector of at least two integer coefficients")
    c = [int(v) % pp for v in arr.reshape(-1)]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    if len(c) < 2:
        raise ValueError("The polynomial must have degree at least 1")
    inv = pow(c[-1], -1, pp)
    c = [(v * inv) % pp for v in c]
    if len(c) - 1 > 16:
        raise ValueError("Degree above 16 is not supported")
    if _is_primitive(c, pp):
        return 1
    return 0 if _is_irreducible(c, pp) else -1


def gfprimfd(m, opt="min", p=2):
    """Primitive polynomials of degree m over GF(p), ascending rows: 'min'/'max' terms, 'all', or a term count.

    Example: gfprimfd(4, 'all')
    """
    pp = _prime_arg(p)
    deg = int(scalar(positive(m, "m"), "m"))
    if deg > 10 or pp ** deg > 100000:
        raise ValueError("Search is limited to fields with at most 100000 elements")
    found = []
    for code in range(pp ** deg):
        c = [(code // pp ** i) % pp for i in range(deg)] + [1]
        if c[0] and _is_primitive(c, pp):
            found.append(c)
    if not found:
        return np.zeros((0, deg + 1), dtype=np.int64)
    terms = [sum(1 for v in c if v) for c in found]
    if isinstance(opt, str):
        o = opt.lower()
        if o == "all":
            return np.array(found, dtype=np.int64)
        if o not in ("min", "max"):
            raise ValueError("opt must be 'min', 'max', 'all' or a positive integer")
        best = (min if o == "min" else max)(terms)
        pick = [c for c, t in zip(found, terms) if t == best]
        return np.array(pick[0] if o == "min" else pick[-1], dtype=np.int64)
    want = int(scalar(opt, "opt"))
    pick = [c for c, t in zip(found, terms) if t == want]
    return np.array(pick, dtype=np.int64).reshape(-1, deg + 1)


def gfcosets(m, p=2):
    """Cyclotomic cosets modulo p^m-1 as a list of lists (coset leaders ascending, {0} first).

    Example: gfcosets(4)
    """
    pp = _prime_arg(p)
    deg = int(scalar(positive(m, "m"), "m"))
    n = pp ** deg - 1
    seen, out = set(), []
    for i in range(n):
        if i in seen:
            continue
        c, j = [], i
        while j not in c:
            c.append(j)
            j = (j * pp) % n
        seen.update(c)
        out.append(c)
    return out


def gfminpol(k, m, p=2):
    """Minimal polynomial over GF(2) (ascending coefficients) of alpha^k; m is the degree or an ascending primitive polynomial.

    A vector k gives one zero-padded row per entry.

    Example: gfminpol(3, 4)
    """
    if _prime_arg(p) != 2:
        raise ValueError("Only p = 2 is supported")
    arr = np.asarray(m)
    if arr.size == 1 and int(arr.reshape(-1)[0]) <= 16:
        deg, prim = int(arr.reshape(-1)[0]), None
    else:
        prim = _prim_arg(m, 0)
        deg = prim.bit_length() - 1
    if not 2 <= deg <= 16:
        raise ValueError("The field degree must be between 2 and 16")
    exp, log = _tables(deg, prim)
    n = (1 << deg) - 1
    ks = real(k, "k").reshape(-1)
    if np.any(ks != np.round(ks)):
        raise ValueError("k must contain integers")
    rows = []
    for kv in ks.astype(int):
        if kv % n == 0:
            poly = [1, 1]
        else:
            poly = _mind_for(_coset(int(kv), n), exp, log, deg)
        rows.append(poly + [0] * (deg + 1 - len(poly)))
    out = np.array(rows, dtype=np.int64)
    return out[0] if np.ndim(k) == 0 else out


# ---------------------------------------------------------------- Huffman coding

def huffmandict(symbols, prob, *, nargout=1):
    """Huffman code table as [symbol, bit list] pairs for symbols (numbers or strings) and probabilities summing to 1.

    nargout=2 also returns the average code length.

    Example: huffmandict([1, 2, 3, 4], [0.5, 0.25, 0.15, 0.1])
    """
    syms = list(np.asarray(symbols).reshape(-1).tolist()) if not isinstance(symbols, (list, tuple)) else list(symbols)
    p = real(prob, "prob").reshape(-1)
    if len(syms) != p.size or len(syms) < 2:
        raise ValueError("symbols and prob must have the same length of at least 2")
    if np.any(p < 0) or abs(p.sum() - 1) > 1e-6:
        raise ValueError("Probabilities must be nonnegative and sum to 1")
    heap = [(float(pi), i, [i]) for i, pi in enumerate(p)]
    heapq.heapify(heap)
    codes = [[] for _ in syms]
    counter = len(syms)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        for i in a[2]:
            codes[i].insert(0, 0)
        for i in b[2]:
            codes[i].insert(0, 1)
        heapq.heappush(heap, (a[0] + b[0], counter, a[2] + b[2]))
        counter += 1
    table = [[s, c] for s, c in zip(syms, codes)]
    return _outputs(nargout, table, float(sum(pi * len(c) for pi, c in zip(p, codes))))


def _table(dict_):
    if not isinstance(dict_, (list, tuple)) or not dict_:
        raise ValueError("dict must be a list of [symbol, bits] pairs")
    out = []
    for row in dict_:
        if len(row) != 2:
            raise ValueError("dict must be a list of [symbol, bits] pairs")
        bits = [int(b) for b in np.asarray(row[1]).reshape(-1)]
        out.append((row[0], bits))
    return out


def huffmanenco(sig, dict_):
    """Encode a symbol sequence into a bit vector with a table from huffmandict.

    Example: huffmanenco([1, 1, 2, 4], huffmandict([1, 2, 3, 4], [0.5, 0.25, 0.15, 0.1]))
    """
    table = dict(((s if isinstance(s, str) else float(s)), tuple(b)) for s, b in _table(dict_))
    seq = list(sig) if isinstance(sig, (list, tuple)) else np.asarray(sig).reshape(-1).tolist()
    out = []
    for s in seq:
        key = s if isinstance(s, str) else float(s)
        if key not in table:
            raise ValueError(f"Symbol {s!r} is not in the dictionary")
        out.extend(table[key])
    return np.array(out, dtype=np.int64)


def huffmandeco(comp, dict_):
    """Decode a bit vector back into symbols with a table from huffmandict.

    Example: huffmandeco([0, 0, 1, 0, 1, 1, 1], huffmandict([1, 2, 3, 4], [0.5, 0.25, 0.15, 0.1]))
    """
    table = {tuple(b): s for s, b in _table(dict_)}
    bits = real(comp, "comp").reshape(-1)
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError("comp must contain only 0 and 1")
    out, cur = [], ()
    for b in bits.astype(int):
        cur += (int(b),)
        if cur in table:
            out.append(table[cur])
            cur = ()
    if cur:
        raise ValueError("The bit stream ends inside a code word")
    return np.array(out) if all(not isinstance(s, str) for s in out) else out


def numeric_gfcode_m32_groups():
    return {
        "Block codes": (bchgenpoly, rsgenpoly, rsenc, rsdec),
        "Galois fields": (gfprimck, gfprimfd, gfcosets, gfminpol),
        "Source coding": (huffmandict, huffmanenco, huffmandeco),
    }
