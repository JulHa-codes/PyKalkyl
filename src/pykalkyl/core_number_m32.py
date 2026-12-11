"""M32 number theory and piecewise helper functions."""

from math import comb, gcd

import numpy as np

from .comms_util_m28 import real, ret, scalar


def _int(value, label, minimum=None):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
        raise ValueError(f"{label} must be an integer")
    if a.size != 1:
        raise ValueError(f"{label} must be a scalar")
    n = int(a.reshape(-1)[0])
    if minimum is not None and n < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return n


def _is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _factor(n):
    out, p = {}, 2
    while p * p <= n:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
        p += 1 if p == 2 else 2
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


def fibonacci(n):
    """Fibonacci number F(n) for integers 0 <= n <= 78 (exact in double precision).

    Example: fibonacci([1, 2, 10, 50])
    """
    a = real(n, "n")
    if np.any(a != np.round(a)) or np.any(a < 0) or np.any(a > 78):
        raise ValueError("n must be integers in 0..78")
    table = [0, 1]
    for _ in range(77):
        table.append(table[-1] + table[-2])
    return ret(np.array(table, dtype=float)[a.astype(int)])


def nextprime(n):
    """Smallest prime strictly greater than the integer n.

    Example: nextprime(100)
    """
    k = _int(n, "n") + 1
    while not _is_prime(k):
        k += 1
    return k


def prevprime(n):
    """Largest prime strictly smaller than the integer n (n must exceed 2).

    Example: prevprime(100)
    """
    k = _int(n, "n", 3) - 1
    while not _is_prime(k):
        k -= 1
    return k


def nthprime(n):
    """The n-th prime (nthprime(1) = 2), n up to 2e6.

    Example: nthprime(10)
    """
    k = _int(n, "n", 1)
    if k > 2_000_000:
        raise ValueError("n is limited to 2000000")
    limit = max(15, int(k * (np.log(k) + np.log(np.log(k)) + 2))) if k > 5 else 15
    sieve = np.ones(limit + 1, bool)
    sieve[:2] = False
    for i in range(2, int(limit ** .5) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    return int(np.flatnonzero(sieve)[k - 1])


def divisors(n):
    """All positive divisors of a positive integer, ascending.

    Example: divisors(36)
    """
    k = _int(n, "n", 1)
    ds = [1]
    for p, e in _factor(k).items():
        ds = [d * p ** i for d in ds for i in range(e + 1)]
    return np.array(sorted(ds), dtype=float)


def eulerPhi(n):
    """Euler totient of a positive integer.

    Example: eulerPhi(36)
    """
    k = _int(n, "n", 1)
    out = k
    for p in _factor(k):
        out = out // p * (p - 1)
    return out


def isPrimitiveRoot(g, n):
    """True if g generates the multiplicative group modulo n (n >= 2).

    Example: isPrimitiveRoot(3, 7)
    """
    mod, base = _int(n, "n", 2), _int(g, "g")
    if gcd(base, mod) != 1:
        return False
    phi = eulerPhi(mod)
    # a primitive root exists only if the group is cyclic: check order equals phi
    return all(pow(base, phi // p, mod) != 1 for p in _factor(phi)) and _cyclic(mod)


def _cyclic(n):
    if n in (2, 4):
        return True
    f = _factor(n)
    if 2 in f:
        return f[2] == 1 and len(f) == 2
    return len(f) == 1


def jacobiSymbol(a, n):
    """Jacobi symbol (a/n) for an odd positive integer n (values -1, 0, 1).

    Example: jacobiSymbol(5, 21)
    """
    top, bottom = _int(a, "a"), _int(n, "n", 1)
    if bottom % 2 == 0:
        raise ValueError("n must be odd")
    top %= bottom
    result = 1
    while top:
        while top % 2 == 0:
            top //= 2
            if bottom % 8 in (3, 5):
                result = -result
        top, bottom = bottom, top
        if top % 4 == 3 and bottom % 4 == 3:
            result = -result
        top %= bottom
    return result if bottom == 1 else 0


def powermod(a, b, m):
    """Modular power a^b mod m with integer arguments (negative b uses the modular inverse).

    Example: powermod(3, 200, 1000007)
    """
    base, exp, mod = _int(a, "a"), _int(b, "b"), _int(m, "m", 2)
    try:
        return pow(base, exp, mod)
    except ValueError:
        raise ValueError("a has no inverse modulo m") from None


def heaviside(x):
    """Unit step: 0 for x < 0, 1/2 at 0, 1 for x > 0.

    Example: heaviside([-2, 0, 3])
    """
    a = real(x, "x")
    return ret(np.where(a > 0, 1.0, np.where(a == 0, 0.5, 0.0)))


def rectangularPulse(*args):
    """Rectangular pulse: rectangularPulse(x) on (-1/2, 1/2) or rectangularPulse(a, b, x); half value at the edges.

    Example: rectangularPulse(1, 3, [0, 1, 2, 3, 4])
    """
    if len(args) == 1:
        lo, hi, x = -0.5, 0.5, real(args[0], "x")
    elif len(args) == 3:
        lo, hi, x = scalar(args[0], "a"), scalar(args[1], "b"), real(args[2], "x")
        if lo >= hi:
            raise ValueError("a must be smaller than b")
    else:
        raise ValueError("Use rectangularPulse(x) or rectangularPulse(a, b, x)")
    return ret(np.where((x > lo) & (x < hi), 1.0, np.where((x == lo) | (x == hi), 0.5, 0.0)))


def triangularPulse(*args):
    """Triangular pulse: triangularPulse(x) on [-1, 1], (a, c, x) symmetric, or (a, b, c, x) with apex at b.

    Example: triangularPulse(0, 1, 3, [0, 0.5, 1, 2, 3])
    """
    if len(args) == 1:
        a, b, c, x = -1.0, 0.0, 1.0, real(args[0], "x")
    elif len(args) == 3:
        a, c, x = scalar(args[0], "a"), scalar(args[1], "c"), real(args[2], "x")
        b = (a + c) / 2
    elif len(args) == 4:
        a, b, c, x = (scalar(args[0], "a"), scalar(args[1], "b"), scalar(args[2], "c"), real(args[3], "x"))
    else:
        raise ValueError("Use triangularPulse(x), (a, c, x) or (a, b, c, x)")
    if not a < b < c and not (a < c and len(args) == 3):
        raise ValueError("Breakpoints must satisfy a < b < c")
    rise = np.where(x <= a, 0.0, np.where(x < b, (x - a) / (b - a), 0.0))
    fall = np.where(x >= c, 0.0, np.where(x > b, (c - x) / (c - b), 0.0))
    return ret(rise + fall + np.where(x == b, 1.0, 0.0))


def kroneckerDelta(m, n=None):
    """Kronecker delta: 1 where m equals n (or where m is zero when n is omitted).

    Example: kroneckerDelta([1, 2, 3], 2)
    """
    a = real(m, "m")
    b = 0.0 if n is None else real(n, "n")
    a, b = np.broadcast_arrays(a, b)
    return ret((a == b).astype(float))


def frac(x):
    """Fractional part x - floor(x) (always in [0, 1)).

    Example: frac([1.25, -1.25, 3])
    """
    a = real(x, "x")
    return ret(a - np.floor(a))


def bernsteinMatrix(n, t):
    """Bernstein basis matrix: one row per t, columns k = 0..n of C(n,k) t^k (1-t)^(n-k).

    Example: bernsteinMatrix(3, [0, 0.5, 1])
    """
    k = _int(n, "n", 0)
    ts = np.atleast_1d(real(t, "t")).reshape(-1)
    return np.array([[comb(k, j) * x ** j * (1 - x) ** (k - j) for j in range(k + 1)] for x in ts])


def numeric_number_m32_functions():
    return (fibonacci, nextprime, prevprime, nthprime, divisors, eulerPhi, isPrimitiveRoot, jacobiSymbol,
            powermod, heaviside, rectangularPulse, triangularPulse, kroneckerDelta, frac, bernsteinMatrix)
