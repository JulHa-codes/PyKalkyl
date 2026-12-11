"""Prime factors, primality, and scalar and vector combinations."""

from itertools import combinations
from math import comb, gcd, isqrt

import numpy as np


_PRIME_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _integers(value, *, nonnegative=True):
    result = np.asarray(value)
    if result.dtype.kind not in "uif":
        raise ValueError("Real integer values in the 64-bit range is required")
    if result.dtype.kind == "f":
        checked = result.astype(np.result_type(result.dtype, np.float64), copy=False)
        if np.any(~np.isfinite(checked) | (checked != np.trunc(checked))
                  | (checked < -(2.0**63)) | (checked >= 2.0**64)):
            raise ValueError("Real integer values in the 64-bit range is required")
    if nonnegative and np.any(result < 0):
        raise ValueError("Nonnegative integers is required")
    return result


def _scalar_integer(value, *, nonnegative=True):
    result = _integers(value, nonnegative=nonnegative)
    if result.size != 1:
        raise ValueError("Integer scalar is required")
    return int(result.item()), result.dtype


def _is_prime(n):
    if n <= _PRIME_BASES[-1]:
        return n in _PRIME_BASES
    if any(n % p == 0 for p in _PRIME_BASES):
        return False

    # The first twelve prime bases suffice for all 64-bit integers.
    # Sorenson and Webster, Math. Comp. 86 (2017), DOI 10.1090/mcom/3134.
    odd = n - 1
    shifts = (odd & -odd).bit_length() - 1
    odd >>= shifts
    for base in _PRIME_BASES:
        value = pow(base, odd, n)
        if value in (1, n - 1):
            continue
        for _ in range(shifts - 1):
            value = value * value % n
            if value == n - 1:
                break
        else:
            return False
    return True


def _divisor(n):
    for p in _PRIME_BASES:
        if n % p == 0:
            return p
    # Pollard's rho finds a divisor of a large composite without a sieve.
    for offset in range(1, 9):
        slow = fast = 2
        for _ in range(100_000):
            slow = (slow * slow + offset) % n
            fast = (fast * fast + offset) % n
            fast = (fast * fast + offset) % n
            divisor = gcd(abs(slow - fast), n)
            if 1 < divisor < n:
                return divisor
            if divisor == n:
                break
    for p in range(41, isqrt(n) + 1, 2):
        if n % p == 0:
            return p
    raise ArithmeticError("Failed to find a divisor of a composite integer")


def factor(n):
    """Return the sorted prime factors of a nonnegative 64-bit integer.

    The input's dtype is preserved. Inputs zero and one return a vector
    containing the respective value.

    Example: factor(200)
    """
    number, dtype = _scalar_integer(n)
    if number < 2:
        return np.array([number], dtype=dtype)

    pending = [number]
    factors = []
    while pending:
        number = pending.pop()
        if _is_prime(number):
            factors.append(number)
        else:
            divisor = _divisor(number)
            pending.extend((divisor, number // divisor))
    return np.array(sorted(factors), dtype=dtype)


def primes(n):
    """Return the row vector of primes less than or equal to integer n.

    The input's dtype is preserved.

    Example: primes(25)
    """
    limit, dtype = _scalar_integer(n, nonnegative=False)
    if limit < 2:
        return np.empty(0, dtype=dtype)

    # Index zero is 3, and the sieve stores only odd candidates.
    candidates = np.ones((limit - 1) // 2, dtype=bool)
    for p in range(3, isqrt(limit) + 1, 2):
        if candidates[(p - 3) // 2]:
            candidates[(p * p - 3) // 2::p] = False
    rest = np.flatnonzero(candidates)
    result = np.empty(rest.size + 1, dtype=dtype)
    result[0] = 2
    result[1:] = 2 * rest + 3
    return result


def isprime(x):
    """Test each nonnegative 64-bit integer for primality.

    Return a boolean result of the same shape as x.

    Example: isprime([2, 3, 0, 6, 10])
    """
    values = _integers(x)
    flags = np.fromiter((_is_prime(int(value)) for value in values.flat), bool, count=values.size)
    return flags.reshape(values.shape)[()]


def _binomial(n, k, count, selection):
    size, n_dtype = _scalar_integer(n)
    if count > size:
        raise ValueError("Choose size cannot exceed a scalar population")
    coefficient = comb(size, count)

    if type(n) is int and type(k) is int:
        return coefficient
    n_dtype = np.dtype("float64") if type(n) is int else n_dtype
    k_dtype = np.dtype("float64") if type(k) is int else selection
    double = np.dtype("float64")
    if n_dtype != k_dtype and double not in (n_dtype, k_dtype):
        raise ValueError("Scalar inputs must have matching dtypes or a double operand")
    result_dtype = k_dtype if n_dtype == double else n_dtype
    if result_dtype.kind in "ui":
        return result_dtype.type(min(coefficient, np.iinfo(result_dtype).max))
    if coefficient > int(np.finfo(result_dtype).max):
        return result_dtype.type(np.inf)
    return result_dtype.type(coefficient)


def nchoosek(n_or_v, k):
    """Return a binomial coefficient or the rows of k-element vector combinations.

    Scalar Python integer inputs return an exact Python integer. Vector
    combinations preserve input element order and dtype.

    Example: nchoosek([2, 4, 6, 8], 2)
    """
    count, k_dtype = _scalar_integer(k)
    values = np.asarray(list(n_or_v) if isinstance(n_or_v, str) else n_or_v)
    if values.size == 1 and values.dtype.kind in "uif":
        return _binomial(n_or_v, k, count, k_dtype)
    if (values.ndim not in (1, 2) or (values.ndim == 2 and 1 not in values.shape)
            or values.dtype.kind not in "buifcSU"):
        raise ValueError("Scalar count or a row or column vector of choices is required")

    rows = comb(values.size, count)
    if rows == 0 or count == 0:
        return np.empty((rows, count), dtype=values.dtype)
    dtype = np.dtype((values.dtype, count))
    return np.fromiter(combinations(values.reshape(-1), count), dtype, count=rows)
