"""Binary Hamming and cyclic block codes and syndrome decoding tables."""

from collections import deque

import numpy as np

from .catalog import _integer
from .communications_crc import _bits, _polynomial
from .signal import _vector


_PRIMITIVE = {2: 0b111, 3: 0b1011, 4: 0b10011, 5: 0b100101, 6: 0b1000011,
              7: 0b10000011, 8: 0b100011101, 9: 0b1000010001, 10: 0b10000001001}


def _output_count(values, nargout):
    count = _integer(nargout, 1, "Output count")
    if count > len(values):
        raise ValueError("More outputs were requested than this command returns")
    return values[0] if count == 1 else values[:count]


def _bitrow(value, width):
    return [(value >> index) & 1 for index in range(width)]


def _polynomial_bits(values):
    if isinstance(values, str):
        spelling = values.lower().strip()
        if not spelling.startswith("0x"):
            spelling = spelling.replace("x", "z").replace("d", "z")
        return sum(1 << term for term in _polynomial(spelling))
    a = _bits(_vector(values, "Polynomial"), "Polynomial")
    if a.size < 2 or a[0] != 1 or a[-1] != 1:
        raise ValueError("Give an ascending binary polynomial with nonzero first and last coefficients")
    return sum(int(bit) << index for index, bit in enumerate(a))


def hammgen(m, poly=None, *, nargout=1):
    """Construct a Hamming parity-check matrix with code length 2**m - 1.

    Use m from 2 through 10 and optionally a primitive binary polynomial
    in ascending coefficient order or symbolic form. Outputs after H are G, n, k.

    Example: h, g, n, k = hammgen(3, nargout=4)
    """
    width = _integer(m, 2, "Polynomial degree")
    if width not in _PRIMITIVE:
        raise ValueError("Hamming codes support degrees 2 through 10")
    polynomial = _PRIMITIVE[width] if poly is None else _polynomial_bits(poly)
    if polynomial.bit_length() != width + 1:
        raise ValueError("The polynomial degree must match m")
    n = (1 << width) - 1
    powers = np.empty(n, dtype=np.int64)
    value = 1
    for index in range(n):
        powers[index] = value
        value <<= 1
        if value > n:
            value ^= polynomial
    if value != 1 or np.unique(powers).size != n:
        raise ValueError("The polynomial is not primitive over GF(2)")
    h = ((powers >> np.arange(width)[:, None]) & 1).astype(float)
    k = n - width
    return _output_count((h, gen2par(h), n, k), nargout)


def gen2par(g):
    """Convert a standard-form generator to a parity-check matrix or conversely.

    The input must have an identity block at the left or right edge.

    Example: g = gen2par(hammgen(3))
    """
    a = _bits(g, "Code matrix")
    if a.ndim != 2 or not 0 < a.shape[0] < a.shape[1]:
        raise ValueError("Supply a binary matrix with more columns than rows")
    rows, columns = a.shape
    identity = np.eye(rows)
    other = np.eye(columns - rows)
    if np.array_equal(a[:, :rows], identity):
        return np.column_stack((a[:, rows:].T, other))
    if np.array_equal(a[:, -rows:], identity):
        return np.column_stack((other, a[:, :-rows].T))
    raise ValueError("The binary matrix must contain a standard-form identity block")


def syndtable(h):
    """Return minimum-weight correction rows indexed by an MSB-first syndrome.

    Supports full-row-rank binary parity-check matrices with up to 16 rows.

    Example: t = syndtable(hammgen(3))
    """
    a = _bits(h, "Parity-check matrix")
    if a.ndim != 2 or not 0 < a.shape[0] <= min(a.shape[1], 16):
        raise ValueError("Supply a parity-check matrix with up to 16 independent rows")
    checks, n = a.shape
    columns = (1 << np.arange(checks - 1, -1, -1)) @ a.astype(np.int64)
    size = 1 << checks
    if size * n > 20_000_000:
        raise ValueError("The requested decoding table exceeds 20 million entries")
    previous = np.full(size, -1, dtype=np.int64)
    bit = np.full(size, -1, dtype=np.int64)
    previous[0] = 0
    queue = deque([0])
    # Breadth-first search finds one minimum-weight leader for each coset.
    # Earlier column indices win discovery ties.
    while queue:
        position = queue.popleft()
        for index, column in enumerate(columns):
            neighbor = int(position ^ column)
            if previous[neighbor] < 0:
                previous[neighbor], bit[neighbor] = position, index
                queue.append(neighbor)
    if np.any(previous < 0):
        raise ValueError("The parity-check matrix must have full row rank over GF(2)")
    result = np.zeros((size, n), dtype=float)
    for row in range(1, size):
        current = row
        while current:
            result[row, bit[current]] = 1
            current = previous[current]
    return result


def _remainder(dividend, divisor):
    length = divisor.bit_length()
    while dividend.bit_length() >= length:
        dividend ^= divisor << (dividend.bit_length() - length)
    return dividend


def cyclpoly(n, k, opt=None):
    """Find ascending generator coefficients for a binary cyclic code.

    Supports generator degrees up to 18. Select 'all', 'min', 'max', or
    a target Hamming weight. A search without a match yields an empty array.

    Example: p = cyclpoly(7, 4)
    """
    length, message = _integer(n, 2, "Code length"), _integer(k, 1, "Message length")
    degree = length - message
    if not 1 <= degree <= 18 or length > 1024:
        raise ValueError("Use a generator degree 1 through 18 and a code length up to 1024")
    weight = None if opt is None or isinstance(opt, str) else _integer(opt, 1, "Hamming weight")
    if isinstance(opt, str) and opt not in ("all", "min", "max"):
        raise ValueError("Select 'all', 'min', 'max' or a Hamming weight")
    base = (1 << length) | 1
    polynomials = []
    for pattern in range((1 << degree) + 1, 1 << (degree + 1), 2):
        polynomial = int(f"{pattern:b}"[::-1], 2)
        if (weight is None or weight == polynomial.bit_count()) and not _remainder(base, polynomial):
            if opt is None:
                return np.array(_bitrow(polynomial, degree + 1), dtype=float)
            polynomials.append(polynomial)
    if not polynomials:
        return np.empty((0, degree + 1))
    if opt in ("min", "max"):
        operation = min if opt == "min" else max
        return np.array(_bitrow(operation(polynomials, key=int.bit_count), degree + 1), dtype=float)
    return np.array([_bitrow(p, degree + 1) for p in polynomials], dtype=float)


def cyclgen(n, p, opt="system", *, nargout=1):
    """Build binary cyclic-code matrices from an ascending generator polynomial.

    The default systematic matrices place the parity-check identity at the
    left. Use 'nonsys' for translated generator and check polynomial rows.
    Request up to three outputs H, G, K.

    Example: h, g, k = cyclgen(7, cyclpoly(7, 4), nargout=3)
    """
    length, polynomial = _integer(n, 2, "Code length"), _polynomial_bits(p)
    degree = polynomial.bit_length() - 1
    message = length - degree
    if message < 1 or length > 1024 or _remainder((1 << length) | 1, polynomial):
        raise ValueError("Use a proper factor of x**n - 1 and code length up to 1024")
    if opt in ("system", "systematic"):
        parity = [_bitrow(_remainder(1 << power, polynomial), degree) for power in range(degree, length)]
        generator = np.column_stack((parity, np.eye(message)))
        check = gen2par(generator)
    elif opt in ("nonsys", "nonsystematic"):
        generator = np.array([_bitrow(polynomial << offset, length) for offset in range(message)], dtype=float)
        dividend, quotient = (1 << length) | 1, 0
        for shift in range(message, -1, -1):
            if dividend & (1 << (degree + shift)):
                quotient |= 1 << shift
                dividend ^= polynomial << shift
        reciprocal = sum(bit << index for index, bit in enumerate(_bitrow(quotient, message + 1)[::-1]))
        check = np.array([_bitrow(reciprocal << offset, length) for offset in range(degree)], dtype=float)
    else:
        raise ValueError("Select systematic or nonsystematic code matrices")
    return _output_count((check, generator, message), nargout)
