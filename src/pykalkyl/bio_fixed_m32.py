"""Integer bit operations, rounding divisions, quantisation and CORDIC iterations (fixed-point helpers, M32).

Plain integers carry no word length, so the bit operations take it as an argument.
"""

import math

import numpy as np


def _ints(value, label="Input"):
    a = np.asarray(value)
    if a.dtype.kind not in "biu" and not (a.dtype.kind == "f" and np.all(np.isfinite(a)) and np.all(a == np.round(a))):
        raise ValueError(f"{label} must contain integers")
    return a.astype(np.int64)


def _real(value, label="Input"):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must contain finite real numbers")
    return a.astype(float)


def _ret(a):
    a = np.asarray(a)
    return a.item() if a.ndim == 0 else a


def _width(wordlength, *arrays):
    if wordlength is None:
        m = max(int(np.max(np.abs(a))) if a.size else 0 for a in arrays)
        neg = any(np.any(a < 0) for a in arrays)
        for w in (8, 16, 32, 64):
            if (m < 2 ** (w - 1)) if neg else (m < 2 ** w):
                return w
        raise ValueError("Value does not fit in 64 bits")
    if isinstance(wordlength, (bool, np.bool_)) or int(wordlength) != wordlength or not 1 <= wordlength <= 62:
        raise ValueError("WordLength must be an integer from 1 to 62")
    return int(wordlength)


def _to_bits(a, w):
    return np.mod(a, 1 << w)


def _from_bits(b, w, signed):
    if signed:
        return np.where(b >= (1 << (w - 1)), b - (1 << w), b)
    return b


def _check_fit(a, w, signed):
    lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if signed else (0, (1 << w) - 1)
    if np.any((a < lo) | (a > hi)):
        raise ValueError(f"Value does not fit in {w} bits ({'signed' if signed else 'unsigned'})")


def _prep(a, WordLength, Signed, label="a"):
    x = _ints(a, label)
    signed = bool(np.any(x < 0)) if Signed is None else bool(Signed)
    w = _width(WordLength, x)
    _check_fit(x, w, signed)
    return x, w, signed


def _idx(k, w, label):
    if isinstance(k, (bool, np.bool_)) or int(k) != k or not 1 <= k <= w:
        raise ValueError(f"{label} must be an integer from 1 to the word length ({w})")
    return int(k)


def bitconcat(values, wordlengths):
    """Concatenate unsigned integers, first value in the high bits, using one bit width per value.

    Example: bitconcat([5, 3], [4, 2])
    """
    v = _ints(values, "Values").reshape(-1)
    w = _ints(wordlengths, "Word lengths").reshape(-1)
    if v.size != w.size or v.size == 0 or np.any(w < 1) or np.sum(w) > 62:
        raise ValueError("Need matching values and positive widths totalling at most 62 bits")
    out = 0
    for x, b in zip(v.tolist(), w.tolist()):
        if x < 0 or x >= (1 << b):
            raise ValueError("Each value must be unsigned and fit its width")
        out = (out << b) | x
    return int(out)


def bitreplicate(a, n, *, WordLength=None):
    """Repeat the bit pattern of an unsigned integer n times (concatenated).

    Example: bitreplicate(5, 3, WordLength=4)
    """
    x, w, _ = _prep(a, WordLength, False)
    if isinstance(n, (bool, np.bool_)) or int(n) != n or n < 1 or w * n > 62:
        raise ValueError("n must be a positive integer with word length times n at most 62")
    out = np.zeros_like(x)
    for _ in range(int(n)):
        out = (out << w) | x
    return _ret(out)


def _rot(a, k, WordLength, Signed, left):
    x, w, signed = _prep(a, WordLength, Signed)
    if isinstance(k, (bool, np.bool_)) or int(k) != k or k < 0:
        raise ValueError("Rotation count must be a non-negative integer")
    k = int(k) % w
    b = _to_bits(x, w)
    if not left:
        k = (w - k) % w
    r = ((b << k) | (b >> (w - k))) & ((1 << w) - 1) if k else b
    return _ret(_from_bits(r, w, signed))


def bitrol(a, k, *, WordLength=None, Signed=None):
    """Rotate the bits of an integer left by k places within the word length (default smallest of 8/16/32/64 bits).

    Example: bitrol(129, 1, WordLength=8)
    """
    return _rot(a, k, WordLength, Signed, True)


def bitror(a, k, *, WordLength=None, Signed=None):
    """Rotate the bits of an integer right by k places within the word length.

    Example: bitror(129, 1, WordLength=8)
    """
    return _rot(a, k, WordLength, Signed, False)


def bitsliceget(a, lidx=None, ridx=1, *, WordLength=None):
    """Unsigned integer value of bits lidx down to ridx (bit 1 is the least significant); defaults give the whole word.

    Example: bitsliceget(85, 6, WordLength=8)
    """
    x = _ints(a, "a")
    w = _width(WordLength, x)
    _check_fit(x, w, bool(np.any(x < 0)))
    hi = w if lidx is None else _idx(lidx, w, "lidx")
    lo = _idx(ridx, w, "ridx")
    if hi < lo:
        raise ValueError("lidx must not be smaller than ridx")
    return _ret((_to_bits(x, w) >> (lo - 1)) & ((1 << (hi - lo + 1)) - 1))


def _reduce(a, lidx, ridx, WordLength, op):
    x = _ints(a, "a")
    w = _width(WordLength, x)
    _check_fit(x, w, bool(np.any(x < 0)))
    hi = w if lidx is None else _idx(lidx, w, "lidx")
    lo = _idx(ridx, w, "ridx")
    if hi < lo:
        raise ValueError("lidx must not be smaller than ridx")
    width = hi - lo + 1
    s = (_to_bits(x, w) >> (lo - 1)) & ((1 << width) - 1)
    if op == "and":
        r = s == (1 << width) - 1
    elif op == "or":
        r = s != 0
    else:
        r = np.array([bin(int(v)).count("1") & 1 for v in s.reshape(-1)]).reshape(s.shape).astype(bool)
    return _ret(r.astype(int))


def bitandreduce(a, lidx=None, ridx=1, *, WordLength=None):
    """AND of the bits lidx..ridx (1 = least significant); 1 when all selected bits are set.

    Example: bitandreduce(15, 4, 1, WordLength=8)
    """
    return _reduce(a, lidx, ridx, WordLength, "and")


def bitorreduce(a, lidx=None, ridx=1, *, WordLength=None):
    """OR of the bits lidx..ridx (1 = least significant); 1 when any selected bit is set.

    Example: bitorreduce(16, 4, 1, WordLength=8)
    """
    return _reduce(a, lidx, ridx, WordLength, "or")


def bitxorreduce(a, lidx=None, ridx=1, *, WordLength=None):
    """XOR (parity) of the bits lidx..ridx (1 = least significant).

    Example: bitxorreduce(7, 3, 1, WordLength=8)
    """
    return _reduce(a, lidx, ridx, WordLength, "xor")


def _shift(a, k, WordLength, Signed, kind, Overflow):
    x, w, signed = _prep(a, WordLength, Signed)
    if isinstance(k, (bool, np.bool_)) or int(k) != k or k < 0:
        raise ValueError("Shift count must be a non-negative integer")
    k = int(k)
    if Overflow not in ("wrap", "saturate"):
        raise ValueError("Overflow must be 'wrap' or 'saturate'")
    lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if signed else (0, (1 << w) - 1)
    if kind == "sll":
        flat = [int(v) << k for v in x.reshape(-1)]
        if Overflow == "saturate":
            vals = [min(max(v, lo), hi) for v in flat]
        else:
            vals = [int(_from_bits(np.int64(v % (1 << w)), w, signed)) for v in flat]
        r = np.array(vals, dtype=np.int64).reshape(x.shape)
    elif kind == "sra":
        r = x >> k
    else:
        r = _from_bits(_to_bits(x, w) >> k, w, signed)
    return _ret(np.asarray(r, dtype=np.int64))


def bitsll(a, k, *, WordLength=None, Signed=None, Overflow="wrap"):
    """Logical shift left by k within the word length; Overflow 'wrap' (default) or 'saturate'.

    Example: bitsll(3, 2, WordLength=8)
    """
    return _shift(a, k, WordLength, Signed, "sll", Overflow)


def bitsra(a, k, *, WordLength=None, Signed=None):
    """Arithmetic shift right by k (sign preserved, floor behaviour for negatives).

    Example: bitsra(-8, 1, WordLength=8)
    """
    return _shift(a, k, WordLength, Signed, "sra", "wrap")


def bitsrl(a, k, *, WordLength=None, Signed=None):
    """Logical shift right by k on the stored bit pattern (zeros enter at the top).

    Example: bitsrl(-8, 1, WordLength=8)
    """
    return _shift(a, k, WordLength, Signed, "srl", "wrap")


def _quantizer(q):
    v = _ints(q, "Quantizer")
    if v.shape != (2,) or v[0] < 1 or v[0] > 62 or v[1] > 62 or v[1] < -62:
        raise ValueError("Quantizer must be [wordlength fractionlength] with wordlength from 1 to 62")
    return int(v[0]), int(v[1])


def _stored(x, w, f):
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    xs = _real(x, "x") * 2.0 ** f
    return np.clip(np.floor(xs), lo, hi).astype(np.int64)


def num2int(q, x):
    """Stored integers of values for a signed fixed-point format [wordlength fractionlength] (floor, saturate).

    Example: num2int([4, 3], 0.875)
    """
    w, f = _quantizer(q)
    return _ret(_stored(x, w, f))


def num2bin(q, x):
    """Two's-complement bit strings of values for a signed fixed-point format [wordlength fractionlength] (floor, saturate).

    Example: num2bin([4, 3], [0.875, -0.5])
    """
    w, f = _quantizer(q)
    s = _stored(x, w, f)
    texts = [format(int(v) % (1 << w), f"0{w}b") for v in s.reshape(-1)]
    return texts[0] if s.ndim == 0 else texts


def bin2num(q, b):
    """Values of two's-complement bit strings in a signed fixed-point format [wordlength fractionlength].

    Example: bin2num([4, 3], ["0111", "1100"])
    """
    w, f = _quantizer(q)
    items = [b] if isinstance(b, str) else [str(v) for v in np.asarray(b).reshape(-1)]
    out = []
    for t in items:
        if len(t) != w or set(t) - set("01"):
            raise ValueError(f"Bit strings must consist of exactly {w} binary digits")
        v = int(t, 2)
        out.append((v - (1 << w) if v >= (1 << (w - 1)) else v) * 2.0 ** -f)
    return out[0] if isinstance(b, str) else np.array(out)


def _pair(a, b):
    x, y = _real(a, "a"), _real(b, "b")
    x, y = np.broadcast_arrays(x, y)
    if np.any(y == 0):
        raise ValueError("Divisor must be non-zero")
    return x, y


def ceilDiv(a, b):
    """Division rounded toward positive infinity.

    Example: ceilDiv(7, 2)
    """
    x, y = _pair(a, b)
    return _ret(np.ceil(x / y))


def floorDiv(a, b):
    """Division rounded toward negative infinity.

    Example: floorDiv(-7, 2)
    """
    x, y = _pair(a, b)
    return _ret(np.floor(x / y))


def fixDiv(a, b):
    """Division rounded toward zero.

    Example: fixDiv(-7, 2)
    """
    x, y = _pair(a, b)
    return _ret(np.trunc(x / y))


def nearestDiv(a, b):
    """Division rounded to the nearest integer, ties toward positive infinity.

    Example: nearestDiv(5, 2)
    """
    x, y = _pair(a, b)
    return _ret(np.floor(x / y + 0.5))


def nearest(x):
    """Round to nearest integer with ties toward positive infinity.

    Example: nearest([-2.5, -0.5, 0.5, 1.5, 2.4])
    """
    return _ret(np.floor(_real(x, "x") + 0.5))


def convergent(x):
    """Round to nearest integer with ties to the even neighbour (banker's rounding).

    Example: convergent([0.5, 1.5, 2.5, -0.5])
    """
    return _ret(np.round(_real(x, "x")))


def rsqrt(x):
    """Reciprocal square root, 1/sqrt(x), for positive inputs.

    Example: rsqrt([1, 4, 16])
    """
    a = _real(x, "x")
    if np.any(a <= 0):
        raise ValueError("Input must be positive")
    return _ret(1.0 / np.sqrt(a))


def fma(a, b, c):
    """Fused multiply-add a*b + c with a single rounding (computed exactly for float inputs).

    Example: fma(2, 3, 4)
    """
    x, y, z = np.broadcast_arrays(_real(a, "a"), _real(b, "b"), _real(c, "c"))
    out = np.array([float(math.fma(float(p), float(q), float(r))) if hasattr(math, "fma") else float(p * q + r)
                    for p, q, r in zip(x.reshape(-1), y.reshape(-1), z.reshape(-1))]).reshape(x.shape)
    return _ret(out)


def normalizedReciprocal(u):
    """Split 1/u into y*2^e with 0.5 < |y| <= 1; returns (y, e). Zero input gives (inf, 1).

    Example: normalizedReciprocal(10)
    """
    a = _real(u, "u")
    with np.errstate(divide="ignore"):
        r = 1.0 / a
    e = np.where(a == 0, 1, np.ceil(np.log2(np.abs(np.where(np.isfinite(r), r, 1.0)))))
    y = np.where(a == 0, np.inf, r / 2.0 ** e)
    return _ret(y), _ret(e.astype(int))


def _fmt(kind):
    k = str(kind).lower()
    table = {"half": (5, 10), "single": (8, 23), "double": (11, 52)}
    if k not in table:
        raise ValueError("Type must be 'half', 'single' or 'double'")
    return table[k]


def exponentlength(kind="double"):
    """Number of exponent bits of a floating-point format ('half', 'single', 'double').

    Example: exponentlength("single")
    """
    return _fmt(kind)[0]


def exponentbias(kind="double"):
    """Exponent bias of a floating-point format.

    Example: exponentbias("single")
    """
    return 2 ** (_fmt(kind)[0] - 1) - 1


def exponentmax(kind="double"):
    """Largest unbiased exponent of a normal number in the format.

    Example: exponentmax("double")
    """
    return 2 ** (_fmt(kind)[0] - 1) - 1


def exponentmin(kind="double"):
    """Smallest unbiased exponent of a normal number in the format.

    Example: exponentmin("half")
    """
    return 2 - 2 ** (_fmt(kind)[0] - 1)


def denormalmax(kind="double"):
    """Largest subnormal value of the format.

    Example: denormalmax("single")
    """
    e, m = _fmt(kind)
    return float((1 - 2.0 ** -m) * 2.0 ** (2 - 2 ** (e - 1)))


def denormalmin(kind="double"):
    """Smallest positive subnormal value of the format.

    Example: denormalmin("half")
    """
    e, m = _fmt(kind)
    return float(2.0 ** (2 - 2 ** (e - 1) - m))


def _iters(niters):
    if niters is None:
        return 52
    if isinstance(niters, (bool, np.bool_)) or int(niters) != niters or niters < 1:
        raise ValueError("niters must be a positive integer")
    return min(int(niters), 52)


def _gain(n):
    return float(np.prod([math.sqrt(1 + 2.0 ** (-2 * i)) for i in range(n)]))


def _rotate(theta, n):
    """Run CORDIC rotation mode on (1, 0) for angles in [-2*pi, 2*pi); returns unscaled (x, y)."""
    t = _real(theta, "theta")
    if np.any(t < -2 * math.pi) or np.any(t >= 2 * math.pi):
        raise ValueError("theta must lie in [-2*pi, 2*pi)")
    x = np.ones_like(t)
    y = np.zeros_like(t)
    z = t.copy()
    # quadrant reduction into [-pi/2, pi/2]
    flip = np.zeros(t.shape, dtype=bool)
    z = np.where(z > math.pi, z - 2 * math.pi, z)
    z = np.where(z < -math.pi, z + 2 * math.pi, z)
    flip = np.abs(z) > math.pi / 2
    z = np.where(z > math.pi / 2, z - math.pi, np.where(z < -math.pi / 2, z + math.pi, z))
    for i in range(n):
        d = np.where(z >= 0, 1.0, -1.0)
        x, y, z = x - d * y * 2.0 ** -i, y + d * x * 2.0 ** -i, z - d * math.atan(2.0 ** -i)
    return np.where(flip, -x, x), np.where(flip, -y, y)


def cordicsincos(theta, niters=None):
    """Sine and cosine by CORDIC rotation (angles in [-2*pi, 2*pi)); returns (sin, cos). Default 52 iterations.

    Example: cordicsincos(0.5, 30)
    """
    n = _iters(niters)
    x, y = _rotate(theta, n)
    g = _gain(n)
    return _ret(y / g), _ret(x / g)


def cordicsin(theta, niters=None):
    """Sine by CORDIC rotation.

    Example: cordicsin(0.5, 30)
    """
    return cordicsincos(theta, niters)[0]


def cordiccos(theta, niters=None):
    """Cosine by CORDIC rotation.

    Example: cordiccos(0.5, 30)
    """
    return cordicsincos(theta, niters)[1]


def cordiccexp(theta, niters=None):
    """cos(theta) + i sin(theta) by CORDIC rotation (complex result).

    Example: cordiccexp(0.5, 30)
    """
    s, c = cordicsincos(theta, niters)
    return _ret(np.asarray(c) + 1j * np.asarray(s))


def cordicrotate(theta, u, niters=None, ScaleOutput=True):
    """Rotate real or complex u by theta using CORDIC (equals u*exp(i*theta) when ScaleOutput is true).

    Example: cordicrotate(0.3, 1 + 1j, 30)
    """
    n = _iters(niters)
    u = np.asarray(u)
    if u.dtype.kind not in "biufc" or not np.all(np.isfinite(u)):
        raise ValueError("u must contain finite numbers")
    c, s = _rotate(theta, n)
    rot = (c + 1j * s) * u
    if ScaleOutput:
        rot = rot / _gain(n)
    return _ret(rot.real if u.dtype.kind != "c" and np.all(rot.imag == 0) else rot)


def _vector(x, y, n):
    a, b = np.broadcast_arrays(_real(x, "x"), _real(y, "y"))
    xr = np.where(a < 0, -a, a)
    yr = np.where(a < 0, -b, b)
    z = np.zeros_like(xr)
    for i in range(n):
        d = np.where(yr < 0, 1.0, -1.0)
        xr, yr, z = xr - d * yr * 2.0 ** -i, yr + d * xr * 2.0 ** -i, z - d * math.atan(2.0 ** -i)
    theta = np.where(a < 0, np.where(b >= 0, z + math.pi, z - math.pi), z)
    return theta, xr


def cordicatan2(y, x, niters=None):
    """Four-quadrant arctangent by CORDIC vectoring; arguments are (y, x).

    Example: cordicatan2(1, 1, 30)
    """
    theta, _ = _vector(x, y, _iters(niters))
    return _ret(theta)


def cordicangle(u, niters=None):
    """Angle of complex numbers by CORDIC vectoring.

    Example: cordicangle(1 + 1j, 30)
    """
    z = np.asarray(u)
    if z.dtype.kind not in "biufc" or not np.all(np.isfinite(z)):
        raise ValueError("u must contain finite numbers")
    return cordicatan2(z.imag, z.real, niters)


def cordiccart2pol(x, y, niters=None, ScaleOutput=True):
    """Polar form by CORDIC vectoring; returns (theta, rho).

    Example: cordiccart2pol(3, 4, 30)
    """
    n = _iters(niters)
    theta, r = _vector(x, y, n)
    return _ret(theta), _ret(r / _gain(n) if ScaleOutput else r)


def cordicabs(u, niters=None):
    """Magnitude of real or complex numbers by CORDIC vectoring.

    Example: cordicabs(3 + 4j, 30)
    """
    z = np.asarray(u)
    if z.dtype.kind not in "biufc" or not np.all(np.isfinite(z)):
        raise ValueError("u must contain finite numbers")
    return cordiccart2pol(z.real, z.imag, niters)[1]


def cordicpol2cart(theta, rho, niters=None):
    """Cartesian form of polar coordinates by CORDIC rotation; returns (x, y).

    Example: cordicpol2cart(0.5, 2, 30)
    """
    n = _iters(niters)
    r = _real(rho, "rho")
    c, s = _rotate(theta, n)
    g = _gain(n)
    return _ret(r * c / g), _ret(r * s / g)


def cordicsqrt(u, niters=None, ScaleOutput=True):
    """Square root by hyperbolic CORDIC vectoring (positive input, range reduced by powers of 4).

    Example: cordicsqrt(2, 30)
    """
    n = _iters(niters)
    a = _real(u, "u")
    if np.any(a <= 0):
        raise ValueError("u must be positive")
    k = np.floor(np.log2(a) / 2 + 0.5)
    m = a / 4.0 ** k  # in [0.5, 2)
    steps = []
    i = 1
    while len(steps) < n:
        steps.append(i)
        if i in (4, 13, 40):
            steps.append(i)
        i += 1
    steps = steps[:n]
    gain = float(np.prod([math.sqrt(1 - 4.0 ** -i) for i in steps]))
    x = m + 0.25
    y = m - 0.25
    for i in steps:
        d = np.where(y < 0, 1.0, -1.0)
        x, y = x + d * y * 2.0 ** -i, y + d * x * 2.0 ** -i
    root = x * (1 / gain if ScaleOutput else 1.0)
    return _ret(root * 2.0 ** k)


def _hyper(theta, n):
    t = _real(theta, "theta")
    steps = []
    i = 1
    while len(steps) < n:
        steps.append(i)
        if i in (4, 13, 40):
            steps.append(i)
        i += 1
    steps = steps[:n]
    if np.any(np.abs(t) > 1.1):
        raise ValueError("theta must satisfy |theta| <= 1.1 for hyperbolic CORDIC")
    gain = float(np.prod([math.sqrt(1 - 4.0 ** -i) for i in steps]))
    x = np.full_like(t, 1.0 / gain)
    y = np.zeros_like(t)
    z = t.copy()
    for i in steps:
        d = np.where(z >= 0, 1.0, -1.0)
        x, y, z = x + d * y * 2.0 ** -i, y + d * x * 2.0 ** -i, z - d * math.atanh(2.0 ** -i)
    return x, y


def cordicsinhcosh(theta, niters=None):
    """Hyperbolic sine and cosine by CORDIC (|theta| <= 1.1); returns (sinh, cosh).

    Example: cordicsinhcosh(0.5, 30)
    """
    x, y = _hyper(theta, _iters(niters))
    return _ret(y), _ret(x)


def cordictanh(theta, niters=None):
    """Hyperbolic tangent by CORDIC (|theta| <= 1.1).

    Example: cordictanh(0.5, 30)
    """
    x, y = _hyper(theta, _iters(niters))
    return _ret(y / x)


def numeric_bio_fixed_functions():
    return (bitconcat, bitreplicate, bitrol, bitror, bitsliceget, bitandreduce, bitorreduce, bitxorreduce, bitsll,
            bitsra, bitsrl, num2int, num2bin, bin2num, ceilDiv, floorDiv, fixDiv, nearestDiv, nearest, convergent,
            rsqrt, fma, normalizedReciprocal, exponentlength, exponentbias, exponentmax, exponentmin, denormalmax,
            denormalmin, cordicsincos, cordicsin, cordiccos, cordiccexp, cordicrotate, cordicatan2, cordicangle,
            cordiccart2pol, cordicabs, cordicpol2cart, cordicsqrt, cordicsinhcosh, cordictanh)
