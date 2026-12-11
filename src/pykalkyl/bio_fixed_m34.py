"""Fixed-point number formats as plain dicts: quantisation, bounds, stored integers, rounding statistics, and
CORDIC based inverse sine/cosine and sigmoid (M34).

A format is a dict with the keys Signedness ('Signed'/'Unsigned'), WordLength, FractionLength, RoundingMethod
and OverflowAction, as produced by numerictype; the value of a stored integer q is q * 2**(-FractionLength).
"""

import math

import numpy as np

from .bio_fixed_m32 import _gain, _iters, _real, _ret, cordicsinhcosh

_ROUNDING = {"nearest": "Nearest", "round": "Round", "convergent": "Convergent", "floor": "Floor",
             "ceiling": "Ceiling", "ceil": "Ceiling", "zero": "Zero", "fix": "Zero"}
_OVERFLOW = {"saturate": "Saturate", "wrap": "Wrap"}


def _flag(signed):
    if isinstance(signed, str):
        key = signed.lower()
        if key in ("signed", "true", "1"):
            return True
        if key in ("unsigned", "false", "0"):
            return False
        raise ValueError("Signedness must be 'Signed' or 'Unsigned'")
    if isinstance(signed, (bool, np.bool_, int, np.integer)) and int(signed) in (0, 1):
        return bool(signed)
    raise ValueError("The signed flag must be true/false (or 'Signed'/'Unsigned')")


def _word(wordlength, fractionlength):
    for label, v in (("WordLength", wordlength), ("FractionLength", fractionlength)):
        if isinstance(v, (bool, np.bool_)) or int(v) != v:
            raise ValueError(f"{label} must be an integer")
    if not 1 <= wordlength <= 62:
        raise ValueError("WordLength must be an integer from 1 to 62")
    return int(wordlength), int(fractionlength)


def numerictype(signed=True, wordlength=16, fractionlength=15, *, RoundingMethod="Nearest",
                OverflowAction="Saturate"):
    """Describe a fixed-point format as a dict.

    RoundingMethod is Nearest (ties up), Round (ties away from zero), Convergent (ties to even), Floor,
    Ceiling or Zero; OverflowAction is Saturate or Wrap. WordLength is 1 to 62 bits, FractionLength may be any integer.

    Example: numerictype(True, 16, 12)
    """
    w, f = _word(wordlength, fractionlength)
    rounding = _ROUNDING.get(str(RoundingMethod).lower())
    overflow = _OVERFLOW.get(str(OverflowAction).lower())
    if rounding is None:
        raise ValueError("RoundingMethod must be Nearest, Round, Convergent, Floor, Ceiling or Zero")
    if overflow is None:
        raise ValueError("OverflowAction must be Saturate or Wrap")
    return {"Signedness": "Signed" if _flag(signed) else "Unsigned", "WordLength": w, "FractionLength": f,
            "RoundingMethod": rounding, "OverflowAction": overflow}


def _fmt(t):
    if isinstance(t, dict):
        if not {"Signedness", "WordLength", "FractionLength"} <= set(t):
            raise ValueError("Format dict needs Signedness, WordLength and FractionLength")
        full = numerictype(t["Signedness"], t["WordLength"], t["FractionLength"],
                           RoundingMethod=t.get("RoundingMethod", "Nearest"),
                           OverflowAction=t.get("OverflowAction", "Saturate"))
        return full
    raise ValueError("The format must be a dict made by numerictype")


def _round(scaled, method):
    if method == "Floor":
        return np.floor(scaled)
    if method == "Ceiling":
        return np.ceil(scaled)
    if method == "Zero":
        return np.trunc(scaled)
    if method == "Convergent":
        return np.rint(scaled)
    if method == "Round":
        return np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    return np.floor(scaled + 0.5)


def _stored(x, t, label="x"):
    a = _real(x, label)
    w, f = t["WordLength"], t["FractionLength"]
    signed = t["Signedness"] == "Signed"
    q = _round(a * 2.0 ** f, t["RoundingMethod"])
    lo, hi = (-(2.0 ** (w - 1)), 2.0 ** (w - 1) - 1) if signed else (0.0, 2.0 ** w - 1)
    if t["OverflowAction"] == "Saturate":
        q = np.clip(q, lo, hi)
    else:
        span = 2.0 ** w
        q = np.mod(q - lo, span) + lo
    return q.astype(np.int64)


def _value(q, t):
    return q.astype(float) * 2.0 ** (-t["FractionLength"])


def quantizenumeric(x, signed, wordlength, fractionlength, roundmode="floor", overflowmode="saturate"):
    """Round real numbers to a fixed-point grid and return them as real numbers.

    roundmode: nearest, round, convergent, floor, ceiling, zero; overflowmode: saturate or wrap.

    Example: quantizenumeric([0.3, -0.7, 1.9], True, 8, 4, "nearest")
    """
    t = numerictype(signed, wordlength, fractionlength, RoundingMethod=roundmode, OverflowAction=overflowmode)
    return _ret(_value(_stored(x, t), t))


def upperbound(T):
    """Largest value representable in a format.

    Example: upperbound(numerictype(True, 8, 4))
    """
    t = _fmt(T)
    top = 2 ** (t["WordLength"] - 1) - 1 if t["Signedness"] == "Signed" else 2 ** t["WordLength"] - 1
    return float(top * 2.0 ** (-t["FractionLength"]))


def lowerbound(T):
    """Smallest value representable in a format.

    Example: lowerbound(numerictype(True, 8, 4))
    """
    t = _fmt(T)
    bottom = -(2 ** (t["WordLength"] - 1)) if t["Signedness"] == "Signed" else 0
    return float(bottom * 2.0 ** (-t["FractionLength"]))


def lsb(T):
    """Weight of the least significant bit, 2**(-FractionLength).

    Example: lsb(numerictype(True, 8, 4))
    """
    return float(2.0 ** (-_fmt(T)["FractionLength"]))


def storedInteger(x, T):
    """Stored integer of the values after rounding and overflow handling in the given format.

    Example: storedInteger([0.3, -0.7], numerictype(True, 8, 4))
    """
    return _ret(_stored(x, _fmt(T)))


def storedIntegerToDouble(q, T):
    """Real values represented by stored integers in a format (q * 2**(-FractionLength)).

    Example: storedIntegerToDouble([5, -11], numerictype(True, 8, 4))
    """
    t = _fmt(T)
    a = np.asarray(q)
    if a.dtype.kind not in "biuf" or np.any(a != np.round(a)):
        raise ValueError("q must contain integers")
    a = a.astype(np.int64)
    lo = lowerbound(t) / lsb(t)
    hi = upperbound(t) / lsb(t)
    if np.any(a < lo) or np.any(a > hi):
        raise ValueError("A stored integer does not fit the format")
    return _ret(_value(a, t))


def mpy(T, a, b):
    """Product of two real arrays rounded and range-limited into a format (the exact product is formed first).

    Example: mpy(numerictype(True, 8, 4), 1.5, -2.25)
    """
    t = _fmt(T)
    return _ret(_value(_stored(_real(a, "a") * _real(b, "b"), t), t))


def divide(T, a, b):
    """Quotient a/b rounded and range-limited into a format.

    Example: divide(numerictype(True, 8, 4), 1, 3)
    """
    t = _fmt(T)
    d = _real(b, "b")
    if np.any(d == 0):
        raise ValueError("The divisor must be nonzero")
    return _ret(_value(_stored(_real(a, "a") / d, t), t))


def half(x):
    """Round real numbers to the nearest half-precision (16-bit) floating-point value; large values become infinite.

    Example: half([0.1, 65504, 1e-8])
    """
    a = _real(x, "x")
    with np.errstate(over="ignore"):
        return _ret(a.astype(np.float16).astype(float))


def errmean(T):
    """Mean rounding error of a format for inputs spread evenly over the grid cell: 0 for Nearest, Round,
    Convergent; -lsb/2 for Floor; +lsb/2 for Ceiling; 0 for Zero on signed formats and -lsb/2 on unsigned ones.

    Example: errmean(numerictype(True, 8, 4, RoundingMethod="Floor"))
    """
    t = _fmt(T)
    q = 2.0 ** (-t["FractionLength"])
    m = t["RoundingMethod"]
    if m == "Floor":
        return -q / 2
    if m == "Ceiling":
        return q / 2
    if m == "Zero":
        return 0.0 if t["Signedness"] == "Signed" else -q / 2
    return 0.0


def errvar(T):
    """Variance of the rounding error for inputs spread evenly over the grid cell: lsb**2/12, or lsb**2/3 for Zero rounding on signed formats.

    Example: errvar(numerictype(True, 8, 4))
    """
    t = _fmt(T)
    q = 2.0 ** (-t["FractionLength"])
    return q * q / 3.0 if (t["RoundingMethod"] == "Zero" and t["Signedness"] == "Signed") else q * q / 12.0


def errpdf(T, x):
    """Probability density of the rounding error at the points x (uniform over the error's support).

    Support: (-lsb/2, lsb/2] for Nearest-type, (-lsb, 0] for Floor, [0, lsb) for Ceiling, (-lsb, lsb) for Zero on signed formats and (-lsb, 0] on unsigned ones.

    Example: errpdf(numerictype(True, 8, 4), [-0.01, 0, 0.5])
    """
    t = _fmt(T)
    q = 2.0 ** (-t["FractionLength"])
    pts = _real(x, "x")
    m = t["RoundingMethod"]
    if m == "Floor" or (m == "Zero" and t["Signedness"] == "Unsigned"):
        lo, hi = -q, 0.0
    elif m == "Ceiling":
        lo, hi = 0.0, q
    elif m == "Zero":
        lo, hi = -q, q
    else:
        lo, hi = -q / 2, q / 2
    inside = (pts > lo) & (pts <= hi) if m != "Ceiling" else (pts >= lo) & (pts < hi)
    return _ret(np.where(inside, 1.0 / (hi - lo), 0.0))


def _asin_core(x, n):
    """Rotation-mode CORDIC: angle (|x| <= 1/sqrt(2)) whose sine is x; vector pre-scaled by the inverse gain."""
    c, s, z = np.full_like(x, 1.0 / _gain(n)), np.zeros_like(x), np.zeros_like(x)
    norm = 1.0 / _gain(n)  # length of the iterate; grows by sqrt(1 + 4**-i) per step
    for i in range(n):
        d = np.where(s < x * norm, 1.0, -1.0)
        c, s = c - d * s * 2.0 ** -i, s + d * c * 2.0 ** -i
        z = z + d * math.atan(2.0 ** -i)
        norm *= math.sqrt(1.0 + 4.0 ** -i)
    return z


def cordicasin(x, niters=None):
    """Inverse sine by CORDIC rotation steered by the sine of the running angle (|x| <= 1).

    Magnitudes above 1/sqrt(2) use asin(x) = pi/2 - asin(sqrt(1 - x**2)) with an ordinary square root. Default 52 iterations.

    Example: cordicasin(0.5, 30)
    """
    n = _iters(niters)
    a = _real(x, "x")
    if np.any(np.abs(a) > 1):
        raise ValueError("x must lie in [-1, 1]")
    big = np.abs(a) > 1 / math.sqrt(2)
    small = np.where(big, np.sqrt((1 - np.abs(a)) * (1 + np.abs(a))), a)
    angle = _asin_core(small, n)
    return _ret(np.where(big, np.sign(a) * (math.pi / 2 - angle), angle))


def cordicacos(x, niters=None):
    """Inverse cosine by CORDIC as pi/2 - asin(x) (|x| <= 1). Default 52 iterations.

    Example: cordicacos(0.5, 30)
    """
    a = _real(x, "x")
    if np.any(np.abs(a) > 1):
        raise ValueError("x must lie in [-1, 1]")
    return _ret(math.pi / 2 - np.asarray(cordicasin(a, niters)))


def cordicsigmoid(x, niters=None):
    """Logistic function 1/(1+exp(-x)) with exp built from hyperbolic CORDIC: x is split as k*ln2 + r with
    |r| <= ln2/2, exp(r) = cosh(r) + sinh(r), and 2**k is applied exactly. Default 52 iterations.

    Example: cordicsigmoid([-3, 0, 2.5], 30)
    """
    a = _real(x, "x")
    t = -a
    k = np.rint(t / math.log(2.0))
    r = t - k * math.log(2.0)
    sh, ch = cordicsinhcosh(r, niters)
    with np.errstate(over="ignore"):
        e = np.ldexp(np.asarray(sh) + np.asarray(ch), np.clip(k, -1100, 1100).astype(int))
    return _ret(1.0 / (1.0 + e))


def numeric_bio_fixed_m34_functions():
    return (numerictype, quantizenumeric, upperbound, lowerbound, lsb, storedInteger, storedIntegerToDouble,
            mpy, divide, half, errmean, errvar, errpdf, cordicasin, cordicacos, cordicsigmoid)
