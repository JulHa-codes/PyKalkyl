"""Integer-base conversion and raw IEEE 754 hexadecimal text."""

import re

import numpy as np

from .catalog import _integer
from .text_chars_m26 import _from_rows, _strings, _unit_matrix, ischar


_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_SUFFIX = re.compile(r"([su])(8|16|32|64)$", re.IGNORECASE)
_HEX_WORD = re.compile(r"[0-9A-Fa-f]{1,16}")


def _radix(n):
    base = _integer(n, 2, "Radix")
    if base > 36:
        raise ValueError("Radix must be between 2 and 36")
    return base


def _unsigned_text(text, base):
    if not text or any(c not in _DIGITS[:base] for c in text):
        raise ValueError(f"Base-{base} digits is required")
    return int(text, base)


def _literal_integer(text, base, syntax):
    text = text.strip().upper()
    suffix = None
    if syntax:
        if text.startswith("0B" if base == 2 else "0X"):
            text = text[2:]
        suffix = _SUFFIX.search(text)
        if suffix:
            text = text[:suffix.start()]
    value = _unsigned_text(text, base)
    if suffix:
        width = int(suffix[2])
        if value >= 1 << width:
            raise ValueError("The literal does not fit the indicated word width")
        if suffix[1].upper() == "S" and value >= 1 << (width - 1):
            value -= 1 << width
    return value


def _to_decimal(value, base, *, syntax=False):
    texts = _strings(value)
    result = np.fromiter((float(_literal_integer(text, base, syntax)) for text in texts.flat),
                         dtype=float, count=texts.size).reshape(texts.shape)
    return result[()]


def bin2dec(binStr):
    """Convert binary text to doubles, with optional 0b prefix and signed word suffix.

    Use s8, s16, s32, or s64 for two's-complement values.

    Example: bin2dec(['1011', '0b11111111s8'])
    """
    return _to_decimal(binStr, 2, syntax=True)


def hex2dec(hexStr):
    """Convert hexadecimal text to doubles, including prefixed and signed words.

    Example: hex2dec(['FF', '0xFFs8', '0x8000s16'])
    """
    return _to_decimal(hexStr, 16, syntax=True)


def base2dec(baseStr, n):
    """Convert unsigned base-n digits to doubles for a radix from 2 to 36.

    Example: base2dec(['7V', 'A1'], 32)
    """
    return _to_decimal(baseStr, _radix(n))


def _integer_input(value, *, floor=False):
    source = _unit_matrix(value) if ischar(value) else np.asarray(value)
    if source.dtype.kind not in "biuf":
        raise ValueError("Real integer values or character codes is required")
    if source.dtype.kind == "f":
        if not np.all(np.isfinite(source)):
            raise ValueError("All inputs must be finite")
        rounded = np.floor(source)
        if not floor and not np.array_equal(source, rounded):
            raise ValueError("This conversion requires integral input values")
        source = rounded
    return [int(item) for item in source.ravel(order="F")]


def _digits(value, base):
    parts = []
    while value:
        value, digit = divmod(value, base)
        parts.append(_DIGITS[digit])
    return "".join(reversed(parts)) if parts else "0"


def _from_decimal(value, base, min_digits, *, syntax=False, floor=False):
    minimum = _integer(min_digits, 0, "Minimum digit count")
    integers = _integer_input(value, floor=floor)
    if syntax:
        if any(item < -(1 << 63) or item >= 1 << 64 for item in integers):
            raise ValueError("Values must fit signed or unsigned 64-bit storage")
    elif any(item < 0 or item > 2**53 for item in integers):
        raise ValueError("Unsigned values must be between zero and flintmax")
    rows = []
    for item in integers:
        if item < 0:
            bits = next(width for width in (8, 16, 32, 64) if item >= -(1 << (width - 1)))
            item = item + (1 << bits)
        rows.append(_digits(item, base))
    width = max(minimum, max(map(len, rows), default=int(minimum == 0)))
    return _from_rows([row.rjust(width, _DIGITS[base - 1] if item < 0 else "0")
                       for row, item in zip(rows, integers)], width)


def dec2bin(d, minDigits=0):
    """Format binary digits in rows, with optional padding and signed two's complement.

    Fractional input rounds down. Negative rows are sign-extended as needed.

    Example: dec2bin([-17, 6, 19], 10)
    """
    return _from_decimal(d, 2, minDigits, syntax=True, floor=True)


def dec2hex(d, minDigits=0):
    """Format integral values as uppercase hexadecimal rows, including two's complement.

    Example: dec2hex([-129, 9, 255], 6)
    """
    return _from_decimal(d, 16, minDigits, syntax=True)


def dec2base(d, n, minDigits=0):
    """Format unsigned values as equal-width uppercase digit rows in base n.

    Example: dec2base([31, 32, 1023], 32, 3)
    """
    return _from_decimal(d, _radix(n), minDigits)


def _hex_double_word(text):
    text = text.strip()
    if not _HEX_WORD.fullmatch(text):
        raise ValueError("Supply one to sixteen hexadecimal digits per double")
    return int(text.ljust(16, "0"), 16)


def hex2num(hexStr):
    """Reinterpret hexadecimal IEEE 754 bits as doubles, right-padding short words.

    Example: hex2num(['3ff8', '8000', '7ff'])
    """
    values = _strings(hexStr)
    words = np.fromiter((_hex_double_word(item) for item in values.flat),
                        dtype=np.uint64, count=values.size)
    return words.reshape(values.shape).view(np.float64)[()]


def num2hex(x, typename=None):
    """Return lower-case IEEE 754 words for real single- or double-precision values.

    Singles use eight hexadecimal digits, and doubles use sixteen. Result rows
    follow column-major order and retain negative zeros and NaN bits.
    An explicit 'single' or 'double' selects the encoding for untyped inputs.

    Example: num2hex([1, -0.0, 0.25], 'single')
    """
    array = np.asarray(x)
    if array.dtype.kind not in "biuf":
        raise ValueError("IEEE hexadecimal conversion requires real floating-point input")
    if typename not in (None, "single", "double"):
        raise ValueError("Use 'single' or 'double' precision")
    single = (typename == "single" if typename is not None
              else array.dtype.kind == "f" and array.dtype.itemsize == 4)
    dtype, stored, digits = ((np.float32, np.uint32, 8) if single else
                              (np.float64, np.uint64, 16))
    words = array.astype(dtype, copy=False).ravel(order="F").view(stored)
    return _from_rows([format(int(word), f"0{digits}x") for word in words], digits)
