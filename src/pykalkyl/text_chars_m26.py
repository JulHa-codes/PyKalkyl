"""Character arrays, UTF-16 code units, and character properties."""

from math import prod
from unicodedata import category

import numpy as np

from .text_values_m25 import _text_array


class CharArray(np.ndarray):
    """A Unicode array with one UTF-16 code unit per element."""


def ischar(value):
    """Return true for a character array created by a character command.

    Example: ischar(char('hello'))
    """
    return isinstance(value, CharArray) and value.dtype == np.dtype("U1")


def _to_units(text):
    encoded = text.encode("utf-16-le", errors="surrogatepass")
    return np.frombuffer(encoded, dtype="<u2")


def _unit_text(units):
    return units.astype("<u2", copy=False).tobytes().decode("utf-16-le", errors="surrogatepass")


def _from_rows(rows, width=None):
    units = [_to_units(row) for row in rows]
    if width is None:
        width = max(map(len, units), default=0)
    array = np.full((len(units), width), ord(" "), dtype="=u4")
    for i, row in enumerate(units):
        array[i, :len(row)] = row
    return array.view("U1").view(CharArray)


def _unit_matrix(value):
    return np.ascontiguousarray(np.asarray(value)).view("=u4").reshape(value.shape)


def char_text(value):
    """Return a typed character array as one string per row, or None."""
    if not ischar(value):
        return None
    units = _unit_matrix(value)
    if value.ndim <= 1:
        return _unit_text(units.ravel())
    if value.ndim > 2:
        raise ValueError("Row-wise text operations require a character vector or matrix")
    rows = [_unit_text(row) for row in units]
    if len(rows) == 1 or units.shape == (0, 0):
        return rows[0] if rows else ""
    return np.asarray(rows, dtype=str).reshape(-1, 1)


def _strings(value):
    decoded = char_text(value)
    return _text_array(value if decoded is None else decoded)


def encode_char(value):
    """Encode typed characters for the numerical JSON codec."""
    if not ischar(value):
        return None
    return {
        "char_value": {
            "shape": list(value.shape),
            "data": [chr(int(unit)) for unit in _unit_matrix(value).flat],
        }
    }


def decode_char(payload):
    """Validate and decode the nested shape and data of a tagged character array."""
    if not isinstance(payload, dict) or payload.keys() != {"shape", "data"}:
        raise ValueError("Invalid character array payload")
    shape, data = payload["shape"], payload["data"]
    if (not isinstance(shape, list) or len(shape) > 64 or any(type(n) is not int or n < 0 for n in shape)
            or not isinstance(data, list) or prod(shape) != len(data)):
        raise ValueError("Character data length must match its nonnegative integer shape")
    if any(type(x) is not str or len(x) != 1 or ord(x) > 65535 for x in data):
        raise ValueError("Character elements must be single UTF-16 code units")
    units = np.fromiter(map(ord, data), dtype="=u4", count=len(data)).reshape(shape)
    return units.view("U1").view(CharArray)


def _as_char(value):
    if ischar(value):
        return value.copy()
    raw = np.asarray(value) if isinstance(value, np.ndarray) else np.asarray(value, dtype=object)
    if raw.dtype.kind == "U" or (raw.dtype.kind == "O" and raw.size
                                and all(isinstance(x, str) for x in raw.flat)):
        rows = raw.ravel(order="F").tolist()
        return _from_rows(rows if rows != [""] else [])
    if raw.dtype.kind == "O" and raw.size:
        if any(isinstance(x, str) for x in raw.flat):
            raise TypeError("A character input consists entirely of text or of numeric code units")
        raw = np.asarray(value)
    if raw.dtype.kind not in "biuf" and raw.size:
        raise TypeError("Character arrays accept text or real numeric code units")
    if not raw.size and raw.ndim < 2:
        return _from_rows([])
    units = np.clip(np.nan_to_num(raw.astype(float), nan=0), 0, 65535).astype("=u4")
    return np.atleast_2d(units).view("U1").view(CharArray)


def char(value="", *others):
    """Build a typed character array from text rows or real Unicode code units.

    Numeric codes truncate toward zero and saturate to 0 through 65535. Text
    is stored as UTF-16 code units and unequal rows are padded with spaces.

    Example: char(['alpha', 'β'])
    """
    if not others:
        return _as_char(value)
    arrays = [_as_char(item) for item in (value, *others)]
    if any(item.ndim != 2 for item in arrays):
        raise ValueError("Stacked character inputs must be matrices")
    width = max(item.shape[1] for item in arrays)
    result = np.full((sum(item.shape[0] for item in arrays), width), " ", dtype="U1")
    start = 0
    for item in arrays:
        rows, length = item.shape
        result[start:start + rows, :length] = np.asarray(item)
        start += rows
    return result.view(CharArray)


def isStringScalar(value):
    """Return true for a string array with exactly one element.

    Example: isStringScalar(string('hello'))
    """
    if ischar(value):
        return False
    try:
        return _text_array(value).size == 1
    except (TypeError, ValueError):
        return False


def _mask_words(value, classify, *, force_cell=False):
    if ischar(value):
        codes = _unit_matrix(value)
        mask = _mask_codes(codes, classify)
        if not force_cell:
            return mask
        out = np.empty((1, 1), dtype=object)
        out[0, 0] = mask
        return out
    words = _text_array(value)
    if words.ndim == 0 and not force_cell:
        return _mask_codes(_to_units(words.item()), classify).reshape(1, -1)
    shape = words.shape if words.ndim else (1, 1)
    result = np.empty(shape, dtype=object)
    for i, word in enumerate(words.flat):
        result.flat[i] = _mask_codes(_to_units(word), classify).reshape(1, -1)
    return result


def _mask_codes(codes, classify):
    return np.fromiter((classify(chr(int(code))) for code in codes.flat),
                       dtype=bool, count=codes.size).reshape(codes.shape)


def _character_mask(value, classify):
    if not ischar(value):
        text = _text_array(value)
        if text.size != 1:
            raise ValueError("Use one string or a character array")
        value = text.item()
    return _mask_words(value, classify)


def isletter(value):
    """Mark Unicode letters in a character array or a scalar string.

    Example: isletter(char('A2β!'))
    """
    return _character_mask(value, str.isalpha)


def _is_space(character):
    return character.isspace() and character not in "\x1c\x1d\x1e\x1f"


def isspace(value):
    r"""Mark whitespace code units in character data or strings.

    Example: isspace(char('A B\t'))
    """
    return _character_mask(value, _is_space)


def _graphic(value):
    return not (_is_space(value) or category(value) in {"Cc", "Cf", "Co", "Cs", "Cn"})


_PROPERTIES = {
    "alphanum": str.isalnum, "alpha": str.isalpha, "cntrl": lambda c: category(c) == "Cc",
    "digit": str.isdecimal, "graphic": _graphic, "lower": str.islower,
    "print": lambda c: _graphic(c) or c == " ",
    "punct": lambda c: category(c).startswith("P"), "upper": str.isupper,
    "wspace": _is_space, "xdigit": lambda c: c in "0123456789ABCDEFabcdef",
}


def isstrprop(value, property, option=None, ForceCellOutput=False):
    """Classify character code units with a Unicode category such as 'digit' or 'alpha'.

    Accepts numeric codes and text. Text arrays return one mask per element.
    ForceCellOutput=True returns an object array of logical masks for scalars.

    Example: isstrprop(['a1', 'b25'], 'digit')
    """
    prop = _strings(property)
    if prop.size != 1 or prop.item() not in _PROPERTIES:
        raise ValueError("Unknown character category")
    if option not in (None, "ForceCellOutput") or not isinstance(ForceCellOutput, (bool, np.bool_)):
        raise ValueError("Use ForceCellOutput=True or 'ForceCellOutput', True")
    classify = _PROPERTIES[prop.item()]
    array = np.asarray(value)
    if array.dtype.kind in "iuf":
        values = array.astype(float)
        magnitude = np.abs(values)
        with np.errstate(invalid="ignore"):
            rounded = np.floor(magnitude)
            rounded += (magnitude - rounded >= 0.5)
        values = np.copysign(rounded, values)
        valid = np.isfinite(values) & (values >= 0) & (values <= 65535)
        out = valid & _mask_codes(np.where(valid, values, 0).astype("=u4"), classify)
        if not ForceCellOutput:
            return out[()]
        result = np.empty((1, 1), dtype=object)
        result[0, 0] = out
        return result
    return _mask_words(value, classify, force_cell=ForceCellOutput)
