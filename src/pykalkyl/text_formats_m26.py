"""Character, text-formatting and numeric-conversion commands introduced in M26."""

from . import text_bases_m26 as bases, text_chars_m26 as chars
from . import text_numeric_m26 as numeric, text_transform_m26 as transform


def numeric_text_formats_m26_groups():
    return {
        "Text processing": (
            chars.char, chars.ischar, chars.isStringScalar, chars.isletter, chars.isspace, chars.isstrprop,
            transform.strncmp, transform.strncmpi, transform.replaceBetween, transform.eraseBetween,
            transform.strtok, transform.strjust, transform.pad,
        ),
        "Text and number conversions": (
            numeric.str2num, numeric.int2str, numeric.num2str, numeric.mat2str,
            bases.bin2dec, bases.dec2bin, bases.hex2dec, bases.dec2hex, bases.base2dec,
            bases.dec2base, bases.hex2num, bases.num2hex,
        ),
    }
