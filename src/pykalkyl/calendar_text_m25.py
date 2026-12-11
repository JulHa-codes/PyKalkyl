"""English date text parsing and legacy date rendering."""

from datetime import datetime as _datetime, timezone
import re

import numpy as np

from .calendar_types_m25 import DATETIME, DURATION, US_SECOND, US_MINUTE, US_HOUR, US_DAY, elapsed_ticks


MONTH_NAMES = ("January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December")
DAY_NAMES = ("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")

LEGACY_FORMAT = (
    "dd-mmm-yyyy HH:MM:SS", "dd-mmm-yyyy", "mm/dd/yy", "mmm", "m",
    "mm", "mm/dd", "dd", "ddd", "d", "yyyy", "yy", "mmmyy", "HH:MM:SS",
    "HH:MM:SS PM", "HH:MM", "HH:MM PM", "QQ-YY", "QQ", "dd/mm", "dd/mm/yy",
    "mmm.dd,yyyy HH:MM:SS", "mmm.dd,yyyy", "mm/dd/yyyy", "dd/mm/yyyy",
    "yy/mm/dd", "yyyy/mm/dd", "QQ-YYYY", "mmmyyyy", "yyyy-mm-dd",
    "yyyymmddTHHMMSS", "yyyy-mm-dd HH:MM:SS",
)
_LEGACY_PARSE = {
    "yyyy": "%Y", "yy": "%y", "mmmm": "%B", "mmm": "%b", "mm": "%m",
    "dddd": "%A", "ddd": "%a", "dd": "%d", "d": "%d", "HH": "%H",
    "MM": "%M", "SS": "%S", "FFF": "%f", "AM": "%p", "PM": "%p", "AM/PM": "%p",
}
_MODERN_PARSE = {
    "uuuu": "%Y", "yyyy": "%Y", "yyy": "%Y", "yy": "%y", "y": "%Y",
    "MMMM": "%B", "MMM": "%b", "MM": "%m", "M": "%m", "dd": "%d", "d": "%d",
    "eeee": "%A", "eee": "%a", "EEE": "%a", "EEEE": "%A", "HH": "%H",
    "H": "%H", "hh": "%I", "h": "%I", "mm": "%M", "m": "%M", "ss": "%S",
    "s": "%S", "a": "%p", "XXX": "%z", "xx": "%z", "ZZZZZ": "%z",
    **{("S" * k): "%f" for k in range(1, 10)},
}
_LEGACY_RENDER = re.compile(
    r"yyyy|YYYY|mmmm|dddd|mmm|ddd|AM/PM|mm|dd|yy|YY|HH|MM|SS|FFF|QQ|AM|PM|m|d",
)
_EXTENDED_ISO = re.compile(
    r"^([+-]?\d{4,6})-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?)?$",
)
_DEFAULT_PARSE = (
    "%d-%b-%Y %H:%M:%S.%f", "%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M",
    "%d-%b-%Y", "%d-%b-%y", "%d %B %Y", "%d %b %Y",
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y", "%m/%d/%y %H:%M:%S", "%m/%d/%y",
    "%Y/%m/%d", "%b %d, %Y", "%B %d, %Y", "%b.%d,%Y %H:%M:%S", "%b.%d,%Y",
)


def _parse_format(format_text, legacy):
    if not isinstance(format_text, str) or not format_text:
        raise ValueError("Supply a nonempty date format")
    tokens = dict(_LEGACY_PARSE if legacy else _MODERN_PARSE)
    if legacy and re.search(r"AM|PM", format_text):
        tokens["HH"] = "%I"
    choices = "|".join(sorted((re.escape(x) for x in tokens), key=len, reverse=True))
    regex = re.compile("'([^']*)'|(" + choices + ")")
    return regex.sub(lambda match: match[1] if match[1] is not None else tokens[match[2]], format_text)


def _replace_name(text, names, *, offset):
    indices = {name.casefold(): i + offset for i, name in enumerate(names)}
    indices.update({name[:3].casefold(): i + offset for i, name in enumerate(names)})
    choice = "|".join(indices)
    return re.sub(r"(?<![A-Za-z])(?:" + choice + r")(?![A-Za-z])",
                  lambda match: str(indices[match[0].casefold()]), text, flags=re.IGNORECASE)


def parse_dates(text, input_format=None, *, pivot=None, legacy=False):
    values = np.asarray(text)
    if values.dtype.kind not in "UO" and values.size:
        raise TypeError("String or array of strings is required")
    explicit = _parse_format(input_format, legacy) if input_format is not None else None
    # Two-digit years fall into a sliding 100-year interval around the current year.
    if pivot is None:
        pivot = _datetime.now().year - 50

    def parse(item):
        if item is None or isinstance(item, str) and item.strip().casefold() in ("nat", "<missing>", ""):
            return np.datetime64("NaT", "us")
        if not isinstance(item, str):
            raise TypeError("Date text is required")
        value = item.strip()
        if explicit is None:
            extended = _EXTENDED_ISO.fullmatch(value)
            if extended:
                if abs(int(extended[1])) > 250_000:
                    raise ValueError("Date is outside the supported calendar range")
                return np.datetime64(value, "us")
            try:
                parsed = _datetime.fromisoformat(value)
            except ValueError:
                pass
            else:
                if parsed.tzinfo is not None:
                    parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
                return np.datetime64(parsed, "us")
        for fmt in (explicit,) if explicit is not None else _DEFAULT_PARSE:
            stamp = value
            if "%f" in fmt:
                stamp = re.sub(r"(\.\d{6})\d+", r"\1", stamp)
            if "%b" in fmt or "%B" in fmt:
                stamp = _replace_name(stamp, MONTH_NAMES, offset=1)
                fmt = fmt.replace("%b", "%m").replace("%B", "%m")
            if "%a" in fmt or "%A" in fmt:
                stamp = _replace_name(stamp, DAY_NAMES, offset=0)
                fmt = fmt.replace("%a", "%w").replace("%A", "%w")
            try:
                parsed = _datetime.strptime(stamp, fmt)
            except ValueError:
                continue
            if "%y" in fmt:
                actual = pivot + (parsed.year - pivot) % 100
                parsed = parsed.replace(year=actual)
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            return np.datetime64(parsed, "us")
        raise ValueError(f"Cannot parse date text {item!r} with the supported formats")

    return np.array([parse(item) for item in values.flat], dtype=DATETIME).reshape(values.shape)


def parse_durations(text, input_format=None):
    values = np.asarray(text)
    formats = {
        "hh:mm:ss": (US_HOUR, US_MINUTE, US_SECOND),
        "dd:hh:mm:ss": (US_DAY, US_HOUR, US_MINUTE, US_SECOND),
        "mm:ss": (US_MINUTE, US_SECOND),
        "hh:mm": (US_HOUR, US_MINUTE),
    }
    if input_format is not None:
        if not isinstance(input_format, str):
            raise TypeError("Duration format string is required")
        name = re.sub(r"\.S+$", "", input_format)
        if name not in formats:
            raise ValueError("Use hh:mm:ss, dd:hh:mm:ss, mm:ss or hh:mm")
    else:
        name = None

    def parse(item):
        if item is None:
            return np.nan
        if not isinstance(item, str):
            raise TypeError("String or array of strings is required")
        item = item.strip()
        if item.casefold() in ("", "nan", "nat", "<missing>"):
            return np.nan
        sign = -1 if item.startswith("-") else 1
        parts = item.lstrip("+-").split(":")
        kind = name or {2: "hh:mm", 3: "hh:mm:ss", 4: "dd:hh:mm:ss"}.get(len(parts))
        units = formats.get(kind)
        if units is None or len(units) != len(parts) or not all(
            re.fullmatch(r"[0-9]+(?:\.[0-9]+)?" if i == len(parts) - 1 else r"[0-9]+", part)
            for i, part in enumerate(parts)
        ):
            raise ValueError(f"Cannot parse elapsed time {item!r} with the selected format")
        return sign * sum(float(part) * unit for part, unit in zip(parts, units))

    ticks = elapsed_ticks(np.array([parse(x) for x in values.flat]).reshape(values.shape), 1)
    return ticks.astype(DURATION)


def render_legacy(format_text, y, m, d, h, minute, s, weekday):
    if np.isnan(y):
        return "NaT"
    y, m, d, h, minute, weekday = map(int, (y, m, d, h, minute, weekday))
    month, name = MONTH_NAMES[m - 1], DAY_NAMES[weekday - 1]
    meridian = "AM" if h < 12 else "PM"
    h_value = str(h % 12 or 12) if re.search(r"AM|PM", format_text) else f"{h:02d}"
    year_long = f"{abs(y):04d}" if y >= 0 else f"-{abs(y):04d}"
    tokens = {
        "yyyy": year_long, "YYYY": year_long,
        "yy": f"{y % 100:02d}", "YY": f"{y % 100:02d}",
        "mmmm": month, "mmm": month[:3], "mm": f"{m:02d}", "m": month[0],
        "dddd": name, "ddd": name[:3], "dd": f"{d:02d}", "d": name[0],
        "HH": h_value, "MM": f"{minute:02d}", "SS": f"{int(s):02d}",
        "FFF": f"{round(s * 1_000_000) // 1000 % 1000:03d}", "QQ": f"Q{(m - 1) // 3 + 1}",
        "AM": meridian, "PM": meridian, "AM/PM": meridian,
    }
    return _LEGACY_RENDER.sub(lambda match: tokens[match[0]], format_text)
