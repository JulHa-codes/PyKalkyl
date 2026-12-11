"""Read delimited text and spreadsheet files with import options.

The import tool in the desktop application and the generated import functions
share these readers, so a file imported interactively and a file imported by a
generated function use the same parsing rules.
"""

import csv
import keyword
import math
import re
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

SPREADSHEET_SUFFIXES = {".xlsx", ".xlsm", ".xltx", ".xltm"}
VARIABLE_TYPES = ("double", "string", "datetime", "logical", "duration")
OUTPUT_TYPES = ("table", "columns", "matrix", "cell")
_DELIMITER_CANDIDATES = ("\t", ";", ",", "|", " ")
_SAMPLE_ROWS = 2000
_DURATION = re.compile(r"^([+-]?)(\d+):(\d{1,2})(?::(\d{1,2})(\.\d+)?)?$")
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_TRUE = {"true", "t", "yes", "y", "wahr", "ja"}
_FALSE = {"false", "f", "no", "n", "falsch", "nein"}
_MISSING_TEXT = {"", "nan", "na", "n/a", "null", "none", "-", "#n/a", "#na", "#value!", "#div/0!"}
_DATE_FORMATS = (
    "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S.%f", "%Y/%m/%d", "%Y/%m/%d %H:%M:%S", "%d.%m.%Y", "%d.%m.%Y %H:%M:%S",
    "%d.%m.%Y %H:%M", "%d.%m.%y", "%m/%d/%Y", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%d-%b-%Y",
    "%d-%b-%Y %H:%M:%S",
)
_SS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_DATE_FORMAT_IDS = set(range(14, 23)) | set(range(45, 48)) | set(range(27, 37)) | set(range(50, 59))


# --------------------------------------------------------------------------- raw readers

def _is_spreadsheet(path):
    suffix = Path(path).suffix.casefold()
    if suffix == ".xls":
        raise ValueError("Legacy .xls workbooks are not supported. Save the workbook as .xlsx and import it again.")
    return suffix in SPREADSHEET_SUFFIXES


def _decode(raw, encoding=None):
    if encoding:
        return raw.decode(encoding), encoding
    for candidate in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(candidate)
            return text, "utf-8" if candidate == "utf-8-sig" else candidate
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the text file")


def _text_lines(path, encoding=None, comment=""):
    text, encoding = _decode(Path(path).read_bytes(), encoding)
    # Line endings are kept so that line breaks inside quoted fields survive.
    lines = text.splitlines(keepends=True)
    if comment:
        kept = []
        for line in lines:
            if line.lstrip().startswith(comment):
                continue
            kept.append(_cut_comment(line, comment))
        lines = kept
    return lines, encoding


def _cut_comment(line, comment):
    """Remove a trailing comment that starts outside of quotes."""
    quoted = False
    for index, char in enumerate(line):
        if char == '"':
            quoted = not quoted
        elif not quoted and line.startswith(comment, index):
            body = line[:index]
            return body + line[len(line.rstrip("\r\n")):]
    return line


def _split(lines, delimiter):
    if delimiter == " ":
        # Runs of blanks and tabs act as one separator.
        rows = []
        for row in csv.reader((re.sub(r"[ \t]+", " ", line) if '"' not in line else line for line in lines),
                              delimiter=" ", skipinitialspace=True):
            rows.append([field for field in row if field != ""] if row else [])
        return rows
    if delimiter in ("", None):
        return [[line.rstrip("\r\n")] for line in lines]
    return [list(row) for row in csv.reader(lines, delimiter=delimiter)]


def _detect_delimiter(lines):
    sample = [line for line in lines[:200] if line.strip()]
    if not sample:
        return ","
    best, best_score = ",", -1.0
    for candidate in _DELIMITER_CANDIDATES:
        counts = [len(row) - 1 for row in _split(sample, candidate)]
        populated = [count for count in counts if count > 0]
        if not populated:
            continue
        mode = max(set(populated), key=populated.count)
        consistency = populated.count(mode) / len(sample)
        # Prefer real separators to blanks, which also occur inside text values.
        score = consistency * (0.8 if candidate == " " else 1.0) + min(mode, 50) * 1e-3
        if score > best_score:
            best, best_score = candidate, score
    return best


def _column_index(reference):
    letters = re.match(r"[A-Z]+", reference).group(0)
    index = 0
    for letter in letters:
        index = index * 26 + ord(letter) - 64
    return index - 1


def _excel_date(serial, base):
    return base + timedelta(days=float(serial))


class _Workbook:
    """Minimal reader for the values stored in Office Open XML workbooks."""

    def __init__(self, path):
        self.path = Path(path)
        with zipfile.ZipFile(self.path) as archive:
            names = set(archive.namelist())
            workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
            relations = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            targets = {item.get("Id"): item.get("Target") for item in relations.iter(f"{_PKG}Relationship")}
            self.sheets = {}
            for sheet in workbook.iter(f"{_SS}sheet"):
                target = targets.get(sheet.get(f"{_REL}id"), "")
                target = target.lstrip("/")
                if not target.startswith("xl/"):
                    target = "xl/" + target
                self.sheets[sheet.get("name")] = target
            properties = workbook.find(f"{_SS}workbookPr")
            date1904 = properties is not None and properties.get("date1904") in ("1", "true")
            self.base = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
            self.strings = []
            if "xl/sharedStrings.xml" in names:
                shared = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
                for item in shared.iter(f"{_SS}si"):
                    self.strings.append("".join(node.text or "" for node in item.iter(f"{_SS}t")))
            self.date_styles = set()
            if "xl/styles.xml" in names:
                styles = ElementTree.fromstring(archive.read("xl/styles.xml"))
                custom = {}
                formats = styles.find(f"{_SS}numFmts")
                if formats is not None:
                    for entry in formats.iter(f"{_SS}numFmt"):
                        code = re.sub(r'"[^"]*"|\[[^\]]*\]|\\.', "", entry.get("formatCode", "")).casefold()
                        custom[int(entry.get("numFmtId"))] = any(token in code for token in ("y", "d", "h", "s"))
                cells = styles.find(f"{_SS}cellXfs")
                if cells is not None:
                    for index, xf in enumerate(cells.iter(f"{_SS}xf")):
                        number = int(xf.get("numFmtId", "0"))
                        if number in _DATE_FORMAT_IDS or custom.get(number, False):
                            self.date_styles.add(index)

    def rows(self, sheet=None):
        if not self.sheets:
            raise ValueError("The workbook has no worksheets")
        if sheet is None or sheet == "":
            sheet = next(iter(self.sheets))
        elif isinstance(sheet, (int, float)) and not isinstance(sheet, bool):
            names = list(self.sheets)
            if not 1 <= int(sheet) <= len(names):
                raise ValueError(f"Sheet {sheet} does not exist")
            sheet = names[int(sheet) - 1]
        if sheet not in self.sheets:
            raise ValueError(f"Sheet {sheet!r} does not exist. Available sheets: {', '.join(self.sheets)}")
        with zipfile.ZipFile(self.path) as archive:
            root = ElementTree.fromstring(archive.read(self.sheets[sheet]))
        grid = {}
        width = 0
        for row in root.iter(f"{_SS}row"):
            row_index = int(row.get("r")) - 1
            values = grid.setdefault(row_index, {})
            for position, cell in enumerate(row.iter(f"{_SS}c")):
                reference = cell.get("r")
                column = _column_index(reference) if reference else position
                values[column] = self._value(cell)
                width = max(width, column + 1)
        height = max(grid) + 1 if grid else 0
        return [[grid.get(r, {}).get(c) for c in range(width)] for r in range(height)], sheet

    def _value(self, cell):
        kind = cell.get("t", "n")
        if kind == "inlineStr":
            return "".join(node.text or "" for node in cell.iter(f"{_SS}t"))
        node = cell.find(f"{_SS}v")
        if node is None or node.text is None:
            return None
        text = node.text
        if kind == "s":
            return self.strings[int(text)]
        if kind == "b":
            return text == "1"
        if kind in ("str", "e"):
            return text
        number = float(text)
        if int(cell.get("s", "0")) in self.date_styles:
            return _excel_date(number, self.base)
        return number


def sheet_names(filename):
    """Return the worksheet names of an .xlsx workbook."""
    return list(_Workbook(filename).sheets)


def _raw_grid(path, options):
    if options["kind"] == "spreadsheet":
        grid, sheet = _Workbook(path).rows(options.get("sheet"))
        options["sheet"] = sheet
        return grid
    lines, encoding = _text_lines(path, options.get("encoding"), options.get("comment", ""))
    options["encoding"] = encoding
    return _split(lines, options["delimiter"])


# --------------------------------------------------------------------------- parsing cells

def _clean(text, decimal, thousands):
    value = text.strip()
    if thousands:
        value = value.replace(thousands, "")
    if decimal != ".":
        value = value.replace(decimal, ".")
    return value


def _number(value, decimal=".", thousands=""):
    if value is None:
        return math.nan, False
    if isinstance(value, bool):
        return float(value), True
    if isinstance(value, (int, float)):
        return float(value), True
    if isinstance(value, (datetime, date)):
        return math.nan, False
    raw = str(value).strip()
    if thousands and thousands in raw:
        grouped = re.escape(thousands)
        fraction = re.escape(decimal)
        if not re.match(rf"^[+-]?\d{{1,3}}({grouped}\d{{3}})+({fraction}\d*)?$", raw):
            return math.nan, False
    text = _clean(raw, decimal, thousands)
    if text.casefold() in _MISSING_TEXT:
        return math.nan, True
    if text.endswith("%") and _NUMBER.match(text[:-1].strip()):
        return float(text[:-1]) / 100, True
    if _NUMBER.match(text):
        return float(text), True
    folded = text.casefold()
    if folded in ("inf", "+inf", "infinity"):
        return math.inf, True
    if folded in ("-inf", "-infinity"):
        return -math.inf, True
    return math.nan, False


def _naive(value):
    """Convert a timezone-aware datetime to naive UTC; naive values are unchanged."""
    if value.tzinfo is not None and value.utcoffset() is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _duration(value):
    """Parse [-]H:MM[:SS[.fff]] into a timedelta64[us]; returns (value, valid)."""
    if value is None:
        return np.timedelta64("NaT", "us"), True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return np.timedelta64("NaT", "us"), False
    text = str(value).strip()
    if text.casefold() in _MISSING_TEXT or text.casefold() == "nat":
        return np.timedelta64("NaT", "us"), True
    match = _DURATION.match(text)
    if not match:
        return np.timedelta64("NaT", "us"), False
    sign, hours, minutes, seconds, fraction = match.groups()
    total = int(hours) * 3600 + int(minutes) * 60 + int(seconds or 0) + (float(fraction) if fraction else 0.0)
    micro = round(total * 1_000_000)
    return np.timedelta64(-micro if sign == "-" else micro, "us"), True


def _date(value):
    if value is None:
        return None, True
    if isinstance(value, datetime):
        return _naive(value), True
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day), True
    if isinstance(value, (int, float)):
        return None, False
    text = str(value).strip()
    if text.casefold() in _MISSING_TEXT or text.casefold() == "nat":
        return None, True
    for pattern in _DATE_FORMATS:
        try:
            return datetime.strptime(text, pattern), True
        except ValueError:
            continue
    try:
        return _naive(datetime.fromisoformat(text)), True
    except ValueError:
        return None, False


def _logical(value):
    if value is None:
        return False, False
    if isinstance(value, bool):
        return value, True
    if isinstance(value, (int, float)):
        return bool(value), value in (0, 1)
    folded = str(value).strip().casefold()
    if folded in _TRUE or folded == "1":
        return True, True
    if folded in _FALSE or folded == "0":
        return False, True
    return False, False


def _text(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return format(value, ".15g") if math.isfinite(value) or math.isnan(value) else str(value)
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    return str(value)


def _display(value):
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return _text(value)


def _valid_cell(value, kind, decimal, thousands):
    if kind == "double":
        return _number(value, decimal, thousands)[1]
    if kind == "datetime":
        return _date(value)[1]
    if kind == "logical":
        return _logical(value)[1]
    if kind == "duration":
        return _duration(value)[1]
    return True


# --------------------------------------------------------------------------- detection

def valid_name(name, index, used):
    """Return a unique Python and MAT-file identifier derived from a header cell."""
    text = re.sub(r"\W+", "_", _text(name).strip()).strip("_")
    if not text:
        text = f"Var{index + 1}"
    if text[0].isdigit():
        text = "x" + text
    if keyword.iskeyword(text):
        text += "_"
    candidate, suffix = text, 1
    while candidate.casefold() in used:
        suffix += 1
        candidate = f"{text}_{suffix}"
    used.add(candidate.casefold())
    return candidate


def _signature(row, decimal, thousands):
    numeric = sum(1 for value in row if value not in (None, "") and _number(value, decimal, thousands)[1]
                  and not (isinstance(value, str) and value.strip().casefold() in _MISSING_TEXT))
    filled = sum(1 for value in row if value not in (None, ""))
    return numeric, filled


def _detect_decimal(grid, delimiter):
    if delimiter == ",":
        return "."
    comma = dot = 0
    for row in grid[:_SAMPLE_ROWS]:
        for value in row:
            if isinstance(value, str):
                text = value.strip()
                if re.match(r"^[+-]?\d{1,3}(\.\d{3})*,\d+$|^[+-]?\d+,\d+$", text):
                    comma += 1
                elif re.match(r"^[+-]?\d+\.\d+$", text):
                    dot += 1
    return "," if comma > dot else "."


def _detect_layout(grid, decimal, thousands):
    rows = [row for row in grid[:_SAMPLE_ROWS]]
    if not rows:
        return 0, 0
    signatures = [_signature(row, decimal, thousands) for row in rows]
    tail = [numeric for numeric, filled in signatures[len(signatures) // 3:] if filled]
    if not tail or max(tail) == 0:
        # Pure text: treat a first row as names if the file has more rows.
        start = next((i for i, (_, filled) in enumerate(signatures) if filled), 0)
        if not any(filled for _, filled in signatures):
            return 0, 0
        # A lone text row is a header without data rows.
        return start + 1, start + 2
    expected = max(set(tail), key=tail.count)
    start = 0
    for index, (numeric, filled) in enumerate(signatures):
        if filled and numeric >= max(1, expected):
            start = index
            break
    names = 0
    for index in range(start - 1, -1, -1):
        if signatures[index][1]:
            names = index + 1
            break
    return names, start + 1


def _infer_type(values, decimal, thousands):
    present = [value for value in values if value not in (None, "")
               and not (isinstance(value, str) and value.strip().casefold() in _MISSING_TEXT)]
    if not present:
        return "double"
    # A column whose values are mostly numbers or dates keeps that
    # type and reports the remaining cells as unimportable.
    numbers = sum(1 for value in present if _number(value, decimal, thousands)[1])
    if numbers * 2 > len(present):
        return "double"
    durations = sum(1 for value in present if isinstance(value, str) and _DURATION.match(value.strip()))
    if durations * 2 > len(present):
        return "duration"
    dates = sum(1 for value in present if isinstance(value, (datetime, date)) or _date(value)[1])
    if dates * 2 > len(present):
        return "datetime"
    if all(isinstance(value, bool) or (isinstance(value, str) and value.strip().casefold() in _TRUE | _FALSE)
           for value in present):
        return "logical"
    return "string"


def _width(grid, start):
    widths = [len(row) for row in grid[start:start + _SAMPLE_ROWS] if any(v not in (None, "") for v in row)]
    if not widths:
        return max((len(row) for row in grid), default=0)
    return max(widths)


def detect(filename, options=None):
    """Detect import options and merge user-chosen overrides.

    Option keys: kind, delimiter, decimal, thousands, comment, encoding,
    sheet, names_line, data_start, data_end, missing and columns, a list of
    {name, type, selected} entries.
    """
    path = Path(filename).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    given = dict(options or {})
    result = {"kind": "spreadsheet" if _is_spreadsheet(path) else "text"}
    if result["kind"] == "spreadsheet":
        result["sheets"] = sheet_names(path)
        result["sheet"] = given.get("sheet") or result["sheets"][0]
        result["delimiter"] = ""
    else:
        result["comment"] = given.get("comment") or ""
        lines, encoding = _text_lines(path, given.get("encoding") or None, result["comment"])
        result["encoding"] = encoding
        delimiter = given.get("delimiter")
        result["delimiter"] = _detect_delimiter(lines) if delimiter in (None, "auto") else delimiter
    grid = _raw_grid(path, result)
    decimal = given.get("decimal")
    result["decimal"] = _detect_decimal(grid, result["delimiter"]) if decimal in (None, "", "auto") else decimal
    thousands = given.get("thousands")
    result["thousands"] = thousands if thousands is not None else ("." if result["decimal"] == "," else "")
    if result["thousands"] == result["decimal"]:
        result["thousands"] = ""
    names_line, data_start = _detect_layout(grid, result["decimal"], result["thousands"])
    skipped = given.get("header_lines")
    if skipped is not None:
        # Lines after the skipped header lines hold the variable names when they are text.
        first = grid[skipped] if skipped < len(grid) else []
        filled = _signature(first, result["decimal"], result["thousands"])[1] if first else 0
        if given.get("read_names", True) and filled and _signature(first, result["decimal"], result["thousands"])[0] == 0:
            names_line, data_start = skipped + 1, skipped + 2
        else:
            names_line, data_start = 0, skipped + 1
    if given.get("names_line") is not None:
        names_line = int(given["names_line"])
    if given.get("data_start") is not None:
        data_start = int(given["data_start"])
    elif given.get("names_line") is not None:
        data_start = names_line + 1 if (names_line or skipped is None) else skipped + 1
    data_start = max(1, data_start)
    data_end = given.get("data_end")
    data_end = None if data_end in (None, "", 0) or (isinstance(data_end, float) and math.isinf(data_end)) else int(data_end)
    result.update(names_line=max(0, names_line), data_start=data_start, data_end=data_end,
                  missing=given.get("missing", "fill"), rows=len(grid))
    if result["missing"] not in ("fill", "omitrow"):
        raise ValueError("Missing rule must be 'fill' or 'omitrow'")
    width = _width(grid, data_start - 1)
    header = grid[names_line - 1] if 0 < names_line <= len(grid) else []
    data = _data_rows(grid, result)
    previous = given.get("columns") or []
    used = set()
    columns = []
    for index in range(width):
        earlier = previous[index] if index < len(previous) and isinstance(previous[index], dict) else {}
        detected_name = header[index] if index < len(header) else None
        name = earlier.get("name") or detected_name
        kind = earlier.get("type") or _infer_type([row[index] if index < len(row) else None for row in data[:_SAMPLE_ROWS]],
                                                  result["decimal"], result["thousands"])
        if kind not in VARIABLE_TYPES:
            raise ValueError(f"Unsupported variable type {kind!r}. Choose one of {', '.join(VARIABLE_TYPES)}")
        columns.append({"name": valid_name(name, index, used), "type": kind,
                        "selected": bool(earlier.get("selected", True))})
    result["columns"] = columns
    return result


def _data_rows(grid, options):
    start = options["data_start"] - 1
    end = options["data_end"]
    rows = grid[start:end if end is None else max(start, end)]
    while rows and all(value in (None, "") for value in rows[-1]):
        rows.pop()
    return rows


# --------------------------------------------------------------------------- conversion

def _convert(path, options):
    grid = _raw_grid(path, options)
    rows = _data_rows(grid, options)
    selected = [(index, column) for index, column in enumerate(options["columns"]) if column.get("selected", True)]
    if not selected and not options["columns"]:
        return []
    if not selected:
        raise ValueError("Select at least one variable to import")
    decimal, thousands = options["decimal"], options["thousands"]
    keep = np.ones(len(rows), dtype=bool)
    arrays = []
    for index, column in selected:
        values = [row[index] if index < len(row) else None for row in rows]
        kind = column["type"]
        if kind == "double":
            parsed = [_number(value, decimal, thousands) for value in values]
            array = np.array([number for number, _ in parsed], dtype=float)
            valid = np.array([ok for _, ok in parsed], dtype=bool)
            if options.get("missing") == "omitrow":
                valid &= ~np.isnan(array)
        elif kind == "datetime":
            parsed = [_date(value) for value in values]
            array = np.array([np.datetime64(item, "us") if item is not None else np.datetime64("NaT")
                              for item, _ in parsed], dtype="datetime64[us]")
            valid = np.array([ok for _, ok in parsed], dtype=bool)
            if options.get("missing") == "omitrow":
                valid &= ~np.isnat(array)
        elif kind == "duration":
            parsed = [_duration(value) for value in values]
            array = np.array([item for item, _ in parsed], dtype="timedelta64[us]")
            valid = np.array([ok for _, ok in parsed], dtype=bool)
            if options.get("missing") == "omitrow":
                valid &= ~np.isnat(array)
        elif kind == "logical":
            parsed = [_logical(value) for value in values]
            array = np.array([flag for flag, _ in parsed], dtype=bool)
            valid = np.array([ok for _, ok in parsed], dtype=bool)
        else:
            array = np.array([_text(value) for value in values], dtype=str) if values else np.array([], dtype="<U1")
            valid = np.ones(len(values), dtype=bool)
            if options.get("missing") == "omitrow":
                valid &= array != ""
        if options.get("missing") == "omitrow":
            keep &= valid
        arrays.append((column["name"], array))
    return [(name, array[keep]) for name, array in arrays]


def _resolve(filename, Delimiter, DecimalSeparator, ThousandsSeparator, CommentStyle, Encoding, Sheet,
             VariableNamesLine, DataLines, NumHeaderLines, ReadVariableNames, VariableNames, VariableTypes,
             SelectedVariableNames, MissingRule):
    given = {}
    if Delimiter is not None:
        aliases = {"comma": ",", "tab": "\t", "semicolon": ";", "space": " ", "bar": "|", "\\t": "\t"}
        given["delimiter"] = aliases.get(str(Delimiter).casefold(), str(Delimiter))
    if DecimalSeparator is not None:
        given["decimal"] = str(DecimalSeparator)
    if ThousandsSeparator is not None:
        given["thousands"] = str(ThousandsSeparator)
    if CommentStyle is not None:
        given["comment"] = str(CommentStyle)
    if Encoding is not None:
        given["encoding"] = str(Encoding)
    if Sheet is not None:
        given["sheet"] = Sheet
    if NumHeaderLines is not None:
        given["header_lines"] = int(NumHeaderLines)
        given["read_names"] = ReadVariableNames is not False
    if VariableNamesLine is not None:
        given["names_line"] = int(VariableNamesLine)
    if ReadVariableNames is False:
        given["names_line"] = 0
    if DataLines is not None:
        lines = list(np.ravel(np.asarray(DataLines, dtype=object)))
        if not 1 <= len(lines) <= 2:
            raise ValueError("DataLines must be a start row or [start, end]")
        given["data_start"] = int(lines[0])
        if len(lines) == 2 and lines[1] is not None and not (isinstance(lines[1], float) and math.isinf(lines[1])):
            given["data_end"] = int(lines[1])
    if MissingRule is not None:
        given["missing"] = str(MissingRule)
    options = detect(filename, given)
    columns = options["columns"]
    if VariableNames is not None:
        names = [VariableNames] if isinstance(VariableNames, str) else list(VariableNames)
        if len(names) > len(columns):
            raise ValueError(f"VariableNames lists {len(names)} names for {len(columns)} columns")
        used = set()
        for index, name in enumerate(names):
            columns[index]["name"] = valid_name(name, index, used)
    if VariableTypes is not None:
        kinds = [VariableTypes] if isinstance(VariableTypes, str) else list(VariableTypes)
        if len(kinds) > len(columns):
            raise ValueError(f"VariableTypes lists {len(kinds)} types for {len(columns)} columns")
        for column, kind in zip(columns, kinds):
            kind = {"char": "string", "single": "double", "cellstr": "string"}.get(kind, kind)
            if kind not in VARIABLE_TYPES:
                raise ValueError(f"Unsupported variable type {kind!r}")
            column["type"] = kind
    if SelectedVariableNames is not None:
        wanted = [SelectedVariableNames] if isinstance(SelectedVariableNames, str) else list(SelectedVariableNames)
        names = [column["name"] for column in columns]
        missing = [name for name in wanted if name not in names]
        if missing:
            raise ValueError(f"Unknown selected variables: {', '.join(missing)}")
        for column in columns:
            column["selected"] = column["name"] in wanted
    return options


def _reader(function):
    def wrapper(filename, *, Delimiter=None, DecimalSeparator=None, ThousandsSeparator=None, CommentStyle=None,
                Encoding=None, Sheet=None, VariableNamesLine=None, DataLines=None, NumHeaderLines=None,
                ReadVariableNames=None, VariableNames=None, VariableTypes=None, SelectedVariableNames=None,
                MissingRule=None):
        options = _resolve(filename, Delimiter, DecimalSeparator, ThousandsSeparator, CommentStyle, Encoding,
                           Sheet, VariableNamesLine, DataLines, NumHeaderLines, ReadVariableNames, VariableNames,
                           VariableTypes, SelectedVariableNames, MissingRule)
        return function(filename, options)
    wrapper.__name__ = function.__name__.lstrip("_")
    wrapper.__qualname__ = wrapper.__name__
    wrapper.__doc__ = function.__doc__
    return wrapper


def _readtable(filename, options):
    """Read a delimited text file or .xlsx worksheet into a table.

    Options: Delimiter, DecimalSeparator, ThousandsSeparator, CommentStyle, Sheet,
    VariableNamesLine, DataLines=[start, end], VariableNames, VariableTypes
    ('double', 'string', 'datetime', 'logical'), SelectedVariableNames and
    MissingRule ('fill' or 'omitrow'). Undetected options are inferred.

    Example: T = readtable('measurements.csv', Delimiter=',')
    """
    from .tables_m26 import table

    columns = _convert(filename, options)
    return table(*(array for _, array in columns), VariableNames=[name for name, _ in columns])


def _readmatrix(filename, options):
    """Read the numeric data of a text file or .xlsx worksheet into a matrix.

    Header rows are skipped automatically. Cells that are not numbers become NaN.
    Accepts the options of readtable.

    Example: M = readmatrix('measurements.csv')
    """
    for column in options["columns"]:
        column["type"] = "double"
    columns = _convert(filename, options)
    if not columns:
        return np.empty((0, 0))
    return np.column_stack([array for _, array in columns]) if columns[0][1].size else np.empty((0, len(columns)))


def _readvars(filename, options):
    """Read the columns of a text file or .xlsx worksheet into separate variables.

    Accepts the options of readtable and returns one array per selected column.

    Example: t, y = readvars('measurements.csv')
    """
    columns = _convert(filename, options)
    arrays = tuple(array for _, array in columns)
    return arrays[0] if len(arrays) == 1 else arrays


def _readcell(filename, options):
    """Read a text file or .xlsx worksheet into a cell array of numbers and text.

    Numeric text becomes a double value. Accepts the options of readtable.

    Example: C = readcell('measurements.csv')
    """
    from .container_types_m26 import CellArray

    grid = _raw_grid(filename, options)
    rows = _data_rows(grid, options)
    selected = [index for index, column in enumerate(options["columns"]) if column.get("selected", True)]
    values = []
    for row in rows:
        entries = []
        for index in selected:
            value = row[index] if index < len(row) else None
            number, ok = _number(value, options["decimal"], options["thousands"])
            if isinstance(value, datetime):
                entries.append(np.datetime64(value, "us"))
            elif value is None or (isinstance(value, str) and value.strip() == ""):
                entries.append(math.nan)
            elif ok and not isinstance(value, bool):
                entries.append(number)
            else:
                entries.append(_text(value))
        values.append(entries)
    shape = (len(values), len(selected))
    return CellArray(shape, (values[r][c] for c in range(shape[1]) for r in range(shape[0])))


readtable = _reader(_readtable)
readmatrix = _reader(_readmatrix)
readvars = _reader(_readvars)
readcell = _reader(_readcell)


def detectImportOptions(filename, **options):
    """Detect delimiter, header rows, decimal separator and variable types of a data file.

    Returns a dictionary with the detected settings and per-column names and types.

    Example: opts = detectImportOptions('measurements.csv')
    """
    keys = {"Delimiter": "delimiter", "DecimalSeparator": "decimal", "Sheet": "sheet",
            "CommentStyle": "comment", "Encoding": "encoding"}
    given = {}
    for key, value in options.items():
        if key not in keys:
            raise ValueError(f"Unsupported option {key}")
        given[keys[key]] = value
    detected = detect(filename, given)
    return {
        "Delimiter": detected["delimiter"], "DecimalSeparator": detected["decimal"],
        "ThousandsSeparator": detected["thousands"], "VariableNamesLine": detected["names_line"],
        "DataLines": [detected["data_start"], detected["data_end"] or math.inf],
        "VariableNames": [column["name"] for column in detected["columns"]],
        "VariableTypes": [column["type"] for column in detected["columns"]],
        **({"Sheet": detected["sheet"]} if detected["kind"] == "spreadsheet" else {}),
    }


def commands():
    """Return the data import commands installed in every session."""
    return {function.__name__: function for function in (readtable, readmatrix, readvars, readcell, detectImportOptions)}


# --------------------------------------------------------------------------- import tool support

def preview(filename, options=None, rows=300):
    """Describe a file for the import tool: options, raw cells and invalid cells."""
    path = Path(filename).expanduser()
    detected = detect(path, options)
    grid = _raw_grid(path, dict(detected))
    width = max(len(detected["columns"]), max((len(row) for row in grid[:rows]), default=0))
    shown = [[_display(row[c]) if c < len(row) and row[c] is not None else "" for c in range(width)]
             for row in grid[:rows]]
    invalid = []
    start = detected["data_start"] - 1
    end = len(shown) if detected["data_end"] is None else min(len(shown), detected["data_end"])
    for r in range(start, end):
        row = grid[r]
        for c, column in enumerate(detected["columns"]):
            value = row[c] if c < len(row) else None
            if column["selected"] and value not in (None, "") and not _valid_cell(
                    value, column["type"], detected["decimal"], detected["thousands"]):
                invalid.append([r, c])
    return {**detected, "path": str(path), "preview": shown, "invalid": invalid[:5000],
            "types": list(VARIABLE_TYPES), "outputs": list(OUTPUT_TYPES)}


def _literal(value):
    if isinstance(value, float) and math.isinf(value):
        return "None"
    return repr(value)


def _arguments(options, data_lines):
    arguments = []
    if options["kind"] == "text":
        arguments.append(f"Delimiter={options['delimiter']!r}")
        if options.get("comment"):
            arguments.append(f"CommentStyle={options['comment']!r}")
        if options.get("encoding") and options["encoding"] != "utf-8":
            arguments.append(f"Encoding={options['encoding']!r}")
    else:
        arguments.append("Sheet=sheet" if data_lines == "data_lines" else f"Sheet={options['sheet']!r}")
    if options["decimal"] != ".":
        arguments.append(f"DecimalSeparator={options['decimal']!r}")
    if options["thousands"]:
        arguments.append(f"ThousandsSeparator={options['thousands']!r}")
    arguments.append(f"VariableNamesLine={options['names_line']}")
    arguments.append(f"DataLines={data_lines}")
    columns = options["columns"]
    arguments.append(f"VariableNames={[column['name'] for column in columns]!r}")
    arguments.append(f"VariableTypes={[column['type'] for column in columns]!r}")
    if not all(column["selected"] for column in columns):
        arguments.append(f"SelectedVariableNames={[c['name'] for c in columns if c['selected']]!r}")
    if options.get("missing", "fill") != "fill":
        arguments.append(f"MissingRule={options['missing']!r}")
    return arguments


_READERS = {"table": "readtable", "columns": "readvars", "matrix": "readmatrix", "cell": "readcell"}


def _relative(path, cwd):
    path = Path(path)
    if cwd is not None:
        try:
            return str(path.relative_to(Path(cwd)))
        except ValueError:
            pass
    return str(path)


def import_code(filename, options, output="table", name="data", kind="script", cwd=None, function="importfile"):
    """Generate the Python statement or function that repeats an import."""
    if output not in _READERS:
        raise ValueError(f"Output type must be one of {', '.join(OUTPUT_TYPES)}")
    options = detect(filename, options)
    reader = _READERS[output]
    selected = [column["name"] for column in options["columns"] if column["selected"]]
    if output == "columns":
        targets = ", ".join(selected) + ("," if len(selected) == 1 else "")
    else:
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f"{name!r} is not a valid variable name")
        targets = name
    data_lines = f"({options['data_start']}, {_literal(options['data_end'])})"
    if kind == "script":
        arguments = ", ".join([repr(_relative(filename, cwd)), *_arguments(options, data_lines)])
        return f"{targets} = {reader}({arguments})\n"
    if kind != "function":
        raise ValueError("Code kind must be 'script' or 'function'")
    if not function.isidentifier() or keyword.iskeyword(function):
        raise ValueError(f"{function!r} is not a valid function name")
    spreadsheet = options["kind"] == "spreadsheet"
    parameters = "filename, sheet=%r, data_lines=%s" % (options["sheet"], data_lines) if spreadsheet \
        else f"filename, data_lines={data_lines}"
    arguments = _arguments(options, "data_lines")
    body = ",\n        ".join(["filename", *arguments])
    source_name = Path(filename).name
    description = {"table": "a table", "columns": "column variables", "matrix": "a numeric matrix",
                   "cell": "a cell array"}[output]
    example = f"{targets} = {function}({source_name!r})"
    return (
        f'"""Import function generated by the PyKalkyl import tool on {date.today().isoformat()}."""\n\n\n'
        f"def {function}({parameters}):\n"
        f'    """Import {description} from a file laid out like {source_name}.\n\n'
        f"    data_lines selects the first and last data row; None reads to the end.\n"
        f"{'    sheet selects the worksheet by name or position.' + chr(10) if spreadsheet else ''}"
        f"\n    Example: {example}\n"
        f'    """\n'
        f"    return {reader}(\n        {body},\n    )\n"
    )
