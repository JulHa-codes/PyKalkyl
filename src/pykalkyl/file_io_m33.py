"""Text, matrix and image file input and output plus date arithmetic.

Only plain open() calls on the given path are used; relative names resolve against
the session directory (the session changes into it while a script runs).
Spreadsheet export and import (xlsread, .xlsx writers) and textscan are not provided.
"""

import calendar
import math
import os
import re
import tempfile
import uuid
from datetime import date
from pathlib import Path

import numpy as np

_DELIMITERS = {"comma": ",", "tab": "\t", "space": " ", "semi": ";", "semicolon": ";", "bar": "|",
               "\\t": "\t", ",": ",", "\t": "\t", " ": " ", ";": ";", "|": "|"}
_SPREADSHEETS = {".xls", ".xlsx", ".xlsm", ".xlsb", ".ods"}
_IMAGE_SUFFIXES = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".bmp": "BMP"}


# --------------------------------------------------------------------------- helpers

def _filename(value, label="File name"):
    if isinstance(value, Path):
        value = str(value)
    if np.ndim(value) == 0 and isinstance(np.asarray(value).item(), str):
        value = str(np.asarray(value).item())
    if not isinstance(value, str) or not value or "\0" in value:
        raise TypeError(f"{label} must be a nonempty text value")
    return value


def _delimiter(value, default=","):
    if value is None:
        return default
    text = str(value)
    key = text.casefold() if text.casefold() in _DELIMITERS else text
    if key in _DELIMITERS:
        return _DELIMITERS[key]
    if text == "":
        raise ValueError("Delimiter must not be empty")
    return text


def _write_name(filename):
    name = _filename(filename)
    suffix = Path(name).suffix.casefold()
    if suffix in _SPREADSHEETS:
        raise ValueError("Spreadsheet files are not supported; use a text extension such as .csv")
    return name if suffix else name + ".txt"


def _mode(value):
    text = str(value).casefold()
    if text not in ("overwrite", "append"):
        raise ValueError("WriteMode must be 'overwrite' or 'append'")
    return "a" if text == "append" else "w"


def _number_text(value, precision=None):
    """Format one real number: NaN and Inf as words, integers without exponent."""
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    if isinstance(precision, str):
        return precision % value
    if precision is not None:
        return f"{value:.{precision}g}"
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.15g}"


def _format(value, delimiter, precision=None):
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise TypeError("Each cell must hold a scalar number or text")
        value = value.item()
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, str):
        if any(mark in value for mark in (delimiter, '"', "\n", "\r")):
            return '"' + value.replace('"', '""') + '"'
        return value
    if isinstance(value, np.datetime64):
        return "NaT" if np.isnat(value) else str(value).replace("T", " ")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return _number_text(value, precision)
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError("Complex values cannot be written to text files")
    raise TypeError(f"Cannot write a value of type {type(value).__name__}")


def _rows(matrix, delimiter, precision=None):
    array = np.asarray(matrix)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    if array.ndim == 1:
        array = array.reshape(1, -1) if array.dtype != object else array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError("Only two-dimensional data can be written")
    return [[_format(array[r, c], delimiter, precision) for c in range(array.shape[1])]
            for r in range(array.shape[0])]


def _emit(filename, rows, delimiter, mode="w", newline="\n"):
    with open(filename, mode, encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(delimiter.join(row) + newline)


def _read_text(filename):
    path = _filename(filename)
    with open(path, "rb") as handle:
        raw = handle.read()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _split_fields(line, delimiter):
    """Split one line honouring double quotes; delimiter None splits on whitespace runs."""
    if delimiter is None:
        return line.split()
    if '"' not in line:
        return line.split(delimiter)
    fields, current, quoted, i = [], [], False, 0
    while i < len(line):
        char = line[i]
        if quoted:
            if char == '"' and line[i + 1:i + 2] == '"':
                current.append('"')
                i += 1
            elif char == '"':
                quoted = False
            else:
                current.append(char)
        elif char == '"':
            quoted = True
        elif line.startswith(delimiter, i):
            fields.append("".join(current))
            current = []
            i += len(delimiter) - 1
        else:
            current.append(char)
        i += 1
    fields.append("".join(current))
    return fields


def _guess_delimiter(lines):
    for line in lines:
        if not line.strip():
            continue
        for candidate in (",", "\t", ";"):
            if candidate in line:
                return candidate
        return None
    return None


def _to_float(text):
    text = text.strip()
    if not text:
        return None
    lowered = text.casefold()
    if lowered in ("nan", "+nan", "-nan"):
        return math.nan
    if lowered in ("inf", "+inf"):
        return math.inf
    if lowered == "-inf":
        return -math.inf
    return float(text)


# --------------------------------------------------------------------------- reading text

def fileread(filename):
    """Read the whole content of a text file into one character vector.

    Example: f = tempname() + '.txt'; writecell([['a', 'b']], f); text = fileread(f)
    """
    return _read_text(filename)


def readlines(filename):
    """Read a text file into a column of lines without line terminators.

    Example: f = tempname() + '.txt'; writecell([['x'], ['y']], f); lines = readlines(f)
    """
    lines = _read_text(filename).splitlines()
    return np.array(lines, dtype=str).reshape(-1, 1) if lines else np.empty((0, 1), dtype=str)


def tempdir():
    """Return the name of the folder for temporary files.

    Example: folder = tempdir()
    """
    return tempfile.gettempdir()


def tempname(folder=None):
    """Return a unique file name in the temporary folder (the file is not created).

    Example: name = tempname()
    """
    base = tempfile.gettempdir() if folder is None else _filename(folder, "Folder")
    return os.path.join(base, "tp" + uuid.uuid4().hex[:16])


_RANGE = re.compile(r"^([A-Za-z]+)(\d+)(?:(?:\.\.|:)([A-Za-z]+)(\d+))?$")


def _column_number(letters):
    number = 0
    for char in letters.upper():
        number = number * 26 + ord(char) - 64
    return number - 1


def _read_window(rows, arguments, label):
    """Apply (R, C) offsets or a range to the parsed rows; return (r1, c1, r2, c2) zero-based."""
    if not arguments:
        return 0, 0, None, None
    if len(arguments) == 1:
        spec = arguments[0]
        if isinstance(spec, str):
            match = _RANGE.match(spec.strip())
            if not match:
                raise ValueError(f"{label}: invalid range {spec!r}")
            c1, r1 = _column_number(match.group(1)), int(match.group(2)) - 1
            if match.group(3):
                return r1, c1, int(match.group(4)) - 1, _column_number(match.group(3))
            return r1, c1, None, None
        values = [int(v) for v in np.asarray(spec).ravel()]
        if len(values) != 4:
            raise ValueError(f"{label}: a numeric range needs [r1 c1 r2 c2]")
        return tuple(values)
    r, c = int(arguments[0]), int(arguments[1])
    if r < 0 or c < 0:
        raise ValueError(f"{label}: offsets must be nonnegative")
    return r, c, None, None


def _delimited_matrix(filename, delimiter, window, empty, label):
    lines = _read_text(filename).splitlines()
    delimiter = _delimiter(delimiter) if delimiter is not None else _guess_delimiter(lines)
    lines = [line for line in lines if line.strip()]
    r1, c1, r2, c2 = window
    parsed = []
    for line in lines[r1:None if r2 is None else r2 + 1]:
        row = []
        for field in _split_fields(line, delimiter):
            try:
                value = _to_float(field)
            except ValueError:
                raise ValueError(f"{label}: the file contains non-numeric data ({field.strip()!r})") from None
            row.append(empty if value is None else value)
        parsed.append(row)
    width = max((len(row) for row in parsed), default=0)
    matrix = np.zeros((len(parsed), width))
    for index, row in enumerate(parsed):
        matrix[index, :len(row)] = row
    return matrix[:, c1:None if c2 is None else c2 + 1]


def dlmread(filename, *arguments, emptyvalue=0.0):
    """Read a numeric delimited text file, optionally from a row/column offset or range.

    Call dlmread(file), dlmread(file, delimiter), dlmread(file, delimiter, R, C) or
    dlmread(file, delimiter, range) with zero-based offsets, [r1 c1 r2 c2] or 'A1..B2'.
    Empty fields and ragged ends become emptyvalue (default 0).

    Example: f = tempname() + '.txt'; dlmwrite(f, [[1, 2], [3, 4]]); A = dlmread(f)
    """
    arguments = list(arguments)
    delimiter = None
    if arguments and isinstance(arguments[0], str) and not _RANGE.match(arguments[0].strip() or "?"):
        delimiter = arguments.pop(0)
    return _delimited_matrix(filename, delimiter, _read_window(None, arguments, "dlmread"),
                             float(emptyvalue), "dlmread")


def csvread(filename, *arguments, emptyvalue=0.0):
    """Read a comma-separated numeric file, optionally from a row/column offset or range.

    Call csvread(file), csvread(file, R, C) or csvread(file, R, C, range).

    Example: f = tempname() + '.csv'; csvwrite(f, [[1, 2], [3, 4]]); A = csvread(f)
    """
    return _delimited_matrix(filename, ",", _read_window(None, list(arguments), "csvread"),
                             float(emptyvalue), "csvread")


def importdata(filename, delimiter=None, headerlines=None):
    """Import a delimited text file: a matrix for pure numbers, a structure with a header.

    Leading lines that are not numeric are header lines. With header lines the result
    is a structure with data, textdata and (when the last header line matches the
    columns) colheaders. A file without numeric rows returns its lines as a cell column.

    Example: f = tempname() + '.csv'; writecell([['a', 'b'], [1, 2], [3, 4]], f); S = importdata(f)
    """
    from .container_types_m26 import CellArray, _make_struct

    lines = [line for line in _read_text(filename).splitlines()]
    sep = _delimiter(delimiter) if delimiter is not None else _guess_delimiter(lines)

    def numeric(line):
        try:
            return [math.nan if (v := _to_float(f)) is None else v for f in _split_fields(line, sep)]
        except ValueError:
            return None

    if headerlines is None:
        count = 0
        while count < len(lines) and (not lines[count].strip() or numeric(lines[count]) is None):
            count += 1
    else:
        count = int(headerlines)
        if count < 0:
            raise ValueError("headerlines must be nonnegative")
    header, body = lines[:count], [line for line in lines[count:] if line.strip()]
    rows = [numeric(line) for line in body]
    if not body or any(row is None for row in rows):
        return CellArray((len(lines), 1), lines)
    width = max(len(row) for row in rows)
    data = np.full((len(rows), width), math.nan)
    for index, row in enumerate(rows):
        data[index, :len(row)] = row
    header = [line for line in header if line.strip()]
    if not header:
        return data
    tokens = [_split_fields(line, sep) for line in header]
    columns = max(len(row) for row in tokens)
    text = CellArray((len(tokens), columns),
                     (tokens[r][c] if c < len(tokens[r]) else ""
                      for c in range(columns) for r in range(len(tokens))))
    fields, values = ["data", "textdata"], [data, text]
    if len(tokens[-1]) == width and width > 1:
        fields.append("colheaders")
        values.append(CellArray((1, width), (token.strip() for token in tokens[-1])))
    return _make_struct((1, 1), tuple(fields), [values])


# --------------------------------------------------------------------------- writing text

def writematrix(A, filename, *, Delimiter=",", WriteMode="overwrite"):
    """Write a matrix to a delimited text file (extension .txt is added when missing).

    Options: Delimiter ('comma', 'tab', 'space', 'semi', 'bar' or a character),
    WriteMode ('overwrite' or 'append').

    Example: f = tempname() + '.csv'; writematrix([[1, 2.5], [3, 4]], f)
    """
    delimiter = _delimiter(Delimiter)
    _emit(_write_name(filename), _rows(A, delimiter), delimiter, _mode(WriteMode))


def writecell(C, filename, *, Delimiter=",", WriteMode="overwrite"):
    """Write a cell array of numbers and text to a delimited text file.

    Options: Delimiter and WriteMode as for writematrix.

    Example: f = tempname() + '.csv'; writecell([['name', 'value'], ['a', 1]], f)
    """
    delimiter = _delimiter(Delimiter)
    array = np.asarray(C, dtype=object)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    _emit(_write_name(filename), _rows(array, delimiter), delimiter, _mode(WriteMode))


def writetable(T, filename, *, Delimiter=",", WriteVariableNames=True, WriteRowNames=False,
               WriteMode="overwrite"):
    """Write a table to a delimited text file, with a header line of variable names.

    Options: Delimiter, WriteVariableNames (default true), WriteRowNames (default
    false) and WriteMode ('overwrite' or 'append').

    Example: f = tempname() + '.csv'; writetable(table([1, 2], ['a', 'b'], VariableNames=['n', 's']), f)
    """
    from .tables_m26 import istable

    if not istable(T):
        raise TypeError("A table is required")
    delimiter = _delimiter(Delimiter)
    columns, names = [], []
    for name, column in zip(T.names, T.columns):
        column = np.asarray(column)
        if column.ndim == 1:
            column = column.reshape(-1, 1)
        if column.ndim != 2 or column.shape[0] != T.row_count:
            raise TypeError(f"Variable {name} cannot be written to a text file")
        for index in range(column.shape[1]):
            columns.append(column[:, index])
            names.append(name if column.shape[1] == 1 else f"{name}_{index + 1}")
    rows = [[_format(column[r], delimiter) for column in columns] for r in range(T.row_count)]
    if WriteRowNames and T.row_names is not None:
        rows = [[_format(T.row_names[r], delimiter)] + row for r, row in enumerate(rows)]
        names = ["Row"] + names
    if WriteVariableNames:
        rows.insert(0, [_format(name, delimiter) for name in names])
    _emit(_write_name(filename), rows, delimiter, _mode(WriteMode))


def _dlm_write(command, filename, M, arguments):
    arguments = list(arguments)
    delimiter, precision, append, newline, roff, coff = ",", "%.5g", False, "\n", 0, 0
    positional = []
    while arguments and not (isinstance(arguments[0], str) and arguments[0].startswith("-")
                             or isinstance(arguments[0], str) and arguments[0].casefold() in (
                                 "delimiter", "precision", "newline", "roffset", "coffset")):
        positional.append(arguments.pop(0))
    if positional:
        if isinstance(positional[0], str):
            delimiter = _delimiter(positional.pop(0))
        if positional:
            roff = int(positional.pop(0))
        if positional:
            coff = int(positional.pop(0))
        if positional:
            raise TypeError(f"{command}: too many positional arguments")
    while arguments:
        key = arguments.pop(0)
        if not isinstance(key, str):
            raise TypeError(f"{command}: option names must be text")
        lowered = key.casefold()
        if lowered == "-append":
            append = True
            continue
        if not arguments:
            raise TypeError(f"{command}: option {key!r} needs a value")
        value = arguments.pop(0)
        if lowered == "delimiter":
            delimiter = _delimiter(value)
        elif lowered == "precision":
            precision = value if isinstance(value, str) else int(value)
            if isinstance(precision, str) and "%" not in precision:
                raise ValueError(f"{command}: precision text must be a format such as '%.4f'")
        elif lowered == "newline":
            if str(value).casefold() not in ("pc", "unix", "mac"):
                raise ValueError(f"{command}: newline must be 'pc', 'unix' or 'mac'")
            newline = {"pc": "\r\n", "unix": "\n", "mac": "\r"}[str(value).casefold()]
        elif lowered == "roffset":
            roff = int(value)
        elif lowered == "coffset":
            coff = int(value)
        else:
            raise ValueError(f"{command}: unknown option {key!r}")
    if roff < 0 or coff < 0:
        raise ValueError(f"{command}: offsets must be nonnegative")
    name = _filename(filename)
    if Path(name).suffix.casefold() in _SPREADSHEETS:
        raise ValueError("Spreadsheet files are not supported; use a text extension such as .csv")
    rows = _rows(M, delimiter, precision)
    width = len(rows[0]) + coff if rows else coff
    rows = [[""] * coff + row for row in rows]
    rows = [[""] * width for _ in range(roff)] + rows
    _emit(name, rows, delimiter, "a" if append else "w", newline)


def dlmwrite(filename, M, *arguments):
    """Write a numeric matrix to an ASCII delimited file with at most five significant digits.

    Call dlmwrite(file, M, delimiter, R, C) with row/column offsets, plus options
    'delimiter', 'precision' (digits or '%.4f'), '-append', 'newline', 'roffset', 'coffset'.

    Example: f = tempname() + '.txt'; dlmwrite(f, [[1, 2], [3, 4.123456]], ';', 'precision', 3)
    """
    _dlm_write("dlmwrite", filename, M, arguments)


def csvwrite(filename, M, r=0, c=0):
    """Write a numeric matrix to a comma-separated file, optionally offset by r rows and c columns.

    Example: f = tempname() + '.csv'; csvwrite(f, [[1, 2], [3, 4]])
    """
    _dlm_write("csvwrite", filename, M, (",", r, c))


# --------------------------------------------------------------------------- images

def _pillow():
    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError("Image files require the Pillow package, which is not installed") from None
    return Image


def _image_format(filename):
    name = _filename(filename)
    suffix = Path(name).suffix.casefold()
    if suffix not in _IMAGE_SUFFIXES:
        raise ValueError("Only .png, .jpg, .jpeg and .bmp image files are supported")
    return name, _IMAGE_SUFFIXES[suffix]


def imread(filename):
    """Read a PNG, JPEG or BMP image as uint8 (uint16 for 16-bit grayscale PNG, logical for 1-bit).

    Grayscale files give an m-by-n array and color files m-by-n-by-3. Alpha channels are
    dropped, indexed images are expanded to RGB, and 16-bit color is reduced to uint8.

    Example: f = tempname() + '.png'; imwrite([[0.0, 0.5], [1.0, 0.25]], f); A = imread(f)
    """
    Image = _pillow()
    name, kind = _image_format(filename)
    with Image.open(name, formats=[kind]) as image:
        image.load()
        mode = image.mode
        if mode == "1":
            return np.asarray(image, dtype=bool)
        if mode in ("I;16", "I;16L", "I;16B", "I"):
            data = np.asarray(image)
            return np.clip(data, 0, 65535).astype(np.uint16)
        if mode == "L":
            return np.asarray(image, dtype=np.uint8)
        if mode in ("LA", "La"):
            return np.asarray(image.convert("L"), dtype=np.uint8)
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def imwrite(A, filename, *, Quality=75):
    """Write a grayscale or RGB array to a PNG, JPEG or BMP file.

    uint8 is written as is, double/single are scaled from [0, 1] to 8 bit, logical becomes
    black and white, and uint16 is kept for grayscale PNG (reduced to 8 bit otherwise).
    Quality (0 to 100) applies to JPEG.

    Example: f = tempname() + '.png'; imwrite([[0.0, 0.5, 1.0]], f)
    """
    Image = _pillow()
    name, kind = _image_format(filename)
    array = np.asarray(A)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[2] != 3) or array.size == 0:
        raise ValueError("The image must be m-by-n (grayscale) or m-by-n-by-3 (RGB)")
    quality = int(Quality)
    if not 0 <= quality <= 100:
        raise ValueError("Quality must be between 0 and 100")
    if array.dtype == np.bool_:
        if kind == "PNG" and array.ndim == 2:
            Image.fromarray(array).save(name, format=kind)
            return
        array = array.astype(np.uint8) * 255
    elif array.dtype == np.uint8:
        pass
    elif array.dtype == np.uint16:
        if kind == "PNG" and array.ndim == 2:
            Image.fromarray(array).save(name, format=kind)
            return
        array = np.round(array / 257.0).astype(np.uint8)
    elif array.dtype.kind == "f":
        if not np.isfinite(array).all():
            raise ValueError("Floating-point images must be finite")
        array = np.round(np.clip(array, 0.0, 1.0) * 255).astype(np.uint8)
    else:
        raise TypeError("Image data must be uint8, uint16, logical, double or single")
    Image.fromarray(np.ascontiguousarray(array)).save(name, format=kind, **({"quality": quality}
                                                                         if kind == "JPEG" else {}))


# --------------------------------------------------------------------------- dates

_UNITS = {"day": 1.0, "hour": 1 / 24, "minute": 1 / 1440, "second": 1 / 86400, "millisecond": 1 / 86400000}


def addtodate(d, q, f):
    """Add a quantity of years, months, days, hours, minutes, seconds or milliseconds to datenums.

    f is 'year', 'month', 'day', 'hour', 'minute', 'second' or 'millisecond'. Years and
    months need an integer q and clamp the day to the end of the target month.

    Example: addtodate(datenum(2024, 1, 31), 1, 'month')
    """
    if not isinstance(f, str) or f.casefold() not in (*_UNITS, "year", "month"):
        raise ValueError("f must be 'year', 'month', 'day', 'hour', 'minute', 'second' or 'millisecond'")
    unit = f.casefold()
    serial = np.asarray(d, dtype=float)
    amount = np.asarray(q, dtype=float)
    serial, amount = np.broadcast_arrays(serial, amount)
    if unit in _UNITS:
        result = serial + amount * _UNITS[unit]
    else:
        result = np.empty(serial.shape)
        factor = 12 if unit == "year" else 1
        for index in np.ndindex(serial.shape):
            value, count = serial[index], amount[index]
            if not (math.isfinite(value) and math.isfinite(count)):
                result[index] = math.nan
                continue
            if count != round(count):
                raise ValueError("q must be an integer for 'year' and 'month'")
            whole = math.floor(value)
            try:
                current = date.fromordinal(whole - 366)
            except (ValueError, OverflowError):
                raise ValueError("Date numbers must lie in the years 1 through 9999") from None
            months = current.year * 12 + current.month - 1 + int(count) * factor
            year, month = divmod(months, 12)
            if not 1 <= year <= 9999:
                raise ValueError("The result must lie in the years 1 through 9999")
            day = min(current.day, calendar.monthrange(year, month + 1)[1])
            result[index] = date(year, month + 1, day).toordinal() + 366 + (value - whole)
    return result[()] if result.ndim == 0 else result


def file_io_m33_functions():
    return (fileread, readlines, writematrix, writetable, writecell, csvread, csvwrite, dlmread,
            dlmwrite, importdata, imread, imwrite, addtodate, tempdir, tempname)


def numeric_file_io_m33_groups():
    return {"File I/O": file_io_m33_functions()}
