"""Dense numeric and logical data exchange in Level 5 MAT files."""

import keyword
import os
import re
import tempfile
import zlib
from pathlib import Path

import numpy as np


_VARIABLE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,2047}")
# Keep exports readable by readers that limit variable names to 63 characters.
_LEGACY_NAME_LENGTH = 63
_MAX_DIMENSIONS = 32  # The bundled SciPy MAT reader's dimension limit.
_M_KEYWORDS = frozenset("""
    break case catch classdef continue else elseif end for function global if
    otherwise parfor persistent return spmd switch try while
""".split())
_CLASS_DTYPES = {
    "logical": "bool", "single": "float32", "double": "float64",
    **{name: name for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")},
}
_COMPLEX_DTYPES = {"single": "complex64", "double": "complex128"}
_EXPORT_DTYPES = frozenset((*_CLASS_DTYPES.values(), *_COMPLEX_DTYPES.values()))


class MatFileError(ValueError):
    """The MAT file or a selected variable cannot be exchanged."""


def _validate_name(name):
    if not isinstance(name, str) or not _VARIABLE_NAME.fullmatch(name):
        raise MatFileError(f"Invalid MAT variable name: {name!r}")
    if keyword.iskeyword(name) or name in _M_KEYWORDS:
        raise MatFileError(f"MAT variable name is a reserved Python or .m keyword: {name!r}")


def _export_array(name, value):
    _validate_name(name)
    if len(name) > _LEGACY_NAME_LENGTH:
        raise MatFileError(f"Cannot export {name!r}: use a name of at most {_LEGACY_NAME_LENGTH} characters")
    numeric_input = type(value) in (bool, int, float, complex) or isinstance(value, (np.ndarray, np.generic))
    if not numeric_input or np.ma.isMaskedArray(value):
        raise MatFileError(f"Cannot export {name!r} of type {type(value).__name__}; expected dense numeric or logical data")
    array = np.atleast_2d(value)
    if array.dtype.name not in _EXPORT_DTYPES:
        raise MatFileError(f"Cannot export {name!r} with dtype {array.dtype}")
    if array.ndim > _MAX_DIMENSIONS:
        raise MatFileError(f"Cannot export {name!r} with more than {_MAX_DIMENSIONS} dimensions")
    return np.asarray(array)


def save_mat(path, variables):
    """Validate and atomically write variables to a Level 5 MAT file."""
    from scipy.io import savemat
    from scipy.io.matlab import MatWriteError

    arrays = {name: _export_array(name, value) for name, value in variables.items()}
    descriptor, temporary_name = tempfile.mkstemp(prefix=".pykalkyl-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as temporary:
            savemat(temporary, arrays, format="5")
        os.replace(temporary_name, path)
    except (MatWriteError, OverflowError) as error:
        raise MatFileError(f"Cannot write MAT file {str(path)!r}: {error}") from error
    finally:
        Path(temporary_name).unlink(missing_ok=True)


def _import_array(name, value, shape, mat_class):
    if type(value) is not np.ndarray or value.shape != shape or value.dtype.kind not in "biufc":
        raise MatFileError(f"Cannot read dense numeric or logical data for {name!r}")
    dtypes = _COMPLEX_DTYPES if value.dtype.kind == "c" else _CLASS_DTYPES
    if mat_class not in dtypes:
        raise MatFileError(f"Cannot import complex MAT {mat_class} variable {name!r}")
    # SciPy can narrow 32-bit integer payloads to complex64 before returning them.
    if mat_class == "double" and value.dtype == np.dtype("complex64"):
        raise MatFileError(f"Cannot safely recover complex MAT double {name!r} from 32-bit storage")
    # MAT files may use a smaller on-disk dtype than the declared array class.
    try:
        return value.astype(dtypes[mat_class], casting="same_value", copy=False)
    except ValueError as error:
        raise MatFileError(f"Cannot represent the values of {name!r} as MAT {mat_class}") from error


def load_mat(path, names=()):
    """Read selected variables, preserving shapes and supported array classes."""
    from scipy.io import loadmat, whosmat
    from scipy.io.matlab import MatReadError, matfile_version

    for name in names:
        _validate_name(name)
    with path.open("rb") as stream:
        try:
            version, _ = matfile_version(stream)
            if version == 2:
                raise MatFileError("MAT files in version 7.3 (HDF5) format are unsupported. Save a Level 5 file (version 7 or earlier).")
            if version == 0:
                raise MatFileError("Version 4 MAT files are unsupported. Save a Level 5 file (version 5 to 7).")

            # Check the class and shape before asking SciPy to decode any data.
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            entries = whosmat(stream)
            # SciPy reads one byte and rewinds to detect the end of the stream.
            if stream.tell() >= size:
                raise MatFileError("Truncated MAT file")
            metadata = {name: (shape, mat_class) for name, shape, mat_class in entries}
            if len(metadata) != len(entries):
                raise MatFileError("MAT file has duplicate variable names")

            selected = list(dict.fromkeys(names)) if names else list(metadata)
            for name in selected:
                _validate_name(name)
                if name not in metadata:
                    raise MatFileError(f"MAT file has no variable named {name!r}")
                shape, mat_class = metadata[name]
                if mat_class not in _CLASS_DTYPES:
                    raise MatFileError(f"Unsupported MAT class {mat_class!r} for variable {name!r}")
                if len(shape) < 2 or any(dimension < 0 for dimension in shape):
                    raise MatFileError(f"Invalid MAT array shape for variable {name!r}")

            # mat_dtype=True casts complex values to real in the bundled SciPy.
            # Restore the array classes from metadata after loading instead.
            data = loadmat(stream, variable_names=selected, mat_dtype=False, squeeze_me=False,
                           spmatrix=False, verify_compressed_data_integrity=True)
            return {name: _import_array(name, data.get(name), *metadata[name]) for name in selected}
        except MatFileError:
            raise
        except (MatReadError, OSError, ValueError, TypeError, IndexError, OverflowError, zlib.error) as error:
            raise MatFileError(f"Cannot read MAT file {str(path)!r}: {error}") from error
