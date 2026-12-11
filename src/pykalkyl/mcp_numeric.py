"""MCP tools backed by the shared function handbook and numerical wrappers."""

from math import isfinite, isnan

import numpy as np

from . import catalog
from .calendar_types_m25 import TAGS, decode_temporal, encode_temporal
from .container_types_m26 import CONTAINER_TAGS, decode_container, encode_container
from .text_chars_m26 import decode_char, encode_char


# File access is not offered to remote MCP clients.
_FILE_FUNCTIONS = frozenset(("fileread", "readlines", "writematrix", "writetable", "writecell", "csvread",
                             "csvwrite", "dlmread", "dlmwrite", "importdata", "imread", "imwrite"))
_CALLBACK_FUNCTIONS = frozenset(("fminbnd", "fminsearch", "fzero", "lsqcurvefit", "lsqnonlin",
                                 "ode45", "ode15s", "fsolve", "fminunc", "fmincon",
                                 "fgoalattain", "fminimax", "patternsearch", "ga", "particleswarm",
                                 "simulannealbnd", "fseminf", "createOptimProblem", "makelut", "bootstrp", "bootci", "jackknife",
                                 "crossval", "sequentialfs"))
_MODEL_FUNCTIONS = frozenset(("tf", "pole", "zero", "dcgain", "evalfr", "step",
                              "csapi", "csaps", "fnval", "fnder", "fnint", "fitlm", "ss",
                              "zpk", "c2d", "isstable", "freqresp", "bode", "impulse", "lsim",
                              "tfdata", "ssdata", "zpkdata", "feedback", "series", "parallel",
                              "append", "initial", "csape", "spapi", "fnbrk", "isproper", "issiso",
                              "isct", "isdt", "isstatic", "order", "ss2ss", "gram", "balreal",
                              "minreal", "pid", "pidstd", "d2c", "damp", "pzmap", "nichols",
                              "nyquist", "sigma", "bandwidth", "spmak", "ppmak", "spap2", "fnrfn",
                              "fnzeros", "fnxtr", "fncmb", "d2d", "hsvd", "covar", "estim", "reg",
                              "xelim", "fittype", "fit", "coeffvalues", "confint", "predint",
                              "fn2fm", "fntlr", "fnmin", "spaps", "kalman", "lqgreg", "lqi",
                              "augstate", "xperm", "balred", "rss", "drss", "sminreal", "modred",
                              "cvpartition", "fitcknn", "fitcnb", "fitcdiscr",
                              "allmargin", "getGainCrossover", "rlocus", "iopzmap", "lqry", "lqg",
                              "thiran", "filt", "stabsep", "freqsep", "hasdelay", "hasInternalDelay",
                              "totaldelay", "absorbDelay", "nmodels", "isParametric", "isuncertain",
                              "getPeakGain", "getPassiveIndex", "isPassive", "hinfnorm", "ncfmargin",
                              "diskmargin", "makeweight", "era", "n4sid", "cfit", "argnames", "indepnames",
                              "dependnames", "numargs", "numcoeffs", "islinear", "category",
                              "probnames", "probvalues", "formula", "differentiate", "integrate",
                              "fnjmp",
                              "modalreal", "compreal", "dss2ss", "dss", "dssdata", "prescale", "kalmd", "repsys", "lft", "sumblk", "spectralfact", "frd", "frdata", "fnorm", "fselect", "fcat", "fdel", "idfrd", "spafdr", "canon", "pid2", "pidstd2", "piddata", "pidstddata", "piddata2", "pidstddata2", "pidtune", "augw", "h2syn", "hinfsyn", "mixsyn", "loopsens", "lncf", "rncf", "mkfilter", "idss", "idssdata", "ssest", "tfest"))
# M34: callbacks and model-valued commands are only usable inside a Python session.
_CALLBACK_FUNCTIONS |= frozenset((
    "mlecov", "permutationImportance", "partialDependence", "shapley", "mhsample", "slicesample",
    "MultiStart", "GlobalSearch", "feval"))
_MODEL_FUNCTIONS |= frozenset((
    "newknt", "chgTimeUnit", "bodemag", "BalancedTruncation", "ModalTruncation", "NCFBalancedTruncation",
    "reducespec", "getrom", "connect", "lqgtrack", "extendedKalmanFilter", "unscentedKalmanFilter",
    "particleFilter", "predict", "correct", "ssregest", "noise2meas", "idtf", "findstates", "mpc",
    "mpcstate", "mpcmove", "mpcmoveAdaptive", "getconstraint", "setconstraint", "getname", "setname",
    "setterminal", "setoutdist", "getoutdist", "getEstimator", "setEstimator", "mpcprops", "review",
    "ncfsyn",
    # Linear matrix inequality systems are Python-side structures holding arrays.
    "setlmis", "lmivar", "newlmi", "lmiterm", "getlmis", "lminbr", "matnbr", "decnbr", "decinfo",
    "dec2mat", "mat2dec", "evallmi", "showlmi", "lmiinfo", "dellmi", "delmvar", "setmvar", "feasp",
    "mincx", "gevp"))

# M36/M37: Optimizer Studio results and Network Lab networks are Python-side objects.
_MODEL_FUNCTIONS |= frozenset((
    "optimizer_solve", "optimizer_report", "network_create", "network_train", "network_predict",
    "network_evaluate", "network_summary", "NetworkBuilder"))
_FILE_FUNCTIONS |= frozenset(("network_save", "network_load"))

_NONFINITE = {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf")}
_READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}
_NUMBER_ENCODING = (
    'Use {"real": r, "imag": i} for complex numbers and '
    '{"nonfinite": "NaN"}, {"nonfinite": "Infinity"}, or '
    '{"nonfinite": "-Infinity"} for non-finite real values. '
    "Arrays and multiple return values are encoded as JSON arrays. "
    'Structures use JSON objects. Sparse matrices use {"sparse": {shape, rows, columns, '
    'values, dtype, capacity}} with 1-based coordinates. Datetimes and durations use '
    '{"datetime_value": {shape, data}} or {"duration_value": {shape, data}} with a flat '
    'array of microsecond counts and null for missing entries. Use returned cell_value, '
    'struct_value, table_value and char_value objects as arguments to other commands.'
)


def _real_value(value):
    if type(value) in (int, float):
        if isinstance(value, float) and not isfinite(value):
            raise ValueError("Encode non-finite numbers using a nonfinite object")
        return value
    if isinstance(value, dict) and value.keys() == {"nonfinite"}:
        label = value["nonfinite"]
        if isinstance(label, str) and label in _NONFINITE:
            return _NONFINITE[label]
    raise ValueError("Real number or a valid nonfinite object is required")


def _decode_value(value):
    if isinstance(value, list):
        return [_decode_value(item) for item in value]
    if isinstance(value, dict):
        if value.keys() == {"real", "imag"}:
            return complex(_real_value(value["real"]), _real_value(value["imag"]))
        if value.keys() == {"nonfinite"}:
            return _real_value(value)
        if len(value) == 1:
            tag = next(iter(value))
            if tag in CONTAINER_TAGS:
                return decode_container(value, _decode_value)
            if tag == "char_value":
                return decode_char(value[tag])
            if tag in TAGS:
                return decode_temporal(value)
        if value.keys() == {"sparse"}:
            from .sparse_m24 import sparse_from_payload

            return sparse_from_payload(_decode_value(value["sparse"]))
        return {key: _decode_value(item) for key, item in value.items()}
    if isinstance(value, float):
        return _real_value(value)
    return value


def _encode_value(value):
    container = encode_container(value)
    if container is not None:
        return _encode_value(container)
    characters = encode_char(value)
    if characters is not None:
        return characters
    temporal = encode_temporal(value)
    if temporal is not None:
        return temporal
    if isinstance(value, np.ndarray):
        return _encode_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_encode_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _encode_value(item) for key, item in value.items()}
    if isinstance(value, (complex, np.complexfloating)):
        return {"real": _encode_value(value.real), "imag": _encode_value(value.imag)}
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if isfinite(number):
            return number
        label = "NaN" if isnan(number) else ("-Infinity" if number < 0 else "Infinity")
        return {"nonfinite": label}
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if type(value) in (bool, int, str, type(None)):
        return value
    from .sparse_m24 import issparse, sparse_payload

    if issparse(value):
        return {"sparse": _encode_value(sparse_payload(value))}
    raise ValueError(f"Cannot represent a {type(value).__name__} result as a numerical JSON value")


def _function_help(arguments):
    if arguments.keys() - {"query"}:
        raise ValueError("function_help accepts only query")
    query = arguments.get("query", "")
    if not isinstance(query, str):
        raise ValueError("query must be a string")

    entries = catalog.help_entries(query)
    names = catalog.numeric_functions().keys() - _CALLBACK_FUNCTIONS - _MODEL_FUNCTIONS - _FILE_FUNCTIONS
    return {"entries": entries,
            "callableFunctions": [entry["name"] for entry in entries if entry["name"] in names]}


def _numeric_call(arguments):
    if arguments.keys() - {"name", "args", "kwargs"}:
        raise ValueError("numeric_call accepts only name, args, and kwargs")
    name = arguments.get("name")
    args = arguments.get("args", [])
    kwargs = arguments.get("kwargs", {})
    if not isinstance(name, str):
        raise ValueError("name must be a string")
    if not isinstance(args, list) or not isinstance(kwargs, dict):
        raise ValueError("args must be an array and kwargs must be an object")

    function = catalog.numeric_functions().get(name)
    if function is None:
        raise ValueError(f"Unknown numerical function {name!r}")
    if name in _CALLBACK_FUNCTIONS:
        raise ValueError(f"{name} requires a Python callback and cannot be called through MCP")
    if name in _MODEL_FUNCTIONS:
        raise ValueError(f"{name} uses numerical model objects in a Python session")
    if name in _FILE_FUNCTIONS:
        raise ValueError(f"{name} reads or writes files and is not available through MCP")
    if name in {"griddedInterpolant", "scatteredInterpolant"} and kwargs.get("query") is None:
        raise ValueError(f"{name} requires query when called through MCP")
    if name == "filter" and len(args) < 3 and "x" not in kwargs:
        raise ValueError("Digital filtering requires an input signal x")

    try:
        positional = [_decode_value(value) for value in args]
        named = {key: _decode_value(value) for key, value in kwargs.items()}
        return {"value": _encode_value(function(*positional, **named))}
    except (TypeError, ValueError, ArithmeticError, MemoryError, RecursionError) as error:
        raise ValueError(f"{name}: {error or type(error).__name__}") from None


TOOLS = (
    ({
        "name": "function_help",
        "description": (
            "Search the PyKalkyl function handbook by name, category, or keywords. "
            "callableFunctions identifies the matches available through numeric_call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "additionalProperties": False,
        },
        "annotations": _READ_ONLY,
    }, _function_help),
    ({
        "name": "numeric_call",
        "description": (
            "Call a PyKalkyl numerical function from function_help's callableFunctions. "
            "The return value is under value. " + _NUMBER_ENCODING
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "PyKalkyl numerical function name."},
                "args": {"type": "array", "description": "Positional arguments."},
                "kwargs": {"type": "object", "description": "Named arguments."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        "annotations": _READ_ONLY,
    }, _numeric_call),
)
