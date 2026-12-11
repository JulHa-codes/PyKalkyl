"""Expose inline XML block models (versions 1 and 2) to MCP clients."""

from math import isfinite


MAX_ROWS = 20_000
DEFAULT_ROWS = 1_000


def _error(message):
    from .model import ModelError

    return ModelError(message)


def _arguments(arguments, expected):
    if arguments.keys() - expected:
        raise _error("Unexpected model tool argument")
    xml = arguments.get("xml")
    if not isinstance(xml, str):
        raise _error("xml must be a string containing the model document")
    return xml


def _is_v2(xml):
    from .model_api import xml_version

    return xml_version(xml) == "2"


def _compile(xml):
    from .model import compile_model
    from .model_xml import parse_model

    return compile_model(parse_model(xml))


def _port_names(plan, indices):
    return [plan.blocks[index].id for index in indices]


def _guard(call):
    """Report engine failures of version 2 models as tool errors."""
    def guarded(arguments):
        try:
            return call(arguments)
        except (TypeError, ArithmeticError, IndexError, KeyError) as error:
            raise _error(f"Model error: {error or type(error).__name__}") from None
    return guarded


def _validate(arguments):
    xml = _arguments(arguments, {"xml"})
    if _is_v2(xml):
        from .model_api import summary_v2

        return summary_v2(xml)
    from .model_xml import MODEL_VERSION

    plan = _compile(xml)
    return {
        "version": MODEL_VERSION,
        "inputs": _port_names(plan, plan.inputs),
        "outputs": _port_names(plan, plan.outputs),
        "states": _port_names(plan, plan.delays),
    }


def _flat(outputs):
    """Flatten Simulator.step outputs (a float per width-1 Output, a tuple per vector Output)."""
    values = []
    for item in outputs:
        values.extend(item if isinstance(item, (tuple, list)) else (item,))
    return [float(value) for value in values]


def _steps(xml, rows):
    from .model import Simulator

    plan = _compile(xml)
    simulator = Simulator(plan)
    values = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, list):
            raise _error(f"Row {index}: expected an array")
        try:
            outputs = simulator.step(row)
        except ValueError as error:
            raise _error(f"Row {index}: {error}") from error
        outputs = _flat(outputs)
        if not all(map(isfinite, outputs)):
            raise _error(f"Row {index}: model produced a non-finite output")
        values.append(outputs)
    return {"outputs": _port_names(plan, plan.outputs), "values": values}


def _series(xml, rows, stop_time, max_rows):
    import numpy as np

    from . import model_api

    inputs = None
    if rows is not None:
        if not all(isinstance(row, list) and all(type(value) in (int, float) for value in row) for row in rows):
            raise _error("inputs must be an array of rows of real numbers")
        inputs = np.array(rows, dtype=float)
    if stop_time is not None and (type(stop_time) not in (int, float) or not isfinite(stop_time)):
        raise _error("stop_time must be a finite number")
    if max_rows is None:
        max_rows = DEFAULT_ROWS
    if type(max_rows) is not int or not 2 <= max_rows <= MAX_ROWS:
        raise _error(f"max_rows must be an integer from 2 to {MAX_ROWS}")
    from .model import compile_model, simulate

    plan = compile_model(model_api.parse_model(xml))
    result = simulate(plan, stop_time=stop_time, inputs=inputs)  # read-only: FileSink files are not written
    total = len(result.time)
    series = model_api.result_json(result, max_rows)
    names = list(series["outputs"])
    values = [list(row) for row in zip(*series["outputs"].values())] if names else [[] for _ in series["time"]]
    time = series["time"]
    steps = [b - a for a, b in zip(time, time[1:])]
    uniform = not steps or max(steps) - min(steps) <= 1e-9 * max(1.0, abs(time[-1]))
    payload = {"outputs": names, "values": values, "time": time, "logged": series["logged"],
               "widths": series["widths"], "rows": total, "returned": len(time),
               "variable_step": not uniform}
    charts = model_api.chart_states(plan, result)
    if charts:
        payload["charts"] = charts
    return payload


def _simulate(arguments):
    xml = _arguments(arguments, {"xml", "inputs", "stop_time", "max_rows"})
    rows = arguments.get("inputs")
    if rows is not None and not isinstance(rows, list):
        raise _error("inputs must be an array of input rows")
    if not _is_v2(xml) and rows is not None:
        if arguments.keys() & {"stop_time", "max_rows"}:
            raise _error("stop_time and max_rows apply to time-series simulation; omit inputs for version 1")
        return _steps(xml, rows)
    return _series(xml, rows, arguments.get("stop_time"), arguments.get("max_rows"))


def _blocks(arguments):
    if arguments:
        raise _error("model_blocks takes no arguments")
    from .model_api import library_entries

    return {"blocks": library_entries()}


def _chart_source(arguments):
    """Model text from ``xml`` (inline document) or ``file`` (path of a model file), exactly one of them."""
    if arguments.keys() - {"xml", "file", "block"}:
        raise _error("Unexpected model tool argument")
    xml, file = arguments.get("xml"), arguments.get("file")
    if (xml is None) == (file is None):
        raise _error("Pass either xml (the model document) or file (a model file path)")
    if xml is not None:
        if not isinstance(xml, str):
            raise _error("xml must be a string containing the model document")
        return xml
    if not isinstance(file, str) or not file:
        raise _error("file must be a model file path")
    from pathlib import Path

    try:
        return Path(file).expanduser().read_bytes()
    except OSError as error:
        raise _error(f"Cannot read {file}: {error.strerror or error}") from None


def _chart_blocks(model, prefix=""):
    """``(path, block)`` of every StateMachine block, recursing into submodels; paths use '/'."""
    for block in model.blocks:
        path = prefix + block.id
        if block.kind == "StateMachine":
            yield path, block
        if block.system is not None:
            yield from _chart_blocks(block.system, path + "/")


def _chart(arguments):
    from .model_api import chart_summary, parse_model
    from .model_blocks import port_counts
    from .model_chart import Chart, validate_chart

    text = _chart_source(arguments)
    model = parse_model(text, draft=True)
    charts = dict(_chart_blocks(model))
    wanted = arguments.get("block")
    if wanted is not None and not isinstance(wanted, str):
        raise _error("block must be the path of a StateMachine block such as 'light' or 'sub/light'")
    if wanted is None:
        if len(charts) != 1:
            raise _error(f"The model has {len(charts)} StateMachine blocks ({', '.join(charts) or 'none'}); pass block")
        wanted = next(iter(charts))
    path = wanted.replace(".", "/")
    if path not in charts:
        raise _error(f"No StateMachine block {wanted!r}; StateMachine blocks: {', '.join(charts) or 'none'}")
    block = charts[path]
    chart = block.chart if block.chart is not None else Chart()
    params = dict(block.params)
    errors = []
    try:
        validate_chart(chart, path.replace("/", "."), draft=False)
    except ValueError as error:
        errors.append(str(error) or type(error).__name__)
    try:
        inputs, outputs = port_counts("StateMachine", params, chart=chart)
    except ValueError as error:
        inputs = outputs = None
        errors.append(str(error) or type(error).__name__)
    return {"block": path, "charts": list(charts), "state_output": params.get("state_output", "off"),
            "sample_time": block.sample_time, "inputs": inputs, "outputs": outputs, **chart_summary(chart),
            "errors": errors}


def _codegen(arguments):
    xml = _arguments(arguments, {"xml"})
    if _is_v2(xml):
        from .model_api import generate_c_xml

        return {"source": generate_c_xml(xml)}
    from .model_c import generate_c

    return {"source": generate_c(_compile(xml))}


_XML = {"type": "string", "description": "The full PyKalkyl XML document (version 1 or 2) as text."}
_PORTS = {"type": "array", "items": {"type": "string"}}
_ROWS = {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}
_SERIES = {"type": "object", "additionalProperties": {
    "type": "array", "items": {"anyOf": [{"type": "number"}, {"type": "array", "items": {"type": "number"}}]}}}
_READ_ONLY = {"readOnlyHint": True, "openWorldHint": False}
_SIGNALS = {"type": "array", "items": {
    "type": "object",
    "properties": {"block": {"type": "string"}, "output": {"type": "integer"}, "width": {"type": "integer"}},
    "required": ["block", "output", "width"],
}}
_WIDTHS = {"type": "object", "additionalProperties": {"type": "integer"}}
_SIGNALS["items"]["properties"]["names"] = {
    "type": "array", "description": "Bus element names of a bus signal (dotted for nested buses).",
    "items": {"type": "object", "properties": {"name": {"type": "string"}, "width": {"type": "integer"}},
              "required": ["name", "width"]},
}
_CHARTS = {"type": "object", "description": "Active states (dotted paths) of every StateMachine block at the end.",
           "additionalProperties": {"type": "array", "items": {"type": "string"}}}
_NULLABLE_TEXT = {"type": ["string", "null"]}
_NULLABLE_NUMBER = {"type": ["number", "null"]}
_CHART_SCHEMA = {
    "type": "object",
    "properties": {
        "block": {"type": "string"}, "charts": _PORTS, "state_output": {"type": "string"},
        "sample_time": _NULLABLE_NUMBER,
        "inputs": {"type": ["integer", "null"]}, "outputs": {"type": ["integer", "null"]},
        "data": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "scope": {"type": "string"}, "port": {"type": ["integer", "null"]},
            "initial": _NULLABLE_NUMBER, "value": _NULLABLE_NUMBER}}},
        "states": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "path": {"type": "string"}, "parent": _NULLABLE_TEXT,
            "depth": {"type": "integer"}, "entry": {"type": "string"}, "during": {"type": "string"},
            "exit": {"type": "string"}, "decomposition": {"type": "string"}, "history": {"type": "boolean"},
            "position": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]}}}},
        "transitions": {"type": "array", "items": {"type": "object", "properties": {
            "index": {"type": "integer"}, "source": _NULLABLE_TEXT, "target": {"type": "string"},
            "label": {"type": "string"},
            "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}}},
        "errors": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["block", "charts", "data", "states", "transitions", "errors"],
    "additionalProperties": False,
}
_PORT_RULE = {
    "description": "Declarative port counts: inputs/outputs are an integer or an expression "
                   "({param}, {length}, {sum}, {if: {param, in|not_in|empty}, then, else}, {blocks}); "
                   "null when the rule cannot be expressed.",
    "anyOf": [{"type": "object"}, {"type": "null"}],
}

TOOLS = (
    ({
        "name": "model_validate",
        "description": "Validate an inline XML block model and list its input, output, and state names; "
                       "version 2 models also report the width of every signal (signals).",
        "inputSchema": {
            "type": "object",
            "properties": {"xml": _XML},
            "required": ["xml"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"version": {"type": "integer"}, "inputs": _PORTS, "outputs": _PORTS, "states": _PORTS,
                           "signals": _SIGNALS},
            "required": ["version", "inputs", "outputs", "states"],
            "additionalProperties": False,
        },
        "annotations": _READ_ONLY,
    }, _guard(_validate)),
    ({
        "name": "model_simulate",
        "description": (
            "Simulate an inline XML block model. Version 1 with inputs: one step per input row. "
            "Otherwise a time series over the configured time (optional stop_time) with the model's "
            "solver; fixed-step or variable-step (ode45/ode23: time is not equidistant, "
            "variable_step is true). values holds one row of top-level output columns per returned "
            "time; vector signals are split into columns name(1), name(2), ... and widths gives each "
            "signal's width. logged holds VariableSink, SignalPlot and FileSink columns (files are not written). "
            "StateMachine block outputs are ordinary signals; charts gives the active states of every StateMachine block "
            "at the end. Long results are decimated "
            "to max_rows rows (default 1000), always keeping the final row; rows reports the full length."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "xml": _XML,
                "inputs": {**_ROWS, "description": "Version 1: one row per step. Version 2 (fixed step): one row "
                                                   "per time step (N+1 rows) with one column per top-level "
                                                   "Input element."},
                "stop_time": {"type": "number", "description": "Override the configured stop time."},
                "max_rows": {"type": "integer", "minimum": 2, "maximum": MAX_ROWS},
            },
            "required": ["xml"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"outputs": _PORTS, "values": _ROWS, "time": {"type": "array", "items": {"type": "number"}},
                           "logged": _SERIES, "widths": _WIDTHS, "rows": {"type": "integer"},
                           "returned": {"type": "integer"}, "variable_step": {"type": "boolean"},
                           "charts": _CHARTS},
            "required": ["outputs", "values"],
            "additionalProperties": False,
        },
        "annotations": _READ_ONLY,
    }, _guard(_simulate)),
    ({
        "name": "model_blocks",
        "description": "List the block library: type, category, description, parameters with defaults, port "
                       "counts (-1 means the count depends on parameters) and the port rule that computes "
                       "variable counts from the parameters.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "outputSchema": {
            "type": "object",
            "properties": {"blocks": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string"}, "category": {"type": "string"},
                    "params": {"type": "array", "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "default": {"type": "string"}},
                        "required": ["name", "default"],
                    }},
                    "inputs": {"type": "integer"}, "outputs": {"type": "integer"},
                    "description": {"type": "string"}, "port_rule": _PORT_RULE,
                },
                "required": ["type", "category", "params", "inputs", "outputs"],
            }}},
            "required": ["blocks"],
            "additionalProperties": False,
        },
        "annotations": _READ_ONLY,
    }, _guard(_blocks)),
    ({
        "name": "model_codegen",
        "description": "Generate self-contained C11 source (pykalkyl_init/pykalkyl_step) from an inline XML block model.",
        "inputSchema": {
            "type": "object",
            "properties": {"xml": _XML},
            "required": ["xml"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"source": {"type": "string"}},
            "required": ["source"],
            "additionalProperties": False,
        },
        "annotations": _READ_ONLY,
    }, _guard(_codegen)),
    ({
        "name": "model_chart",
        "description": "Describe a state chart (StateMachine block) of a model given inline (xml) or as a file path "
                       "(file): data (name, scope input/output/local/parameter, port, initial, value), "
                       "states (id, dotted path, parent, entry/during/exit actions, decomposition, history, "
                       "position) and transitions in evaluation order (source null = default transition, "
                       "label [condition]{condition_action}/transition_action). block selects the chart "
                       "('light' or 'sub/light'; optional when the model has one chart). Unfinished models "
                       "are read in draft mode; errors lists what full validation of the chart reports.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "xml": _XML,
                "file": {"type": "string", "description": "Path of a model XML file (instead of xml)."},
                "block": {"type": "string", "description": "Path of the StateMachine block inside the model."},
            },
            "additionalProperties": False,
        },
        "outputSchema": _CHART_SCHEMA,
        "annotations": _READ_ONLY,
    }, _guard(_chart)),
)
