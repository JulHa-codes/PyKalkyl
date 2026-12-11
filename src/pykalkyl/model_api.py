"""Scripting API for PyKalkyl block diagram models.

Models live in an in-memory registry that belongs to one session. Handles are
model names (``"plant"``) and block paths (``"plant/ctrl/gain"``); ports are
written ``"block/1"`` (``"sub/Enable"`` and ``"sub/Trigger"`` address the extra
inputs of conditional submodels). Reading and writing go through the engine
(MODELING.md M29/M30): ``parse_model(..., draft=True)`` loads unfinished
diagrams, ``model_to_xml``/``save_model`` write them, ``compile_model`` and
``simulate`` run them, and ``model_blocks.LIBRARY``/``port_counts`` describe the
blocks. Library paths such as ``'pykalkyl/Continuous-Time/PID Controller'`` and block names
are translated generically: a normalized match against the library types first,
then the alias table ``TYPE_ALIASES``. Engine modules are imported lazily so that
a session starts even while no model is used.
"""

import copy
import itertools
import json
import math
import re
from collections import namedtuple
from dataclasses import dataclass, field
from functools import lru_cache
from numbers import Real
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree
from xml.sax.saxutils import quoteattr

import numpy as np


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_LAYOUT = ("x", "y", "width", "height")
# Model settings: XML <config> attribute -> value shown by get_property when the attribute is absent.
_CONFIG_DEFAULTS = {
    "solver": "ode4", "fixed_step": "0.01", "start_time": "0", "stop_time": "10",
    "rel_tol": "1e-3", "abs_tol": "1e-6", "max_step": "auto", "initial_step": "auto",
    "zero_crossing": "on", "refine": "1", "external_input": "",
}
_CONFIG_NAMES = {
    "solver": "solver", "fixedstep": "fixed_step", "starttime": "start_time",
    "stoptime": "stop_time", "reltol": "rel_tol", "abstol": "abs_tol", "maxstep": "max_step",
    "initialstep": "initial_step", "zerocrossing": "zero_crossing",
    "refine": "refine", "externalinput": "external_input",
}
_SOLVERS = {"ode1": "ode1", "ode2": "ode2", "ode4": "ode4", "ode45": "ode45", "ode23": "ode23",
            "discrete": "discrete"}
_ZERO_CROSSING = {"on": "on", "off": "off", "1": "on", "0": "off"}

# Alternative block names (normalized: lower case without spaces, '-', '_') -> library type, optionally with
# parameters set on the new block. Entries whose type is not registered are ignored.
TYPE_ALIASES = {
    "in": "Input", "inputport": "Input", "out": "Output", "outputport": "Output",
    "sinewave": "Sine", "add": "Sum", "subtract": ("Sum", {"signs": "+-"}), "sumofelements": ("Sum", {"signs": "+"}),
    "divide": ("Product", {"ops": "*/"}), "productofelements": ("Product", {"ops": "*"}),
    "enable": "EnableInput", "trigger": "TriggerInput",
    "pidcontroller": "PID", "discretepidcontroller": "DiscretePID",
    "lookuptable": "Lookup1D", "1dlookuptable": "Lookup1D", "2dlookuptable": "Lookup2D",
    "function": "Expression", "squareroot": "Sqrt", "tappeddelayline": "TappedDelay",
    "zeropolegain": "ZPK", "discretezeropolegain": "DiscreteZPK", "statechart": "StateMachine",
}
# Submodel templates (created with In1 -> Out1 and the port blocks).
_SUBSYSTEM_TEMPLATES = {
    "enabledsubmodel": ("EnableInput",), "triggeredsubmodel": ("TriggerInput",),
    "enabledandtriggeredsubmodel": ("EnableInput", "TriggerInput"),
}
# Alternative parameter names (normalized) -> library parameter; used only when the block has that parameter.
PARAM_ALIASES = {
    "initialcondition": "initial", "x0": "initial", "upperlimit": "upper", "lowerlimit": "lower",
    "inputs": ("signs", "ops"), "delaytime": "delay", "expr": "expression",
    "proportional": "P", "integral": "I", "derivative": "D", "ts": "sample_time",
    "dimensions": "width",
}

Line = namedtuple("Line", "system source target")


def _fail(message):
    from .model import ModelError

    raise ModelError(message)


def _engine():
    from . import model

    return model


def parse_model(xml, draft=False):
    """Parse version 1 or 2 XML with the engine (``model.parse_model``); draft mode accepts unfinished diagrams."""
    return _engine().parse_model(xml, draft=draft)


def model_to_xml(model):
    """Serialize an engine model (drafts included) as version 2 XML (``model.model_to_xml``)."""
    return _engine().model_to_xml(model)


def _library():
    from .model_blocks import LIBRARY

    return LIBRARY


def _defaults(kind):
    spec = _library().get(kind)
    return dict(spec.params) if spec is not None else {}


def xml_version(data):
    """Return the ``version`` attribute of the root element, or None if unreadable."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    parser = ElementTree.XMLPullParser(events=("start",))
    try:
        parser.feed(data[:65536])
        for _, element in parser.read_events():
            return element.get("version") if element.tag == "model" else None
    except ElementTree.ParseError:
        return None
    return None


# ----------------------------------------------------------------------------- port rules

# Declarative port rules (JSON-serializable, evaluated by the desktop editor without Python):
#   rule  := {"inputs": expr, "outputs": expr}
#   expr  := integer
#          | {"param": name}                         integer value of a count parameter
#          | {"length": name}                        characters of a signs/ops text, elements of a vector
#          | {"sum": [expr, ...]}
#          | {"if": cond, "then": expr, "else": expr}
#          | {"blocks": [type, ...]}                 Submodel: number of inner blocks of these types
#   cond  := {"param": name, "in": [text, ...]} | {"param": name, "not_in": [text, ...]}
#          | {"param": name, "empty": true}          vector text without elements ("[]" or blank)
# Parameter texts are trimmed; a missing parameter uses the library default.

def _flag(name, values, negate=False):
    return {"if": {"param": name, "not_in" if negate else "in": list(values)}, "then": 1, "else": 0}


_KNOWN_RULES = {
    "FMU": {"inputs": {"param": "inputs"}, "outputs": {"param": "outputs"}},  # counts filled from the .fmu file
    "Sum": {"inputs": {"length": "signs"}, "outputs": 1},
    "Product": {"inputs": {"length": "ops"}, "outputs": 1},
    "LogicGate": {"inputs": {"if": {"param": "operator", "in": ["NOT"]}, "then": 1,
                                   "else": {"param": "inputs"}}, "outputs": 1},
    "Integrator": {"inputs": {"sum": [1, _flag("reset", ["none"], True), _flag("initial_source", ["external"])]},
                   "outputs": 1},
    "DiscreteIntegrator": {"inputs": {"sum": [1, _flag("reset", ["none"], True),
                                              _flag("initial_source", ["external"])]}, "outputs": 1},
    "VectorSplit": {"inputs": 1, "outputs": {"if": {"param": "widths", "empty": True}, "then": {"param": "outputs"},
                                       "else": {"length": "widths"}}},
    "Unbundle": {"inputs": 1, "outputs": {"if": {"param": "output_as_bus", "in": ["on"]}, "then": 1,
                                             "else": {"count": "signals"}}},
}
_SUBSYSTEM_RULE = {"inputs": {"blocks": ["Input", "EnableInput", "TriggerInput"]}, "outputs": {"blocks": ["Output"]}}


def _vector_length(text):
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        return len([item for item in re.split(r"[\s,;]+", text[1:-1].strip()) if item])
    return 0 if not text else 1


def evaluate_port_rule(rule, params=None, inner_types=()):
    """Evaluate a declarative port rule for parameter texts (missing ones are defaults): (inputs, outputs)."""
    params = params or {}

    def text(name):
        return str(params.get(name, "")).strip()

    def condition(cond):
        value = text(cond["param"])
        if cond.get("empty"):
            return _vector_length(value) == 0
        if "in" in cond:
            return value in cond["in"]
        return value not in cond["not_in"]

    def value(expr):
        if isinstance(expr, bool):
            raise ValueError("invalid port rule")
        if isinstance(expr, int):
            return expr
        if "param" in expr:
            return int(float(text(expr["param"]) or 0))
        if "length" in expr:
            raw = text(expr["length"])
            if raw.startswith("["):
                return _vector_length(raw)
            return len(raw) if re.fullmatch(r"[-+*/]*", raw) else 1
        if "count" in expr:  # items of a comma-separated list ('a, b.c' -> 2, blank -> 0)
            return len([item for item in text(expr["count"]).split(",") if item.strip()])
        if "sum" in expr:
            return sum(value(item) for item in expr["sum"])
        if "if" in expr:
            return value(expr["then"] if condition(expr["if"]) else expr["else"])
        if "blocks" in expr:
            return sum(kind in expr["blocks"] for kind in inner_types)
        raise ValueError(f"invalid port rule {expr!r}")

    return value(rule["inputs"]), value(rule["outputs"])


def _choices(spec):
    return {name: kind for (name, _), kind in zip(spec.params, spec.param_types) if isinstance(kind, tuple)}


def _variations(spec):
    """Single-parameter variations used to infer and verify port rules."""
    from . import model_blocks as mb

    samples = {"count": ("1", "3", "5"), "signs": ("+", "+-+", "--"), "ops": ("*", "*/*", "//"),
               "vector": ("[]", "[1 2 3]", "[2 2]", "[1]"), "port": ("1", "2")}
    kinds = {mb.COUNT: "count", mb.SIGNS: "signs", mb.OPS: "ops", mb.VECTOR: "vector"}
    result = [{}]
    for (name, _), kind in zip(spec.params, spec.param_types):
        if not isinstance(kind, tuple) and kind in kinds:
            result.extend({name: value} for value in samples[kinds[kind]])
    return result


def _samples(spec):
    choices = _choices(spec)
    assignments = [{}]
    for name, values in choices.items():
        assignments.extend({name: value} for value in values)
    names = list(choices)
    combos = itertools.product(*(choices[name] for name in names)) if names else ()
    for combo in itertools.islice(combos, 48):
        assignments.append(dict(zip(names, combo)))
    for assignment in assignments:
        for variation in _variations(spec):
            yield {**assignment, **variation}


def _actual_ports(kind, spec, params):
    from .model_blocks import port_counts

    try:
        return tuple(port_counts(kind, {**dict(spec.params), **params}))
    except (ValueError, TypeError, KeyError, IndexError):
        return None


def _simple_candidates(spec, observations, side):
    """Expressions without conditions that match the observations of one side."""
    from . import model_blocks as mb

    candidates = []
    defaults = dict(spec.params)
    for (name, _), kind in zip(spec.params, spec.param_types):
        if kind == mb.COUNT:
            candidates.append({"param": name})
        elif kind in (mb.SIGNS, mb.OPS, mb.VECTOR):
            candidates.append({"length": name})
    results = []
    values = {count[side] for _, count in observations}
    if len(values) == 1:
        results.append(next(iter(values)))
    for candidate in candidates:
        params, actual = observations[0]
        offset = actual[side] - evaluate_port_rule({"inputs": candidate, "outputs": 0}, {**defaults, **params})[0]
        expr = candidate if offset == 0 else {"sum": [candidate, offset]}
        if all(evaluate_port_rule({"inputs": expr, "outputs": 0}, {**defaults, **p})[0] == a[side]
               for p, a in observations):
            results.append(expr)
    return results


def _infer_side(spec, observations, side):
    simple = _simple_candidates(spec, observations, side)
    if simple:
        return simple[0]
    defaults = dict(spec.params)
    for name, values in _choices(spec).items():
        groups, branches = {}, []
        for value in values:
            subset = [(p, a) for p, a in observations if {**defaults, **p}[name].strip() == value]
            if not subset:
                continue
            found = _simple_candidates(spec, subset, side)
            if not found:
                break
            groups.setdefault(json.dumps(found[0], sort_keys=True), (found[0], []))[1].append(value)
        else:
            if not groups:
                continue
            branches = list(groups.values())
            expr = branches[-1][0]
            for candidate, members in reversed(branches[:-1]):
                expr = {"if": {"param": name, "in": members}, "then": candidate, "else": expr}
            return expr
    return None


@lru_cache(maxsize=None)
def _port_rule_json(kind, library_size):
    from .model_blocks import PORT_RULES

    spec = _library().get(kind)
    if spec is None:
        return None
    if kind == "Submodel":
        return json.dumps(_SUBSYSTEM_RULE)
    if kind in _CHART_PORT_KINDS:
        return None  # ports come from the chart's input/output data, not from the parameters
    if kind not in PORT_RULES:
        return json.dumps({"inputs": spec.inputs, "outputs": spec.outputs})
    observations = []
    for params in _samples(spec):
        actual = _actual_ports(kind, spec, params)
        if actual is not None:
            observations.append((params, actual))
    if not observations:
        return None
    defaults = dict(spec.params)

    def verified(rule):
        try:
            return all(evaluate_port_rule(rule, {**defaults, **p}) == a for p, a in observations)
        except (ValueError, KeyError, TypeError):
            return False

    rule = _KNOWN_RULES.get(kind)
    if rule is not None and verified(rule):
        return json.dumps(rule)
    sides = [_infer_side(spec, observations, side) for side in (0, 1)]
    if None in sides:
        return None
    rule = {"inputs": sides[0], "outputs": sides[1]}
    return json.dumps(rule) if verified(rule) else None


_CHART_PORT_KINDS = frozenset({"StateMachine"})


def port_rule(kind):
    """Serializable port rule of a block type (see the grammar above), or None if it cannot be expressed."""
    text = _port_rule_json(kind, len(_library()))
    return None if text is None else json.loads(text)


def library_entries():
    """Describe the block library like the worker method ``model_library`` (with port rules)."""
    return [{
        "type": spec.type, "category": spec.category,
        "params": [{"name": name, "default": default} for name, default in spec.params],
        "inputs": spec.inputs, "outputs": spec.outputs,
        "description": getattr(spec, "description", "") or "",
        "port_rule": port_rule(spec.type),
    } for spec in _library().values()]


# ----------------------------------------------------------------------------- values


def _number_text(value):
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    number = float(value)
    if math.isnan(number):
        _fail("Model parameters cannot be NaN")
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return repr(number)


def _text(value):
    """Convert a Python parameter value into XML parameter text."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (Real, np.number, np.bool_)):
        return _number_text(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            _fail("Vector and matrix parameters must be real numbers")
        if array.ndim <= 1:
            return "[" + " ".join(_number_text(item) for item in array.reshape(-1)) + "]"
        if array.ndim == 2:
            return "[" + "; ".join(" ".join(_number_text(item) for item in row) for row in array) + "]"
        _fail("Parameters can have at most two dimensions")
    _fail(f"Unsupported parameter value of type {type(value).__name__}")


def _finite(text, label):
    try:
        number = float(text)
    except ValueError:
        _fail(f"{label} must be a number, got {text!r}")
    if not math.isfinite(number):
        _fail(f"{label} must be finite")
    return number


def _pairs(arguments, keywords):
    if len(arguments) % 2:
        _fail("Parameters must be given as name, value pairs")
    pairs = []
    for name, value in zip(arguments[::2], arguments[1::2]):
        if not isinstance(name, str):
            _fail("Parameter names must be strings")
        pairs.append((name, value))
    return pairs + list(keywords.items())


def _config_key(name):
    if not isinstance(name, str):
        return None
    return _CONFIG_NAMES.get(name.replace("_", "").casefold())


def _updated_config(config, settings):
    """Apply model settings (name, value) to a copy of a <config> attribute dict; the engine checks the result."""
    config = dict(config)
    for name, value in settings:
        key = _config_key(name)
        if key is None:
            _fail(f"Unknown model parameter {name!r} (use StopTime, StartTime, FixedStep, Solver, RelTol, "
                  "AbsTol, MaxStep, InitialStep, ZeroCrossing, Refine or ExternalInput)")
        text = _text(value)
        if key == "external_input":
            text = text.strip()
            if text.casefold() in ("", "off"):
                config.pop(key, None)
                continue
            if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", text):
                _fail(f"ExternalInput must name a workspace variable, got {value!r}")
        elif key == "solver":
            solver = _SOLVERS.get(re.sub(r"[\s_\-]", "", text).casefold())
            if solver is None:
                _fail(f"Unknown solver {value!r} (use ode1, ode2, ode4, ode45, ode23 or discrete)")
            text = solver
        elif key == "zero_crossing":
            text = _ZERO_CROSSING.get(text.casefold())
            if text is None:
                _fail(f"ZeroCrossing must be 'on' or 'off', got {value!r}")
        elif key in ("max_step", "initial_step") and text.casefold() == "auto":
            config.pop(key, None)
            continue
        elif key == "refine":
            number = _finite(text, name)
            if number < 1 or number != int(number):
                _fail(f"Refine must be a positive integer, got {value!r}")
            text = str(int(number))
        else:
            number = _finite(text, name)
            if key in ("rel_tol", "abs_tol", "max_step", "initial_step") and number <= 0:
                _fail(f"{name} must be positive, got {value!r}")
        config[key] = text
    try:
        _engine_config(config)
    except ValueError as error:
        if "stop_time must be greater" not in str(error):  # may be fixed by a later set_property
            _fail(f"Invalid model settings: {error}")
    return config


def _layout_text(value):
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


# ----------------------------------------------------------------------------- diagram data


@dataclass
class _System:
    blocks: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)


@dataclass
class _Block:
    type: str
    params: dict = field(default_factory=dict)
    layout: dict = field(default_factory=dict)
    sample_time: str | None = None
    system: _System | None = None
    chart: object | None = None  # model_chart.Chart of a StateMachine block (immutable, replaced on edit)
    orientation: str | None = None  # layout only: None/'right', 'left', 'up', 'down'


@dataclass
class _Connection:
    source: str
    output: int
    target: str
    input: int
    name: str | None = None  # line label (signal name, bus element name)
    route: tuple = ()  # editor course of a hand-adjusted line


@dataclass
class _Diagram:
    name: str
    system: _System
    config: dict = field(default_factory=dict)
    file: Path | None = None
    dirty: bool = False
    last_run: tuple | None = None  # (ExecutionPlan, SimulationResult) of the latest simulation, for ActiveStates


def _empty_chart():
    from .model_chart import Chart

    return Chart()


def _engine_config(config):
    """Let the engine parse the <config> attributes (it owns their grammar and defaults)."""
    attributes = "".join(f" {key}={quoteattr(str(value))}" for key, value in config.items())
    return parse_model(f'<model version="2"><config{attributes}/><blocks/><connections/></model>',
                       draft=True).config


def _engine_system(system):
    from .model_xml import Block, Connection, Model

    blocks = []
    for name, block in system.blocks.items():
        layout = {key: float(block.layout[key]) for key in _LAYOUT if key in block.layout}
        sample = None if block.sample_time is None else float(block.sample_time)
        inner = _engine_system(block.system or _System()) if block.type == "Submodel" else None
        chart = (block.chart if block.chart is not None else _empty_chart()) if block.type == "StateMachine" else None
        orientation = None if block.orientation in (None, "right") else block.orientation
        blocks.append(Block(name, block.type, params=tuple(block.params.items()), sample_time=sample,
                            system=inner, chart=chart, orientation=orientation, **layout))
    lines = tuple(Connection(line.source, line.target, line.input, line.output, line.name, line.route)
                  for line in system.lines)
    return Model(tuple(blocks), lines, 2)


def diagram_model(diagram):
    """Return the engine ``Model`` of a registry diagram (checked in draft mode)."""
    from .model_xml import Model, validate_model

    inner = _engine_system(diagram.system)
    model = Model(inner.blocks, inner.connections, 2, diagram.name, _engine_config(diagram.config))
    validate_model(model, draft=True)
    return model


def diagram_xml(diagram):
    """Version 2 XML of a registry diagram, written by the engine (drafts included)."""
    return model_to_xml(diagram_model(diagram))


def _system_from_model(model):
    system = _System()
    for item in model.blocks:
        block = _Block(item.kind, dict(item.params))
        block.layout = {key: _layout_text(getattr(item, key)) for key in _LAYOUT if getattr(item, key) is not None}
        block.sample_time = None if item.sample_time is None else _layout_text(item.sample_time)
        if item.kind == "Submodel":
            block.system = _system_from_model(item.system) if item.system is not None else _System()
        if item.kind == "StateMachine":
            block.chart = item.chart if item.chart is not None else _empty_chart()
        block.orientation = getattr(item, "orientation", None)
        system.blocks[item.id] = block
    for line in model.connections:
        system.lines.append(_Connection(line.source, line.output, line.target, line.input,
                                        getattr(line, "name", None), getattr(line, "route", ())))
    return system


def diagram_from_model(model, fallback_name="untitled"):
    """Build a registry diagram from an engine model (version 1 models are upgraded to version 2)."""
    xml = model_to_xml(model)
    if model.version != 2:
        model = parse_model(xml, draft=True)
    config = ElementTree.fromstring(xml.encode("utf-8")).find("config")
    return _Diagram(model.name or fallback_name, _system_from_model(model),
                    {} if config is None else dict(config.attrib))


def diagram_from_xml(text, fallback_name="untitled"):
    """Build a registry diagram from XML (any version, unfinished diagrams included)."""
    return diagram_from_model(parse_model(text, draft=True), fallback_name)


def _identifier(name, label="Name"):
    if not isinstance(name, str) or not _IDENTIFIER.match(name):
        _fail(f"{label} must be an identifier (letters, digits, underscores), got {name!r}")
    return name


def _ordered_ports(system, kind):
    blocks = [(name, block) for name, block in system.blocks.items() if block.type == kind]
    keyed = []
    for position, (name, block) in enumerate(blocks, start=1):
        port = block.params.get("port")
        keyed.append((int(float(port)) if port not in (None, "") else position, position, name))
    return [name for _, _, name in sorted(keyed)]


def _workspace_names(system):
    names = []
    for block in system.blocks.values():
        if block.type == "VariableSink":
            names.append(block.params.get("name") or _defaults("VariableSink").get("name") or "simout")
        elif block.system is not None:
            names.extend(_workspace_names(block.system))
    return names


# ----------------------------------------------------------------------------- engine helpers


def _float_list(values):
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        _fail("model produced a non-finite output")
    return array.tolist()


def simulate_xml(xml, stop_time=None, inputs=None):
    """Simulate XML text (any version) with ``model.simulate`` (files of FileSink blocks are not written)."""
    return _engine().simulate(parse_model(xml), stop_time=stop_time, inputs=inputs)


def write_result_files(result, directory=None):
    """Write the files of FileSink blocks held by a simulation result (``.mat`` or ``.csv``).

    Relative names resolve against ``directory`` (default: the process's current directory). Returns the
    written paths as strings; an engine without file support writes nothing.
    """
    if not getattr(result, "files", None):
        return []
    function = getattr(_engine(), "write_output_files", None)
    if function is None:
        return []
    return [str(path) for path in function(result, directory)]


def signal_columns(name, values, rows=None):
    """Split a signal into named columns: ``name`` for width 1, ``name(1)``, ``name(2)``, ... for vectors."""
    array = np.asarray(values, dtype=float)
    if rows is not None and array.ndim == 2 and array.shape[0] != rows and array.shape[1] == rows:
        array = array.T
    if array.ndim <= 1:
        return [(name, array.reshape(-1))]
    if array.shape[1] == 1:
        return [(name, array[:, 0])]
    return [(f"{name}({index + 1})", array[:, index]) for index in range(array.shape[1])]


def _row_index(count, rows):
    if rows is None or count <= rows:
        return slice(None)
    stride = math.ceil(count / rows)
    picked = list(range(0, count, stride))
    if picked[-1] != count - 1:
        picked.append(count - 1)
    return picked


def result_json(result, rows=None):
    """Return a JSON-compatible dictionary of a simulation, optionally row-limited (final row kept).

    ``outputs`` and ``logged`` map column names to lists; vector signals become columns ``name(1)``,
    ``name(2)``, ... and ``widths`` gives the width of every signal by its original name. ``time`` holds the
    (possibly non-equidistant) solver times of the returned rows.
    """
    time = np.asarray(result.time, dtype=float)
    index = _row_index(len(time), rows)
    payload = {"time": _float_list(time[index]), "outputs": {}, "logged": {}, "widths": {}}
    for key, group in (("outputs", result.outputs), ("logged", result.logged)):
        for name, value in group.items():
            columns = signal_columns(str(name), value, len(time))
            payload["widths"][str(name)] = len(columns)
            for label, column in columns:
                payload[key][label] = _float_list(column[index])
    return payload


def result_csv(result):
    """Format a simulation result as CSV text with a header row (vector columns ``name(1)``, ...)."""
    import csv
    import io

    time = np.asarray(result.time, dtype=float)
    columns = [("time", time)]
    for group in (result.outputs, result.logged):
        for name, value in group.items():
            columns.extend(signal_columns(str(name), value, len(time)))
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(name for name, _ in columns)
    for row in zip(*(values for _, values in columns)):
        if not all(map(math.isfinite, row)):
            _fail("model produced a non-finite output")
        writer.writerow(repr(float(value)) for value in row)
    return stream.getvalue()


def _signal_widths(plan):
    function = getattr(_engine(), "signal_widths", None)
    if function is None:
        return []
    return [{"block": str(item["block"]), "output": int(item["output"]), "width": int(item["width"])}
            for item in function(plan)]


def signal_names(plan):
    """Bus element names: list of ``{"block", "output", "names": [{"name", "width"}]}`` (empty without buses).

    Uses ``model.signal_names`` when the engine provides it; flattened block IDs as in ``signal_widths``.
    """
    function = getattr(_engine(), "signal_names", None)
    if function is None:
        return []
    return [{"block": str(block), "output": int(output),
             "names": [{"name": str(name), "width": int(width)} for name, width in leaves]}
            for (block, output), leaves in function(plan).items()]


def signals_with_names(plan):
    """``signal_widths`` entries; bus outputs also carry ``names`` (list of ``{"name", "width"}``)."""
    signals = _signal_widths(plan)
    try:
        names = {(entry["block"], entry["output"]): entry["names"] for entry in signal_names(plan)}
    except Exception:  # names are an editor convenience; widths stay available without them
        names = {}
    for entry in signals:
        leaves = names.get((entry["block"], entry["output"]))
        if leaves:
            entry["names"] = leaves
    return signals


def chart_states(plan, result):
    """Active states of every StateMachine block of a plan after a simulation: ``{block id: [dotted paths]}``."""
    charts = [block.id for block in getattr(plan, "blocks", ()) if block.kind == "StateMachine"]
    if not charts:
        return {}
    from .model_chart import active_states

    return {identifier: active_states(plan, identifier, result) for identifier in charts}


def summary_v2(xml):
    """Return inputs, outputs, stateful blocks and signal widths of a version 2 model."""
    engine = _engine()
    engine_model = parse_model(xml)
    diagram = diagram_from_model(engine_model)
    plan = engine.compile_model(engine_model)
    config = {**_CONFIG_DEFAULTS, **diagram.config}
    stop = float(config["start_time"]) + float(config["fixed_step"])
    result = engine.simulate(plan, stop_time=stop)
    return {
        "version": 2,
        "inputs": _ordered_ports(diagram.system, "Input"),
        "outputs": list(result.outputs) or _ordered_ports(diagram.system, "Output"),
        "states": list(result.states),
        "signals": signals_with_names(plan),
    }


def generate_c_xml(xml):
    from .model_c import generate_c

    return generate_c(_engine().compile_model(parse_model(xml)))


# ----------------------------------------------------------------------------- simulation output


def _yout(self):
    time = np.asarray(self.time, dtype=float)
    columns = [np.asarray(value, dtype=float).reshape(len(time), -1) for value in self.outputs.values()]
    return np.column_stack(columns) if columns else np.zeros((len(time), 0))


def _logged_attribute(self, name):
    logged = self.__dict__.get("logged") or {}
    if not name.startswith("_") and name in logged:
        return logged[name]
    raise AttributeError(f"Simulation output has no field {name!r}")


_OUTPUT_CLASSES = {}


def simulation_output(result):
    """Wrap a ``SimulationResult`` as an ``out`` object: ``out.tout``, ``out.yout`` and ``out.<log name>``."""
    base = type(result)
    cls = _OUTPUT_CLASSES.get(base)
    if cls is None:
        cls = type("SimulationOutput", (base,), {
            "__module__": __name__,
            "__doc__": "Simulation result with tout, yout and logged-variable attributes.",
            "tout": property(lambda self: np.asarray(self.time, dtype=float)),
            "yout": property(_yout),
            "__getattr__": _logged_attribute,
        })
        _OUTPUT_CLASSES[base] = cls
    output = copy.copy(result)
    output.__class__ = cls
    return output


# ----------------------------------------------------------------------------- state charts


def _chart_number(value, label):
    """A chart data number (initial/value): a real number or text like '3', '-inf', 'pi'."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (Real, np.number)):
        number = float(value)
    elif isinstance(value, str):
        from .model_blocks import parse_scalar

        try:
            number = parse_scalar(value)
        except ValueError as error:
            _fail(f"{label}: {error}")
    else:
        _fail(f"{label} must be a real number")
    if math.isnan(number):
        _fail(f"{label} cannot be NaN")
    return number


def _chart_port(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        _fail(f"Chart data port must be a positive integer, got {value!r}")
    if isinstance(value, (bool, np.bool_)) or not number.is_integer() or number < 1:
        _fail(f"Chart data port must be a positive integer, got {value!r}")
    return int(number)


def _layout_number(value):
    return None if value is None else _layout_text(value)


def chart_summary(chart):
    """JSON-compatible description of a ``model_chart.Chart``: ``data``, ``states`` and ``transitions``.

    ``data`` entries hold ``name``, ``scope``, ``port``, ``initial`` and ``value`` (None when absent);
    ``states`` (depth first, document order) hold ``id``, ``path`` (dotted, outer first), ``parent``,
    ``depth``, ``entry``, ``during``, ``exit``, ``decomposition``, ``history`` and ``position``
    (``[left, top, right, bottom]`` or None); ``transitions`` (evaluation order) hold ``index``,
    ``source`` (None for a default transition), ``target``, ``label`` and ``points``.
    """
    paths = {}
    states = []
    for state, parent, depth in chart.walk():
        paths[state.id] = state.id if parent is None else f"{paths[parent]}.{state.id}"
        layout = (state.x, state.y, state.width, state.height)
        position = None if None in layout else [float(state.x), float(state.y), float(state.x + state.width),
                                                float(state.y + state.height)]
        states.append({"id": state.id, "path": paths[state.id], "parent": parent, "depth": depth,
                       "entry": state.entry, "during": state.during, "exit": state.exit,
                       "decomposition": state.decomposition, "history": bool(state.history),
                       "position": position})
    data = [{"name": item.name, "scope": item.scope, "port": item.port,
             "initial": None if item.initial is None else float(item.initial),
             "value": None if item.value is None else float(item.value)} for item in chart.data]
    transitions = [{"index": index, "source": item.source, "target": item.target, "label": item.label,
                    "points": [[float(x), float(y)] for x, y in item.points]}
                   for index, item in enumerate(chart.transitions)]
    return {"data": data, "states": states, "transitions": transitions}


class StateChart:
    """Handle of a ``StateMachine`` block in a loaded block diagram (returned by ``get_chart``).

    Every method edits the block's chart in the session registry at once (the model becomes dirty); each
    change is checked in draft mode, so unfinished charts are fine but syntax errors, duplicate names and
    unknown states are reported immediately. ``states()``, ``transitions()`` and ``data()`` return lists of
    dictionaries (see ``chart_summary``), ``active_states()`` the active states after the latest ``simulate``.
    """

    def __init__(self, registry, path):
        self._registry = registry
        self.path = path

    def __repr__(self):
        return f"StateChart({self.path!r})"

    def _locate(self):
        diagram, _, block, _ = self._registry._block(self.path)
        if block.type != "StateMachine":
            _fail(f"{self.path!r} is a {block.type} block, not a Chart")
        if block.chart is None:
            block.chart = _empty_chart()
        return diagram, block

    @property
    def chart(self):
        """The current ``model_chart.Chart`` (immutable)."""
        return self._locate()[1].chart

    def _store(self, chart):
        from .model_chart import validate_chart

        diagram, block = self._locate()
        validate_chart(chart, self.path, draft=True)
        block.chart = chart
        diagram.dirty = True

    def add_data(self, name, scope="local", port=None, initial=None, value=None):
        """Add (or replace) a chart data item: scope 'input', 'output', 'local' or 'parameter'."""
        from .model_chart import SCOPES, ChartData

        _identifier(name, "Chart data name")
        if not isinstance(scope, str) or scope.strip().casefold() not in SCOPES:
            _fail(f"Chart data scope must be one of {', '.join(SCOPES)}, got {scope!r}")
        scope = scope.strip().casefold()
        item = ChartData(name, scope, _chart_port(port), _chart_number(initial, f"Initial value of {name}"),
                         _chart_number(value, f"Value of {name}"))
        chart = self.chart
        if chart.state(name) is not None:
            _fail(f"Chart {self.path!r} already has a state named {name!r}")
        self._store(chart.with_data(item))
        return name

    def add_state(self, id, parent=None, entry="", during="", exit="", decomposition="exclusive",
                  history=False, position=None):
        """Add a state (inside ``parent`` when given); ``position`` is [left top right bottom]."""
        from dataclasses import replace

        from .model_chart import DECOMPOSITIONS, ChartState

        _identifier(id, "State name")
        chart = self.chart
        if chart.state(id) is not None or chart.data_item(id) is not None:
            _fail(f"Chart {self.path!r} already has a state or data item named {id!r}")
        if parent in (None, ""):
            parent = None
        elif chart.state(parent) is None:
            _fail(f"Chart {self.path!r} has no state {parent!r}")
        for label, text in (("entry", entry), ("during", during), ("exit", exit)):
            if not isinstance(text, str):
                _fail(f"The {label} action must be text")
        if decomposition not in DECOMPOSITIONS:
            _fail(f"decomposition must be one of {', '.join(DECOMPOSITIONS)}, got {decomposition!r}")
        if history in ("on", "off"):
            history = history == "on"
        if not isinstance(history, (bool, np.bool_, int)):
            _fail("history must be true or false")
        if position is None:
            siblings = chart.state(parent).children if parent is not None else chart.states
            outer = chart.state(parent) if parent is not None else None
            left = (outer.x if outer is not None and outer.x is not None else 0.0) + 20.0 + 140.0 * len(siblings)
            top = (outer.y if outer is not None and outer.y is not None else 0.0) + (40.0 if outer else 20.0)
            layout = (left, top, 100.0, 60.0)
        else:
            values = np.asarray(position, dtype=float).reshape(-1)
            if values.size != 4 or not np.all(np.isfinite(values)) or values[2] <= values[0] or values[3] <= values[1]:
                _fail("position must be four finite numbers [left top right bottom] with right > left, bottom > top")
            layout = (values[0], values[1], values[2] - values[0], values[3] - values[1])
        x, y, width, height = (float(item) for item in layout)
        state = ChartState(id, entry.strip(), during.strip(), exit.strip(), decomposition=decomposition,
                           history=bool(history), x=x, y=y, width=width, height=height)
        chart = chart.with_state(state, parent)
        # Grow the enclosing states so that the editor shows the new state inside its parent.
        right, bottom, current = x + width, y + height, parent
        while current is not None:
            outer = chart.state(current)
            if None in (outer.x, outer.y, outer.width, outer.height):
                break
            changes = {}
            if right + 20 > outer.x + outer.width:
                changes["width"] = right + 20 - outer.x
            if bottom + 20 > outer.y + outer.height:
                changes["height"] = bottom + 20 - outer.y
            if changes:
                chart = chart.replace_state(current, **changes)
            outer = replace(outer, **changes)
            right, bottom, current = outer.x + outer.width, outer.y + outer.height, chart.parent_of(current)
        self._store(chart)
        return id

    def add_transition(self, source, target, label=""):
        """Add a transition; source None or '' adds the default transition of the level of ``target``.

        ``label`` uses the syntax ``[condition]{condition_action}/transition_action``.
        Returns the 0-based index of the transition (evaluation order).
        """
        from .model_chart import ChartTransition

        chart = self.chart
        source = None if source in (None, "") else source
        for role, name in (("source", source), ("target", target)):
            if role == "source" and name is None:
                continue
            if not isinstance(name, str) or chart.state(name) is None:
                _fail(f"Chart {self.path!r} has no {role} state {name!r}")
        if not isinstance(label, str):
            _fail("Transition labels must be text")
        self._store(chart.with_transition(ChartTransition(source, target, label.strip())))
        return len(chart.transitions)

    def remove(self, id):
        """Remove a data item, or a state with its descendants and every transition touching them."""
        self._store(self.chart.remove(id))

    def remove_transition(self, index):
        """Remove the transition with the given 0-based index."""
        chart = self.chart
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(chart.transitions):
            _fail(f"Chart {self.path!r} has no transition {index!r}")
        self._store(chart.remove_transition(int(index)))

    def states(self):
        return chart_summary(self.chart)["states"]

    def transitions(self):
        return chart_summary(self.chart)["transitions"]

    def data(self):
        return chart_summary(self.chart)["data"]

    def active_states(self):
        """Active states (dotted paths, outer first) after the latest simulation of the model; [] before."""
        return self._registry.get_property(self.path, "ActiveStates")


# ----------------------------------------------------------------------------- registry


class ModelRegistry:
    """Hold the block diagrams of one session and expose the block diagram commands."""

    def __init__(self, session=None):
        self._session = session
        self._models = {}
        # Set by the desktop worker: gui_open(name, xml, path) opens the model editor.
        # Without a GUI it stays None and open_model only loads the model.
        self.gui_open = None

    def commands(self):
        functions = (
            self.new_model, self.open_model, self.load_model, self.save_model, self.close_model,
            self.close_models, self.insert_block, self.remove_block, self.connect_blocks, self.disconnect_blocks,
            self.set_property, self.get_property, self.find_blocks, self.simulate, self.generate_code, self.export_fmu,
            self.new_chart, self.get_chart, self.chart_add_state, self.chart_add_transition, self.chart_add_data,
        )
        return {function.__name__: function for function in functions}

    # -- helpers ------------------------------------------------------------

    def _absolute(self, path):
        if self._session is not None:
            return self._session._absolute(path)
        return Path(path).expanduser().resolve()

    def _diagram(self, name):
        if not isinstance(name, str):
            _fail("Model names must be strings")
        diagram = self._models.get(name)
        if diagram is None:
            _fail(f"No loaded model named {name!r}")
        return diagram

    def _locate(self, path):
        """Return (diagram, parent system, block or None, parts) for a model or block path."""
        if not isinstance(path, str) or not path:
            _fail("Block paths must be nonempty strings like 'model/block'")
        parts = path.split("/")
        if any(not part for part in parts):
            _fail(f"Invalid block path {path!r}")
        diagram = self._diagram(parts[0])
        system, block = diagram.system, None
        for depth, part in enumerate(parts[1:], start=1):
            if block is not None:
                if block.system is None:
                    _fail(f"{'/'.join(parts[:depth])} is not a submodel")
                system = block.system
            block = system.blocks.get(part)
            if block is None:
                _fail(f"No block {'/'.join(parts[:depth + 1])!r}")
        return diagram, system, block, parts

    def _block(self, path):
        diagram, system, block, parts = self._locate(path)
        if block is None:
            _fail(f"{path!r} is a model, not a block")
        return diagram, system, block, parts

    def _system(self, path):
        diagram, _, block, _ = self._locate(path)
        if block is None:
            return diagram, diagram.system
        if block.system is None:
            _fail(f"{path!r} is not a model or submodel")
        return diagram, block.system

    def _ports(self, block):
        from .model_blocks import port_counts

        if block.type == "Submodel":
            inner = block.system or _System()
            system = SimpleNamespace(blocks=[SimpleNamespace(kind=item.type) for item in inner.blocks.values()])
            return tuple(port_counts("Submodel", system=system))
        if block.type == "StateMachine":
            chart = block.chart if block.chart is not None else _empty_chart()
            return tuple(port_counts("StateMachine", {**_defaults("StateMachine"), **block.params}, chart=chart))
        return tuple(port_counts(block.type, {**_defaults(block.type), **block.params}))

    def _block_type(self, source):
        """Translate a library path or block name into (type, initial params, template ports)."""
        library = _library()
        name = source.rsplit("/", 1)[-1]
        folded = re.sub(r"[\s_\-]", "", name).casefold()
        lookup = {kind.casefold(): kind for kind in library}
        for key in dict.fromkeys((folded, re.sub(r"\d+$", "", folded) or folded)):
            if key in lookup:
                return lookup[key], {}, ()
            if key in _SUBSYSTEM_TEMPLATES and all(kind in library for kind in _SUBSYSTEM_TEMPLATES[key]):
                return "Submodel", {}, _SUBSYSTEM_TEMPLATES[key]
            alias = TYPE_ALIASES.get(key)
            kind, params = alias if isinstance(alias, tuple) else (alias, {})
            if kind in library:
                return kind, dict(params), ()
        _fail(f"Unknown block type {source!r}. Use one of: {', '.join(sorted(library))}")

    @staticmethod
    def _template(kinds):
        """Inner system of an enabled/triggered submodel template: In1 -> Out1 plus the port blocks."""
        system = _System()
        system.blocks["In1"] = _Block("Input", {"port": "1"}, {"x": "40", "y": "60"})
        system.blocks["Out1"] = _Block("Output", {"port": "1"}, {"x": "260", "y": "60"})
        for index, kind in enumerate(kinds):
            name = "Enable" if kind == "EnableInput" else "Trigger"
            system.blocks[name] = _Block(kind, {}, {"x": str(150 + 60 * index), "y": "0"})
        system.lines.append(_Connection("In1", 1, "Out1", 1))
        return system

    def _param_name(self, block, name):
        """Map a user parameter name to a library parameter of this block, or None."""
        names = list(_defaults(block.type))
        if name in names:
            return name
        folded = {item.replace("_", "").casefold(): item for item in names}
        key = name.replace("_", "").casefold()
        if key in folded:
            return folded[key]
        alias = PARAM_ALIASES.get(key)
        for candidate in (alias if isinstance(alias, tuple) else (alias,)) if alias else ():
            if candidate in names:
                return candidate
        return None

    @staticmethod
    def _choice_text(block, target, text):
        """Accept alternative spellings of choice values ('matrix', 'element-wise', 'Rising')."""
        spec = _library().get(block.type)
        kinds = dict(zip((name for name, _ in spec.params), spec.param_types)) if spec is not None else {}
        choices = kinds.get(target)
        if not isinstance(choices, tuple) or text in choices:
            return text
        folded = text.replace(" ", "").casefold()
        matches = [choice for choice in choices if choice.replace(" ", "").casefold() == folded]
        if not matches:
            matches = [choice for choice in choices if folded.startswith(choice.replace(" ", "").casefold())]
        return max(matches, key=len) if matches else text

    def _rename(self, system, block, old, new):
        _identifier(new, "Block name")
        if new == old:
            return
        if new in system.blocks:
            _fail(f"A block named {new!r} already exists")
        system.blocks = {(new if key == old else key): value for key, value in system.blocks.items()}
        for line in system.lines:
            if line.source == old:
                line.source = new
            if line.target == old:
                line.target = new

    def _set_block_param(self, system, block, block_name, name, value):
        """Apply one parameter. Return the (possibly new) block name."""
        target = self._param_name(block, name)
        if target is not None and (target == name or name.casefold() != "name"):
            text = self._choice_text(block, target, _text(value))
            if block.type == "Sum" and target == "signs" and re.fullmatch(r"\d+", text):
                text = "+" * int(text)
            if block.type == "Product" and target == "ops" and re.fullmatch(r"\d+", text):
                text = "*" * int(text)
            if block.type == "Sum" and target == "signs":
                text = text.replace("|", "")
            if block.type == "VectorSplit" and target == "outputs" and text.startswith("["):
                target = "widths"  # Outputs = [2 1] gives the width of every output
            previous = block.params.get(target)
            block.params[target] = text
            try:
                from .model_blocks import resolve_params

                resolve_params(block.type, block.params, block_name, references=True)
                if block.type == "FMU" and target == "file":
                    self._fmu_ports(block, text)
            except ValueError:
                if previous is None:
                    del block.params[target]
                else:
                    block.params[target] = previous
                raise
            return block_name
        key = name.replace("_", "").casefold()
        if key == "name":
            self._rename(system, block, block_name, value)
            return value
        if key == "position":
            values = np.asarray(value, dtype=float).reshape(-1)
            if values.size != 4 or not np.all(np.isfinite(values)):
                _fail("Position must be four finite numbers [left top right bottom]")
            left, top, right, bottom = values
            block.layout = {"x": _number_text(left), "y": _number_text(top),
                            "width": _number_text(right - left), "height": _number_text(bottom - top)}
            return block_name
        if key == "sampletime":
            text = _text(value)
            _finite(text, "SampleTime")
            block.sample_time = text
            return block_name
        if key == "orientation":
            from .model_xml import ORIENTATIONS

            text = value.strip().casefold() if isinstance(value, str) else value
            if text not in ORIENTATIONS:
                _fail(f"Orientation must be one of {', '.join(ORIENTATIONS)}, got {value!r}")
            block.orientation = None if text == "right" else text
            return block_name
        valid = ", ".join(_defaults(block.type)) or "none"
        _fail(f"Block type {block.type} has no parameter {name!r} (parameters: {valid})")

    def _apply(self, path, pairs):
        diagram, system, block, parts = self._block(path)
        name = parts[-1]
        for key, value in pairs:
            name = self._set_block_param(system, block, name, key, value)
        diagram.dirty = True
        return "/".join((*parts[:-1], name))

    def _diagram_xml(self, name):
        return diagram_xml(self._diagram(name))

    def _walk(self, system, prefix, depth, limit):
        for name, block in system.blocks.items():
            path = f"{prefix}/{name}"
            yield path, block
            if block.system is not None and (limit is None or depth < limit):
                yield from self._walk(block.system, path, depth + 1, limit)

    def _register(self, diagram, file):
        existing = self._models.get(diagram.name)
        if existing is not None:
            if existing.file == file:
                return existing.name
            _fail(f"A different model named {diagram.name!r} is already loaded")
        diagram.file = file
        self._models[diagram.name] = diagram
        return diagram.name

    # -- commands -----------------------------------------------------------

    def new_model(self, name):
        """Create an empty block diagram model (new_model) in the session registry.

        Example: new_model('demo')
        """
        _identifier(name, "Model name")
        if name in self._models:
            _fail(f"A model named {name!r} is already loaded")
        self._models[name] = _Diagram(name, _System())
        return name

    def load_model(self, file):
        """Load a block diagram XML file (version 1 or 2) into the registry without opening an editor.

        Example: new_model('demo'); save_model('demo', 'demo.xml'); close_models('all'); load_model('demo.xml')
        """
        if isinstance(file, str) and file in self._models:
            return file
        path = self._absolute(file)
        if not path.exists() and not path.suffix:
            path = path.with_suffix(".xml")
        # Draft mode: unfinished diagrams (open ports, no blocks) are valid to edit.
        diagram = diagram_from_xml(path.read_bytes(), path.stem)
        if not _IDENTIFIER.match(diagram.name):
            diagram.name = re.sub(r"\W", "_", diagram.name)
            if not _IDENTIFIER.match(diagram.name):
                diagram.name = "_" + diagram.name
        return self._register(diagram, path)

    def open_model(self, name_or_file):
        """Open a loaded model or block path, or load a model file (block diagrams).

        Example: new_model('demo'); open_model('demo')
        """
        if isinstance(name_or_file, str) and name_or_file.split("/")[0] in self._models:
            self._locate(name_or_file)
            result = name_or_file
        else:
            result = self.load_model(name_or_file)
        if self.gui_open is not None:
            diagram = self._models[result.split("/")[0]]
            try:
                self.gui_open(diagram.name, diagram_xml(diagram), None if diagram.file is None else str(diagram.file))
            except Exception:  # The editor is a convenience; open_model keeps its scripting result.
                pass
        return result

    def save_model(self, name, file=None):
        """Save a block diagram model as XML version 2. Returns the file path. Unfinished diagrams are allowed.

        Example: new_model('demo'); save_model('demo', 'demo.xml')
        """
        diagram = self._diagram(name)
        path = self._absolute(file) if file is not None else diagram.file or self._absolute(f"{name}.xml")
        _engine().save_model(diagram_model(diagram), path)  # drafts are accepted
        diagram.file = path
        diagram.dirty = False
        return str(path)

    def close_model(self, name, save=False):
        """Close a block diagram model. Unsaved changes are discarded unless save is true.

        Example: new_model('demo'); close_model('demo')
        """
        if isinstance(name, str) and "/" in name:
            self._locate(name)
            return
        diagram = self._diagram(name)
        if save:
            self.save_model(name)
        del self._models[diagram.name]

    def close_models(self, name="all"):
        """Close block diagram models without saving: 'all', one name or a list of names.

        Example: new_model('demo'); close_models('all')
        """
        if name == "all":
            self._models.clear()
            return
        for item in ([name] if isinstance(name, str) else name):
            self._models.pop(item, None)

    def insert_block(self, source, destination, *pairs, **params):
        """Add a library block ('Gain' or 'pykalkyl/Arithmetic/Gain') or copy a block to a block diagram path.

        Library paths and block names are translated ('pykalkyl/Continuous-Time/PID Controller',
        '1-D Lookup Table', 'Function' -> Expression, 'Enabled Submodel' with In1, Out1 and Enable port).
        Name-value pairs or keywords set block parameters (library or alternative names, vectors as arrays),
        'Position' and 'SampleTime'; 'MakeNameUnique', 'on' renames on a clash.

        Example: new_model('demo'); insert_block('Gain', 'demo/k', gain=2)
        """
        if not isinstance(source, str) or not isinstance(destination, str) or "/" not in destination:
            _fail("insert_block requires a source and a destination path like 'model/block'")
        settings = _pairs(pairs, params)
        unique = False
        for key, value in list(settings):
            if key.casefold() == "makenameunique":
                unique = value in (True, 1, "on")
                settings.remove((key, value))
        parent, _, name = destination.rpartition("/")
        diagram, system = self._system(parent)
        _identifier(name, "Block name")
        if name in system.blocks:
            if not unique:
                _fail(f"A block named {destination!r} already exists")
            base = re.sub(r"\d+$", "", name) or name
            number = 1
            while f"{base}{number}" in system.blocks:
                number += 1
            name = f"{base}{number}"
        if "/" in source and source.split("/")[0] in self._models:
            block = copy.deepcopy(self._block(source)[2])
            block.layout = {}
        else:
            kind, initial, template = self._block_type(source)
            inner = self._template(template) if template else _System() if kind == "Submodel" else None
            block = _Block(kind, initial, system=inner, chart=_empty_chart() if kind == "StateMachine" else None)
        if "x" not in block.layout:
            count = len(system.blocks)
            block.layout = {"x": str(40 + 140 * (count % 5)), "y": str(40 + 100 * (count // 5))}
        system.blocks[name] = block
        diagram.dirty = True
        try:
            return self._apply(f"{parent}/{name}", settings)
        except Exception:
            del system.blocks[name]
            raise

    def remove_block(self, path):
        """Delete a block and every line connected to it from a block diagram.

        Example: new_model('demo'); insert_block('Gain', 'demo/k'); remove_block('demo/k')
        """
        for item in ([path] if isinstance(path, str) else path):
            diagram, system, _, parts = self._block(item)
            name = parts[-1]
            del system.blocks[name]
            system.lines = [line for line in system.lines if name not in (line.source, line.target)]
            diagram.dirty = True

    def _port(self, text, label, container=None):
        """Split 'block/n' into (block, n); 'sub/Enable' and 'sub/Trigger' name the conditional inputs."""
        if not isinstance(text, str) or not text:
            _fail(f"{label} must be a port like 'block/1'")
        block, slash, port = text.rpartition("/")
        if not slash:
            return text, 1
        named = port.casefold()
        if named in ("enable", "trigger") and container is not None and block in container.blocks:
            item = container.blocks[block]
            inner = item.system.blocks.values() if item.system is not None else ()
            kinds = [entry.type for entry in inner]
            wanted = "EnableInput" if named == "enable" else "TriggerInput"
            if wanted not in kinds:
                _fail(f"{label} {text!r}: {block} has no {wanted} block")
            number = kinds.count("Input") + 1
            if named == "trigger" and "EnableInput" in kinds:
                number += 1
            return block, number
        if not re.fullmatch(r"[1-9][0-9]*", port):
            _fail(f"{label} {text!r} must end in a positive port number (or Enable/Trigger)")
        return block, int(port)

    def connect_blocks(self, system, source, target, *options, **keywords):
        """Connect an output port to an input port inside a model or submodel of a block diagram.

        Ports are 'block/n' (multi-output blocks such as VectorSplit: 'demux/2'); 'sub/Enable' and 'sub/Trigger'
        address the extra inputs of enabled and triggered submodels. Options: 'Name', 'speed' labels the
        line (signal name; names bus elements of a Bundle), 'autorouting' is accepted and ignored.
        set_property(line, 'Name', ...) and get_property(line, 'Name') work on the returned line.

        Example: new_model('demo'); insert_block('Constant', 'demo/c', value=1); insert_block('Output', 'demo/y'); connect_blocks('demo', 'c/1', 'y/1')
        """
        line_name = None
        for key, value in _pairs(options, keywords):
            folded = key.replace("_", "").casefold()
            if folded == "name":
                line_name = self._line_name(value)
            elif folded not in ("autorouting", "showname"):
                _fail(f"Unsupported connect_blocks option {key!r} (use 'Name')")
        diagram, container = self._system(system)
        source_name, output = self._port(source, "Source")
        target_name, input_port = self._port(target, "Destination", container)
        for name in (source_name, target_name):
            if name not in container.blocks:
                _fail(f"No block {system}/{name}")
        outputs = self._ports(container.blocks[source_name])[1]
        inputs = self._ports(container.blocks[target_name])[0]
        if not 1 <= output <= outputs:
            _fail(f"{system}/{source_name} has {outputs} output port(s), not port {output}")
        if not 1 <= input_port <= inputs:
            _fail(f"{system}/{target_name} has {inputs} input port(s), not port {input_port}")
        for line in container.lines:
            if line.target == target_name and line.input == input_port:
                _fail(f"Input port {target_name}/{input_port} is already connected to {line.source}/{line.output}")
        container.lines.append(_Connection(source_name, output, target_name, input_port, line_name))
        diagram.dirty = True
        return Line(system, f"{source_name}/{output}", f"{target_name}/{input_port}")

    @staticmethod
    def _line_name(value):
        """Line label text; '' removes the label."""
        if not isinstance(value, str):
            _fail("Line names must be text")
        text = value.strip()
        if len(text) > 200 or any(ord(character) < 32 for character in text):
            _fail("Line names must be text without control characters (at most 200 characters)")
        return text or None

    def _line(self, line):
        """Return (diagram, connection) of a Line returned by connect_blocks."""
        system, source, target = line
        diagram, container = self._system(system)
        source_name, output = self._port(source, "Source")
        target_name, input_port = self._port(target, "Destination", container)
        for item in container.lines:
            if (item.source, item.output, item.target, item.input) == (source_name, output, target_name, input_port):
                return diagram, item
        _fail(f"No line from {source_name}/{output} to {target_name}/{input_port} in {system!r}")

    def _set_line_param(self, line, settings):
        diagram, connection = self._line(line)
        for key, value in settings:
            if key.replace("_", "").casefold() != "name":
                _fail(f"Lines have no settable parameter {key!r} (use 'Name')")
            connection.name = self._line_name(value)
        diagram.dirty = True

    def _get_line_param(self, line, name):
        _, connection = self._line(line)
        key = name.replace("_", "").casefold()
        if key == "name":
            return connection.name or ""
        if key in ("source", "srcport"):
            return f"{connection.source}/{connection.output}"
        if key in ("destination", "dstport"):
            return f"{connection.target}/{connection.input}"
        if key == "srcblock":
            return connection.source
        if key == "dstblock":
            return connection.target
        _fail(f"Lines have no parameter {name!r} (Name, SrcBlock, SrcPort, DstBlock, DstPort)")

    def disconnect_blocks(self, system, source=None, target=None):
        """Delete the line between an output port and an input port of a block diagram.

        Example: new_model('demo'); insert_block('Constant', 'demo/c'); insert_block('Output', 'demo/y'); connect_blocks('demo', 'c/1', 'y/1'); disconnect_blocks('demo', 'c/1', 'y/1')
        """
        if isinstance(system, Line):
            system, source, target = system
        diagram, container = self._system(system)
        source_name, output = self._port(source, "Source")
        target_name, input_port = self._port(target, "Destination", container)
        for line in container.lines:
            if (line.source, line.output, line.target, line.input) == (source_name, output, target_name, input_port):
                container.lines.remove(line)
                diagram.dirty = True
                return
        _fail(f"No line from {source_name}/{output} to {target_name}/{input_port} in {system!r}")

    def set_property(self, path, *pairs, **params):
        """Set model settings or block parameters of a block diagram.

        Model settings: StopTime, StartTime, FixedStep, Solver (ode1, ode2, ode4, discrete, or the
        variable-step ode45/ode23), RelTol, AbsTol, MaxStep, InitialStep ('auto' resets), ZeroCrossing
        ('on'/'off') and Refine. Block parameters accept library names or alternative names (Gain 'Multiplication'
        'Matrix(K*u)', Integrator 'ExternalReset' 'rising', VectorSplit 'Outputs' [2 1], ...), vectors and matrices
        as numeric arrays, plus 'Name', 'Position', 'SampleTime' and 'Orientation' (right, left, up, down).
        A line returned by connect_blocks accepts 'Name' (line label, '' removes it).

        Example: new_model('demo'); insert_block('Gain', 'demo/k'); set_property('demo/k', 'gain', [1, 2]); set_property('demo', 'StopTime', 2, 'Solver', 'ode45', 'RelTol', 1e-6)
        """
        settings = _pairs(pairs, params)
        if isinstance(path, Line):
            self._set_line_param(path, settings)
            return
        diagram, _, block, _ = self._locate(path)
        if block is not None:
            self._apply(path, settings)
            return
        diagram.config = _updated_config(diagram.config, settings)
        diagram.dirty = True

    def get_property(self, path, name):
        """Return a model setting or block parameter of a block diagram as text.

        Also supports 'Name', 'BlockType', 'Parent', 'Position', 'SampleTime', 'Ports',
        'DialogParameters', 'Description', 'Blocks', 'FileName', 'Dirty', the solver settings (RelTol,
        AbsTol, MaxStep, ...) and, for a model, 'SignalWidths' (compiles it: list of block, output, width)
        and 'SignalNames' (bus element names: list of block, output, names). Blocks also report
        'Orientation'; a StateMachine block reports 'ActiveStates' (dotted state paths after the latest simulation, [] before).
        Lines returned by connect_blocks report 'Name', 'SrcBlock', 'SrcPort', 'DstBlock' and 'DstPort'.

        Example: new_model('demo'); insert_block('Gain', 'demo/k', gain=3); get_property('demo/k', 'gain')
        """
        if not isinstance(name, str):
            _fail("Parameter names must be strings")
        if isinstance(path, Line):
            return self._get_line_param(path, name)
        diagram, _, block, parts = self._locate(path)
        key = name.replace("_", "").casefold()
        if block is None:
            config = _config_key(name)
            if config is not None:
                return diagram.config.get(config, _CONFIG_DEFAULTS[config])
            if key == "signalwidths":
                return _signal_widths(_engine().compile_model(diagram_model(diagram)))
            if key == "signalnames":
                return signal_names(_engine().compile_model(diagram_model(diagram)))
            if key == "name":
                return diagram.name
            if key == "filename":
                return "" if diagram.file is None else str(diagram.file)
            if key == "dirty":
                return "on" if diagram.dirty else "off"
            if key == "blocks":
                return list(diagram.system.blocks)
            _fail(f"Unknown model parameter {name!r}")
        target = self._param_name(block, name)
        if target is not None and (target == name or key != "name"):
            return block.params.get(target, _defaults(block.type)[target])
        if key == "name":
            return parts[-1]
        if key == "blocktype":
            return block.type
        if key == "parent":
            return "/".join(parts[:-1])
        if key == "position":
            if not all(item in block.layout for item in _LAYOUT):
                return [float(block.layout.get("x", 0)), float(block.layout.get("y", 0))] if block.layout else []
            x, y, width, height = (float(block.layout[item]) for item in _LAYOUT)
            return [x, y, x + width, y + height]
        if key == "sampletime":
            return block.sample_time if block.sample_time is not None else "-1"
        if key == "ports":
            return list(self._ports(block))
        if key == "dialogparameters":
            return {**_defaults(block.type), **block.params}
        if key == "description":
            return getattr(_library().get(block.type), "description", "")
        if key == "blocks" and block.system is not None:
            return list(block.system.blocks)
        if key == "orientation":
            return block.orientation or "right"
        if key == "activestates" and block.type == "StateMachine":
            if diagram.last_run is None:
                return []
            from .model_chart import active_states

            plan, result = diagram.last_run
            identifier = ".".join(parts[1:])
            if not any(item.id == identifier for item in plan.blocks):
                return []  # added after the latest simulation
            return active_states(plan, identifier, result)
        _fail(f"Block type {block.type} has no parameter {name!r}")

    def find_blocks(self, system=None, *pairs, **criteria):
        """List loaded models, or the paths of a block diagram that match parameter criteria.

        Use SearchDepth=1 for direct children, BlockType='Gain', Name or any block parameter.

        Example: new_model('demo'); insert_block('Gain', 'demo/k'); find_blocks('demo', BlockType='Gain')
        """
        if system is None:
            return list(self._models)
        filters = _pairs(pairs, criteria)
        limit = None
        conditions = []
        for name, value in filters:
            if name.replace("_", "").casefold() == "searchdepth":
                limit = int(value)
            else:
                conditions.append((name, value))
        diagram, container = self._system(system)
        if limit is not None and limit < 1:
            return [] if conditions else [system]
        results = [] if conditions else [system]
        for path, block in self._walk(container, system, 1, limit):
            if all(self._matches(path, name, value) for name, value in conditions):
                results.append(path)
        return results

    def _matches(self, path, name, value):
        try:
            actual = self.get_property(path, name)
        except ValueError:
            return False
        if isinstance(actual, str):
            expected = value if isinstance(value, str) else _text(value)
            return actual.casefold() == expected.strip().casefold()
        return actual == value

    def simulate(self, name, *pairs, stop_time=None, inputs=None):
        """Simulate a block diagram model and return its output (out = simulate('model')).

        The result has time, outputs, logged and states, plus out.tout (time column), out.yout (all
        top-level outputs as columns, vectors expanded) and out.<name> for every logged variable. With a
        session, VariableSink variables, tout and yout are written into the workspace. Name-value pairs:
        'StopTime' and model settings for this run only ('Solver', 'RelTol', 'AbsTol', 'MaxStep', ...);
        'WriteFiles', 'off' skips writing the files of FileSink blocks (written by default, relative to the
        current folder). inputs is an array with one row per time step and one column per Input element.
        Afterwards get_property('model/Chart', 'ActiveStates') reports the active states of a chart.

        Example: new_model('demo'); insert_block('Step', 'demo/u'); insert_block('TransferFunction', 'demo/plant', denominator=[0.5, 1]); insert_block('VariableSink', 'demo/log', name='y'); connect_blocks('demo', 'u/1', 'plant/1'); connect_blocks('demo', 'plant/1', 'log/1'); out = simulate('demo', stop_time=3)
        """
        diagram = self._diagram(name)
        overrides = []
        write_files = True
        for key, value in _pairs(pairs, {}):
            folded = key.replace("_", "").casefold()
            if folded == "stoptime":
                stop_time = value
            elif folded == "writefiles":
                write_files = value in (True, 1, "on") or (isinstance(value, str) and value.casefold() == "on")
            elif folded in ("returnworkspaceoutputs", "saveoutput", "savetime", "savestate", "saveformat"):
                continue
            elif _config_key(key) is not None:
                overrides.append((key, value))
            else:
                _fail(f"Unsupported simulate option {key!r}")
        if stop_time is not None:
            stop_time = _finite(_text(stop_time), "StopTime")
        run = diagram
        if overrides:
            run = copy.copy(diagram)
            run.config = _updated_config(diagram.config, overrides)
        engine = _engine()
        plan, external = self._bound_plan(run)
        if inputs is None:
            inputs = external
        result = simulation_output(engine.simulate(plan, stop_time=stop_time, inputs=inputs))
        diagram.last_run = (plan, result)
        if write_files:
            write_result_files(result, self._absolute(".") if self._session is not None else None)
        if self._session is not None:
            namespace = self._session.namespace
            for variable in _workspace_names(diagram.system):
                if variable in result.logged and variable.isidentifier() and not variable.startswith("__"):
                    namespace[variable] = np.asarray(result.logged[variable])
            namespace["tout"] = result.tout
            namespace["yout"] = result.yout
        return result

    def _fmu_ports(self, block, text):
        """Fill the inputs/outputs counts of an FMU block from its .fmu file."""
        from .model_fmu import fmu_info

        info = fmu_info(self._absolute(text))
        block.params["inputs"] = str(len(info.inputs))
        block.params["outputs"] = str(len(info.outputs))

    def _base(self):
        return str(self._absolute(".")) if self._session is not None else None

    def _bound_xml(self, diagram):
        """Model XML with workspace references replaced by their values, plus the external-input function."""
        from .model_workspace import bind_workspace

        namespace = self._session.namespace if self._session is not None else None
        xml, inputs, _ = bind_workspace(diagram_xml(diagram), namespace, base=self._base())
        return xml, inputs

    def _bound_plan(self, diagram):
        from .model_workspace import bind_workspace, workspace_links

        engine = _engine()
        xml = diagram_xml(diagram)
        if not workspace_links(xml) and 'type="FMU"' not in xml:
            return engine.compile_model(diagram_model(diagram)), None
        namespace = self._session.namespace if self._session is not None else None
        bound, inputs, _ = bind_workspace(xml, namespace, base=self._base())
        return engine.compile_model(parse_model(bound)), inputs

    def generate_code(self, name, file=None, language="c"):
        """Generate code from a block diagram model and return the path of the written file.

        language 'c' writes a self-contained C11 source file, 'python' a dependency-free Python module with the
        same step semantics (stdlib math only). Workspace references are inlined with their current values.
        Use export_fmu for a Functional Mock-up Unit.

        Example: new_model('demo'); insert_block('Constant', 'demo/c', value=2); insert_block('Output', 'demo/y'); connect_blocks('demo', 'c/1', 'y/1'); generate_code('demo', 'demo.c'); generate_code('demo', 'demo_model.py', language='python')
        """
        diagram = self._diagram(name)
        xml, _ = self._bound_xml(diagram)
        folded = str(language).casefold()
        if folded in ("c", "c11"):
            source, suffix = generate_c_xml(xml), ".c"
        elif folded in ("python", "py"):
            from .model_py import generate_python

            source, suffix = generate_python(_engine().compile_model(parse_model(xml))), ".py"
        else:
            _fail(f"Unsupported language {language!r} (use 'c' or 'python'; export_fmu writes an FMU)")
        path = self._absolute(file) if file is not None else self._absolute(f"{diagram.name}{suffix}")
        path.write_text(source, encoding="utf-8", newline="\n")
        return str(path)

    def export_fmu(self, name, file=None, binary=True):
        """Export a block diagram model as an FMI 2.0 Co-Simulation FMU (.fmu). Returns the path.

        The FMU contains the C sources (always) and, with binary=True and a C compiler on this machine, a
        compiled binary for this platform. Input blocks become FMU inputs, Output blocks outputs. Workspace references
        are inlined with their current values.

        Example: new_model('demo'); insert_block('Sine', 'demo/s'); insert_block('Output', 'demo/y'); connect_blocks('demo', 's/1', 'y/1'); export_fmu('demo', 'demo.fmu', binary=False)
        """
        from .model_fmu import export_fmu

        diagram = self._diagram(name)
        xml, _ = self._bound_xml(diagram)
        path = self._absolute(file) if file is not None else self._absolute(f"{diagram.name}.fmu")
        export_fmu(_engine().compile_model(parse_model(xml)), path, model_name=diagram.name, binary=binary)
        return str(path)

    # -- state charts ---------------------------------------------------------

    def new_chart(self, name="untitled"):
        """Create a new block diagram model with an empty state chart block named Chart.

        Edit the chart with get_chart('name/Chart') or chart_add_state, chart_add_transition and chart_add_data.

        Example: new_chart('lamp'); get_property('lamp/Chart', 'BlockType')
        """
        _identifier(name, "Model name")
        if name == "untitled" and name in self._models:
            number = 1
            while f"untitled{number}" in self._models:
                number += 1
            name = f"untitled{number}"
        self.new_model(name)
        self.insert_block("StateMachine", f"{name}/Chart")
        return name

    def get_chart(self, path):
        """Return a handle of a state chart block ('model/Chart', or a model with a single chart).

        Methods: add_data(name, scope, port=None, initial=None, value=None) with scope input, output, local
        or parameter; add_state(id, parent=None, entry='', during='', exit='', decomposition='exclusive',
        history=False, position=None); add_transition(source, target, label='') with label
        '[condition]{condition_action}/transition_action' and source None for the default transition;
        remove(id), remove_transition(index), states(), transitions(), data(), active_states() (after simulate).

        Example: new_chart('lamp'); chart = get_chart('lamp/Chart'); chart.add_data('y', 'output', port=1); chart.add_state('Off', entry='y = 0;'); chart.add_state('On', entry='y = 1;'); chart.add_transition(None, 'Off'); chart.add_transition('Off', 'On', '[after(5, tick)]'); chart.add_transition('On', 'Off', '[after(5, tick)]'); chart.states()
        """
        diagram, _, block, parts = self._locate(path)
        if block is None:
            charts = [item for item, entry in self._walk(diagram.system, diagram.name, 1, None) if entry.type == "StateMachine"]
            if len(charts) != 1:
                found = ", ".join(charts) or "none"
                _fail(f"Model {diagram.name!r} has {len(charts)} StateMachine blocks ({found}); pass the block path")
            path = charts[0]
        elif block.type != "StateMachine":
            _fail(f"{path!r} is a {block.type} block, not a Chart")
        return StateChart(self, path)

    def chart_add_state(self, chart, id, parent=None, entry="", during="", exit="", decomposition="exclusive",
                     history=False, position=None):
        """Add a state to a state chart block (inside parent when given); position is [left top right bottom].

        decomposition 'parallel' makes all children of the state active at once; history=True resumes the
        last active child when the state is re-entered. Actions are statements such as 'n = n + 1;'.

        Example: new_chart('demo'); chart_add_state('demo/Chart', 'Run', entry='n = 0;'); chart_add_state('demo/Chart', 'Fast', parent='Run')
        """
        return self.get_chart(chart).add_state(id, parent, entry, during, exit, decomposition, history, position)

    def chart_add_transition(self, chart, source, target, label=""):
        """Add a transition to a state chart block; source None or '' adds a default transition.

        label is '[condition]{condition_action}/transition_action' with temporal logic after(n, tick),
        after(t, sec), before, at, every and in(State). Returns the 0-based transition index.

        Example: new_chart('demo'); chart_add_state('demo/Chart', 'A'); chart_add_state('demo/Chart', 'B'); chart_add_transition('demo/Chart', '', 'A'); chart_add_transition('demo/Chart', 'A', 'B', '[after(1, sec)]')
        """
        return self.get_chart(chart).add_transition(source, target, label)

    def chart_add_data(self, chart, name, scope="local", port=None, initial=None, value=None):
        """Add or replace a data item of a state chart block: scope input, output (ports), local or parameter.

        Inputs and outputs become ports of the StateMachine block (numbered 1..n); parameters need value.

        Example: new_chart('demo'); chart_add_data('demo/Chart', 'u', 'input', port=1); chart_add_data('demo/Chart', 'gain', 'parameter', value=2); get_property('demo/Chart', 'Ports')
        """
        return self.get_chart(chart).add_data(name, scope, port, initial, value)
