"""Read, validate and write the versioned XML format for block models (versions 1 and 2).

Draft mode (``draft=True`` on ``parse_model``, ``load_model`` and ``validate_model``) checks only the XML
grammar, block types, parameter syntax, config values and ID uniqueness; unconnected or dangling ports, empty
models, port numbering and sample-time multiples are accepted so that editors can load and save work in
progress. ``model_to_xml``/``save_model`` always accept drafts; ``compile_model`` always validates fully.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import quoteattr

from .model_blocks import LIBRARY, NUMBER, ModelError, port_counts, resolve_params, workspace_reference


MODEL_VERSION = 1  # version 1 grammar; parse_model also reads LATEST_MODEL_VERSION
LATEST_MODEL_VERSION = 2
SOLVERS = ("ode1", "ode2", "ode4", "discrete", "ode45", "ode23")
ZERO_CROSSING = ("on", "off")
_VARIABLE_STEP = ("rel_tol", "abs_tol", "max_step", "initial_step", "zero_crossing", "refine", "max_consecutive_zc")
LAYOUT = ("x", "y", "width", "height")
ORIENTATIONS = ("right", "left", "up", "down")  # direction of signal flow through the block (M31 §6)

_PARAMETERS = {"Constant": "value", "Gain": "gain", "SampleDelay": "initial"}
_SOURCES = {"Input", "Constant"}
_KINDS = _PARAMETERS.keys() | {"Input", "Sum", "Output"}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_INPUT = re.compile(r"[0-9]+")
_WHITESPACE = " \t\n\r"


@dataclass(frozen=True)
class Config:
    """Solver settings. The variable-step fields (``rel_tol`` .. ``refine``) are used by ``ode45``/``ode23``
    only and kept (round-tripped) for the other solvers; ``max_step``/``initial_step`` None means auto
    (XML ``"auto"`` or absent). ``fixed_step`` stays the base sample time of discrete blocks."""

    solver: str = "ode4"
    fixed_step: float = 0.01
    start_time: float = 0.0
    stop_time: float = 10.0
    rel_tol: float = 1e-3
    abs_tol: float = 1e-6
    max_step: float | None = None
    initial_step: float | None = None
    zero_crossing: str = "on"
    refine: int = 1
    max_consecutive_zc: int = 1000  # Zeno limit of the variable-step solvers (M31 §4)
    external_input: str = ""  # workspace variable feeding the top-level Input blocks ([t, u1, ..., un]); "" = none


@dataclass(frozen=True)
class Block:
    """A block; version 1 uses ``value``, version 2 uses textual ``params`` and the other fields.

    ``sample_time`` None means the attribute is absent (same as -1). ``system`` is the inner
    Model of a Submodel. Layout fields are preserved by load/save and ignored by the engine.
    """

    id: str
    kind: str
    value: float | None = None
    params: tuple[tuple[str, str], ...] = ()
    sample_time: float | None = None
    x: float | None = None
    y: float | None = None
    width: float | None = None
    height: float | None = None
    system: "Model | None" = None
    chart: "object | None" = None  # model_chart.Chart of a StateMachine block (M31 §2)
    orientation: str | None = None  # layout only: None/"right" (default), "left", "up", "down"

    def param(self, name: str, default: str | None = None) -> str | None:
        return next((text for key, text in self.params if key == name), default)


@dataclass(frozen=True)
class Connection:
    source: str
    target: str
    input: int
    output: int = 1
    name: str | None = None  # line label / signal name (M31 §5); also names bus elements
    route: tuple[float, ...] = ()  # editor course of a hand-adjusted line; ignored by the engine


@dataclass(frozen=True)
class Model:
    """A model (version 1 or 2) or, with ``config`` None, the inner system of a Submodel."""

    blocks: tuple[Block, ...]
    connections: tuple[Connection, ...]
    version: int = 1
    name: str | None = None
    config: Config | None = None


class _ModelTree(ElementTree.TreeBuilder):
    def doctype(self, name, public_id, system_id):
        raise ModelError("Model XML cannot contain a DOCTYPE declaration")

    def pi(self, target, data):
        raise ModelError("Model XML cannot contain processing instructions")

    def start_ns(self, prefix, uri):
        raise ModelError("Model XML cannot contain namespace declarations")


def _check_element(element: ElementTree.Element, tag: str) -> None:
    if element.tag != tag:
        raise ModelError(f"Expected <{tag}>, found <{element.tag}>")
    if (element.text or "").strip(_WHITESPACE) or (element.tail or "").strip(_WHITESPACE):
        raise ModelError(f"Unexpected text in or after <{tag}>")


def _check_attributes(element: ElementTree.Element, expected: set[str]) -> None:
    missing = expected - element.attrib.keys()
    if missing:
        raise ModelError(f"Missing attribute(s) on <{element.tag}>: {', '.join(sorted(missing))}")
    unexpected = element.attrib.keys() - expected
    if unexpected:
        raise ModelError(f"Unknown attribute(s) on <{element.tag}>: {', '.join(sorted(unexpected))}")


def _parse_block(element: ElementTree.Element) -> Block:
    _check_element(element, "block")
    if len(element):
        raise ModelError("<block> cannot contain child elements")
    identifier, kind = element.get("id"), element.get("type")
    if kind is not None and kind not in _KINDS:
        raise ModelError(f"Unknown block type {kind!r} for block {identifier!r}")
    parameter = _PARAMETERS.get(kind)
    attributes = {"id", "type"}
    if parameter is not None:
        attributes.add(parameter)
    _check_attributes(element, attributes)
    value = None
    if parameter is not None:
        literal = element.attrib[parameter].strip(_WHITESPACE)
        if not _NUMBER.fullmatch(literal):
            raise ModelError(f"Block {identifier!r} requires a finite decimal {parameter}")
        value = float(literal)
    return Block(element.attrib["id"], element.attrib["type"], value)


def _parse_connection(element: ElementTree.Element) -> Connection:
    _check_element(element, "connect")
    _check_attributes(element, {"from", "to", "input"})
    if len(element):
        raise ModelError("<connect> cannot contain child elements")
    source, target = element.attrib["from"], element.attrib["to"]
    literal = element.attrib["input"]
    if not _INPUT.fullmatch(literal):
        raise ModelError(f"Connection to {target!r} requires a positive integer input")
    try:
        input_number = int(literal)
    except ValueError as error:
        raise ModelError(f"Input number on connection to {target!r} is too large") from error
    return Connection(source, target, input_number)


def _is_finite(value: float | None) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_blocks(model: Model, draft: bool = False) -> dict[str, Block]:
    if not model.blocks and not draft:
        raise ModelError("A model requires at least one block")
    blocks = {}
    for block in model.blocks:
        if not isinstance(block, Block):
            raise ModelError("A model requires Block objects in its blocks tuple")
        if not isinstance(block.id, str) or not _IDENTIFIER.fullmatch(block.id):
            raise ModelError(f"Invalid block ID {block.id!r}")
        if block.id in blocks:
            raise ModelError(f"Duplicate block ID {block.id!r}")
        if block != Block(block.id, block.kind, block.value):
            raise ModelError(f"Block {block.id!r} uses version 2 fields in a version 1 model")
        if not isinstance(block.kind, str) or block.kind not in _KINDS:
            raise ModelError(f"Unknown block type {block.kind!r} for block {block.id!r}")
        parameter = _PARAMETERS.get(block.kind)
        if parameter is not None:
            if not _is_finite(block.value):
                raise ModelError(f"Block {block.id!r} requires a finite decimal {parameter}")
        elif block.value is not None:
            raise ModelError(f"{block.kind} block {block.id!r} does not take a parameter")
        blocks[block.id] = block
    return blocks


def _validate_connections(model: Model, blocks: dict[str, Block]) -> None:
    inputs: dict[str, set[int]] = {identifier: set() for identifier in blocks}
    for connection in model.connections:
        if not isinstance(connection, Connection):
            raise ModelError("A model requires Connection objects in its connections tuple")
        if connection.output != 1:
            raise ModelError("Version 1 connections cannot select an output")
        source, target, input_number = connection.source, connection.target, connection.input
        if not isinstance(source, str) or source not in blocks:
            raise ModelError(f"Unknown source block {source!r}")
        if not isinstance(target, str) or target not in blocks:
            raise ModelError(f"Unknown target block {target!r}")
        if blocks[source].kind == "Output":
            raise ModelError(f"Output block {source!r} cannot be a connection source")
        target_kind = blocks[target].kind
        if target_kind in _SOURCES:
            raise ModelError(f"{target_kind} block {target!r} does not have inputs")
        if type(input_number) is not int or input_number < 1:
            raise ModelError(f"Connection to {target!r} requires a positive integer input")
        if input_number in inputs[target]:
            raise ModelError(f"Multiple sources for input {input_number} of {target!r}")
        inputs[target].add(input_number)

    for identifier, block in blocks.items():
        slots = inputs[identifier]
        if block.kind == "Sum":
            if len(slots) < 2 or max(slots) != len(slots):
                raise ModelError(f"Sum block {identifier!r} requires at least two contiguous inputs starting at 1")
        elif block.kind not in _SOURCES and slots != {1}:
            raise ModelError(f"{block.kind} block {identifier!r} requires exactly input 1")


def _validate_draft_connections(model: Model) -> None:
    for connection in model.connections:
        if not isinstance(connection, Connection):
            raise ModelError("A model requires Connection objects in its connections tuple")
        if not isinstance(connection.source, str) or not isinstance(connection.target, str):
            raise ModelError("Connection endpoints must be block IDs")
        for name in ("input", "output"):
            number = getattr(connection, name)
            if type(number) is not int or number < 1:
                raise ModelError(f"Connection to {connection.target!r} requires a positive integer {name}")


def validate_model(model: Model, *, draft: bool = False) -> None:
    """Check block and connection structure before scheduling a model (see the module docstring for drafts)."""
    if not isinstance(model, Model) or not isinstance(model.blocks, tuple) or not isinstance(model.connections, tuple):
        raise ModelError("Model with tuples of blocks and connections is required")
    if model.version == LATEST_MODEL_VERSION:
        _validate_v2(model, draft)
        return
    if model.version != MODEL_VERSION or model.name is not None or model.config is not None:
        raise ModelError("A version 1 model has no name or config; use version 2")
    blocks = _validate_blocks(model, draft)
    if draft:
        _validate_draft_connections(model)
    else:
        _validate_connections(model, blocks)


def parse_model(xml: str | bytes, *, draft: bool = False) -> Model:
    """Parse a version 1 or 2 XML document and check its block and connection structure."""
    try:
        root = ElementTree.fromstring(xml, parser=ElementTree.XMLParser(target=_ModelTree()))
    except ModelError:
        raise
    except (ElementTree.ParseError, LookupError, ValueError) as error:
        raise ModelError(f"Invalid model XML: {error}") from error
    _check_element(root, "model")
    if root.get("version") == str(LATEST_MODEL_VERSION):
        return _parse_v2(root, draft)
    _check_attributes(root, {"version"})
    if root.attrib["version"] != str(MODEL_VERSION):
        raise ModelError(f"Unsupported model version {root.attrib['version']!r}, expected 1 or 2")
    if len(root) != 2:
        raise ModelError("<model> requires one <blocks> section followed by one <connections> section")
    block_section, connection_section = root
    _check_element(block_section, "blocks")
    _check_attributes(block_section, set())
    _check_element(connection_section, "connections")
    _check_attributes(connection_section, set())
    model = Model(
        tuple(_parse_block(element) for element in block_section),
        tuple(_parse_connection(element) for element in connection_section),
    )
    validate_model(model, draft=draft)
    return model


def load_model(path: str | Path, *, draft: bool = False) -> Model:
    """Read a model XML file, respecting its XML encoding declaration."""
    filename = Path(path)
    try:
        return parse_model(filename.read_bytes(), draft=draft)
    except ModelError as error:
        raise ModelError(f"{filename}: {error}") from error


# ---------------------------------------------------------------------------
# Version 2


def _check_attributes_v2(element: ElementTree.Element, required: set[str], optional: set[str]) -> None:
    missing = required - element.attrib.keys()
    if missing:
        raise ModelError(f"Missing attribute(s) on <{element.tag}>: {', '.join(sorted(missing))}")
    unexpected = element.attrib.keys() - required - optional
    if unexpected:
        raise ModelError(f"Unknown attribute(s) on <{element.tag}>: {', '.join(sorted(unexpected))}")


def _decimal(element: ElementTree.Element, name: str) -> float | None:
    literal = element.get(name)
    if literal is None:
        return None
    literal = literal.strip(_WHITESPACE)
    value = float(literal) if _NUMBER.fullmatch(literal) else math.nan
    if not math.isfinite(value):
        raise ModelError(f"Attribute {name!r} on <{element.tag}> requires a finite decimal number")
    return value


def _parse_param(element: ElementTree.Element) -> tuple[str, str]:
    _check_element(element, "param")
    _check_attributes(element, {"name", "value"})
    if len(element):
        raise ModelError("<param> cannot contain child elements")
    return element.attrib["name"], element.attrib["value"]


def _parse_block_v2(element: ElementTree.Element) -> Block:
    _check_element(element, "block")
    _check_attributes_v2(element, {"id", "type"}, {"sample_time", "orientation", *LAYOUT})
    identifier, kind = element.attrib["id"], element.attrib["type"]
    if kind not in LIBRARY:
        raise ModelError(f"Unknown block type {kind!r} for block {identifier!r}")
    params, system, chart = [], None, None
    for child in element:
        if child.tag == "system" and kind == "Submodel" and system is None:
            _check_element(child, "system")
            _check_attributes(child, set())
            system = _parse_system(child, f"Submodel {identifier!r}")
        elif child.tag == "chart" and kind == "StateMachine" and chart is None:
            from .model_chart import parse_chart
            chart = parse_chart(child, identifier)
        elif child.tag == "param" and system is None and chart is None:
            params.append(_parse_param(child))
        else:
            raise ModelError(f"Unexpected <{child.tag}> in block {identifier!r}")
    if kind == "Submodel" and system is None:
        raise ModelError(f"Submodel {identifier!r} requires one <system> element")
    if kind == "StateMachine" and chart is None:
        from .model_chart import Chart
        chart = Chart()
    layout = {name: _decimal(element, name) for name in LAYOUT}
    orientation = element.get("orientation")
    if orientation is not None:
        orientation = orientation.strip(_WHITESPACE)
    return Block(identifier, kind, None, tuple(params), _decimal(element, "sample_time"), system=system,
                 chart=chart, orientation=orientation, **layout)


def _parse_connection_v2(element: ElementTree.Element) -> Connection:
    _check_element(element, "connect")
    _check_attributes_v2(element, {"from", "to", "input"}, {"output", "name", "route"})
    if len(element):
        raise ModelError("<connect> cannot contain child elements")
    source, target = element.attrib["from"], element.attrib["to"]
    numbers = []
    for name in ("input", "output"):
        literal = element.get(name, "1")
        if not _INPUT.fullmatch(literal) or len(literal) > 6:
            raise ModelError(f"Connection to {target!r} requires a positive integer {name}")
        numbers.append(int(literal))
    name = element.get("name")
    literals = element.get("route", "").split()
    if len(literals) > 64 or not all(_NUMBER.fullmatch(literal) and math.isfinite(float(literal))
                                     for literal in literals):
        raise ModelError(f"Connection to {target!r} has an invalid route")
    return Connection(source, target, numbers[0], numbers[1], name.strip(_WHITESPACE) if name is not None else None,
                      tuple(float(literal) for literal in literals))


def _parse_system(element: ElementTree.Element, owner: str) -> Model:
    if len(element) != 2:
        raise ModelError(f"{owner} requires one <blocks> section followed by one <connections> section")
    block_section, connection_section = element
    _check_element(block_section, "blocks")
    _check_attributes(block_section, set())
    _check_element(connection_section, "connections")
    _check_attributes(connection_section, set())
    return Model(
        tuple(_parse_block_v2(child) for child in block_section),
        tuple(_parse_connection_v2(child) for child in connection_section),
        LATEST_MODEL_VERSION,
    )


def _parse_v2(root: ElementTree.Element, draft: bool = False) -> Model:
    _check_attributes_v2(root, {"version"}, {"name"})
    name = root.get("name")
    children = list(root)
    config = Config()
    if children and children[0].tag == "config":
        element = children.pop(0)
        _check_element(element, "config")
        _check_attributes_v2(element, set(), {"solver", "fixed_step", "start_time", "stop_time", "external_input",
                                              *_VARIABLE_STEP})
        if len(element):
            raise ModelError("<config> cannot contain child elements")
        numbers = {key: _decimal(element, key) for key in ("fixed_step", "start_time", "stop_time", "rel_tol",
                                                           "abs_tol")}
        for key in ("max_step", "initial_step"):
            if element.get(key, "").strip(_WHITESPACE) != "auto":
                numbers[key] = _decimal(element, key)
        if element.get("zero_crossing") is not None:
            numbers["zero_crossing"] = element.get("zero_crossing").strip(_WHITESPACE)
        refine = element.get("refine")
        if refine is not None:
            refine = refine.strip(_WHITESPACE)
            if not _INPUT.fullmatch(refine) or len(refine) > 6:
                raise ModelError("Attribute 'refine' on <config> requires a positive integer")
            numbers["refine"] = int(refine)
        limit = element.get("max_consecutive_zc")
        if limit is not None:
            limit = limit.strip(_WHITESPACE)
            if not _INPUT.fullmatch(limit) or len(limit) > 9:
                raise ModelError("Attribute 'max_consecutive_zc' on <config> requires a positive integer")
            numbers["max_consecutive_zc"] = int(limit)
        external = element.get("external_input")
        if external is not None:
            numbers["external_input"] = external.strip(_WHITESPACE)
        config = Config(element.get("solver", config.solver),
                        **{key: value for key, value in numbers.items() if value is not None})
    system = ElementTree.Element("system")
    system.extend(children)
    inner = _parse_system(system, "<model>")
    model = Model(inner.blocks, inner.connections, LATEST_MODEL_VERSION, name, config)
    validate_model(model, draft=draft)
    return model


def _is_number(value) -> bool:
    return type(value) in (float, int) and _is_finite(value)


def port_numbers(blocks: tuple[Block, ...], kind: str, owner: str = "model") -> list[Block]:
    """Return the Input or Output blocks of one system level ordered by their port number."""
    ports = [block for block in blocks if block.kind == kind]
    numbered = {}
    for position, block in enumerate(ports, start=1):
        number = resolve_params(kind, block.params, block.id)["port"] or position
        if number in numbered:
            raise ModelError(f"Duplicate {kind} port {number} in {owner}")
        numbered[number] = block
    if numbered and set(numbered) != set(range(1, len(numbered) + 1)):
        raise ModelError(f"{kind} ports of {owner} must be numbered contiguously from 1")
    return [numbered[number] for number in sorted(numbered)]


def _validate_system(system: Model, config: Config, prefix: str, draft: bool = False) -> None:
    owner = f"submodel {prefix[:-1]!r}" if prefix else "model"
    if not isinstance(system.blocks, tuple) or not isinstance(system.connections, tuple):
        raise ModelError("Model with tuples of blocks and connections is required")
    if not system.blocks and not draft:
        raise ModelError(f"The {owner} requires at least one block")
    counts: dict[str, tuple[int, int]] = {}
    for block in system.blocks:
        if not isinstance(block, Block):
            raise ModelError("A model requires Block objects in its blocks tuple")
        if not isinstance(block.id, str) or not _IDENTIFIER.fullmatch(block.id):
            raise ModelError(f"Invalid block ID {prefix}{block.id!r}")
        path = prefix + block.id
        if block.id in counts:
            raise ModelError(f"Duplicate block ID {path!r}")
        if not isinstance(block.kind, str) or block.kind not in LIBRARY:
            raise ModelError(f"Unknown block type {block.kind!r} for block {path!r}")
        if block.value is not None:
            raise ModelError(f"Block {path!r}: version 2 blocks use params instead of value")
        if not isinstance(block.params, tuple):
            raise ModelError(f"Block {path!r}: params must be a tuple of (name, text) pairs")
        params = resolve_params(block.kind, block.params, path, references=draft)
        if block.orientation is not None and block.orientation not in ORIENTATIONS:
            raise ModelError(f"Block {path!r}: orientation must be one of {', '.join(ORIENTATIONS)}")
        for name in LAYOUT:
            value = getattr(block, name)
            if value is not None and not _is_number(value):
                raise ModelError(f"Block {path!r}: {name} must be a finite number")
        sample = block.sample_time
        if sample is not None:
            if not _is_number(sample) or (sample < 0 and sample != -1):
                raise ModelError(f"Block {path!r}: sample_time must be -1, 0 or positive")
            if block.kind == "Submodel":
                raise ModelError(f"Submodel {path!r} does not take a sample_time")
            if sample > 0 and not draft:
                multiple = round(sample / config.fixed_step)
                if multiple < 1 or abs(sample - multiple * config.fixed_step) > 1e-9 * sample:
                    raise ModelError(f"Block {path!r}: sample_time {sample!r} is not an integer multiple "
                                     f"of fixed_step {config.fixed_step!r}")
        if block.kind == "Submodel":
            if not isinstance(block.system, Model) or block.system.config is not None:
                raise ModelError(f"Submodel {path!r} requires an inner system")
            _validate_system(block.system, config, path + ".", draft)
            counts[block.id] = port_counts("Submodel", system=block.system)
        elif block.kind == "StateMachine":
            from .model_chart import Chart, validate_chart
            if block.system is not None or not isinstance(block.chart, Chart):
                raise ModelError(f"Chart {path!r} requires a model_chart.Chart")
            validate_chart(block.chart, path, draft=draft)
            counts[block.id] = port_counts("StateMachine", params, chart=block.chart)
        else:
            if block.system is not None or block.chart is not None:
                raise ModelError(f"Only Submodel blocks contain a system and only StateMachine blocks a chart ({path!r})")
            counts[block.id] = port_counts(block.kind, params)
    if draft:
        _validate_draft_connections(system)
        return
    for kind in ("EnableInput", "TriggerInput"):
        ports = [block.id for block in system.blocks if block.kind == kind]
        if ports and not prefix:
            raise ModelError(f"{kind} block {ports[0]!r} is only allowed inside a Submodel")
        if len(ports) > 1:
            raise ModelError(f"The {owner} contains more than one {kind} ({', '.join(map(repr, ports))})")
    port_numbers(system.blocks, "Input", owner)
    port_numbers(system.blocks, "Output", owner)

    kinds = {block.id: block.kind for block in system.blocks}
    connected: dict[str, set[int]] = {identifier: set() for identifier in counts}
    for connection in system.connections:
        if not isinstance(connection, Connection):
            raise ModelError("A model requires Connection objects in its connections tuple")
        _check_line_name(connection, prefix)
        source, target = connection.source, connection.target
        if not isinstance(source, str) or source not in counts:
            raise ModelError(f"Unknown source block {prefix}{source!r}")
        if not isinstance(target, str) or target not in counts:
            raise ModelError(f"Unknown target block {prefix}{target!r}")
        outputs, inputs = counts[source][1], counts[target][0]
        if type(connection.output) is not int or not 1 <= connection.output <= max(outputs, 1) or not outputs:
            raise ModelError(f"{kinds[source]} block {prefix + source!r} has no output {connection.output!r}")
        if type(connection.input) is not int or not 1 <= connection.input <= max(inputs, 1) or not inputs:
            raise ModelError(f"{kinds[target]} block {prefix + target!r} has no input {connection.input!r}")
        if connection.input in connected[target]:
            raise ModelError(f"Multiple sources for input {connection.input} of {prefix + target!r}")
        connected[target].add(connection.input)
    for identifier, (inputs, _) in counts.items():
        missing = sorted(set(range(1, inputs + 1)) - connected[identifier])
        if missing:
            raise ModelError(f"Input {missing[0]} of {kinds[identifier]} block {prefix + identifier!r} is not connected")


def _check_line_name(connection: Connection, prefix: str) -> None:
    name = connection.name
    if name is not None and (not isinstance(name, str) or not name or len(name) > 200
                             or any(ord(c) < 32 for c in name)):
        raise ModelError(f"Line to {prefix}{connection.target!r}: name must be non-empty text without control "
                         "characters (at most 200 characters)")


def _validate_v2(model: Model, draft: bool = False) -> None:
    if model.name is not None and (not isinstance(model.name, str) or not _IDENTIFIER.fullmatch(model.name)):
        raise ModelError(f"Invalid model name {model.name!r}")
    config = model.config
    if not isinstance(config, Config):
        raise ModelError("A version 2 model requires a Config")
    if config.solver not in SOLVERS:
        raise ModelError(f"Unknown solver {config.solver!r}, expected one of {', '.join(SOLVERS)}")
    if not all(map(_is_number, (config.fixed_step, config.start_time, config.stop_time))):
        raise ModelError("fixed_step, start_time and stop_time must be finite numbers")
    if config.fixed_step <= 0:
        raise ModelError("fixed_step must be positive")
    if config.stop_time <= config.start_time:
        raise ModelError("stop_time must be greater than start_time")
    for name in ("rel_tol", "abs_tol"):
        value = getattr(config, name)
        if not _is_number(value) or value <= 0:
            raise ModelError(f"{name} must be a positive finite number")
    if config.rel_tol >= 1:
        raise ModelError("rel_tol must be less than 1")
    for name in ("max_step", "initial_step"):
        value = getattr(config, name)
        if value is not None and (not _is_number(value) or value <= 0):
            raise ModelError(f"{name} must be 'auto' or a positive finite number")
    if not isinstance(config.external_input, str) or (
            config.external_input and not workspace_reference(NUMBER, config.external_input)):
        raise ModelError(f"external_input must be empty or a workspace variable name, got {config.external_input!r}")
    if config.zero_crossing not in ZERO_CROSSING:
        raise ModelError(f"zero_crossing must be 'on' or 'off', got {config.zero_crossing!r}")
    if type(config.refine) is not int or not 1 <= config.refine <= 1000:
        raise ModelError("refine must be an integer from 1 to 1000")
    if type(config.max_consecutive_zc) is not int or not 1 <= config.max_consecutive_zc <= 100_000_000:
        raise ModelError("max_consecutive_zc must be an integer from 1 to 100000000")
    _validate_system(model, config, "", draft)


def _attr(text: str) -> str:
    return quoteattr(text, {"\n": "&#10;", "\r": "&#13;", "\t": "&#9;"})


def _number_text(value: float) -> str:
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def _write_system(system: Model, lines: list[str], indent: str) -> None:
    lines.append(f"{indent}<blocks>")
    for block in system.blocks:
        attributes = f"id={_attr(block.id)} type={_attr(block.kind)}"
        for name in LAYOUT:
            if getattr(block, name) is not None:
                attributes += f' {name}="{_number_text(getattr(block, name))}"'
        if block.sample_time is not None:
            attributes += f' sample_time="{_number_text(block.sample_time)}"'
        if block.orientation is not None and block.orientation != "right":
            attributes += f" orientation={_attr(block.orientation)}"
        params = list(block.params)
        if block.value is not None:  # version 1 block converted to a version 2 parameter
            params = [({"Constant": "value", "Gain": "gain", "SampleDelay": "initial"}[block.kind],
                       _number_text(block.value))]
        if not params and block.system is None and block.chart is None:
            lines.append(f"{indent}  <block {attributes}/>")
            continue
        lines.append(f"{indent}  <block {attributes}>")
        for name, text in params:
            lines.append(f"{indent}    <param name={_attr(name)} value={_attr(text)}/>")
        if block.system is not None:
            lines.append(f"{indent}    <system>")
            _write_system(block.system, lines, indent + "      ")
            lines.append(f"{indent}    </system>")
        if block.chart is not None:
            from .model_chart import chart_to_xml
            lines.extend(chart_to_xml(block.chart, indent + "    "))
        lines.append(f"{indent}  </block>")
    lines.append(f"{indent}</blocks>")
    lines.append(f"{indent}<connections>")
    for connection in system.connections:
        output = f' output="{connection.output}"' if connection.output != 1 else ""
        name = f" name={_attr(connection.name)}" if connection.name is not None else ""
        if connection.route:
            course = " ".join(str(int(value)) if float(value).is_integer() else repr(float(value))
                              for value in connection.route)
            name += f' route="{course}"'
        lines.append(f"{indent}  <connect from={_attr(connection.source)}{output} "
                     f"to={_attr(connection.target)} input=\"{connection.input}\"{name}/>")
    lines.append(f"{indent}</connections>")


def _upgrade_v1(model: Model) -> Model:
    """Express a version 1 model in version 2: discrete solver, unit step, explicit Sum signs."""
    counts = {}
    for connection in model.connections:
        counts[connection.target] = max(counts.get(connection.target, 0), connection.input)
    blocks = tuple(
        Block(block.id, block.kind, params=(("signs", "+" * counts.get(block.id, 2)),)) if block.kind == "Sum"
        else block for block in model.blocks
    )
    steps = 10.0
    return Model(blocks, model.connections, LATEST_MODEL_VERSION, None, Config("discrete", 1.0, 0.0, steps))


def _variable_step_text(config: Config) -> str:
    """Variable-step attributes that differ from their defaults (default documents stay unchanged)."""
    default, text = Config(), ""
    for name in _VARIABLE_STEP:
        value = getattr(config, name)
        if value == getattr(default, name):
            continue
        if isinstance(value, str) or type(value) is int:
            text += f' {name}="{value}"'
        else:
            text += f' {name}="{_number_text(value)}"'
    return text


def model_to_xml(model: Model) -> str:
    """Serialize a model (drafts included) as a version 2 document; layout, parameters and order round-trip."""
    validate_model(model, draft=True)
    if model.version == MODEL_VERSION:
        model = _upgrade_v1(model)
    config = model.config
    name = f" name={_attr(model.name)}" if model.name is not None else ""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model version="{LATEST_MODEL_VERSION}"{name}>',
        f'  <config solver="{config.solver}" fixed_step="{_number_text(config.fixed_step)}" '
        f'start_time="{_number_text(config.start_time)}" stop_time="{_number_text(config.stop_time)}"'
        f'{_variable_step_text(config)}'
        f'{f" external_input={_attr(config.external_input)}" if config.external_input else ""}/>',
    ]
    _write_system(model, lines, "  ")
    lines.append("</model>")
    return "\n".join(lines) + "\n"


def save_model(model: Model, path: str | Path) -> None:
    """Write a model as a UTF-8 version 2 XML file."""
    Path(path).write_text(model_to_xml(model), encoding="utf-8")
