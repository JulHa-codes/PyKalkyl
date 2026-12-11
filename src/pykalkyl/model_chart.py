"""State charts for block models — MODELING.md M31 §1–§3.

A ``StateMachine`` block (registered in ``model_library_chart``) carries a :class:`Chart` in ``model_xml.Block.chart``.
This module holds everything chart specific: the immutable data model, XML reading/writing, validation, the
action-language parser, the compiler to an intermediate form (IR), the Python executor of the IR and the C11
emitter of the same IR, so Python and C perform identical floating-point operations.

Data model (frozen dataclasses, build or modify charts through them)
--------------------------------------------------------------------
``Chart(data=(), states=(), transitions=())``  ``states`` are the top-level states, ``transitions`` all
transitions of the chart in document order. Helpers returning new charts: ``with_data(ChartData)`` (append or
replace by name), ``with_state(ChartState, parent=None)`` (append as last child of ``parent``, or replace the
state with the same id in place keeping its children when the new state has none), ``with_transition(t)``,
``replace_state(id, **changes)``, ``remove(id)`` (a data name or a state id; removing a state also removes its
descendants and every transition touching them), ``remove_transition(index)``. Queries: ``state(id)``,
``parent_of(id)`` (parent id or None), ``walk()`` (``(state, parent_id, depth)`` depth first, document order),
``state_ids()``, ``data_item(name)``, ``transitions_from(id)`` (None: default transitions).
``ChartData(name, scope="local", port=None, initial=None, value=None)`` (scope input/output/local/parameter).
``ChartState(id, entry="", during="", exit="", children=(), decomposition="exclusive", history=False, x=None,
y=None, width=None, height=None)``.
``ChartTransition(source, target, label="", points=())``: ``source`` None for a default transition; ``points``
a tuple of ``(x, y)`` editor waypoints; ``condition``, ``condition_action`` and ``transition_action`` are the
label parts (``label_parts(label)``; a malformed label raises ``ModelError``).

XML (§1): ``parse_chart(element, block_id)`` reads the grammar (unknown elements/attributes, non-numeric
attributes, misplaced text are errors), ``validate_chart(chart, path, draft)`` checks everything else and
``chart_to_xml(chart, indent)`` writes the canonical form (data, states with nested states, transitions;
default attribute values omitted; action texts stripped). ``chart_ports(chart, params)`` gives the port counts.

Execution (§2)
--------------
The chart compiles to a :class:`ChartProgram` (``PlanBlock.params["chart"]``). Its state vector has ``n`` slots,
stored twice in the block's discrete state (``d[0:n]`` current, ``d[n:2n]`` pending):

* one *activity slot* per exclusive level that has child states, in depth-first order (slot 0 = chart level):
  the 1-based index of the active child, 0 for none. A state is active when every exclusive ancestor level
  selects it. With ``history="true"`` the slot keeps its value when the state is exited and re-entry resumes
  that child (shallow history; inner states follow their own default/history).
* output and local data (declaration order),
* per state using temporal logic: a tick counter (0 on entry, +1 each later chart step in which the state is
  visited, before its transitions are tested) and the entry time.

``output`` copies current -> pending, runs one chart step on the pending copy and writes the outputs from it;
``update`` commits pending -> current. The step: an exclusive level without an active child runs its default
transition (on the first step this enters the chart; a false default condition is retried every step); an
active state increments its counter, tests its outgoing transitions in document order and takes the first true
one (condition action, exit of the source side up to the lowest common ancestor — inner to outer, parallel
children in reverse order —, transition action, entry outer to inner, with the destination's defaults/history),
otherwise runs its ``during`` action and visits its children (parallel children in document order, each
re-checked for activity because a transition in an earlier sibling may have left the parallel state). A
transition between different children of a parallel state is an error. Conditions are true when != 0 (NaN is
true, as in C).

Temporal logic counts from the entry of the owning state (transition source, or the state of a ``during``
action): ``after(n, tick)`` c >= n, ``before`` c < n, ``at`` c == n, ``every`` n > 0 and fmod(c, n) == 0;
``after(n, sec)`` (t - t_entry) >= n - 1e-9*max(1, |n|), ``before(n, sec)`` its negation (the small tolerance
makes ``after(0.3, sec)`` fire on the grid step 0.3 s after entry despite rounding of t).

Arithmetic: every expression node is one double operation in Python (closures built once per program) and in C
(nested expressions with explicit parentheses, temporaries for functions that use an argument twice), with
``model_registry.div`` / ``FUNCTIONS`` and the C99 helpers of ``model_library_ext`` (``c_round`` half away from
zero, ``fix`` = trunc, floored ``mod``, ``rem`` = fmod, NaN-aware ``min``/``max``, ``sign``, scaled ``hypot``).
Comparisons and logic yield 1.0/0.0. ``&``/``|`` equal ``&&``/``||`` on scalars.

``active_states(source, block_id, state=None)`` returns the active state ids as dotted paths (outer states
first, e.g. ``["Run", "Run.Red"]``). ``source`` is an ``ExecutionPlan`` (or a ``Model``/path, compiled) and
``state`` one of: None (initial state: no state active before the first step), a ``SimulationResult`` (its final
``states``), a ``Simulator`` (its current state), the block's own state slice (2n values) or the plan's whole
discrete state vector. The arguments may also be given as ``(result, block_id, plan)``. The pending half is
decoded, i.e. the state after the most recent chart step.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from xml.sax.saxutils import escape, quoteattr

from .model_blocks import ModelError, parse_scalar

__all__ = ["Chart", "ChartData", "ChartProgram", "ChartState", "ChartTransition", "SCOPES", "active_states",
           "chart_ports", "chart_to_xml", "compile_chart", "emit_chart_c", "label_parts", "parse_action",
           "parse_chart", "validate_chart"]

SCOPES = ("input", "output", "local", "parameter")
DECOMPOSITIONS = ("exclusive", "parallel")
UNARY_FUNCTIONS = ("abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan", "asin", "acos", "atan", "sinh",
                   "cosh", "tanh", "floor", "ceil", "round", "fix", "sign")
BINARY_FUNCTIONS = ("atan2", "mod", "rem", "min", "max", "hypot", "pow")
TEMPORAL = ("after", "before", "at", "every")
KEYWORDS = ("if", "elseif", "else", "end")
RESERVED = frozenset(("t", "in", "tick", "sec", "true", "false", "pi", "e") + TEMPORAL + KEYWORDS
                     + UNARY_FUNCTIONS + BINARY_FUNCTIONS)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_WHITESPACE = " \t\n\r"
_MAX_TEXT, _MAX_DEPTH, _MAX_STATES = 20000, 64, 2000
_TOLERANCE = 1e-9


# ---------------------------------------------------------------------------
# Data model


@dataclass(frozen=True)
class ChartData:
    name: str
    scope: str = "local"
    port: int | None = None
    initial: float | None = None
    value: float | None = None


@dataclass(frozen=True)
class ChartState:
    id: str
    entry: str = ""
    during: str = ""
    exit: str = ""
    children: tuple["ChartState", ...] = ()
    decomposition: str = "exclusive"
    history: bool = False
    x: float | None = None
    y: float | None = None
    width: float | None = None
    height: float | None = None


@dataclass(frozen=True)
class ChartTransition:
    source: str | None
    target: str
    label: str = ""
    points: tuple[tuple[float, float], ...] = ()

    @property
    def condition(self) -> str:
        return label_parts(self.label)[0][0]

    @property
    def condition_action(self) -> str:
        return label_parts(self.label)[1][0]

    @property
    def transition_action(self) -> str:
        return label_parts(self.label)[2][0]


@dataclass(frozen=True)
class Chart:
    data: tuple[ChartData, ...] = ()
    states: tuple[ChartState, ...] = ()
    transitions: tuple[ChartTransition, ...] = ()

    # -- queries ---------------------------------------------------------------------------------------
    def walk(self):
        """Yield ``(state, parent_id, depth)`` depth first in document order."""
        stack = [(state, None, 0) for state in reversed(self.states)]
        while stack:
            state, parent, depth = stack.pop()
            yield state, parent, depth
            stack.extend((child, state.id, depth + 1) for child in reversed(state.children))

    def state_ids(self) -> list[str]:
        return [state.id for state, _, _ in self.walk()]

    def state(self, identifier: str) -> ChartState | None:
        return next((state for state, _, _ in self.walk() if state.id == identifier), None)

    def parent_of(self, identifier: str) -> str | None:
        return next((parent for state, parent, _ in self.walk() if state.id == identifier), None)

    def data_item(self, name: str) -> ChartData | None:
        return next((item for item in self.data if item.name == name), None)

    def transitions_from(self, source: str | None) -> list[ChartTransition]:
        return [item for item in self.transitions if item.source == source]

    # -- modification (new charts) ---------------------------------------------------------------------
    def with_data(self, item: ChartData) -> "Chart":
        if any(existing.name == item.name for existing in self.data):
            return replace(self, data=tuple(item if existing.name == item.name else existing for existing in self.data))
        return replace(self, data=self.data + (item,))

    def with_state(self, state: ChartState, parent: str | None = None) -> "Chart":
        if self.state(state.id) is not None:
            old = self.state(state.id)
            new = state if state.children else replace(state, children=old.children)
            return replace(self, states=_map_states(self.states, lambda s: new if s.id == state.id else s))
        if parent is None:
            return replace(self, states=self.states + (state,))
        if self.state(parent) is None:
            raise ModelError(f"Unknown parent state {parent!r}")
        return replace(self, states=_map_states(
            self.states, lambda s: replace(s, children=s.children + (state,)) if s.id == parent else s))

    def replace_state(self, identifier: str, **changes) -> "Chart":
        if self.state(identifier) is None:
            raise ModelError(f"Unknown state {identifier!r}")
        renamed = changes.get("id", identifier)
        chart = replace(self, states=_map_states(
            self.states, lambda s: replace(s, **changes) if s.id == identifier else s))
        if renamed != identifier:
            chart = replace(chart, transitions=tuple(
                replace(t, source=renamed if t.source == identifier else t.source,
                        target=renamed if t.target == identifier else t.target) for t in chart.transitions))
        return chart

    def with_transition(self, transition: ChartTransition) -> "Chart":
        return replace(self, transitions=self.transitions + (transition,))

    def remove_transition(self, index: int) -> "Chart":
        items = list(self.transitions)
        del items[index]
        return replace(self, transitions=tuple(items))

    def remove(self, identifier: str) -> "Chart":
        if any(item.name == identifier for item in self.data):
            return replace(self, data=tuple(item for item in self.data if item.name != identifier))
        state = self.state(identifier)
        if state is None:
            raise ModelError(f"Unknown chart element {identifier!r}")
        gone = {s.id for s, _, _ in Chart(states=(state,)).walk()}
        return Chart(self.data, _filter_states(self.states, identifier),
                     tuple(t for t in self.transitions if t.target not in gone and t.source not in gone))


def _map_states(states, function):
    return tuple(function(replace(state, children=_map_states(state.children, function))) for state in states)


def _filter_states(states, identifier):
    return tuple(replace(state, children=_filter_states(state.children, identifier))
                 for state in states if state.id != identifier)


# ---------------------------------------------------------------------------
# XML


def _error(block: str, message: str) -> ModelError:
    return ModelError(f"Chart {block!r}: {message}")


def _no_text(element, block: str, tag: str) -> None:
    if (element.text or "").strip(_WHITESPACE):
        raise _error(block, f"unexpected text in <{tag}>")
    for child in element:
        if (child.tail or "").strip(_WHITESPACE):
            raise _error(block, f"unexpected text after <{child.tag}> in <{tag}>")


def _attributes(element, block: str, required: set, optional: set) -> None:
    missing = required - element.attrib.keys()
    if missing:
        raise _error(block, f"missing attribute(s) on <{element.tag}>: {', '.join(sorted(missing))}")
    unknown = element.attrib.keys() - required - optional
    if unknown:
        raise _error(block, f"unknown attribute(s) on <{element.tag}>: {', '.join(sorted(unknown))}")


def _decimal(element, name: str, block: str) -> float | None:
    text = element.get(name)
    if text is None:
        return None
    try:
        value = float(text.strip(_WHITESPACE)) if re.fullmatch(
            r"\s*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\s*", text) else math.nan
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise _error(block, f"attribute {name!r} on <{element.tag}> requires a finite decimal number")
    return value


def _number(element, name: str, block: str) -> float | None:
    text = element.get(name)
    if text is None:
        return None
    try:
        return parse_scalar(text)
    except ValueError:
        raise _error(block, f"attribute {name!r} on <{element.tag}> requires a number, got {text!r}") from None


def _points(text: str | None, block: str) -> tuple[tuple[float, float], ...]:
    if text is None or not text.strip(_WHITESPACE):
        return ()
    points = []
    for pair in text.split():
        parts = pair.split(",")
        try:
            if len(parts) != 2:
                raise ValueError
            x, y = float(parts[0]), float(parts[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError
        except ValueError:
            raise _error(block, f"transition points must be 'x,y x,y ..', got {text!r}") from None
        points.append((x, y))
    return tuple(points)


def _parse_state(element, block: str, depth: int) -> ChartState:
    if depth > _MAX_DEPTH:
        raise _error(block, f"states nested deeper than {_MAX_DEPTH} levels")
    _attributes(element, block, {"id"}, {"x", "y", "width", "height", "decomposition", "history"})
    _no_text(element, block, "state")
    history = element.get("history", "false").strip(_WHITESPACE)
    if history not in ("true", "false"):
        raise _error(block, f"state {element.get('id')!r}: history must be 'true' or 'false', got {history!r}")
    actions, children = {}, []
    for child in element:
        if child.tag in ("entry", "during", "exit"):
            if child.tag in actions:
                raise _error(block, f"state {element.get('id')!r} has more than one <{child.tag}>")
            _attributes(child, block, set(), set())
            if len(child):
                raise _error(block, f"<{child.tag}> of state {element.get('id')!r} cannot contain elements")
            actions[child.tag] = (child.text or "").strip(_WHITESPACE)
        elif child.tag == "state":
            children.append(_parse_state(child, block, depth + 1))
        else:
            raise _error(block, f"unexpected <{child.tag}> in state {element.get('id')!r}")
    return ChartState(element.get("id"), actions.get("entry", ""), actions.get("during", ""), actions.get("exit", ""),
                      tuple(children), element.get("decomposition", "exclusive").strip(_WHITESPACE),
                      history == "true", *(_decimal(element, name, block) for name in ("x", "y", "width", "height")))


def parse_chart(element, block_id: str) -> Chart:
    """Read a ``<chart>`` element (grammar only; :func:`validate_chart` checks the content)."""
    block = block_id
    if element.tag != "chart":
        raise _error(block, f"expected <chart>, found <{element.tag}>")
    _attributes(element, block, set(), set())
    _no_text(element, block, "chart")
    data, states, transitions = [], [], []
    for child in element:
        if child.tag == "data":
            _attributes(child, block, {"name", "scope"}, {"port", "initial", "value"})
            if len(child) or (child.text or "").strip(_WHITESPACE):
                raise _error(block, "<data> cannot contain text or elements")
            port = child.get("port")
            if port is not None:
                port = port.strip(_WHITESPACE)
                if not re.fullmatch(r"[0-9]{1,6}", port):
                    raise _error(block, f"data {child.get('name')!r}: port must be a positive integer, got {port!r}")
                port = int(port)
            data.append(ChartData(child.get("name"), child.get("scope").strip(_WHITESPACE), port,
                                  _number(child, "initial", block), _number(child, "value", block)))
        elif child.tag == "state":
            states.append(_parse_state(child, block, 1))
        elif child.tag == "transition":
            _attributes(child, block, {"to"}, {"from", "label", "points"})
            if len(child) or (child.text or "").strip(_WHITESPACE):
                raise _error(block, "<transition> cannot contain text or elements")
            source = child.get("from")
            transitions.append(ChartTransition(source.strip(_WHITESPACE) if source is not None else None,
                                               child.get("to").strip(_WHITESPACE),
                                               (child.get("label") or "").strip(_WHITESPACE),
                                               _points(child.get("points"), block)))
        else:
            raise _error(block, f"unexpected <{child.tag}> in <chart>")
    return Chart(tuple(data), tuple(states), tuple(transitions))


def _attr(text: str) -> str:
    return quoteattr(text, {"\n": "&#10;", "\r": "&#13;", "\t": "&#9;"})


def _text(text: str) -> str:
    return escape(text).replace("\r", "&#13;")


def _num(value: float) -> str:
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def _write_state(state: ChartState, lines: list, indent: str) -> None:
    attributes = f"id={_attr(state.id)}"
    for name in ("x", "y", "width", "height"):
        if getattr(state, name) is not None:
            attributes += f' {name}="{_num(getattr(state, name))}"'
    if state.decomposition != "exclusive":
        attributes += f" decomposition={_attr(state.decomposition)}"
    if state.history:
        attributes += ' history="true"'
    body = [(tag, getattr(state, tag)) for tag in ("entry", "during", "exit") if getattr(state, tag)]
    if not body and not state.children:
        lines.append(f"{indent}<state {attributes}/>")
        return
    lines.append(f"{indent}<state {attributes}>")
    lines.extend(f"{indent}  <{tag}>{_text(text)}</{tag}>" for tag, text in body)
    for child in state.children:
        _write_state(child, lines, indent + "  ")
    lines.append(f"{indent}</state>")


def chart_to_xml(chart: Chart, indent: str) -> list[str]:
    """Canonical ``<chart>`` element as lines (data, states in document order, transitions)."""
    if not chart.data and not chart.states and not chart.transitions:
        return [f"{indent}<chart/>"]
    lines, inner = [f"{indent}<chart>"], indent + "  "
    for item in chart.data:
        text = f"{inner}<data name={_attr(item.name)} scope={_attr(item.scope)}"
        if item.port is not None:
            text += f' port="{item.port}"'
        if item.initial is not None:
            text += f' initial="{_num(item.initial)}"'
        if item.value is not None:
            text += f' value="{_num(item.value)}"'
        lines.append(text + "/>")
    for state in chart.states:
        _write_state(state, lines, inner)
    for item in chart.transitions:
        text = f"{inner}<transition"
        if item.source is not None:
            text += f" from={_attr(item.source)}"
        text += f" to={_attr(item.target)}"
        if item.label:
            text += f" label={_attr(item.label)}"
        if item.points:
            text += ' points="' + " ".join(f"{_num(x)},{_num(y)}" for x, y in item.points) + '"'
        lines.append(text + "/>")
    lines.append(f"{indent}</chart>")
    return lines


def chart_ports(chart, params) -> tuple[int, int]:
    """(inputs, outputs): input/output data ports (highest port number) plus the ``state_output`` port."""
    state_output = "off"
    if params is not None:
        values = dict(params.items() if hasattr(params, "items") else params)
        state_output = str(values.get("state_output", "off")).strip(_WHITESPACE)
    data = getattr(chart, "data", ()) or ()
    inputs = max((item.port for item in data if getattr(item, "scope", None) == "input"
                  and isinstance(item.port, int)), default=0)
    outputs = max((item.port for item in data if getattr(item, "scope", None) == "output"
                   and isinstance(item.port, int)), default=0)
    return inputs, outputs + (1 if state_output == "on" else 0)


# ---------------------------------------------------------------------------
# Action language: tokenizer and recursive-descent parser (never eval)


class ActionError(ModelError):
    def __init__(self, message: str, position: int):
        super().__init__(message)
        self.position = position


_TOKEN = re.compile(r"(?P<ws>[ \t\r]+|\.\.\.[^\n]*\n|%[^\n]*)|(?P<nl>\n)"
                    r"|(?P<num>(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
                    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
                    r"|(?P<op>==|~=|!=|<=|>=|&&|\|\||\+=|-=|\*=|/=|[-+*/^()<>,;=!~&|])")
_COMPARE = ("==", "~=", "!=", "<", "<=", ">", ">=")


def _tokens(text: str, base: int) -> list[tuple[str, str, int]]:
    if len(text) > _MAX_TEXT:
        raise ActionError(f"text longer than {_MAX_TEXT} characters", base)
    result, position = [], 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if not match:
            raise ActionError(f"unexpected character {text[position]!r}", base + position)
        kind = match.lastgroup
        if kind != "ws":
            result.append((kind, match.group(kind), base + position))
        position = match.end()
    result.append(("eof", "", base + len(text)))
    return result


class _Parser:
    """Statements: ``name = expr`` (also += -= *= /=) and ``if/elseif/else/end``, separated by ``;``, ``,``
    or newlines. Expression precedence: || < && < | < & < comparison < + - < * / < unary < ^."""

    def __init__(self, text: str, base: int = 0):
        self.tokens, self.index, self.depth = _tokens(text, base), 0, 0

    def peek(self, offset: int = 0):
        return self.tokens[min(self.index + offset, len(self.tokens) - 1)]

    def take(self, value: str | None = None):
        token = self.peek()
        if value is not None and token[1] != value:
            raise ActionError(f"expected {value!r}, got {self.describe(token)}", token[2])
        if token[0] == "eof" and value is None:
            raise ActionError("unexpected end of text", token[2])
        self.index += 1
        return token

    @staticmethod
    def describe(token) -> str:
        return "end of text" if token[0] == "eof" else ("a new line" if token[0] == "nl" else repr(token[1]))

    def deeper(self):
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise ActionError("nested too deeply", self.peek()[2])

    # -- statements --------------------------------------------------------------------------------------
    def separators(self) -> bool:
        found = False
        while self.peek()[0] == "nl" or self.peek()[1] in (";", ","):
            self.index += 1
            found = True
        return found

    def statements(self, stop=()) -> list:
        body = []
        self.separators()
        while True:
            token = self.peek()
            if token[0] == "eof" or (token[0] == "name" and token[1] in stop):
                return body
            body.append(self.statement())
            token = self.peek()
            if not self.separators() and token[0] != "eof" and not (token[0] == "name" and token[1] in stop):
                raise ActionError(f"expected ';' or a new line, got {self.describe(token)}", token[2])

    def statement(self):
        token = self.peek()
        if token[0] == "name" and token[1] == "if":
            return self.if_statement()
        if token[0] != "name":
            raise ActionError(f"expected a statement, got {self.describe(token)}", token[2])
        if token[1] in KEYWORDS:
            raise ActionError(f"unexpected {token[1]!r}", token[2])
        self.take()
        op = self.peek()
        if op[1] not in ("=", "+=", "-=", "*=", "/="):
            raise ActionError(f"expected an assignment to {token[1]!r}, got {self.describe(op)}", op[2])
        self.take()
        return ("assign", token[1], op[1], self.expression(), token[2])

    def if_statement(self):
        self.deeper()
        branches, otherwise = [], []
        start = self.take()
        keyword = "if"
        while True:
            condition = self.expression()
            if self.peek()[1] in (",", ";"):
                self.take()
            body = self.statements(("elseif", "else", "end"))
            branches.append((condition, body))
            if self.peek()[0] == "eof":
                raise ActionError(f"'{keyword}' without 'end'", start[2])
            token = self.take()
            if token[1] == "elseif":
                keyword = "elseif"
                continue
            if token[1] == "else":
                otherwise = self.statements(("end",))
                if self.peek()[0] == "eof":
                    raise ActionError("'if' without 'end'", start[2])
                self.take()
            break
        self.depth -= 1
        return ("if", tuple(branches), tuple(otherwise))

    # -- expressions -------------------------------------------------------------------------------------
    def expression(self):
        self.deeper()
        node = self.level(0)
        self.depth -= 1
        return node

    _LEVELS = (("||",), ("&&",), ("|",), ("&",), _COMPARE, ("+", "-"), ("*", "/"))

    def level(self, index: int):
        if index == len(self._LEVELS):
            return self.unary()
        node = self.level(index + 1)
        while self.peek()[0] == "op" and self.peek()[1] in self._LEVELS[index]:
            op = self.take()[1]
            op = {"!=": "~=", "|": "||", "&": "&&"}.get(op, op)
            node = ("bin", op, node, self.level(index + 1))
        return node

    def unary(self):
        token = self.peek()
        if token[0] == "op" and token[1] in ("-", "+", "!", "~"):
            self.take()
            self.deeper()
            operand = self.unary()
            self.depth -= 1
            return operand if token[1] == "+" else (("neg", operand) if token[1] == "-" else ("not", operand))
        return self.power()

    def power(self):
        node = self.primary()
        while self.peek()[1] == "^" and self.peek()[0] == "op":
            self.take()
            token = self.peek()
            if token[0] == "op" and token[1] in ("-", "+"):
                self.take()
                operand = self.primary()
                operand = operand if token[1] == "+" else ("neg", operand)
            else:
                operand = self.primary()
            node = ("bin", "^", node, operand)
        return node

    def arguments(self, name: str, position: int) -> list:
        self.take("(")
        args = [self.expression()]
        while self.peek()[1] == ",":
            self.take()
            args.append(self.expression())
        self.take(")")
        return args

    def primary(self):
        token = self.take()
        kind, text, position = token
        if kind == "num":
            value = float(text)
            if not math.isfinite(value):
                raise ActionError(f"number {text!r} overflows", position)
            return ("num", value)
        if kind == "op" and text == "(":
            node = self.expression()
            self.take(")")
            return node
        if kind != "name":
            raise ActionError(f"unexpected {self.describe(token)}", position)
        if text in KEYWORDS:
            raise ActionError(f"unexpected {text!r}", position)
        if text in ("true", "false"):
            return ("num", 1.0 if text == "true" else 0.0)
        if text in ("pi", "e"):
            return ("num", math.pi if text == "pi" else math.e)
        if text == "t":
            return ("t",)
        if text in ("tick", "sec"):
            raise ActionError(f"{text!r} is only allowed as the second argument of a temporal operator", position)
        if text in UNARY_FUNCTIONS or text in BINARY_FUNCTIONS:
            if self.peek()[1] != "(":
                raise ActionError(f"function {text!r} needs arguments", position)
            args = self.arguments(text, position)
            needed = 1 if text in UNARY_FUNCTIONS else 2
            if len(args) != needed:
                raise ActionError(f"{text} takes {needed} argument{'s' if needed > 1 else ''}, got {len(args)}",
                                  position)
            return ("call", text, tuple(args))
        if text in TEMPORAL:
            self.take("(")
            count = self.expression()
            self.take(",")
            unit = self.take()
            if unit[1] not in ("tick", "sec"):
                raise ActionError(f"{text} needs 'tick' or 'sec' as second argument, got {self.describe(unit)}",
                                  unit[2])
            self.take(")")
            if unit[1] == "sec" and text in ("at", "every"):
                raise ActionError(f"{text}(.., sec) is not supported (use after/before with sec, or tick)", position)
            if text == "every" and count[0] == "num" and not count[1] > 0:
                raise ActionError("every(n, tick) needs n > 0", position)
            return ("temporal", text, count, unit[1], position)
        if text == "in":
            self.take("(")
            state = self.take()
            if state[0] != "name":
                raise ActionError(f"in() needs a state id, got {self.describe(state)}", state[2])
            self.take(")")
            return ("in", state[1], state[2])
        return ("name", text, position)


def parse_action(text: str, base: int = 0) -> tuple:
    """Parse action statements into a tuple of statement nodes; raises ``ActionError`` (``.position``)."""
    parser = _Parser(text, base)
    try:
        body = parser.statements()
    except RecursionError:
        raise ActionError("nested too deeply", base) from None
    return tuple(body)


def parse_condition(text: str, base: int = 0):
    parser = _Parser(text, base)
    if parser.peek()[0] == "eof":
        raise ActionError("empty condition", base)
    try:
        node = parser.expression()
    except RecursionError:
        raise ActionError("nested too deeply", base) from None
    token = parser.peek()
    if token[0] != "eof":
        raise ActionError(f"unexpected {parser.describe(token)} after the condition", token[2])
    return node


def label_parts(label: str):
    """Split ``[condition]{condition_action}/transition_action`` into three ``(text, offset)`` pairs (empty text
    for a missing part; offsets are 0-based positions in ``label``). Raises ``ModelError``-compatible
    ``ActionError`` for an event name or malformed brackets."""
    text = label or ""
    position, length = 0, len(text)

    def skip(i):
        while i < length and text[i] in _WHITESPACE:
            i += 1
        return i

    parts = [("", 0), ("", 0), ("", 0)]
    position = skip(position)
    if position < length and (text[position].isalpha() or text[position] == "_"):
        match = _IDENTIFIER.match(text, position)
        raise ActionError(f"events are not supported (found {match.group(0)!r} before the condition)", position)
    if position < length and text[position] == "[":
        depth, end = 0, position
        while end < length:
            if text[end] == "[":
                depth += 1
            elif text[end] == "]":
                depth -= 1
                if depth == 0:
                    break
            end += 1
        if end >= length:
            raise ActionError("'[' without ']'", position)
        parts[0] = (text[position + 1:end], position + 1)
        position = skip(end + 1)
    if position < length and text[position] == "{":
        end = text.find("}", position)
        if end < 0:
            raise ActionError("'{' without '}'", position)
        parts[1] = (text[position + 1:end], position + 1)
        position = skip(end + 1)
    if position < length and text[position] == "/":
        start = skip(position + 1)
        body = text[start:].rstrip(_WHITESPACE)
        if body.startswith("{"):
            if not body.endswith("}"):
                raise ActionError("'{' without '}'", start)
            parts[2] = (body[1:-1], start + 1)
        else:
            parts[2] = (body, start)
        position = length
    if position < length:
        raise ActionError(f"unexpected {text[position]!r} in label (expected [condition]{{action}}/action)", position)
    if "[" in parts[1][0] or "{" in parts[1][0]:
        raise ActionError("unexpected bracket in the condition action", parts[1][1])
    return tuple(parts)


def _where(text: str, position: int) -> str:
    line = text.count("\n", 0, position) + 1
    column = position - (text.rfind("\n", 0, position) + 1) + 1
    return f"line {line}, column {column}" if "\n" in text else f"column {column}"


# ---------------------------------------------------------------------------
# Validation


def _describe(transition: ChartTransition) -> str:
    return f"transition {transition.source or 'default'} -> {transition.target}"


class _Checker:
    """Parses and checks every action and label; collects the parsed trees for the compiler."""

    def __init__(self, chart: Chart, path: str, draft: bool):
        self.chart, self.path, self.draft = chart, path, draft
        self.data = {item.name: item for item in chart.data}
        self.states = set(chart.state_ids())

    def fail(self, where: str, message: str) -> ModelError:
        return _error(self.path, f"{where}: {message}")

    def parse(self, where: str, text: str, kind: str, base: int = 0, temporal: bool = False, full: str | None = None):
        source = text if full is None else full
        try:
            tree = parse_condition(text, base) if kind == "condition" else parse_action(text, base)
        except ActionError as error:
            raise self.fail(where, f"{_where(source, error.position)}: {error}") from None
        self.check(tree, where, source, temporal)
        return tree

    def check(self, node, where: str, source: str, temporal: bool) -> None:
        if isinstance(node, tuple) and node and isinstance(node[0], str):
            kind = node[0]
            if kind == "assign":
                name, position = node[1], node[4]
                item = self.data.get(name)
                if item is not None and item.scope in ("input", "parameter"):
                    raise self.fail(where, f"{_where(source, position)}: {item.scope} data {name!r} is read-only")
                if item is None and not self.draft:
                    raise self.fail(where, f"{_where(source, position)}: unknown data {name!r}")
                self.check(node[3], where, source, temporal)
                return
            if kind == "if":
                for condition, body in node[1]:
                    self.check(condition, where, source, temporal)
                    self.check(body, where, source, temporal)
                self.check(node[2], where, source, temporal)
                return
            if kind == "name":
                if node[1] not in self.data and not self.draft:
                    raise self.fail(where, f"{_where(source, node[2])}: unknown name {node[1]!r}")
                return
            if kind == "temporal":
                if not temporal:
                    raise self.fail(where, f"{_where(source, node[4])}: temporal operator {node[1]!r} is only "
                                           f"allowed in transition conditions and during actions")
                self.check(node[2], where, source, temporal)
                return
            if kind == "in":
                if node[1] not in self.states and not self.draft:
                    raise self.fail(where, f"{_where(source, node[2])}: unknown state {node[1]!r} in in()")
                return
            for child in node[1:]:
                self.check(child, where, source, temporal)
        elif isinstance(node, tuple):
            for child in node:
                self.check(child, where, source, temporal)

    def label(self, transition: ChartTransition):
        where = f"{_describe(transition)} label"
        try:
            parts = label_parts(transition.label)
        except ActionError as error:
            raise self.fail(where, f"{_where(transition.label, error.position)}: {error}") from None
        (condition, c_at), (caction, a_at), (taction, t_at) = parts
        temporal = transition.source is not None
        cond = (self.parse(where, condition, "condition", c_at, temporal, transition.label)
                if condition.strip(_WHITESPACE) else None)
        return (cond, self.parse(where, caction, "action", a_at, False, transition.label),
                self.parse(where, taction, "action", t_at, False, transition.label))


def validate_chart(chart: Chart, path: str, draft: bool = False) -> None:
    """Check a chart; raises ``ModelError`` naming the block and the state/transition. Draft mode accepts missing
    default transitions, unknown transition endpoints and in() states, unknown data names in actions, port gaps
    and an empty chart; everything else (syntax, scopes, uniqueness, read-only data) is checked in both modes."""
    _analyse(chart, path, draft)


def _analyse(chart: Chart, path: str, draft: bool):
    if not isinstance(chart, Chart) or not isinstance(chart.data, tuple) or not isinstance(chart.states, tuple) \
            or not isinstance(chart.transitions, tuple):
        raise _error(path, "expected a Chart with tuples of data, states and transitions")
    names: dict[str, ChartData] = {}
    ports = {"input": [], "output": []}
    for item in chart.data:
        if not isinstance(item, ChartData):
            raise _error(path, "chart data must be ChartData objects")
        if not isinstance(item.name, str) or not _IDENTIFIER.fullmatch(item.name):
            raise _error(path, f"invalid data name {item.name!r}")
        if item.name in RESERVED:
            raise _error(path, f"data name {item.name!r} is reserved (keyword, function or temporal name)")
        if item.name in names:
            raise _error(path, f"duplicate data name {item.name!r}")
        names[item.name] = item
        if item.scope not in SCOPES:
            raise _error(path, f"data {item.name!r}: scope must be one of {', '.join(SCOPES)}, got {item.scope!r}")
        for attribute in ("initial", "value"):
            number = getattr(item, attribute)
            if number is not None and (isinstance(number, bool) or not isinstance(number, (int, float))
                                       or math.isnan(number)):
                raise _error(path, f"data {item.name!r}: {attribute} must be a number")
        if item.scope in ("input", "output"):
            if type(item.port) is not int or item.port < 1:
                raise _error(path, f"{item.scope} data {item.name!r} requires a port (1, 2, ..)")
            ports[item.scope].append((item.port, item.name))
        elif item.port is not None:
            raise _error(path, f"{item.scope} data {item.name!r} cannot have a port")
        if item.scope == "input" and item.initial is not None:
            raise _error(path, f"input data {item.name!r} cannot have an initial value")
        if item.scope == "parameter":
            if item.value is None:
                raise _error(path, f"parameter data {item.name!r} requires a value")
            if item.initial is not None:
                raise _error(path, f"parameter data {item.name!r} uses value, not initial")
        elif item.value is not None:
            raise _error(path, f"{item.scope} data {item.name!r} cannot have a value (use initial)")
    for scope, items in ports.items():
        numbers = sorted(port for port, _ in items)
        if len(set(numbers)) != len(numbers):
            raise _error(path, f"duplicate {scope} port numbers {numbers}")
        if not draft and numbers != list(range(1, len(numbers) + 1)):
            raise _error(path, f"{scope} ports must be numbered 1..{len(numbers)} without gaps, got {numbers}")

    parents: dict[str, str | None] = {}
    nodes: dict[str, ChartState] = {}
    count = 0
    for state, parent, depth in chart.walk():
        count += 1
        if count > _MAX_STATES:
            raise _error(path, f"more than {_MAX_STATES} states")
        if not isinstance(state, ChartState) or not isinstance(state.children, tuple):
            raise _error(path, "chart states must be ChartState objects with a children tuple")
        if not isinstance(state.id, str) or not _IDENTIFIER.fullmatch(state.id):
            raise _error(path, f"invalid state id {state.id!r}")
        if state.id in nodes:
            raise _error(path, f"duplicate state id {state.id!r}")
        if state.id in names:
            raise _error(path, f"state id {state.id!r} equals a data name")
        if state.id in KEYWORDS:
            raise _error(path, f"state id {state.id!r} is a keyword")
        if depth >= _MAX_DEPTH:
            raise _error(path, f"states nested deeper than {_MAX_DEPTH} levels")
        if state.decomposition not in DECOMPOSITIONS:
            raise _error(path, f"state {state.id!r}: decomposition must be exclusive or parallel, "
                               f"got {state.decomposition!r}")
        if not isinstance(state.history, bool):
            raise _error(path, f"state {state.id!r}: history must be True or False")
        if state.history and state.decomposition == "parallel":
            raise _error(path, f"state {state.id!r}: history requires exclusive decomposition")
        for name in ("x", "y", "width", "height"):
            value = getattr(state, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value)):
                raise _error(path, f"state {state.id!r}: {name} must be a finite number")
        for name in ("entry", "during", "exit"):
            if not isinstance(getattr(state, name), str):
                raise _error(path, f"state {state.id!r}: {name} must be text")
        parents[state.id], nodes[state.id] = parent, state
    if not chart.states and not draft:
        raise _error(path, "the chart requires at least one state")

    checker = _Checker(chart, path, draft)
    actions = {}
    for identifier, state in nodes.items():
        actions[identifier] = tuple(
            checker.parse(f"state {identifier!r} {name} action", getattr(state, name), "action",
                          temporal=(name == "during")) for name in ("entry", "during", "exit"))

    defaults: dict[str | None, ChartTransition] = {}
    labels = []
    for transition in chart.transitions:
        if not isinstance(transition, ChartTransition):
            raise _error(path, "chart transitions must be ChartTransition objects")
        if not isinstance(transition.label, str) or not isinstance(transition.points, tuple):
            raise _error(path, f"{_describe(transition)}: label must be text and points a tuple")
        for point in transition.points:
            if not (isinstance(point, tuple) and len(point) == 2 and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in point)):
                raise _error(path, f"{_describe(transition)}: points must be (x, y) pairs of finite numbers")
        for end, identifier in (("target", transition.target), ("source", transition.source)):
            if identifier is None and end == "source":
                continue
            if not isinstance(identifier, str) or not _IDENTIFIER.fullmatch(identifier):
                raise _error(path, f"{_describe(transition)}: invalid {end} {identifier!r}")
            if identifier not in nodes and not draft:
                raise _error(path, f"{_describe(transition)}: unknown {end} state {identifier!r}")
        parsed = checker.label(transition)
        labels.append(parsed)
        if transition.source is None and transition.target in nodes:
            level = parents[transition.target]
            if level is not None and nodes[level].decomposition == "parallel":
                raise _error(path, f"{_describe(transition)}: the children of parallel state {level!r} are all "
                                   f"active and take no default transition")
            if level in defaults:
                where = "the chart level" if level is None else f"state {level!r}"
                raise _error(path, f"{_describe(transition)}: {where} already has a default transition")
            defaults[level] = transition
        elif transition.source in nodes and transition.target in nodes:
            source_path = _ancestors(transition.source, parents)
            target_path = _ancestors(transition.target, parents)
            common = _lca(source_path, target_path)
            if common is not None and nodes[common].decomposition == "parallel":
                x = source_path[source_path.index(common) + 1]
                y = target_path[target_path.index(common) + 1]
                if x != y:
                    raise _error(path, f"{_describe(transition)}: crosses the parallel children {x!r} and {y!r} "
                                       f"of state {common!r}")
    if not draft:
        levels = [(None, chart.states)] + [(i, s.children) for i, s in nodes.items()
                                           if s.decomposition == "exclusive"]
        for level, children in levels:
            if len(children) > 1 and level not in defaults:
                where = "the chart level" if level is None else f"state {level!r}"
                raise _error(path, f"{where} has {len(children)} child states and needs a default transition "
                                   f"(<transition to=\"..\"/> without from)")
    return nodes, parents, actions, labels


def _ancestors(identifier: str, parents) -> list:
    """[None (chart), outermost, .., identifier]."""
    chain = [identifier]
    while parents[chain[-1]] is not None:
        chain.append(parents[chain[-1]])
    return [None] + chain[::-1]


def _lca(source_path: list, target_path: list):
    """Deepest strict common ancestor (None = chart level)."""
    common = None
    for a, b in zip(source_path[:-1], target_path[:-1]):
        if a != b:
            break
        common = a
    return common


# ---------------------------------------------------------------------------
# Compiler: chart -> IR
#
# Expressions: ("num", v) ("slot", i) ("input", p) ("t",) ("bin", op, a, b) ("neg", a) ("not", a)
#   ("call", name, (args)) ("every", c, n) ("tol", n)    (bin ops: + - * / ^ == ~= < <= > >= && ||)
# Statements: ("set", i, expr) ("if", cond, (then), (else))


def _eq(slot: int, value: int):
    return ("bin", "==", ("slot", slot), ("num", float(value)))


def _all(conditions):
    node = None
    for condition in conditions:
        node = condition if node is None else ("bin", "&&", node, condition)
    return node if node is not None else ("num", 1.0)


@dataclass(frozen=True)
class ChartProgram:
    """Compiled chart: ``size`` slots (the block keeps 2*size), ``step`` IR statements, ``outputs`` slots per
    output port (state_output: slot 0 last), ``init`` initial slot values, ``tree`` for :func:`active_states`
    (``(id, kind, slot, children)``; kind exclusive/parallel/leaf, slot -1 without activity slot)."""

    size: int
    step: tuple
    outputs: tuple[int, ...]
    init: tuple[float, ...]
    inputs: int
    tree: tuple
    runner: object = field(default=None, compare=False, repr=False)

    def run(self, w: list, u: list, t: float) -> None:
        runner = self.runner
        if runner is None:
            runner = _py_block(self.step)
            object.__setattr__(self, "runner", runner)
        runner(w, u, t)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["runner"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


class _Compiler:
    def __init__(self, chart: Chart, path: str, nodes, parents, actions, labels):
        self.chart, self.path, self.nodes, self.parents = chart, path, nodes, parents
        self.actions = actions
        self.children = {None: [s.id for s in chart.states]}
        self.children.update({i: [c.id for c in s.children] for i, s in nodes.items()})
        self.kind = {None: "exclusive"}
        self.kind.update({i: s.decomposition for i, s in nodes.items()})
        self.history = {i: s.history for i, s in nodes.items()}
        self.history[None] = False
        self.defaults, self.outgoing = {}, {i: [] for i in nodes}
        for transition, parsed in zip(chart.transitions, labels):
            if transition.source is None:
                self.defaults[parents[transition.target]] = (transition, parsed)
            else:
                self.outgoing[transition.source].append((transition, parsed))
        slot = 0
        self.slot = {}
        for level in [None] + [s.id for s, _, _ in chart.walk()]:
            if self.kind[level] == "exclusive" and self.children[level]:
                self.slot[level] = slot
                slot += 1
        self.data_slot, self.inputs, self.params = {}, {}, {}
        init = [0.0] * slot
        for item in chart.data:
            if item.scope in ("output", "local"):
                self.data_slot[item.name] = slot
                init.append(float(item.initial) if item.initial is not None else 0.0)
                slot += 1
            elif item.scope == "input":
                self.inputs[item.name] = item.port - 1
            else:
                self.params[item.name] = float(item.value)
        self.temporal = {}
        for identifier in nodes:
            uses = _uses_temporal(actions[identifier][1]) or any(
                _uses_temporal(parsed[0]) for _, parsed in self.outgoing[identifier])
            if uses:
                self.temporal[identifier] = (slot, slot + 1)
                init += [0.0, 0.0]
                slot += 2
        self.size, self.init = slot, tuple(init)

    # -- expressions -------------------------------------------------------------------------------------
    def expr(self, node, owner):
        kind = node[0]
        if kind == "num":
            return node
        if kind == "t":
            return ("t",)
        if kind == "name":
            name = node[1]
            if name in self.data_slot:
                return ("slot", self.data_slot[name])
            if name in self.inputs:
                return ("input", self.inputs[name])
            return ("num", self.params[name])
        if kind == "bin":
            return ("bin", node[1], self.expr(node[2], owner), self.expr(node[3], owner))
        if kind in ("neg", "not"):
            return (kind, self.expr(node[1], owner))
        if kind == "call":
            return ("call", node[1], tuple(self.expr(arg, owner) for arg in node[2]))
        if kind == "in":
            return self.active(node[1])
        if kind == "temporal":
            op, count, unit = node[1], self.expr(node[2], owner), node[3]
            ticks, entered = self.temporal[owner]
            if unit == "tick":
                if op == "every":
                    return ("every", ("slot", ticks), count)
                return ("bin", {"after": ">=", "before": "<", "at": "=="}[op], ("slot", ticks), count)
            after = ("bin", ">=", ("bin", "-", ("t",), ("slot", entered)), ("tol", count))
            return after if op == "after" else ("not", after)
        raise AssertionError(kind)

    def active(self, identifier):
        conditions, current = [], identifier
        while True:
            parent = self.parents[current]
            if self.kind[parent] == "exclusive":
                conditions.append(_eq(self.slot[parent], self.children[parent].index(current) + 1))
            if parent is None:
                break
            current = parent
        return _all(reversed(conditions))

    def statements(self, body, owner) -> list:
        result = []
        for node in body:
            if node[0] == "assign":
                slot = self.data_slot[node[1]]
                value = self.expr(node[3], owner)
                if node[2] != "=":
                    value = ("bin", node[2][0], ("slot", slot), value)
                result.append(("set", slot, value))
            else:
                otherwise = self.statements(node[2], owner)
                for condition, branch in reversed(node[1]):
                    otherwise = [("if", self.expr(condition, owner), tuple(self.statements(branch, owner)),
                                  tuple(otherwise))]
                result += otherwise
        return result

    # -- structure ---------------------------------------------------------------------------------------
    def default(self, level) -> list:
        """Default transition of an exclusive level (its activity slot is 0 when this runs)."""
        slot = self.slot[level]
        if level in self.defaults:
            transition, (condition, caction, taction) = self.defaults[level]
            index = self.children[level].index(transition.target) + 1
            body = self.statements(caction, None) + self.statements(taction, None) + [("set", slot, ("num", float(index)))]
            if condition is not None:
                body = [("if", self.expr(condition, None), tuple(body), ())]
        else:  # single child: implicit default
            body = [("set", slot, ("num", 1.0))]
        return body

    def dispatch(self, level, function) -> list:
        """if slot == 1: function(child 1) elif slot == 2: .. (else nothing)."""
        slot, result = self.slot[level], []
        for index, child in reversed(list(enumerate(self.children[level], 1))):
            result = [("if", _eq(slot, index), tuple(function(child)), tuple(result))]
        return result

    def enter(self, identifier, toward=()) -> list:
        body = []
        if identifier is not None:
            if identifier in self.temporal:
                ticks, entered = self.temporal[identifier]
                body += [("set", ticks, ("num", 0.0)), ("set", entered, ("t",))]
            body += self.statements(self.actions[identifier][0], identifier)
        children = self.children[identifier]
        if not children:
            return body
        if self.kind[identifier] == "parallel":
            for child in children:
                body += self.enter(child, toward[1:] if toward and toward[0] == child else ())
            return body
        if toward:
            body.append(("set", self.slot[identifier], ("num", float(children.index(toward[0]) + 1))))
            return body + self.enter(toward[0], toward[1:])
        default = self.default(identifier)
        if self.history[identifier]:
            default = [("if", _eq(self.slot[identifier], 0), tuple(default), ())]
        return body + default + self.dispatch(identifier, self.enter)

    def exit(self, identifier) -> list:
        body = []
        children = self.children[identifier]
        if children:
            if self.kind[identifier] == "parallel":
                for child in reversed(children):
                    body += self.exit(child)
            else:
                body += self.dispatch(identifier, self.exit)
        body += self.statements(self.actions[identifier][2], identifier)
        parent = self.parents[identifier]
        if self.kind[parent] == "exclusive" and not self.history[parent]:
            body.append(("set", self.slot[parent], ("num", 0.0)))
        return body

    def visit_level(self, level) -> list:
        """Exclusive level: default when no child is active, else visit the active child."""
        slot = self.slot[level]
        return [("if", _eq(slot, 0), tuple(self.default(level) + self.dispatch(level, self.enter)),
                 tuple(self.dispatch(level, self.visit)))]

    def transition(self, transition, parsed) -> tuple:
        condition, caction, taction = parsed
        source, target = transition.source, transition.target
        source_path = _ancestors(source, self.parents)
        target_path = _ancestors(target, self.parents)
        common = _lca(source_path, target_path)
        x = source_path[source_path.index(common) + 1]
        rest = target_path[target_path.index(common) + 1:]
        body = self.statements(caction, source) + self.exit(x) + self.statements(taction, source)
        if self.kind[common] == "exclusive":
            body.append(("set", self.slot[common], ("num", float(self.children[common].index(rest[0]) + 1))))
        body += self.enter(rest[0], tuple(rest[1:]))
        test = self.expr(condition, source) if condition is not None else ("num", 1.0)
        return test, tuple(body)

    def visit(self, identifier) -> list:
        body = []
        if identifier in self.temporal:
            ticks = self.temporal[identifier][0]
            body.append(("set", ticks, ("bin", "+", ("slot", ticks), ("num", 1.0))))
        otherwise = self.statements(self.actions[identifier][1], identifier)
        children = self.children[identifier]
        if children:
            if self.kind[identifier] == "parallel":
                for position, child in enumerate(children):
                    visit = self.visit(child)
                    otherwise += visit if position == 0 else [("if", self.active(child), tuple(visit), ())]
            else:
                otherwise += self.visit_level(identifier)
        chain = otherwise
        for transition, parsed in reversed(self.outgoing[identifier]):
            test, action = self.transition(transition, parsed)
            if test == ("num", 1.0):
                chain = list(action)
            else:
                chain = [("if", test, action, tuple(chain))]
        return body + chain

    def tree(self, identifier):
        children = tuple(self.tree(child) for child in self.children[identifier])
        kind = "leaf" if not children else self.kind[identifier]
        return (identifier, kind, self.slot.get(identifier, -1), children)


def _uses_temporal(node) -> bool:
    if isinstance(node, tuple):
        if node and node[0] == "temporal":
            return True
        return any(_uses_temporal(child) for child in node)
    return False


def compile_chart(chart: Chart, path: str, state_output: bool = False) -> ChartProgram:
    """Validate (fully) and compile a chart into a :class:`ChartProgram`."""
    nodes, parents, actions, labels = _analyse(chart, path, False)
    compiler = _Compiler(chart, path, nodes, parents, actions, labels)
    step = tuple(compiler.visit_level(None))
    outputs = [compiler.data_slot[item.name] for item in sorted(
        (item for item in chart.data if item.scope == "output"), key=lambda item: item.port)]
    if state_output:
        outputs.append(0)
    return ChartProgram(compiler.size, step, tuple(outputs), compiler.init, len(compiler.inputs),
                        compiler.tree(None))


# ---------------------------------------------------------------------------
# Python executor (closures over the IR; same operations as the C emitter)


def _helpers():
    from .model_library_ext import (c_ceil, c_floor, c_fmod, c_hypot, c_max, c_min, c_mod, c_pow, c_round,
                                    c_sign, c_trunc)
    from .model_registry import FUNCTIONS, div
    unary = {name: FUNCTIONS[name] for name in ("sqrt", "exp", "log", "log10", "sin", "cos", "tan", "asin", "acos",
                                                "atan", "sinh", "cosh", "tanh")}
    unary.update({"abs": abs, "floor": c_floor, "ceil": c_ceil, "round": c_round, "fix": c_trunc, "sign": c_sign})
    binary = {"atan2": math.atan2, "mod": c_mod, "rem": c_fmod, "min": c_min, "max": c_max, "hypot": c_hypot,
              "pow": c_pow, "^": c_pow, "/": div}
    return unary, binary, c_fmod


def _py_expr(node, helpers):
    unary, binary, fmod = helpers
    kind = node[0]
    if kind == "num":
        value = node[1]
        return lambda w, u, t: value
    if kind == "slot":
        index = node[1]
        return lambda w, u, t: w[index]
    if kind == "input":
        index = node[1]
        return lambda w, u, t: u[index]
    if kind == "t":
        return lambda w, u, t: t
    if kind == "neg":
        a = _py_expr(node[1], helpers)
        return lambda w, u, t: -a(w, u, t)
    if kind == "not":
        a = _py_expr(node[1], helpers)
        return lambda w, u, t: 1.0 if a(w, u, t) == 0 else 0.0
    if kind == "tol":
        a = _py_expr(node[1], helpers)

        def tolerance(w, u, t):
            n = a(w, u, t)
            m = abs(n)
            return n - _TOLERANCE * (m if m > 1.0 else 1.0)
        return tolerance
    if kind == "every":
        c, n = _py_expr(node[1], helpers), _py_expr(node[2], helpers)

        def every(w, u, t):
            count = n(w, u, t)
            return 1.0 if count > 0 and fmod(c(w, u, t), count) == 0 else 0.0
        return every
    if kind == "call":
        args = [_py_expr(arg, helpers) for arg in node[2]]
        if len(args) == 1:
            function, a = unary[node[1]], args[0]
            return lambda w, u, t: function(a(w, u, t))
        function, a, b = binary[node[1]], args[0], args[1]
        return lambda w, u, t: function(a(w, u, t), b(w, u, t))
    op, a, b = node[1], _py_expr(node[2], helpers), _py_expr(node[3], helpers)
    if op == "+":
        return lambda w, u, t: a(w, u, t) + b(w, u, t)
    if op == "-":
        return lambda w, u, t: a(w, u, t) - b(w, u, t)
    if op == "*":
        return lambda w, u, t: a(w, u, t) * b(w, u, t)
    if op in ("/", "^"):
        function = binary[op]
        return lambda w, u, t: function(a(w, u, t), b(w, u, t))
    if op == "&&":
        return lambda w, u, t: 1.0 if a(w, u, t) != 0 and b(w, u, t) != 0 else 0.0
    if op == "||":
        return lambda w, u, t: 1.0 if a(w, u, t) != 0 or b(w, u, t) != 0 else 0.0
    if op == "==":
        return lambda w, u, t: 1.0 if a(w, u, t) == b(w, u, t) else 0.0
    if op == "~=":
        return lambda w, u, t: 1.0 if a(w, u, t) != b(w, u, t) else 0.0
    if op == "<":
        return lambda w, u, t: 1.0 if a(w, u, t) < b(w, u, t) else 0.0
    if op == "<=":
        return lambda w, u, t: 1.0 if a(w, u, t) <= b(w, u, t) else 0.0
    if op == ">":
        return lambda w, u, t: 1.0 if a(w, u, t) > b(w, u, t) else 0.0
    if op == ">=":
        return lambda w, u, t: 1.0 if a(w, u, t) >= b(w, u, t) else 0.0
    raise AssertionError(op)


def _py_block(statements, helpers=None):
    helpers = helpers or _helpers()
    compiled = []
    for node in statements:
        if node[0] == "set":
            index, value = node[1], _py_expr(node[2], helpers)

            def assign(w, u, t, index=index, value=value):
                w[index] = value(w, u, t)
            compiled.append(assign)
        else:
            condition = _py_expr(node[1], helpers)
            then, otherwise = _py_block(node[2], helpers), _py_block(node[3], helpers)

            def branch(w, u, t, condition=condition, then=then, otherwise=otherwise):
                if condition(w, u, t) != 0:
                    then(w, u, t)
                else:
                    otherwise(w, u, t)
            compiled.append(branch)
    if len(compiled) == 1:
        return compiled[0]

    def block(w, u, t):
        for statement in compiled:
            statement(w, u, t)
    return block


def chart_output(ctx) -> None:
    """Python behaviour of the StateMachine block: one step on the pending copy, outputs from it."""
    program = ctx.p["chart"]
    d, do, n = ctx.d, ctx.do, program.size
    w = d[do:do + n]
    v = ctx.v
    program.run(w, [v[offset] for offset in ctx.inp], ctx.t)
    d[do + n:do + 2 * n] = w
    for o, slot in enumerate(program.outputs):
        v[ctx.out[o]] = w[slot]


def chart_update(ctx) -> None:
    n, do, d = ctx.p["chart"].size, ctx.do, ctx.d
    d[do:do + n] = d[do + n:do + 2 * n]


# ---------------------------------------------------------------------------
# C emitter (same IR, same operations)

_C_COMPARE = {"==": "==", "~=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
_C_UNARY = {"abs": "fabs", "fix": "trunc"}


class _CEmitter:
    def __init__(self, cc, program: ChartProgram):
        from .model_library_ext import _c_binary, _Temps
        self.cc, self.program, self.n = cc, program, program.size
        self.temps, self.binary = _Temps("q"), _c_binary
        self.lines: list[str] = []

    def simple(self, text: str) -> str:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(\[[0-9]+\])?|\(?-?0x[0-9a-fA-Fp.+-]+\)?|NAN|\(?-?HUGE_VAL\)?", text):
            return text
        q = self.temps.new()
        self.temps.lines.append(f"{q} = {text};")
        return q

    def expr(self, node) -> str:
        cc, kind = self.cc, node[0]
        if kind == "num":
            return cc.lit(node[1])
        if kind == "slot":
            return cc.x(self.n + node[1])
        if kind == "input":
            return cc.u(node[1])
        if kind == "t":
            return "t"
        if kind == "neg":
            return f"(-{self.expr(node[1])})"
        if kind == "not":
            return f"({self.expr(node[1])} == 0 ? 1.0 : 0.0)"
        if kind == "tol":
            q = self.simple(self.expr(node[1]))
            return f"({q} - {cc.lit(_TOLERANCE)} * (fabs({q}) > 1.0 ? fabs({q}) : 1.0))"
        if kind == "every":
            c, q = self.expr(node[1]), self.simple(self.expr(node[2]))
            return f"(({q} > 0 && fmod({c}, {q}) == 0) ? 1.0 : 0.0)"
        if kind == "call":
            name = node[1]
            if len(node[2]) == 1:
                a = self.expr(node[2][0])
                if name == "sign":
                    q = self.simple(a)
                    return f"({q} > 0 ? 1.0 : ({q} < 0 ? -1.0 : {q}))"
                return f"{_C_UNARY.get(name, name)}({a})"
            a, b = (self.simple(self.expr(arg)) for arg in node[2])
            if name in ("atan2", "pow"):
                return f"{name}({a}, {b})"
            return self.binary(self.temps, name, a, b)
        op, a, b = node[1], self.expr(node[2]), self.expr(node[3])
        if op in ("+", "-", "*", "/"):
            return f"({a} {op} {b})"
        if op == "^":
            return f"pow({a}, {b})"
        if op in ("&&", "||"):
            return f"(({a} != 0 {op} {b} != 0) ? 1.0 : 0.0)"
        return f"({a} {_C_COMPARE[op]} {b} ? 1.0 : 0.0)"

    def condition(self, node) -> str:
        """C truth value of an expression (same result as expr(node) != 0)."""
        kind = node[0]
        if kind == "bin" and node[1] in _C_COMPARE:
            return f"{self.expr(node[2])} {_C_COMPARE[node[1]]} {self.expr(node[3])}"
        if kind == "bin" and node[1] in ("&&", "||"):
            return f"({self.condition(node[2])}) {node[1]} ({self.condition(node[3])})"
        if kind == "not":
            return f"!({self.condition(node[1])})"
        return f"{self.expr(node)} != 0"

    def flush(self, indent: str) -> None:
        self.lines += [indent + line for line in self.temps.lines]
        self.temps.lines = []

    def block(self, statements, indent: str) -> None:
        for node in statements:
            if node[0] == "set":
                value = self.expr(node[2])
                self.flush(indent)
                self.lines.append(f"{indent}{self.cc.x(self.n + node[1])} = {value};")
            else:
                self.branch(node, indent)

    def branch(self, node, indent: str, condition: str | None = None) -> None:
        if condition is None:
            condition = self.condition(node[1])
            self.flush(indent)
        self.lines.append(f"{indent}if ({condition}) {{")
        self.block(node[2], indent + "    ")
        otherwise = node[3]
        while len(otherwise) == 1 and otherwise[0][0] == "if":
            inner = otherwise[0]
            condition = self.condition(inner[1])
            if self.temps.lines:  # the condition needs temporaries: nest it in the else branch
                self.lines.append(f"{indent}}} else {{")
                self.flush(indent + "    ")
                self.branch(inner, indent + "    ", condition)
                self.lines.append(f"{indent}}}")
                return
            self.lines.append(f"{indent}}} else if ({condition}) {{")
            self.block(inner[2], indent + "    ")
            otherwise = inner[3]
        if otherwise:
            self.lines.append(f"{indent}}} else {{")
            self.block(otherwise, indent + "    ")
        self.lines.append(f"{indent}}}")


def _c_copy(cc, target: int, source: int, n: int) -> str:
    if n == 1:
        return f"{cc.x(target)} = {cc.x(source)};"
    return f"memcpy(&{cc.x(target)}, &{cc.x(source)}, {n} * sizeof(double));"


def emit_chart_c(cc):
    """C11 code of a StateMachine block: ``CCode(output=..., update=...)``."""
    from .model_registry import CCode
    program = cc.p["chart"]
    n = program.size
    emitter = _CEmitter(cc, program)
    emitter.block(program.step, "    ")
    body = emitter.lines
    declarations = emitter.temps.declarations()
    output = ["{", "    " + _c_copy(cc, n, 0, n)] + ["    " + line for line in declarations] + body
    output += [f"    {cc.y(0, o)} = {cc.x(n + slot)};" for o, slot in enumerate(program.outputs)] + ["}"]
    return CCode(output=output, update=[_c_copy(cc, 0, n, n)])


# ---------------------------------------------------------------------------
# Active states


def _decode(tree, w, prefix="") -> list[str]:
    identifier, kind, slot, children = tree
    result = []
    if kind == "exclusive":
        index = w[slot]
        chosen = [children[int(index) - 1]] if index == index and 1 <= index <= len(children) else []
    else:
        chosen = list(children)
    for child in chosen:
        name = prefix + child[0]
        result.append(name)
        result += _decode(child, w, name + ".")
    return result


def active_states(source, block_id: str, state=None) -> list[str]:
    """Active state ids (dotted paths, outer first) of Chart ``block_id``; see the module docstring."""
    from .model import ExecutionPlan, SimulationResult, Simulator, compile_model, load_model
    from .model_xml import Model
    if isinstance(source, (SimulationResult, Simulator)) and state is not None:
        source, state = state, source
    if isinstance(source, Simulator):
        source, state = source.plan if hasattr(source, "plan") else source._engine.plan, source
    if isinstance(source, (str, Model)) or hasattr(source, "read_text"):
        source = compile_model(load_model(source) if not isinstance(source, Model) else source)
    if not isinstance(source, ExecutionPlan):
        raise ModelError("active_states needs an ExecutionPlan, a Model or a model file")
    block = next((b for b in source.blocks if b.id == block_id), None)
    if block is None or block.kind != "StateMachine":
        raise ModelError(f"No StateMachine block {block_id!r} in the plan")
    program = block.params["chart"]
    n = program.size
    if state is None:
        values = list(block.dinit)
    elif isinstance(state, SimulationResult):
        values = [float(x) for x in state.states[block_id]]
    elif isinstance(state, Simulator):
        values = state._engine.dstate[block.doffset:block.doffset + block.dsize]
    else:
        values = [float(x) for x in state]
        if len(values) == source.dstate_size and len(values) != 2 * n:
            values = values[block.doffset:block.doffset + block.dsize]
    if len(values) != 2 * n:
        raise ModelError(f"Chart {block_id!r}: expected {2 * n} state values, got {len(values)}")
    return _decode(program.tree, values[n:])
