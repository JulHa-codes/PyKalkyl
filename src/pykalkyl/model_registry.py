"""Block registry: Python behaviour and C11 emitter of every block type, side by side (MODELING.md M30 §6).

``model.py`` (compiler and fixed-step engine) and ``model_c.py`` (C11 generator) contain no per-block code;
they look every block type up here. New blocks are added with :func:`register` only, without editing
``model.py`` or ``model_c.py``. Core blocks live in ``model_library_core.py``, further blocks in
``model_library_ext.py``; both are imported at the end of this module, and this module is imported at the end
of ``model_blocks.py``, so ``model_blocks.LIBRARY`` is always complete.

BlockDef
--------
``BlockDef(spec, setup=None, output=None, update=None, derivative=None, zero_crossings=None, emit_c=None,
project=None, ports=None, states=None, major_only=False, log=None, log_name=None, validators={}, stops=False,
mode=None)``

``spec``            ``model_blocks.BlockSpec`` (type, category, params, inputs, outputs, param_types, sample,
                    description). ``register`` adds it to ``model_blocks.LIBRARY``. ``inputs``/``outputs`` of
                    -1 mean "variable"; then ``ports`` is required.
``ports(p)``        ``-> (n_inputs, n_outputs)`` from the resolved params ``p`` (variable port counts). It is
                    stored in ``model_blocks.PORT_RULES`` and used by validation, the editor and the API.
``states``          ``None``, ``"continuous"`` (sample_time must be 0 or -1) or ``"discrete"`` (> 0 or -1).
``major_only``      The output is computed on major steps only and held during solver stages (never part of
                    ``plan.minor``), like Derivative and TransportDelay.
``log``             ``None``, ``"signal"`` (logged as (N,) for one element, else (N, w); VariableSink, Display) or
                    ``"matrix"`` (always (N, all input elements); SignalPlot, XYPlot). The block's inputs are logged in
                    ``SimulationResult.logged`` and through ``PYKALKYL_LOG`` under ``log_name(block)``.
``log_name``        Parameter holding the log name (VariableSink: ``"name"``); default: the block ID.
``validators``      ``{param: f(text)}`` for EXPRESSION parameters; ``f`` raises ValueError for invalid text
                    (checked by ``resolve_params``, also in draft mode).
``stops``           The block may end the run: Python ``ctx.request_stop()`` (``simulate`` stops after the major
                    step, ``Simulator.stopped``), C ``cc.stop()`` / ``cc.fail()`` (``pykalkyl_step`` returns 1 / 2;
                    such files define ``PYKALKYL_STEP_RETURNS_STATUS`` and ``int pykalkyl_step``). Using
                    ``cc.stop()``/``cc.fail()`` without ``stops=True`` does not compile.
``mode(ctx)``       Variable step only: called after every major step's outputs; stores the block's mode in the
                    Python list ``ctx.mode``. During solver stages ``ctx.holding`` is True and the block should use
                    ``ctx.mode`` instead of re-deciding (Integrator limits, Saturation region, Switch decision),
                    so the solver integrates smooth dynamics and the zero-crossing hooks place the switch. The
                    fixed-step engine and C never call it (their results are unchanged).

``setup(s: SetupContext) -> Setup`` (called at compile time, must be pure; may be called several times)

    ``s.path`` (flattened id, ``outer.inner``), ``s.kind``, ``s.params`` (resolved values, see
    ``model_blocks.resolve_params``; NUMBER -> float, NUMERIC -> float or tuple of row tuples, VECTOR ->
    tuple, MATRIX -> tuple of row tuples), ``s.widths_in`` (tuple, width of every input port, all >= 1),
    ``s.n_in``, ``s.n_out`` (port counts), ``s.h`` (fixed_step), ``s.period`` (sample period: ``m*h`` for
    discrete rates, ``h`` for continuous or constant rates), ``s.rate`` (0 continuous, m >= 1 discrete,
    ``math.inf`` constant), ``s.solver``.
    Helpers: ``s.error(msg)`` returns a ModelError ``"<kind> block '<path>': msg"`` (``raise s.error(..)``),
    ``s.require(cond, msg)``, ``s.broadcast(ports=None)`` -> common width of the given input ports (all by
    default) where width-1 inputs expand; other mismatches raise a ModelError naming the block and widths.
    ``s.numel(value)`` / ``s.flat(value)`` count / flatten a NUMBER/NUMERIC/VECTOR value.
    ``s.source_gates`` the conditional group (``plan.groups`` index, -1 none) of the block feeding each input
    (also ``ctx.source_gates`` and ``cc.source_gates``; e.g. Merge tests ``ctx.active[g]`` / ``cc.active(g)``).
    ``s.block`` the ``model_xml.Block`` (M31; StateMachine blocks read ``s.block.chart``).
    Buses (M31 §4): ``s.names_in`` per input the bus leaves ``((name, width), ...)`` of the feeding output (its
    ``Setup.names`` entry) or None for a plain signal; ``s.labels_in`` per input the default element name: the
    line name (``Connection.name`` of the line into the port, else of the nearest named line upstream through
    submodel ports/TagSend/TagReceive), else the drawn source block ID (``<id>_<output>`` when it has several outputs),
    else ``signal<i>``.

    ``Setup(widths=(1,), dinit=(), cinit=(), feedthrough=True, derived={}, output_init=None,
    zero_crossings=0, zc_directions=None, names=None, major_only=None)``:
    ``widths`` one width per output port (sinks: ``()``), ``dinit``/``cinit`` initial discrete/continuous
    states (their lengths are the state sizes), ``feedthrough`` a bool or one bool per input port (direct
    feedthrough: the output at t_k reads that input at t_k; used for sorting and algebraic-loop detection),
    ``derived`` extra entries merged into ``PlanBlock.params``, ``output_init`` flat initial output values
    (all outputs concatenated, default zeros), ``zero_crossings`` number of zero-crossing functions,
    ``zc_directions`` one of ``"rising"`` (event only for - to >= 0), ``"falling"`` or ``"either"`` per function
    (default either). ``names`` (M31) one entry per output: a tuple of ``(name, width)`` leaves (the output is a
    virtual bus, leaf widths summing to the output width; nested buses use dotted names) or None; the whole
    field None means no names. ``major_only`` overrides ``BlockDef.major_only`` when not None (TransportDelay
    is major-only on the fixed step but evaluated in stages under ode45/ode23).

Python behaviour (fixed-step engine in ``model.py``, also used by the variable-step solver)

    ``output(ctx)``           writes all outputs of the block from its inputs/states (also during solver
                              stages when the block is in ``plan.minor``; ``ctx.major`` is False there).
    ``update(ctx)``           discrete state update (phase 3, at the block's sample hits).
    ``derivative(ctx, dx)``   writes ``dx[ctx.co + j]`` for j < ``ctx.csize`` (dx starts at 0.0).
    ``project(ctx)``          after every major integration step (e.g. Integrator clamping of ``ctx.c``).
    ``zero_crossings(ctx)``   ``-> sequence`` of ``Setup.zero_crossings`` floats, evaluated with the current
                              inputs/states; a sign change between two accepted solver points is an event.
                              Hooks are evaluated after ``output`` at the same t (outputs and inputs current).
                              The fixed-step engine never calls them; ``model_varstep.py`` (Phase 2) does.

    ``ctx`` is a :class:`BlockContext` (one per flat block, created once):
    ``ctx.p`` params (resolved + derived), ``ctx.index``, ``ctx.id``, ``ctx.kind``, ``ctx.block`` (PlanBlock),
    ``ctx.v`` global signal buffer (list of float), ``ctx.d`` discrete states, ``ctx.c`` continuous states,
    ``ctx.inp[p]`` / ``ctx.win[p]`` buffer offset / width of input port p (0-based),
    ``ctx.out[o]`` / ``ctx.wout[o]`` offset / width of output o, ``ctx.width`` (= ``wout[0]``, else
    ``win[0]``, else 1), ``ctx.do``/``ctx.dsize`` and ``ctx.co``/``ctx.csize`` this block's slices of ``d``
    and ``c``, ``ctx.h``, ``ctx.period``, ``ctx.rate``; run state ``ctx.t`` (time of the current
    evaluation), ``ctx.k`` (major step index), ``ctx.major`` (True on major steps), ``ctx.active``
    (list of group flags, see conditional submodels in ``model.py``), ``ctx.store`` (M31) a Python-only dict
    emptied by every engine reset for data that is not part of the state vectors (variable-step
    TransportDelay history); C never sees it.
    Element access: ``ctx.u(p=0, j=0)`` input element j of port p with scalar expansion (a width-1 port
    returns its only element for every j), ``ctx.inputs(p=0)`` list, ``ctx.set(j, value, o=0)``,
    ``ctx.set_outputs(values, o=0)``.

C11 emitter

    ``emit_c(cc: CContext) -> CCode(output=(), update=(), derivative=(), project=(), minor=None)``,
    lists of C statements without indentation. ``minor`` is the output code used in solver stages
    (default: ``output``). Arithmetic must match the Python behaviour operation by operation (the generated
    file disables FP contraction), so the C results are bit identical.
    ``cc.p``, ``cc.index``, ``cc.id``, ``cc.kind``, ``cc.block``, ``cc.h``, ``cc.period``, ``cc.rate``,
    ``cc.win``, ``cc.wout``, ``cc.width``, ``cc.do``, ``cc.co``, ``cc.dsize``, ``cc.csize`` as in ctx;
    expressions: ``cc.u(p=0, j=0)`` -> ``"v[i]"`` (scalar expansion), ``cc.y(j=0, o=0)`` -> ``"v[i]"``,
    ``cc.x(j)`` -> ``"d[i]"``, ``cc.xc(j)`` -> ``"c[i]"``, ``cc.dx(j)`` -> ``"dx[i]"``,
    ``cc.lit(value)`` exact double literal (hex float, ``HUGE_VAL``, ``NAN``), ``cc.active(g)``,
    ``cc.t`` = ``"t"``. In scope in the generated code: ``v`` (signal buffer), ``d``, ``c`` (states),
    ``t`` (stage time), ``k`` (major step, ``long long``, not in stages), ``dx`` (derivative code only, where
    ``d`` is not available), ``model``; ``<math.h>`` and ``<string.h>`` functions. Wrap multi-statement code
    in ``{ }`` when it declares locals.

How to add a block (Phase 2: put this in ``model_library_ext.py``)
--------------------------------------------------------------------
::

    from .model_blocks import NUMBER, INHERITED, make_spec
    from .model_registry import BlockDef, CCode, Setup, register

    def _setup(s):                       # element-wise: output width = input width
        s.require(s.params["k"] == s.params["k"], "k must not be NaN")
        return Setup(widths=(s.widths_in[0],), zero_crossings=s.widths_in[0])

    def _output(ctx):                    # y = k*u*u per element
        k = ctx.p["k"]
        for j in range(ctx.width):
            u = ctx.u(0, j)
            ctx.set(j, k * u * u)

    def _emit_c(cc):
        return CCode(output=[f"{cc.y(j)} = {cc.lit(cc.p['k'])} * {cc.u(0, j)} * {cc.u(0, j)};"
                             for j in range(cc.width)])

    def _zero_crossings(ctx):            # optional; returns Setup.zero_crossings values
        return [ctx.u(0, j) for j in range(ctx.width)]

    register(BlockDef(
        spec=make_spec("ScaledSquare", "Arithmetic", 1, 1, INHERITED, "k*u^2 per element", ("k", "1", NUMBER)),
        setup=_setup, output=_output, emit_c=_emit_c, zero_crossings=_zero_crossings))

A block with states returns e.g. ``Setup(widths=(w,), dinit=(0.0,) * w, feedthrough=False)`` and reads/writes
``ctx.d[ctx.do + j]`` in ``output``/``update`` (``cc.x(j)`` in C). Python must evaluate ``a*b + c`` as
``(a*b) + c`` like C; divisions by zero use ``model_registry.div`` (IEEE results), libm functions use
``model_registry.FUNCTIONS`` (C99 results instead of Python exceptions). Python's ``x ** y`` and
``math.pow`` differ from C ``pow`` only in error handling: catch them the same way.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from .model_blocks import LIBRARY, PORT_RULES, VALIDATORS, BlockSpec, ModelError

__all__ = ["BlockContext", "BlockDef", "CCode", "CContext", "FUNCTIONS", "REGISTRY", "RunState", "Setup",
           "SetupContext", "c_literal", "div", "log_name", "lookup", "register"]


@dataclass(frozen=True)
class Setup:
    widths: tuple[int, ...] = (1,)
    dinit: tuple[float, ...] = ()
    cinit: tuple[float, ...] = ()
    feedthrough: bool | tuple[bool, ...] = True
    derived: Mapping = field(default_factory=dict)
    output_init: tuple[float, ...] | None = None
    zero_crossings: int = 0
    zc_directions: tuple[str, ...] | None = None
    names: tuple | None = None
    major_only: bool | None = None


@dataclass(frozen=True)
class CCode:
    output: Sequence[str] = ()
    update: Sequence[str] = ()
    derivative: Sequence[str] = ()
    project: Sequence[str] = ()
    minor: Sequence[str] | None = None


@dataclass(frozen=True)
class BlockDef:
    spec: BlockSpec
    setup: Callable | None = None
    output: Callable | None = None
    update: Callable | None = None
    derivative: Callable | None = None
    zero_crossings: Callable | None = None
    emit_c: Callable | None = None
    project: Callable | None = None
    ports: Callable | None = None
    states: str | None = None
    major_only: bool = False
    log: str | None = None
    log_name: str | None = None
    validators: Mapping = field(default_factory=dict)
    stops: bool = False
    mode: Callable | None = None


REGISTRY: dict[str, BlockDef] = {}


def register(defn: BlockDef, *, replace: bool = False) -> BlockDef:
    """Add a block definition to the registry and its spec to ``model_blocks.LIBRARY``."""
    if not isinstance(defn, BlockDef) or not isinstance(defn.spec, BlockSpec):
        raise TypeError("register expects a BlockDef with a BlockSpec")
    kind = defn.spec.type
    if kind in REGISTRY and not replace:
        raise ValueError(f"Block type {kind!r} is already registered")
    if (defn.spec.inputs < 0 or defn.spec.outputs < 0) and defn.ports is None and kind != "Submodel":
        raise ValueError(f"Block type {kind!r} has variable ports and needs a ports rule")
    if defn.states not in (None, "continuous", "discrete"):
        raise ValueError(f"Block type {kind!r}: states must be None, 'continuous' or 'discrete'")
    if defn.log not in (None, "signal", "matrix"):
        raise ValueError(f"Block type {kind!r}: log must be None, 'signal' or 'matrix'")
    names = {name for name, _ in defn.spec.params}
    if defn.log_name is not None and defn.log_name not in names:
        raise ValueError(f"Block type {kind!r}: log_name {defn.log_name!r} is not a parameter")
    unknown = set(defn.validators) - names
    if unknown:
        raise ValueError(f"Block type {kind!r}: validators for unknown parameters {sorted(unknown)}")
    REGISTRY[kind] = defn
    LIBRARY[kind] = defn.spec
    for key in [key for key in VALIDATORS if key[0] == kind]:
        del VALIDATORS[key]
    VALIDATORS.update({(kind, name): check for name, check in defn.validators.items()})
    if defn.ports is not None:
        PORT_RULES[kind] = defn.ports
    else:
        PORT_RULES.pop(kind, None)
    return defn


def log_name(block) -> str:
    """Name under which a logging block (``BlockDef.log``) appears in ``SimulationResult.logged``/``PYKALKYL_LOG``:
    the value of its ``log_name`` parameter (VariableSink: ``name``), else the block ID."""
    parameter = REGISTRY[block.kind].log_name
    return block.params[parameter] if parameter else block.id


def lookup(kind: str) -> BlockDef:
    try:
        return REGISTRY[kind]
    except KeyError:
        raise ModelError(f"Unknown block type {kind!r}") from None


# ---------------------------------------------------------------------------
# Compile-time context


def _numel(value) -> int:
    if isinstance(value, tuple):
        return sum(len(row) if isinstance(row, tuple) else 1 for row in value)
    return 1


def _flat(value) -> tuple[float, ...]:
    if isinstance(value, tuple):
        return tuple(item for row in value for item in (row if isinstance(row, tuple) else (row,)))
    return (float(value),)


class SetupContext:
    def __init__(self, path, kind, params, widths_in, h, period, rate, solver, n_out, source_gates=None, block=None,
                 names_in=None, labels_in=None):
        self.path, self.kind, self.params = path, kind, params
        self.block = block  # the model_xml.Block (``s.block.chart`` for StateMachine blocks, M31)
        self.widths_in = tuple(widths_in)
        # M31 buses: per input the bus leaves ((name, width), ...) of the source output or None (plain signal),
        # and the default element name of the input (line name, else source block id[_output], else signal<i>)
        self.names_in = tuple(names_in) if names_in is not None else (None,) * len(self.widths_in)
        self.labels_in = (tuple(labels_in) if labels_in is not None
                          else tuple(f"signal{i}" for i in range(1, len(self.widths_in) + 1)))
        self.source_gates = tuple(source_gates) if source_gates is not None else (-1,) * len(self.widths_in)
        self.h, self.period, self.rate, self.solver = h, period, rate, solver
        self.n_in, self.n_out = len(self.widths_in), n_out

    def error(self, message: str) -> ModelError:
        return ModelError(f"{self.kind} block {self.path!r}: {message}")

    def require(self, condition: bool, message: str) -> None:
        if not condition:
            raise self.error(message)

    def broadcast(self, ports=None) -> int:
        ports = range(self.n_in) if ports is None else ports
        widths = [self.widths_in[p] for p in ports]
        wide = sorted({w for w in widths if w != 1})
        if len(wide) > 1:
            raise self.error(f"input widths {', '.join(map(str, widths))} do not match")
        return wide[0] if wide else 1

    numel = staticmethod(_numel)
    flat = staticmethod(_flat)


# ---------------------------------------------------------------------------
# Python runtime context


class RunState:
    """Shared, mutable state of one engine run: time, major step, phase and conditional-group flags."""

    __slots__ = ("t", "k", "major", "active", "status", "hold")

    def __init__(self, groups: int = 0):
        self.t, self.k, self.major = 0.0, 0, True
        self.hold = False  # True: blocks keep the mode of the last major step during solver stages (varstep)
        self.status = 0  # 1: a block requested the end of the simulation in the current major step
        self.active = [False] * groups + [True]  # index -1 (no group) is always active


class BlockContext:
    __slots__ = ("index", "id", "kind", "block", "p", "v", "d", "c", "inp", "win", "out", "wout", "width", "do",
                 "dsize", "co", "csize", "h", "period", "rate", "run", "source_gates", "mode", "store")

    def __init__(self, index, block, inp, win, out, wout, h, run, v, d, c, source_gates=None):
        self.index, self.id, self.kind, self.block, self.p = index, block.id, block.kind, block, block.params
        self.v, self.d, self.c, self.run = v, d, c, run
        self.inp, self.win, self.out, self.wout = tuple(inp), tuple(win), tuple(out), tuple(wout)
        self.width = self.wout[0] if self.wout else (self.win[0] if self.win else 1)
        self.do, self.dsize, self.co, self.csize = block.doffset, block.dsize, block.coffset, block.csize
        self.h = h
        self.rate = block.rate
        self.period = h if block.rate <= 1 else block.rate * h
        self.source_gates = tuple(source_gates) if source_gates is not None else (-1,) * len(self.win)
        self.mode = []  # Python-only per-block mode storage written by BlockDef.mode (variable step)
        self.store = {}  # Python-only per-run scratch storage (emptied by every engine reset), e.g. delay history

    @property
    def holding(self) -> bool:
        """True in a variable-step solver stage: use ``ctx.mode`` from the last major step."""
        return self.run.hold and not self.run.major

    def request_stop(self) -> None:
        """End the simulation after the current major step (Halt)."""
        if self.run.major:
            self.run.status = max(self.run.status, 1)

    @property
    def t(self) -> float:
        return self.run.t

    @property
    def k(self) -> int:
        return self.run.k

    @property
    def major(self) -> bool:
        return self.run.major

    @property
    def active(self) -> list:
        return self.run.active

    def u(self, p: int = 0, j: int = 0) -> float:
        return self.v[self.inp[p] + (j if self.win[p] > 1 else 0)]

    def inputs(self, p: int = 0) -> list[float]:
        offset = self.inp[p]
        return self.v[offset:offset + self.win[p]]

    def set(self, j: int, value: float, o: int = 0) -> None:
        self.v[self.out[o] + j] = value

    def set_outputs(self, values, o: int = 0) -> None:
        offset = self.out[o]
        self.v[offset:offset + self.wout[o]] = list(values)


# ---------------------------------------------------------------------------
# C emission context


def c_literal(value) -> str:
    """Exact C double literal (hexadecimal, HUGE_VAL for infinities, NAN)."""
    value = float(value)
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "HUGE_VAL" if value > 0 else "(-HUGE_VAL)"
    text = value.hex()
    return f"({text})" if text.startswith("-") else text


class CContext:
    t = "t"

    def __init__(self, index, block, inp, win, out, wout, h, source_gates=None):
        self.index, self.id, self.kind, self.block, self.p = index, block.id, block.kind, block, block.params
        self.source_gates = tuple(source_gates) if source_gates is not None else (-1,) * len(inp)
        self.inp, self.win, self.out, self.wout = tuple(inp), tuple(win), tuple(out), tuple(wout)
        self.width = self.wout[0] if self.wout else (self.win[0] if self.win else 1)
        self.do, self.dsize, self.co, self.csize = block.doffset, block.dsize, block.coffset, block.csize
        self.h, self.rate = h, block.rate
        self.period = h if block.rate <= 1 else block.rate * h

    def u(self, p: int = 0, j: int = 0) -> str:
        return f"v[{self.inp[p] + (j if self.win[p] > 1 else 0)}]"

    def y(self, j: int = 0, o: int = 0) -> str:
        return f"v[{self.out[o] + j}]"

    def x(self, j: int = 0) -> str:
        return f"d[{self.do + j}]"

    def xc(self, j: int = 0) -> str:
        return f"c[{self.co + j}]"

    def dx(self, j: int = 0) -> str:
        return f"dx[{self.co + j}]"

    @staticmethod
    def active(group: int) -> str:
        return f"model->active[{group}]"

    @staticmethod
    def stop() -> str:
        """Statement making ``pykalkyl_step`` return 1 (stop requested); major-step output code only."""
        return "if (status == 0) status = 1;"

    @staticmethod
    def fail() -> str:
        """Statement making ``pykalkyl_step`` return 2 (failed assertion); major-step output code only."""
        return "status = 2;"

    lit = staticmethod(c_literal)


# ---------------------------------------------------------------------------
# IEEE/C99 arithmetic helpers shared by Python behaviours


def div(a: float, b: float) -> float:
    try:
        return a / b
    except ZeroDivisionError:
        return math.nan if a != a or a == 0 else math.copysign(math.inf, a) * math.copysign(1.0, b)


def _libm(function: Callable[[float], float]) -> Callable[[float], float]:
    """Wrap a math function so that domain and range errors give the C99 results."""
    def call(x: float) -> float:
        try:
            return function(x)
        except OverflowError:
            return math.copysign(math.inf, x) if function is math.sinh else math.inf
        except ValueError:
            return -math.inf if x == 0 and function in (math.log, math.log10) else math.nan
    return call


FUNCTIONS: dict[str, Callable[[float], float]] = {name: _libm(getattr(math, name)) for name in (
    "exp", "log", "log10", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh")}
FUNCTIONS["square"] = lambda u: u * u
FUNCTIONS["reciprocal"] = lambda u: div(1.0, u)


from . import model_library_core  # noqa: E402,F401
from . import model_library_ext  # noqa: E402,F401
from . import model_library_chart  # noqa: E402,F401
from . import model_fmu  # noqa: E402,F401
