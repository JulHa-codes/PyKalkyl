"""Compile and execute block models (XML version 1 and 2) with vector signals and conditional submodels.

Version 1 plans keep the M10 layout: ``blocks`` are ``model_xml.Block`` objects, ``delays`` the
SampleDelay indices, ``order`` the sorted non-root blocks and ``sources`` the source block index of
every input port. ``Simulator.step`` runs one tick exactly as in M10.

All per-block code (setup, Python behaviour, C emitter) lives in the block registry (``model_registry``,
core blocks in ``model_library_core``); this module only compiles plans and runs them generically.

Version 2 plan layout (``ExecutionPlan`` with ``version == 2``), designed for direct C emission
---------------------------------------------------------------------------------------------
``blocks``       Flat tuple of ``PlanBlock`` (submodels flattened; inner Input blocks, Output blocks of unconditional
                 submodels, TagSend and TagReceive removed). IDs of inner blocks are dotted paths ``outer.inner``.
``sources[i]``   Source block index of each input port of block i (port 1 first);
``source_outputs[i]`` the 0-based output index of that source, so input p of block i reads signal
                 ``(sources[i][p], source_outputs[i][p])``.
``signal_offsets[i]`` / ``signal_widths[i]``  Per output o of block i: offset into the global signal
                 buffer ``values`` (length ``value_size``) and width w >= 1. Outputs of one block are
                 contiguous; a block without outputs (``signal_offsets[i] == ()``) still reserves one unused
                 slot, so a scalar plan keeps the output of block i at ``values[i]`` (M29 layout).
                 ``Output`` blocks own one output (a copy of their input).
``inputs`` / ``outputs``  Top-level Input / Output block indices in port order.
``order``        All block indices in evaluation order (sorted along direct-feedthrough input ports and the
                 control edges of conditional submodels).
``minor``        Subsequence of ``order`` recomputed in solver minor stages: continuous-rate
                 blocks that feed continuous states (``major_only`` blocks excluded, their outputs are
                 major-step only and held).
``updates``      Subsequence of ``order``: blocks with discrete states (``dsize > 0``).
``derivatives``  Subsequence of ``order``: blocks with continuous states (``csize > 0``).
``logs``         VariableSink and SignalPlot indices; ``delays`` all blocks with any state.
``groups``       Conditional submodels (``Group``), see below. ``aliases`` maps signals of removed blocks
                 (submodel outputs, inner Input blocks, TagReceive) to ``(path, output, block, output_index)``.
``solver``, ``step`` (h), ``start_time``, ``stop_time``, ``steps`` (N), ``name``.
``dstate_size`` / ``cstate_size`` / ``zc_size`` total lengths of the state and zero-crossing vectors.
``bus_names``    Per block, per output: the virtual bus leaves ``((name, width), ...)`` from ``Setup.names`` or None
                 (M31 §4); :func:`signal_names` lists them as ``{(block, output): [(name, width)]}``. Bus element
                 names come from ``SetupContext.labels_in`` (line names, ``Connection.name``, resolved upstream
                 through submodel ports and TagSend/TagReceive, else the drawn source ``id``/``id_output``).
Blocks whose setup derives ``output_file`` (FileSink, with ``variable``) are logging blocks whose log is also
returned as ``SimulationResult.files`` (``{filename: (variable, (1 + w) x N matrix [t; u])}``) and written by
``simulate(..., write_files=True)`` / :func:`write_output_files`; two blocks writing one file are a ModelError.

``PlanBlock`` fields: ``id``, ``kind``, ``params`` (dict of resolved values: float, int, str,
tuple of floats, tuple of row tuples, plus derived entries from the block setup), ``sample_time`` (0.0
continuous, ``m*h`` discrete, ``inf`` constant), ``rate`` (0 = every major and minor evaluation,
m >= 1 = major steps with ``k % m == 0``; constants have rate 1), ``feedthrough`` (any input port),
``doffset``, ``dsize``, ``dinit``, ``coffset``, ``csize``, ``cinit`` (offsets into the global vectors),
``widths_in``, ``widths_out``, ``voffsets``, ``feedthrough_ports``, ``output_init``, ``gate`` (innermost
conditional group or -1), ``zcsize``, ``major_only``.

Signal widths are propagated at compile time from the sources (``Constant`` vector values, ``Input``
``width``) through ``setup``. Feedback loops are resolved by assuming the width of one stateful block
in the loop (the length of its vector ``initial``, else 1) and checking the assumption afterwards.

Major step k (``t = start_time + k*h``, computed as one multiply and one add):
  1. for i in order: if rate == 0 or k % rate == 0 (and its group is active): compute the outputs of i
     (else they hold; outputs persist across steps and start at ``output_init``, every block hits at k = 0).
  2. log (Output blocks, VariableSink, SignalPlot read the outputs).
  3. for i in updates: if rate == 0 or k % rate == 0 (and active): update the discrete states of i.
  4. integrate continuous states from t to t + h, x0 = copy of cstate, h2 = h*0.5, h6 = h/6.0:
     ode1: k1 = f(); x = x0 + h*k1
     ode2: k1 = f(); x = x0 + h*k1; minor(t + h); k2 = f(); x = x0 + h2*(k1 + k2)
     ode4: k1 = f(); x = x0 + h2*k1; minor(t + h2); k2 = f(); x = x0 + h2*k2; minor(t + h2);
           k3 = f(); x = x0 + h*k3; minor(t + h); k4 = f();
           x = x0 + h6*(((k1 + 2.0*k2) + 2.0*k3) + k4)
     then ``project`` (Integrator clamping to [lower, upper]). ``minor(t)`` recomputes the ``minor``
     blocks at stage time t with the stage state; f() evaluates every active ``derivatives`` block
     (inactive ones contribute 0).
Arithmetic follows the expressions below operation by operation (no FMA contraction); a
division by zero and math domain errors yield the IEEE/C99 results (inf, nan).
Variable-step solvers (``ode45``, ``ode23``): ``simulate`` delegates to ``model_varstep`` (accepted major times
instead of the grid, sample hits on the rate grid t_j = start_time + j*T, zero-crossing location); it uses the
block code through the ``_Engine`` variable-step helpers (``outputs_at``, ``updates_at``, ``slope``,
``minor_outputs``, ``continuous_outputs``, ``project_states``, ``zero_crossings``). ``Simulator.step`` rejects them.

Conditional submodels: a Submodel containing an ``EnableInput`` and/or ``TriggerInput`` becomes group g
(``plan.groups[g]``). Its inner Output blocks stay real blocks, the port blocks are real blocks fed by the extra
submodel inputs (enable first, then trigger). All blocks inside (any depth, except the group's own ports) are
members; a block runs only while its innermost group is active (``RunState.active[g]``; inner groups are
cleared whenever an outer one is inactive). The deciding port (TriggerInput if present, else EnableInput) runs
first in every major step (port blocks always have rate 0 or 1): enabled = any element of the enable input
> 0; fired = an edge on any trigger element (rising: prev < 0 and u >= 0, or prev == 0 and u > 0; falling
mirrored; never at the first evaluation); active = enabled and fired (each where present). On becoming
active with ``states_when_enabling = reset`` the member states are re-initialized; on becoming inactive the
inner Output blocks with ``when_disabled = reset`` (also those of nested groups) are set to their ``initial``.
Disabled members are not evaluated, their discrete and continuous states freeze (derivative 0). A triggered
submodel runs its members once per detected edge (major steps only) and cannot contain continuous states.

Block behaviour (u = input values, x = this block's states, p = params; vector blocks apply the scalar
rule per element, width-1 inputs expand):
  Constant p.value (scalar or vector) | Ground 0.0 | Step p.after if t >= p.time else p.before | Clock t
  Ramp p.initial + p.slope*(t - p.start) if t >= p.start else p.initial
  Sine p.amplitude*sin(p.frequency*t + p.phase) + p.bias
  Pulse 0.0 if t < p.delay else (p.amplitude if fmod(t - p.delay, p.period) < p.on_time else 0.0)
  Input external input (sampled at its hits) | Output, SampleHold u1
  Gain u1*gain per element (scalar or vector gain); multiplication=Matrix: y[i] = 0.0, y[i] = y[i] + K[i][j]*u[j]
  Bias u1 + bias | Abs fabs(u1) | Sign 1.0, -1.0, else u1 (0, -0, nan)
  Sum y = 0.0 then y = y + u or y - u per sign | Product y = 1.0 then y = y*u or y/u per op
      (one input with sign "+" / op "*": the same over the elements of u, output width 1)
  ElementaryFunction exp, log, log10, sqrt, square u*u, reciprocal 1.0/u | TrigFunction libm function
  Extremum y = u1; for later u: if u < y (min) / u > y (max): y = u (one input: over its elements)
  Saturation upper if u > upper, lower if u < lower, else u
  DeadZone u - end if u > end, u - start if u < start, else 0.0
  RateLimiter x = [previous outputs (w), started]; rise = rising*T, fall = falling*T (T = sample
      period, h for continuous/constant rate): y = u if started == 0, else d = u - prev,
      prev + rise if d > rise, prev + fall if d < fall, else u. Update: x = [y, 1.0].
  Relay x = [on]; on' = 1.0 if u >= on_point, 0.0 if u <= off_point, else on;
      y = on_value if on' != 0 else off_value. Update: x = [on'].
  Compare / LogicGate (input != 0 is true) / Switch (u1 if criteria(u2) else u3)
      yield 1.0 or 0.0; XOR = odd number of true inputs, NOT = u1 == 0.
  Integrator cstate x (init clamped initial); y = x; dx = 0 if (x >= upper and u > 0) or
      (x <= lower and u < 0) else u. With reset/initial_source=external: x = [prev reset (wr), started]
      in dstate; on major steps before y: event if external and started == 0, or per reset kind (level:
      r != 0; rising/falling/either: started != 0 and edge(prev, r)); a width-1 reset resets all elements;
      the state becomes initial (internal) or the clamped x0 input (external); then prev = r, started = 1.
  Derivative x = [previous u (w), started]; y = (u - prev)/h if started != 0 else 0.0; major only.
  TransferFunction, DiscreteTransferFunction, DiscreteFilter use the derived p.A (n row tuples), p.B (n), p.C (n),
      p.D (float), per element with n states each:
      y = 0.0; y += C[j]*x[j] for j = 0..n-1; then y += D*u only if D != 0 (feedthrough iff D != 0)
      xn[i] = 0.0; xn[i] += A[i][j]*x[j] for all j; xn[i] += B[i]*u   (no terms skipped)
      continuous: dx = xn; discrete update: x = xn (all rows from the old x).
      Transfer functions are realized in controllable canonical form (as tf2ss): with
      den normalized to a = [1, a1..an] and num left-padded to b = [b0..bn] (both divided by the
      leading denominator coefficient): A row 0 = [-a1 .. -an], A[i][i-1] = 1 for i >= 1,
      B = [1, 0, ..], C[j] = b[j+1] - a[j+1]*b0, D = b0. DiscreteTransferFunction uses descending
      powers of z; DiscreteFilter right-pads num/den (ascending z^-1) to equal length first.
  StateSpace, DiscreteStateSpace (MIMO): p.A (n x n), p.B (n x m), p.C (r x n), p.D (r x m) as row tuples,
      input width m, output width r: y[i] = 0.0; y[i] += C[i][j]*x[j]; y[i] += D[i][k]*u[k] for D[i][k] != 0;
      xn[i] = 0.0; xn[i] += A[i][j]*x[j]; xn[i] = xn[i] + B[i][k]*u[k] for all k (SISO: as above).
  TransportDelay x = buffer [u(k-1), u(k-2), ..] of length p.length per element; s(0) = u, s(i) = x[i-1];
      y = s(p.steps) if p.fraction == 0 else (1.0 - p.fraction)*s(p.steps) + p.fraction*s(p.steps+1);
      major only; feedthrough iff steps == 0. Update: shift right, x[0] = u.
  SampleDelay, Memory y = x; update x = u.
  DiscreteIntegrator x = [x (w), reset slots as Integrator]; p.factor = gain*T (gain*T*0.5 for Trapezoidal):
      ForwardEuler y = x, x = x + factor*u | BackwardEuler y = x + factor*u, x = y |
      Trapezoidal y = x + factor*u, x = y + factor*u; resets as Integrator (no clamping) before y.
  VectorJoin concatenation | VectorSplit consecutive slices | Selector y[j] = u[indices[j] - 1].
"""

import math
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np

from .model_blocks import LIBRARY, port_counts, resolve_params
from .model_registry import REGISTRY, BlockContext, RunState, Setup, SetupContext, log_name
from .model_registry import div as _div  # noqa: F401  (kept for compatibility)
from .model_registry import FUNCTIONS as _FUNCTIONS  # noqa: F401
from .model_xml import (Block, Config, Connection, Model, ModelError, load_model, model_to_xml, parse_model,
                        port_numbers, save_model, validate_model)

__all__ = [
    "Block", "Config", "Connection", "ExecutionPlan", "Group", "Model", "ModelError", "PlanBlock",
    "SimulationResult", "Simulator", "compile_model", "load_model", "model_to_xml", "parse_model", "save_model",
    "signal_names", "signal_widths", "simulate", "validate_model", "write_output_files",
]

VARIABLE_STEP_SOLVERS = ("ode45", "ode23")


@dataclass(frozen=True)
class PlanBlock:
    id: str
    kind: str
    params: dict
    sample_time: float
    rate: int
    feedthrough: bool
    doffset: int = 0
    dsize: int = 0
    dinit: tuple[float, ...] = ()
    coffset: int = 0
    csize: int = 0
    cinit: tuple[float, ...] = ()
    widths_in: tuple[int, ...] = ()
    widths_out: tuple[int, ...] = ()
    voffsets: tuple[int, ...] = ()
    feedthrough_ports: tuple[bool, ...] = ()
    output_init: tuple[float, ...] = ()
    gate: int = -1
    zcsize: int = 0
    zcoffset: int = 0
    major_only: bool = False
    zc_directions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Group:
    """A conditional submodel of a compiled plan (see the module docstring)."""

    index: int
    path: str
    parent: int
    enable_port: int
    trigger_port: int
    final: int
    reset_states: bool
    members: tuple[int, ...]
    descendants: tuple[int, ...]
    outports: tuple[int, ...]
    dreset: tuple[tuple[int, tuple[float, ...]], ...]
    creset: tuple[tuple[int, tuple[float, ...]], ...]
    oreset: tuple[tuple[int, tuple[float, ...]], ...]
    slots: tuple[int, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    blocks: tuple
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    delays: tuple[int, ...]
    order: tuple[int, ...]
    sources: tuple[tuple[int, ...], ...]
    version: int = 1
    name: str | None = None
    solver: str = "discrete"
    step: float = 1.0
    start_time: float = 0.0
    stop_time: float = 10.0
    steps: int = 10
    minor: tuple[int, ...] = ()
    updates: tuple[int, ...] = ()
    derivatives: tuple[int, ...] = ()
    logs: tuple[int, ...] = ()
    dstate_size: int = 0
    cstate_size: int = 0
    source_outputs: tuple[tuple[int, ...], ...] = ()
    signal_offsets: tuple[tuple[int, ...], ...] = ()
    signal_widths: tuple[tuple[int, ...], ...] = ()
    value_size: int = 0
    groups: tuple[Group, ...] = ()
    aliases: tuple[tuple[str, int, int, int], ...] = ()
    zc_size: int = 0
    config: Config | None = field(default=None, compare=False)
    bus_names: tuple = ()  # per block, per output: bus leaves ((name, width), ...) or None (M31 §4)


def compile_model(model: Model) -> ExecutionPlan:
    """Resolve ports and sort the blocks evaluated within a single tick."""
    validate_model(model)
    if model.version != 1:
        return _compile_v2(model)
    blocks = model.blocks
    indices = {block.id: index for index, block in enumerate(blocks)}
    ports = [{} for _ in blocks]
    for connection in model.connections:
        ports[indices[connection.target]][connection.input] = indices[connection.source]
    sources = tuple(
        tuple(block_ports[port] for port in range(1, len(block_ports) + 1))
        for block_ports in ports
    )

    inputs = tuple(index for index, block in enumerate(blocks) if block.kind == "Input")
    outputs = tuple(index for index, block in enumerate(blocks) if block.kind == "Output")
    delays = tuple(index for index, block in enumerate(blocks) if block.kind == "SampleDelay")
    roots = set(inputs + delays)
    graph = {
        index: tuple(source for source in block_sources if source not in roots)
        for index, block_sources in enumerate(sources)
        if index not in roots
    }
    try:
        order = tuple(TopologicalSorter(graph).static_order())
    except CycleError as error:
        loop = " -> ".join(blocks[index].id for index in error.args[1])
        raise ModelError(f"Algebraic loop: {loop}. Feedback requires a SampleDelay.") from None
    return ExecutionPlan(blocks, inputs, outputs, delays, order, sources)


# ---------------------------------------------------------------------------
# Version 2 compilation


@dataclass
class _Node:
    path: str
    block: Block
    params: dict
    virtual: bool
    gate: int
    links: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)  # input port -> (line name or None, drawn source label)


@dataclass
class _Flat:
    nodes: list            # (path, block, params, gate) of real blocks
    sources: list
    source_outputs: list
    inputs: list
    outputs: list
    groups: list           # dicts: path, parent, enable, trigger, outports (flat indices)
    aliases: list          # (path, output, block, output_index)
    labels: list = field(default_factory=list)  # per real block: default bus element name of every input


def _flatten(model: Model) -> _Flat:
    """Inline submodels, resolve TagSend/TagReceive and submodel ports into direct (block, output) sources."""
    nodes: list[_Node] = []
    groups: list[dict] = []
    aliases: list[tuple[str, int, tuple[int, int]]] = []
    froms: list[tuple[int, str, dict]] = []
    global_gotos: dict[str, int] = {}

    def add(system: Model, prefix: str, top: bool, gate: int):
        local, gotos = {}, {}
        kinds = {block.kind for block in system.blocks}
        conditional = not top and bool(kinds & {"EnableInput", "TriggerInput"})
        inner = gate
        if conditional:
            inner = len(groups)
            groups.append({"path": prefix[:-1], "parent": gate, "enable": -1, "trigger": -1, "outports": []})
        for block in system.blocks:
            path = prefix + block.id
            if block.kind == "Submodel":
                ports_in, ports_out = add(block.system, path + ".", False, inner)
                local[block.id] = (ports_in, ports_out)
                aliases.extend((path, number, ref) for number, ref in enumerate(ports_out, 1))
                continue
            kind = block.kind
            virtual = kind in ("TagSend", "TagReceive") or (not top and (kind == "Input" or (kind == "Output" and not conditional)))
            index = len(nodes)
            local[block.id] = index
            params = resolve_params(kind, block.params, path)
            nodes.append(_Node(path, block, params, virtual, gate if kind in ("EnableInput", "TriggerInput") else inner))
            if kind == "TagSend":
                tag = params["tag"]
                if tag in gotos:
                    raise ModelError(f"TagSend blocks {nodes[gotos[tag]].path!r} and {path!r} use the same tag {tag!r}")
                gotos[tag] = index
                if params["visibility"] == "global":
                    if tag in global_gotos:
                        raise ModelError(f"Global TagSend blocks {nodes[global_gotos[tag]].path!r} and {path!r} "
                                         f"use the same tag {tag!r}")
                    global_gotos[tag] = index
            elif kind == "TagReceive":
                froms.append((index, params["tag"], gotos))
                aliases.append((path, 1, (index, 0)))
            elif kind == "Input" and not top:
                aliases.append((path, 1, (index, 0)))
            elif kind == "EnableInput" and conditional:
                groups[inner]["enable"] = index
            elif kind == "TriggerInput" and conditional:
                groups[inner]["trigger"] = index
            elif kind == "Output" and conditional:
                groups[inner]["outports"].append(index)
        drawn = {block.id: block for block in system.blocks}
        outputs_of: dict[str, int] = {}
        for connection in system.connections:
            source, target, port = local[connection.source], local[connection.target], connection.input
            ref = source[1][connection.output - 1] if isinstance(source, tuple) else (source, connection.output - 1)
            if isinstance(target, tuple):
                target, port = target[0][port - 1], 1
            nodes[target].links[port] = ref
            if connection.source not in outputs_of:
                origin = drawn[connection.source]
                try:
                    outputs_of[connection.source] = port_counts(origin.kind, origin.params, system=origin.system,
                                                                chart=origin.chart)[1]
                except (ModelError, ValueError, TypeError, AttributeError):
                    outputs_of[connection.source] = 1
            label = connection.source if outputs_of[connection.source] <= 1 else \
                f"{connection.source}_{connection.output}"
            nodes[target].lines[port] = (getattr(connection, "name", None) or None, label)
        owner = f"submodel {prefix[:-1]!r}" if prefix else "model"
        ports_in = [local[block.id] for block in port_numbers(system.blocks, "Input", owner)]
        for kind in ("EnableInput", "TriggerInput"):
            ports_in += [local[block.id] for block in system.blocks if block.kind == kind]
        ports_out = [(local[block.id], 0) for block in port_numbers(system.blocks, "Output", owner)]
        return ports_in, ports_out

    top_inputs, top_outputs = add(model, "", True, -1)
    for index, tag, gotos in froms:
        goto = gotos.get(tag, global_gotos.get(tag))
        if goto is None:
            raise ModelError(f"TagReceive block {nodes[index].path!r} has no matching TagSend with tag {tag!r} "
                             "(local in the same system or global)")
        nodes[index].links[1] = (goto, 0)

    def resolve(ref: tuple[int, int]) -> tuple[int, int]:
        node, output = ref
        seen = []
        while nodes[node].virtual:
            if node in seen:
                loop = " -> ".join(nodes[item].path for item in seen + [node])
                raise ModelError(f"Algebraic loop through submodel ports: {loop}")
            seen.append(node)
            if 1 not in nodes[node].links:
                raise ModelError(f"{nodes[node].block.kind} block {nodes[node].path!r} has no source")
            node, output = nodes[node].links[1]
        return node, output

    def label(index: int, port: int) -> str:
        """Default bus element name of an input: the nearest line name upstream, else the drawn source."""
        name, drawn_label = nodes[index].lines.get(port, (None, None))
        node, seen = nodes[index].links.get(port, (None, 0))[0], set()
        while name is None and node is not None and nodes[node].virtual and node not in seen:
            seen.add(node)
            name = nodes[node].lines.get(1, (None, None))[0]
            node = nodes[node].links.get(1, (None, 0))[0]
        return name or drawn_label or f"signal{port}"

    real = [index for index, node in enumerate(nodes) if not node.virtual]
    renumber = {old: new for new, old in enumerate(real)}
    sources, source_outputs = [], []
    for index in real:
        links = nodes[index].links
        resolved = [resolve(links[port]) for port in range(1, len(links) + 1)]
        sources.append(tuple(renumber[node] for node, _ in resolved))
        source_outputs.append(tuple(output for _, output in resolved))
    flat_groups = [{**group, "enable": renumber.get(group["enable"], -1), "trigger": renumber.get(group["trigger"], -1),
                    "outports": [renumber[i] for i in group["outports"]]} for group in groups]
    resolved_aliases = []
    for path, number, ref in aliases:
        node, output = resolve(ref)
        resolved_aliases.append((path, number, renumber[node], output))
    labels = [tuple(label(i, port) for port in range(1, len(nodes[i].links) + 1)) for i in real]
    return _Flat([(nodes[i].path, nodes[i].block, nodes[i].params, nodes[i].gate) for i in real], sources,
                 source_outputs, [renumber[i] for i in top_inputs], [renumber[i] for i, _ in top_outputs],
                 flat_groups, resolved_aliases, labels)


def _resolve_rates(flat, sources, h: float) -> list[float]:
    """Return per block 0 (continuous), an integer divider m, or inf (constant)."""
    ranks: list[float | None] = []
    for path, block, _, _ in flat:
        sample = block.sample_time
        states = REGISTRY[block.kind].states
        if sample is None or sample == -1:
            ranks.append({"constant": math.inf, "continuous": 0, "discrete": 1, "inherited": None}[
                LIBRARY[block.kind].sample])
        elif sample == 0:
            if states == "discrete":
                raise ModelError(f"{block.kind} block {path!r} requires a discrete sample_time (> 0) or -1")
            ranks.append(0)
        else:
            if states == "continuous":
                raise ModelError(f"{block.kind} block {path!r} requires a continuous sample_time (0 or -1)")
            ranks.append(round(sample / h))
    inherited = [index for index, rank in enumerate(ranks) if rank is None]
    changed = True
    while changed:
        changed = False
        for index in inherited:
            known = [ranks[source] for source in sources[index] if ranks[source] is not None]
            if known and (ranks[index] is None or min(known) < ranks[index]):
                ranks[index], changed = min(known), True
    ranks = [1 if rank is None else rank for rank in ranks]
    for index, (_, block, _, _) in enumerate(flat):
        if block.kind in ("EnableInput", "TriggerInput") and ranks[index] != 0:
            ranks[index] = 1  # the condition is evaluated on every major step
    return ranks


class _WidthRetry(Exception):
    pass


def _setup_widths(flat: _Flat, ranks, config: Config) -> list[Setup]:
    """Run every block setup in data-flow order, propagating widths (see the module docstring).

    A feedback loop without known widths is opened at one stateful block by assuming its input widths (the
    length of a vector ``initial``, else 1); if the propagated widths differ, propagation restarts with the
    widths found, so a loop settles on the width of the signals entering it.
    """
    hints: dict[int, tuple[int, ...]] = {}
    for _ in range(len(flat.nodes) + 2):
        try:
            return _propagate(flat, ranks, config, hints)
        except _WidthRetry as retry:
            index, actual = retry.args
            if hints.get(index) == actual:
                break
            hints[index] = actual
    raise ModelError("Cannot determine consistent signal widths in a feedback loop")


def _propagate(flat: _Flat, ranks, config: Config, hints: dict) -> list[Setup]:
    h, n = config.fixed_step, len(flat.nodes)
    setups: list[Setup | None] = [None] * n
    widths: list[tuple[int, ...] | None] = [None] * n

    def widths_in(index):
        return [widths[s][o] if widths[s] is not None and o < len(widths[s]) else None
                for s, o in zip(flat.sources[index], flat.source_outputs[index])]

    def names_in(index):
        result = []
        for s, o in zip(flat.sources[index], flat.source_outputs[index]):
            names = setups[s].names if setups[s] is not None else None
            result.append(names[o] if names is not None and o < len(names) else None)
        return result

    def run(index, win) -> Setup:
        path, block, params, _ = flat.nodes[index]
        rank = ranks[index]
        period = h if rank == 0 or rank == math.inf else rank * h
        definition = REGISTRY[block.kind]
        n_out = port_counts(block.kind, params, system=block.system, chart=block.chart)[1]
        if definition.setup is None:
            return Setup(widths=())
        gates = [flat.nodes[source][3] for source in flat.sources[index]]
        labels = flat.labels[index] if index < len(flat.labels) else None
        result = definition.setup(SetupContext(path, block.kind, params, win, h, period, rank, config.solver, n_out,
                                               gates, block=block, names_in=names_in(index), labels_in=labels))
        if not isinstance(result, Setup) or any(type(w) is not int or w < 1 for w in result.widths):
            raise ModelError(f"{block.kind} block {path!r}: setup must return a Setup with positive integer widths")
        if result.names is not None:
            _check_names(block.kind, path, result)
        return result

    def store(index, setup):
        setups[index], widths[index] = setup, tuple(setup.widths)

    pending, guessed = list(range(n)), {}
    while pending:
        remaining = []
        for index in pending:
            win = widths_in(index)
            if None in win:
                remaining.append(index)
            else:
                store(index, run(index, win))
        if len(remaining) == len(pending):
            stateful = [i for i in remaining if REGISTRY[flat.nodes[i][1].kind].states is not None]
            first_error = None
            for index in stateful + [i for i in remaining if i not in stateful]:
                initial = flat.nodes[index][2].get("initial", 0.0)
                count = SetupContext.numel(initial) if isinstance(initial, (float, int, tuple)) else 1
                known = widths_in(index)
                candidates = [list(hints[index])] if index in hints and len(hints[index]) == len(known) else []
                candidates += [[w if w is not None else guess for w in known] for guess in dict.fromkeys((count, 1))]
                for win in candidates:
                    try:
                        store(index, run(index, win))
                    except ModelError as error:
                        first_error = first_error or error
                        continue
                    guessed[index] = tuple(win)
                    remaining.remove(index)
                    break
                if index in guessed:
                    break
            else:
                loop = ", ".join(repr(flat.nodes[i][0]) for i in remaining)
                raise ModelError(f"Cannot determine the signal widths of the feedback loop through {loop}"
                                 + (f": {first_error}" if first_error else ""))
        pending = remaining
    for index, assumed in guessed.items():
        actual = tuple(widths_in(index))
        if actual != assumed:
            path, block = flat.nodes[index][:2]
            try:
                again = run(index, actual)
            except ModelError:
                raise _WidthRetry(index, actual) from None
            if tuple(again.widths) != widths[index]:
                raise _WidthRetry(index, actual)
            setups[index] = again
    return setups


def _check_names(kind: str, path: str, setup: Setup) -> None:
    """``Setup.names``: one entry per output, None or (name, width) leaves whose widths sum to the output width."""
    names = setup.names
    if not isinstance(names, tuple) or len(names) != len(setup.widths):
        raise ModelError(f"{kind} block {path!r}: setup names must give one entry per output")
    for leaves, width in zip(names, setup.widths):
        if leaves is None:
            continue
        if (not isinstance(leaves, tuple) or not leaves
                or any(not isinstance(leaf, tuple) or len(leaf) != 2 or not isinstance(leaf[0], str)
                       or type(leaf[1]) is not int or leaf[1] < 1 for leaf in leaves)
                or sum(leaf[1] for leaf in leaves) != width):
            raise ModelError(f"{kind} block {path!r}: bus names must be (name, width) leaves summing to width {width}")


def _compile_v2(model: Model) -> ExecutionPlan:
    config = model.config
    h = config.fixed_step
    flat = _flatten(model)
    sources, source_outputs = flat.sources, flat.source_outputs
    ranks = _resolve_rates(flat.nodes, sources, h)

    finals = {}
    for g, group in enumerate(flat.groups):
        final = group["trigger"] if group["trigger"] >= 0 else group["enable"]
        for port in (group["enable"], group["trigger"]):
            if port >= 0:
                flat.nodes[port] = (*flat.nodes[port][:2], {**flat.nodes[port][2], "_final": port == final,
                                                            "_group": g}, flat.nodes[port][3])
        finals[g] = final
    setups = _setup_widths(flat, ranks, config)

    blocks, doffset, coffset, voffset, zoffset = [], 0, 0, 0, 0
    for index, ((path, block, params, gate), rank, setup) in enumerate(zip(flat.nodes, ranks, setups)):
        definition = REGISTRY[block.kind]
        win = tuple(setups[s].widths[o] for s, o in zip(sources[index], source_outputs[index]))
        n_in = len(win)
        feedthrough = setup.feedthrough
        ports = (bool(feedthrough),) * n_in if isinstance(feedthrough, bool) else tuple(map(bool, feedthrough))
        if len(ports) != n_in:
            raise ModelError(f"{block.kind} block {path!r}: setup gives feedthrough for {len(ports)} of {n_in} inputs")
        widths = tuple(setup.widths)
        offsets, position = [], voffset
        for width in widths:
            offsets.append(position)
            position += width
        total = sum(widths)
        init = tuple(float(value) for value in setup.output_init) if setup.output_init is not None else (0.0,) * total
        if len(init) != total:
            raise ModelError(f"{block.kind} block {path!r}: output_init has {len(init)} values, expected {total}")
        dinit, cinit = tuple(map(float, setup.dinit)), tuple(map(float, setup.cinit))
        directions = tuple(setup.zc_directions) if setup.zc_directions is not None else ("either",) * setup.zero_crossings
        if len(directions) != setup.zero_crossings or not set(directions) <= {"rising", "falling", "either"}:
            raise ModelError(f"{block.kind} block {path!r}: zc_directions needs {setup.zero_crossings} entries of "
                             "rising, falling or either")
        blocks.append(PlanBlock(
            path, block.kind, {**params, **setup.derived},
            0.0 if rank == 0 else (math.inf if rank == math.inf else rank * h),
            0 if rank == 0 else (1 if rank == math.inf else int(rank)),
            any(ports),
            doffset, len(dinit), dinit, coffset, len(cinit), cinit, win, widths, tuple(offsets), ports, init, gate,
            setup.zero_crossings, zoffset, definition.major_only if setup.major_only is None else bool(setup.major_only),
            directions,
        ))
        doffset, coffset, zoffset = doffset + len(dinit), coffset + len(cinit), zoffset + setup.zero_crossings
        voffset += max(total, 1)

    continuous = [block.id for block in blocks if block.csize]
    if config.solver == "discrete" and continuous:
        raise ModelError(f"Solver 'discrete' cannot integrate the continuous states of {', '.join(continuous)}; "
                         "choose ode1, ode2 or ode4")

    groups = _build_groups(flat, blocks, finals)

    graph = {}
    for index, block in enumerate(blocks):
        deps = tuple(source for source, through in zip(sources[index], block.feedthrough_ports) if through)
        if block.gate >= 0:
            deps += (groups[block.gate].final,)
        if block.kind == "TriggerInput" and block.params["_info"].enable_port >= 0:
            deps += (block.params["_info"].enable_port,)
        graph[index] = deps
    try:
        order = tuple(TopologicalSorter(graph).static_order())
    except CycleError as error:
        loop = " -> ".join(blocks[index].id for index in reversed(error.args[1]))
        raise ModelError(f"Algebraic loop: {loop}. Break it with a block without direct feedthrough "
                         "(SampleDelay, Memory, Integrator).") from None

    needed, stack = set(), [source for index, block in enumerate(blocks) if block.csize for source in sources[index]]
    while stack:
        index = stack.pop()
        block = blocks[index]
        if index in needed or block.rate != 0 or block.major_only:
            continue
        needed.add(index)
        stack.extend(source for source, through in zip(sources[index], block.feedthrough_ports) if through)

    logs = tuple(index for index, block in enumerate(blocks) if REGISTRY[block.kind].log)
    names = {}
    for index in logs:
        block = blocks[index]
        name = log_name(block)
        if name in names:
            raise ModelError(f"Blocks {names[name]!r} and {block.id!r} both log as {name!r}")
        names[name] = block.id
    files = {}
    for block in blocks:
        target = block.params.get("output_file")
        if target is not None:
            if target in files:
                raise ModelError(f"Blocks {files[target]!r} and {block.id!r} both write the file {target!r}")
            files[target] = block.id

    return ExecutionPlan(
        tuple(blocks), tuple(flat.inputs), tuple(flat.outputs),
        tuple(index for index, block in enumerate(blocks) if block.dsize or block.csize),
        order, tuple(sources), 2, model.name, config.solver, h, config.start_time, config.stop_time,
        _steps(config.start_time, config.stop_time, h),
        tuple(index for index in order if index in needed),
        tuple(index for index in order if blocks[index].dsize),
        tuple(index for index in order if blocks[index].csize),
        logs, doffset, coffset, tuple(source_outputs), tuple(block.voffsets for block in blocks),
        tuple(block.widths_out for block in blocks), voffset, groups,
        tuple(flat.aliases), zoffset, config,
        tuple(setup.names if setup.names is not None else (None,) * len(setup.widths) for setup in setups),
    )


def _build_groups(flat: _Flat, blocks: list[PlanBlock], finals: dict[int, int]) -> tuple[Group, ...]:
    """Collect members, reset data and descendant flags of every conditional submodel."""
    count = len(flat.groups)
    if not count:
        return ()

    def ancestors(g):
        chain = []
        while g >= 0:
            chain.append(g)
            g = flat.groups[g]["parent"]
        return chain

    def prev_slot(port):
        block = blocks[port]
        return block.doffset if block.kind == "EnableInput" else block.doffset + block.widths_in[0] + 1

    chains = [ancestors(block.gate) for block in blocks]
    result = []
    for g, group in enumerate(flat.groups):
        members = tuple(i for i, chain in enumerate(chains) if g in chain)
        descendants = tuple(other for other in range(count) if other != g and g in ancestors(other))
        enable, trigger = group["enable"], group["trigger"]
        for index in members:
            if group["trigger"] >= 0 and blocks[index].csize:
                raise ModelError(f"Triggered submodel {group['path']!r} cannot contain continuous states "
                                 f"(block {blocks[index].id!r})")
        reset_states = enable >= 0 and blocks[enable].params["states_when_enabling"] == "reset"
        outports = [index for other in (g,) + descendants for index in flat.groups[other]["outports"]]
        oreset = tuple((blocks[i].voffsets[0], blocks[i].params["initial_values"]) for i in outports
                       if blocks[i].params["when_disabled"] == "reset")
        result.append(Group(
            g, group["path"], group["parent"], enable, trigger, finals[g], reset_states, members, descendants,
            tuple(group["outports"]),
            tuple((blocks[i].doffset, blocks[i].dinit) for i in members if blocks[i].dsize) if reset_states else (),
            tuple((blocks[i].coffset, blocks[i].cinit) for i in members if blocks[i].csize) if reset_states else (),
            oreset, tuple(prev_slot(finals[other]) for other in descendants)))
    for group in result:
        for port in (group.enable_port, group.trigger_port):
            if port >= 0:
                blocks[port].params["_info"] = group
    return tuple(result)


def _steps(start: float, stop: float, h: float) -> int:
    steps = round((stop - start) / h)
    if stop <= start or steps < 1:
        raise ModelError("stop_time must lie at least one fixed_step after start_time")
    return steps


def signal_widths(plan: ExecutionPlan) -> list[dict]:
    """Width of every block output as ``{"block", "output", "width"}`` (output 1-based).

    ``block`` is the block ID for top-level blocks and the dotted path inside submodels; outputs of
    submodels, inner Input blocks and TagReceive blocks are listed under their own path as well.
    """
    if plan.version == 1:
        return [{"block": block.id, "output": 1, "width": 1} for block in plan.blocks if block.kind != "Output"]
    result = []
    for index, block in enumerate(plan.blocks):
        if block.kind == "Output":
            continue
        result += [{"block": block.id, "output": number, "width": width}
                   for number, width in enumerate(plan.signal_widths[index], 1)]
    result += [{"block": path, "output": number, "width": plan.signal_widths[index][output]}
               for path, number, index, output in plan.aliases]
    return result


def signal_names(plan: ExecutionPlan) -> dict[tuple[str, int], list[tuple[str, int]]]:
    """Element names of every virtual bus: ``{(block, output): [(name, width), ...]}`` (output 1-based).

    Only outputs that carry a bus (``Setup.names``: Bundle, Unbundle with ``output_as_bus``, and blocks
    passing a bus through such as Output) are listed; nested buses use dotted names (``outer.inner``). As in
    :func:`signal_widths` blocks inside submodels use dotted paths and submodel outputs, inner Input blocks and From
    blocks are listed under their own path as well.
    """
    if plan.version == 1 or not plan.bus_names:
        return {}
    result = {}
    for index, block in enumerate(plan.blocks):
        if block.kind == "Output":
            continue
        for number, leaves in enumerate(plan.bus_names[index], 1):
            if leaves is not None:
                result[(block.id, number)] = list(leaves)
    for path, number, index, output in plan.aliases:
        leaves = plan.bus_names[index][output]
        if leaves is not None:
            result[(path, number)] = list(leaves)
    return result


# ---------------------------------------------------------------------------
# Version 2 execution


def _input_ports(plan: ExecutionPlan) -> list[int]:
    if plan.version == 1:
        return [1] * len(plan.inputs)
    return [plan.signal_widths[index][0] for index in plan.inputs]


def _output_ports(plan: ExecutionPlan) -> list[int]:
    if plan.version == 1:
        return [1] * len(plan.outputs)
    return [plan.signal_widths[index][0] for index in plan.outputs]


class _Engine:
    """Fixed-step executor of a version 2 plan; the state lists are mutated in place."""

    def __init__(self, plan: ExecutionPlan):
        self.plan = plan
        self.run = RunState(len(plan.groups))
        self.values = [0.0] * plan.value_size
        self.dstate, self.cstate = [0.0] * plan.dstate_size, [0.0] * plan.cstate_size
        self.contexts = []
        for index, block in enumerate(plan.blocks):
            pairs = list(zip(plan.sources[index], plan.source_outputs[index]))
            self.contexts.append(BlockContext(
                index, block, [plan.signal_offsets[s][o] for s, o in pairs], [plan.signal_widths[s][o] for s, o in pairs],
                plan.signal_offsets[index], plan.signal_widths[index], plan.step, self.run,
                self.values, self.dstate, self.cstate, [plan.blocks[s].gate for s, _ in pairs]))
        definitions = [REGISTRY[block.kind] for block in plan.blocks]

        def table(indices, attribute, with_rate=True):
            entries = []
            for i in indices:
                function = getattr(definitions[i], attribute)
                if function is not None:
                    gate = plan.blocks[i].gate
                    entries.append((plan.blocks[i].rate, function, self.contexts[i], gate) if with_rate
                                   else (function, self.contexts[i], gate))
            return entries

        self._major = table((i for i in plan.order if plan.blocks[i].kind != "Input"), "output")
        self._minor = table(plan.minor, "output", False)
        self._updates = table(plan.updates, "update")
        self._derivatives = table(plan.derivatives, "derivative", False)
        self._projects = table(range(len(plan.blocks)), "project", False)
        self._crossings = [(self.contexts[i], definitions[i].zero_crossings, block.zcsize, block.gate)
                           for i, block in enumerate(plan.blocks) if block.zcsize and definitions[i].zero_crossings]
        self.zc_directions = [direction for ctx, _, _, _ in self._crossings for direction in ctx.block.zc_directions]
        self._modes = table(range(len(plan.blocks)), "mode", False)
        self._continuous = table((i for i in plan.order if plan.blocks[i].rate == 0 and not plan.blocks[i].major_only
                                  and plan.blocks[i].kind != "Input"), "output", False)
        widths, position, self._inputs = _input_ports(plan), 0, []
        for index, width in zip(plan.inputs, widths):
            self._inputs.append((position, plan.signal_offsets[index][0], width, plan.blocks[index].rate))
            position += width
        self._initial = [0.0] * plan.value_size
        for block in plan.blocks:
            if block.voffsets:
                self._initial[block.voffsets[0]:block.voffsets[0] + len(block.output_init)] = block.output_init
        self.reset()

    def reset(self) -> None:
        self.tick = 0
        self.values[:] = self._initial
        self.dstate[:] = [value for block in self.plan.blocks for value in block.dinit]
        self.cstate[:] = [value for block in self.plan.blocks for value in block.cinit]
        run = self.run
        run.active[:] = [False] * len(self.plan.groups) + [True]
        for ctx in self.contexts:
            ctx.mode = []
            ctx.store = {}
        run.t, run.k, run.major, run.status = self.time, 0, True, 0

    @property
    def time(self) -> float:
        return self.plan.start_time + self.tick * self.plan.step

    def outputs(self, inputs: Sequence[float]) -> None:
        """Phase 1: compute the block outputs of the current major step (inputs flat, port order)."""
        k, t, values, run = self.tick, self.time, self.values, self.run
        run.k, run.t, run.major, run.status = k, t, True, 0
        active = run.active
        for position, offset, width, rate in self._inputs:
            if rate <= 1 or k % rate == 0:
                values[offset:offset + width] = inputs[position:position + width]
        for rate, output, ctx, gate in self._major:
            if (rate <= 1 or k % rate == 0) and active[gate]:
                output(ctx)

    def zero_crossings(self) -> list[float]:
        """Values of all zero-crossing functions (``plan.zc_size``, block order) at the current point."""
        result = []
        for ctx, function, size, gate in self._crossings:
            values = list(function(ctx))
            if len(values) != size:
                raise ModelError(f"{ctx.kind} block {ctx.id!r}: zero_crossings returned {len(values)} values, "
                                 f"expected {size}")
            result += values
        return result

    # -- Variable-step helpers (used only by ``model_varstep``; the fixed-step path never calls them) ------
    # ``hits[i]`` tells whether block i has a sample hit at the current major time (rate grid of
    # ``model_varstep``); everything else is the same block code as in ``outputs``/``advance``.

    def outputs_at(self, inputs: Sequence[float], t: float, k: int, hits: Sequence[bool]) -> None:
        """Phase 1 at an arbitrary major time t (major step number k)."""
        values, run = self.values, self.run
        run.k, run.t, run.major, run.status = k, t, True, 0
        active = run.active
        for (position, offset, width, _), index in zip(self._inputs, self.plan.inputs):
            if hits[index]:
                values[offset:offset + width] = inputs[position:position + width]
        for _, output, ctx, gate in self._major:
            if hits[ctx.index] and active[gate]:
                output(ctx)

    def updates_at(self, hits: Sequence[bool]) -> None:
        """Phase 3: discrete updates of the blocks with a hit (and an active group)."""
        active = self.run.active
        for _, update, ctx, gate in self._updates:
            if hits[ctx.index] and active[gate]:
                update(ctx)

    def slope(self) -> list[float]:
        """Continuous derivatives at the current outputs and ``cstate`` (inactive groups contribute 0)."""
        dx = [0.0] * len(self.cstate)
        active = self.run.active
        for derivative, ctx, gate in self._derivatives:
            if active[gate]:
                derivative(ctx, dx)
        return dx

    def minor_outputs(self, t: float) -> None:
        """Solver stage at time t: recompute the ``plan.minor`` blocks (``ctx.major`` False)."""
        run = self.run
        run.t, run.major = t, False
        active = run.active
        for output, ctx, gate in self._minor:
            if active[gate]:
                output(ctx)

    def continuous_outputs(self, t: float) -> None:
        """Recompute every continuous-rate block (not major-only) at time t with ``ctx.major`` False; used for
        zero-crossing location and refined output points. Discrete and major-only outputs hold."""
        run = self.run
        run.t, run.major = t, False
        active = run.active
        for output, ctx, gate in self._continuous:
            if active[gate]:
                output(ctx)

    def update_modes(self) -> None:
        """Let blocks record their mode from the current major-step outputs (``BlockDef.mode``); with
        ``run.hold`` they keep it during solver stages. Called by ``model_varstep`` only."""
        active = self.run.active
        for mode, ctx, gate in self._modes:
            if active[gate]:
                mode(ctx)

    def project_states(self) -> None:
        """Projection after an accepted integration step (Integrator clamping)."""
        active = self.run.active
        for project, ctx, gate in self._projects:
            if active[gate]:
                project(ctx)

    def advance(self) -> None:
        """Phases 3 and 4: update discrete states, integrate continuous states, next tick."""
        k, t, h, run = self.tick, self.time, self.plan.step, self.run
        active = run.active
        for rate, update, ctx, gate in self._updates:
            if (rate <= 1 or k % rate == 0) and active[gate]:
                update(ctx)
        if self.cstate:
            x, x0, h2 = self.cstate, list(self.cstate), h * 0.5
            n = len(x)
            run.major = False

            def slope() -> list[float]:
                dx = [0.0] * n
                for derivative, ctx, gate in self._derivatives:
                    if active[gate]:
                        derivative(ctx, dx)
                return dx

            def stage(time: float) -> None:
                run.t = time
                for output, ctx, gate in self._minor:
                    if active[gate]:
                        output(ctx)

            k1 = slope()
            solver = self.plan.solver
            if solver == "ode1":
                x[:] = [x0[i] + h * k1[i] for i in range(n)]
            elif solver == "ode2":
                x[:] = [x0[i] + h * k1[i] for i in range(n)]
                stage(t + h)
                k2 = slope()
                x[:] = [x0[i] + h2 * (k1[i] + k2[i]) for i in range(n)]
            else:
                x[:] = [x0[i] + h2 * k1[i] for i in range(n)]
                stage(t + h2)
                k2 = slope()
                x[:] = [x0[i] + h2 * k2[i] for i in range(n)]
                stage(t + h2)
                k3 = slope()
                x[:] = [x0[i] + h * k3[i] for i in range(n)]
                stage(t + h)
                k4 = slope()
                h6 = h / 6.0
                x[:] = [x0[i] + h6 * (((k1[i] + 2.0 * k2[i]) + 2.0 * k3[i]) + k4[i]) for i in range(n)]
            for project, ctx, gate in self._projects:
                if active[gate]:
                    project(ctx)
            run.major = True
        self.tick += 1


def _real(raw, label: str) -> float:
    try:
        if isinstance(raw, bool) or not isinstance(raw, Real):
            raise ValueError
        number = float(raw)
        if not isfinite(number):
            raise ValueError
    except (OverflowError, ValueError):
        raise ModelError(f"Input {label!r} must be a finite real number") from None
    return number


def _check_inputs(plan: ExecutionPlan, inputs) -> list[float]:
    """Validate inputs (one entry per Input: a number, or a sequence of its width) and flatten them.

    A flat sequence of all elements is accepted as well when it cannot be confused with one entry per port.
    """
    try:
        count = len(inputs)
    except TypeError:
        raise ModelError("Inputs must be a sequence of real numbers") from None
    if isinstance(inputs, (str, bytes, bytearray, Mapping, Set)):
        raise ModelError("Inputs must be a sequence of real numbers")
    widths = _input_ports(plan)
    total = sum(widths)
    numbers = []
    if count == len(widths):
        for index, width, raw in zip(plan.inputs, widths, inputs):
            label = plan.blocks[index].id
            if width == 1:
                numbers.append(_real(raw, label))
                continue
            if isinstance(raw, np.ndarray):
                raw = raw.reshape(-1).tolist()
            if isinstance(raw, (str, bytes, Mapping, Set)) or not isinstance(raw, Sequence) or len(raw) != width:
                raise ModelError(f"Input {label!r} must be a sequence of {width} finite real numbers")
            numbers += [_real(value, label) for value in raw]
        return numbers
    if count == total:
        position = 0
        for index, width in zip(plan.inputs, widths):
            numbers += [_real(value, plan.blocks[index].id) for value in list(inputs)[position:position + width]]
            position += width
        return numbers
    raise ModelError(f"The model has {len(plan.inputs)} inputs but {count} were supplied")


class Simulator:
    """Run independent, resettable simulation state for one execution plan."""

    def __init__(self, plan: ExecutionPlan):
        self.plan = plan
        self._engine = _Engine(plan) if plan.version != 1 else None
        if self._engine is not None:
            self._widths = _output_ports(plan)
        self.reset()

    def reset(self) -> None:
        self._stopped = False
        if self._engine is not None:
            self._engine.reset()
            return
        self._state = tuple(float(self.plan.blocks[index].value) for index in self.plan.delays)
        self._tick = 0

    @property
    def tick(self) -> int:
        """Number of steps taken since the last reset."""
        return self._engine.tick if self._engine is not None else self._tick

    @property
    def time(self) -> float:
        """Time of the next step (start_time + tick*fixed_step)."""
        return self._engine.time if self._engine is not None else float(self._tick)

    @property
    def stopped(self) -> bool:
        """True once a block (Halt) requested the end of the simulation since the last reset.

        ``step`` still completes that major step (like C ``pykalkyl_step``, which returns 1) and may be called
        again; ``simulate`` ends the run after that step instead."""
        return self._stopped

    def step(self, inputs: Sequence) -> tuple:
        """Advance one tick and return outputs in block declaration order.

        For version 2 plans the outputs are the top-level Output blocks at t_k in port order: a float for a
        width-1 Output and a tuple of floats for a vector Output (scalar models return floats only).
        Inputs give one entry per Input (a number, or a sequence of its width).
        """
        plan = self.plan
        if self._engine is not None and plan.solver in VARIABLE_STEP_SOLVERS:
            raise ModelError(f"Simulator.step requires a fixed-step solver; solver {plan.solver!r} is variable-step "
                             "and only supported by simulate()")
        numbers = _check_inputs(plan, inputs)
        if self._engine is not None:
            engine = self._engine
            engine.outputs(numbers)
            self._stopped = self._stopped or engine.run.status > 0
            values = engine.values
            result = []
            for index, width in zip(plan.outputs, self._widths):
                offset = plan.signal_offsets[index][0]
                result.append(values[offset] if width == 1 else tuple(values[offset:offset + width]))
            engine.advance()
            return tuple(result)

        values = [0.0] * len(plan.blocks)
        for index, number in zip(plan.inputs, numbers):
            values[index] = number
        for index, state in zip(plan.delays, self._state):
            values[index] = state

        for index in plan.order:
            block = plan.blocks[index]
            sources = plan.sources[index]
            match block.kind:
                case "Constant":
                    values[index] = float(block.value)
                case "Gain":
                    values[index] = values[sources[0]] * float(block.value)
                case "Sum":
                    total = 0.0
                    for source in sources:
                        total += values[source]
                    values[index] = total
                case "Output":
                    values[index] = values[sources[0]]

        self._state = tuple(values[plan.sources[index][0]] for index in plan.delays)
        self._tick += 1
        return tuple(values[index] for index in plan.outputs)


@dataclass
class SimulationResult:
    """``outputs``/``logged`` hold arrays of shape (N+1,) for width-1 signals and (N+1, w) for vectors
    (SignalPlot logs are always 2-D: steps x all input elements)."""

    time: np.ndarray
    outputs: dict[str, np.ndarray]
    logged: dict[str, np.ndarray]
    states: dict[str, np.ndarray]
    files: dict[str, tuple[str, np.ndarray]] = field(default_factory=dict)
    """``{filename: (variable, matrix)}`` of the file-writing blocks (FileSink): matrix (1 + w) x N with the time in
    row 0, written by ``simulate(..., write_files=True)`` or :func:`write_output_files`."""


def _input_rows(plan: ExecutionPlan, inputs, times: list[float]) -> Callable[[int], list[float]]:
    count = sum(_input_ports(plan))
    if inputs is None:
        zeros = [0.0] * count
        return lambda k: zeros
    if callable(inputs):
        def row(k: int) -> list[float]:
            value = inputs(times[k])
            if isinstance(value, np.ndarray):
                value = np.atleast_1d(value).reshape(-1).tolist() if value.ndim <= 1 or count == value.size \
                    else list(value)
            elif isinstance(value, Real):
                value = [value]
            try:
                return _check_inputs(plan, value)
            except ModelError as error:
                raise ModelError(f"Input function at t={times[k]!r}: {error}") from None
        return row
    try:
        array = np.asarray(inputs, dtype=float)
    except (TypeError, ValueError):
        raise ModelError("inputs must be None, an array of shape (steps + 1, inputs) or a callable") from None
    if array.ndim == 1 and count == 1:
        array = array[:, None]
    if array.shape != (len(times), count):
        raise ModelError(f"inputs must have shape ({len(times)}, {count}), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ModelError("inputs must be finite")
    rows = array.tolist()
    return lambda k: rows[k]


def _columns(data: np.ndarray, names: list[str], widths: list[int]) -> dict[str, np.ndarray]:
    result, column = {}, 0
    for name, width in zip(names, widths):
        result[name] = data[:, column].copy() if width == 1 else data[:, column:column + width].copy()
        column += width
    return result


def simulate(model_or_plan: Model | ExecutionPlan | str | Path, *, stop_time: float | None = None,
             inputs=None, write_files: bool = False) -> SimulationResult:
    """Run a model over its time grid; returns N + 1 rows including the initial one.

    ``inputs`` is None (zeros), an array of shape (N + 1, total input elements) or a callable
    f(t) -> one entry per Input (number or sequence) or a flat sequence of all input elements.
    Variable-step solvers (``ode45``, ``ode23``) are run by ``model_varstep.simulate_variable``: the time
    vector holds the accepted major steps (plus refined points) and ``inputs`` must be None or a callable.
    ``SimulationResult.files`` always holds the data of file-writing blocks (FileSink); with ``write_files=True``
    the files are written at the end (``.mat`` through ``matfiles.save_mat`` or ``.csv``), relative paths
    against the current directory.
    """
    result = _simulate(model_or_plan, stop_time, inputs)
    if write_files:
        write_output_files(result)
    return result


def _simulate(model_or_plan, stop_time, inputs) -> SimulationResult:
    if isinstance(model_or_plan, (str, Path)):
        model_or_plan = load_model(model_or_plan)
    plan = model_or_plan if isinstance(model_or_plan, ExecutionPlan) else compile_model(model_or_plan)
    if plan.version != 1 and plan.solver in VARIABLE_STEP_SOLVERS:
        from .model_varstep import simulate_variable
        return _with_files(plan, simulate_variable(plan, stop_time=stop_time, inputs=inputs))
    stop = plan.stop_time if stop_time is None else stop_time
    if isinstance(stop, bool) or not isinstance(stop, Real) or not isfinite(stop):
        raise ModelError("stop_time must be a finite number")
    steps = _steps(plan.start_time, float(stop), plan.step)
    times = [plan.start_time + k * plan.step for k in range(steps + 1)]
    row = _input_rows(plan, inputs, times)
    names = [plan.blocks[index].id for index in plan.outputs]
    rows = []

    if plan.version == 1:
        simulator = Simulator(plan)
        state = simulator._state
        for k in range(steps + 1):
            state = simulator._state
            rows.append(simulator.step(row(k)))
        outputs = np.array(rows, dtype=float).reshape(steps + 1, len(names))
        return SimulationResult(
            np.array(times), {name: outputs[:, i].copy() for i, name in enumerate(names)}, {},
            {plan.blocks[index].id: np.array([value]) for index, value in zip(plan.delays, state)},
        )

    engine = _Engine(plan)
    widths = _output_ports(plan)
    slices = [(plan.signal_offsets[index][0], width) for index, width in zip(plan.outputs, widths)]
    logs = _log_ports(plan, engine)
    logged = {index: [] for index, _, _ in logs}
    for k in range(steps + 1):
        engine.outputs(row(k))
        values = engine.values
        rows.append([value for offset, width in slices for value in values[offset:offset + width]])
        for index, _, ports in logs:
            logged[index].append([value for offset, width in ports for value in values[offset:offset + width]])
        if engine.run.status:
            times = times[:k + 1]
            break
        if k < steps:
            engine.advance()
    outputs = np.array(rows, dtype=float).reshape(len(times), sum(widths))
    return _with_files(plan, SimulationResult(np.array(times), _columns(outputs, names, widths),
                                              _log_results(logs, logged, len(times)),
                                              _final_states(plan, engine.dstate, engine.cstate)))


def _with_files(plan: ExecutionPlan, result: SimulationResult) -> SimulationResult:
    """Fill ``result.files`` from the logs of blocks whose setup derives ``output_file`` (and ``variable``)."""
    for index in plan.logs:
        block = plan.blocks[index]
        target = block.params.get("output_file")
        if target is None:
            continue
        data = np.asarray(result.logged[log_name(block)], dtype=float).reshape(len(result.time), -1)
        result.files[target] = (block.params.get("variable", "ans"), np.vstack([result.time, data.T]))
    return result


def write_output_files(result: SimulationResult, directory: str | Path | None = None) -> list[Path]:
    """Write ``result.files`` (FileSink): ``.mat`` as a Level 5 MAT file holding the (1 + w) x N matrix under its
    variable name, ``.csv`` as N rows ``t,u1,..,uw`` after a header line ``t,<variable>[_i]``. Relative names
    resolve against ``directory`` (default: the current directory). Returns the written paths."""
    written = []
    for name, (variable, matrix) in result.files.items():
        path = Path(name)
        if not path.is_absolute():
            path = Path(directory if directory is not None else Path.cwd()) / path
        if not path.parent.is_dir():
            raise ModelError(f"Cannot write {name!r}: directory {str(path.parent)!r} does not exist")
        if path.suffix.lower() == ".mat":
            from .matfiles import MatFileError, save_mat
            try:
                save_mat(path, {variable: np.asarray(matrix, dtype=float)})
            except (MatFileError, OSError) as error:
                raise ModelError(f"Cannot write {name!r}: {error}") from None
        else:
            rows = matrix.shape[0] - 1
            header = ["t"] + ([variable] if rows == 1 else [f"{variable}_{i}" for i in range(1, rows + 1)])
            lines = [",".join(header)] + [",".join(repr(float(value)) for value in column) for column in matrix.T]
            try:
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            except OSError as error:
                raise ModelError(f"Cannot write {name!r}: {error}") from None
        written.append(path)
    return written


def _log_ports(plan: ExecutionPlan, engine: _Engine) -> list:
    """(block index, PlanBlock, [(value offset, width) per input]) of every logging block."""
    return [(index, plan.blocks[index], list(zip(engine.contexts[index].inp, engine.contexts[index].win)))
            for index in plan.logs]


def _log_results(logs: list, logged: dict, count: int) -> dict[str, np.ndarray]:
    """Shape the logged rows: ``log="signal"`` (N,) for one element else (N, w); ``log="matrix"`` always 2-D."""
    result = {}
    for index, block, ports in logs:
        data = np.array(logged[index], dtype=float).reshape(count, -1)
        single = REGISTRY[block.kind].log == "signal" and data.shape[1] == 1
        result[log_name(block)] = data[:, 0].copy() if single else data
    return result


def _final_states(plan: ExecutionPlan, dstate: list, cstate: list) -> dict[str, np.ndarray]:
    return {block.id: np.array(dstate[block.doffset:block.doffset + block.dsize]
                               + cstate[block.coffset:block.coffset + block.csize])
            for block in plan.blocks if block.dsize or block.csize}
