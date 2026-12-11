"""Variable-step solvers ``ode45`` (Dormand-Prince 5(4)) and ``ode23`` (Bogacki-Shampine 3(2)) for version 2
plans (MODELING.md M30 section 5). ``model.simulate`` calls :func:`simulate_variable` for these solvers; the
block code is the same as in the fixed-step engine (``model._Engine`` and its variable-step helpers).

Major steps
-----------
A major step at time t computes the outputs of every block with a sample hit at t (``_Engine.outputs_at``),
logs one row, evaluates the zero-crossing functions (left values of the next step), updates the discrete states
of the blocks with a hit, and integrates the continuous states to the next accepted time. The last major step
lies exactly at ``stop_time`` (outputs and log only, like the fixed-step engine). ``SimulationResult.time``
holds every accepted major time (plus refined points) and is not equidistant.

Sample hits (rate grid, replaces the fixed-step ``k % m`` rule)
  * sample time 0 (continuous): every major step and every solver stage (``plan.minor`` as in fixed step);
  * constant (``inf``): every major step;
  * ``Memory``, ``EnableInput`` and ``TriggerInput`` with rate 1 (default sample time): every major step
    (Memory = input of the previous major step, the port blocks decide the group at every major step), and
    blocks of the "inherited" sample class with rate 1 fed by such a block (fixpoint over the inputs; an
    explicit sample_time equal to fixed_step on an inherited block cannot be told apart here);
  * every other discrete block with sample time T = m*fixed_step (Input, SampleDelay, ... default m = 1):
    hits at t_j = start_time + j*T (j = 0, 1, ...; one multiply and one add). The solver never steps over
    the next t_j of any rate: the step is shortened so that it ends exactly on that float, which then is a
    hit of every rate whose t_j it equals. Times reached otherwise (events, refine) are not hits.
  Discrete outputs hold between hits and during stages. ``fixed_step`` therefore remains the base sample time:
  a model with an Input is sampled (and stepped) at least every fixed_step.

Integration (Dormand-Prince / Bogacki-Shampine step control)
  Error per step ``err = max_i |h*sum_j E_j k_j[i]| / max(|x_i|, |x_new,i|, abs_tol/rel_tol) / rel_tol``
  (infinity norm, accepted when err <= 1). New step after an accepted step: ``h/temp`` with
  ``temp = 1.25*err^(1/p)`` (at most 5x; p = 5 for ode45, 3 for ode23), unchanged after a step that needed
  rejections; after the first rejection ``h*max(0.1, 0.8*err^(-1/p))``, after further ones ``h/2``. A step
  shortened by a sample hit, ``stop_time`` or an event keeps the previous proposal. ``max_step`` defaults to
  (stop - start)/50, ``initial_step`` (auto) is the standard estimate ``min(max_step, span, 1/rh)`` with
  ``rh = max_i |f0_i| / max(|x0_i|, abs_tol/rel_tol) / (0.8*rel_tol^(1/p))``. The minimum step is
  ``16*eps*max(|t|, span)``; a rejected step below it raises ``ModelError`` with the time. A step is stretched to
  land on the next hit/stop when that is at most 1.1 h away (and within ``max_step``). FSAL: the last stage of
  an accepted step is reused as the first one of the next step when nothing changed at the major step (no hit
  of a discrete rate, no event, states and group flags unchanged, no Memory/port blocks of rate 1 and no
  continuous major-only blocks). Stages evaluate ``plan.minor`` at ``t + c_i*h`` exactly as the fixed-step
  stages. After each accepted step the projection (Integrator clamping) runs. More than ``MAX_STEPS`` step
  attempts raise ``ModelError``.

Zero crossings (``zero_crossing="on"``)
  The registry hooks of continuous-rate blocks (sample time 0) in active groups are evaluated after the major
  outputs (left values zl) and at the end of each trial step (right values zr, after
  ``_Engine.continuous_outputs`` at the new state). Function i crosses when ``zl < 0 <= zr`` or
  ``zl > 0 >= zr`` (leaving zero is not an event). The earliest crossing is bracketed on the dense output
  (Dormand-Prince / Bogacki-Shampine interpolant, all continuous blocks re-evaluated with ``ctx.major``
  False) by regula falsi on the earliest root estimate, with bisection whenever an end point is kept twice,
  until the bracket [a, b] is at most ``tol_t = max(abs_tol, 8*eps*max(1, |t|))`` wide (a: no crossing yet,
  b: crossed). The solver then takes a major step at a (left of the event; the step from the
  last major point is re-integrated with fresh stages) and a second one at b (right of the event), where the
  blocks switch (Integrator reset, Relay, Switch, ... in their normal major-step code). When a <= t + tol_t
  only the step to b is taken. Event steps are not refined. With ``zero_crossing="off"`` no hooks are evaluated
  and switching happens at the next major step after the change.

  Directions: a function with ``zc_directions`` ``rising`` only counts ``zl < 0 <= zr``, ``falling`` only
  ``zl > 0 >= zr`` (Integrator reset edges use them).

Held modes
  ``run.hold`` is True: after the outputs of every major step ``_Engine.update_modes`` lets blocks with a
  ``BlockDef.mode`` hook record their mode (Integrator: element limited at upper/lower or free; Saturation:
  region; Switch: decision). Stages, dense-output evaluations and refine points keep that mode, so the step
  control sees smooth dynamics and the zero-crossing hooks (a limited Integrator element reports -u / u, i.e.
  leaving the limit) end the step at the switch, where the next major step decides the new mode. FSAL reuse
  also requires unchanged modes.

Stop requests
  A block that calls ``ctx.request_stop()`` (Halt) in a major step ends the run after that step
  (its row is the last one; no further update or integration).

Refine
  ``refine = r > 1`` adds r - 1 interpolated rows inside every accepted step except event steps (times
  t + i/r*h); continuous blocks are re-evaluated there, discrete and major-only outputs hold.

Zeno limit (M31 §4)
  An event step (the step to the right end b of a bracket) counts as consecutive when it lies within
  ``window = 10*max(abs_tol, 16*eps*max(1, |t|))`` of the previous event step (the location tolerance is
  ``abs_tol`` in time, so the contract's ``10*16*eps*max(1, |t|)`` is the lower bound of the window). More than
  ``Config.max_consecutive_zc`` (default 1000) consecutive events raise ``ModelError`` naming the time and the
  blocks whose functions crossed, instead of chattering until ``MAX_STEPS``.

Held modes (M31 §4) extend the Phase 2b list: DeadZone (region), Relay (switch position), Abs (sign), Sign
(output), Extremum (selected input), IndexSwitch (selected port) and Compare (result) keep the
mode of the last major step during stages; the major-step code (and therefore fixed-step and C) is unchanged.

Inputs are None (zeros) or a callable f(t), evaluated at the major times where an Input has a hit; arrays
are rejected because the time vector is not known in advance. ``Derivative`` uses the last major step
(du/dt over the accepted step) instead of fixed_step. ``TransportDelay`` (M31): history of (t, u) at the
accepted major steps (``ctx.store``), linear interpolation at ``t - delay`` (``initial`` before start_time,
last value held beyond the last entry), evaluated in stages as well; it forces no extra steps, and the auto
``max_step`` is limited to the smallest positive delay (``max_step_limit`` derived by the block) so stages never
extrapolate. Continuous-rate ``RateLimiter`` (M31): the change relative to the output of the last major step
is limited by ``rising*(t - t_last)`` / ``falling*(t - t_last)``. ``Simulator.step`` and ``generate_c`` reject
variable-step plans.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .model_blocks import LIBRARY
from .model_xml import Config, ModelError

__all__ = ["MAX_STEPS", "simulate_variable"]

MAX_STEPS = 1_000_000
_EPS = sys.float_info.epsilon
_MAJOR_STEP_KINDS = frozenset({"Memory", "EnableInput", "TriggerInput"})


@dataclass(frozen=True)
class _Tableau:
    power: float                       # 1 / (order of the error estimate + 1)
    c: tuple[float, ...]
    a: tuple[tuple[float, ...], ...]   # a[i] has i entries; the last row equals the solution weights (FSAL)
    e: tuple[float, ...]               # error weights (higher minus lower order solution)
    bi: tuple[tuple[float, ...], ...]  # dense output: x(t + s*h) = x + h*sum_j k_j*sum_p bi[j][p]*s^(p+1)


_DORMAND_PRINCE = _Tableau(
    1.0 / 5.0,
    (0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0),
    ((),
     (1.0 / 5.0,),
     (3.0 / 40.0, 9.0 / 40.0),
     (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
     (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
     (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0),
     (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0)),
    (71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0),
    ((1.0, -183.0 / 64.0, 37.0 / 12.0, -145.0 / 128.0),
     (0.0, 0.0, 0.0, 0.0),
     (0.0, 1500.0 / 371.0, -1000.0 / 159.0, 1000.0 / 371.0),
     (0.0, -125.0 / 32.0, 125.0 / 12.0, -375.0 / 64.0),
     (0.0, 9477.0 / 3392.0, -729.0 / 106.0, 25515.0 / 6784.0),
     (0.0, -11.0 / 7.0, 11.0 / 3.0, -55.0 / 28.0),
     (0.0, 3.0 / 2.0, -4.0, 5.0 / 2.0)),
)

_BOGACKI_SHAMPINE = _Tableau(
    1.0 / 3.0,
    (0.0, 1.0 / 2.0, 3.0 / 4.0, 1.0),
    ((),
     (1.0 / 2.0,),
     (0.0, 3.0 / 4.0),
     (2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0)),
    (-5.0 / 72.0, 1.0 / 12.0, 1.0 / 9.0, -1.0 / 8.0),
    ((1.0, -4.0 / 3.0, 5.0 / 9.0),
     (0.0, 1.0, -2.0 / 3.0),
     (0.0, 4.0 / 3.0, -8.0 / 9.0),
     (0.0, -1.0, 1.0)),
)

TABLEAUS = {"ode45": _DORMAND_PRINCE, "ode23": _BOGACKI_SHAMPINE}


class _Step:
    """One Runge-Kutta trial step from (t, x0) to t_new with its stages, error and dense output."""

    __slots__ = ("t", "t_new", "h", "x0", "x", "ks", "err", "tab")

    def __init__(self, engine, tab: _Tableau, t: float, t_new: float, x0: list[float], k1: list[float],
                 rel_tol: float, threshold: float):
        self.t, self.t_new, self.h, self.x0, self.tab = t, t_new, t_new - t, x0, tab
        h, n, cstate = self.h, len(x0), engine.cstate
        ks = [k1]
        x = x0
        last = len(tab.c) - 1
        for i in range(1, last + 1):
            row = tab.a[i]
            x = [x0[j] + h * sum(row[m] * ks[m][j] for m in range(i) if row[m]) for j in range(n)]
            cstate[:] = x
            engine.minor_outputs(t_new if i == last else t + tab.c[i] * h)
            ks.append(engine.slope())
        self.x, self.ks = x, ks
        err = 0.0
        for j in range(n):
            estimate = h * sum(e * k[j] for e, k in zip(tab.e, ks) if e)
            scale = max(abs(x0[j]), abs(x[j]), threshold)
            value = abs(estimate) / scale
            if not value <= err:  # also catches nan
                err = value if value == value else math.inf
        if not all(math.isfinite(value) for value in x):
            err = math.inf
        self.err = err / rel_tol

    def interpolate(self, tau: float) -> list[float]:
        if tau >= self.t_new:
            return list(self.x)
        s = (tau - self.t) / self.h
        weights = []
        for row in self.tab.bi:
            power, total = s, 0.0
            for coefficient in row:
                total += coefficient * power
                power *= s
            weights.append(total)
        h, x0, ks = self.h, self.x0, self.ks
        return [x0[j] + h * sum(w * k[j] for w, k in zip(weights, ks) if w) for j in range(len(x0))]


def _crossed(left: float, value: float, direction: str = "either") -> bool:
    rising, falling = left < 0 and value >= 0, left > 0 and value <= 0
    return rising if direction == "rising" else (falling if direction == "falling" else rising or falling)


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ModelError(f"{name} must be a finite number")
    return float(value)


def _check_supported(plan) -> None:
    """Plans compiled for a fixed-step solver bake fixed_step into some blocks (TransportDelay buffers,
    continuous RateLimiter); ode45/ode23 plans set these blocks up for variable steps (M31 §4)."""
    for block in plan.blocks:
        if block.kind == "TransportDelay" and not block.params.get("varstep"):
            raise ModelError(f"TransportDelay block {block.id!r} was compiled for a fixed-step solver")
        if block.kind == "RateLimiter" and block.rate == 0 and not block.params.get("elapsed"):
            raise ModelError(f"RateLimiter block {block.id!r} was compiled for a fixed-step solver")


def _major_step_blocks(plan) -> set[int]:
    """Blocks of rate 1 that run at every major step: Memory and the port blocks, plus blocks of the
    "inherited" sample class that inherit rate 1 from one of them (fastest input rate, as at compile time)."""
    blocks = plan.blocks
    result = {i for i, block in enumerate(blocks) if block.rate == 1 and block.kind in _MAJOR_STEP_KINDS}
    changed = bool(result)
    while changed:
        changed = False
        for i, block in enumerate(blocks):
            if (i not in result and block.rate == 1 and LIBRARY[block.kind].sample == "inherited"
                    and any(source in result for source in plan.sources[i])):
                result.add(i)
                changed = True
    return result


def simulate_variable(plan, *, stop_time=None, inputs=None):
    """Simulate a version 2 plan with ``ode45``/``ode23`` (see the module docstring)."""
    from .model import (SimulationResult, _columns, _Engine, _final_states, _input_ports, _input_rows, _log_ports,
                        _log_results, _output_ports)

    if plan.version == 1 or plan.solver not in TABLEAUS:
        raise ModelError(f"simulate_variable requires a version 2 plan with solver ode45 or ode23, got {plan.solver!r}")
    config = plan.config if isinstance(plan.config, Config) else Config(plan.solver, plan.step, plan.start_time,
                                                                         plan.stop_time)
    start = float(plan.start_time)
    stop = _number(plan.stop_time if stop_time is None else stop_time, "stop_time")
    if stop <= start:
        raise ModelError("stop_time must be greater than start_time")
    if inputs is not None and not callable(inputs):
        raise ModelError(f"Variable-step solver {plan.solver!r}: inputs must be None or a callable f(t) "
                         "(the time vector is not known in advance)")
    _check_supported(plan)

    tab = TABLEAUS[plan.solver]
    rel_tol, abs_tol = float(config.rel_tol), float(config.abs_tol)
    threshold = abs_tol / rel_tol
    span = stop - start
    max_step = float(config.max_step) if config.max_step is not None else span / 50.0
    if config.max_step is None:  # auto: at most the smallest TransportDelay delay (blocks deriving max_step_limit)
        limits = [float(block.params["max_step_limit"]) for block in plan.blocks
                  if block.params.get("max_step_limit") is not None]
        max_step = min([max_step] + limits)
    zeno_limit = int(getattr(config, "max_consecutive_zc", 1000))
    zc_on = config.zero_crossing == "on"
    refine = int(config.refine)
    power = tab.power

    engine = _Engine(plan)
    blocks, run = plan.blocks, engine.run
    run.hold = True  # blocks with a mode hook keep their major-step mode during stages
    directions = engine.zc_directions
    cstate, dstate = engine.cstate, engine.dstate

    # -- rate grid ---------------------------------------------------------------------------------------
    every_major = _major_step_blocks(plan)
    periods: list[float] = []
    raster = [-1] * len(blocks)
    always = [True] * len(blocks)
    for index, block in enumerate(blocks):
        sample = block.sample_time
        if sample == 0 or math.isinf(sample) or index in every_major:
            continue
        if sample not in periods:
            periods.append(sample)
        raster[index], always[index] = periods.index(sample), False
    counters = [0] * len(periods)
    due = [start] * len(periods)
    derivative_contexts = [engine.contexts[i] for i, block in enumerate(blocks) if block.kind == "Derivative"]
    fsal_allowed = not every_major and not any(block.rate == 0 and block.major_only for block in blocks)

    # -- zero-crossing functions of continuous-rate blocks ---------------------------------------------
    zc_gates: list[int] = []
    zc_used: list[bool] = []
    zc_owner: list[str] = []
    for ctx, _, size, gate in engine._crossings:
        zc_gates += [gate] * size
        zc_used += [ctx.block.rate == 0] * size
        zc_owner += [ctx.id] * size
    zc_on = zc_on and any(zc_used)

    # -- logging --------------------------------------------------------------------------------------
    widths = _output_ports(plan)
    slices = [(plan.signal_offsets[index][0], width) for index, width in zip(plan.outputs, widths)]
    logs = _log_ports(plan, engine)
    logged = {index: [] for index, _, _ in logs}
    times: list[float] = []
    rows: list[list[float]] = []

    def record(time: float) -> None:
        values = engine.values
        times.append(time)
        rows.append([value for offset, width in slices for value in values[offset:offset + width]])
        for index, _, ports in logs:
            logged[index].append([value for offset, width in ports for value in values[offset:offset + width]])

    box = [start]
    input_row = _input_rows(plan, inputs, box)
    zeros = [0.0] * sum(_input_ports(plan))

    def modes() -> list:
        return [list(ctx.mode) for ctx in engine.contexts if ctx.mode]

    def crossing_indices() -> list[int]:
        active = run.active
        return [i for i, used in enumerate(zc_used) if used and active[zc_gates[i]]]

    def zc_at(step: _Step, tau: float) -> list[float]:
        cstate[:] = step.interpolate(tau)
        engine.continuous_outputs(tau)
        return engine.zero_crossings()

    def locate(step: _Step, left: list[float], right: list[float], indices: list[int]) -> tuple[float, float]:
        a, b, za, zb = step.t, step.t_new, left, right
        tol = max(abs_tol, 8.0 * _EPS * max(1.0, abs(b)))
        kept, last_side = 0, 0
        for _ in range(200):
            if b - a <= tol:
                break
            if kept >= 2:
                tau, kept = a + 0.5 * (b - a), 0
            else:
                tau = b
                for i in indices:
                    if _crossed(za[i], zb[i], directions[i]) and za[i] != zb[i]:
                        tau = min(tau, a + (b - a) * (za[i] / (za[i] - zb[i])))
            margin = 0.25 * tol
            tau = min(max(tau, a + margin), b - margin)
            values = zc_at(step, tau)
            if any(_crossed(za[i], values[i], directions[i]) for i in indices):
                b, zb, side = tau, values, 1
            else:
                a, za, side = tau, values, -1
            kept = kept + 1 if side == last_side else 1
            last_side = side
        return a, b

    # -- main loop ------------------------------------------------------------------------------------
    t, k = start, 0
    attempts = 0
    h_next: float | None = None
    pending_b: float | None = None      # right end of an event bracket after the step to its left end
    previous_event = False
    fsal: tuple | None = None           # (k_last, x_new, dstate copy, active copy)
    previous_time = start
    zeno_count, zeno_time = 0, -math.inf   # consecutive events closer than the Zeno window (M31 §4)
    event_blocks: list[str] = []

    while True:
        hit_rates = [t >= due[r] for r in range(len(periods))]
        hits = [always[i] or (raster[i] >= 0 and hit_rates[raster[i]]) for i in range(len(blocks))]
        if t > previous_time:
            for ctx in derivative_contexts:
                ctx.h = t - previous_time
        inport_hit = any(hits[i] for i in plan.inputs)
        if inport_hit:
            box[0] = t
            row = input_row(0)
        else:
            row = zeros
        engine.tick = k
        engine.outputs_at(row, t, k, hits)
        engine.update_modes()
        record(t)
        if t >= stop or run.status:
            break
        indices = crossing_indices() if zc_on else []
        left = engine.zero_crossings() if indices else []
        engine.updates_at(hits)
        any_hit = any(hit_rates)
        for r, hit in enumerate(hit_rates):
            if hit:
                while due[r] <= t:
                    counters[r] += 1
                    due[r] = start + counters[r] * periods[r]
        reuse = (fsal is not None and fsal_allowed and not any_hit and not previous_event and cstate == fsal[1]
                 and dstate == fsal[2] and run.active == fsal[3] and modes() == fsal[4])
        k1 = fsal[0] if reuse else engine.slope()
        x0 = list(cstate)
        hmin = 16.0 * _EPS * max(abs(t), span)
        if h_next is None:
            if config.initial_step is not None:
                h_next = float(config.initial_step)
            else:
                h_next = min(max_step, span)
                rh = max((abs(k1[j]) / max(abs(x0[j]), threshold) for j in range(len(x0))), default=0.0)
                rh /= 0.8 * rel_tol ** power
                if h_next * rh > 1:
                    h_next = 1.0 / rh
            h_next = max(h_next, hmin)
        target = min([stop] + due)

        event = False
        if pending_b is not None:
            t_new, event, pending_b = pending_b, True, None
            planned = None
        else:
            planned = min(h_next, max_step)
            t_new = target if target - t <= min(1.1 * planned, max_step) else t + planned
            if t_new >= target:
                t_new = target
        failures = 0
        candidate_b = None
        while True:
            attempts += 1
            if attempts > MAX_STEPS:
                raise ModelError(f"Variable-step solver {plan.solver!r} exceeded {MAX_STEPS} steps at t={t!r} "
                                 "(chattering zero crossings or too tight tolerances?)")
            step = _Step(engine, tab, t, t_new, x0, k1, rel_tol, threshold)
            if event:
                if not all(math.isfinite(value) for value in step.x):
                    raise ModelError(f"Variable-step solver {plan.solver!r}: non-finite state at t={t_new!r}")
                break
            if step.err > 1:
                h = t_new - t
                if h <= hmin:
                    raise ModelError(f"Variable-step solver {plan.solver!r}: step size {h:.3g} fell below the "
                                     f"minimum {hmin:.3g} at t={t!r} (singular or too stiff model, or tolerances "
                                     "too tight)")
                if failures == 0 and step.err == step.err:
                    h *= max(0.1, 0.8 * (1.0 / step.err) ** power)
                else:
                    h *= 0.5 if failures else 0.1
                failures += 1
                candidate_b = None
                t_new = t + max(h, hmin)
                continue
            if indices:
                cstate[:] = step.x
                engine.continuous_outputs(t_new)
                right = engine.zero_crossings()
                if any(_crossed(left[i], right[i], directions[i]) for i in indices):
                    event_blocks = sorted({zc_owner[i] for i in indices
                                           if _crossed(left[i], right[i], directions[i])})
                    a, b = locate(step, left, right, indices)
                    tol = max(abs_tol, 8.0 * _EPS * max(1.0, abs(b)))
                    if a - t <= tol:
                        t_new, event, candidate_b = b, True, None
                    else:
                        t_new, candidate_b = a, b
                    continue
            break

        if event:
            window = 10.0 * max(abs_tol, 16.0 * _EPS * max(1.0, abs(t_new)))
            zeno_count = zeno_count + 1 if t_new - zeno_time <= window else 1
            zeno_time = t_new
            if zeno_count > zeno_limit:
                raise ModelError(
                    f"Variable-step solver {plan.solver!r}: {zeno_count} consecutive zero crossings within "
                    f"{window:.3g} s of each other at t={t_new!r} (blocks {', '.join(map(repr, event_blocks))}); "
                    "the model is chattering or Zeno (e.g. a converging bouncing ball). Raise max_consecutive_zc, "
                    "reduce abs_tol, or change the model (hysteresis)")
        if not event:
            h_used = t_new - t
            if failures:
                h_next = h_used
            else:
                temp = 1.25 * step.err ** power
                h_next = h_used / temp if temp > 0.2 else 5.0 * h_used
                if planned is not None and h_used < planned:
                    h_next = max(h_next, planned)
            pending_b = candidate_b
            if refine > 1:
                for i in range(1, refine):
                    tau = t + (i / refine) * (t_new - t)
                    if tau >= t_new:
                        break
                    cstate[:] = step.interpolate(tau)
                    engine.continuous_outputs(tau)
                    record(tau)
        cstate[:] = step.x
        engine.project_states()
        fsal = (step.ks[-1], list(step.x), list(dstate), list(run.active), modes())
        previous_event = event
        previous_time, t, k = t, t_new, k + 1

    count = len(times)
    outputs = np.array(rows, dtype=float).reshape(count, sum(widths))
    names = [blocks[index].id for index in plan.outputs]
    return SimulationResult(np.array(times), _columns(outputs, names, widths), _log_results(logs, logged, count),
                            _final_states(plan, dstate, cstate))

