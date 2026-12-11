"""Extended block library (MODELING.md M30 §7, Phase 2).

Blocks are added here with ``model_registry.register`` only; see the "How to add a block" section of the
``model_registry`` module docstring for the interface and a complete example. This module is imported by
``model_registry`` after the core library, so its blocks appear in ``model_blocks.LIBRARY`` automatically.

As in the core library, Python behaviour and C emitter of a block sit next to each other and perform the same
floating-point operations in the same order, so the generated C is bit identical to the Python engine.
Element-wise blocks expand width-1 inputs (``ctx.u``/``cc.u``). Conventions used below:

* libm results: ``exp``..``tanh`` through ``model_registry.FUNCTIONS``; ``floor``, ``ceil``, ``round`` (half away
  from zero), ``trunc``, ``fmod`` and ``pow`` through the ``c_*`` helpers here, which return the C99 values
  (signed zeros, inf, nan) instead of Python ints or exceptions. ``hypot`` is computed by the same scaled
  formula in Python and C (``big*sqrt(1 + (small/big)^2)``) because CPython does not call libm ``hypot``.
* Random sources use xorshift64* (state split into two exact 32-bit halves in the discrete state vector,
  seeded by splitmix64(seed + element)); uniform ``(r >> 11)*2^-53``, normal by Box-Muller
  ``sqrt(-2 log u1)*cos(2 pi u2)`` with ``u1 = ((r1 >> 11) + 1)*2^-53``. Two draws per normal sample.
* Tables are emitted as ``static const double`` arrays and searched with the same loop as in Python.
* ``Expression`` parses its expression with a recursive-descent parser (no ``eval``) and evaluates the syntax tree in
  Python; C gets one temporary per operation.

Core hooks used here (M30 Phase 2b): ``Halt`` (``BlockDef.stops``) requests the end of the run with
``ctx.request_stop()`` / ``cc.stop()`` (``simulate`` ends after that major step, ``Simulator.stopped``, C
``pykalkyl_step`` returns 1) and still records ``[stopped, time]`` in its state; ``Assertion`` raises
``ModelError`` in Python and makes ``pykalkyl_step`` return 2 (``cc.fail()``), recording ``[failed, time]``.
``Display`` (``log="signal"``) and ``XYPlot`` (``log="matrix"``) are logged under their block ID and keep the
last value(s) in their state. ``Merge`` takes, at each major step, the last input whose source lies in an active
conditional submodel (``source_gates``); inputs from unconditional sources count when their value changed.
``Expression.expression`` uses the core ``EXPRESSION`` parameter type with ``parse_fcn`` as validator.

M31 §4 additions: ``ZPK``/``DiscreteZPK`` take ``COMPLEX_VECTOR`` zeros/poles; complex values must come in
exact conjugate pairs and are multiplied out as real quadratics before the controllable canonical realization
(real roots give the previous coefficients bit for bit). ``BreakpointSearch`` (outputs k, f) and
``BreakpointInterpolation`` use the same operations as ``Lookup1D`` linear, so BreakpointSearch + Interpolation equals
Lookup1D bit for bit. ``FileSink`` is a ``log="matrix"`` block deriving ``output_file`` (see ``model``); C logs it
through ``PYKALKYL_LOG`` under its block ID. ``Bundle``/``Unbundle`` are pure routing (copies) and return
``Setup.names``; ``IndexSwitch`` gained a held mode.
"""

from __future__ import annotations

import cmath
import math
import re

from .model_blocks import (COMPLEX_VECTOR, CONTINUOUS, COUNT, DISCRETE, EXPRESSION, INHERITED, MATRIX, NAME, NUMBER,
                           NUMERIC, VARIABLE, VECTOR, ModelError, make_spec)
from .model_library_core import (_C_RELATIONS, _RELATION_NAMES, _RELATIONS, _mux_c, _mux_out, _per_element, _spread,
                                 _tf2ss, _vector_param)
from .model_registry import FUNCTIONS, BlockDef, CCode, Setup, c_literal, div, register

_lit = c_literal
_ON_OFF = ("on", "off")
_METHODS = ("ForwardEuler", "BackwardEuler", "Trapezoidal")
TWO_PI = 2.0 * math.pi
_INF = math.inf
_SQRT, _LOG, _COS, _SIN = FUNCTIONS["sqrt"], FUNCTIONS["log"], math.cos, FUNCTIONS["sin"]


# ---------------------------------------------------------------------------
# C99 arithmetic helpers (Python side)


def c_floor(x: float) -> float:
    return x if x != x or x == 0 or x in (_INF, -_INF) else float(math.floor(x))


def c_ceil(x: float) -> float:
    if x != x or x == 0 or x in (_INF, -_INF):
        return x
    r = float(math.ceil(x))
    return -0.0 if r == 0 else r


def c_trunc(x: float) -> float:
    if x != x or x == 0 or x in (_INF, -_INF):
        return x
    r = float(math.trunc(x))
    return math.copysign(0.0, x) if r == 0 else r


def c_round(x: float) -> float:
    """C ``round``: half away from zero, exact (no ``floor(x + 0.5)`` double rounding)."""
    if x != x or x == 0 or x in (_INF, -_INF):
        return x
    a = abs(x)
    f = float(math.floor(a))
    return math.copysign(f + 1.0 if a - f >= 0.5 else f, x)


def c_fmod(a: float, b: float) -> float:
    try:
        return math.fmod(a, b)
    except ValueError:
        return math.nan


def _odd_integer(y: float) -> bool:
    return math.isfinite(y) and y == math.floor(y) and math.fmod(y, 2.0) != 0


def c_pow(a: float, b: float) -> float:
    try:
        return math.pow(a, b)
    except OverflowError:
        return -_INF if a < 0 and _odd_integer(b) else _INF
    except ValueError:
        if a == 0:
            return math.copysign(_INF, a) if _odd_integer(b) else _INF
        return math.nan


def c_mod(a: float, b: float) -> float:
    """Floored ``mod``: result has the sign of b; ``mod(a, 0) = a``."""
    r = c_fmod(a, b)
    return a if b == 0 else (r + b if r != 0 and ((r < 0) != (b < 0)) else r)


def c_min(a: float, b: float) -> float:
    return b if b < a or a != a else a


def c_max(a: float, b: float) -> float:
    return b if b > a or a != a else a


def c_hypot(a: float, b: float) -> float:
    x, y = abs(a), abs(b)
    big, small = (x, y) if x > y else (y, x)
    q = div(small, big)
    if x == _INF or y == _INF:
        return _INF
    if x != x or y != y:
        return math.nan
    return 0.0 if big == 0 else big * _SQRT(1.0 + q * q)


def c_sign(u: float) -> float:
    return 1.0 if u > 0 else (-1.0 if u < 0 else u)


def _clamp(x: float, lower: float, upper: float) -> float:
    return upper if x > upper else (lower if x < lower else x)


# ---------------------------------------------------------------------------
# Function tables shared by Expression and BinaryFunction (Python callables and C emitters with temporaries)


class _Temps:
    """Allocates C temporaries ``q0, q1, ..`` (declared ``double``) for multi-statement expressions."""

    def __init__(self, prefix: str = "q"):
        self.prefix, self.count, self.lines = prefix, 0, []

    def new(self) -> str:
        name = f"{self.prefix}{self.count}"
        self.count += 1
        return name

    def declarations(self) -> list[str]:
        return [f"double {', '.join(f'{self.prefix}{i}' for i in range(self.count))};"] if self.count else []


_UNARY_PY = {name: FUNCTIONS[name] for name in ("exp", "log", "log10", "sqrt", "sin", "cos", "tan", "asin", "acos",
                                                 "atan", "sinh", "cosh", "tanh")}
_UNARY_PY.update({"square": lambda u: u * u, "reciprocal": lambda u: div(1.0, u), "abs": abs, "floor": c_floor,
                  "ceil": c_ceil, "round": c_round, "fix": c_trunc, "sign": c_sign})
_BINARY_PY = {"pow": c_pow, "mod": c_mod, "rem": c_fmod, "atan2": math.atan2, "min": c_min, "max": c_max,
              "hypot": c_hypot}


_C_NAMES = {"abs": "fabs", "fix": "trunc"}


def _c_unary(name: str, x: str) -> str:
    if name == "square":
        return f"{x} * {x}"
    if name == "reciprocal":
        return f"1.0 / {x}"
    if name == "sign":
        return f"{x} > 0 ? 1.0 : ({x} < 0 ? -1.0 : {x})"
    return f"{_C_NAMES.get(name, name)}({x})"


def _c_binary(temps: _Temps, name: str, a: str, b: str) -> str:
    """Append statements computing name(a, b) (a, b side-effect free) to temps.lines; return the result temp."""
    q = temps.new()
    out = temps.lines
    if name in ("pow", "atan2"):
        out.append(f"{q} = {name}({a}, {b});")
    elif name == "rem":
        out.append(f"{q} = fmod({a}, {b});")
    elif name == "mod":
        out += [f"{q} = fmod({a}, {b});",
                f"{q} = {b} == 0 ? {a} : (({q} != 0 && (({q} < 0) != ({b} < 0))) ? {q} + {b} : {q});"]
    elif name == "min":
        out.append(f"{q} = ({b} < {a} || {a} != {a}) ? {b} : {a};")
    elif name == "max":
        out.append(f"{q} = ({b} > {a} || {a} != {a}) ? {b} : {a};")
    else:  # hypot
        x, y, big, small, ratio = (temps.new() for _ in range(5))
        out += [f"{x} = fabs({a});", f"{y} = fabs({b});", f"{big} = {x} > {y} ? {x} : {y};",
                f"{small} = {x} > {y} ? {y} : {x};", f"{ratio} = {small} / {big};",
                f"{q} = ({x} == HUGE_VAL || {y} == HUGE_VAL) ? HUGE_VAL : (({x} != {x} || {y} != {y}) ? NAN : "
                f"({big} == 0 ? 0.0 : {big} * sqrt(1.0 + {ratio} * {ratio})));"]
    return q


# ---------------------------------------------------------------------------
# Generic setup helpers


def _finite(s, *names) -> None:
    for name in names:
        s.require(math.isfinite(s.params[name]), f"{name} must be finite")


def _integer(s, name: str, low: float, high: float) -> int:
    value = s.params[name]
    s.require(math.isfinite(value) and value == math.floor(value) and low <= value <= high,
              f"{name} must be an integer from {low:g} to {high:g}, got {value!r}")
    return int(value)


def _sample_param(s) -> float:
    """``sample_time`` parameter: -1 uses the block's sample period, else it must equal that period."""
    value = s.params["sample_time"]
    if value == -1:
        return s.period
    s.require(value > 0 and math.isfinite(value), "sample_time must be -1 or positive")
    s.require(abs(value - s.period) <= 1e-9 * max(value, s.period),
              f"sample_time {value!r} differs from the block sample period {s.period!r}; set the block's "
              f"sample_time attribute to the same value")
    return s.period


def _vector_width(s, *names) -> tuple[int, dict]:
    """Common width of the input (if any) and the given vector parameters; returns (width, flat values)."""
    values = {name: _vector_param(s, name) for name in names}
    widths = [len(v) for v in values.values()] + list(s.widths_in)
    wide = sorted({w for w in widths if w != 1})
    if len(wide) > 1:
        raise s.error(f"widths {', '.join(map(str, widths))} of {', '.join([*names, *('input',) * s.n_in])} "
                      f"do not match")
    return (wide[0] if wide else 1), values


def _pick(values, j: int) -> float:
    return values[j if len(values) > 1 else 0]


def _array(name: str, values) -> str:
    return f"static const double {name}[{len(values)}] = {{{', '.join(_lit(value) for value in values)}}};"


def _copy_out(ctx):
    for j in range(ctx.width):
        ctx.set(j, ctx.u(0, j))


_copy_c = _per_element(lambda cc, j: [f"{cc.y(j)} = {cc.u(0, j)};"])


# ---------------------------------------------------------------------------
# Sources


def _chirp_setup(s):
    p = s.params
    _finite(s, "f0", "t1", "f1")
    s.require(p["t1"] > 0, "t1 must be positive")
    return Setup(derived={"half_rate": (p["f1"] - p["f0"]) / p["t1"] * 0.5})


def _chirp_out(ctx):
    t = ctx.t
    ctx.set(0, _SIN(TWO_PI * ((ctx.p["f0"] + ctx.p["half_rate"] * t) * t)))


register(BlockDef(
    make_spec("Chirp", "Generators", 0, 1, CONTINUOUS,
              "Linear frequency sweep sin(2*pi*(f0 + (f1 - f0)/t1/2*t)*t); frequency f0 at t = 0, f1 at t = t1 (Hz)",
              ("f0", "0.1", NUMBER), ("t1", "100", NUMBER), ("f1", "1", NUMBER)),
    setup=_chirp_setup, output=_chirp_out,
    emit_c=lambda cc: CCode(output=[
        f"{cc.y()} = sin({_lit(TWO_PI)} * (({_lit(cc.p['f0'])} + {_lit(cc.p['half_rate'])} * t) * t));"])))


def _generator_setup(s):
    p = s.params
    _finite(s, "amplitude", "frequency")
    return Setup(derived={"omega": TWO_PI * p["frequency"]}, zero_crossings=0 if p["waveform"] == "sine" else 1)


def _generator_out(ctx):
    p, t = ctx.p, ctx.t
    waveform, amplitude = p["waveform"], p["amplitude"]
    if waveform == "sine":
        ctx.set(0, amplitude * _SIN(p["omega"] * t))
    elif waveform == "square":
        ctx.set(0, amplitude if _SIN(p["omega"] * t) >= 0 else -amplitude)
    else:
        x = p["frequency"] * t
        ctx.set(0, amplitude * (2.0 * (x - c_floor(x)) - 1.0))


def _generator_c(cc):
    p, y = cc.p, cc.y()
    amplitude, omega = _lit(p["amplitude"]), _lit(p["omega"])
    if p["waveform"] == "sine":
        return CCode(output=[f"{y} = {amplitude} * sin({omega} * t);"])
    if p["waveform"] == "square":
        return CCode(output=[f"{y} = sin({omega} * t) >= 0 ? {amplitude} : -{amplitude};"])
    return CCode(output=["{", f"    const double x = {_lit(p['frequency'])} * t;",
                         f"    {y} = {amplitude} * (2.0 * (x - floor(x)) - 1.0);", "}"])


def _generator_zc(ctx):
    p = ctx.p
    return [_SIN(p["omega"] * ctx.t) if p["waveform"] == "square" else _SIN(p["omega"] * 0.5 * ctx.t)]


register(BlockDef(
    make_spec("WaveformGenerator", "Generators", 0, 1, CONTINUOUS,
              "sine, square or sawtooth wave of amplitude and frequency (Hz)",
              ("waveform", "sine", ("sine", "square", "sawtooth")), ("amplitude", "1", NUMBER),
              ("frequency", "1", NUMBER)),
    setup=_generator_setup, output=_generator_out, emit_c=_generator_c, zero_crossings=_generator_zc))


def _sequence_setup(s):
    times, values = s.params["times"], s.params["values"]
    s.require(len(times) >= 2, "times needs at least two elements")
    s.require(len(values) == len(times), f"values has {len(values)} elements, times {len(times)}")
    s.require(all(math.isfinite(x) for x in times + values), "times and values must be finite")
    s.require(all(b >= a for a, b in zip(times, times[1:])), "times must be nondecreasing")
    period = times[-1] - times[0]
    s.require(period > 0, "the sequence period times(end) - times(1) must be positive")
    return Setup(derived={"period": period})


def _sequence_out(ctx):
    times, values, period = ctx.p["times"], ctx.p["values"], ctx.p["period"]
    n, t0 = len(times), times[0]
    r = c_fmod(ctx.t - t0, period)
    r = r + period if r < 0 else r
    tau = t0 + r
    i = 0
    while i < n - 2 and tau >= times[i + 1]:
        i += 1
    if times[i + 1] > times[i]:
        y = values[i] + (values[i + 1] - values[i]) * ((tau - times[i]) / (times[i + 1] - times[i]))
    else:
        y = values[i + 1]
    ctx.set(0, y)


def _sequence_c(cc):
    times, values, period = cc.p["times"], cc.p["values"], _lit(cc.p["period"])
    n = len(times)
    return CCode(output=[
        "{", "    " + _array("T", times), "    " + _array("V", values),
        f"    double r = fmod(t - T[0], {period});", "    double tau;", "    int i = 0;",
        f"    r = r < 0 ? r + {period} : r;", "    tau = T[0] + r;",
        f"    while (i < {n - 2} && tau >= T[i + 1]) ++i;",
        f"    {cc.y()} = T[i + 1] > T[i] ? V[i] + (V[i + 1] - V[i]) * ((tau - T[i]) / (T[i + 1] - T[i])) : V[i + 1];",
        "}"])


register(BlockDef(
    make_spec("PeriodicSequence", "Generators", 0, 1, CONTINUOUS,
              "Periodic piecewise-linear signal through (times, values); period times(end) - times(1)",
              ("times", "[0 2]", VECTOR), ("values", "[0 2]", VECTOR)),
    setup=_sequence_setup, output=_sequence_out, emit_c=_sequence_c))


def _workspace_setup(s):
    p = s.params
    s.require(not p["variable"], f"variable {p['variable']!r} is read from the workspace; run the model from a "
                                 "session or the desktop editor (the data is bound before the run)")
    times, values = p["times"], p["values"]
    s.require(len(times) >= 1, "times must not be empty")
    if len(values) == 1 and len(values[0]) == len(times) and len(times) > 1:
        values = tuple((value,) for value in values[0])  # row vector given for one signal
    s.require(len(values) == len(times), f"values needs one row per time ({len(times)}), got {len(values)}")
    s.require(all(math.isfinite(x) for x in times) and all(math.isfinite(x) for row in values for x in row),
              "times and values must be finite")
    s.require(all(b >= a for a, b in zip(times, times[1:])), "times must be nondecreasing")
    width = len(values[0])
    discontinuous = p["interpolation"] == "hold" or p["after_final"] == "zero"
    return Setup(widths=(width,), derived={"rows": values},
                 zero_crossings=len(times) if discontinuous else 0)


def _workspace_out(ctx):
    p, t = ctx.p, ctx.t
    times, rows = p["times"], p["rows"]
    n, last = len(times), len(times) - 1
    if t <= times[0] or n == 1:
        source = rows[0] if (t <= times[last] or p["after_final"] == "hold") else None
        for j in range(ctx.width):
            ctx.set(j, 0.0 if source is None else source[j])
        return
    if t >= times[last]:
        for j in range(ctx.width):
            ctx.set(j, rows[last][j] if (t <= times[last] or p["after_final"] == "hold") else 0.0)
        return
    i = 0
    while i < n - 2 and t >= times[i + 1]:
        i += 1
    if p["interpolation"] == "hold":
        for j in range(ctx.width):
            ctx.set(j, rows[i][j])
        return
    fraction = (t - times[i]) / (times[i + 1] - times[i])
    for j in range(ctx.width):
        ctx.set(j, rows[i][j] + (rows[i + 1][j] - rows[i][j]) * fraction)


def _workspace_c(cc):
    p = cc.p
    times, rows, w = p["times"], p["rows"], cc.width
    n, last = len(times), len(times) - 1
    hold_after = p["after_final"] == "hold"
    lines = ["{", "    " + _array("T", times), "    " + _array("V", [x for row in rows for x in row])]
    keep = "1" if hold_after else f"t <= T[{last}]"
    if n == 1:
        return CCode(output=lines + [f"    {cc.y(j)} = {keep} ? V[{j}] : 0.0;" for j in range(w)] + ["}"])
    lines.append("    if (t <= T[0]) {")
    lines += [f"        {cc.y(j)} = {keep} ? V[{j}] : 0.0;" for j in range(w)]
    lines.append(f"    }} else if (t >= T[{last}]) {{")
    lines += [f"        {cc.y(j)} = {keep} ? V[{last * w + j}] : 0.0;" for j in range(w)]
    lines += ["    } else {", "        int i = 0;", f"        while (i < {n - 2} && t >= T[i + 1]) ++i;"]
    if p["interpolation"] == "hold":
        lines += [f"        {cc.y(j)} = V[i * {w} + {j}];" for j in range(w)]
    else:
        lines.append("        {")
        lines.append("            const double fraction = (t - T[i]) / (T[i + 1] - T[i]);")
        lines += [f"            {cc.y(j)} = V[i * {w} + {j}] + (V[(i + 1) * {w} + {j}] - V[i * {w} + {j}]) * fraction;"
                  for j in range(w)]
        lines.append("        }")
    return CCode(output=lines + ["    }", "}"])


register(BlockDef(
    make_spec("VariableSource", "Generators", 0, 1, CONTINUOUS,
              "Signal from a workspace variable or a table: variable names [t, u1, ..., un] (or a struct with "
              "time and values) in the workspace; else one row of values per time (columns = signal width); "
              "holds the first row before times(1)",
              ("times", "[0 1]", VECTOR), ("values", "[0; 1]", MATRIX),
              ("interpolation", "linear", ("linear", "hold")), ("after_final", "hold", ("hold", "zero")),
              ("variable", "", VARIABLE)),
    setup=_workspace_setup, output=_workspace_out, emit_c=_workspace_c,
    zero_crossings=lambda ctx: [ctx.t - time for time in ctx.p["times"]]))


# -- deterministic random numbers (xorshift64*, bit identical in C) ----------------------------------------

_M64 = (1 << 64) - 1
_M32 = (1 << 32) - 1
_XS_MULT = 0x2545F4914F6CDD1D


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    z ^= z >> 31
    return z or 0x9E3779B97F4A7C15


def _seed_states(seed: int, width: int) -> tuple[float, ...]:
    states = []
    for j in range(width):
        s = _splitmix64(seed + j)
        states += [float(s >> 32), float(s & _M32)]
    return tuple(states)


def _draws(d, base: int, count: int) -> tuple[int, list[int]]:
    """Advance the generator stored in d[base], d[base + 1] count times; return (new state, outputs)."""
    s = (int(d[base]) << 32) | int(d[base + 1])
    outputs = []
    for _ in range(count):
        s ^= s >> 12
        s ^= (s << 25) & _M64
        s ^= s >> 27
        outputs.append((s * _XS_MULT) & _M64)
    return s, outputs


def _c_draws(base: int, count: int) -> list[str]:
    """C statements declaring ``s`` and ``r1..r<count>`` after advancing d[base], d[base + 1]."""
    lines = [f"unsigned long long s = ((unsigned long long)d[{base}] << 32) | (unsigned long long)d[{base + 1}];",
             f"unsigned long long {', '.join(f'r{i + 1}' for i in range(count))};"]
    for i in range(count):
        lines += ["s ^= s >> 12;", "s ^= (s << 25) & 0xFFFFFFFFFFFFFFFFULL;", "s ^= s >> 27;",
                  f"r{i + 1} = (s * 0x{_XS_MULT:X}ULL) & 0xFFFFFFFFFFFFFFFFULL;"]
    return lines + [f"(void)r{i + 1};" for i in range(count)]


def _c_store(base: int) -> list[str]:
    return [f"d[{base}] = (double)(s >> 32);", f"d[{base + 1}] = (double)(s & 0xFFFFFFFFULL);"]


def _uniform(r: int) -> float:
    return float(r >> 11) * 2.0 ** -53


def _normal(r1: int, r2: int) -> float:
    u1 = (float(r1 >> 11) + 1.0) * 2.0 ** -53
    u2 = float(r2 >> 11) * 2.0 ** -53
    return _SQRT(-2.0 * _LOG(u1)) * _COS(TWO_PI * u2)


_C_NORMAL = (f"sqrt(-2.0 * log(((double)(r1 >> 11) + 1.0) * 0x1p-53)) * "
             f"cos({_lit(TWO_PI)} * ((double)(r2 >> 11) * 0x1p-53))")


def _random_setup(names, transform):
    def setup(s):
        seed = _integer(s, "seed", 0, 2.0 ** 53)
        w, values = _vector_width(s, *names)
        for name in names:
            s.require(all(math.isfinite(x) for x in values[name]), f"{name} must be finite")
        derived = transform(s, values)
        return Setup(widths=(w,), dinit=_seed_states(seed, w), feedthrough=False, derived=derived)
    return setup


def _random_update(count):
    def update(ctx):
        d = ctx.d
        for j in range(ctx.width):
            base = ctx.do + 2 * j
            s, _ = _draws(d, base, count)
            d[base], d[base + 1] = float(s >> 32), float(s & _M32)
    return update


def _random_c(count, expression):
    def emit(cc):
        output, update = [], []
        for j in range(cc.width):
            base = cc.do + 2 * j
            output += ["{"] + ["    " + line for line in _c_draws(base, count)]
            output += [f"    {cc.y(j)} = {expression(cc, j)};", "}"]
            update += ["{"] + ["    " + line for line in _c_draws(base, count) + _c_store(base)] + ["}"]
        return CCode(output=output, update=update)
    return emit


def _normal_derived(s, values):
    s.require(all(x >= 0 for x in values["variance"]), "variance must not be negative")
    return {"means": values["mean"], "deviations": tuple(math.sqrt(x) for x in values["variance"])}


def _normal_out(ctx):
    means, deviations, d = ctx.p["means"], ctx.p["deviations"], ctx.d
    for j in range(ctx.width):
        _, (r1, r2) = _draws(d, ctx.do + 2 * j, 2)
        ctx.set(j, _pick(means, j) + _pick(deviations, j) * _normal(r1, r2))


register(BlockDef(
    make_spec("NormalNoise", "Generators", 0, 1, DISCRETE,
              "Normally distributed numbers (deterministic xorshift64* + Box-Muller, identical in C)",
              ("mean", "0", NUMERIC), ("variance", "1", NUMERIC), ("seed", "0", NUMBER)),
    setup=_random_setup(("mean", "variance"), _normal_derived), output=_normal_out, update=_random_update(2),
    emit_c=_random_c(2, lambda cc, j: f"{_lit(_pick(cc.p['means'], j))} + "
                                      f"{_lit(_pick(cc.p['deviations'], j))} * ({_C_NORMAL})"),
    states="discrete"))


def _uniform_derived(s, values):
    lows, highs = values["minimum"], values["maximum"]
    width = max(len(lows), len(highs))
    lows, highs = _spread(lows, width) if len(lows) == 1 else lows, _spread(highs, width) if len(highs) == 1 else highs
    s.require(all(a <= b for a, b in zip(lows, highs)), "minimum must not exceed maximum")
    return {"lows": lows, "ranges": tuple(b - a for a, b in zip(lows, highs))}


def _uniform_out(ctx):
    lows, ranges, d = ctx.p["lows"], ctx.p["ranges"], ctx.d
    for j in range(ctx.width):
        _, (r1,) = _draws(d, ctx.do + 2 * j, 1)
        ctx.set(j, _pick(lows, j) + _pick(ranges, j) * _uniform(r1))


register(BlockDef(
    make_spec("UniformNoise", "Generators", 0, 1, DISCRETE,
              "Uniformly distributed numbers in [minimum, maximum) (deterministic xorshift64*, identical in C)",
              ("minimum", "-1", NUMERIC), ("maximum", "1", NUMERIC), ("seed", "0", NUMBER)),
    setup=_random_setup(("minimum", "maximum"), _uniform_derived), output=_uniform_out,
    update=_random_update(1),
    emit_c=_random_c(1, lambda cc, j: f"{_lit(_pick(cc.p['lows'], j))} + {_lit(_pick(cc.p['ranges'], j))} * "
                                      f"((double)(r1 >> 11) * 0x1p-53)"),
    states="discrete"))


def _noise_derived(s, values):
    s.require(all(x >= 0 for x in values["power"]), "power must not be negative")
    period = _sample_param(s)
    return {"means": (0.0,), "deviations": tuple(math.sqrt(x / period) for x in values["power"])}


register(BlockDef(
    make_spec("WhiteNoise", "Generators", 0, 1, DISCRETE,
              "White noise of the given power spectral density held over the sample period: "
              "sqrt(power/Ts)*N(0,1); sample_time -1 uses the block sample time",
              ("power", "0.1", NUMERIC), ("sample_time", "-1", NUMBER), ("seed", "23341", NUMBER)),
    setup=_random_setup(("power",), _noise_derived), output=_normal_out, update=_random_update(2),
    emit_c=_random_c(2, lambda cc, j: f"0.0 + {_lit(_pick(cc.p['deviations'], j))} * ({_C_NORMAL})"),
    states="discrete"))


def _counter_setup(s):
    limit = _integer(s, "limit", 0, 2.0 ** 53)
    initial = _integer(s, "initial", 0, limit)
    return Setup(dinit=(float(initial),), feedthrough=False)


def _counter_update(ctx):
    x, limit = ctx.d[ctx.do], ctx.p["limit"]
    ctx.d[ctx.do] = x + 1.0 if x < limit else 0.0


register(BlockDef(
    make_spec("Counter", "Generators", 0, 1, DISCRETE, "Free-running counter 0, 1, .., limit, 0, .. (one per sample)",
              ("limit", "7", NUMBER), ("initial", "0", NUMBER)),
    setup=_counter_setup, output=lambda ctx: ctx.set(0, ctx.d[ctx.do]), update=_counter_update,
    emit_c=lambda cc: CCode(output=[f"{cc.y()} = {cc.x()};"],
                            update=[f"{cc.x()} = {cc.x()} < {_lit(cc.p['limit'])} ? {cc.x()} + 1.0 : 0.0;"]),
    states="discrete"))

register(BlockDef(
    make_spec("SampleClock", "Generators", 0, 1, DISCRETE, "Simulation time at the sample hits (held in between)"),
    setup=lambda s: Setup(feedthrough=False), output=lambda ctx: ctx.set(0, ctx.t),
    emit_c=lambda cc: CCode(output=[f"{cc.y()} = t;"]), states="discrete"))


# ---------------------------------------------------------------------------
# Math


def _polynomial_setup(s):
    coefficients = s.params["coefficients"]
    s.require(len(coefficients) >= 1, "coefficients must not be empty")
    return Setup(widths=(s.widths_in[0],))


def _polynomial_out(ctx):
    c = ctx.p["coefficients"]
    for j in range(ctx.width):
        u, y = ctx.u(0, j), c[0]
        for value in c[1:]:
            y = y * u + value
        ctx.set(j, y)


def _polynomial_c(cc, j):
    c = cc.p["coefficients"]
    lines = ["{", f"    const double u = {cc.u(0, j)};", f"    double y = {_lit(c[0])};"]
    lines += [f"    y = y * u + {_lit(value)};" for value in c[1:]]
    return lines + ["    (void)u;", f"    {cc.y(j)} = y;", "}"]


register(BlockDef(
    make_spec("Polynomial", "Arithmetic", 1, 1, INHERITED, "polyval(coefficients, u) (descending powers, Horner)",
              ("coefficients", "[1 0]", VECTOR)),
    setup=_polynomial_setup, output=_polynomial_out, emit_c=_per_element(_polynomial_c)))

_ROUNDING = {"floor": (c_floor, "floor"), "ceil": (c_ceil, "ceil"), "round": (c_round, "round"),
             "fix": (c_trunc, "trunc")}


def _rounding_out(ctx):
    function = _ROUNDING[ctx.p["function"]][0]
    for j in range(ctx.width):
        ctx.set(j, function(ctx.u(0, j)))


register(BlockDef(
    make_spec("Rounding", "Arithmetic", 1, 1, INHERITED, "floor, ceil, round (half away from zero) or fix (toward zero)",
              ("function", "floor", tuple(_ROUNDING))),
    setup=lambda s: Setup(widths=(s.widths_in[0],)), output=_rounding_out,
    emit_c=_per_element(lambda cc, j: [f"{cc.y(j)} = {_ROUNDING[cc.p['function']][1]}({cc.u(0, j)});"])))


def _minus_out(ctx):
    for j in range(ctx.width):
        ctx.set(j, -ctx.u(0, j))


register(BlockDef(
    make_spec("Negate", "Arithmetic", 1, 1, INHERITED, "-u"),
    setup=lambda s: Setup(widths=(s.widths_in[0],)), output=_minus_out,
    emit_c=_per_element(lambda cc, j: [f"{cc.y(j)} = -{cc.u(0, j)};"])))


# -- Expression: safe expression parser ----------------------------------------------------------------------------

_FCN_TOKEN = re.compile(r"\s*(?:(?P<num>(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
                        r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<op>==|~=|!=|<=|>=|&&|\|\||[-+*/^()<>,~!]))")
_FCN_COMPARE = ("==", "~=", "!=", "<", "<=", ">", ">=")
_FCN_MAX_LENGTH, _FCN_MAX_NESTING, _FCN_MAX_TREE = 2000, 32, 200


class ExpressionError(ValueError):
    pass


def _tokenize(text: str) -> list[tuple[str, str]]:
    if len(text) > _FCN_MAX_LENGTH:
        raise ExpressionError(f"expression longer than {_FCN_MAX_LENGTH} characters")
    tokens, position = [], 0
    text = text.rstrip()
    while position < len(text):
        match = _FCN_TOKEN.match(text, position)
        if not match or match.end() == position:
            raise ExpressionError(f"unexpected character {text[position:].lstrip()[:1]!r} at position {position + 1}")
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


class _FcnParser:
    """Recursive descent, precedence: || < && < comparison < + - < * / < unary - + ~ < ^ (left assoc)."""

    def __init__(self, text: str):
        self.tokens, self.position, self.depth = _tokenize(text), 0, 0

    def peek(self) -> str | None:
        return self.tokens[self.position][1] if self.position < len(self.tokens) else None

    def take(self, expected: str | None = None) -> tuple[str, str]:
        if self.position >= len(self.tokens):
            raise ExpressionError("unexpected end of expression" + (f", expected {expected!r}" if expected else ""))
        token = self.tokens[self.position]
        if expected is not None and token[1] != expected:
            raise ExpressionError(f"expected {expected!r}, got {token[1]!r}")
        self.position += 1
        return token

    def parse(self):
        if not self.tokens:
            raise ExpressionError("empty expression")
        node = self.expression()
        if self.position != len(self.tokens):
            raise ExpressionError(f"unexpected {self.tokens[self.position][1]!r}")
        return node

    def nested(self, method):
        self.depth += 1
        if self.depth > _FCN_MAX_NESTING:
            raise ExpressionError("expression nested too deeply")
        try:
            return method()
        finally:
            self.depth -= 1

    def expression(self):
        return self.nested(self.logical_or)

    def binary_level(self, operators, operand):
        node = operand()
        while self.peek() in operators:
            op = self.take()[1]
            node = ("bin", "~=" if op == "!=" else op, node, operand())
        return node

    def logical_or(self):
        return self.binary_level(("||",), self.logical_and)

    def logical_and(self):
        return self.binary_level(("&&",), self.comparison)

    def comparison(self):
        return self.binary_level(_FCN_COMPARE, self.additive)

    def additive(self):
        return self.binary_level(("+", "-"), self.multiplicative)

    def multiplicative(self):
        return self.binary_level(("*", "/"), self.unary)

    def unary(self):
        op = self.peek()
        if op in ("-", "+", "~", "!"):
            self.take()
            operand = self.nested(self.unary)
            return operand if op == "+" else ("neg" if op == "-" else "not", operand)
        return self.power()

    def power(self):
        node = self.primary()
        while self.peek() == "^":
            self.take()
            node = ("bin", "^", node, self.nested(self.power_operand))
        return node

    def power_operand(self):
        op = self.peek()
        if op in ("-", "+"):
            self.take()
            operand = self.nested(self.power_operand)
            return operand if op == "+" else ("neg", operand)
        return self.primary()

    def primary(self):
        kind, text = self.take()
        if kind == "num":
            value = float(text)
            if not math.isfinite(value):
                raise ExpressionError(f"number {text!r} overflows")
            return ("num", value)
        if kind == "op":
            if text != "(":
                raise ExpressionError(f"unexpected {text!r}")
            node = self.expression()
            self.take(")")
            return node
        if text == "u":
            if self.peek() == "(":
                self.take()
                kind, index = self.take()
                if kind != "num" or not re.fullmatch(r"[0-9]+", index) or int(index) < 1:
                    raise ExpressionError(f"u(i) needs a positive integer index, got {index!r}")
                self.take(")")
                return ("u", int(index) - 1)
            return ("u", 0)
        if text == "t":
            return ("t",)
        if text in ("pi", "e") and self.peek() != "(":
            return ("num", math.pi if text == "pi" else math.e)
        if text in _UNARY_PY or text in _BINARY_PY:
            self.take("(")
            args = [self.expression()]
            while self.peek() == ",":
                self.take()
                args.append(self.expression())
            self.take(")")
            needed = 1 if text in _UNARY_PY else 2
            if len(args) != needed:
                raise ExpressionError(f"{text} takes {needed} argument{'s' if needed > 1 else ''}, got {len(args)}")
            return ("call", text, *args)
        raise ExpressionError(f"unknown name {text!r} (use u, u(i), t, pi, e or a supported function)")


def _tree_depth(node) -> int:
    depth, stack = 0, [(node, 1)]
    while stack:
        item, level = stack.pop()
        depth = max(depth, level)
        stack += [(child, level + 1) for child in item[1:] if isinstance(child, tuple)]
    return depth


def parse_fcn(text: str):
    """Parse a Expression expression into a syntax tree; raises ExpressionError with a message on invalid input."""
    if not isinstance(text, str):
        raise ExpressionError("expression must be text")
    try:
        tree = _FcnParser(text).parse()
    except RecursionError:
        raise ExpressionError("expression nested too deeply") from None
    if _tree_depth(tree) > _FCN_MAX_TREE:
        raise ExpressionError(f"expression has more than {_FCN_MAX_TREE} nested operations")
    return tree


def _fcn_inputs(node, found=None) -> set[int]:
    found = set() if found is None else found
    if node[0] == "u":
        found.add(node[1])
    for child in node[1:]:
        if isinstance(child, tuple):
            _fcn_inputs(child, found)
    return found


_FCN_PY_BINARY = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": div, "^": c_pow,
                  "&&": lambda a, b: 1.0 if a != 0 and b != 0 else 0.0,
                  "||": lambda a, b: 1.0 if a != 0 or b != 0 else 0.0}
_FCN_PY_BINARY.update({op: (lambda relation: lambda a, b: 1.0 if relation(a, b) else 0.0)(_RELATIONS[op])
                       for op in _RELATION_NAMES})


def _fcn_eval(node, ctx) -> float:
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "u":
        return ctx.u(0, node[1])
    if kind == "t":
        return ctx.t
    if kind == "neg":
        return -_fcn_eval(node[1], ctx)
    if kind == "not":
        return 1.0 if _fcn_eval(node[1], ctx) == 0 else 0.0
    if kind == "bin":
        return _FCN_PY_BINARY[node[1]](_fcn_eval(node[2], ctx), _fcn_eval(node[3], ctx))
    if len(node) == 3:
        return _UNARY_PY[node[1]](_fcn_eval(node[2], ctx))
    return _BINARY_PY[node[1]](_fcn_eval(node[2], ctx), _fcn_eval(node[3], ctx))


def _fcn_c(node, cc, temps: _Temps) -> str:
    """C expression of node; operations get a temporary each (statements in temps.lines)."""
    kind = node[0]
    if kind == "num":
        return _lit(node[1])
    if kind == "u":
        return cc.u(0, node[1])
    if kind == "t":
        return "t"
    q = None
    if kind == "neg":
        operand = _fcn_c(node[1], cc, temps)
        q = temps.new()
        temps.lines.append(f"{q} = -{operand};")
    elif kind == "not":
        operand = _fcn_c(node[1], cc, temps)
        q = temps.new()
        temps.lines.append(f"{q} = {operand} == 0 ? 1.0 : 0.0;")
    elif kind == "bin":
        op, a, b = node[1], _fcn_c(node[2], cc, temps), _fcn_c(node[3], cc, temps)
        q = temps.new()
        if op in ("+", "-", "*", "/"):
            temps.lines.append(f"{q} = {a} {op} {b};")
        elif op == "^":
            temps.lines.append(f"{q} = pow({a}, {b});")
        elif op in ("&&", "||"):
            temps.lines.append(f"{q} = ({a} != 0 {op} {b} != 0) ? 1.0 : 0.0;")
        else:
            temps.lines.append(f"{q} = {a} {_C_RELATIONS[op]} {b} ? 1.0 : 0.0;")
    elif len(node) == 3:
        operand = _fcn_c(node[2], cc, temps)
        q = temps.new()
        temps.lines.append(f"{q} = {_c_unary(node[1], operand)};")
    else:
        a, b = _fcn_c(node[2], cc, temps), _fcn_c(node[3], cc, temps)
        q = _c_binary(temps, node[1], a, b)
    return q


def _fcn_setup(s):
    try:
        tree = parse_fcn(s.params["expression"])
    except ExpressionError as error:
        raise s.error(f"invalid expression: {error}") from None
    width = s.widths_in[0]
    used = _fcn_inputs(tree)
    s.require(not used or max(used) < width,
              f"expression uses u({max(used) + 1 if used else 0}) but the input has width {width}")
    return Setup(derived={"tree": tree})


def _fcn_emit(cc):
    temps = _Temps()
    result = _fcn_c(cc.p["tree"], cc, temps)
    declarations = temps.declarations()
    if not declarations:
        return CCode(output=[f"{cc.y()} = {result};"])
    return CCode(output=["{"] + ["    " + line for line in declarations + temps.lines]
                 + [f"    {cc.y()} = {result};", "}"])


register(BlockDef(
    make_spec("Expression", "Arithmetic", 1, 1, INHERITED,
              "Scalar expression of u (= u(1)), u(i), t with + - * / ^, comparisons, && || ~, pi, e and "
              "exp log log10 sqrt square reciprocal sin cos tan asin acos atan sinh cosh tanh abs floor ceil round "
              "fix sign, atan2 pow min max mod rem hypot",
              ("expression", "sin(u(1)) + t", EXPRESSION)),
    setup=_fcn_setup, output=lambda ctx: ctx.set(0, _fcn_eval(ctx.p["tree"], ctx)), emit_c=_fcn_emit,
    validators={"expression": parse_fcn}))


def _dot_setup(s):
    s.broadcast()
    return Setup()


def _dot_out(ctx):
    w = max(ctx.win)
    y = 0.0
    for j in range(w):
        y = y + ctx.u(0, j) * ctx.u(1, j)
    ctx.set(0, y)


def _dot_c(cc):
    w = max(cc.win)
    lines = ["{", "    double y = 0.0;"]
    lines += [f"    y = y + {cc.u(0, j)} * {cc.u(1, j)};" for j in range(w)]
    return CCode(output=lines + [f"    {cc.y()} = y;", "}"])


register(BlockDef(
    make_spec("DotProduct", "Arithmetic", 2, 1, INHERITED, "sum(u1 .* u2) (a width-1 input expands)"),
    setup=_dot_setup, output=_dot_out, emit_c=_dot_c))


def _sqrt_out(ctx):
    signed = ctx.p["mode"] == "signed"
    for j in range(ctx.width):
        u = ctx.u(0, j)
        ctx.set(j, -_SQRT(-u) if signed and u < 0 else _SQRT(u))


def _sqrt_c(cc, j):
    u, y = cc.u(0, j), cc.y(j)
    if cc.p["mode"] == "signed":
        return [f"{y} = {u} < 0 ? -sqrt(-{u}) : sqrt({u});"]
    return [f"{y} = sqrt({u});"]


register(BlockDef(
    make_spec("Sqrt", "Arithmetic", 1, 1, INHERITED, "sqrt(u); signed: sign(u)*sqrt(|u|)",
              ("mode", "sqrt", ("sqrt", "signed"))),
    setup=lambda s: Setup(widths=(s.widths_in[0],)), output=_sqrt_out, emit_c=_per_element(_sqrt_c)))


def _math2_out(ctx):
    function = _BINARY_PY[ctx.p["function"]]
    for j in range(ctx.width):
        ctx.set(j, function(ctx.u(0, j), ctx.u(1, j)))


def _math2_c(cc, j):
    temps = _Temps()
    result = _c_binary(temps, cc.p["function"], "a", "b")
    return (["{", f"    const double a = {cc.u(0, j)};", f"    const double b = {cc.u(1, j)};"]
            + ["    " + line for line in temps.declarations() + temps.lines] + [f"    {cc.y(j)} = {result};", "}"])


register(BlockDef(
    make_spec("BinaryFunction", "Arithmetic", 2, 1, INHERITED,
              "Two-input function of u1, u2: pow, mod (floored, sign of u2), rem (fmod), hypot, atan2, min, max",
              ("function", "pow", ("pow", "mod", "rem", "hypot", "atan2", "min", "max"))),
    setup=lambda s: Setup(widths=(s.broadcast(),)), output=_math2_out, emit_c=_per_element(_math2_c)))


# ---------------------------------------------------------------------------
# Lookup tables


def _check_breakpoints(s, name: str, values, minimum: int = 1) -> None:
    s.require(len(values) >= minimum, f"{name} needs at least {minimum} element{'s' if minimum > 1 else ''}")
    s.require(all(math.isfinite(x) for x in values), f"{name} must be finite")
    s.require(all(b > a for a, b in zip(values, values[1:])), f"{name} must be strictly increasing")


def _lookup1_setup(s):
    p = s.params
    bp, table = p["breakpoints"], p["table"]
    _check_breakpoints(s, "breakpoints", bp)
    s.require(len(table) == len(bp), f"table has {len(table)} elements, breakpoints {len(bp)}")
    s.require(all(math.isfinite(x) for x in table), "table must be finite")
    w = s.widths_in[0]
    if p["method"] == "linear" or len(bp) == 1:
        zc = 0
    else:
        zc = w * (len(bp) - 1 if p["method"] == "nearest" else len(bp))
    midpoints = tuple(bp[i] + (bp[i + 1] - bp[i]) * 0.5 for i in range(len(bp) - 1))
    return Setup(widths=(w,), derived={"midpoints": midpoints}, zero_crossings=zc)


def _lookup1(p, u: float) -> float:
    bp, table, method = p["breakpoints"], p["table"], p["method"]
    n = len(bp)
    if n == 1:
        return table[0]
    if method != "linear" or p["extrapolation"] == "clip":
        if u <= bp[0]:
            return table[0]
        if u >= bp[n - 1]:
            return table[n - 1]
    i = 0
    while i < n - 2 and u >= bp[i + 1]:
        i += 1
    if method == "linear":
        return table[i] + (table[i + 1] - table[i]) * ((u - bp[i]) / (bp[i + 1] - bp[i]))
    if method == "nearest":
        return table[i] if u - bp[i] < bp[i + 1] - u else table[i + 1]
    if method == "below":
        return table[i]
    return table[i + 1] if u > bp[i] else table[i]


def _lookup1_out(ctx):
    for j in range(ctx.width):
        ctx.set(j, _lookup1(ctx.p, ctx.u(0, j)))


def _lookup1_c(cc):
    p = cc.p
    bp, table, method = p["breakpoints"], p["table"], p["method"]
    n = len(bp)
    if n == 1:
        return CCode(output=[f"{cc.y(j)} = {_lit(table[0])};" for j in range(cc.width)])
    formula = {"linear": "y = T[i] + (T[i + 1] - T[i]) * ((u - B[i]) / (B[i + 1] - B[i]));",
               "nearest": "y = u - B[i] < B[i + 1] - u ? T[i] : T[i + 1];",
               "below": "y = T[i];",
               "above": "y = u > B[i] ? T[i + 1] : T[i];"}[method]
    clip = method != "linear" or p["extrapolation"] == "clip"
    lines = ["{", "    " + _array("B", bp), "    " + _array("T", table)]
    for j in range(cc.width):
        lines += ["    {", f"        const double u = {cc.u(0, j)};", "        double y;", "        int i = 0;"]
        body = [f"while (i < {n - 2} && u >= B[i + 1]) ++i;", formula]
        if clip:
            lines += ["        if (u <= B[0]) y = T[0];", f"        else if (u >= B[{n - 1}]) y = T[{n - 1}];",
                      "        else {"] + ["            " + line for line in body] + ["        }"]
        else:
            lines += ["        " + line for line in body]
        lines += [f"        {cc.y(j)} = y;", "    }"]
    return CCode(output=lines + ["}"])


def _lookup1_zc(ctx):
    p = ctx.p
    points = p["midpoints"] if p["method"] == "nearest" else p["breakpoints"]
    return [ctx.u(0, j) - point for j in range(ctx.width) for point in points]


register(BlockDef(
    make_spec("Lookup1D", "Tables", 1, 1, INHERITED,
              "1-D lookup table: method linear, nearest, below or above; extrapolation clip or linear (linear only)",
              ("breakpoints", "[-1 0 1]", VECTOR), ("table", "[-1 0 1]", VECTOR),
              ("method", "linear", ("linear", "nearest", "below", "above")),
              ("extrapolation", "clip", ("clip", "linear"))),
    setup=_lookup1_setup, output=_lookup1_out, emit_c=_lookup1_c, zero_crossings=_lookup1_zc))


def _lookup2_setup(s):
    p = s.params
    rows, cols, table = p["row_breakpoints"], p["column_breakpoints"], p["table"]
    _check_breakpoints(s, "row_breakpoints", rows, 2)
    _check_breakpoints(s, "column_breakpoints", cols, 2)
    s.require(len(table) == len(rows) and all(len(row) == len(cols) for row in table),
              f"table must be {len(rows)}x{len(cols)} (row_breakpoints x column_breakpoints)")
    s.require(all(math.isfinite(x) for row in table for x in row), "table must be finite")
    return Setup(widths=(s.broadcast(),), derived={"flat_table": tuple(x for row in table for x in row)})


def _segment(bp, x: float) -> int:
    i, n = 0, len(bp)
    while i < n - 2 and x >= bp[i + 1]:
        i += 1
    return i


def _lookup2(p, x1: float, x2: float) -> float:
    rows, cols, table = p["row_breakpoints"], p["column_breakpoints"], p["table"]
    nr, nc = len(rows), len(cols)
    if p["method"] == "nearest":
        i, j = _segment(rows, x1), _segment(cols, x2)
        i = i if x1 - rows[i] < rows[i + 1] - x1 else i + 1
        j = j if x2 - cols[j] < cols[j + 1] - x2 else j + 1
        return table[i][j]
    if p["extrapolation"] == "clip":
        x1 = rows[0] if x1 < rows[0] else (rows[nr - 1] if x1 > rows[nr - 1] else x1)
        x2 = cols[0] if x2 < cols[0] else (cols[nc - 1] if x2 > cols[nc - 1] else x2)
    i, j = _segment(rows, x1), _segment(cols, x2)
    fr = (x1 - rows[i]) / (rows[i + 1] - rows[i])
    fc = (x2 - cols[j]) / (cols[j + 1] - cols[j])
    y0 = table[i][j] + (table[i][j + 1] - table[i][j]) * fc
    y1 = table[i + 1][j] + (table[i + 1][j + 1] - table[i + 1][j]) * fc
    return y0 + (y1 - y0) * fr


def _lookup2_out(ctx):
    for j in range(ctx.width):
        ctx.set(j, _lookup2(ctx.p, ctx.u(0, j), ctx.u(1, j)))


def _lookup2_c(cc):
    p = cc.p
    rows, cols = p["row_breakpoints"], p["column_breakpoints"]
    nr, nc = len(rows), len(cols)
    lines = ["{", "    " + _array("R", rows), "    " + _array("K", cols), "    " + _array("T", p["flat_table"])]
    for e in range(cc.width):
        lines += ["    {", f"        double x1 = {cc.u(0, e)};", f"        double x2 = {cc.u(1, e)};",
                  "        int i = 0, j = 0;"]
        if p["method"] == "nearest":
            lines += [f"        while (i < {nr - 2} && x1 >= R[i + 1]) ++i;",
                      f"        while (j < {nc - 2} && x2 >= K[j + 1]) ++j;",
                      "        if (!(x1 - R[i] < R[i + 1] - x1)) ++i;",
                      "        if (!(x2 - K[j] < K[j + 1] - x2)) ++j;",
                      f"        {cc.y(e)} = T[i * {nc} + j];", "    }"]
            continue
        if p["extrapolation"] == "clip":
            lines += [f"        x1 = x1 < R[0] ? R[0] : (x1 > R[{nr - 1}] ? R[{nr - 1}] : x1);",
                      f"        x2 = x2 < K[0] ? K[0] : (x2 > K[{nc - 1}] ? K[{nc - 1}] : x2);"]
        lines += [f"        while (i < {nr - 2} && x1 >= R[i + 1]) ++i;",
                  f"        while (j < {nc - 2} && x2 >= K[j + 1]) ++j;",
                  "        {",
                  "            const double fr = (x1 - R[i]) / (R[i + 1] - R[i]);",
                  "            const double fc = (x2 - K[j]) / (K[j + 1] - K[j]);",
                  f"            const double y0 = T[i * {nc} + j] + (T[i * {nc} + j + 1] - T[i * {nc} + j]) * fc;",
                  f"            const double y1 = T[(i + 1) * {nc} + j] + (T[(i + 1) * {nc} + j + 1] - "
                  f"T[(i + 1) * {nc} + j]) * fc;",
                  f"            {cc.y(e)} = y0 + (y1 - y0) * fr;", "        }", "    }"]
    return CCode(output=lines + ["}"])


register(BlockDef(
    make_spec("Lookup2D", "Tables", 2, 1, INHERITED,
              "2-D lookup table: u1 indexes rows, u2 columns; method linear (bilinear) or nearest; "
              "extrapolation clip or linear",
              ("row_breakpoints", "[0 1]", VECTOR), ("column_breakpoints", "[0 1]", VECTOR),
              ("table", "[0 1; 1 2]", MATRIX), ("method", "linear", ("linear", "nearest")),
              ("extrapolation", "clip", ("clip", "linear"))),
    setup=_lookup2_setup, output=_lookup2_out, emit_c=_lookup2_c))


# ---------------------------------------------------------------------------
# Nonlinear


def _quantizer_setup(s):
    q = s.params["interval"]
    s.require(q > 0 and math.isfinite(q), "interval must be positive")
    return Setup(widths=(s.widths_in[0],))


def _quantizer_out(ctx):
    q = ctx.p["interval"]
    for j in range(ctx.width):
        ctx.set(j, q * c_round(ctx.u(0, j) / q))


register(BlockDef(
    make_spec("Quantizer", "Nonlinearities", 1, 1, INHERITED, "interval*round(u/interval)", ("interval", "0.5", NUMBER)),
    setup=_quantizer_setup, output=_quantizer_out,
    emit_c=_per_element(lambda cc, j: [
        f"{cc.y(j)} = {_lit(cc.p['interval'])} * round({cc.u(0, j)} / {_lit(cc.p['interval'])});"])))


def _backlash_setup(s):
    p = s.params
    _finite(s, "width")
    s.require(p["width"] >= 0, "width must not be negative")
    w = s.widths_in[0]
    initial = _spread(_vector_param(s, "initial", w), w)
    return Setup(widths=(w,), dinit=initial, output_init=initial, derived={"half": p["width"] * 0.5},
                 zero_crossings=2 * w)


def _backlash_value(half: float, x: float, u: float) -> float:
    return u - half if u > x + half else (u + half if u < x - half else x)


def _backlash_out(ctx):
    half, d, o = ctx.p["half"], ctx.d, ctx.do
    for j in range(ctx.width):
        ctx.set(j, _backlash_value(half, d[o + j], ctx.u(0, j)))


def _backlash_update(ctx):
    d, o = ctx.d, ctx.do
    for j in range(ctx.width):
        d[o + j] = ctx.v[ctx.out[0] + j]


def _backlash_c(cc):
    half = _lit(cc.p["half"])
    output = []
    for j in range(cc.width):
        output += ["{", f"    const double u = {cc.u(0, j)};", f"    const double x = {cc.x(j)};",
                   f"    {cc.y(j)} = u > x + {half} ? u - {half} : (u < x - {half} ? u + {half} : x);", "}"]
    return CCode(output=output, update=[f"{cc.x(j)} = {cc.y(j)};" for j in range(cc.width)])


register(BlockDef(
    make_spec("Backlash", "Nonlinearities", 1, 1, INHERITED,
              "Play of total width: the output follows u only after u moved width/2 past it",
              ("width", "1", NUMBER), ("initial", "0", NUMERIC)),
    setup=_backlash_setup, output=_backlash_out, update=_backlash_update, emit_c=_backlash_c,
    zero_crossings=lambda ctx: [value for j in range(ctx.width) for value in (
        ctx.u(0, j) - (ctx.d[ctx.do + j] + ctx.p["half"]), ctx.u(0, j) - (ctx.d[ctx.do + j] - ctx.p["half"]))]))


def _friction_setup(s):
    w, values = _vector_width(s, "offset", "gain")
    return Setup(widths=(w,), derived={"offsets": values["offset"], "gains": values["gain"]}, zero_crossings=w)


def _friction_out(ctx):
    offsets, gains = ctx.p["offsets"], ctx.p["gains"]
    for j in range(ctx.width):
        u = ctx.u(0, j)
        ctx.set(j, c_sign(u) * (_pick(gains, j) * abs(u) + _pick(offsets, j)))


def _friction_c(cc, j):
    gain, offset = _lit(_pick(cc.p["gains"], j)), _lit(_pick(cc.p["offsets"], j))
    return ["{", f"    const double u = {cc.u(0, j)};",
            f"    {cc.y(j)} = (u > 0 ? 1.0 : (u < 0 ? -1.0 : u)) * ({gain} * fabs(u) + {offset});", "}"]


register(BlockDef(
    make_spec("Friction", "Nonlinearities", 1, 1, INHERITED, "sign(u)*(gain*|u| + offset)",
              ("offset", "1", NUMERIC), ("gain", "1", NUMERIC)),
    setup=_friction_setup, output=_friction_out, emit_c=_per_element(_friction_c),
    zero_crossings=lambda ctx: [ctx.u(0, j) for j in range(ctx.width)]))


def _wrap_out(ctx):
    threshold = ctx.p["threshold"]
    for j in range(ctx.width):
        u = ctx.u(0, j)
        ctx.set(j, 0.0 if u > threshold else u)


register(BlockDef(
    make_spec("ZeroAbove", "Nonlinearities", 1, 1, INHERITED, "0 if u > threshold, else u", ("threshold", "255", NUMBER)),
    setup=lambda s: Setup(widths=(s.widths_in[0],), zero_crossings=s.widths_in[0]), output=_wrap_out,
    emit_c=_per_element(lambda cc, j: [
        f"{cc.y(j)} = {cc.u(0, j)} > {_lit(cc.p['threshold'])} ? 0.0 : {cc.u(0, j)};"]),
    zero_crossings=lambda ctx: [ctx.u(0, j) - ctx.p["threshold"] for j in range(ctx.width)]))

_DIRECTIONS = ("rising", "falling", "either")


def _crossing_hit(direction: str, prev: float, s: float) -> bool:
    rising = prev < 0 and s >= 0
    falling = prev > 0 and s <= 0
    return rising if direction == "rising" else (falling if direction == "falling" else rising or falling)


def _c_crossing(direction: str) -> str:
    rising, falling = "(prev < 0 && s >= 0)", "(prev > 0 && s <= 0)"
    return {"rising": rising, "falling": falling, "either": f"({rising} || {falling})"}[direction]


def _hit_setup(s):
    w = s.widths_in[0]
    return Setup(widths=(w,), dinit=(0.0,) * (w + 1), zero_crossings=w)


def _hit_out(ctx):
    p, d, o, w = ctx.p, ctx.d, ctx.do, ctx.width
    offset, started = p["offset"], d[o + w] != 0
    for j in range(w):
        s = ctx.u(0, j) - offset
        ctx.set(j, 1.0 if started and _crossing_hit(p["direction"], d[o + j], s) else 0.0)


def _hit_update(ctx):
    d, o, w, offset = ctx.d, ctx.do, ctx.width, ctx.p["offset"]
    for j in range(w):
        d[o + j] = ctx.u(0, j) - offset
    d[o + w] = 1.0


def _hit_c(cc):
    w, offset = cc.width, _lit(cc.p["offset"])
    output = []
    for j in range(w):
        output += ["{", f"    const double s = {cc.u(0, j)} - {offset};", f"    const double prev = {cc.x(j)};",
                   f"    {cc.y(j)} = {cc.x(w)} != 0 && {_c_crossing(cc.p['direction'])} ? 1.0 : 0.0;", "}"]
    update = [f"{cc.x(j)} = {cc.u(0, j)} - {offset};" for j in range(w)] + [f"{cc.x(w)} = 1.0;"]
    return CCode(output=output, update=update)


register(BlockDef(
    make_spec("CrossingDetector", "Nonlinearities", 1, 1, INHERITED,
              "1 at the step where u reaches or crosses offset in the given direction (from strictly below/above "
              "at the previous step)",
              ("offset", "0", NUMBER), ("direction", "either", _DIRECTIONS)),
    setup=_hit_setup, output=_hit_out, update=_hit_update, emit_c=_hit_c,
    zero_crossings=lambda ctx: [ctx.u(0, j) - ctx.p["offset"] for j in range(ctx.width)]))


def _transition_setup(s):
    w = s.widths_in[0]
    return Setup(widths=(w,), output_init=_spread(_vector_param(s, "initial", w), w))


register(BlockDef(
    make_spec("RateChange", "Wiring", 1, 1, INHERITED,
              "Copies u at its own sample time and holds it in between (output before the first hit: initial)",
              ("initial", "0", NUMERIC)),
    setup=_transition_setup, output=_copy_out, emit_c=_copy_c))


# ---------------------------------------------------------------------------
# Logic


def _compare_setup(s):
    w, values = _vector_width(s, "constant")
    return Setup(widths=(w,), derived={"constants": values["constant"]}, zero_crossings=w)


def _compare_out(ctx):
    relation, constants = _RELATIONS[ctx.p["operator"]], ctx.p["constants"]
    for j in range(ctx.width):
        ctx.set(j, 1.0 if relation(ctx.u(0, j), _pick(constants, j)) else 0.0)


register(BlockDef(
    make_spec("ThresholdCompare", "Comparisons", 1, 1, INHERITED, "1.0 if u <op> constant else 0.0",
              ("operator", "<=", _RELATION_NAMES), ("constant", "3", NUMERIC)),
    setup=_compare_setup, output=_compare_out,
    emit_c=_per_element(lambda cc, j: [
        f"{cc.y(j)} = {cc.u(0, j)} {_C_RELATIONS[cc.p['operator']]} {_lit(_pick(cc.p['constants'], j))} ? 1.0 : 0.0;"]),
    zero_crossings=lambda ctx: [ctx.u(0, j) - _pick(ctx.p["constants"], j) for j in range(ctx.width)]))


def _zero_out(ctx):
    relation = _RELATIONS[ctx.p["operator"]]
    for j in range(ctx.width):
        ctx.set(j, 1.0 if relation(ctx.u(0, j), 0.0) else 0.0)


register(BlockDef(
    make_spec("ZeroCompare", "Comparisons", 1, 1, INHERITED, "1.0 if u <op> 0 else 0.0",
              ("operator", ">=", _RELATION_NAMES)),
    setup=lambda s: Setup(widths=(s.widths_in[0],), zero_crossings=s.widths_in[0]), output=_zero_out,
    emit_c=_per_element(lambda cc, j: [
        f"{cc.y(j)} = {cc.u(0, j)} {_C_RELATIONS[cc.p['operator']]} 0.0 ? 1.0 : 0.0;"]),
    zero_crossings=lambda ctx: ctx.inputs(0)))

_EDGES = {"RisingEdge": ("u != 0 and prev == 0", lambda u, prev: u != 0 and prev == 0, "u != 0 && prev == 0"),
          "FallingEdge": ("u == 0 and prev != 0", lambda u, prev: u == 0 and prev != 0, "u == 0 && prev != 0"),
          "ChangeDetector": ("u ~= prev", lambda u, prev: u != prev, "u != prev")}


def _edge_setup(s):
    w = s.widths_in[0]
    return Setup(widths=(w,), dinit=_spread(_vector_param(s, "initial", w), w))


def _edge_block(kind: str):
    test = _EDGES[kind][1]

    def output(ctx):
        d, o = ctx.d, ctx.do
        for j in range(ctx.width):
            ctx.set(j, 1.0 if test(ctx.u(0, j), d[o + j]) else 0.0)

    def update(ctx):
        d, o = ctx.d, ctx.do
        for j in range(ctx.width):
            d[o + j] = ctx.u(0, j)

    def emit(cc):
        output_lines = []
        for j in range(cc.width):
            output_lines += ["{", f"    const double u = {cc.u(0, j)};", f"    const double prev = {cc.x(j)};",
                             f"    {cc.y(j)} = {_EDGES[kind][2]} ? 1.0 : 0.0;", "}"]
        return CCode(output=output_lines, update=[f"{cc.x(j)} = {cc.u(0, j)};" for j in range(cc.width)])
    return output, update, emit


for _kind, _description in (("RisingEdge", "1.0 when u becomes nonzero (previous input zero)"),
                            ("FallingEdge", "1.0 when u becomes zero (previous input nonzero)"),
                            ("ChangeDetector", "1.0 when u differs from the previous input")):
    _output, _update, _emit = _edge_block(_kind)
    register(BlockDef(
        make_spec(_kind, "Comparisons", 1, 1, INHERITED, _description + "; initial is the previous input at the start",
                  ("initial", "0", NUMERIC)),
        setup=_edge_setup, output=_output, update=_update, emit_c=_emit))


def _interval_setup(s):
    s.require(s.params["lower"] <= s.params["upper"], "lower must not exceed upper")
    w = s.widths_in[0]
    return Setup(widths=(w,), zero_crossings=2 * w)


def _interval_out(ctx):
    p = ctx.p
    lower, upper = p["lower"], p["upper"]
    low_closed, up_closed = p["lower_closed"] == "on", p["upper_closed"] == "on"
    for j in range(ctx.width):
        u = ctx.u(0, j)
        inside = (u >= lower if low_closed else u > lower) and (u <= upper if up_closed else u < upper)
        ctx.set(j, 1.0 if inside else 0.0)


def _interval_c(cc, j):
    p, u = cc.p, cc.u(0, j)
    low = f"{u} {'>=' if p['lower_closed'] == 'on' else '>'} {_lit(p['lower'])}"
    up = f"{u} {'<=' if p['upper_closed'] == 'on' else '<'} {_lit(p['upper'])}"
    return [f"{cc.y(j)} = ({low} && {up}) ? 1.0 : 0.0;"]


register(BlockDef(
    make_spec("RangeCheck", "Comparisons", 1, 1, INHERITED, "1.0 if lower <(=) u <(=) upper else 0.0",
              ("lower", "-1", NUMBER), ("upper", "1", NUMBER), ("lower_closed", "on", _ON_OFF),
              ("upper_closed", "on", _ON_OFF)),
    setup=_interval_setup, output=_interval_out, emit_c=_per_element(_interval_c),
    zero_crossings=lambda ctx: [value for j in range(ctx.width)
                                for value in (ctx.u(0, j) - ctx.p["lower"], ctx.u(0, j) - ctx.p["upper"])]))


def _logic_table_setup(s):
    table, n = s.params["table"], s.widths_in[0]
    s.require(n <= 16, f"input width {n} exceeds 16")
    s.require(len(table) == 2 ** n, f"table needs 2^{n} = {2 ** n} rows for an input of width {n}, got {len(table)}")
    s.require(all(math.isfinite(x) for row in table for x in row), "table must be finite")
    return Setup(widths=(len(table[0]),), derived={"flat_table": tuple(x for row in table for x in row)})


def _logic_table_out(ctx):
    table = ctx.p["table"]
    index = 0
    for j in range(ctx.win[0]):
        index = index * 2 + (1 if ctx.u(0, j) != 0 else 0)
    for j, value in enumerate(table[index]):
        ctx.set(j, value)


def _logic_table_c(cc):
    m = cc.width
    lines = ["{", "    " + _array("T", cc.p["flat_table"]), "    int index = 0;"]
    lines += [f"    index = index * 2 + ({cc.u(0, j)} != 0);" for j in range(cc.win[0])]
    lines += [f"    {cc.y(j)} = T[index * {m} + {j}];" for j in range(m)]
    return CCode(output=lines + ["}"])


register(BlockDef(
    make_spec("TruthTable", "Comparisons", 1, 1, INHERITED,
              "Truth table: row index from the input elements (!= 0, first element most significant); "
              "outputs that row",
              ("table", "[0; 0; 0; 1]", MATRIX)),
    setup=_logic_table_setup, output=_logic_table_out, emit_c=_logic_table_c))


# ---------------------------------------------------------------------------
# Continuous and discrete PID


def _pid_common(s, discrete: bool) -> dict:
    p = s.params
    _finite(s, "P", "I", "D", "N")
    s.require(p["N"] >= 0, "N must not be negative")
    s.require(p["lower"] <= p["upper"], "lower must not exceed upper")
    ideal = p["form"] == "ideal"
    return {"ideal": ideal, "gi": p["P"] * p["I"] if ideal else p["I"]}


def _pid_initial(s, w: int) -> tuple[float, ...]:
    values = (_spread(_vector_param(s, "initial_integrator", w), w)
              + _spread(_vector_param(s, "initial_filter", w), w))
    s.require(all(math.isfinite(x) for x in values), "initial states must be finite")
    return values


def _pid_setup(s):
    p, w = s.params, s.widths_in[0]
    derived = _pid_common(s, False)
    feedthrough = p["P"] != 0 if derived["ideal"] else (p["P"] != 0 or p["D"] != 0)
    zc = w * (math.isfinite(p["upper"]) + math.isfinite(p["lower"]))
    return Setup(widths=(w,), cinit=_pid_initial(s, w), feedthrough=feedthrough, derived=derived, zero_crossings=zc)


def _pid_terms(p, e: float, xi: float, xf: float) -> tuple[float, float]:
    """Unsaturated output and filtered derivative term of the continuous PID."""
    yi = p["I"] * xi
    yd = p["N"] * (p["D"] * e - xf)
    yu = p["P"] * ((e + yi) + yd) if p["ideal"] else (p["P"] * e + yi) + yd
    return yu, yd


def _pid_out(ctx):
    p, c, co, w = ctx.p, ctx.c, ctx.co, ctx.width
    for j in range(w):
        yu, _ = _pid_terms(p, ctx.u(0, j), c[co + j], c[co + w + j])
        ctx.set(j, _clamp(yu, p["lower"], p["upper"]))


def _pid_derivative(ctx, dx):
    p, c, co, w = ctx.p, ctx.c, ctx.co, ctx.width
    upper, lower, gi = p["upper"], p["lower"], p["gi"]
    for j in range(w):
        e = ctx.u(0, j)
        yu, yd = _pid_terms(p, e, c[co + j], c[co + w + j])
        dx[co + j] = 0.0 if (yu > upper and gi * e > 0) or (yu < lower and gi * e < 0) else e
        dx[co + w + j] = yd


def _pid_zc(ctx):
    p, c, co, w = ctx.p, ctx.c, ctx.co, ctx.width
    values = []
    for j in range(w):
        yu, _ = _pid_terms(p, ctx.u(0, j), c[co + j], c[co + w + j])
        if math.isfinite(p["upper"]):
            values.append(yu - p["upper"])
        if math.isfinite(p["lower"]):
            values.append(yu - p["lower"])
    return values


def _c_pid_terms(cc, j: int) -> list[str]:
    p, w = cc.p, cc.width
    yu = (f"{_lit(p['P'])} * ((e + yi) + yd)" if p["ideal"] else f"({_lit(p['P'])} * e + yi) + yd")
    return [f"const double e = {cc.u(0, j)};", f"const double yi = {_lit(p['I'])} * {cc.xc(j)};",
            f"const double yd = {_lit(p['N'])} * ({_lit(p['D'])} * e - {cc.xc(w + j)});",
            f"const double yu = {yu};"]


def _pid_c(cc):
    p, w = cc.p, cc.width
    upper, lower, gi = _lit(p["upper"]), _lit(p["lower"]), _lit(p["gi"])
    output, derivative = [], []
    for j in range(w):
        terms = ["    " + line for line in _c_pid_terms(cc, j)]
        output += ["{"] + terms + [f"    {cc.y(j)} = yu > {upper} ? {upper} : (yu < {lower} ? {lower} : yu);", "}"]
        derivative += ["{"] + terms + [
            f"    {cc.dx(j)} = (yu > {upper} && {gi} * e > 0) || (yu < {lower} && {gi} * e < 0) ? 0.0 : e;",
            f"    {cc.dx(w + j)} = yd;", "}"]
    return CCode(output=output, derivative=derivative)


_PID_PARAMS = (("P", "1", NUMBER), ("I", "1", NUMBER), ("D", "0", NUMBER), ("N", "100", NUMBER),
               ("form", "parallel", ("parallel", "ideal")))
_PID_LIMITS = (("initial_integrator", "0", NUMERIC), ("initial_filter", "0", NUMERIC), ("upper", "inf", NUMBER),
               ("lower", "-inf", NUMBER))

register(BlockDef(
    make_spec("PID", "Continuous-Time", 1, 1, CONTINUOUS,
              "PID controller: parallel P + I/s + D*N/(1 + N/s), ideal P*(1 + I/s + D*N/(1 + N/s)); output limits "
              "with clamping anti-windup",
              *_PID_PARAMS, *_PID_LIMITS),
    setup=_pid_setup, output=_pid_out, derivative=_pid_derivative, zero_crossings=_pid_zc, emit_c=_pid_c,
    states="continuous"))


def _dpid_setup(s):
    p, w = s.params, s.widths_in[0]
    derived = _pid_common(s, True)
    period = _sample_param(s)
    method, filter_method = p["method"], p["filter_method"]
    n = p["N"]
    cf = {"ForwardEuler": n, "BackwardEuler": n / (1.0 + n * period),
          "Trapezoidal": n / (1.0 + n * (period * 0.5))}[filter_method]
    if derived["ideal"]:
        feedthrough = p["P"] != 0
    else:
        feedthrough = p["P"] != 0 or p["D"] != 0 or (method != "ForwardEuler" and p["I"] != 0)
    derived.update({"T": period, "Th": period * 0.5, "cf": cf})
    return Setup(widths=(w,), dinit=_pid_initial(s, w), feedthrough=feedthrough, derived=derived)


def _dpid_terms(p, e: float, xi: float, xf: float) -> tuple[float, float, float, float]:
    """(a = I*e, integrator output, filtered derivative, unsaturated output) of the discrete PID."""
    a = p["I"] * e
    method = p["method"]
    yi = xi if method == "ForwardEuler" else (xi + p["T"] * a if method == "BackwardEuler" else xi + p["Th"] * a)
    yd = p["cf"] * (p["D"] * e - xf)
    yu = p["P"] * ((e + yi) + yd) if p["ideal"] else (p["P"] * e + yi) + yd
    return a, yi, yd, yu


def _dpid_out(ctx):
    p, d, o, w = ctx.p, ctx.d, ctx.do, ctx.width
    for j in range(w):
        yu = _dpid_terms(p, ctx.u(0, j), d[o + j], d[o + w + j])[3]
        ctx.set(j, _clamp(yu, p["lower"], p["upper"]))


def _dpid_update(ctx):
    p, d, o, w = ctx.p, ctx.d, ctx.do, ctx.width
    upper, lower, gi, method, T, Th = p["upper"], p["lower"], p["gi"], p["method"], p["T"], p["Th"]
    for j in range(w):
        e, xi, xf = ctx.u(0, j), d[o + j], d[o + w + j]
        a, yi, yd, yu = _dpid_terms(p, e, xi, xf)
        if not ((yu > upper and gi * e > 0) or (yu < lower and gi * e < 0)):
            d[o + j] = xi + T * a if method == "ForwardEuler" else (yi if method == "BackwardEuler" else yi + Th * a)
        d[o + w + j] = (xf + Th * yd) + Th * yd if p["filter_method"] == "Trapezoidal" else xf + T * yd


def _c_dpid_terms(cc, j: int) -> list[str]:
    p, w = cc.p, cc.width
    T, Th = _lit(p["T"]), _lit(p["Th"])
    yi = {"ForwardEuler": "xi", "BackwardEuler": f"xi + {T} * a", "Trapezoidal": f"xi + {Th} * a"}[p["method"]]
    yu = (f"{_lit(p['P'])} * ((e + yi) + yd)" if p["ideal"] else f"({_lit(p['P'])} * e + yi) + yd")
    return [f"const double e = {cc.u(0, j)};", f"const double xi = {cc.x(j)};", f"const double xf = {cc.x(w + j)};",
            f"const double a = {_lit(p['I'])} * e;", f"const double yi = {yi};",
            f"const double yd = {_lit(p['cf'])} * ({_lit(p['D'])} * e - xf);", f"const double yu = {yu};",
            "(void)a;", "(void)yi;"]


def _dpid_c(cc):
    p, w = cc.p, cc.width
    upper, lower, gi, T, Th = (_lit(p[name]) for name in ("upper", "lower", "gi", "T", "Th"))
    integrate = {"ForwardEuler": f"xi + {T} * a", "BackwardEuler": "yi", "Trapezoidal": f"yi + {Th} * a"}[p["method"]]
    filtered = f"(xf + {Th} * yd) + {Th} * yd" if p["filter_method"] == "Trapezoidal" else f"xf + {T} * yd"
    output, update = [], []
    for j in range(w):
        terms = ["    " + line for line in _c_dpid_terms(cc, j)]
        output += ["{"] + terms + [f"    {cc.y(j)} = yu > {upper} ? {upper} : (yu < {lower} ? {lower} : yu);", "}"]
        update += ["{"] + terms + [
            f"    if (!((yu > {upper} && {gi} * e > 0) || (yu < {lower} && {gi} * e < 0))) {cc.x(j)} = {integrate};",
            f"    {cc.x(w + j)} = {filtered};", "}"]
    return CCode(output=output, update=update)


register(BlockDef(
    make_spec("DiscretePID", "Discrete-Time", 1, 1, DISCRETE,
              "Discrete PID: integrator and derivative filter by ForwardEuler, BackwardEuler or Trapezoidal; output "
              "limits with clamping anti-windup; sample_time -1 uses the block sample time",
              *_PID_PARAMS, ("sample_time", "-1", NUMBER), ("method", "ForwardEuler", _METHODS),
              ("filter_method", "ForwardEuler", _METHODS), *_PID_LIMITS),
    setup=_dpid_setup, output=_dpid_out, update=_dpid_update, emit_c=_dpid_c, states="discrete"))


# -- zero-pole blocks (SISO per element, controllable canonical form) --------------------------------------


def _poly(roots) -> list[float]:
    """Real monic polynomial with the given roots: real roots multiply (s - r) in order, a complex root and its
    conjugate (M31: they must come in exact pairs) multiply the real quadratic s^2 - 2*re*s + (re*re + im*im)."""
    coefficients = [1.0]
    roots = list(roots)
    used = [False] * len(roots)
    for index, root in enumerate(roots):
        if used[index]:
            continue
        used[index] = True
        if isinstance(root, complex):
            partner = next((other for other in range(index + 1, len(roots)) if not used[other]
                            and roots[other] == root.conjugate()), None)
            if partner is None:
                raise ValueError(f"complex value {_complex_text(root)} has no conjugate partner")
            used[partner] = True
            factor = (1.0, -2.0 * root.real, root.real * root.real + root.imag * root.imag)
            result = [0.0] * (len(coefficients) + 2)
            for i, a in enumerate(coefficients):
                for j, b in enumerate(factor):
                    result[i + j] = result[i + j] + a * b
            coefficients = result
            continue
        coefficients = [a - root * b for a, b in zip(coefficients + [0.0], [0.0] + coefficients)]
    return coefficients


def _complex_text(value: complex) -> str:
    return f"{value.real:g}{'+' if value.imag >= 0 else '-'}{abs(value.imag):g}i"


def _zp_setup(s):
    p, w = s.params, s.widths_in[0]
    zeros, poles = p["zeros"], p["poles"]
    s.require(all(cmath.isfinite(x) for x in zeros + poles) and math.isfinite(p["gain"]),
              "zeros, poles and gain must be finite")
    s.require(len(zeros) <= len(poles), "the system must be proper (no more zeros than poles)")
    try:
        zero_poly, pole_poly = _poly(zeros), _poly(poles)
    except ValueError as error:
        raise s.error(f"{error} (complex zeros and poles must come in conjugate pairs)") from None
    numerator = [p["gain"] * value for value in zero_poly]
    derived = _tf2ss(s, numerator, pole_poly)
    continuous = s.kind == "ZPK"
    derived["continuous"] = continuous
    states = (0.0,) * (len(derived["B"]) * w)
    return Setup(widths=(w,), dinit=() if continuous else states, cinit=states if continuous else (),
                 feedthrough=derived["D"] != 0, derived=derived)


def _zp_state(ctx):
    return (ctx.c, ctx.co) if ctx.p["continuous"] else (ctx.d, ctx.do)


def _zp_out(ctx):
    p = ctx.p
    c_row, dd, n = p["C"], p["D"], len(p["B"])
    x, base = _zp_state(ctx)
    for e in range(ctx.width):
        offset = base + e * n
        y = 0.0
        for j in range(n):
            y = y + c_row[j] * x[offset + j]
        if dd != 0:
            y = y + dd * ctx.u(0, e)
        ctx.set(e, y)


def _zp_step(ctx) -> list[float]:
    a, b = ctx.p["A"], ctx.p["B"]
    n = len(b)
    x, base = _zp_state(ctx)
    result = []
    for e in range(ctx.width):
        offset, u = base + e * n, ctx.u(0, e)
        for i in range(n):
            total = 0.0
            for j in range(n):
                total = total + a[i][j] * x[offset + j]
            result.append(total + b[i] * u)
    return result


def _zp_derivative(ctx, dx):
    dx[ctx.co:ctx.co + ctx.csize] = _zp_step(ctx)


def _zp_update(ctx):
    if ctx.dsize:
        ctx.d[ctx.do:ctx.do + ctx.dsize] = _zp_step(ctx)


def _zp_c(cc):
    p = cc.p
    a, b, c_row, dd, n = p["A"], p["B"], p["C"], p["D"], len(p["B"])
    continuous = p["continuous"]
    x, base = ("c", cc.co) if continuous else ("d", cc.do)
    output, update, derivative = [], [], []
    for e in range(cc.width):
        offset, u = base + e * n, cc.u(0, e)
        output += ["{", "    double y = 0.0;"]
        output += [f"    y = y + {_lit(c_row[j])} * {x}[{offset + j}];" for j in range(n)]
        if dd != 0:
            output.append(f"    y = y + {_lit(dd)} * {u};")
        output += [f"    {cc.y(e)} = y;", "}"]
        if not n:
            continue
        rows = []
        for i in range(n):
            rows += ["{", "    double total = 0.0;"]
            rows += [f"    total = total + {_lit(a[i][j])} * {x}[{offset + j}];" for j in range(n)]
            target = f"dx[{offset + i}]" if continuous else f"xn[{i}]"
            rows += [f"    {target} = total + {_lit(b[i])} * {u};", "}"]
        if continuous:
            derivative += rows
        else:
            update += ["{", f"    double xn[{n}];"] + ["    " + line for line in rows]
            update += [f"    d[{offset + i}] = xn[{i}];" for i in range(n)] + ["}"]
    return CCode(output=output, update=update, derivative=derivative)


for _kind, _category, _sample, _description, _poles in (
        ("ZPK", "Continuous-Time", CONTINUOUS,
         "gain*prod(s - zeros)/prod(s - poles) (real zeros and poles or complex conjugate pairs)", "[-1]"),
        ("DiscreteZPK", "Discrete-Time", DISCRETE,
         "gain*prod(z - zeros)/prod(z - poles) (real zeros and poles or complex conjugate pairs)", "[0.5]")):
    _continuous = _kind == "ZPK"
    register(BlockDef(
        make_spec(_kind, _category, 1, 1, _sample, _description + ", per element for vector inputs",
                  ("zeros", "[]", COMPLEX_VECTOR), ("poles", _poles, COMPLEX_VECTOR), ("gain", "1", NUMBER)),
        setup=_zp_setup, output=_zp_out, emit_c=_zp_c,
        derivative=_zp_derivative if _continuous else None, update=None if _continuous else _zp_update,
        states="continuous" if _continuous else "discrete"))


# ---------------------------------------------------------------------------
# Discrete


def _previous_setup(s):
    w = s.widths_in[0]
    initial = _spread(_vector_param(s, "initial", w), w)
    derived = {}
    if "gain" in s.params:
        _finite(s, "gain")
        derived["factor"] = s.params["gain"] / s.period
    return Setup(widths=(w,), dinit=initial, derived=derived)


def _previous_update(ctx):
    d, o = ctx.d, ctx.do
    for j in range(ctx.width):
        d[o + j] = ctx.u(0, j)


def _difference_out(ctx):
    d, o = ctx.d, ctx.do
    for j in range(ctx.width):
        ctx.set(j, ctx.u(0, j) - d[o + j])


def _dderivative_out(ctx):
    d, o, factor = ctx.d, ctx.do, ctx.p["factor"]
    for j in range(ctx.width):
        ctx.set(j, factor * (ctx.u(0, j) - d[o + j]))


def _previous_c(expression):
    def emit(cc):
        return CCode(output=[f"{cc.y(j)} = {expression(cc, j)};" for j in range(cc.width)],
                     update=[f"{cc.x(j)} = {cc.u(0, j)};" for j in range(cc.width)])
    return emit


register(BlockDef(
    make_spec("Difference", "Discrete-Time", 1, 1, DISCRETE, "u - previous input (initial: previous input at the start)",
              ("initial", "0", NUMERIC)),
    setup=_previous_setup, output=_difference_out, update=_previous_update,
    emit_c=_previous_c(lambda cc, j: f"{cc.u(0, j)} - {cc.x(j)}"), states="discrete"))
register(BlockDef(
    make_spec("DiscreteDerivative", "Discrete-Time", 1, 1, DISCRETE,
              "(gain/Ts)*(u - previous input) (initial: previous input at the start)",
              ("gain", "1", NUMBER), ("initial", "0", NUMERIC)),
    setup=_previous_setup, output=_dderivative_out, update=_previous_update,
    emit_c=_previous_c(lambda cc, j: f"{_lit(cc.p['factor'])} * ({cc.u(0, j)} - {cc.x(j)})"), states="discrete"))


def _tapped_setup(s):
    p = s.params
    s.require(s.widths_in[0] == 1, f"input must be scalar, got width {s.widths_in[0]}")
    n = p["n"]
    initial = _spread(_vector_param(s, "initial", n), n)
    return Setup(widths=(n,), dinit=initial, feedthrough=False)


def _tapped_out(ctx):
    d, o, n = ctx.d, ctx.do, ctx.width
    oldest = ctx.p["order"] == "oldest"
    for j in range(n):
        ctx.set(j, d[o + (n - 1 - j if oldest else j)])


def _tapped_update(ctx):
    d, o, n = ctx.d, ctx.do, ctx.width
    d[o + 1:o + n] = d[o:o + n - 1]
    d[o] = ctx.u(0, 0)


def _tapped_c(cc):
    n, oldest = cc.width, cc.p["order"] == "oldest"
    output = [f"{cc.y(j)} = {cc.x(n - 1 - j if oldest else j)};" for j in range(n)]
    update = [f"memmove(&d[{cc.do + 1}], &d[{cc.do}], {n - 1} * sizeof(double));"] if n > 1 else []
    return CCode(output=output, update=update + [f"{cc.x(0)} = {cc.u(0, 0)};"])


register(BlockDef(
    make_spec("TappedDelay", "Discrete-Time", 1, 1, DISCRETE,
              "Vector of the n previous inputs u(k-1)..u(k-n), oldest or newest first (initial: per delay)",
              ("n", "4", COUNT), ("initial", "0", NUMERIC), ("order", "oldest", ("oldest", "newest"))),
    setup=_tapped_setup, output=_tapped_out, update=_tapped_update, emit_c=_tapped_c, states="discrete"))


def _fir_setup(s):
    b, w = s.params["coefficients"], s.widths_in[0]
    s.require(len(b) >= 1, "coefficients must not be empty")
    s.require(all(math.isfinite(x) for x in b), "coefficients must be finite")
    return Setup(widths=(w,), dinit=(0.0,) * ((len(b) - 1) * w), feedthrough=b[0] != 0)


def _fir_out(ctx):
    b, d = ctx.p["coefficients"], ctx.d
    m = len(b) - 1
    for e in range(ctx.width):
        base = ctx.do + e * m
        y = 0.0
        if b[0] != 0:
            y = y + b[0] * ctx.u(0, e)
        for i in range(m):
            y = y + b[i + 1] * d[base + i]
        ctx.set(e, y)


def _fir_update(ctx):
    m, d = len(ctx.p["coefficients"]) - 1, ctx.d
    if not m:
        return
    for e in range(ctx.width):
        base = ctx.do + e * m
        d[base + 1:base + m] = d[base:base + m - 1]
        d[base] = ctx.u(0, e)


def _fir_c(cc):
    b = cc.p["coefficients"]
    m = len(b) - 1
    output, update = [], []
    for e in range(cc.width):
        base = cc.do + e * m
        output += ["{", "    double y = 0.0;"]
        if b[0] != 0:
            output.append(f"    y = y + {_lit(b[0])} * {cc.u(0, e)};")
        output += [f"    y = y + {_lit(b[i + 1])} * d[{base + i}];" for i in range(m)]
        output += [f"    {cc.y(e)} = y;", "}"]
        if m:
            if m > 1:
                update.append(f"memmove(&d[{base + 1}], &d[{base}], {m - 1} * sizeof(double));")
            update.append(f"d[{base}] = {cc.u(0, e)};")
    return CCode(output=output, update=update)


register(BlockDef(
    make_spec("FIRFilter", "Discrete-Time", 1, 1, DISCRETE,
              "FIR filter y = b0*u(k) + b1*u(k-1) + .. (per element)", ("coefficients", "[0.5 0.5]", VECTOR)),
    setup=_fir_setup, output=_fir_out, update=_fir_update, emit_c=_fir_c, states="discrete"))


# ---------------------------------------------------------------------------
# Signal routing


def _multiport_setup(s):
    n = s.params["inputs"]
    w = s.broadcast(range(1, n + 1))
    control = s.widths_in[0]
    s.require(control in (1, w), f"control input width {control} does not match data width {w}")
    return Setup(widths=(w,), zero_crossings=control * (n - 1))


def _multiport_port(ctx, j: int) -> int:
    n = len(ctx.win) - 1
    c = ctx.u(0, j)
    for i in range(1, n):
        if c < i + 0.5:
            return i
    return n


def _multiport_out(ctx):
    if ctx.holding and ctx.mode:  # variable step: keep the port selected at the last major step (M31 §4)
        for j in range(ctx.width):
            port = _pick(ctx.mode, j)
            ctx.set(j, ctx.u(port if port is not None else _multiport_port(ctx, j), j))
        return
    for j in range(ctx.width):
        ctx.set(j, ctx.u(_multiport_port(ctx, j), j))


def _multiport_c(cc, j):
    n, c = len(cc.win) - 1, cc.u(0, j)
    expression = cc.u(n, j)
    for i in range(n - 1, 0, -1):
        expression = f"{c} < {_lit(i + 0.5)} ? {cc.u(i, j)} : ({expression})"
    return [f"{cc.y(j)} = {expression};"]


register(BlockDef(
    make_spec("IndexSwitch", "Wiring", -1, 1, INHERITED,
              "Input 1 (rounded, clamped to 1..inputs; NaN selects the last) selects one of the data inputs",
              ("inputs", "2", COUNT)),
    setup=_multiport_setup, output=_multiport_out, emit_c=_per_element(_multiport_c),
    mode=lambda ctx: setattr(ctx, "mode", [None if ctx.u(0, j) - 0.5 in range(1, len(ctx.win) - 1) else
                                           _multiport_port(ctx, j) for j in range(ctx.win[0])]),
    zero_crossings=lambda ctx: [ctx.u(0, j) - (i + 0.5) for j in range(ctx.win[0]) for i in range(1, len(ctx.win) - 1)],
    ports=lambda p: (p["inputs"] + 1, 1)))


def _manual_out(ctx):
    port = 0 if ctx.p["position"] == "1" else 1
    for j in range(ctx.width):
        ctx.set(j, ctx.u(port, j))


register(BlockDef(
    make_spec("Toggle", "Wiring", 2, 1, INHERITED, "Passes input 1 or 2 (position)",
              ("position", "1", ("1", "2"))),
    setup=lambda s: Setup(widths=(s.broadcast(),)), output=_manual_out,
    emit_c=_per_element(lambda cc, j: [f"{cc.y(j)} = {cc.u(0 if cc.p['position'] == '1' else 1, j)};"])))


def _merge_setup(s):
    w = s.broadcast()
    initial = _spread(_vector_param(s, "initial", w), w)
    gates = tuple(s.source_gates)
    return Setup(widths=(w,), dinit=(0.0,) * (w * s.n_in), output_init=initial, derived={"gates": gates})


def _merge_out(ctx):
    if not ctx.major:
        return
    d, o, w, n = ctx.d, ctx.do, ctx.width, len(ctx.win)
    gates, active = ctx.p["gates"], ctx.run.active
    for j in range(w):
        y = ctx.v[ctx.out[0] + j]
        for port in range(n):
            u, prev = ctx.u(port, j), d[o + port * w + j]
            if gates[port] >= 0:
                if active[gates[port]]:
                    y = u
            elif u != prev and not (u != u and prev != prev):
                y = u
            d[o + port * w + j] = u
        ctx.set(j, y)


def _merge_c(cc):
    w, n, gates = cc.width, len(cc.win), cc.p["gates"]
    lines = []
    for j in range(w):
        lines += ["{", f"    double y = {cc.y(j)};"]
        for port in range(n):
            slot = cc.x(port * w + j)
            test = cc.active(gates[port]) if gates[port] >= 0 else "u != prev && !(u != u && prev != prev)"
            lines += ["    {", f"        const double u = {cc.u(port, j)};", f"        const double prev = {slot};",
                      "        (void)prev;", f"        if ({test}) y = u;", f"        {slot} = u;", "    }"]
        lines += [f"    {cc.y(j)} = y;", "}"]
    return CCode(output=lines, minor=())


register(BlockDef(
    make_spec("Merge", "Wiring", -1, 1, INHERITED,
              "Outputs the last input driven by an active conditional submodel (other inputs: when they changed), "
              "else holds",
              ("inputs", "2", COUNT), ("initial", "0", NUMERIC)),
    setup=_merge_setup, output=_merge_out, emit_c=_merge_c, ports=lambda p: (p["inputs"], 1)))


# ---------------------------------------------------------------------------
# Sinks


def _display_out(ctx):
    if ctx.major:
        d, o, j0 = ctx.d, ctx.do, 0
        for port in range(len(ctx.win)):
            for value in ctx.inputs(port):
                d[o + j0] = value
                j0 += 1


def _display_c(cc):
    lines, j0 = [], 0
    for port in range(len(cc.win)):
        for j in range(cc.win[port]):
            lines.append(f"{cc.x(j0)} = {cc.u(port, j)};")
            j0 += 1
    return CCode(output=lines, minor=())


register(BlockDef(
    make_spec("Display", "Outputs", 1, 0, INHERITED, "Shows u (logged under the block ID; last value kept as state)"),
    setup=lambda s: Setup(widths=(), dinit=(0.0,) * s.widths_in[0]), output=_display_out, emit_c=_display_c,
    log="signal"))
register(BlockDef(
    make_spec("XYPlot", "Outputs", 2, 0, INHERITED,
              "Plots u2 over u1 (logged as [x, y] under the block ID); keeps the last (x, y) as the block state"),
    setup=lambda s: Setup(widths=(), dinit=(0.0,) * sum(s.widths_in)), output=_display_out, emit_c=_display_c,
    log="matrix"))


def _stop_out(ctx):
    d, o = ctx.d, ctx.do
    if ctx.major and any(value != 0 for value in ctx.inputs(0)):
        ctx.request_stop()
        if d[o] == 0:
            d[o], d[o + 1] = 1.0, ctx.t


def _stop_c(cc):
    test = " || ".join(f"{cc.u(0, j)} != 0" for j in range(cc.win[0]))
    return CCode(output=[f"if ({test}) {{", f"    {cc.stop()}", f"    if ({cc.x(0)} == 0) {{",
                         f"        {cc.x(0)} = 1.0;", f"        {cc.x(1)} = t;", "    }", "}"], minor=())


register(BlockDef(
    make_spec("Halt", "Outputs", 1, 0, INHERITED,
              "Requests the end of the simulation after the step where any element of u != 0 "
              "(state [stopped, time])"),
    setup=lambda s: Setup(widths=(), dinit=(0.0, 0.0)), output=_stop_out, emit_c=_stop_c, stops=True))


def _assert_out(ctx):
    if not ctx.major or ctx.p["enabled"] != "on":
        return
    if any(value == 0 for value in ctx.inputs(0)):
        d, o = ctx.d, ctx.do
        if d[o] == 0:
            d[o], d[o + 1] = 1.0, ctx.t
        raise ModelError(f"Assertion block {ctx.id!r} failed at t = {ctx.t!r}")


def _assert_c(cc):
    if cc.p["enabled"] != "on":
        return CCode()
    test = " || ".join(f"{cc.u(0, j)} == 0" for j in range(cc.win[0]))
    return CCode(output=[f"if ({test}) {{", f"    {cc.fail()}", f"    if ({cc.x(0)} == 0) {{",
                         f"        {cc.x(0)} = 1.0;", f"        {cc.x(1)} = t;", "    }", "}"], minor=())


register(BlockDef(
    make_spec("Assertion", "Outputs", 1, 0, INHERITED,
              "Fails when any element of u == 0: ModelError with the time in Python, state [failed, time] in C",
              ("enabled", "on", _ON_OFF)),
    setup=lambda s: Setup(widths=(), dinit=(0.0, 0.0)), output=_assert_out, emit_c=_assert_c, stops=True))


# ---------------------------------------------------------------------------
# Misc


def _ic_setup(s):
    w, values = _vector_width(s, "value")
    return Setup(widths=(w,), dinit=(0.0,), derived={"values": values["value"]})


def _ic_out(ctx):
    started, values = ctx.d[ctx.do] != 0, ctx.p["values"]
    for j in range(ctx.width):
        ctx.set(j, ctx.u(0, j) if started else _pick(values, j))


def _ic_update(ctx):
    ctx.d[ctx.do] = 1.0


def _ic_c(cc):
    output = [f"{cc.y(j)} = {cc.x(0)} != 0 ? {cc.u(0, j)} : {_lit(_pick(cc.p['values'], j))};"
              for j in range(cc.width)]
    return CCode(output=output, update=[f"{cc.x(0)} = 1.0;"])


register(BlockDef(
    make_spec("InitialValue", "Utilities", 1, 1, INHERITED, "Outputs value at the first evaluation, then u",
              ("value", "0", NUMERIC)),
    setup=_ic_setup, output=_ic_out, update=_ic_update, emit_c=_ic_c))

_INTEGER_TYPES = {"int8": (-128.0, 127.0), "uint8": (0.0, 255.0), "int16": (-32768.0, 32767.0),
                  "uint16": (0.0, 65535.0), "int32": (-2147483648.0, 2147483647.0), "uint32": (0.0, 4294967295.0)}
_DTC_ROUNDING = {"floor": c_floor, "ceil": c_ceil, "round": c_round, "zero": c_trunc,
                 "nearest": lambda u: (lambda f: f + 1.0 if u - f >= 0.5 else f)(c_floor(u))}
_DTC_C_ROUNDING = {"floor": "floor(u)", "ceil": "ceil(u)", "round": "round(u)", "zero": "trunc(u)",
                   "nearest": "u - floor(u) >= 0.5 ? floor(u) + 1.0 : floor(u)"}


def _dtc_value(p, u: float) -> float:
    output = p["output"]
    if output == "double":
        return u
    if output == "boolean":
        return 1.0 if u != 0 and u == u else 0.0
    if u != u:
        return 0.0
    lower, upper = _INTEGER_TYPES[output]
    r = _DTC_ROUNDING[p["rounding"]](u)
    if p["saturate"] == "on":
        r = upper if r > upper else (lower if r < lower else r)
    elif r - r != 0:
        r = 0.0
    else:
        span = upper - lower + 1.0
        r = c_fmod(r - lower, span)
        r = (r + span if r < 0 else r) + lower
    return r + 0.0


def _dtc_out(ctx):
    for j in range(ctx.width):
        ctx.set(j, _dtc_value(ctx.p, ctx.u(0, j)))


def _dtc_c(cc, j):
    p, u, y = cc.p, cc.u(0, j), cc.y(j)
    output = p["output"]
    if output == "double":
        return [f"{y} = {u};"]
    if output == "boolean":
        return [f"{y} = ({u} != 0 && {u} == {u}) ? 1.0 : 0.0;"]
    lower, upper = (_lit(x) for x in _INTEGER_TYPES[output])
    span = _lit(_INTEGER_TYPES[output][1] - _INTEGER_TYPES[output][0] + 1.0)
    lines = ["{", f"    const double u = {u};", "    double r;", "    if (u != u) {", "        r = 0.0;", "    } else {",
             f"        r = {_DTC_C_ROUNDING[p['rounding']]};"]
    if p["saturate"] == "on":
        lines.append(f"        r = r > {upper} ? {upper} : (r < {lower} ? {lower} : r);")
    else:
        lines += ["        if (r - r != 0) {", "            r = 0.0;", "        } else {",
                  f"            r = fmod(r - {lower}, {span});", f"            r = (r < 0 ? r + {span} : r) + {lower};",
                  "        }"]
    return lines + ["        r = r + 0.0;", "    }", f"    {y} = r;", "}"]


register(BlockDef(
    make_spec("Cast", "Utilities", 1, 1, INHERITED,
              "Quantizes u to an integer/boolean type (signals stay double): rounding, then saturate or wrap; "
              "NaN -> 0",
              ("output", "double", ("double", "int8", "uint8", "int16", "uint16", "int32", "uint32", "boolean")),
              ("rounding", "zero", tuple(_DTC_ROUNDING)), ("saturate", "off", _ON_OFF)),
    setup=lambda s: Setup(widths=(s.widths_in[0],)), output=_dtc_out, emit_c=_per_element(_dtc_c)))


def _specification_setup(s):
    width, w = s.params["width"], s.widths_in[0]
    if width != -1:
        s.require(width >= 1 and width == math.floor(width), "width must be -1 or a positive integer")
        s.require(w == width, f"input width {w} differs from the specified width {int(width)}")
    return Setup(widths=(w,))


register(BlockDef(
    make_spec("WidthCheck", "Utilities", 1, 1, INHERITED, "Passes u; checks its width unless width = -1",
              ("width", "-1", NUMBER)),
    setup=_specification_setup, output=_copy_out, emit_c=_copy_c))


# ---------------------------------------------------------------------------
# M31 §4: BreakpointSearch / BreakpointInterpolation, FileSink, virtual buses (Bundle, Unbundle)


def _prelookup_setup(s):
    bp = s.params["breakpoints"]
    _check_breakpoints(s, "breakpoints", bp, 2)
    w = s.widths_in[0]
    return Setup(widths=(w, w))


def _prelookup(p, u: float) -> tuple[float, float]:
    """Zero-based interval index k and fraction f (clip: k in 0..n-2, f in [0, 1])."""
    bp = p["breakpoints"]
    n = len(bp)
    if p["extrapolation"] == "clip":
        if u <= bp[0]:
            return 0.0, 0.0
        if u >= bp[n - 1]:
            return float(n - 2), 1.0
    i = 0
    while i < n - 2 and u >= bp[i + 1]:
        i += 1
    return float(i), (u - bp[i]) / (bp[i + 1] - bp[i])


def _prelookup_out(ctx):
    for j in range(ctx.wout[0]):
        k, f = _prelookup(ctx.p, ctx.u(0, j))
        ctx.set(j, k, 0)
        ctx.set(j, f, 1)


def _prelookup_c(cc):
    bp = cc.p["breakpoints"]
    n = len(bp)
    clip = cc.p["extrapolation"] == "clip"
    lines = ["{", "    " + _array("B", bp)]
    for j in range(cc.wout[0]):
        lines += ["    {", f"        const double u = {cc.u(0, j)};", "        int i = 0;"]
        body = [f"while (i < {n - 2} && u >= B[i + 1]) ++i;", f"{cc.y(j, 0)} = (double)i;",
                f"{cc.y(j, 1)} = (u - B[i]) / (B[i + 1] - B[i]);"]
        if clip:
            lines += ["        if (u <= B[0]) {", f"            {cc.y(j, 0)} = 0.0;", f"            {cc.y(j, 1)} = 0.0;",
                      f"        }} else if (u >= B[{n - 1}]) {{", f"            {cc.y(j, 0)} = {_lit(float(n - 2))};",
                      f"            {cc.y(j, 1)} = 1.0;", "        } else {"]
            lines += ["            " + line for line in body] + ["        }"]
        else:
            lines += ["        " + line for line in body]
        lines.append("    }")
    return CCode(output=lines + ["}"])


register(BlockDef(
    make_spec("BreakpointSearch", "Tables", 1, 2, INHERITED,
              "Breakpoint search: output 1 the zero-based interval index k, output 2 the fraction f "
              "(extrapolation clip: k in 0..n-2, f in [0, 1]; linear: f below 0 / above 1)",
              ("breakpoints", "[0 1 2]", VECTOR), ("extrapolation", "clip", ("clip", "linear"))),
    setup=_prelookup_setup, output=_prelookup_out, emit_c=_prelookup_c))


def _interp_setup(s):
    table = s.params["table"]
    s.require(len(table) >= 2, "table needs at least 2 elements")
    s.require(all(math.isfinite(x) for x in table), "table must be finite")
    return Setup(widths=(s.broadcast(),))


def _interp_index(k: float, last: int) -> int:
    """Interval index from input k: NaN or negative -> 0, above last -> last, else truncated (as C (int))."""
    if not k >= 0:
        return 0
    if k > last:
        return last
    return int(k)


def _interp_out(ctx):
    table = ctx.p["table"]
    last = len(table) - 2
    for j in range(ctx.width):
        i = _interp_index(ctx.u(0, j), last)
        ctx.set(j, table[i] + (table[i + 1] - table[i]) * ctx.u(1, j))


def _interp_c(cc):
    table = cc.p["table"]
    last = len(table) - 2
    lines = ["{", "    " + _array("T", table)]
    for j in range(cc.width):
        lines += ["    {", f"        const double k = {cc.u(0, j)};",
                  f"        const int i = !(k >= 0) ? 0 : (k > {last} ? {last} : (int)k);",
                  f"        {cc.y(j)} = T[i] + (T[i + 1] - T[i]) * {cc.u(1, j)};", "    }"]
    return CCode(output=lines + ["}"])


register(BlockDef(
    make_spec("BreakpointInterpolation", "Tables", 2, 1, INHERITED,
              "Linear interpolation table[k] + (table[k+1] - table[k])*f from a BreakpointSearch (input 1 k, input 2 f; "
              "k clamped to 0..n-2, f extrapolates linearly)",
              ("table", "[0 1 4]", VECTOR)),
    setup=_interp_setup, output=_interp_out, emit_c=_interp_c))


def _check_filename(text: str) -> None:
    if "\0" in text or not text.lower().endswith((".mat", ".csv")) or text.lower() in (".mat", ".csv"):
        raise ValueError(f"expected a file name ending in .mat or .csv, got {text!r}")


def _tofile_setup(s):
    variable = s.params["variable"]
    s.require(variable[0].isalpha() and len(variable) <= 63,
              f"variable {variable!r} must start with a letter and have at most 63 characters")
    return Setup(widths=(), derived={"output_file": s.params["filename"]})


register(BlockDef(
    make_spec("FileSink", "Outputs", 1, 0, INHERITED,
              "Logs [t; u] as a (1 + width) x N matrix written to filename (.mat variable or .csv) at the end of "
              "simulate(..., write_files=True); logged under the block ID; C: PYKALKYL_LOG only",
              ("filename", "untitled.mat", EXPRESSION), ("variable", "ans", NAME)),
    setup=_tofile_setup, log="matrix", validators={"filename": _check_filename}))


def _bus_leaves(s, port: int) -> list[tuple[str, int]]:
    label, inner = s.labels_in[port], s.names_in[port]
    if inner is None:
        return [(label, s.widths_in[port])]
    return [(f"{label}.{name}", width) for name, width in inner]


def _bus_creator_setup(s):
    leaves = [leaf for port in range(s.n_in) for leaf in _bus_leaves(s, port)]
    names = [name for name, _ in leaves]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise s.error(f"bus element names {', '.join(map(repr, duplicates))} are not unique; name the input lines")
    return Setup(widths=(sum(s.widths_in),), names=(tuple(leaves),))


def _routing_out(ctx):
    values = ctx.v
    for o, indices in enumerate(ctx.p["indices"]):
        base = ctx.out[o]
        offset = ctx.inp[0]
        for j, index in enumerate(indices):
            values[base + j] = values[offset + index]


def _routing_c(cc):
    return CCode(output=[f"{cc.y(j, o)} = v[{cc.inp[0] + index}];" for o, indices in enumerate(cc.p["indices"])
                         for j, index in enumerate(indices)])


register(BlockDef(
    make_spec("Bundle", "Wiring", -1, 1, INHERITED,
              "Bundles its inputs into a virtual bus (concatenation); element names from the input line names, "
              "else the source block (id or id_output), nested buses as outer.inner",
              ("inputs", "2", COUNT)),
    setup=_bus_creator_setup, output=_mux_out, emit_c=_mux_c, ports=lambda p: (p["inputs"], 1)))


def _selections(text: str) -> list[str]:
    return [item.strip() for item in text.split(",")]


def _check_selections(text: str) -> None:
    items = _selections(text)
    if any(not item for item in items):
        raise ValueError(f"expected a comma-separated list of bus element names, got {text!r}")


def _bus_selector_setup(s):
    leaves = s.names_in[0]
    if leaves is None:
        raise s.error("input is not a bus (connect a Bundle or another bus)")
    offsets, position = {}, 0
    for name, width in leaves:
        offsets[name] = (position, width)
        position += width
    groups = sorted({".".join(name.split(".")[:depth]) for name, _ in leaves
                     for depth in range(1, name.count(".") + 1)})
    selected = []
    for item in _selections(s.params["signals"]):
        if item in offsets:
            start, width = offsets[item]
            selected.append((item, tuple(range(start, start + width)), None))
            continue
        members = [(name, offsets[name]) for name, _ in leaves if name.startswith(item + ".")]
        if not members:
            available = ", ".join([name for name, _ in leaves] + groups)
            raise s.error(f"bus has no element {item!r} (available: {available})")
        indices = tuple(index for _, (start, width) in members for index in range(start, start + width))
        selected.append((item, indices, tuple((name[len(item) + 1:], width) for name, (_, width) in members)))
    if s.params["output_as_bus"] == "on":
        names = [item for item, _, _ in selected]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise s.error(f"signals {', '.join(map(repr, duplicates))} are selected more than once")
        bus = []
        for item, indices, inner in selected:
            bus += [(item, len(indices))] if inner is None else [(f"{item}.{name}", width) for name, width in inner]
        indices = tuple(index for _, chosen, _ in selected for index in chosen)
        return Setup(widths=(len(indices),), names=(tuple(bus),), derived={"indices": (indices,)})
    return Setup(widths=tuple(len(indices) for _, indices, _ in selected),
                 names=tuple(inner for _, _, inner in selected),
                 derived={"indices": tuple(indices for _, indices, _ in selected)})


register(BlockDef(
    make_spec("Unbundle", "Wiring", 1, -1, INHERITED,
              "Selects bus elements by name (comma list; dotted names for nested buses, a sub-bus name selects "
              "all its elements): one output per name, or one bus output with output_as_bus = on",
              ("signals", "signal1", EXPRESSION), ("output_as_bus", "off", _ON_OFF)),
    setup=_bus_selector_setup, output=_routing_out, emit_c=_routing_c, validators={"signals": _check_selections},
    ports=lambda p: (1, 1 if p["output_as_bus"] == "on" else len(_selections(p["signals"])))))
