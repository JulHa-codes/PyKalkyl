"""Core block library: specification, setup, Python behaviour and C11 emitter of every M29/M30 core block.

The interface is documented in ``model_registry``; the arithmetic of each block is summarized in the
``model`` module docstring. Python and C of one block are kept next to each other and must perform the same
floating-point operations in the same order (the C generator disables FP contraction), which keeps the
generated code bit identical to the Python engine. Vector signals are handled element by element; an input of
width 1 expands to the width of the other inputs (``ctx.u``/``cc.u`` do the expansion).
"""

from __future__ import annotations

import bisect
import math

from .model_blocks import (CONSTANT, CONTINUOUS, COUNT, DISCRETE, INHERITED, LIBRARY, MATRIX, NAME, NUMBER, NUMERIC,
                           OPS, PORT, SIGNS, VECTOR, ModelError, make_spec)
from .model_registry import FUNCTIONS, BlockDef, CCode, Setup, div, register

_MATH_FUNCTIONS = ("exp", "log", "log10", "sqrt", "square", "reciprocal")
_TRIG_FUNCTIONS = ("sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh")
_RELATION_NAMES = ("==", "~=", "<", "<=", ">", ">=")
_LOGIC = ("AND", "OR", "NAND", "NOR", "XOR", "NOT")
_CRITERIA = ("u2>=Threshold", "u2>Threshold", "u2~=0")
_METHODS = ("ForwardEuler", "BackwardEuler", "Trapezoidal")
_RESETS = ("none", "rising", "falling", "either", "level")
_SOURCES = ("internal", "external")

_RELATIONS = {"==": lambda a, b: a == b, "~=": lambda a, b: a != b, "<": lambda a, b: a < b,
              "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
_C_RELATIONS = {"==": "==", "~=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}


def _width(s, port: int = 0) -> Setup:
    return Setup(widths=(s.widths_in[port],))


def _broadcast(s) -> Setup:
    return Setup(widths=(s.broadcast(),))


def _vector_param(s, name: str, width: int | None = None) -> tuple[float, ...]:
    """A NUMBER/NUMERIC/VECTOR parameter as a flat tuple (scalar, row or column vector)."""
    value = s.params[name]
    if isinstance(value, tuple) and value and isinstance(value[0], tuple) and len(value) > 1 and len(value[0]) > 1:
        raise s.error(f"{name} must be a scalar or vector, got a {len(value)}x{len(value[0])} matrix")
    values = s.flat(value)
    if width is not None and len(values) not in (1, width):
        raise s.error(f"{name} has {len(values)} elements, expected 1 or {width}")
    return values


def _spread(values: tuple[float, ...], width: int) -> tuple[float, ...]:
    return values * width if len(values) == 1 else values


def _per_element(lines_for):
    """C code of an element-wise block: concatenated statements for every output element."""
    def emit(cc):
        return CCode(output=[line for j in range(cc.width) for line in lines_for(cc, j)])
    return emit


# ---------------------------------------------------------------------------
# Sources


def _constant_setup(s):
    values = _vector_param(s, "value")
    return Setup(widths=(len(values),), derived={"values": values})


def _constant_out(ctx):
    for j, value in enumerate(ctx.p["values"]):
        ctx.set(j, value)


register(BlockDef(
    make_spec("Constant", "Generators", 0, 1, CONSTANT, "Constant value (scalar or vector)", ("value", "1", NUMERIC)),
    setup=_constant_setup, output=_constant_out,
    emit_c=lambda cc: CCode(output=[f"{cc.y(j)} = {cc.lit(value)};" for j, value in enumerate(cc.p["values"])])))


def _step_out(ctx):
    p = ctx.p
    ctx.set(0, p["after"] if ctx.t >= p["time"] else p["before"])


register(BlockDef(
    make_spec("Step", "Generators", 0, 1, CONTINUOUS, "Outputs after when t >= time, else before",
              ("time", "1", NUMBER), ("before", "0", NUMBER), ("after", "1", NUMBER)),
    setup=lambda s: Setup(zero_crossings=1), output=_step_out,
    zero_crossings=lambda ctx: [ctx.t - ctx.p["time"]],
    emit_c=lambda cc: CCode(output=[
        f"{cc.y()} = t >= {cc.lit(cc.p['time'])} ? {cc.lit(cc.p['after'])} : {cc.lit(cc.p['before'])};"])))


def _ramp_out(ctx):
    p, t = ctx.p, ctx.t
    start, initial = p["start"], p["initial"]
    ctx.set(0, initial + p["slope"] * (t - start) if t >= start else initial)


def _ramp_c(cc):
    start, initial = cc.lit(cc.p["start"]), cc.lit(cc.p["initial"])
    return CCode(output=[f"{cc.y()} = t >= {start} ? {initial} + {cc.lit(cc.p['slope'])} * (t - {start}) : {initial};"])


register(BlockDef(
    make_spec("Ramp", "Generators", 0, 1, CONTINUOUS, "initial + slope*(t - start) from t >= start",
              ("slope", "1", NUMBER), ("start", "0", NUMBER), ("initial", "0", NUMBER)),
    setup=lambda s: Setup(zero_crossings=1), output=_ramp_out, emit_c=_ramp_c,
    zero_crossings=lambda ctx: [ctx.t - ctx.p["start"]]))

_SIN = FUNCTIONS["sin"]


def _sine_out(ctx):
    p = ctx.p
    ctx.set(0, p["amplitude"] * _SIN(p["frequency"] * ctx.t + p["phase"]) + p["bias"])


register(BlockDef(
    make_spec("Sine", "Generators", 0, 1, CONTINUOUS, "amplitude*sin(frequency*t + phase) + bias",
              ("amplitude", "1", NUMBER), ("bias", "0", NUMBER), ("frequency", "1", NUMBER), ("phase", "0", NUMBER)),
    setup=lambda s: Setup(), output=_sine_out,
    emit_c=lambda cc: CCode(output=[
        f"{cc.y()} = {cc.lit(cc.p['amplitude'])} * sin({cc.lit(cc.p['frequency'])} * t + {cc.lit(cc.p['phase'])})"
        f" + {cc.lit(cc.p['bias'])};"])))


def _pulse_setup(s):
    p = s.params
    s.require(p["period"] > 0 and math.isfinite(p["period"]), "period must be positive")
    s.require(0 <= p["width"] <= 100, "width must be within 0 to 100 percent")
    return Setup(derived={"on_time": p["period"] * (p["width"] / 100.0)}, zero_crossings=2)


def _pulse_out(ctx):
    p, t = ctx.p, ctx.t
    delay = p["delay"]
    ctx.set(0, 0.0 if t < delay else (p["amplitude"] if math.fmod(t - delay, p["period"]) < p["on_time"] else 0.0))


def _pulse_c(cc):
    p, delay = cc.p, cc.lit(cc.p["delay"])
    return CCode(output=[f"{cc.y()} = t < {delay} ? 0.0 : (fmod(t - {delay}, {cc.lit(p['period'])}) < "
                         f"{cc.lit(p['on_time'])} ? {cc.lit(p['amplitude'])} : 0.0);"])


register(BlockDef(
    make_spec("Pulse", "Generators", 0, 1, CONTINUOUS, "Periodic pulse, width in percent of the period",
              ("amplitude", "1", NUMBER), ("period", "1", NUMBER), ("width", "50", NUMBER), ("delay", "0", NUMBER)),
    setup=_pulse_setup, output=_pulse_out, emit_c=_pulse_c,
    zero_crossings=lambda ctx: [ctx.t - ctx.p["delay"],
                                math.fmod(ctx.t - ctx.p["delay"], ctx.p["period"]) - ctx.p["on_time"]]))

register(BlockDef(
    make_spec("Clock", "Generators", 0, 1, CONTINUOUS, "Simulation time"),
    setup=lambda s: Setup(), output=lambda ctx: ctx.set(0, ctx.t),
    emit_c=lambda cc: CCode(output=[f"{cc.y()} = t;"])))

register(BlockDef(
    make_spec("Input", "Generators", 0, 1, DISCRETE, "External or submodel input (vector of width)",
              ("port", "", PORT), ("width", "1", COUNT)),
    setup=lambda s: Setup(widths=(s.params["width"],), feedthrough=False)))

register(BlockDef(
    make_spec("Zero", "Generators", 0, 1, CONSTANT, "Constant zero"),
    setup=lambda s: Setup(), output=lambda ctx: ctx.set(0, 0.0),
    emit_c=lambda cc: CCode(output=[f"{cc.y()} = 0.0;"])))


# ---------------------------------------------------------------------------
# Math


def _gain_setup(s):
    gain, w = s.params["gain"], s.widths_in[0]
    if not isinstance(gain, tuple):
        return Setup(widths=(w,), derived={"gain_mode": "scalar"})
    rows, cols = len(gain), len(gain[0])
    if s.params["multiplication"] == "Matrix":
        s.require(cols == w, f"matrix gain with {cols} column(s) needs an input of width {cols}, got {w}")
        return Setup(widths=(rows,), derived={"gain_mode": "matrix"})
    values = _vector_param(s, "gain")
    if w != 1 and len(values) != w:
        raise s.error(f"gain width {len(values)} and input width {w} do not match")
    return Setup(widths=(max(w, len(values)),), derived={"gain_mode": "vector", "gains": values})


def _gain_out(ctx):
    p, mode = ctx.p, ctx.p["gain_mode"]
    if mode == "scalar":
        gain = p["gain"]
        for j in range(ctx.width):
            ctx.set(j, ctx.u(0, j) * gain)
    elif mode == "vector":
        gains = p["gains"]
        for j in range(ctx.width):
            ctx.set(j, ctx.u(0, j) * gains[j if len(gains) > 1 else 0])
    else:
        for i, row in enumerate(p["gain"]):
            y = 0.0
            for j, k in enumerate(row):
                y = y + k * ctx.u(0, j)
            ctx.set(i, y)


def _gain_c(cc):
    p, mode = cc.p, cc.p["gain_mode"]
    if mode == "scalar":
        return CCode(output=[f"{cc.y(j)} = {cc.u(0, j)} * {cc.lit(p['gain'])};" for j in range(cc.width)])
    if mode == "vector":
        gains = p["gains"]
        return CCode(output=[f"{cc.y(j)} = {cc.u(0, j)} * {cc.lit(gains[j if len(gains) > 1 else 0])};"
                             for j in range(cc.width)])
    lines = []
    for i, row in enumerate(p["gain"]):
        lines += ["{", "    double y = 0.0;"]
        lines += [f"    y = y + {cc.lit(k)} * {cc.u(0, j)};" for j, k in enumerate(row)]
        lines += [f"    {cc.y(i)} = y;", "}"]
    return CCode(output=lines)


register(BlockDef(
    make_spec("Gain", "Arithmetic", 1, 1, INHERITED, "u*gain (element-wise) or gain*u (Matrix)", ("gain", "1", NUMERIC),
              ("multiplication", "Element-wise", ("Element-wise", "Matrix"))),
    setup=_gain_setup, output=_gain_out, emit_c=_gain_c))


def _accumulate_setup(name: str, unit: str):
    def setup(s):
        if s.n_in == 1 and s.params[name] == unit:
            return Setup(widths=(1,), derived={"reduce": True})
        return Setup(widths=(s.broadcast(),), derived={"reduce": False})
    return setup


def _sum_out(ctx):
    if ctx.p["reduce"]:
        total = 0.0
        for value in ctx.inputs(0):
            total = total + value
        ctx.set(0, total)
        return
    signs = [sign == "+" for sign in ctx.p["signs"]]
    for j in range(ctx.width):
        total = 0.0
        for port, plus in enumerate(signs):
            total = total + ctx.u(port, j) if plus else total - ctx.u(port, j)
        ctx.set(j, total)


def _product_out(ctx):
    if ctx.p["reduce"]:
        total = 1.0
        for value in ctx.inputs(0):
            total = total * value
        ctx.set(0, total)
        return
    ops = [op == "*" for op in ctx.p["ops"]]
    for j in range(ctx.width):
        total = 1.0
        for port, times in enumerate(ops):
            total = total * ctx.u(port, j) if times else div(total, ctx.u(port, j))
        ctx.set(j, total)


def _accumulate_c(name: str, plus: str, other: str, unit: str):
    def emit(cc):
        lines = []
        if cc.p["reduce"]:
            lines += ["{", f"    double y = {unit};"]
            lines += [f"    y = y {plus} {cc.u(0, j)};" for j in range(cc.win[0])]
            return CCode(output=lines + [f"    {cc.y()} = y;", "}"])
        for j in range(cc.width):
            lines += ["{", f"    double y = {unit};"]
            for port, sign in enumerate(cc.p[name]):
                lines.append(f"    y = y {plus if sign == plus else other} {cc.u(port, j)};")
            lines += [f"    {cc.y(j)} = y;", "}"]
        return CCode(output=lines)
    return emit


register(BlockDef(
    make_spec("Sum", "Arithmetic", -1, 1, INHERITED, "Adds (+) or subtracts (-) each input; one '+' input: sum of elements",
              ("signs", "++", SIGNS)),
    setup=_accumulate_setup("signs", "+"), output=_sum_out, emit_c=_accumulate_c("signs", "+", "-", "0.0"),
    ports=lambda p: (len(p["signs"]), 1)))
register(BlockDef(
    make_spec("Product", "Arithmetic", -1, 1, INHERITED,
              "Multiplies (*) or divides by (/) each input; one '*' input: product of elements", ("ops", "**", OPS)),
    setup=_accumulate_setup("ops", "*"), output=_product_out, emit_c=_accumulate_c("ops", "*", "/", "1.0"),
    ports=lambda p: (len(p["ops"]), 1)))


def _abs_out(ctx):
    if ctx.holding and ctx.mode:  # variable step: keep the sign of the last major step (M31 §4)
        for j, negative in enumerate(ctx.mode):
            u = ctx.u(0, j)
            ctx.set(j, abs(u) if negative is None else (-u if negative else u))
        return
    for j in range(ctx.width):
        ctx.set(j, abs(ctx.u(0, j)))


# Held modes (M31 §4): an element whose deciding value lies exactly on a switching point at the major step has
# the mode None and is decided in the stages as usual, because leaving zero is not an event.


def _abs_mode(ctx):
    ctx.mode = [None if u == 0 else u < 0 for u in (ctx.u(0, j) for j in range(ctx.width))]


def _sign_out(ctx):
    if ctx.holding and ctx.mode:  # variable step: keep the output of the last major step (0: pass u)
        for j, value in enumerate(ctx.mode):
            u = ctx.u(0, j)
            ctx.set(j, value if value is not None else (1.0 if u > 0 else (-1.0 if u < 0 else u)))
        return
    for j in range(ctx.width):
        u = ctx.u(0, j)
        ctx.set(j, 1.0 if u > 0 else (-1.0 if u < 0 else u))


def _sign_mode(ctx):
    ctx.mode = [1.0 if u > 0 else (-1.0 if u < 0 else None) for u in (ctx.u(0, j) for j in range(ctx.width))]


def _inputs_zc(ctx):
    return ctx.inputs(0)


register(BlockDef(
    make_spec("Abs", "Arithmetic", 1, 1, INHERITED, "Absolute value"),
    setup=lambda s: Setup(widths=(s.widths_in[0],), zero_crossings=s.widths_in[0]), output=_abs_out,
    zero_crossings=_inputs_zc, mode=_abs_mode,
    emit_c=_per_element(lambda cc, j: [f"{cc.y(j)} = fabs({cc.u(0, j)});"])))
register(BlockDef(
    make_spec("Sign", "Arithmetic", 1, 1, INHERITED, "Sign (-1, 0, 1)"),
    setup=lambda s: Setup(widths=(s.widths_in[0],), zero_crossings=s.widths_in[0]), output=_sign_out,
    zero_crossings=_inputs_zc, mode=_sign_mode,
    emit_c=_per_element(lambda cc, j: ["{", f"    const double u = {cc.u(0, j)};",
                                       f"    {cc.y(j)} = u > 0 ? 1.0 : (u < 0 ? -1.0 : u);", "}"])))


def _bias_setup(s):
    w = s.widths_in[0]
    values = _vector_param(s, "bias")
    if w != 1 and len(values) not in (1, w):
        raise s.error(f"bias width {len(values)} and input width {w} do not match")
    return Setup(widths=(max(w, len(values)),), derived={"biases": values})


def _bias_out(ctx):
    biases = ctx.p["biases"]
    for j in range(ctx.width):
        ctx.set(j, ctx.u(0, j) + biases[j if len(biases) > 1 else 0])


register(BlockDef(
    make_spec("Bias", "Arithmetic", 1, 1, INHERITED, "u + bias", ("bias", "0", NUMERIC)),
    setup=_bias_setup, output=_bias_out,
    emit_c=_per_element(lambda cc, j: [
        f"{cc.y(j)} = {cc.u(0, j)} + {cc.lit(cc.p['biases'][j if len(cc.p['biases']) > 1 else 0])};"])))


def _function_out(ctx):
    function = FUNCTIONS[ctx.p["function"]]
    for j in range(ctx.width):
        ctx.set(j, function(ctx.u(0, j)))


def _function_c(cc, j):
    function, u, y = cc.p["function"], cc.u(0, j), cc.y(j)
    if function == "square":
        return [f"{y} = {u} * {u};"]
    if function == "reciprocal":
        return [f"{y} = 1.0 / {u};"]
    return [f"{y} = {function}({u});"]


register(BlockDef(
    make_spec("ElementaryFunction", "Arithmetic", 1, 1, INHERITED, "Elementary function", ("function", "exp", _MATH_FUNCTIONS)),
    setup=_width, output=_function_out, emit_c=_per_element(_function_c)))
register(BlockDef(
    make_spec("TrigFunction", "Arithmetic", 1, 1, INHERITED, "Trigonometric function", ("function", "sin", _TRIG_FUNCTIONS)),
    setup=_width, output=_function_out, emit_c=_per_element(_function_c)))


def _minmax_setup(s):
    if s.n_in == 1:
        return Setup(widths=(1,), derived={"reduce": True}, zero_crossings=s.widths_in[0] - 1)
    w = s.broadcast()
    return Setup(widths=(w,), derived={"reduce": False}, zero_crossings=(s.n_in - 1) * w)


def _minmax_choice(ctx) -> list:
    """Index of the selected input per output element (element index when reducing one input); None on a tie."""
    smaller = ctx.p["function"] == "min"

    def choose(values):
        best = 0
        for i in range(1, len(values)):
            if (values[i] < values[best]) if smaller else (values[i] > values[best]):
                best = i
        return None if any(i != best and values[i] == values[best] for i in range(len(values))) else best
    if ctx.p["reduce"]:
        return [choose(ctx.inputs(0))]
    return [choose([ctx.u(port, j) for port in range(len(ctx.win))]) for j in range(ctx.width)]


def _minmax_out(ctx):
    smaller = ctx.p["function"] == "min"
    if ctx.holding and ctx.mode and None not in ctx.mode:  # variable step: keep the selected input (M31 §4)
        if ctx.p["reduce"]:
            ctx.set(0, ctx.inputs(0)[ctx.mode[0]])
        else:
            for j, port in enumerate(ctx.mode):
                ctx.set(j, ctx.u(port, j))
        return
    if ctx.p["reduce"]:
        values = ctx.inputs(0)
        y = values[0]
        for u in values[1:]:
            if (u < y) if smaller else (u > y):
                y = u
        ctx.set(0, y)
        return
    ports = range(1, len(ctx.win))
    for j in range(ctx.width):
        y = ctx.u(0, j)
        for port in ports:
            u = ctx.u(port, j)
            if (u < y) if smaller else (u > y):
                y = u
        ctx.set(j, y)


def _minmax_zc(ctx):
    if ctx.p["reduce"]:
        values = ctx.inputs(0)
        return [u - values[0] for u in values[1:]]
    return [ctx.u(port, j) - ctx.u(0, j) for port in range(1, len(ctx.win)) for j in range(ctx.width)]


def _minmax_c(cc):
    relation = "<" if cc.p["function"] == "min" else ">"
    if cc.p["reduce"]:
        elements = [cc.u(0, j) for j in range(cc.win[0])]
        lines = ["{", f"    double y = {elements[0]};"]
        lines += [f"    if ({u} {relation} y) y = {u};" for u in elements[1:]]
        return CCode(output=lines + [f"    {cc.y()} = y;", "}"])
    lines = []
    for j in range(cc.width):
        lines += ["{", f"    double y = {cc.u(0, j)};"]
        lines += [f"    if ({cc.u(port, j)} {relation} y) y = {cc.u(port, j)};" for port in range(1, len(cc.win))]
        lines += [f"    {cc.y(j)} = y;", "}"]
    return CCode(output=lines)


register(BlockDef(
    make_spec("Extremum", "Arithmetic", -1, 1, INHERITED, "Minimum or maximum of the inputs (one input: of its elements)",
              ("function", "min", ("min", "max")), ("inputs", "2", COUNT)),
    setup=_minmax_setup, output=_minmax_out, emit_c=_minmax_c, zero_crossings=_minmax_zc,
    mode=lambda ctx: setattr(ctx, "mode", _minmax_choice(ctx)), ports=lambda p: (p["inputs"], 1)))


# ---------------------------------------------------------------------------
# Nonlinear


def _saturation_setup(s):
    s.require(s.params["lower"] <= s.params["upper"], "lower must not exceed upper")
    return Setup(widths=(s.widths_in[0],), zero_crossings=2 * s.widths_in[0])


def _saturation_out(ctx):
    upper, lower = ctx.p["upper"], ctx.p["lower"]
    if ctx.holding and ctx.mode:  # variable step: keep the region of the last major step
        for j, region in enumerate(ctx.mode):
            ctx.set(j, upper if region > 0 else (lower if region < 0 else ctx.u(0, j)))
        return
    for j in range(ctx.width):
        u = ctx.u(0, j)
        ctx.set(j, upper if u > upper else (lower if u < lower else u))


def _saturation_mode(ctx):
    upper, lower = ctx.p["upper"], ctx.p["lower"]
    ctx.mode = [1 if u > upper else (-1 if u < lower else 0) for u in (ctx.u(0, j) for j in range(ctx.width))]


def _saturation_c(cc, j):
    upper, lower = cc.lit(cc.p["upper"]), cc.lit(cc.p["lower"])
    return ["{", f"    const double u = {cc.u(0, j)};",
            f"    {cc.y(j)} = u > {upper} ? {upper} : (u < {lower} ? {lower} : u);", "}"]


register(BlockDef(
    make_spec("Saturation", "Nonlinearities", 1, 1, INHERITED, "Limits u to [lower, upper]",
              ("upper", "0.5", NUMBER), ("lower", "-0.5", NUMBER)),
    setup=_saturation_setup, output=_saturation_out, emit_c=_per_element(_saturation_c), mode=_saturation_mode,
    zero_crossings=lambda ctx: [value for j in range(ctx.width)
                                for value in (ctx.u(0, j) - ctx.p["upper"], ctx.u(0, j) - ctx.p["lower"])]))


def _deadzone_setup(s):
    s.require(s.params["start"] <= s.params["end"], "start must not exceed end")
    return Setup(widths=(s.widths_in[0],), zero_crossings=2 * s.widths_in[0])


def _deadzone_out(ctx):
    start, end = ctx.p["start"], ctx.p["end"]
    if ctx.holding and ctx.mode:  # variable step: keep the region of the last major step (M31 §4)
        for j, region in enumerate(ctx.mode):
            u = ctx.u(0, j)
            if region is None:
                region = 1 if u > end else (-1 if u < start else 0)
            ctx.set(j, u - end if region > 0 else (u - start if region < 0 else 0.0))
        return
    for j in range(ctx.width):
        u = ctx.u(0, j)
        ctx.set(j, u - end if u > end else (u - start if u < start else 0.0))


def _deadzone_c(cc, j):
    start, end = cc.lit(cc.p["start"]), cc.lit(cc.p["end"])
    return ["{", f"    const double u = {cc.u(0, j)};",
            f"    {cc.y(j)} = u > {end} ? u - {end} : (u < {start} ? u - {start} : 0.0);", "}"]


register(BlockDef(
    make_spec("DeadZone", "Nonlinearities", 1, 1, INHERITED, "Zero output within [start, end]",
              ("start", "-0.5", NUMBER), ("end", "0.5", NUMBER)),
    setup=_deadzone_setup, output=_deadzone_out, emit_c=_per_element(_deadzone_c),
    mode=lambda ctx: setattr(ctx, "mode", [None if u in (ctx.p["start"], ctx.p["end"]) else
                                           (1 if u > ctx.p["end"] else (-1 if u < ctx.p["start"] else 0))
                                           for u in (ctx.u(0, j) for j in range(ctx.width))]),
    zero_crossings=lambda ctx: [value for j in range(ctx.width)
                                for value in (ctx.u(0, j) - ctx.p["start"], ctx.u(0, j) - ctx.p["end"])]))


_VARIABLE_STEP = ("ode45", "ode23")


def _limiter_setup(s):
    p, w = s.params, s.widths_in[0]
    s.require(p["rising"] >= p["falling"], "rising must not be less than falling")
    if s.solver in _VARIABLE_STEP and s.rate == 0:
        # variable step, continuous rate (M31 §4): limit relative to the last major step by rate*(t - t_last);
        # x = [previous outputs (w), started, t_last]
        return Setup(widths=(w,), dinit=(0.0,) * (w + 2), derived={"rise": 0.0, "fall": 0.0, "elapsed": True})
    return Setup(widths=(w,), dinit=(0.0,) * (w + 1),
                 derived={"rise": p["rising"] * s.period, "fall": p["falling"] * s.period})


def _limiter_out(ctx):
    rise, fall, d, o, w = ctx.p["rise"], ctx.p["fall"], ctx.d, ctx.do, ctx.width
    started = d[o + w] != 0
    if ctx.p.get("elapsed") and started:
        elapsed = ctx.t - d[o + w + 1]
        rise, fall = ctx.p["rising"] * elapsed, ctx.p["falling"] * elapsed
    for j in range(w):
        u = ctx.u(0, j)
        if not started:
            ctx.set(j, u)
            continue
        previous = d[o + j]
        delta = u - previous
        ctx.set(j, previous + rise if delta > rise else (previous + fall if delta < fall else u))


def _limiter_update(ctx):
    d, o, w = ctx.d, ctx.do, ctx.width
    for j in range(w):
        d[o + j] = ctx.v[ctx.out[0] + j]
    d[o + w] = 1.0
    if ctx.p.get("elapsed"):
        d[o + w + 1] = ctx.t


def _limiter_c(cc):
    rise, fall, w = cc.lit(cc.p["rise"]), cc.lit(cc.p["fall"]), cc.width
    lines = []
    for j in range(w):
        y, u = cc.y(j), cc.u(0, j)
        lines += [f"if ({cc.x(w)} == 0) {{", f"    {y} = {u};", "} else {",
                  f"    const double previous = {cc.x(j)};", f"    const double delta = {u} - previous;",
                  f"    {y} = delta > {rise} ? previous + {rise} : (delta < {fall} ? previous + {fall} : {u});", "}"]
    update = [f"{cc.x(j)} = {cc.y(j)};" for j in range(w)] + [f"{cc.x(w)} = 1.0;"]
    return CCode(output=lines, update=update)


register(BlockDef(
    make_spec("RateLimiter", "Nonlinearities", 1, 1, INHERITED, "Limits the slope per sample period",
              ("rising", "1", NUMBER), ("falling", "-1", NUMBER)),
    setup=_limiter_setup, output=_limiter_out, update=_limiter_update, emit_c=_limiter_c))


def _relay_setup(s):
    s.require(s.params["on_point"] >= s.params["off_point"], "on_point must not be less than off_point")
    w = s.widths_in[0]
    return Setup(widths=(w,), dinit=(0.0,) * w, zero_crossings=2 * w)


def _relay_state(ctx, j):
    u = ctx.u(0, j)
    return 1.0 if u >= ctx.p["on_point"] else (0.0 if u <= ctx.p["off_point"] else ctx.d[ctx.do + j])


def _relay_out(ctx):
    on_value, off_value = ctx.p["on_value"], ctx.p["off_value"]
    if ctx.holding and ctx.mode:  # variable step: keep the switch position of the last major step (M31 §4)
        for j, on in enumerate(ctx.mode):
            if on is None:
                on = _relay_state(ctx, j)
            ctx.set(j, on_value if on != 0 else off_value)
        return
    for j in range(ctx.width):
        ctx.set(j, on_value if _relay_state(ctx, j) != 0 else off_value)


def _relay_update(ctx):
    states = [_relay_state(ctx, j) for j in range(ctx.width)]
    ctx.d[ctx.do:ctx.do + ctx.width] = states


def _relay_c(cc):
    p, output, update = cc.p, [], []
    on, off = cc.lit(p["on_point"]), cc.lit(p["off_point"])
    for j in range(cc.width):
        output += ["{", f"    const double u = {cc.u(0, j)};",
                   f"    const double on = u >= {on} ? 1.0 : (u <= {off} ? 0.0 : {cc.x(j)});",
                   f"    {cc.y(j)} = on != 0 ? {cc.lit(p['on_value'])} : {cc.lit(p['off_value'])};", "}"]
        update += ["{", f"    const double u = {cc.u(0, j)};",
                   f"    {cc.x(j)} = u >= {on} ? 1.0 : (u <= {off} ? 0.0 : {cc.x(j)});", "}"]
    return CCode(output=output, update=update)


register(BlockDef(
    make_spec("Relay", "Nonlinearities", 1, 1, INHERITED, "Switches on at on_point and off at off_point",
              ("on_point", "eps", NUMBER), ("off_point", "eps", NUMBER),
              ("on_value", "1", NUMBER), ("off_value", "0", NUMBER)),
    setup=_relay_setup, output=_relay_out, update=_relay_update, emit_c=_relay_c,
    mode=lambda ctx: setattr(ctx, "mode", [None if ctx.u(0, j) in (ctx.p["on_point"], ctx.p["off_point"]) else
                                           _relay_state(ctx, j) for j in range(ctx.width)]),
    zero_crossings=lambda ctx: [value for j in range(ctx.width)
                                for value in (ctx.u(0, j) - ctx.p["on_point"], ctx.u(0, j) - ctx.p["off_point"])]))


# ---------------------------------------------------------------------------
# Logic


def _relational_out(ctx):
    relation = _RELATIONS[ctx.p["operator"]]
    if ctx.holding and ctx.mode:  # variable step: keep the result of the last major step (M31 §4)
        for j, value in enumerate(ctx.mode):
            ctx.set(j, value if value is not None else (1.0 if relation(ctx.u(0, j), ctx.u(1, j)) else 0.0))
        return
    for j in range(ctx.width):
        ctx.set(j, 1.0 if relation(ctx.u(0, j), ctx.u(1, j)) else 0.0)


register(BlockDef(
    make_spec("Compare", "Comparisons", 2, 1, INHERITED, "1.0 if u1 <op> u2 else 0.0",
              ("operator", ">=", _RELATION_NAMES)),
    setup=lambda s: Setup(widths=(s.broadcast(),), zero_crossings=s.broadcast()), output=_relational_out,
    mode=lambda ctx: setattr(ctx, "mode", [None if ctx.u(0, j) == ctx.u(1, j) else
                                           (1.0 if _RELATIONS[ctx.p["operator"]](ctx.u(0, j), ctx.u(1, j)) else 0.0)
                                           for j in range(ctx.width)]),
    zero_crossings=lambda ctx: [ctx.u(0, j) - ctx.u(1, j) for j in range(ctx.width)],
    emit_c=_per_element(lambda cc, j: [
        f"{cc.y(j)} = {cc.u(0, j)} {_C_RELATIONS[cc.p['operator']]} {cc.u(1, j)} ? 1.0 : 0.0;"])))


def _logic_result(operator: str, count: int, n: int) -> bool:
    return {"AND": count == n, "OR": count > 0, "NAND": count != n, "NOR": count == 0, "XOR": count % 2 == 1,
            "NOT": count == 0}[operator]


def _logical_out(ctx):
    operator, n = ctx.p["operator"], len(ctx.win)
    for j in range(ctx.width):
        count = sum(1 for port in range(n) if ctx.u(port, j) != 0)
        ctx.set(j, 1.0 if _logic_result(operator, count, n) else 0.0)


def _logical_c(cc, j):
    n = len(cc.win)
    count = " + ".join(f"({cc.u(port, j)} != 0)" for port in range(n))
    test = {"AND": f"count == {n}", "OR": "count > 0", "NAND": f"count != {n}", "NOR": "count == 0",
            "XOR": "count % 2 == 1", "NOT": "count == 0"}[cc.p["operator"]]
    return ["{", f"    const int count = {count};", f"    {cc.y(j)} = {test} ? 1.0 : 0.0;", "}"]


register(BlockDef(
    make_spec("LogicGate", "Comparisons", -1, 1, INHERITED, "Logic on inputs != 0, result 1.0 or 0.0",
              ("operator", "AND", _LOGIC), ("inputs", "2", COUNT)),
    setup=_broadcast, output=_logical_out, emit_c=_per_element(_logical_c),
    ports=lambda p: (1, 1) if p["operator"] == "NOT" else (p["inputs"], 1)))


def _switch_setup(s):
    w = s.broadcast((0, 2))
    control = s.widths_in[1]
    s.require(control in (1, w), f"control input width {control} does not match data width {w}")
    return Setup(widths=(w,), zero_crossings=control)


def _switch_hit(criteria: str, u2: float, threshold: float) -> bool:
    if criteria == "u2>=Threshold":
        return u2 >= threshold
    return u2 > threshold if criteria == "u2>Threshold" else u2 != 0


def _switch_out(ctx):
    threshold, criteria = ctx.p["threshold"], ctx.p["criteria"]
    if ctx.holding and ctx.mode:  # variable step: keep the decision of the last major step
        for j in range(ctx.width):
            ctx.set(j, ctx.u(0, j) if ctx.mode[j if len(ctx.mode) > 1 else 0] else ctx.u(2, j))
        return
    for j in range(ctx.width):
        ctx.set(j, ctx.u(0, j) if _switch_hit(criteria, ctx.u(1, j), threshold) else ctx.u(2, j))


def _switch_c(cc, j):
    u2, threshold = cc.u(1, j), cc.lit(cc.p["threshold"])
    test = {"u2>=Threshold": f"{u2} >= {threshold}", "u2>Threshold": f"{u2} > {threshold}",
            "u2~=0": f"{u2} != 0"}[cc.p["criteria"]]
    return [f"{cc.y(j)} = {test} ? {cc.u(0, j)} : {cc.u(2, j)};"]


register(BlockDef(
    make_spec("Switch", "Comparisons", 3, 1, INHERITED, "u1 if criteria(u2) holds, else u3",
              ("threshold", "0", NUMBER), ("criteria", "u2>=Threshold", _CRITERIA)),
    setup=_switch_setup, output=_switch_out, emit_c=_per_element(_switch_c),
    mode=lambda ctx: setattr(ctx, "mode", [_switch_hit(ctx.p["criteria"], ctx.u(1, j), ctx.p["threshold"])
                                           for j in range(ctx.win[1])]),
    zero_crossings=lambda ctx: [ctx.u(1, j) - (0.0 if ctx.p["criteria"] == "u2~=0" else ctx.p["threshold"])
                                for j in range(ctx.win[1])]))


# ---------------------------------------------------------------------------
# Reset and external initial condition (Integrator, DiscreteIntegrator)


def _reset_ports(p) -> tuple[int | None, int | None]:
    port, reset_port, initial_port = 1, None, None
    if p["reset"] != "none":
        reset_port, port = port, port + 1
    if p["initial_source"] == "external":
        initial_port = port
    return reset_port, initial_port


def _reset_layout(s, w: int) -> dict:
    """Common setup of reset/x0 ports: port indices, reset width, state slots and feedthrough."""
    reset_port, initial_port = _reset_ports(s.params)
    wr = 0
    if reset_port is not None:
        wr = s.widths_in[reset_port]
        s.require(wr in (1, w), f"reset input width {wr} does not match width {w}")
    if initial_port is not None:
        wx = s.widths_in[initial_port]
        s.require(wx in (1, w), f"initial condition input width {wx} does not match width {w}")
    stateful = reset_port is not None or initial_port is not None
    return {"reset_port": reset_port, "initial_port": initial_port, "reset_width": wr, "reset_state": stateful}


def _rising(prev: float, r: float) -> bool:
    return (prev < 0 and r >= 0) or (prev == 0 and r > 0)


def _falling(prev: float, r: float) -> bool:
    return (prev > 0 and r <= 0) or (prev == 0 and r < 0)


def _edge(kind: str, prev: float, r: float) -> bool:
    if kind == "rising":
        return _rising(prev, r)
    if kind == "falling":
        return _falling(prev, r)
    return _rising(prev, r) or _falling(prev, r)


def _reset_hit(kind: str, started: bool, prev: float, r: float) -> bool:
    if kind == "level":
        return r != 0
    return started and _edge(kind, prev, r)


def _c_edge(kind: str, prev: str, r: str) -> str:
    rising = f"(({prev} < 0 && {r} >= 0) || ({prev} == 0 && {r} > 0))"
    falling = f"(({prev} > 0 && {r} <= 0) || ({prev} == 0 && {r} < 0))"
    return {"rising": rising, "falling": falling, "either": f"({rising} || {falling})"}[kind]


def _c_reset_hit(kind: str, started: str, prev: str, r: str) -> str:
    return f"{r} != 0" if kind == "level" else f"{started} && {_c_edge(kind, prev, r)}"


def _apply_resets(ctx, base: int, assign) -> None:
    """Python reset logic at a major step; ``base`` is the first reset slot in d, assign(j) resets element j."""
    p, d, w = ctx.p, ctx.d, ctx.width
    wr, kind, reset_port = p["reset_width"], p["reset"], p["reset_port"]
    external = p["initial_port"] is not None
    started = d[base + wr] != 0
    if wr == w and wr > 1:
        for j in range(w):
            r, prev = ctx.u(reset_port, j), d[base + j]
            if (external and not started) or _reset_hit(kind, started, prev, r):
                assign(j)
            d[base + j] = r
    else:
        event = external and not started
        if wr:
            r, prev = ctx.u(reset_port, 0), d[base]
            if _reset_hit(kind, started, prev, r):
                event = True
            d[base] = r
        if event:
            for j in range(w):
                assign(j)
    d[base + wr] = 1.0


def _c_resets(cc, base: int, assign) -> list[str]:
    """C counterpart of _apply_resets; assign(j) returns the statement resetting element j."""
    p, w = cc.p, cc.width
    wr, kind, reset_port = p["reset_width"], p["reset"], p["reset_port"]
    external = p["initial_port"] is not None
    started = f"d[{base + wr}]"
    lines = ["{", f"    const int started = {started} != 0;", "    (void)started;"]
    if wr == w and wr > 1:
        for j in range(w):
            test = _c_reset_hit(kind, "started", "prev", "r")
            if external:
                test = f"!started || ({test})"
            lines += ["    {", f"        const double r = {cc.u(reset_port, j)};",
                      f"        const double prev = d[{base + j}];", "        (void)prev;",
                      f"        if ({test}) {assign(j)}", f"        d[{base + j}] = r;", "    }"]
    else:
        lines.append(f"    int event = {'!started' if external else '0'};")
        if wr:
            lines += ["    {", f"        const double r = {cc.u(reset_port, 0)};",
                      f"        const double prev = d[{base}];", "        (void)prev;",
                      f"        if ({_c_reset_hit(kind, 'started', 'prev', 'r')}) event = 1;",
                      f"        d[{base}] = r;", "    }"]
        lines.append("    if (event) {")
        lines += [f"        {assign(j)}" for j in range(w)]
        lines.append("    }")
    return lines + [f"    {started} = 1.0;", "}"]


# ---------------------------------------------------------------------------
# Continuous


def _clamp(x: float, lower: float, upper: float) -> float:
    return upper if x > upper else (lower if x < lower else x)


def _integrator_setup(s):
    p, w = s.params, s.widths_in[0]
    s.require(p["lower"] <= p["upper"], "lower must not exceed upper")
    layout = _reset_layout(s, w)
    initial = _spread(_vector_param(s, "initial", w), w)
    cinit = tuple(min(max(value, p["lower"]), p["upper"]) for value in initial)
    wr = layout["reset_width"]
    dinit = (0.0,) * (wr + 1) if layout["reset_state"] else ()
    limits = w * (math.isfinite(p["upper"]) + math.isfinite(p["lower"]))
    edge = {"rising": "rising", "falling": "falling"}.get(p["reset"], "either")
    return Setup(widths=(w,), cinit=cinit, dinit=dinit, feedthrough=(False,) + (True,) * (s.n_in - 1),
                 derived={**layout, "initial_values": cinit}, zero_crossings=limits + wr,
                 zc_directions=("either",) * limits + (edge,) * wr)


def _integrator_out(ctx):
    c, co = ctx.c, ctx.co
    if ctx.p["reset_state"] and ctx.major:
        p = ctx.p
        lower, upper = p["lower"], p["upper"]
        if p["initial_port"] is not None:
            port = p["initial_port"]
            def assign(j): c[co + j] = _clamp(ctx.u(port, j), lower, upper)
        else:
            values = p["initial_values"]
            def assign(j): c[co + j] = values[j]
        _apply_resets(ctx, ctx.do, assign)
    for j in range(ctx.width):
        ctx.set(j, c[co + j])


def _integrator_derivative(ctx, dx):
    upper, lower, c, co = ctx.p["upper"], ctx.p["lower"], ctx.c, ctx.co
    if ctx.holding and ctx.mode:  # variable step: a limited element stays limited during the stages
        for j in range(ctx.csize):
            dx[co + j] = 0.0 if ctx.mode[j] else ctx.u(0, j)
        return
    for j in range(ctx.csize):
        u, x = ctx.u(0, j), c[co + j]
        dx[co + j] = 0.0 if (x >= upper and u > 0) or (x <= lower and u < 0) else u


def _integrator_project(ctx):
    upper, lower, c, co = ctx.p["upper"], ctx.p["lower"], ctx.c, ctx.co
    for j in range(ctx.csize):
        c[co + j] = upper if c[co + j] > upper else (lower if c[co + j] < lower else c[co + j])


def _integrator_mode(ctx):
    upper, lower, c, co = ctx.p["upper"], ctx.p["lower"], ctx.c, ctx.co
    ctx.mode = [1 if c[co + j] >= upper and ctx.u(0, j) > 0 else (-1 if c[co + j] <= lower and ctx.u(0, j) < 0 else 0)
                for j in range(ctx.csize)]


def _integrator_zc(ctx):
    """Free element: x - limit (reaching it); limited element (mode): -u at upper / u at lower (leaving it)."""
    p, c, co = ctx.p, ctx.c, ctx.co
    mode = ctx.mode or [0] * ctx.csize
    values = []
    for j in range(ctx.csize):
        if math.isfinite(p["upper"]):
            values.append(-ctx.u(0, j) if mode[j] > 0 else c[co + j] - p["upper"])
        if math.isfinite(p["lower"]):
            values.append(ctx.u(0, j) if mode[j] < 0 else c[co + j] - p["lower"])
    if p["reset_width"]:
        values += [ctx.u(p["reset_port"], j) for j in range(p["reset_width"])]
    return values


def _integrator_c(cc):
    p, w = cc.p, cc.width
    upper, lower = cc.lit(p["upper"]), cc.lit(p["lower"])
    minor = [f"{cc.y(j)} = {cc.xc(j)};" for j in range(w)]
    output = minor
    if p["reset_state"]:
        if p["initial_port"] is not None:
            def assign(j):
                x0 = cc.u(p["initial_port"], j)
                return f"{cc.xc(j)} = {x0} > {upper} ? {upper} : ({x0} < {lower} ? {lower} : {x0});"
        else:
            def assign(j):
                return f"{cc.xc(j)} = {cc.lit(p['initial_values'][j])};"
        output = _c_resets(cc, cc.do, assign) + minor
    derivative = []
    for j in range(w):
        derivative += ["{", f"    const double u = {cc.u(0, j)};", f"    const double x = {cc.xc(j)};",
                       f"    {cc.dx(j)} = (x >= {upper} && u > 0) || (x <= {lower} && u < 0) ? 0.0 : u;", "}"]
    project = [f"{cc.xc(j)} = {cc.xc(j)} > {upper} ? {upper} : ({cc.xc(j)} < {lower} ? {lower} : {cc.xc(j)});"
               for j in range(w)]
    return CCode(output=output, minor=minor, derivative=derivative, project=project)


def _reset_port_rule(p):
    reset_port, initial_port = _reset_ports(p)
    return 1 + (reset_port is not None) + (initial_port is not None), 1


register(BlockDef(
    make_spec("Integrator", "Continuous-Time", -1, 1, CONTINUOUS,
              "Integral of u, limited to [lower, upper]; optional reset (input 2) and external x0 (next input)",
              ("initial", "0", NUMERIC), ("upper", "inf", NUMBER), ("lower", "-inf", NUMBER),
              ("reset", "none", _RESETS), ("initial_source", "internal", _SOURCES)),
    setup=_integrator_setup, output=_integrator_out, derivative=_integrator_derivative, project=_integrator_project,
    mode=_integrator_mode,
    zero_crossings=_integrator_zc, emit_c=_integrator_c, ports=_reset_port_rule, states="continuous"))


def _derivative_setup(s):
    w = s.widths_in[0]
    return Setup(widths=(w,), dinit=(0.0,) * (w + 1))


def _derivative_out(ctx):
    d, o, w, h = ctx.d, ctx.do, ctx.width, ctx.h
    for j in range(w):
        ctx.set(j, (ctx.u(0, j) - d[o + j]) / h if d[o + w] != 0 else 0.0)


def _derivative_update(ctx):
    d, o, w = ctx.d, ctx.do, ctx.width
    for j in range(w):
        d[o + j] = ctx.u(0, j)
    d[o + w] = 1.0


def _derivative_c(cc):
    w = cc.width
    output = [f"{cc.y(j)} = {cc.x(w)} != 0 ? ({cc.u(0, j)} - {cc.x(j)}) / {cc.lit(cc.h)} : 0.0;" for j in range(w)]
    return CCode(output=output, update=[f"{cc.x(j)} = {cc.u(0, j)};" for j in range(w)] + [f"{cc.x(w)} = 1.0;"])


register(BlockDef(
    make_spec("Derivative", "Continuous-Time", 1, 1, CONTINUOUS, "Backward difference over the base step"),
    setup=_derivative_setup, output=_derivative_out, update=_derivative_update, emit_c=_derivative_c,
    states="continuous", major_only=True))


# -- linear time-invariant blocks --------------------------------------------------------------


def _strip(values) -> list[float]:
    values = list(values)
    while values and values[0] == 0:
        values.pop(0)
    return values


def _tf2ss(s, numerator, denominator) -> dict:
    den, num = _strip(denominator), _strip(numerator)
    if not den:
        raise ModelError(f"Block {s.path!r}: denominator must not be zero")
    if len(num) > len(den):
        raise ModelError(f"Block {s.path!r}: transfer function must be proper (deg numerator <= deg denominator)")
    n, lead = len(den) - 1, den[0]
    a = [value / lead for value in den]
    b = [0.0] * (n + 1 - len(num)) + [value / lead for value in num]
    rows = tuple(tuple(-a[j + 1] if i == 0 else (1.0 if j == i - 1 else 0.0) for j in range(n)) for i in range(n))
    return {"A": rows, "B": tuple(1.0 if i == 0 else 0.0 for i in range(n)),
            "C": tuple(b[j + 1] - a[j + 1] * b[0] for j in range(n)), "D": b[0]}


def _tf_setup(s):
    p, w, kind = s.params, s.widths_in[0], s.kind
    num, den = p["numerator"], p["denominator"]
    if kind == "DiscreteFilter":
        s.require(bool(den) and den[0] != 0, "the first denominator coefficient must not be zero")
        size = max(len(num), len(den))
        num, den = num + (0.0,) * (size - len(num)), den + (0.0,) * (size - len(den))
    derived = _tf2ss(s, num, den)
    states = (0.0,) * (len(derived["B"]) * w)
    continuous = kind == "TransferFunction"
    return Setup(widths=(w,), dinit=() if continuous else states, cinit=states if continuous else (),
                 feedthrough=derived["D"] != 0, derived=derived)


def _tf_state(ctx):
    return (ctx.c, ctx.co) if ctx.kind == "TransferFunction" else (ctx.d, ctx.do)


def _tf_out(ctx):
    p = ctx.p
    cc, dd, n = p["C"], p["D"], len(p["B"])
    x, base = _tf_state(ctx)
    for e in range(ctx.width):
        offset = base + e * n
        y = 0.0
        for j in range(n):
            y += cc[j] * x[offset + j]
        if dd != 0:
            y += dd * ctx.u(0, e)
        ctx.set(e, y)


def _tf_step(ctx) -> list[float]:
    a, b = ctx.p["A"], ctx.p["B"]
    n = len(b)
    x, base = _tf_state(ctx)
    result = []
    for e in range(ctx.width):
        offset, u = base + e * n, ctx.u(0, e)
        for i in range(n):
            total = 0.0
            row = a[i]
            for j in range(n):
                total += row[j] * x[offset + j]
            result.append(total + b[i] * u)
    return result


def _tf_derivative(ctx, dx):
    dx[ctx.co:ctx.co + ctx.csize] = _tf_step(ctx)


def _tf_update(ctx):
    if ctx.dsize:
        ctx.d[ctx.do:ctx.do + ctx.dsize] = _tf_step(ctx)


def _lti_rows(cc, a, b_rows, x: str, base: int, inputs, target) -> list[str]:
    """xn[i] = sum_j A[i][j]*x[j] + sum_k B[i][k]*u[k], written to target(i) (no terms skipped)."""
    lines = []
    for i in range(len(a) if a else len(b_rows)):
        lines += ["{", "    double total = 0.0;"]
        lines += [f"    total = total + {cc.lit(a[i][j])} * {x}[{base + j}];" for j in range(len(a))]
        row = b_rows[i]
        lines += [f"    total = total + {cc.lit(row[k])} * {inputs[k]};" for k in range(len(row) - 1)]
        lines += [f"    {target(i)} = total + {cc.lit(row[-1])} * {inputs[len(row) - 1]};", "}"]
    return lines


def _tf_c(cc):
    p = cc.p
    c_row, dd, b, n = p["C"], p["D"], p["B"], len(p["B"])
    continuous = cc.kind == "TransferFunction"
    x, base = ("c", cc.co) if continuous else ("d", cc.do)
    output, update, derivative = [], [], []
    for e in range(cc.width):
        offset, u = base + e * n, cc.u(0, e)
        output += ["{", "    double y = 0.0;"]
        output += [f"    y = y + {cc.lit(c_row[j])} * {x}[{offset + j}];" for j in range(n)]
        if dd != 0:
            output.append(f"    y = y + {cc.lit(dd)} * {u};")
        output += [f"    {cc.y(e)} = y;", "}"]
        if not n:
            continue
        rows = tuple((value,) for value in b)
        if continuous:
            derivative += _lti_rows(cc, p["A"], rows, "c", offset, [u], lambda i, o=offset: f"dx[{o + i}]")
        else:
            body = _lti_rows(cc, p["A"], rows, "d", offset, [u], lambda i: f"xn[{i}]")
            update += ["{", f"    double xn[{n}];"] + ["    " + line for line in body]
            update += [f"    d[{offset + i}] = xn[{i}];" for i in range(n)] + ["}"]
    return CCode(output=output, update=update, derivative=derivative)


for _kind, _category, _sample, _description, _den in (
        ("TransferFunction", "Continuous-Time", CONTINUOUS, "num(s)/den(s), descending powers of s", "[1 1]"),
        ("DiscreteTransferFunction", "Discrete-Time", DISCRETE, "num(z)/den(z), descending powers of z", "[1 0.5]"),
        ("DiscreteFilter", "Discrete-Time", DISCRETE, "num/den in ascending powers of z^-1", "[1 0.5]")):
    _continuous = _kind == "TransferFunction"
    register(BlockDef(
        make_spec(_kind, _category, 1, 1, _sample, _description + " (per element for vector inputs)",
                  ("numerator", "[1]", VECTOR), ("denominator", _den, VECTOR)),
        setup=_tf_setup, output=_tf_out, emit_c=_tf_c,
        derivative=_tf_derivative if _continuous else None, update=None if _continuous else _tf_update,
        states="continuous" if _continuous else "discrete"))


def _ss_setup(s):
    p, path = s.params, s.path
    a, b, c, d = (p[name] for name in "ABCD")
    n = len(a)
    s.require(all(len(row) == n for row in a), "A must be square")
    if n == 0:
        s.require(not b and not c, "B and C must be empty when A is empty")
        s.require(bool(d), "D must not be empty when the system has no states")
        r, m = len(d), len(d[0])
    else:
        if len(b) == 1 and n > 1 and len(b[0]) == n:
            b = tuple((value,) for value in b[0])  # SISO row vector written for the column B
        s.require(len(b) == n, f"B must have {n} row(s) (one per state)")
        m = len(b[0])
        if len(c) == n and n > 1 and all(len(row) == 1 for row in c):
            c = (tuple(row[0] for row in c),)  # SISO column vector written for the row C
        s.require(bool(c) and all(len(row) == n for row in c), f"C must have {n} column(s) (one per state)")
        r = len(c)
    if len(d) == 1 and len(d[0]) == 1 and d[0][0] == 0 and (r, m) != (1, 1):
        d = tuple((0.0,) * m for _ in range(r))
    s.require(len(d) == r and all(len(row) == m for row in d), f"D must be {r}x{m}")
    s.require(s.widths_in[0] == m, f"input width {s.widths_in[0]} does not match the {m} column(s) of B/D")
    initial = p["initial"]
    if len(initial) == 1:
        initial = initial * n
    s.require(len(initial) == n, f"initial must be a scalar or have {n} element(s)")
    feedthrough = any(value != 0 for row in d for value in row)
    continuous = s.kind == "StateSpace"
    states = tuple(initial)
    return Setup(widths=(r,), dinit=() if continuous else states, cinit=states if continuous else (),
                 feedthrough=feedthrough, derived={"A": a, "B": b, "C": c, "D": d, "states": n})


def _ss_state(ctx):
    return (ctx.c, ctx.co) if ctx.kind == "StateSpace" else (ctx.d, ctx.do)


def _ss_out(ctx):
    p = ctx.p
    c, d, n = p["C"], p["D"], p["states"]
    x, base = _ss_state(ctx)
    for i in range(len(d)):
        y = 0.0
        if n:
            row = c[i]
            for j in range(n):
                y += row[j] * x[base + j]
        for k, value in enumerate(d[i]):
            if value != 0:
                y += value * ctx.u(0, k)
        ctx.set(i, y)


def _ss_step(ctx) -> list[float]:
    a, b = ctx.p["A"], ctx.p["B"]
    n = len(a)
    x, base = _ss_state(ctx)
    inputs = ctx.inputs(0)
    result = []
    for i in range(n):
        total = 0.0
        row = a[i]
        for j in range(n):
            total += row[j] * x[base + j]
        for k, value in enumerate(b[i]):
            total = total + value * inputs[k]
        result.append(total)
    return result


def _ss_derivative(ctx, dx):
    dx[ctx.co:ctx.co + ctx.csize] = _ss_step(ctx)


def _ss_update(ctx):
    if ctx.dsize:
        ctx.d[ctx.do:ctx.do + ctx.dsize] = _ss_step(ctx)


def _ss_c(cc):
    p = cc.p
    a, b, c, d, n = p["A"], p["B"], p["C"], p["D"], p["states"]
    continuous = cc.kind == "StateSpace"
    x, base = ("c", cc.co) if continuous else ("d", cc.do)
    inputs = [cc.u(0, k) for k in range(cc.win[0])]
    output = []
    for i in range(len(d)):
        output += ["{", "    double y = 0.0;"]
        if n:
            output += [f"    y = y + {cc.lit(c[i][j])} * {x}[{base + j}];" for j in range(n)]
        output += [f"    y = y + {cc.lit(value)} * {inputs[k]};" for k, value in enumerate(d[i]) if value != 0]
        output += [f"    {cc.y(i)} = y;", "}"]
    if not n:
        return CCode(output=output)
    if continuous:
        return CCode(output=output, derivative=_lti_rows(cc, a, b, "c", base, inputs, lambda i: f"dx[{base + i}]"))
    body = _lti_rows(cc, a, b, "d", base, inputs, lambda i: f"xn[{i}]")
    update = ["{", f"    double xn[{n}];"] + ["    " + line for line in body]
    return CCode(output=output, update=update + [f"    d[{base + i}] = xn[{i}];" for i in range(n)] + ["}"])


for _kind, _category, _sample, _description, _a in (
        ("StateSpace", "Continuous-Time", CONTINUOUS, "dx = Ax + Bu, y = Cx + Du (MIMO)", "-1"),
        ("DiscreteStateSpace", "Discrete-Time", DISCRETE, "x' = Ax + Bu, y = Cx + Du (MIMO)", "0.5")):
    _continuous = _kind == "StateSpace"
    register(BlockDef(
        make_spec(_kind, _category, 1, 1, _sample, _description, ("A", _a, MATRIX), ("B", "1", MATRIX),
                  ("C", "1", MATRIX), ("D", "0", MATRIX), ("initial", "0", VECTOR)),
        setup=_ss_setup, output=_ss_out, emit_c=_ss_c,
        derivative=_ss_derivative if _continuous else None, update=None if _continuous else _ss_update,
        states="continuous" if _continuous else "discrete"))


def _delay_setup(s):
    p, h, w = s.params, s.h, s.widths_in[0]
    s.require(p["delay"] >= 0 and math.isfinite(p["delay"]), "delay must be finite and non-negative")
    if s.solver in _VARIABLE_STEP:
        # variable step (M31 §4): history of (t, u) at the accepted major steps in ``ctx.store``, linear
        # interpolation at t - delay, ``initial`` before start_time; evaluated in stages too; the state holds
        # the time of the last history entry. Blocks deriving ``max_step_limit`` bound the auto max_step.
        derived = {"varstep": True, "steps": 0, "fraction": 0.0, "length": 0}
        if p["delay"] > 0:
            derived["max_step_limit"] = p["delay"]
        return Setup(widths=(w,), dinit=(0.0,), feedthrough=p["delay"] == 0, derived=derived, major_only=False)
    ratio = p["delay"] / h
    if abs(ratio - round(ratio)) <= 1e-9 * max(1.0, ratio):
        ratio = float(round(ratio))
    steps = math.floor(ratio)
    fraction = ratio - steps
    length = steps + (1 if fraction > 0 else 0)
    s.require(length * w <= 1_000_000, "delay buffer exceeds 1000000 base steps")
    return Setup(widths=(w,), dinit=(p["initial"],) * (length * w), feedthrough=steps == 0,
                 derived={"steps": steps, "fraction": fraction, "length": length})


def _delay_history_out(ctx):
    p = ctx.p
    delay = p["delay"]
    if delay == 0:
        for e in range(ctx.width):
            ctx.set(e, ctx.u(0, e))
        return
    history = ctx.store.get("history")
    tau = ctx.t - delay
    if history is None or tau < history[0][history[2]]:
        for e in range(ctx.width):
            ctx.set(e, p["initial"])
        return
    times, rows, first = history
    i = bisect.bisect_right(times, tau, first) - 1
    if i >= len(times) - 1:
        values = rows[-1]
    else:
        t0, t1 = times[i], times[i + 1]
        fraction = (tau - t0) / (t1 - t0)
        values = [a + (b - a) * fraction for a, b in zip(rows[i], rows[i + 1])]
    ctx.set_outputs(values)


def _delay_history_update(ctx):
    history = ctx.store.setdefault("history", [[], [], 0])
    times, rows = history[0], history[1]
    t = ctx.t
    if times and t <= times[-1]:
        times.pop()
        rows.pop()
    times.append(t)
    rows.append([ctx.u(0, e) for e in range(ctx.width)])
    ctx.d[ctx.do] = t
    # drop entries older than the one just before t - delay (the stages never look further back)
    first = bisect.bisect_right(times, t - ctx.p["delay"], history[2]) - 1
    if first > history[2]:
        history[2] = first
    if history[2] > 4096 and history[2] * 2 > len(times):
        del times[:history[2]]
        del rows[:history[2]]
        history[2] = 0


def _delay_out(ctx):
    if ctx.p.get("varstep"):
        _delay_history_out(ctx)
        return
    p, d = ctx.p, ctx.d
    steps, fraction, length = p["steps"], p["fraction"], p["length"]
    for e in range(ctx.width):
        base = ctx.do + e * length

        def sample(i):
            return ctx.u(0, e) if i == 0 else d[base + i - 1]
        ctx.set(e, sample(steps) if fraction == 0 else
                (1.0 - fraction) * sample(steps) + fraction * sample(steps + 1))


def _delay_update(ctx):
    if ctx.p.get("varstep"):
        _delay_history_update(ctx)
        return
    length, d = ctx.p["length"], ctx.d
    if not length:
        return
    for e in range(ctx.width):
        base = ctx.do + e * length
        d[base + 1:base + length] = d[base:base + length - 1]
        d[base] = ctx.u(0, e)


def _delay_c(cc):
    p = cc.p
    steps, fraction, length = p["steps"], p["fraction"], p["length"]
    output, update = [], []
    for e in range(cc.width):
        base, u = cc.do + e * length, cc.u(0, e)

        def sample(i: int) -> str:
            return u if i == 0 else f"d[{base + i - 1}]"
        if fraction == 0:
            output.append(f"{cc.y(e)} = {sample(steps)};")
        else:
            output.append(f"{cc.y(e)} = {cc.lit(1.0 - fraction)} * {sample(steps)} + "
                          f"{cc.lit(fraction)} * {sample(steps + 1)};")
        if length:
            if length > 1:
                update.append(f"memmove(&d[{base + 1}], &d[{base}], {length - 1} * sizeof(double));")
            update.append(f"d[{base}] = {u};")
    return CCode(output=output, update=update)


register(BlockDef(
    make_spec("TransportDelay", "Continuous-Time", 1, 1, CONTINUOUS, "u(t - delay), buffered on the base step",
              ("delay", "1", NUMBER), ("initial", "0", NUMBER)),
    setup=_delay_setup, output=_delay_out, update=_delay_update, emit_c=_delay_c, states="continuous",
    major_only=True))


# ---------------------------------------------------------------------------
# Discrete


def _memory_setup(s):
    w = s.widths_in[0]
    initial = _spread(_vector_param(s, "initial", w), w)
    return Setup(widths=(w,), dinit=initial, feedthrough=False)


def _memory_out(ctx):
    d, o = ctx.d, ctx.do
    for j in range(ctx.width):
        ctx.set(j, d[o + j])


def _memory_update(ctx):
    d, o = ctx.d, ctx.do
    for j in range(ctx.width):
        d[o + j] = ctx.u(0, j)


def _memory_c(cc):
    return CCode(output=[f"{cc.y(j)} = {cc.x(j)};" for j in range(cc.width)],
                 update=[f"{cc.x(j)} = {cc.u(0, j)};" for j in range(cc.width)])


register(BlockDef(
    make_spec("SampleDelay", "Discrete-Time", 1, 1, DISCRETE, "Input of the previous sample", ("initial", "0", NUMERIC)),
    setup=_memory_setup, output=_memory_out, update=_memory_update, emit_c=_memory_c, states="discrete"))


def _copy_out(ctx):
    for j in range(ctx.width):
        ctx.set(j, ctx.u(0, j))


_copy_c = _per_element(lambda cc, j: [f"{cc.y(j)} = {cc.u(0, j)};"])

register(BlockDef(
    make_spec("SampleHold", "Discrete-Time", 1, 1, DISCRETE, "Samples and holds u"),
    setup=_width, output=_copy_out, emit_c=_copy_c, states="discrete"))


def _dintegrator_setup(s):
    p, w = s.params, s.widths_in[0]
    layout = _reset_layout(s, w)
    initial = _spread(_vector_param(s, "initial", w), w)
    factor = p["gain"] * s.period
    wr = layout["reset_width"]
    dinit = initial + ((0.0,) * (wr + 1) if layout["reset_state"] else ())
    return Setup(widths=(w,), dinit=dinit,
                 feedthrough=(p["method"] != "ForwardEuler",) + (True,) * (s.n_in - 1),
                 derived={**layout, "initial_values": initial,
                          "factor": factor * 0.5 if p["method"] == "Trapezoidal" else factor})


def _dintegrator_out(ctx):
    p, d, o, w = ctx.p, ctx.d, ctx.do, ctx.width
    if p["reset_state"]:
        if p["initial_port"] is not None:
            port = p["initial_port"]
            def assign(j): d[o + j] = ctx.u(port, j)
        else:
            values = p["initial_values"]
            def assign(j): d[o + j] = values[j]
        _apply_resets(ctx, o + w, assign)
    factor = p["factor"]
    for j in range(w):
        ctx.set(j, d[o + j] if p["method"] == "ForwardEuler" else d[o + j] + factor * ctx.u(0, j))


def _dintegrator_update(ctx):
    p, d, o = ctx.p, ctx.d, ctx.do
    factor, method = p["factor"], p["method"]
    for j in range(ctx.width):
        if method == "ForwardEuler":
            d[o + j] = d[o + j] + factor * ctx.u(0, j)
        elif method == "BackwardEuler":
            d[o + j] = ctx.v[ctx.out[0] + j]
        else:
            d[o + j] = ctx.v[ctx.out[0] + j] + factor * ctx.u(0, j)


def _dintegrator_c(cc):
    p, w = cc.p, cc.width
    factor, method = cc.lit(p["factor"]), p["method"]
    output = []
    if p["reset_state"]:
        if p["initial_port"] is not None:
            def assign(j):
                return f"{cc.x(j)} = {cc.u(p['initial_port'], j)};"
        else:
            def assign(j):
                return f"{cc.x(j)} = {cc.lit(p['initial_values'][j])};"
        output = _c_resets(cc, cc.do + w, assign)
    update = []
    for j in range(w):
        if method == "ForwardEuler":
            output.append(f"{cc.y(j)} = {cc.x(j)};")
            update.append(f"{cc.x(j)} = {cc.x(j)} + {factor} * {cc.u(0, j)};")
        else:
            output.append(f"{cc.y(j)} = {cc.x(j)} + {factor} * {cc.u(0, j)};")
            update.append(f"{cc.x(j)} = {cc.y(j)};" if method == "BackwardEuler"
                          else f"{cc.x(j)} = {cc.y(j)} + {factor} * {cc.u(0, j)};")
    return CCode(output=output, update=update)


register(BlockDef(
    make_spec("DiscreteIntegrator", "Discrete-Time", -1, 1, DISCRETE,
              "Discrete-time integration of u; optional reset (input 2) and external x0 (next input)",
              ("gain", "1", NUMBER), ("initial", "0", NUMERIC), ("method", "ForwardEuler", _METHODS),
              ("reset", "none", _RESETS), ("initial_source", "internal", _SOURCES)),
    setup=_dintegrator_setup, output=_dintegrator_out, update=_dintegrator_update, emit_c=_dintegrator_c,
    ports=_reset_port_rule, states="discrete"))

register(BlockDef(
    make_spec("Memory", "Discrete-Time", 1, 1, DISCRETE, "Input of the previous major step", ("initial", "0", NUMERIC)),
    setup=_memory_setup, output=_memory_out, update=_memory_update, emit_c=_memory_c, states="discrete"))


# ---------------------------------------------------------------------------
# Sinks


def _outport_setup(s):
    w = s.widths_in[0]
    initial = _spread(_vector_param(s, "initial", w), w)
    return Setup(widths=(w,), output_init=initial, derived={"initial_values": initial},
                 names=(s.names_in[0],))  # passes a bus through (conditional submodel outputs, M31 §4)


register(BlockDef(
    make_spec("Output", "Outputs", 1, 0, INHERITED, "Model or submodel output",
              ("port", "", PORT), ("when_disabled", "held", ("held", "reset")), ("initial", "0", NUMERIC)),
    setup=_outport_setup, output=_copy_out, emit_c=_copy_c))
register(BlockDef(
    make_spec("VariableSink", "Outputs", 1, 0, INHERITED, "Logs u as a workspace variable", ("name", "simout", NAME)),
    setup=lambda s: Setup(widths=()), log="signal", log_name="name"))
register(BlockDef(
    make_spec("SignalPlot", "Outputs", -1, 0, INHERITED, "Logs and displays its inputs", ("inputs", "1", COUNT)),
    setup=lambda s: Setup(widths=()), ports=lambda p: (p["inputs"], 0), log="matrix"))
register(BlockDef(
    make_spec("Discard", "Outputs", 1, 0, INHERITED, "Ignores its input"), setup=lambda s: Setup(widths=())))


# ---------------------------------------------------------------------------
# Signal routing


def _mux_out(ctx):
    j = 0
    for port in range(len(ctx.win)):
        for value in ctx.inputs(port):
            ctx.set(j, value)
            j += 1


def _mux_c(cc):
    elements = [cc.u(port, j) for port in range(len(cc.win)) for j in range(cc.win[port])]
    return CCode(output=[f"{cc.y(j)} = {u};" for j, u in enumerate(elements)])


register(BlockDef(
    make_spec("VectorJoin", "Wiring", -1, 1, INHERITED, "Concatenates its inputs into one vector",
              ("inputs", "2", COUNT)),
    setup=lambda s: Setup(widths=(sum(s.widths_in),)), output=_mux_out, emit_c=_mux_c,
    ports=lambda p: (p["inputs"], 1)))


def _indices(s, name: str, values, limit: int | None = None) -> tuple[int, ...]:
    result = []
    for value in values:
        s.require(value == int(value) and value >= 1, f"{name} must contain positive integers, got {value!r}")
        s.require(limit is None or value <= limit, f"{name} element {int(value)} exceeds the input width {limit}")
        result.append(int(value))
    return tuple(result)


def _demux_setup(s):
    total, widths = s.widths_in[0], s.params["widths"]
    if widths:
        widths = _indices(s, "widths", widths)
        s.require(sum(widths) == total, f"widths {list(widths)} do not add up to the input width {total}")
    else:
        n = s.params["outputs"]
        s.require(total % n == 0, f"input width {total} cannot be split evenly into {n} outputs")
        widths = (total // n,) * n
    return Setup(widths=widths)


def _demux_out(ctx):
    j = 0
    for o, width in enumerate(ctx.wout):
        for i in range(width):
            ctx.set(i, ctx.u(0, j), o)
            j += 1


def _demux_c(cc):
    lines, j = [], 0
    for o, width in enumerate(cc.wout):
        for i in range(width):
            lines.append(f"{cc.y(i, o)} = {cc.u(0, j)};")
            j += 1
    return CCode(output=lines)


register(BlockDef(
    make_spec("VectorSplit", "Wiring", 1, -1, INHERITED, "Splits a vector evenly or by widths",
              ("outputs", "2", COUNT), ("widths", "[]", VECTOR)),
    setup=_demux_setup, output=_demux_out, emit_c=_demux_c,
    ports=lambda p: (1, len(p["widths"]) if p["widths"] else p["outputs"])))


def _selector_setup(s):
    indices = s.params["indices"]
    s.require(bool(indices), "indices must not be empty")
    indices = _indices(s, "indices", indices, s.widths_in[0])
    return Setup(widths=(len(indices),), derived={"positions": tuple(i - 1 for i in indices)})


def _selector_out(ctx):
    v, offset = ctx.v, ctx.inp[0]
    for j, position in enumerate(ctx.p["positions"]):
        ctx.set(j, v[offset + position])


register(BlockDef(
    make_spec("Selector", "Wiring", 1, 1, INHERITED, "Selects elements (1-based indices)",
              ("indices", "[1]", VECTOR)),
    setup=_selector_setup, output=_selector_out,
    emit_c=lambda cc: CCode(output=[f"{cc.y(j)} = v[{cc.inp[0] + position}];"
                                    for j, position in enumerate(cc.p["positions"])])))

register(BlockDef(make_spec("TagSend", "Wiring", 1, 0, INHERITED, "Sends its input to TagReceive blocks with the tag",
                            ("tag", "A", NAME), ("visibility", "local", ("local", "global")))))
register(BlockDef(make_spec("TagReceive", "Wiring", 0, 1, INHERITED, "Receives the signal of the TagSend with the tag",
                            ("tag", "A", NAME))))


# ---------------------------------------------------------------------------
# Conditional submodels (EnableInput, TriggerInput) and the Submodel itself
#
# The compiler adds ``_final`` (True for the port that decides the group's activity: the TriggerInput if
# present, else the EnableInput) before setup and ``_info`` (``model.Group``) after state allocation.


def _finalize(ctx, info, on: bool, slot: int) -> None:
    active, d, c, v = ctx.run.active, ctx.d, ctx.c, ctx.v
    was = d[slot] != 0
    if on and not was and info.reset_states:
        for offset, values in info.dreset:
            d[offset:offset + len(values)] = values
        for offset, values in info.creset:
            c[offset:offset + len(values)] = values
    if not on and was:
        for offset, values in info.oreset:
            v[offset:offset + len(values)] = values
        for other in info.slots:
            d[other] = 0.0
    d[slot] = 1.0 if on else 0.0
    active[info.index] = on
    if not on:
        for group in info.descendants:
            active[group] = False


def _c_finalize(cc, info, on: str, slot: int) -> list[str]:
    lit = cc.lit
    lines = ["{", f"    const int on = {on};"]
    if info.reset_states and (info.dreset or info.creset):
        lines.append(f"    if (on && d[{slot}] == 0) {{")
        lines += [f"        d[{offset + i}] = {lit(value)};" for offset, values in info.dreset
                  for i, value in enumerate(values)]
        lines += [f"        c[{offset + i}] = {lit(value)};" for offset, values in info.creset
                  for i, value in enumerate(values)]
        lines.append("    }")
    if info.oreset or info.slots:
        lines.append(f"    if (!on && d[{slot}] != 0) {{")
        lines += [f"        v[{offset + i}] = {lit(value)};" for offset, values in info.oreset
                  for i, value in enumerate(values)]
        lines += [f"        d[{other}] = 0.0;" for other in info.slots]
        lines.append("    }")
    lines += [f"    d[{slot}] = on ? 1.0 : 0.0;", f"    {cc.active(info.index)} = on;"]
    if info.descendants:
        lines.append("    if (!on) {")
        lines += [f"        {cc.active(group)} = 0;" for group in info.descendants]
        lines.append("    }")
    return lines + ["}"]


def _enable_setup(s):
    return Setup(widths=(), dinit=(0.0,) if s.params.get("_final") else (), zero_crossings=s.widths_in[0])


def _enable_out(ctx):
    if not ctx.major:
        return
    info = ctx.p["_info"]
    on = any(value > 0 for value in ctx.inputs(0))
    if ctx.p["_final"]:
        _finalize(ctx, info, on, ctx.do)
    else:
        ctx.run.active[info.index] = on


def _enable_c(cc):
    info = cc.p["_info"]
    on = "(" + " || ".join(f"{cc.u(0, j)} > 0" for j in range(cc.win[0])) + ")"
    if cc.p["_final"]:
        return CCode(output=_c_finalize(cc, info, on, cc.do))
    return CCode(output=[f"{cc.active(info.index)} = {on};"])


register(BlockDef(
    make_spec("EnableInput", "Hierarchy", 0, 0, INHERITED,
              "Makes its Submodel an enabled submodel (extra input after the data inputs; enabled while > 0)",
              ("states_when_enabling", "held", ("held", "reset"))),
    setup=_enable_setup, output=_enable_out, emit_c=_enable_c, zero_crossings=lambda ctx: ctx.inputs(0)))


def _trigger_setup(s):
    w = s.widths_in[0]
    return Setup(widths=(), dinit=(0.0,) * (w + 2), zero_crossings=w)


def _trigger_out(ctx):
    if not ctx.major:
        return
    info, d, base, w = ctx.p["_info"], ctx.d, ctx.do, ctx.win[0]
    kind = ctx.p["trigger"]
    started = d[base + w] != 0
    fired = False
    for j in range(w):
        r, prev = ctx.u(0, j), d[base + j]
        if started and _edge(kind, prev, r):
            fired = True
        d[base + j] = r
    d[base + w] = 1.0
    on = fired and (ctx.run.active[info.index] if info.enable_port >= 0 else True)
    _finalize(ctx, info, on, base + w + 1)


def _trigger_c(cc):
    info, base, w, kind = cc.p["_info"], cc.do, cc.win[0], cc.p["trigger"]
    lines = ["{", f"    const int started = d[{base + w}] != 0;", "    int fired = 0;"]
    for j in range(w):
        lines += ["    {", f"        const double r = {cc.u(0, j)};", f"        const double prev = d[{base + j}];",
                  f"        if (started && {_c_edge(kind, 'prev', 'r')}) fired = 1;", f"        d[{base + j}] = r;",
                  "    }"]
    lines.append(f"    d[{base + w}] = 1.0;")
    on = f"fired && {cc.active(info.index)}" if info.enable_port >= 0 else "fired"
    lines += ["    " + line for line in _c_finalize(cc, info, on, base + w + 1)]
    return CCode(output=lines + ["}"])


register(BlockDef(
    make_spec("TriggerInput", "Hierarchy", 0, 0, INHERITED,
              "Makes its Submodel a triggered submodel (extra input; runs once per edge)",
              ("trigger", "rising", ("rising", "falling", "either"))),
    setup=_trigger_setup, output=_trigger_out, emit_c=_trigger_c, zero_crossings=lambda ctx: ctx.inputs(0)))

register(BlockDef(make_spec("Submodel", "Hierarchy", -1, -1, INHERITED, "Nested system, flattened at compile time")))


# Keep the M29 library order (editor palette), new blocks after their category peers.
_ORDER = """Constant Step Ramp Sine Pulse Clock Input Zero Gain Sum Product Abs Sign Bias ElementaryFunction TrigFunction
    Extremum Saturation DeadZone RateLimiter Relay Compare LogicGate Switch Integrator Derivative
    TransferFunction StateSpace TransportDelay SampleDelay SampleHold DiscreteIntegrator DiscreteTransferFunction
    DiscreteFilter DiscreteStateSpace Memory Output VariableSink SignalPlot Discard VectorJoin VectorSplit Selector TagSend TagReceive
    Submodel EnableInput TriggerInput""".split()
_specs = dict(LIBRARY)
LIBRARY.clear()
LIBRARY.update({kind: _specs.pop(kind) for kind in _ORDER})
LIBRARY.update(_specs)
