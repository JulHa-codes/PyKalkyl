"""``StateMachine`` block (state charts, MODELING.md M31 §2); imported at the end of ``model_registry``.

All chart logic lives in ``model_chart``; this module only registers the block. ``model_chart`` is referenced
through the module object at call time, because importing ``model_chart`` first may run this module while
``model_chart`` is still initializing.
"""

from __future__ import annotations

from . import model_chart as _chart
from .model_blocks import DISCRETE, ModelError, make_spec
from .model_registry import BlockDef, Setup, register


def _setup(s) -> Setup:
    chart = getattr(s.block, "chart", None)
    if not isinstance(chart, _chart.Chart):
        raise s.error("requires a <chart> (model_chart.Chart)")
    try:
        program = _chart.compile_chart(chart, s.path, s.params["state_output"] == "on")
    except ModelError as error:
        raise ModelError(str(error)) from None
    for port, width in enumerate(s.widths_in, 1):
        s.require(width == 1, f"input {port} has width {width}; chart inputs are scalar")
    s.require(len(s.widths_in) == program.inputs,
              f"has {len(s.widths_in)} connected inputs, the chart declares {program.inputs}")
    initial = tuple(program.init[slot] for slot in program.outputs)
    return Setup(widths=(1,) * len(program.outputs), dinit=program.init * 2, feedthrough=True,
                 derived={"chart": program}, output_init=initial)


register(BlockDef(
    make_spec("StateMachine", "State Machines", -1, -1, DISCRETE,
              "State chart: hierarchical/parallel states, transitions "
              "[condition]{action}/action, entry/during/exit actions, temporal logic after/before/at/every; ports "
              "from the chart's input/output data, state_output adds the active top-level state index",
              ("state_output", "off", ("off", "on"))),
    setup=_setup, output=lambda ctx: _chart.chart_output(ctx), update=lambda ctx: _chart.chart_update(ctx),
    emit_c=lambda cc: _chart.emit_chart_c(cc), ports=lambda p: _chart.chart_ports(None, p), states="discrete"))
