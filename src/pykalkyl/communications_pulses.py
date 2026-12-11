"""Pulse timing, companding and streaming helical interleaving."""

from math import ceil

import numpy as np

from .bit_conversions import _flag
from .catalog import _integer
from .noise import _real_scalar
from .signal import _is_column, _signal_channels
from .signal_transforms import _real_signal


def compand(x, param, v, method="mu/compressor"):
    """Apply mu-law or A-law compression or expansion to a real array.

    Use 'mu/compressor', 'mu/expander', 'A/compressor', or 'A/expander'.
    Param is mu or A and v is the positive peak input magnitude.

    Example: y = compand([-1, 0, .5, 1], 255, 1)
    """
    values = _real_signal(x, "Input")
    param, peak = _real_scalar(param, "Companding parameter"), _real_scalar(v, "Peak magnitude")
    if not isinstance(method, str) or method.casefold() not in ("mu/compressor", "mu/expander", "a/compressor", "a/expander"):
        raise ValueError("Select a mu-law or A-law compressor or expander")
    scale, operation = method.casefold().split("/")
    if peak <= 0 or param <= 0 or (scale == "a" and param < 1):
        raise ValueError("Use a positive peak and mu, or an A parameter at least one")
    magnitude = abs(values) / peak
    if scale == "mu":
        coefficient = np.log1p(param)
        result = (np.log1p(param * magnitude) / coefficient if operation == "compressor"
                  else np.expm1(magnitude * coefficient) / param)
    else:
        coefficient = 1 + np.log(param)
        if operation == "compressor":
            with np.errstate(divide="ignore"):
                result = np.where(magnitude < 1 / param, param * magnitude,
                                  1 + np.log(param * magnitude)) / coefficient
        else:
            result = np.where(magnitude < 1 / coefficient, magnitude * coefficient,
                              np.exp(magnitude * coefficient - 1)) / param
    return (peak * np.sign(values) * result).astype(values.dtype, copy=False)


def rectpulse(x, nsamp):
    """Repeat every sample of each input channel nsamp times.

    Example: rectpulse([1, 2, 3], 2)
    """
    original, columns = _signal_channels(x)
    count = _integer(nsamp, 1, "Samples per symbol")
    result = np.repeat(columns, count, axis=0)
    if columns.shape[1] > 1 or _is_column(original):
        return result
    return result.T if original.ndim == 2 else result.ravel()


def intdump(x, n):
    """Average complete n-sample symbol periods of each signal column.

    Example: intdump(rectpulse([1, 2, 3], 4), 4)
    """
    original, columns = _signal_channels(x)
    count = _integer(n, 1, "Samples per symbol")
    if len(columns) % count:
        raise ValueError("The input must contain a whole number of symbols")
    result = columns.reshape((-1, count, columns.shape[1])).mean(axis=1)
    if columns.shape[1] > 1 or _is_column(original):
        return result
    return result.T if original.ndim == 2 else result.ravel()


def _helical(data, col, ngrp, stp, initial, return_state, inverse):
    original, columns = _signal_channels(data)
    count = _integer(col, 1, "Columns")
    group = _integer(ngrp, 1, "Samples per group")
    step = _integer(stp, 1, "Row step")
    blocks, remainder = divmod(len(columns), count * group)
    if remainder:
        raise ValueError("The channel length must be a multiple of col*ngrp")
    delays = step * np.arange(count)
    common = ceil(int(delays[-1]) / group) * group
    if inverse:
        delays = common - delays
    if initial is None:
        old = [np.zeros((delay, columns.shape[1]), dtype=columns.dtype) for delay in delays]
    else:
        if not isinstance(initial, dict) or not isinstance(initial.get("value"), (list, tuple)):
            raise ValueError("Supply a compatible helical interleaver state")
        if len(initial["value"]) != count:
            raise ValueError("A helical state needs one register per column")
        old = [np.asarray(v, dtype=columns.dtype) for v in initial["value"]]
        if any(v.size != delay * columns.shape[1] for v, delay in zip(old, delays)):
            raise ValueError("The state does not match the helical delays and channel count")

    matrix = columns.reshape(blocks, group, count, -1) if inverse else columns.reshape(blocks, count, group, -1).transpose(0, 2, 1, 3)
    matrix = matrix.reshape(blocks * group, count, -1)
    shifted = np.empty_like(matrix)
    state = []
    for index, pending in enumerate(old):
        stream = np.concatenate((pending.reshape(-1, columns.shape[1]), matrix[:, index]), axis=0)
        shifted[:, index] = stream[:len(matrix)]
        state.append(stream[len(matrix):].copy())
    if inverse:
        shifted = shifted.reshape(blocks, group, count, -1).transpose(0, 2, 1, 3)
    result = shifted.reshape(original.shape)
    return (result, {"value": state}) if _flag(return_state, "return_state") else result


def helintrlv(data, col, ngrp, stp, init_state=None, *, return_state=False):
    """Helically interleave complete symbols in each input channel.

    Each block has col*ngrp symbols. Columns of grouped symbols start
    stp rows apart. Set return_state to carry delayed symbols to the next call.

    Example: y, state = helintrlv([1, 2, 3, 4, 5, 6], 2, 3, 1, return_state=True)
    """
    return _helical(data, col, ngrp, stp, init_state, return_state, False)


def heldeintrlv(data, col, ngrp, stp, init_state=None, *, return_state=False):
    """Undo helical interleaving with the corresponding streaming delay.

    The round-trip delay is col*ngrp*ceil(stp*(col-1)/ngrp) symbols.
    Carry the independently returned deinterleaver state across blocks.

    Example: y = heldeintrlv(helintrlv([1, 2, 3, 4, 0, 0, 0, 0], 2, 2, 1), 2, 2, 1)
    """
    return _helical(data, col, ngrp, stp, init_state, return_state, True)
