"""Finite trellises, convolutional encoding and finite-block Viterbi decoding."""

import numpy as np

from .catalog import _integer
from .communications_crc import _bits, _pack
from .control import _vector


def _octal(value):
    digits = str(_integer(value, 0, "Octal value"))
    try:
        return int(digits, 8)
    except ValueError:
        raise ValueError("Octal values must use digits 0 through 7") from None


def poly2trellis(ConstraintLength, CodeGenerator, FeedbackConnection=None):
    """Convert feedforward or feedback octal taps to a binary coding trellis.

    Supply one constraint length and one row of generator taps per input
    stream. Feedback taps, if supplied, contain the present input at each
    stream. State and symbol labels start at zero. Outputs use octal digits.

    Example: trellis = poly2trellis(3, [6, 7])
    """
    constraints = [_integer(x, 1, "Constraint length")
                   for x in _vector(ConstraintLength, "Constraint lengths", kinds="iuf")]
    generators = np.atleast_2d(np.asarray(CodeGenerator))
    inputs, outputs = generators.shape if generators.ndim == 2 else (0, 0)
    if inputs != len(constraints) or not 1 <= outputs <= 15:
        raise ValueError("Supply one generator row per input stream and 1 to 15 output streams")
    delays = [n - 1 for n in constraints]
    if sum(constraints) > 20:
        raise ValueError("Trellis is limited to 2^20 transitions in PyKalkyl")
    taps = [[_octal(x) for x in row] for row in generators]
    feedback = ([0] * inputs if FeedbackConnection is None else
                [_octal(x) for x in _vector(FeedbackConnection, "Feedback connections", kinds="iuf")])
    if len(feedback) != inputs:
        raise ValueError("Supply one feedback polynomial per input stream")
    for d, row, f in zip(delays, taps, feedback):
        if any(g >= 1 << (d + 1) for g in row) or f and not 1 << d <= f < 1 << (d + 1):
            raise ValueError("Polynomial is incompatible with its constraint length")
    num_states = 1 << sum(delays)
    num_inputs = 1 << inputs
    states = np.arange(num_states, dtype=np.int64)[:, None]
    symbols = np.arange(num_inputs, dtype=np.int64)[None, :]
    parity = np.array([i.bit_count() % 2 for i in range(1 << max(constraints))], dtype=np.int64)
    next_states = np.zeros((num_states, num_inputs), dtype=np.int64)
    output = np.zeros_like(next_states)
    offset = 0
    for i, (d, row, f) in enumerate(zip(delays, taps, feedback)):
        register = (states >> offset) & ((1 << d) - 1)
        bit = (symbols >> (inputs - i - 1)) & 1
        if f:
            bit = bit ^ parity[register & f]
        current = (bit << d) | register
        next_states |= (current >> 1) << offset
        for j, g in enumerate(row):
            output ^= parity[current & g] << (outputs - j - 1)
        offset += d
    octal = np.array([int(format(i, "o")) for i in range(1 << outputs)])
    return {"numInputSymbols": num_inputs, "numOutputSymbols": 1 << outputs,
            "numStates": num_states, "nextStates": next_states, "outputs": octal[output]}


def _counts(trellis):
    labels = ("numStates", "numInputSymbols", "numOutputSymbols")
    if not isinstance(trellis, dict) or any(k not in trellis for k in (*labels, "nextStates", "outputs")):
        raise ValueError("Supply a trellis structure with all five fields")
    states, inputs, outputs = [_integer(trellis[k], 1, k) for k in labels]
    if (any(n & (n - 1) for n in (states, inputs, outputs))
            or min(inputs, outputs) < 2 or outputs > 2**15 or states * inputs > 2**20):
        raise ValueError("Trellis cardinalities must be powers of two within supported sizes")
    return states, inputs, outputs


def _table(data, shape, high, name):
    a = np.asarray(data)
    if (a.shape != shape or a.dtype.kind not in "iuf" or not np.all(np.isfinite(a))
            or np.any(a != np.floor(a)) or np.any(a < 0) or np.any(a >= high)):
        raise ValueError(f"{name} must be a {shape[0]}-by-{shape[1]} table within its valid index range")
    return a.astype(np.intp)


def _trellis(trellis):
    states, inputs, outputs = _counts(trellis)
    shape = (states, inputs)
    next_states = _table(trellis["nextStates"], shape, states, "nextStates")
    max_octal = int(format(outputs - 1, "o"))
    octal = _table(trellis["outputs"], shape, max_octal + 1, "outputs")
    digits, places = np.unique(octal, return_inverse=True)
    decoded = np.array([_octal(x) for x in digits], dtype=np.intp)
    return next_states, decoded[places].reshape(shape), inputs.bit_length() - 1, outputs.bit_length() - 1


def istrellis(s, *, return_status=False):
    """Validate the size, labels and octal output table of a binary coding trellis.

    Example: ok, status = istrellis(poly2trellis(3, [6, 7]), return_status=True)
    """
    try:
        _trellis(s)
    except (ValueError, OverflowError) as error:
        return (False, str(error)) if return_status else False
    return (True, "") if return_status else True


def _puncture(pattern):
    if pattern is None or np.size(pattern) == 0:
        return np.ones(1, dtype=bool)
    keep = _bits(_vector(pattern, "Puncture pattern", kinds="biuf"), "Puncture pattern").astype(bool)
    if not keep.any():
        raise ValueError("A puncture pattern must keep at least one bit")
    return keep


def _oriented(flat, original):
    if original.ndim <= 1:
        return flat
    return flat.reshape(1, -1) if original.shape[0] == 1 else flat.reshape(-1, 1)


def _unpack(words, width):
    return (words[..., None] >> np.arange(width - 1, -1, -1)) & 1


def convenc(msg, trellis, puncpat=None, istate=0, *, return_state=False):
    """Convolutionally encode a bit vector with optional puncturing and initial state.

    Example: code, state = convenc([1, 0, 1, 0], poly2trellis(3, [6, 7]), return_state=True)
    """
    next_states, outputs, k, n = _trellis(trellis)
    source = _bits(_vector(msg, "Message", kinds="biuf", allow_empty=True), "Message")
    if source.size % k:
        raise ValueError("The message must contain whole input symbols")
    state = _integer(istate, 0, "Initial state")
    if state >= next_states.shape[0]:
        raise ValueError("Initial state is outside the trellis")
    words = np.empty(source.size // k, dtype=np.intp)
    for i, bits in enumerate(source.reshape(-1, k)):
        symbol = _pack(bits)
        words[i] = outputs[state, symbol]
        state = int(next_states[state, symbol])
    code = _unpack(words, n).ravel().astype(source.dtype)
    mask = np.resize(_puncture(puncpat), code.size)
    code = _oriented(code[mask], np.asarray(msg))
    return (code, state) if return_state else code


def _observations(coded, n, dectype, nsdec, puncpat, eraspat):
    samples = _vector(coded, "Encoded samples", kinds="biuf").astype(float)
    keep = _puncture(puncpat)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Encoded samples must be finite")
    if dectype == "hard":
        _bits(samples, "Hard decisions")
    elif dectype == "soft":
        bits = _integer(nsdec, 1, "Soft decision bits")
        if bits > 13 or np.any(samples != np.floor(samples)) or np.any((samples < 0) | (samples >= 2**bits)):
            raise ValueError("Soft decisions must use 1 to 13 bits and lie in 0..2^nsdec-1")
        samples /= 2**bits - 1
    elif dectype == "unquant":
        samples = -samples
    else:
        raise ValueError("Use decision type 'hard', 'soft' or 'unquant'")
    erased = np.zeros(samples.size, dtype=bool)
    if eraspat is not None and np.size(eraspat):
        erased = _bits(_vector(eraspat, "Erasure pattern", kinds="biuf"), "Erasure pattern").astype(bool)
        if erased.size != samples.size:
            raise ValueError("The erasure pattern must have one entry per transmitted bit")
    blocks, extra = divmod(samples.size, int(keep.sum()))
    size = blocks * keep.size
    if extra or size % n:
        raise ValueError("Supply whole puncture cycles and decoded output symbols")
    weights = np.zeros(size)
    weights[np.resize(keep, size)] = np.where(erased, 0, samples if dectype == "unquant" else 2 * samples - 1)
    # A metric of zero represents a punctured or erased bit. For the other
    # positions the signed weight is a branch cost difference.
    return weights.reshape(-1, n)


def vitdec(codedin, trellis, tbdepth, opmode="trunc", dectype="hard", nsdec=None,
           *, puncpat=None, eraspat=None):
    """Decode a finite convolutionally coded vector using Viterbi path metrics.

    Supports truncated, zero-state terminated, and one-shot continuous mode
    with a tbdepth-symbol delay. Hard, quantized soft and signed unquantized
    input, puncturing in whole cycles, and erasures are supported.

    Example: msg = vitdec(convenc([1, 0, 1, 0], poly2trellis(3, [6, 7])), poly2trellis(3, [6, 7]), 4)
    """
    transitions, outputs, k, n = _trellis(trellis)
    depth = _integer(tbdepth, 1, "Traceback depth")
    observed = _observations(codedin, n, dectype, nsdec, puncpat, eraspat)
    steps = len(observed)
    if opmode not in ("trunc", "term", "cont") or (depth > steps and opmode != "cont"):
        raise ValueError("Use 'trunc', 'term' or 'cont'; block traceback cannot exceed the frame length")
    states, inputs = transitions.shape
    dest = transitions.ravel()
    polarity = 1 - 2 * _unpack(outputs.ravel(), n)
    memory = steps if opmode == "term" else min(steps, depth + 1)
    history = np.empty((memory, states), dtype=np.intp)
    edges = np.arange(dest.size, dtype=np.intp)
    metric = np.full(states, np.inf)
    metric[0] = 0.
    decoded = np.zeros(steps, dtype=np.intp)
    frame_scale = np.max(np.abs(observed), initial=1.)

    def trace(state, endpoint, start):
        symbol = 0
        for j in range(endpoint, start - 1, -1):
            state, symbol = divmod(int(history[j % memory, state]), inputs)
        return symbol

    for i, sample in enumerate(observed):
        # A common scale across the entire frame avoids overflowing metrics
        # and preserves relative reliability between observations.
        cost = np.repeat(metric, inputs) + polarity @ (sample / frame_scale)
        updated = np.full(states, np.inf)
        np.minimum.at(updated, dest, cost)
        survivors = history[i % memory]
        survivors[:] = dest.size
        np.minimum.at(survivors, dest, np.where(cost == updated[dest], edges, dest.size))
        metric = updated - updated.min()
        if opmode == "trunc" and i >= depth - 1 and i < steps - 1:
            decoded[i - depth + 1] = trace(metric.argmin(), i, i - depth + 1)
        elif opmode == "cont" and i >= depth:
            decoded[i] = trace(metric.argmin(), i, i - depth)

    if opmode != "cont":
        state = 0 if opmode == "term" else int(metric.argmin())
        if not np.isfinite(metric[state]):
            raise ValueError("No valid path reaches the required final state")
        last = 0 if opmode == "term" else steps - depth
        for i in range(steps - 1, last - 1, -1):
            state, decoded[i] = divmod(int(history[i % memory, state]), inputs)
    return _oriented(_unpack(decoded, k).ravel().astype(float), np.asarray(codedin))
