"""Discrete hidden Markov generation, estimation and inference."""

import numpy as np

from .catalog import _integer
from .econometric_dynamics import _transition_matrix
from .statistical_learning import _outputs


def _model(transitions, emissions):
    trans = _transition_matrix(transitions)
    emis = _transition_matrix(emissions)
    if trans.shape[0] != trans.shape[1] or emis.shape[0] != len(trans):
        raise ValueError("Transition and emission probabilities must refer to the same states")
    return trans, emis


def _sequence(sequence, name):
    values = np.asarray(sequence, dtype=object)
    if values.ndim > 2 or (values.ndim == 2 and 1 not in values.shape):
        raise ValueError(f"{name} must be a vector")
    if any(not isinstance(value, (int, float, str, np.integer, np.floating)) for value in values.flat):
        raise ValueError(f"{name} must contain numeric or text labels")
    if any(isinstance(value, (float, np.floating)) and not np.isfinite(value) for value in values.flat):
        raise ValueError(f"{name} values must be finite")
    return values.ravel()


def _alphabet(labels, size, name):
    if labels is None:
        return np.arange(1, size + 1)
    values = _sequence(labels, name)
    if len(values) != size or len(set(values)) != size:
        raise ValueError(f"Supply {size} distinct {name.lower()}")
    return values


def _indexed_labels(sequence, alphabet, name):
    if alphabet.dtype != object:
        if any(not isinstance(value, (int, float, np.integer, np.floating))
               or int(value) != value or not 1 <= value <= len(alphabet) for value in sequence):
            raise ValueError(f"{name} indices must be between one and the alphabet size")
        return sequence.astype(np.intp) - 1
    indices = {label: i for i, label in enumerate(alphabet)}
    try:
        return np.fromiter((indices[label] for label in sequence), dtype=np.intp, count=len(sequence))
    except KeyError as error:
        raise ValueError(f"{name} includes a label outside the declared alphabet") from error


def _symbols(seq, trans, emis, symbols):
    transition, emission = _model(trans, emis)
    sequence = _sequence(seq, "Symbol sequence")
    positions = _indexed_labels(sequence, _alphabet(symbols, emission.shape[1], "Symbols"), "Symbol sequence")
    return transition, emission[:, positions]


def hmmgenerate(length, TRANS, EMIS, *, Symbols=None, Statenames=None, seed=None, nargout=1):
    """Generate a symbol sequence and optionally the hidden state sequence.

    State one precedes the first transition. Outputs use one-based indices
    by default or the supplied distinct numeric or string labels.

    Example: hmmgenerate(8, [[.8, .2], [.25, .75]], [[.7, .3], [.1, .9]], seed=4, nargout=2)
    """
    length = _integer(length, 0, "Sequence length")
    trans, emis = _model(TRANS, EMIS)
    symbols = _alphabet(Symbols, emis.shape[1], "Symbols")
    states = _alphabet(Statenames, len(trans), "State names")
    rng = np.random.default_rng(seed)
    through = np.cumsum(trans, axis=1)
    weights = np.cumsum(emis, axis=1)
    through[:, -1], weights[:, -1] = 1., 1.
    hidden = np.empty(length, dtype=np.intp)
    observed = np.empty(length, dtype=np.intp)
    path, emit = rng.random((2, length))
    state = 0
    for step, probability in enumerate(path):
        state = np.searchsorted(through[state], probability, side="right")
        hidden[step] = state
        observed[step] = np.searchsorted(weights[state], emit[step], side="right")
    return _outputs(nargout, symbols[observed][None, :], states[hidden][None, :])


def _pseudocounts(values, label):
    if values is None:
        return None
    counts = np.asarray(values)
    if counts.ndim != 2 or not counts.size or counts.dtype.kind not in "iuf" or not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError(f"{label} must be a nonnegative finite matrix")
    return counts.astype(float)


def _label_count(sequence, labels, expected, name):
    if labels is not None:
        return len(_sequence(labels, name))
    if expected is not None:
        return expected
    if not all(isinstance(value, (int, float, np.integer, np.floating)) and int(value) == value and value >= 1
               for value in sequence):
        raise ValueError(f"Supply positive integer {name.lower()} or declare explicit labels")
    return int(max(sequence))


def hmmestimate(seq, states, *, Symbols=None, Statenames=None, Pseudoemissions=None,
                Pseudotransitions=None, nargout=2):
    """Estimate transition and emission matrices from labeled sequences.

    Count transitions between adjacent observed states. Optional
    pseudocount matrices supply counts for otherwise unobserved events.
    Rows without observations or pseudocounts remain zero.

    Example: hmmestimate([1, 2, 2, 1, 1, 2], [1, 2, 2, 1, 1, 2])
    """
    observed = _sequence(seq, "Symbol sequence")
    known = _sequence(states, "State sequence")
    if len(observed) != len(known) or not len(known):
        raise ValueError("Supply a nonempty state sequence matching the observed symbols")
    trans = _pseudocounts(Pseudotransitions, "Pseudotransitions")
    emis = _pseudocounts(Pseudoemissions, "Pseudoemissions")
    state_hint = len(trans) if trans is not None else (len(emis) if emis is not None else None)
    count = _label_count(known, Statenames, state_hint, "State names")
    choices = _label_count(observed, Symbols, emis.shape[1] if emis is not None else None, "Symbols")
    where = _indexed_labels(known, _alphabet(Statenames, count, "State names"), "State sequence")
    what = _indexed_labels(observed, _alphabet(Symbols, choices, "Symbols"), "Symbol sequence")
    trans = np.zeros((count, count)) if trans is None else trans
    emis = np.zeros((count, choices)) if emis is None else emis
    if trans.shape != (count, count) or emis.shape != (count, choices):
        raise ValueError("The pseudocount dimensions must match the state and symbol alphabets")
    np.add.at(trans, (where[:-1], where[1:]), 1)
    np.add.at(emis, (where, what), 1)
    for probabilities in (trans, emis):
        normalization = probabilities.sum(axis=1, keepdims=True)
        np.divide(probabilities, normalization, out=probabilities, where=normalization > 0)
    return _outputs(nargout, trans, emis)


def hmmdecode(seq, TRANS, EMIS, *, Symbols=None, nargout=1):
    """Decode posterior state probabilities starting in state one at step zero.

    Use nargout=2 to add log likelihood. Request five outputs to obtain
    normalized forward and backward probabilities and emission scales.

    Example: hmmdecode([1, 2, 1], [[.8, .2], [.25, .75]], [[.7, .3], [.1, .9]], nargout=2)
    """
    trans, weight = _symbols(seq, TRANS, EMIS, Symbols)
    count, length = weight.shape
    forward = np.zeros((count, length))
    backward = np.zeros((count, length))
    scales = np.zeros((1, length))
    prior = trans[0]
    for i in range(length):
        update = prior * weight[:, i]
        scale = update.sum()
        scales[0, i] = scale
        if scale == 0:
            posterior = np.full_like(forward, np.nan)
            return _outputs(nargout, posterior, -np.inf, forward, backward, scales)
        forward[:, i] = update / scale
        prior = forward[:, i] @ trans
    if length:
        backward[:, -1] = 1.
    for i in range(length - 2, -1, -1):
        backward[:, i] = trans @ (weight[:, i + 1] * backward[:, i + 1]) / scales[0, i + 1]
    posterior = forward * backward
    return _outputs(nargout, posterior, np.log(scales).sum(), forward, backward, scales)


def hmmviterbi(seq, TRANS, EMIS, *, Symbols=None, Statenames=None):
    """Find the most probable hidden path from the known starting state.

    Example: hmmviterbi([1, 2, 2], [[.8, .2], [.25, .75]], [[.7, .3], [.1, .9]])
    """
    trans, weight = _symbols(seq, TRANS, EMIS, Symbols)
    count, length = weight.shape
    labels = _alphabet(Statenames, count, "State names")
    path = np.empty(length, dtype=np.intp)
    if not length:
        return labels[path][None, :]
    with np.errstate(divide="ignore"):
        transitions, weight = np.log(trans), np.log(weight)
    scores = transitions[0] + weight[:, 0]
    previous = np.empty((length - 1, count), dtype=np.intp)
    positions = np.arange(count)
    for i in range(1, length):
        possibilities = scores[:, None] + transitions
        previous[i - 1] = np.argmax(possibilities, axis=0)
        scores = possibilities[previous[i - 1], positions] + weight[:, i]
    if np.all(np.isneginf(scores)):
        raise ValueError("The sequence has zero probability under the hidden Markov model")
    path[-1] = np.argmax(scores)
    for i in range(length - 2, -1, -1):
        path[i] = previous[i, path[i + 1]]
    return labels[path][None, :]
