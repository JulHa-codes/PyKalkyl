"""More array-level network building blocks: recurrent cells, CTC loss, transposed convolution, unpooling,
normalisation variants, sequence padding and learning-rate schedules (M34).

Conventions follow the M32 array functions: axis 0 is the channel axis; a single sequence is a
(channels x time) matrix. Class and vocabulary indices are 1-based.
"""

import math

import numpy as np
from scipy import special


def _x(value, label="X"):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must contain finite real numbers")
    return a.astype(float)


def _ints(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
        raise ValueError(f"{label} must contain integers")
    return a.astype(int)


def _ret(a):
    a = np.asarray(a)
    return a.item() if a.ndim == 0 else a


def padsequences(seqs, *, PaddingValue=0.0, PaddingDirection="right", Length="longest"):
    """Stack sequences of unequal length (vectors or channels-by-time matrices) into one padded array.

    The batch becomes the last axis: (time, N) for vectors, (channels, time, N) for matrices. Length is
    'longest', 'shortest' or a positive integer; shorter sequences are filled with PaddingValue, longer ones
    cut, both on the side given by PaddingDirection ('right' or 'left'). Returns (padded, mask) where mask
    marks the original samples.

    Example: padsequences([[1, 2, 3], [4, 5]])
    """
    items = [_x(s, "Sequence") for s in seqs]
    if not items:
        raise ValueError("seqs must contain at least one sequence")
    if len({s.ndim for s in items}) != 1 or items[0].ndim not in (1, 2):
        raise ValueError("Sequences must all be vectors or all be matrices")
    if items[0].ndim == 2 and len({s.shape[0] for s in items}) != 1:
        raise ValueError("Matrices must share the channel count")
    side = str(PaddingDirection).lower()
    if side not in ("right", "left"):
        raise ValueError("PaddingDirection must be 'right' or 'left'")
    lengths = [s.shape[-1] for s in items]
    if isinstance(Length, str):
        if Length.lower() not in ("longest", "shortest"):
            raise ValueError("Length must be 'longest', 'shortest' or a positive integer")
        target = max(lengths) if Length.lower() == "longest" else min(lengths)
    else:
        if int(Length) != Length or Length < 1:
            raise ValueError("Length must be 'longest', 'shortest' or a positive integer")
        target = int(Length)
    shape = ((items[0].shape[0],) if items[0].ndim == 2 else ()) + (target, len(items))
    out = np.full(shape, float(PaddingValue))
    mask = np.zeros(shape, dtype=bool)
    for k, s in enumerate(items):
        n = min(s.shape[-1], target)
        src = s[..., :n] if side == "right" else s[..., s.shape[-1] - n:]
        dst = slice(0, n) if side == "right" else slice(target - n, target)
        out[..., dst, k] = src
        mask[..., dst, k] = True
    return out, mask


def scores2label(scores, classes, dim=1):
    """Pick the class with the highest score along dimension dim (1 = rows, the default); returns a list of labels.

    Example: scores2label([[0.1, 0.8], [0.7, 0.1], [0.2, 0.1]], ["a", "b", "c"])
    """
    a = _x(scores, "scores")
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or dim not in (1, 2):
        raise ValueError("scores must be a matrix and dim 1 or 2")
    labels = list(np.asarray(classes).reshape(-1).tolist())
    if len(labels) != a.shape[dim - 1]:
        raise ValueError("classes needs one entry per class")
    idx = np.argmax(a, axis=dim - 1)
    return [labels[i] for i in idx]


def ctc(Y, targets, *, BlankIndex=None):
    """Connectionist temporal classification loss: -log of the probability that the class probabilities Y
    (classes x time, columns sum to 1) emit the label sequence targets (1-based labels).

    The blank class defaults to the last row. Computed with the forward recursion in log space; an impossible
    alignment gives infinity.

    Example: ctc([[0.6, 0.3, 0.1], [0.3, 0.5, 0.2], [0.1, 0.2, 0.7]], [1, 2])
    """
    p = _x(Y, "Y")
    if p.ndim != 2 or np.any(p < 0) or not np.allclose(p.sum(axis=0), 1.0, atol=1e-6):
        raise ValueError("Y must be a classes-by-time matrix whose columns are probability vectors")
    c, steps = p.shape
    blank = c if BlankIndex is None else int(BlankIndex)
    if not 1 <= blank <= c:
        raise ValueError("BlankIndex must be a valid class index")
    lab = _ints(targets, "targets").reshape(-1)
    if lab.size == 0 or np.any(lab < 1) or np.any(lab > c) or np.any(lab == blank):
        raise ValueError("targets must be class indices other than the blank")
    ext = np.empty(2 * lab.size + 1, dtype=int)
    ext[0::2] = blank
    ext[1::2] = lab
    with np.errstate(divide="ignore"):
        logp = np.log(p)
    alpha = np.full(ext.size, -np.inf)
    alpha[0] = logp[blank - 1, 0]
    if ext.size > 1:
        alpha[1] = logp[ext[1] - 1, 0]
    for t in range(1, steps):
        new = alpha.copy()
        new[1:] = np.logaddexp(new[1:], alpha[:-1])
        for s in range(2, ext.size):
            if ext[s] != blank and ext[s] != ext[s - 2]:
                new[s] = np.logaddexp(new[s], alpha[s - 2])
        alpha = new + logp[ext - 1, t]
    total = alpha[-1] if ext.size == 1 else np.logaddexp(alpha[-1], alpha[-2])
    return float(-total)


def embed(X, weights):
    """Look up embedding vectors: X holds 1-based indices, weights is (embedding dimension x vocabulary size).

    The result has shape (embedding dimension, *X.shape).

    Example: embed([2, 1, 2], [[0.1, 0.2], [0.3, 0.4]])
    """
    idx = _ints(X, "X")
    w = _x(weights, "weights")
    if w.ndim != 2:
        raise ValueError("weights must be a matrix")
    if np.any(idx < 1) or np.any(idx > w.shape[1]):
        raise ValueError("Indices must lie between 1 and the vocabulary size")
    return _ret(w[:, idx - 1])


def _sequence(X):
    a = _x(X)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError("X must be a (channels x time) matrix")
    return a


def lstm(X, H0, C0, weights, recurrentWeights, bias):
    """Long short-term memory layer run over one sequence X (inputs x time); returns (outputs, last hidden, last cell).

    weights is (4H x inputs), recurrentWeights (4H x H), bias 4H entries, each stacked in the gate order input,
    forget, cell candidate, output. c = f*c + i*g and h = o*tanh(c).

    Example: lstm([[1, 0.5]], [0], [0], [[0.5], [0.1], [0.2], [0.3]], [[0.1], [0.2], [0.3], [0.4]], [0, 0, 0, 0])
    """
    x = _sequence(X)
    h = _x(H0, "H0").reshape(-1)
    c = _x(C0, "C0").reshape(-1)
    hid = h.size
    w, r, b = _x(weights, "weights"), _x(recurrentWeights, "recurrentWeights"), _x(bias, "bias").reshape(-1)
    if c.size != hid or w.shape != (4 * hid, x.shape[0]) or r.shape != (4 * hid, hid) or b.size != 4 * hid:
        raise ValueError("Shapes must be H0 (H), weights (4H x inputs), recurrentWeights (4H x H), bias (4H)")
    out = np.zeros((hid, x.shape[1]))
    for t in range(x.shape[1]):
        z = w @ x[:, t] + r @ h + b
        i, f, g, o = (special.expit(z[:hid]), special.expit(z[hid:2 * hid]), np.tanh(z[2 * hid:3 * hid]),
                      special.expit(z[3 * hid:]))
        c = f * c + i * g
        h = o * np.tanh(c)
        out[:, t] = h
    return out, h, c


def gru(X, H0, weights, recurrentWeights, bias, *, ResetGateMode="after-multiplication"):
    """Gated recurrent unit layer over one sequence X (inputs x time); returns (outputs, last hidden).

    weights is (3H x inputs), recurrentWeights (3H x H), bias 3H entries, gate order reset, update, candidate.
    h = (1 - z)*n + z*h_prev. ResetGateMode 'after-multiplication' computes n = tanh(Wx + r*(Rh + b_r)),
    'before-multiplication' uses n = tanh(Wx + R(r*h) + b).

    Example: gru([[1, 0.5]], [0], [[0.5], [0.1], [0.2]], [[0.1], [0.2], [0.3]], [0, 0, 0])
    """
    x = _sequence(X)
    h = _x(H0, "H0").reshape(-1)
    hid = h.size
    w, r, b = _x(weights, "weights"), _x(recurrentWeights, "recurrentWeights"), _x(bias, "bias").reshape(-1)
    if w.shape != (3 * hid, x.shape[0]) or r.shape != (3 * hid, hid) or b.size != 3 * hid:
        raise ValueError("Shapes must be H0 (H), weights (3H x inputs), recurrentWeights (3H x H), bias (3H)")
    mode = str(ResetGateMode).lower()
    if mode not in ("after-multiplication", "before-multiplication"):
        raise ValueError("ResetGateMode must be 'after-multiplication' or 'before-multiplication'")
    out = np.zeros((hid, x.shape[1]))
    for t in range(x.shape[1]):
        wx = w @ x[:, t]
        rz = r[:2 * hid] @ h
        gates = special.expit(wx[:2 * hid] + rz + b[:2 * hid])
        rg, zg = gates[:hid], gates[hid:]
        if mode == "after-multiplication":
            cand = np.tanh(wx[2 * hid:] + rg * (r[2 * hid:] @ h + b[2 * hid:]))
        else:
            cand = np.tanh(wx[2 * hid:] + r[2 * hid:] @ (rg * h) + b[2 * hid:])
        h = (1 - zg) * cand + zg * h
        out[:, t] = h
    return out, h


def dltranspconv(X, weights, bias=0.0, *, Stride=1, Cropping=0):
    """Transposed convolution of a vector or matrix with a same-rank filter: every input value stamps a scaled
    copy of the filter into the output, copies spaced by Stride; Cropping trims that many entries from every border.

    Output size per axis: (n - 1) * Stride + filter size - 2 * Cropping.

    Example: dltranspconv([1, 2, 3], [1, 1], 0, Stride=2)
    """
    a, w = _x(X), _x(weights, "weights")
    if a.ndim not in (1, 2) or a.ndim != w.ndim:
        raise ValueError("X and weights must both be vectors or both be matrices")
    s, crop = int(Stride), int(Cropping)
    if s != Stride or crop != Cropping or s < 1 or crop < 0:
        raise ValueError("Stride must be a positive and Cropping a non-negative integer")
    shape = tuple((n - 1) * s + k for n, k in zip(a.shape, w.shape))
    out = np.zeros(shape)
    for pos in np.ndindex(*a.shape):
        sl = tuple(slice(p * s, p * s + k) for p, k in zip(pos, w.shape))
        out[sl] += a[pos] * w
    if crop:
        if any(n <= 2 * crop for n in shape):
            raise ValueError("Cropping removes the whole output")
        out = out[tuple(slice(crop, n - crop) for n in shape)]
    return _ret(out + float(np.asarray(bias)))


def maxunpool(Y, indices, outputSize):
    """Reverse of max pooling: write the values Y into a zero array of shape outputSize at the given positions.

    indices are 1-based linear positions in column-major order (first axis fastest), one per element of Y.

    Example: maxunpool([[5, 6]], [[2, 4]], [2, 2])
    """
    y = _x(Y, "Y")
    idx = _ints(indices, "indices")
    shape = tuple(int(v) for v in np.asarray(outputSize).reshape(-1))
    if not shape or any(v < 1 for v in shape):
        raise ValueError("outputSize must list positive sizes")
    if idx.shape != y.shape:
        raise ValueError("indices and Y must have the same shape")
    total = int(np.prod(shape))
    if np.any(idx < 1) or np.any(idx > total):
        raise ValueError("indices must lie between 1 and the number of output elements")
    out = np.zeros(total)
    out[(idx - 1).reshape(-1)] = y.reshape(-1)
    return out.reshape(shape, order="F")


def instancenorm(X, offset, scale, *, Epsilon=1e-5):
    """Instance normalisation: every channel of X (channels x positions, or channels x positions x observations)
    is standardised over its positions, then scaled and shifted per channel.

    Example: instancenorm([[1, 2, 3], [2, 4, 6]], [0, 0], [1, 1])
    """
    a = _x(X)
    if a.ndim not in (2, 3):
        raise ValueError("X must have two or three dimensions")
    off, sc = _x(offset, "offset").reshape(-1), _x(scale, "scale").reshape(-1)
    if off.size != a.shape[0] or sc.size != a.shape[0]:
        raise ValueError("offset and scale need one value per channel")
    if Epsilon < 0:
        raise ValueError("Epsilon must be non-negative")
    mu, var = a.mean(axis=1, keepdims=True), a.var(axis=1, keepdims=True)
    shape = (-1,) + (1,) * (a.ndim - 1)
    return (a - mu) / np.sqrt(var + Epsilon) * sc.reshape(shape) + off.reshape(shape)


def crosschannelnorm(X, windowChannelSize, *, Alpha=1e-4, Beta=0.75, K=2.0):
    """Local response normalisation across channels (axis 0): y = x / (K + Alpha/w * sum of squares over a window
    of w neighbouring channels)^Beta. The window reaches w//2 channels below and (w-1)//2 above; missing channels count as zero.

    Example: crosschannelnorm([[1], [2], [3], [4]], 3)
    """
    a = _x(X)
    w = int(windowChannelSize)
    if a.ndim < 1 or w != windowChannelSize or w < 1:
        raise ValueError("windowChannelSize must be a positive integer")
    if K <= 0 or Alpha < 0 or Beta < 0:
        raise ValueError("K must be positive; Alpha and Beta non-negative")
    sq = a ** 2
    total = np.zeros_like(a)
    for shift in range(-(w // 2), (w - 1) // 2 + 1):
        part = np.zeros_like(a)
        n = a.shape[0]
        lo, hi = max(0, -shift), min(n, n - shift)
        part[lo:hi] = sq[lo + shift:hi + shift]
        total += part
    return _ret(a / (K + Alpha / w * total) ** Beta)


def _steps(t):
    a = _x(t, "step")
    if np.any(a < 0):
        raise ValueError("Step numbers must be non-negative")
    return a


def _rate(initial):
    r = float(np.asarray(initial))
    if not (math.isfinite(r) and r > 0):
        raise ValueError("The initial rate must be positive")
    return r


def cosineLearnRate(initialRate, step, numSteps, *, FinalRate=0.0):
    """Cosine-annealed learning rate: from initialRate at step 0 down to FinalRate at step numSteps (then constant).

    Example: cosineLearnRate(0.1, [0, 5, 10], 10)
    """
    r, t = _rate(initialRate), _steps(step)
    if numSteps <= 0 or FinalRate < 0 or FinalRate > r:
        raise ValueError("numSteps must be positive and FinalRate between 0 and the initial rate")
    frac = np.minimum(t / numSteps, 1.0)
    return _ret(FinalRate + 0.5 * (r - FinalRate) * (1 + np.cos(np.pi * frac)))


def exponentialLearnRate(initialRate, step, *, DecayFactor=0.95):
    """Exponentially decaying learning rate: initialRate * DecayFactor**step.

    Example: exponentialLearnRate(0.1, [0, 1, 2], DecayFactor=0.5)
    """
    r, t = _rate(initialRate), _steps(step)
    if not 0 < DecayFactor <= 1:
        raise ValueError("DecayFactor must lie in (0, 1]")
    return _ret(r * DecayFactor ** t)


def polynomialLearnRate(initialRate, step, numSteps, *, Power=1.0, FinalRate=0.0):
    """Polynomial decay: FinalRate + (initialRate - FinalRate) * (1 - step/numSteps)**Power, constant after numSteps.

    Example: polynomialLearnRate(0.1, [0, 5, 10], 10, Power=2)
    """
    r, t = _rate(initialRate), _steps(step)
    if numSteps <= 0 or Power <= 0 or FinalRate < 0 or FinalRate > r:
        raise ValueError("numSteps and Power must be positive and FinalRate between 0 and the initial rate")
    frac = np.minimum(t / numSteps, 1.0)
    return _ret(FinalRate + (r - FinalRate) * (1 - frac) ** Power)


def piecewiseLearnRate(initialRate, step, *, DropFactor=0.1, Period=10):
    """Step schedule: the rate is multiplied by DropFactor after every Period steps.

    Example: piecewiseLearnRate(0.1, [0, 9, 10, 25], DropFactor=0.5, Period=10)
    """
    r, t = _rate(initialRate), _steps(step)
    if not 0 < DropFactor <= 1 or Period < 1 or int(Period) != Period:
        raise ValueError("DropFactor must lie in (0, 1] and Period must be a positive integer")
    return _ret(r * DropFactor ** np.floor(t / Period))


def numeric_bio_dl_m34_functions():
    return (padsequences, scores2label, ctc, embed, lstm, gru, dltranspconv, maxunpool, instancenorm,
            crosschannelnorm, cosineLearnRate, exponentialLearnRate, polynomialLearnRate, piecewiseLearnRate)
