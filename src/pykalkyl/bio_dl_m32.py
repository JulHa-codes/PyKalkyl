"""Array-level neural-network building blocks: activations, losses, pooling, normalisation, optimiser steps (M32).

Convention for plain arrays: axis 0 is the channel axis and the last axis of a 2-D or higher array is the
observation (batch) axis; a 1-D vector is a single observation.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal, special


def _x(value, label="X"):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{label} must contain finite real numbers")
    return a.astype(float)


def _ret(a):
    a = np.asarray(a)
    return a.item() if a.ndim == 0 else a


def relu(X):
    """Rectified linear unit, max(x, 0).

    Example: relu([-2, 0, 3])
    """
    return _ret(np.maximum(_x(X), 0.0))


def leakyrelu(X, scale=0.01):
    """Leaky rectifier: x for x > 0, scale*x otherwise.

    Example: leakyrelu([-2, 0, 3], 0.1)
    """
    s = float(np.asarray(scale))
    if not np.isfinite(s):
        raise ValueError("scale must be finite")
    a = _x(X)
    return _ret(np.where(a > 0, a, s * a))


def gelu(X, *, Approximation="none"):
    """Gaussian error linear unit; Approximation 'none' (erf form) or 'tanh'.

    Example: gelu([-1, 0, 1])
    """
    a = _x(X)
    mode = str(Approximation).lower()
    if mode == "none":
        return _ret(0.5 * a * (1 + special.erf(a / np.sqrt(2))))
    if mode == "tanh":
        return _ret(0.5 * a * (1 + np.tanh(np.sqrt(2 / np.pi) * (a + 0.044715 * a ** 3))))
    raise ValueError("Approximation must be 'none' or 'tanh'")


def sigmoid(X):
    """Logistic function 1/(1+exp(-x)).

    Example: sigmoid([-1, 0, 1])
    """
    return _ret(special.expit(_x(X)))


def softmax(X, dim=1):
    """Softmax along the channel axis (dim counts from 1, default first axis); stable against overflow.

    Example: softmax([[1, 2], [3, 4], [5, 6]])
    """
    a = _x(X)
    if isinstance(dim, (bool, np.bool_)) or int(dim) != dim or not 1 <= dim <= max(a.ndim, 1):
        raise ValueError("dim must be a valid axis number counted from 1")
    return _ret(special.softmax(a, axis=int(dim) - 1))


def _norm_factor(loss_total, a, mode, label="NormalizationFactor"):
    m = str(mode).lower()
    if m == "none":
        return loss_total
    if m == "all-elements":
        return loss_total / a.size
    if m == "batch-size":
        return loss_total / (a.shape[-1] if a.ndim >= 2 else 1)
    raise ValueError(f"{label} must be 'batch-size', 'all-elements' or 'none'")


def _pair(Y, T):
    y, t = _x(Y, "Y"), _x(T, "Targets")
    if y.shape != t.shape:
        raise ValueError("Predictions and targets must have the same size")
    return y, t


def crossentropy(Y, targets, *, TargetCategories="exclusive", NormalizationFactor="batch-size", Epsilon=1e-300):
    """Cross-entropy of probabilities Y against targets; 'exclusive' uses -sum(T*log Y), 'independent' adds the
    complementary term. Y must lie in [0, 1].

    Example: crossentropy([[0.7, 0.2], [0.3, 0.8]], [[1, 0], [0, 1]])
    """
    y, t = _pair(Y, targets)
    if np.any((y < 0) | (y > 1)):
        raise ValueError("Y must contain probabilities in [0, 1]")
    cat = str(TargetCategories).lower()
    eps = float(Epsilon)
    if cat == "exclusive":
        total = -np.sum(t * np.log(np.maximum(y, eps)))
    elif cat == "independent":
        total = -np.sum(t * np.log(np.maximum(y, eps)) + (1 - t) * np.log(np.maximum(1 - y, eps)))
    else:
        raise ValueError("TargetCategories must be 'exclusive' or 'independent'")
    return float(_norm_factor(total, y, NormalizationFactor))


def indexcrossentropy(Y, targets, *, NormalizationFactor="batch-size"):
    """Cross-entropy for class indices (1-based) per observation; Y has classes on axis 0, observations on axis 1.

    Example: indexcrossentropy([[0.7, 0.2], [0.3, 0.8]], [1, 2])
    """
    y = _x(Y, "Y")
    t = np.asarray(targets)
    if y.ndim != 2 or t.dtype.kind not in "biuf" or t.size != y.shape[1] or np.any(t != np.round(t)) or \
            np.any(t < 1) or np.any(t > y.shape[0]):
        raise ValueError("Targets must hold one 1-based class index per column of Y")
    if np.any((y < 0) | (y > 1)):
        raise ValueError("Y must contain probabilities in [0, 1]")
    picked = y[t.astype(int).reshape(-1) - 1, np.arange(y.shape[1])]
    return float(_norm_factor(-np.sum(np.log(np.maximum(picked, 1e-300))), y, NormalizationFactor))


def huber(Y, targets, *, TransitionPoint=1, NormalizationFactor="batch-size"):
    """Huber loss: 0.5*e^2 inside the transition point, linear beyond; summed then normalised.

    Example: huber([0.5, 3], [0, 0])
    """
    y, t = _pair(Y, targets)
    d = float(TransitionPoint)
    if d <= 0:
        raise ValueError("TransitionPoint must be positive")
    e = np.abs(y - t)
    return float(_norm_factor(np.sum(np.where(e <= d, 0.5 * e ** 2, d * (e - 0.5 * d))), y, NormalizationFactor))


def l1loss(Y, targets, *, NormalizationFactor="batch-size"):
    """Sum of absolute errors, normalised (default by batch size).

    Example: l1loss([1, 2, 3], [1, 0, 5])
    """
    y, t = _pair(Y, targets)
    return float(_norm_factor(np.sum(np.abs(y - t)), y, NormalizationFactor))


def l2loss(Y, targets, *, NormalizationFactor="batch-size"):
    """Sum of squared errors, normalised (default by batch size).

    Example: l2loss([1, 2, 3], [1, 0, 5])
    """
    y, t = _pair(Y, targets)
    return float(_norm_factor(np.sum((y - t) ** 2), y, NormalizationFactor))


def mse(Y, targets, *, HalfMeanSquaredError=False, NormalizationFactor="all-elements"):
    """Mean squared error (default average over all elements); HalfMeanSquaredError halves it.

    Example: mse([1, 2, 3], [1, 0, 5])
    """
    y, t = _pair(Y, targets)
    total = np.sum((y - t) ** 2) * (0.5 if HalfMeanSquaredError else 1.0)
    return float(_norm_factor(total, y, NormalizationFactor))


def _window(poolsize, ndim):
    p = np.atleast_1d(np.asarray(poolsize))
    if p.dtype.kind not in "iu" and not np.all(p == np.round(p)):
        raise ValueError("Pool size must be positive integers")
    p = p.astype(int)
    p = np.full(ndim, p[0]) if p.size == 1 else p
    if p.size != ndim or np.any(p < 1):
        raise ValueError("Pool size must be a positive scalar or one value per dimension")
    return p


def _pool(X, poolsize, Stride, Padding, kind):
    a = _x(X)
    if a.ndim not in (1, 2):
        raise ValueError("X must be a vector or a matrix")
    p = _window(poolsize, a.ndim)
    s = _window(Stride, a.ndim)
    pad = np.atleast_1d(np.asarray(Padding)).astype(int)
    pad = np.full(a.ndim, pad[0]) if pad.size == 1 else pad
    if pad.size != a.ndim or np.any(pad < 0) or np.any(pad >= p):
        raise ValueError("Padding must be non-negative and smaller than the pool size")
    fill = -np.inf if kind == "max" else 0.0
    ap = np.pad(a, [(int(q), int(q)) for q in pad], constant_values=fill)
    if np.any(np.array(ap.shape) < p):
        raise ValueError("Pool size exceeds the padded input")
    win = sliding_window_view(ap, tuple(int(q) for q in p))
    win = win[tuple(slice(None, None, int(q)) for q in s)]
    axes = tuple(range(a.ndim, 2 * a.ndim))
    return _ret(win.max(axis=axes) if kind == "max" else win.mean(axis=axes))


def maxpool(X, poolsize, *, Stride=1, Padding=0):
    """Max pooling over a vector or matrix with a rectangular window, stride and symmetric padding.

    Example: maxpool([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 2)
    """
    return _pool(X, poolsize, Stride, Padding, "max")


def avgpool(X, poolsize, *, Stride=1, Padding=0):
    """Average pooling over a vector or matrix; padded cells count as zeros in the mean.

    Example: avgpool([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 2)
    """
    return _pool(X, poolsize, Stride, Padding, "avg")


def dlconv(X, weights, bias=0.0, *, Stride=1, Padding=0):
    """Single-channel convolution as cross-correlation of a vector/matrix with a same-rank filter, plus a bias.

    Example: dlconv([[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 0], [0, -1]])
    """
    a, w = _x(X), _x(weights, "Weights")
    if a.ndim not in (1, 2) or a.ndim != w.ndim:
        raise ValueError("X and weights must both be vectors or both be matrices")
    b = float(np.asarray(bias))
    pad = int(Padding)
    st = int(Stride)
    if pad < 0 or st < 1 or np.any(np.array(w.shape) > np.array(a.shape) + 2 * pad):
        raise ValueError("Invalid stride, padding or filter size")
    ap = np.pad(a, pad)
    out = signal.correlate(ap, w, mode="valid", method="direct")
    out = out[tuple(slice(None, None, st) for _ in range(a.ndim))]
    return _ret(out + b)


def fullyconnect(X, weights, bias=0.0):
    """Affine map W @ X + b with X shaped (inputs, observations) and W shaped (outputs, inputs).

    Example: fullyconnect([[1, 2], [3, 4]], [[1, 0], [0, 1], [1, 1]], [0, 0, 1])
    """
    a, w = _x(X), _x(weights, "Weights")
    if a.ndim == 1:
        a = a[:, None]
        squeeze = True
    else:
        squeeze = False
    if w.ndim != 2 or a.ndim != 2 or w.shape[1] != a.shape[0]:
        raise ValueError("Weights must have as many columns as X has rows")
    b = np.asarray(bias, dtype=float).reshape(-1)
    if b.size not in (1, w.shape[0]):
        raise ValueError("Bias must be scalar or have one entry per output")
    out = w @ a + b[:, None]
    return _ret(out[:, 0] if squeeze else out)


def batchnorm(X, offset, scale, mean=None, var=None, *, Epsilon=1e-5):
    """Batch normalisation of a (channels x observations) matrix; returns (Y, mean, variance).

    Statistics are taken over the observation axis unless mean and var are given.

    Example: batchnorm([[1, 2, 3], [2, 4, 6]], [0, 0], [1, 1])
    """
    a = _x(X)
    if a.ndim != 2:
        raise ValueError("X must be a channels-by-observations matrix")
    c = a.shape[0]
    off, sc = _x(offset, "Offset").reshape(-1), _x(scale, "Scale").reshape(-1)
    if off.size != c or sc.size != c:
        raise ValueError("Offset and scale need one value per channel")
    if Epsilon < 0:
        raise ValueError("Epsilon must be non-negative")
    if (mean is None) != (var is None):
        raise ValueError("Provide both mean and var or neither")
    mu = a.mean(axis=1) if mean is None else _x(mean, "mean").reshape(-1)
    sg = a.var(axis=1) if var is None else _x(var, "var").reshape(-1)
    if mu.size != c or sg.size != c or np.any(sg < 0):
        raise ValueError("mean and var need one non-negative value per channel")
    y = (a - mu[:, None]) / np.sqrt(sg[:, None] + Epsilon) * sc[:, None] + off[:, None]
    return y, mu, sg


def layernorm(X, offset, scale, *, Epsilon=1e-5):
    """Layer normalisation: each column of a (channels x observations) matrix is standardised over its channels.

    Example: layernorm([[1, 2], [3, 6]], [0, 0], [1, 1])
    """
    a = _x(X)
    if a.ndim != 2:
        raise ValueError("X must be a channels-by-observations matrix")
    off, sc = _x(offset, "Offset").reshape(-1), _x(scale, "Scale").reshape(-1)
    if off.size != a.shape[0] or sc.size != a.shape[0]:
        raise ValueError("Offset and scale need one value per channel")
    mu, sg = a.mean(axis=0), a.var(axis=0)
    return (a - mu) / np.sqrt(sg + Epsilon) * sc[:, None] + off[:, None]


def groupnorm(X, numGroups, offset, scale, *, Epsilon=1e-5):
    """Group normalisation of a (channels x observations) matrix: channels split into equal consecutive groups.

    Example: groupnorm([[1], [3], [2], [8]], 2, [0, 0, 0, 0], [1, 1, 1, 1])
    """
    a = _x(X)
    if a.ndim != 2:
        raise ValueError("X must be a channels-by-observations matrix")
    g = int(numGroups)
    if g != numGroups or g < 1 or a.shape[0] % g:
        raise ValueError("numGroups must be a positive integer dividing the channel count")
    off, sc = _x(offset, "Offset").reshape(-1), _x(scale, "Scale").reshape(-1)
    if off.size != a.shape[0] or sc.size != a.shape[0]:
        raise ValueError("Offset and scale need one value per channel")
    blocks = a.reshape(g, a.shape[0] // g, a.shape[1])
    mu, sg = blocks.mean(axis=1, keepdims=True), blocks.var(axis=1, keepdims=True)
    y = ((blocks - mu) / np.sqrt(sg + Epsilon)).reshape(a.shape)
    return y * sc[:, None] + off[:, None]


def attention(queries, keys, values, numHeads=1, *, CausalMask=False):
    """Multi-head scaled dot-product attention for single observations shaped (channels x time); returns (output, weights).

    Channels are split evenly among heads; weights has shape (heads, query time, key time).

    Example: attention([[1, 0], [0, 1]], [[1, 0], [0, 1]], [[1, 2], [3, 4]], 1)
    """
    q, k, v = _x(queries, "Queries"), _x(keys, "Keys"), _x(values, "Values")
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2 or q.shape[0] != k.shape[0] or k.shape[1] != v.shape[1]:
        raise ValueError("Queries/keys share channels; keys/values share time steps (all matrices)")
    h = int(numHeads)
    if h != numHeads or h < 1 or q.shape[0] % h or v.shape[0] % h:
        raise ValueError("numHeads must be a positive integer dividing the channel counts")
    qh = q.reshape(h, q.shape[0] // h, -1)
    kh = k.reshape(h, k.shape[0] // h, -1)
    vh = v.reshape(h, v.shape[0] // h, -1)
    scores = np.einsum("hct,hcs->hts", qh, kh) / np.sqrt(qh.shape[1])
    if CausalMask:
        mask = np.triu(np.ones((scores.shape[1], scores.shape[2]), dtype=bool), 1)
        scores = np.where(mask, -np.inf, scores)
    w = special.softmax(scores, axis=2)
    out = np.einsum("hts,hcs->hct", w, vh).reshape(v.shape[0], -1)
    return out, w


def sgdmupdate(params, gradients, velocity, learnRate=0.01, momentum=0.9):
    """One SGD-with-momentum step: v = momentum*v + lr*g, p = p - v; returns (new params, new velocity).

    Example: sgdmupdate([1.0, 2.0], [0.5, -0.5], [0, 0], 0.1)
    """
    p, g, v = _x(params, "params"), _x(gradients, "gradients"), _x(velocity, "velocity")
    if p.shape != g.shape or p.shape != v.shape:
        raise ValueError("params, gradients and velocity must have the same size")
    v2 = momentum * v + learnRate * g
    return p - v2, v2


def adamupdate(params, gradients, avgGrad, avgSqGrad, iteration, learnRate=0.001, gradDecay=0.9,
               sqGradDecay=0.999, epsilon=1e-8):
    """One Adam step with bias correction; returns (new params, new average gradient, new average squared gradient).

    Example: adamupdate([1.0], [0.1], [0.0], [0.0], 1)
    """
    p, g = _x(params, "params"), _x(gradients, "gradients")
    m, v = _x(avgGrad, "avgGrad"), _x(avgSqGrad, "avgSqGrad")
    if not (p.shape == g.shape == m.shape == v.shape):
        raise ValueError("params, gradients and averages must have the same size")
    if int(iteration) != iteration or iteration < 1:
        raise ValueError("iteration must be a positive integer")
    if not (0 <= gradDecay < 1 and 0 <= sqGradDecay < 1):
        raise ValueError("Decay factors must lie in [0, 1)")
    m2 = gradDecay * m + (1 - gradDecay) * g
    v2 = sqGradDecay * v + (1 - sqGradDecay) * g ** 2
    mh = m2 / (1 - gradDecay ** iteration)
    vh = v2 / (1 - sqGradDecay ** iteration)
    return p - learnRate * mh / (np.sqrt(vh) + epsilon), m2, v2


def rmspropupdate(params, gradients, avgSqGrad, learnRate=0.001, sqGradDecay=0.9, epsilon=1e-8):
    """One RMSProp step; returns (new params, new average squared gradient).

    Example: rmspropupdate([1.0], [0.1], [0.0])
    """
    p, g, v = _x(params, "params"), _x(gradients, "gradients"), _x(avgSqGrad, "avgSqGrad")
    if not (p.shape == g.shape == v.shape):
        raise ValueError("params, gradients and average must have the same size")
    if not 0 <= sqGradDecay < 1:
        raise ValueError("sqGradDecay must lie in [0, 1)")
    v2 = sqGradDecay * v + (1 - sqGradDecay) * g ** 2
    return p - learnRate * g / (np.sqrt(v2) + epsilon), v2


def numeric_bio_dl_functions():
    return (relu, leakyrelu, gelu, sigmoid, softmax, crossentropy, indexcrossentropy, huber, l1loss, l2loss, mse,
            maxpool, avgpool, dlconv, fullyconnect, batchnorm, layernorm, groupnorm, attention, sgdmupdate,
            adamupdate, rmspropupdate)
