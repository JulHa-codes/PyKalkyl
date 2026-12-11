"""Layers of the Network Lab engine (STUDIO.md, WP3): forward and backward passes in plain NumPy.

Conventions: batch first. Feature samples are (N, F), sequences (N, T, F) and token ids (N, T) integers
(0-based, below the vocabulary size). Shapes given to `Layer.build` exclude the batch axis: (F,), (T, F)
or (T,) for token ids; T may be None while the sequence length is unknown.

Every layer caches what it needs in `forward` and returns the input gradients from `backward(dy)`; the
parameter gradients land in `layer.grads` (same keys as `layer.params`, overwritten on each call). L2
penalties (`l2_penalty`, `add_l2_grads`) are kept separate from the data gradients; the network adds them.
Parameter, gradient and buffer arrays are updated in place, so optimizers may keep references to them; only
`build` and `astype` replace the arrays.

Recurrent gate order (columns of W (F, g*H), U (H, g*H) and b (g*H)):
  LSTM  input, forget, cell candidate, output; c = f*c + i*g, h = o*tanh(c); forget bias starts at 1.
  GRU   reset, update, candidate (reset applied after the recurrent product, one bias vector):
        r, z = sigmoid(x W_rz + h U_rz + b_rz), n = tanh(x W_n + r * (h U_n + b_n)), h = (1 - z) n + z h_prev.
Both match `bio_dl_m34.lstm` / `bio_dl_m34.gru` (after-multiplication) with W, U transposed.
"""

import math
import numbers

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import special

ACTIVATIONS = ("linear", "relu", "leaky_relu", "elu", "gelu", "silu", "tanh", "sigmoid", "softplus", "softmax")
RELU_FAMILY = frozenset({"relu", "leaky_relu", "elu", "gelu", "silu"})
INITIALIZERS = ("auto", "glorot_uniform", "glorot_normal", "he_uniform", "he_normal")
CATEGORIES = ("Inputs", "Core", "Normalization", "Convolution", "Recurrent", "Sequence", "Merge", "Outputs")
_ALPHA_DEFAULT = {"leaky_relu": 0.01, "elu": 1.0}
_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


class LayerError(ValueError):
    """A layer cannot be created or built; `node` names the layer (or graph node) at fault."""

    def __init__(self, message, node=None):
        super().__init__(message)
        self.message = message
        self.node = node


# ---------------------------------------------------------------- activations

def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def activation_forward(name, x, alpha=0.0):
    """Apply activation `name` element-wise (softmax over the last axis); alpha 0 means the standard value."""
    a = alpha or _ALPHA_DEFAULT.get(name, 0.0)
    if name == "linear":
        return x
    if name == "relu":
        return np.maximum(x, 0)
    if name == "leaky_relu":
        return np.where(x > 0, x, a * x)
    if name == "elu":
        return np.where(x > 0, x, a * np.expm1(np.minimum(x, 0)))
    if name == "gelu":
        return 0.5 * x * (1 + special.erf(x / _SQRT2))
    if name == "silu":
        return x * special.expit(x)
    if name == "tanh":
        return np.tanh(x)
    if name == "sigmoid":
        return special.expit(x)
    if name == "softplus":
        return np.logaddexp(0, x)
    if name == "softmax":
        return _softmax(x)
    raise ValueError(f"Unknown activation '{name}'")


def activation_backward(name, dy, x, y, alpha=0.0):
    """Gradient through activation `name` given its input x and output y."""
    a = alpha or _ALPHA_DEFAULT.get(name, 0.0)
    if name == "linear":
        return dy
    if name == "relu":
        return dy * (x > 0)
    if name == "leaky_relu":
        return np.where(x > 0, dy, a * dy)
    if name == "elu":
        return np.where(x > 0, dy, dy * (y + a))
    if name == "gelu":
        cdf = 0.5 * (1 + special.erf(x / _SQRT2))
        return dy * (cdf + x * np.exp(-0.5 * x * x) * _INV_SQRT_2PI)
    if name == "silu":
        s = special.expit(x)
        return dy * (s + y * (1 - s))
    if name == "tanh":
        return dy * (1 - y * y)
    if name == "sigmoid":
        return dy * y * (1 - y)
    if name == "softplus":
        return dy * special.expit(x)
    if name == "softmax":
        return y * (dy - (dy * y).sum(axis=-1, keepdims=True))
    raise ValueError(f"Unknown activation '{name}'")


# ---------------------------------------------------------------- initialization

def _init_method(init, activation):
    if init == "auto":
        return "he_uniform" if activation in RELU_FAMILY else "glorot_uniform"
    return init


def _init(rng, shape, fan_in, fan_out, method):
    if method == "glorot_uniform":
        lim = math.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-lim, lim, shape)
    if method == "glorot_normal":
        return rng.normal(0.0, math.sqrt(2.0 / (fan_in + fan_out)), shape)
    if method == "he_uniform":
        lim = math.sqrt(6.0 / fan_in)
        return rng.uniform(-lim, lim, shape)
    if method == "he_normal":
        return rng.normal(0.0, math.sqrt(2.0 / fan_in), shape)
    raise ValueError(f"Unknown initializer '{method}'")


def _orthogonal(rng, n):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.where(np.diag(r) == 0, 1.0, np.diag(r)))


def _fmt(shape):
    if shape is None:
        return "unknown"
    return "(" + ", ".join("?" if s is None else str(s) for s in shape) + (",)" if len(shape) == 1 else ")")


# ---------------------------------------------------------------- props

def _prop(name, kind, default, label, help, choices=None, min=None, max=None):
    d = {"name": name, "kind": kind, "default": default, "label": label}
    if choices is not None:
        d["choices"] = list(choices)
    if min is not None:
        d["min"] = min
    if max is not None:
        d["max"] = max
    d["help"] = help
    return d


def parse_shape_text(text):
    """Parse a target shape such as "10,4" or "-1, 8" into a tuple; at most one -1 is allowed."""
    if isinstance(text, (list, tuple)):
        parts = list(text)
    else:
        parts = [p for p in str(text).replace("(", "").replace(")", "").replace("x", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError("needs at least one dimension, e.g. 10,4")
    dims = []
    for p in parts:
        try:
            f = float(p)
        except (TypeError, ValueError):
            raise ValueError(f"'{str(p).strip()}' is not an integer") from None
        if f != int(f) or (int(f) < 1 and int(f) != -1):
            raise ValueError("dimensions must be positive integers (one may be -1)")
        dims.append(int(f))
    if dims.count(-1) > 1:
        raise ValueError("only one dimension may be -1")
    return tuple(dims)


def _coerce(spec, value, node):
    kind, label = spec["kind"], spec["label"]

    def fail(msg):
        raise LayerError(f"{label} {msg}", node=node)

    if kind in ("int", "float"):
        if isinstance(value, (bool, np.bool_)) or value is None:
            fail("must be a number")
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError:
                fail("must be a number")
        if not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
            fail("must be a finite number")
        if kind == "int":
            if float(value) != int(value):
                fail("must be an integer")
            value = int(value)
        else:
            value = float(value)
        if "min" in spec and value < spec["min"]:
            fail(f"must be at least {spec['min']}")
        if "max" in spec and value > spec["max"]:
            fail(f"must be at most {spec['max']}")
        return value
    if kind == "bool":
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, numbers.Integral) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in ("true", "false", "yes", "no", "1", "0"):
            return value.strip().lower() in ("true", "yes", "1")
        fail("must be true or false")
    if kind == "choice":
        v = str(value).strip().lower()
        if v not in spec["choices"]:
            fail("must be one of " + ", ".join(spec["choices"]))
        return v
    if kind == "shape":
        try:
            return ",".join(str(d) for d in parse_shape_text(value))
        except ValueError as exc:
            fail(str(exc))
    if kind == "text":
        return "" if value is None else str(value)
    raise LayerError(f"Unknown property kind '{kind}'", node=node)


_REGISTRY = {}


def _register(cls):
    _REGISTRY[cls.type] = cls
    return cls


def layer_class(type_):
    """Layer class for a catalog type, or None."""
    return _REGISTRY.get(type_)


def layer_types():
    """All layer type names in catalog order."""
    return [e["type"] for e in catalog()]


def normalize_props(type_, props, node=None):
    """Fill defaults and validate the props of a layer type; raises LayerError."""
    cls = _REGISTRY.get(type_)
    if cls is None:
        raise LayerError(f"Unknown layer type '{type_}'", node=node)
    if props is None:
        props = {}
    if not isinstance(props, dict):
        raise LayerError("Layer properties must be an object", node=node)
    rest = dict(props)
    out = {}
    for spec in cls.props_schema:
        out[spec["name"]] = _coerce(spec, rest.pop(spec["name"], spec["default"]), node)
    if rest:
        names = ", ".join(sorted(map(str, rest)))
        raise LayerError(f"{cls.label} has no propert{'y' if len(rest) == 1 else 'ies'} {names}", node=node)
    cls._check_props(out, node)
    return out


def create_layer(type_, name=None, props=None):
    """Create a layer of catalog type `type_` with validated props; raises LayerError(message, node=name)."""
    cls = _REGISTRY.get(type_)
    if cls is None:
        raise LayerError(f"Unknown layer type '{type_}'", node=name)
    return cls(name, props)


def catalog():
    """Layer library for the designer (STUDIO.md): one dict per type, grouped by category."""
    out = []
    for cat in CATEGORIES:
        for cls in _REGISTRY.values():
            if cls.category == cat:
                out.append({"type": cls.type, "label": cls.label, "category": cls.category, "symbol": cls.symbol,
                            "inputs": cls.inputs, "outputs": cls.outputs,
                            "props": [dict(p, choices=list(p["choices"])) if "choices" in p else dict(p)
                                      for p in cls.props_schema],
                            "help": cls.help})
    return out


# ---------------------------------------------------------------- base class

class Layer:
    """Base class: build once with the input shapes, then forward/backward on batches."""

    type = ""
    label = ""
    category = ""
    symbol = ""
    inputs = 1
    outputs = 1
    props_schema = ()
    help = ""

    def __init__(self, name=None, props=None):
        self.name = name or self.type
        self.props = normalize_props(self.type, props, self.name)
        self.params = {}
        self.grads = {}
        self.buffers = {}
        self.dtype = np.dtype(np.float32)
        self.in_shapes = None
        self.out_shape = None
        self.rng = np.random.default_rng(0)
        self._cache = None

    @classmethod
    def _check_props(cls, props, node):
        """Cross-property checks (subclasses)."""

    def __repr__(self):
        return f"{self.type}({self.name!r}, {self.props})"

    def _err(self, message):
        return LayerError(message, node=self.name)

    def build(self, in_shapes, rng=None):
        """Create the parameters for the given input shapes (without batch axis); returns the output shape."""
        shapes = [None if s is None else tuple(None if d is None else int(d) for d in s) for s in in_shapes]
        n = len(shapes)
        if self.inputs == "many":
            if n < 2:
                raise self._err(f"{self.label} needs at least two inputs")
        elif n != 1:
            raise self._err(f"{self.label} takes exactly one input, got {n}")
        if any(s is None for s in shapes):
            raise self._err("Input shape is unknown")
        if rng is not None:
            self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.in_shapes = shapes
        self.params, self.buffers = {}, {}
        out = tuple(self._build(shapes))
        self.out_shape = out
        self.astype(self.dtype)
        self.grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        return out

    def _build(self, shapes):
        return shapes[0]

    def forward(self, xs, training=False):
        raise NotImplementedError

    def backward(self, dy):
        raise NotImplementedError

    def num_params(self):
        return int(sum(p.size for p in self.params.values()))

    def flops(self, in_shapes=None):
        """Rough floating-point operations per sample (unknown lengths count as 1)."""
        shapes = self.in_shapes if in_shapes is None else in_shapes
        if not shapes:
            return 0
        shapes = [tuple(1 if d is None else d for d in s) for s in shapes]
        return int(self._flops(shapes))

    def _flops(self, shapes):
        return 0

    def l2_penalty(self):
        """L2 contribution 0.5 * l2 * sum(W**2) of this layer to the loss."""
        return 0.0

    def add_l2_grads(self):
        """Add the gradient of `l2_penalty` to `grads`."""

    def zero_grads(self):
        for g in self.grads.values():
            g[...] = 0

    def _set_grad(self, key, value):
        """Store a gradient in place, so references from `params`/`grads` stay valid across steps."""
        np.copyto(self.grads[key], value, casting="unsafe")

    def astype(self, dtype):
        """Convert parameters, gradients and buffers to float32 or float64."""
        d = np.dtype(dtype)
        if d not in (np.float32, np.float64):
            raise ValueError("dtype must be float32 or float64")
        self.dtype = d
        for store in (self.params, self.grads, self.buffers):
            for k, v in store.items():
                store[k] = np.asarray(v, dtype=d)
        return self

    # shape helpers
    def _vector(self, shape):
        if len(shape) != 1:
            raise self._err(f"{self.label} needs a feature vector input (features,), got shape {_fmt(shape)}")
        return shape[0]

    def _sequence(self, shape):
        if len(shape) != 2:
            raise self._err(f"{self.label} needs a sequence input (time steps, features), got shape {_fmt(shape)}")
        if shape[1] is None:
            raise self._err(f"{self.label} needs a known number of features")
        return shape

    def _vector_or_sequence(self, shape):
        if len(shape) not in (1, 2) or shape[-1] is None:
            raise self._err(f"{self.label} needs input shape (features,) or (time steps, features), "
                            f"got {_fmt(shape)}")
        return shape[-1]


def _size(shape):
    return int(np.prod([1 if d is None else d for d in shape])) if shape else 1


# ---------------------------------------------------------------- inputs

class _Input(Layer):
    inputs = 0
    category = "Inputs"

    def forward(self, xs, training=False):
        return np.asarray(xs[0], dtype=self.dtype)

    def backward(self, dy):
        return [dy]


@_register
class FeatureInput(_Input):
    type = "FeatureInput"
    label = "Feature input"
    symbol = "tablecells"
    help = "Entry point for tabular data: every sample is a vector of features (one row of the input table)."

    def _build(self, shapes):
        s = shapes[0]
        if len(s) != 1 or s[0] is None or s[0] < 1:
            raise self._err(f"Feature input expects samples of shape (features,), got {_fmt(s)}; "
                            "use a sequence input for time series")
        return s


@_register
class SequenceInput(_Input):
    type = "SequenceInput"
    label = "Sequence input"
    symbol = "waveform.path"
    help = "Entry point for time series and other sequences: every sample is a (time steps, features) matrix."

    def _build(self, shapes):
        s = shapes[0]
        if len(s) != 2 or s[1] is None or s[1] < 1 or (s[0] is not None and s[0] < 1):
            raise self._err(f"Sequence input expects samples of shape (time steps, features), got {_fmt(s)}")
        return s


@_register
class TokenInput(_Input):
    type = "TokenInput"
    label = "Token input"
    symbol = "textformat.abc"
    props_schema = (
        _prop("vocabulary", "int", 1000, "Vocabulary size", "Number of distinct token ids; ids run from 0 to "
              "vocabulary - 1.", min=2, max=10_000_000),
    )
    help = "Entry point for sequences of integer token ids (for example words or symbols); feed it into an embedding."

    def _build(self, shapes):
        s = shapes[0]
        if len(s) != 1 or (s[0] is not None and s[0] < 1):
            raise self._err(f"Token input expects samples of shape (time steps,) holding integer ids, got {_fmt(s)}")
        return s

    def forward(self, xs, training=False):
        ids = np.asarray(xs[0])
        if ids.dtype.kind == "f":
            if not np.all(np.isfinite(ids)) or np.any(ids != np.round(ids)):
                raise self._err("Token ids must be integers")
        elif ids.dtype.kind not in "iub":
            raise self._err("Token ids must be integers")
        ids = ids.astype(np.intp)
        if ids.size and (ids.min() < 0 or ids.max() >= self.props["vocabulary"]):
            raise self._err(f"Token ids must lie between 0 and {self.props['vocabulary'] - 1}")
        return ids

    def backward(self, dy):
        return [None]


# ---------------------------------------------------------------- core

@_register
class Dense(Layer):
    type = "Dense"
    label = "Dense"
    category = "Core"
    symbol = "circle.grid.3x3"
    props_schema = (
        _prop("units", "int", 16, "Units", "Number of output neurons.", min=1, max=100_000),
        _prop("activation", "choice", "relu", "Activation", "Function applied to the weighted sums.",
              choices=ACTIVATIONS),
        _prop("use_bias", "bool", True, "Use bias", "Add a learned offset to every output."),
        _prop("init", "choice", "auto", "Initialization", "Weight initialization; auto picks He scaling for "
              "rectifier-type activations and Glorot scaling otherwise.", choices=INITIALIZERS),
        _prop("l2", "float", 0.0, "L2 penalty", "Weight decay factor; adds 0.5 * l2 * sum(W^2) to the loss.",
              min=0.0),
    )
    help = ("Fully connected layer: every output is a weighted sum of all inputs plus a bias, followed by the "
            "activation. On sequences it acts on every time step with shared weights.")

    def _build(self, shapes):
        s = shapes[0]
        f = self._vector_or_sequence(s)
        u = self.props["units"]
        self.params["W"] = _init(self.rng, (f, u), f, u, _init_method(self.props["init"], self.props["activation"]))
        if self.props["use_bias"]:
            self.params["b"] = np.zeros(u)
        return s[:-1] + (u,)

    def forward(self, xs, training=False):
        x = xs[0]
        w = self.params["W"]
        z = (x.reshape(-1, w.shape[0]) @ w).reshape(x.shape[:-1] + (w.shape[1],))
        if "b" in self.params:
            z += self.params["b"]
        y = activation_forward(self.props["activation"], z)
        self._cache = (x, z, y)
        return y

    def backward(self, dy):
        x, z, y = self._cache
        w = self.params["W"]
        dz = activation_backward(self.props["activation"], dy, z, y).reshape(-1, w.shape[1])
        self._set_grad("W", x.reshape(-1, w.shape[0]).T @ dz)
        if "b" in self.params:
            self._set_grad("b", dz.sum(axis=0))
        return [(dz @ w.T).reshape(x.shape)]

    def _flops(self, shapes):
        s = shapes[0]
        return 2 * _size(s) * self.props["units"]

    def l2_penalty(self):
        l2 = self.props["l2"]
        return 0.5 * l2 * float(np.sum(self.params["W"] ** 2)) if l2 else 0.0

    def add_l2_grads(self):
        if self.props["l2"]:
            self.grads["W"] += self.props["l2"] * self.params["W"]


@_register
class Dropout(Layer):
    type = "Dropout"
    label = "Dropout"
    category = "Core"
    symbol = "circle.dotted"
    props_schema = (
        _prop("rate", "float", 0.2, "Rate", "Fraction of inputs set to zero during training; the rest are scaled "
              "by 1 / (1 - rate). Inactive during prediction.", min=0.0, max=0.95),
    )
    help = "Randomly silences a fraction of the inputs during training to reduce overfitting."

    def forward(self, xs, training=False):
        x = xs[0]
        rate = self.props["rate"]
        if training and rate > 0:
            keep = self.rng.random(x.shape, dtype=self.dtype) >= rate
            self._cache = keep * self.dtype.type(1.0 / (1.0 - rate))
            return x * self._cache
        self._cache = None
        return x

    def backward(self, dy):
        return [dy if self._cache is None else dy * self._cache]


@_register
class Activation(Layer):
    type = "Activation"
    label = "Activation"
    category = "Core"
    symbol = "function"
    props_schema = (
        _prop("function", "choice", "relu", "Function", "Element-wise function (softmax works on the last axis).",
              choices=ACTIVATIONS),
        _prop("alpha", "float", 0.0, "Alpha", "Negative slope for leaky_relu or saturation level for elu; "
              "0 uses the standard value (0.01 and 1.0).", min=0.0),
    )
    help = "Applies a non-linear function to every value of its input."

    def forward(self, xs, training=False):
        x = xs[0]
        y = activation_forward(self.props["function"], x, self.props["alpha"])
        self._cache = (x, y)
        return y

    def backward(self, dy):
        x, y = self._cache
        return [activation_backward(self.props["function"], dy, x, y, self.props["alpha"])]

    def _flops(self, shapes):
        return 4 * _size(shapes[0])


@_register
class Flatten(Layer):
    type = "Flatten"
    label = "Flatten"
    category = "Core"
    symbol = "rectangle.compress.vertical"
    help = "Turns a (time steps, features) sample into one long feature vector."

    def _build(self, shapes):
        s = shapes[0]
        if any(d is None for d in s):
            raise self._err("Flatten needs a known sequence length")
        return (_size(s),)

    def forward(self, xs, training=False):
        x = xs[0]
        self._cache = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dy):
        return [dy.reshape(self._cache)]


@_register
class Reshape(Layer):
    type = "Reshape"
    label = "Reshape"
    category = "Core"
    symbol = "square.resize"
    props_schema = (
        _prop("shape", "shape", "-1,1", "Target shape", "New sample shape without the batch axis, e.g. 10,4; one "
              "dimension may be -1 to take the remaining size."),
    )
    help = "Rearranges each sample into a new shape with the same number of values."

    def _build(self, shapes):
        s = shapes[0]
        if any(d is None for d in s):
            raise self._err("Reshape needs a known input size")
        total = _size(s)
        dims = list(parse_shape_text(self.props["shape"]))
        known = int(np.prod([d for d in dims if d != -1])) if dims else 1
        if -1 in dims:
            if total % known:
                raise self._err(f"Cannot reshape {_fmt(s)} into {self.props['shape']}")
            dims[dims.index(-1)] = total // known
        elif known != total:
            raise self._err(f"Cannot reshape {_fmt(s)} ({total} values) into {self.props['shape']} ({known} values)")
        if len(dims) > 2:
            raise self._err("Reshape supports vectors and (time steps, features) matrices only")
        return tuple(dims)

    def forward(self, xs, training=False):
        x = xs[0]
        self._cache = x.shape
        return x.reshape((x.shape[0],) + self.out_shape)

    def backward(self, dy):
        return [dy.reshape(self._cache)]


# ---------------------------------------------------------------- normalization

@_register
class BatchNorm(Layer):
    type = "BatchNorm"
    label = "Batch normalization"
    category = "Normalization"
    symbol = "slider.horizontal.3"
    props_schema = (
        _prop("momentum", "float", 0.9, "Momentum", "Weight of the old value when updating the running mean and "
              "variance used for prediction.", min=0.0, max=0.9999),
        _prop("epsilon", "float", 1e-5, "Epsilon", "Small number added to the variance for stability.",
              min=1e-12, max=1.0),
    )
    help = ("Standardizes every feature over the batch (and over time for sequences), then scales and shifts it "
            "with learned factors. Prediction uses running statistics collected during training.")

    def _build(self, shapes):
        f = self._vector_or_sequence(shapes[0])
        self.params["gamma"] = np.ones(f)
        self.params["beta"] = np.zeros(f)
        self.buffers["running_mean"] = np.zeros(f)
        self.buffers["running_var"] = np.ones(f)
        return shapes[0]

    def forward(self, xs, training=False):
        x = xs[0]
        axes = tuple(range(x.ndim - 1))
        eps = self.props["epsilon"]
        if training:
            mu = x.mean(axis=axes)
            var = x.var(axis=axes)
            n = x.size // x.shape[-1]
            m = self.props["momentum"]
            rm, rv = self.buffers["running_mean"], self.buffers["running_var"]
            rm[...] = m * rm + (1 - m) * mu
            rv[...] = m * rv + (1 - m) * var * (n / max(n - 1, 1))
        else:
            mu, var = self.buffers["running_mean"], self.buffers["running_var"]
        inv = 1.0 / np.sqrt(var + eps)
        xhat = (x - mu) * inv
        self._cache = (training, xhat, inv, axes)
        return xhat * self.params["gamma"] + self.params["beta"]

    def backward(self, dy):
        training, xhat, inv, axes = self._cache
        self._set_grad("gamma", (dy * xhat).sum(axis=axes))
        self._set_grad("beta", dy.sum(axis=axes))
        dxh = dy * self.params["gamma"]
        if not training:
            return [dxh * inv]
        n = dy.size // dy.shape[-1]
        return [(inv / n) * (n * dxh - dxh.sum(axis=axes) - xhat * (dxh * xhat).sum(axis=axes))]

    def _flops(self, shapes):
        return 6 * _size(shapes[0])


@_register
class LayerNorm(Layer):
    type = "LayerNorm"
    label = "Layer normalization"
    category = "Normalization"
    symbol = "slider.vertical.3"
    props_schema = (
        _prop("epsilon", "float", 1e-5, "Epsilon", "Small number added to the variance for stability.",
              min=1e-12, max=1.0),
    )
    help = "Standardizes the features of every sample (every time step) separately, then scales and shifts them."

    def _build(self, shapes):
        f = self._vector_or_sequence(shapes[0])
        self.params["gamma"] = np.ones(f)
        self.params["beta"] = np.zeros(f)
        return shapes[0]

    def forward(self, xs, training=False):
        x = xs[0]
        mu = x.mean(axis=-1, keepdims=True)
        inv = 1.0 / np.sqrt(x.var(axis=-1, keepdims=True) + self.props["epsilon"])
        xhat = (x - mu) * inv
        self._cache = (xhat, inv)
        return xhat * self.params["gamma"] + self.params["beta"]

    def backward(self, dy):
        xhat, inv = self._cache
        axes = tuple(range(dy.ndim - 1))
        self._set_grad("gamma", (dy * xhat).sum(axis=axes))
        self._set_grad("beta", dy.sum(axis=axes))
        dxh = dy * self.params["gamma"]
        f = dy.shape[-1]
        return [(inv / f) * (f * dxh - dxh.sum(axis=-1, keepdims=True)
                             - xhat * (dxh * xhat).sum(axis=-1, keepdims=True))]

    def _flops(self, shapes):
        return 8 * _size(shapes[0])


# ---------------------------------------------------------------- convolution

@_register
class Conv1D(Layer):
    type = "Conv1D"
    label = "Convolution 1-D"
    category = "Convolution"
    symbol = "square.stack.3d.up"
    props_schema = (
        _prop("filters", "int", 16, "Filters", "Number of output channels.", min=1, max=100_000),
        _prop("kernel", "int", 3, "Kernel size", "Number of time steps each filter covers.", min=1, max=10_000),
        _prop("stride", "int", 1, "Stride", "Step between filter positions.", min=1, max=10_000),
        _prop("padding", "choice", "same", "Padding", "valid: no padding (shorter output); same: zero padding on "
              "both sides; causal: padding at the start only, so no output sees future steps.",
              choices=("valid", "same", "causal")),
        _prop("dilation", "int", 1, "Dilation", "Spacing between the taps of a filter.", min=1, max=10_000),
        _prop("activation", "choice", "relu", "Activation", "Function applied to the filter responses.",
              choices=ACTIVATIONS),
    )
    help = ("Slides learned filters along the time axis of a sequence and detects local patterns; returns one "
            "channel per filter.")

    def _span(self):
        return self.props["dilation"] * (self.props["kernel"] - 1) + 1

    def _pads(self, t):
        span, s = self._span(), self.props["stride"]
        pad = self.props["padding"]
        if pad == "valid":
            return 0, 0
        if pad == "causal":
            return span - 1, 0
        total = max((-(-t // s) - 1) * s + span - t, 0)
        return total // 2, total - total // 2

    def _out_len(self, t):
        if t is None:
            return None
        lo, hi = self._pads(t)
        return (t + lo + hi - self._span()) // self.props["stride"] + 1

    def _build(self, shapes):
        t, f = self._sequence(shapes[0])
        tout = self._out_len(t)
        if tout is not None and tout < 1:
            raise self._err(f"Sequence of length {t} is shorter than the kernel span {self._span()}")
        k, c = self.props["kernel"], self.props["filters"]
        method = _init_method("auto", self.props["activation"])
        self.params["W"] = _init(self.rng, (k, f, c), k * f, k * c, method)
        self.params["b"] = np.zeros(c)
        return (tout, c)

    def forward(self, xs, training=False):
        x = xs[0]
        n, t, f = x.shape
        k, d, s = self.props["kernel"], self.props["dilation"], self.props["stride"]
        lo, hi = self._pads(t)
        xp = np.pad(x, ((0, 0), (lo, hi), (0, 0))) if lo or hi else x
        tp = xp.shape[1]
        tout = (tp - self._span()) // s + 1
        if tout < 1:
            raise self._err(f"Sequence of length {t} is shorter than the kernel span {self._span()}")
        win = sliding_window_view(xp, self._span(), axis=1)[:, ::s, :, ::d][:, :tout]   # (N, Tout, F, k)
        cols = win.transpose(0, 1, 3, 2).reshape(n * tout, k * f)
        w2 = self.params["W"].reshape(k * f, -1)
        z = (cols @ w2 + self.params["b"]).reshape(n, tout, -1)
        y = activation_forward(self.props["activation"], z)
        self._cache = (x.shape, lo, tp, tout, cols, z, y)
        return y

    def backward(self, dy):
        (n, t, f), lo, tp, tout, cols, z, y = self._cache
        k, d, s = self.props["kernel"], self.props["dilation"], self.props["stride"]
        c = self.props["filters"]
        dz = activation_backward(self.props["activation"], dy, z, y).reshape(n * tout, c)
        w2 = self.params["W"].reshape(k * f, c)
        self._set_grad("W", (cols.T @ dz).reshape(k, f, c))
        self._set_grad("b", dz.sum(axis=0))
        dcols = (dz @ w2.T).reshape(n, tout, k, f)
        dxp = np.zeros((n, tp, f), dtype=dz.dtype)
        stop = s * (tout - 1) + 1
        for j in range(k):
            dxp[:, j * d:j * d + stop:s] += dcols[:, :, j]
        return [dxp[:, lo:lo + t]]

    def _flops(self, shapes):
        t, f = shapes[0]
        tout = self._out_len(t) or 1
        return 2 * tout * self.props["kernel"] * f * self.props["filters"]


class _Pool(Layer):
    category = "Convolution"
    props_schema = (
        _prop("pool", "int", 2, "Pool size", "Number of time steps combined into one.", min=1, max=10_000),
        _prop("stride", "int", 2, "Stride", "Step between pooling windows.", min=1, max=10_000),
    )

    def _build(self, shapes):
        t, f = self._sequence(shapes[0])
        p, s = self.props["pool"], self.props["stride"]
        if t is not None and t < p:
            raise self._err(f"Sequence of length {t} is shorter than the pool size {p}")
        return (None if t is None else (t - p) // s + 1, f)

    def _windows(self, x):
        p, s = self.props["pool"], self.props["stride"]
        if x.shape[1] < p:
            raise self._err(f"Sequence of length {x.shape[1]} is shorter than the pool size {p}")
        tout = (x.shape[1] - p) // s + 1
        return sliding_window_view(x, p, axis=1)[:, ::s][:, :tout], tout     # (N, Tout, F, p)

    def _flops(self, shapes):
        return _size(shapes[0])


@_register
class MaxPool1D(_Pool):
    type = "MaxPool1D"
    label = "Max pooling 1-D"
    symbol = "arrow.down.to.line.compact"
    help = "Keeps the largest value of every window of time steps (per channel); shortens the sequence."

    def forward(self, xs, training=False):
        x = xs[0]
        win, tout = self._windows(x)
        arg = win.argmax(axis=-1)
        self._cache = (x.shape, arg, tout)
        return np.take_along_axis(win, arg[..., None], axis=-1)[..., 0]

    def backward(self, dy):
        shape, arg, tout = self._cache
        p, s = self.props["pool"], self.props["stride"]
        dx = np.zeros(shape, dtype=dy.dtype)
        stop = s * (tout - 1) + 1
        for j in range(p):
            dx[:, j:j + stop:s] += dy * (arg == j)
        return [dx]


@_register
class AvgPool1D(_Pool):
    type = "AvgPool1D"
    label = "Average pooling 1-D"
    symbol = "equal.square"
    help = "Averages every window of time steps (per channel); shortens the sequence."

    def forward(self, xs, training=False):
        x = xs[0]
        win, tout = self._windows(x)
        self._cache = (x.shape, tout)
        return win.mean(axis=-1)

    def backward(self, dy):
        shape, tout = self._cache
        p, s = self.props["pool"], self.props["stride"]
        dx = np.zeros(shape, dtype=dy.dtype)
        stop = s * (tout - 1) + 1
        g = dy / p
        for j in range(p):
            dx[:, j:j + stop:s] += g
        return [dx]


class _GlobalPool(Layer):
    category = "Convolution"

    def _build(self, shapes):
        _, f = self._sequence(shapes[0])
        return (f,)

    def _flops(self, shapes):
        return _size(shapes[0])


@_register
class GlobalAvgPool1D(_GlobalPool):
    type = "GlobalAvgPool1D"
    label = "Global average pooling"
    symbol = "sum"
    help = "Averages every channel over all time steps; turns a sequence into a feature vector."

    def forward(self, xs, training=False):
        x = xs[0]
        self._cache = x.shape
        return x.mean(axis=1)

    def backward(self, dy):
        shape = self._cache
        return [np.broadcast_to((dy / shape[1])[:, None, :], shape).copy()]


@_register
class GlobalMaxPool1D(_GlobalPool):
    type = "GlobalMaxPool1D"
    label = "Global max pooling"
    symbol = "chart.bar.xaxis"
    help = "Keeps the largest value of every channel over all time steps; turns a sequence into a feature vector."

    def forward(self, xs, training=False):
        x = xs[0]
        arg = x.argmax(axis=1)[:, None, :]
        self._cache = (x.shape, arg)
        return np.take_along_axis(x, arg, axis=1)[:, 0]

    def backward(self, dy):
        shape, arg = self._cache
        dx = np.zeros(shape, dtype=dy.dtype)
        np.put_along_axis(dx, arg, dy[:, None, :], axis=1)
        return [dx]


# ---------------------------------------------------------------- recurrent

_RNN_PROPS = (
    _prop("units", "int", 32, "Units", "Size of the hidden state.", min=1, max=10_000),
    _prop("return_sequences", "bool", False, "Return sequences", "Output the hidden state of every time step "
          "(for stacking recurrent layers or per-step outputs) instead of only the final one."),
    _prop("direction", "choice", "forward", "Direction", "Process the sequence forward, backward, or both "
          "ways (bidirectional).", choices=("forward", "backward", "both")),
    _prop("merge", "choice", "concat", "Merge", "How the two directions are combined when direction is both.",
          choices=("concat", "sum")),
    _prop("bptt", "int", 0, "Truncate gradient", "Backpropagate through at most this many time steps "
          "(chunks aligned to the sequence end); 0 uses the full sequence.", min=0, max=1_000_000),
)


class _Recurrent(Layer):
    category = "Recurrent"
    props_schema = _RNN_PROPS
    gates = 1

    def _runs(self):
        d = self.props["direction"]
        if d == "forward":
            return (("", False),)
        if d == "backward":
            return (("", True),)
        return (("", False), ("_rev", True))

    def _input_method(self):
        return "glorot_uniform"

    def _bias(self, h):
        return np.zeros(self.gates * h)

    def _build(self, shapes):
        t, f = self._sequence(shapes[0])
        h, g = self.props["units"], self.gates
        for sfx, _ in self._runs():
            self.params["W" + sfx] = _init(self.rng, (f, g * h), f, g * h, self._input_method())
            self.params["U" + sfx] = np.concatenate([_orthogonal(self.rng, h) for _ in range(g)], axis=1)
            self.params["b" + sfx] = self._bias(h)
        hout = 2 * h if self.props["direction"] == "both" and self.props["merge"] == "concat" else h
        return (t, hout) if self.props["return_sequences"] else (hout,)

    def _cut(self, t, steps):
        """True when the gradient must stop flowing from step t to t - 1 (truncated BPTT)."""
        k = self.props["bptt"]
        return k > 0 and (steps - t) % k == 0

    def forward(self, xs, training=False):
        x = xs[0]
        xt = np.ascontiguousarray(x.transpose(1, 0, 2))      # time-major (T, N, F)
        outs, caches = [], []
        for sfx, rev in self._runs():
            hs, cache = self._cell_forward(xt[::-1] if rev else xt, sfx)     # (T, N, H) in run order
            caches.append(cache)
            if self.props["return_sequences"]:
                outs.append(hs[::-1] if rev else hs)
            else:
                outs.append(hs[-1])
        self._cache = caches
        if len(outs) == 1:
            y = outs[0]
        elif self.props["merge"] == "concat":
            y = np.concatenate(outs, axis=-1)
        else:
            y = outs[0] + outs[1]
        if self.props["return_sequences"]:
            y = np.ascontiguousarray(y.transpose(1, 0, 2))
        return y

    def backward(self, dy):
        h = self.props["units"]
        seq = self.props["return_sequences"]
        if seq:
            dy = dy.transpose(1, 0, 2)
        runs = self._runs()
        if len(runs) == 2 and self.props["merge"] == "concat":
            parts = [dy[..., :h], dy[..., h:]]
        else:
            parts = [dy] * len(runs)
        dxt = None
        for (sfx, rev), cache, part in zip(runs, self._cache, parts):
            if seq:
                dhs = part[::-1] if rev else part
            else:
                dhs = np.zeros((cache[0], part.shape[0], h), dtype=part.dtype)
                dhs[-1] = part
            dx = self._cell_backward(dhs, cache, sfx)
            if rev:
                dx = dx[::-1]
            dxt = dx if dxt is None else dxt + dx
        return [np.ascontiguousarray(dxt.transpose(1, 0, 2))]

    def _flops(self, shapes):
        t, f = shapes[0]
        h, g = self.props["units"], self.gates
        return len(self._runs()) * t * (2 * (f + h) * g * h + 6 * g * h)


@_register
class LSTM(_Recurrent):
    type = "LSTM"
    label = "LSTM"
    symbol = "memorychip"
    gates = 4
    help = ("Long short-term memory: a recurrent layer with input, forget and output gates and a cell state that "
            "carries information over many time steps.")

    def _bias(self, h):
        b = np.zeros(4 * h)
        b[h:2 * h] = 1.0
        return b

    def _cell_forward(self, xt, sfx):
        w, u, b = self.params["W" + sfx], self.params["U" + sfx], self.params["b" + sfx]
        t, n, f = xt.shape
        h = self.props["units"]
        xt2 = xt.reshape(t * n, f)
        xw = (xt2 @ w + b).reshape(t, n, 4 * h)
        hs = np.zeros((t + 1, n, h), dtype=xw.dtype)
        cs = np.zeros((t + 1, n, h), dtype=xw.dtype)
        gates = np.empty((t, n, 4 * h), dtype=xw.dtype)
        tcs = np.empty((t, n, h), dtype=xw.dtype)
        for k in range(t):
            z = xw[k] + hs[k] @ u
            g = gates[k]
            special.expit(z[:, :2 * h], out=g[:, :2 * h])
            np.tanh(z[:, 2 * h:3 * h], out=g[:, 2 * h:3 * h])
            special.expit(z[:, 3 * h:], out=g[:, 3 * h:])
            c = g[:, h:2 * h] * cs[k] + g[:, :h] * g[:, 2 * h:3 * h]
            cs[k + 1] = c
            np.tanh(c, out=tcs[k])
            np.multiply(g[:, 3 * h:], tcs[k], out=hs[k + 1])
        return hs[1:], (t, xt2, hs, cs, gates, tcs)

    def _cell_backward(self, dhs, cache, sfx):
        t, xt2, hs, cs, gates, tcs = cache
        w, u = self.params["W" + sfx], self.params["U" + sfx]
        h = self.props["units"]
        ut = np.ascontiguousarray(u.T)
        n = hs.shape[1]
        dz_all = np.empty((t, n, 4 * h), dtype=dhs.dtype)
        dh_next = np.zeros((n, h), dtype=dhs.dtype)
        dc_next = np.zeros((n, h), dtype=dhs.dtype)
        for k in range(t - 1, -1, -1):
            g = gates[k]
            i, f, gg, o = g[:, :h], g[:, h:2 * h], g[:, 2 * h:3 * h], g[:, 3 * h:]
            tc = tcs[k]
            dh = dhs[k] + dh_next
            dc = dc_next + dh * o * (1 - tc * tc)
            dz = dz_all[k]
            dz[:, :h] = dc * gg * i * (1 - i)
            dz[:, h:2 * h] = dc * cs[k] * f * (1 - f)
            dz[:, 2 * h:3 * h] = dc * i * (1 - gg * gg)
            dz[:, 3 * h:] = dh * tc * o * (1 - o)
            if self._cut(k, t):
                dh_next = np.zeros_like(dh_next)
                dc_next = np.zeros_like(dc_next)
            else:
                dc_next = dc * f
                dh_next = dz @ ut
        dz2 = dz_all.reshape(t * n, 4 * h)
        self._set_grad("W" + sfx, xt2.T @ dz2)
        self._set_grad("U" + sfx, hs[:-1].reshape(t * n, h).T @ dz2)
        self._set_grad("b" + sfx, dz2.sum(axis=0))
        return (dz2 @ w.T).reshape(t, n, -1)


@_register
class GRU(_Recurrent):
    type = "GRU"
    label = "GRU"
    symbol = "cpu"
    gates = 3
    help = ("Gated recurrent unit: a lighter recurrent layer with reset and update gates; often as accurate as an "
            "LSTM with fewer parameters.")

    def _cell_forward(self, xt, sfx):
        w, u, b = self.params["W" + sfx], self.params["U" + sfx], self.params["b" + sfx]
        t, n, f = xt.shape
        h = self.props["units"]
        xt2 = xt.reshape(t * n, f)
        xw = xt2 @ w
        xw[:, :2 * h] += b[:2 * h]
        xw = xw.reshape(t, n, 3 * h)
        bn = b[2 * h:]
        hs = np.zeros((t + 1, n, h), dtype=xw.dtype)
        rz = np.empty((t, n, 2 * h), dtype=xw.dtype)
        cand = np.empty((t, n, h), dtype=xw.dtype)
        hn = np.empty((t, n, h), dtype=xw.dtype)
        for k in range(t):
            hu = hs[k] @ u
            special.expit(xw[k, :, :2 * h] + hu[:, :2 * h], out=rz[k])
            np.add(hu[:, 2 * h:], bn, out=hn[k])
            np.tanh(xw[k, :, 2 * h:] + rz[k, :, :h] * hn[k], out=cand[k])
            hs[k + 1] = cand[k] + rz[k, :, h:] * (hs[k] - cand[k])
        return hs[1:], (t, xt2, hs, rz, cand, hn)

    def _cell_backward(self, dhs, cache, sfx):
        t, xt2, hs, rz, cand, hn = cache
        w, u = self.params["W" + sfx], self.params["U" + sfx]
        h = self.props["units"]
        ut = np.ascontiguousarray(u.T)
        n = hs.shape[1]
        dxw = np.empty((t, n, 3 * h), dtype=dhs.dtype)
        dhu = np.empty((t, n, 3 * h), dtype=dhs.dtype)
        dh_next = np.zeros((n, h), dtype=dhs.dtype)
        for k in range(t - 1, -1, -1):
            r, z, c = rz[k, :, :h], rz[k, :, h:], cand[k]
            dh = dhs[k] + dh_next
            dan = dh * (1 - z) * (1 - c * c)
            dar = dan * hn[k] * r * (1 - r)
            daz = dh * (hs[k] - c) * z * (1 - z)
            dxw[k, :, :h] = dar
            dxw[k, :, h:2 * h] = daz
            dxw[k, :, 2 * h:] = dan
            dhu[k, :, :2 * h] = dxw[k, :, :2 * h]
            dhu[k, :, 2 * h:] = dan * r
            if self._cut(k, t):
                dh_next = np.zeros_like(dh_next)
            else:
                dh_next = dh * z + dhu[k] @ ut
        dxw2 = dxw.reshape(t * n, 3 * h)
        dhu2 = dhu.reshape(t * n, 3 * h)
        self._set_grad("W" + sfx, xt2.T @ dxw2)
        self._set_grad("U" + sfx, hs[:-1].reshape(t * n, h).T @ dhu2)
        self._set_grad("b" + sfx, dhu2.sum(axis=0))
        return (dxw2 @ w.T).reshape(t, n, -1)


@_register
class SimpleRNN(_Recurrent):
    type = "SimpleRNN"
    label = "Simple recurrent"
    symbol = "arrow.triangle.2.circlepath"
    gates = 1
    props_schema = _RNN_PROPS + (
        _prop("activation", "choice", "tanh", "Activation", "Function applied to the new hidden state.",
              choices=tuple(a for a in ACTIVATIONS if a != "softmax")),
    )
    help = "Plain recurrent layer: the new hidden state is a function of the current input and the previous state."

    def _input_method(self):
        return _init_method("auto", self.props["activation"])

    def _cell_forward(self, xt, sfx):
        w, u, b = self.params["W" + sfx], self.params["U" + sfx], self.params["b" + sfx]
        t, n, f = xt.shape
        h = self.props["units"]
        act = self.props["activation"]
        xt2 = xt.reshape(t * n, f)
        a = (xt2 @ w + b).reshape(t, n, h)
        hs = np.zeros((t + 1, n, h), dtype=a.dtype)
        for k in range(t):
            a[k] += hs[k] @ u
            hs[k + 1] = activation_forward(act, a[k])
        return hs[1:], (t, xt2, hs, a)

    def _cell_backward(self, dhs, cache, sfx):
        t, xt2, hs, a = cache
        w, u = self.params["W" + sfx], self.params["U" + sfx]
        h = self.props["units"]
        act = self.props["activation"]
        ut = np.ascontiguousarray(u.T)
        n = hs.shape[1]
        da = np.empty((t, n, h), dtype=dhs.dtype)
        dh_next = np.zeros((n, h), dtype=dhs.dtype)
        for k in range(t - 1, -1, -1):
            da[k] = activation_backward(act, dhs[k] + dh_next, a[k], hs[k + 1])
            dh_next = np.zeros_like(dh_next) if self._cut(k, t) else da[k] @ ut
        da2 = da.reshape(t * n, h)
        self._set_grad("W" + sfx, xt2.T @ da2)
        self._set_grad("U" + sfx, hs[:-1].reshape(t * n, h).T @ da2)
        self._set_grad("b" + sfx, da2.sum(axis=0))
        return (da2 @ w.T).reshape(t, n, -1)


# ---------------------------------------------------------------- sequence

@_register
class Embedding(Layer):
    type = "Embedding"
    label = "Embedding"
    category = "Sequence"
    symbol = "character.book.closed"
    props_schema = (
        _prop("dim", "int", 16, "Dimension", "Length of the learned vector for every token.", min=1, max=100_000),
    )
    help = "Maps every token id to a learned vector; must follow a token input."

    vocabulary = None    # set from the preceding token input before build

    def _build(self, shapes):
        s = shapes[0]
        if not self.vocabulary:
            raise self._err("An embedding must directly follow a token input")
        if len(s) != 1:
            raise self._err(f"An embedding needs token ids of shape (time steps,), got {_fmt(s)}")
        self.params["E"] = self.rng.uniform(-0.05, 0.05, (int(self.vocabulary), self.props["dim"]))
        return (s[0], self.props["dim"])

    def forward(self, xs, training=False):
        ids = np.asarray(xs[0])
        if ids.dtype.kind not in "iu":
            raise self._err("An embedding needs integer token ids")
        self._cache = ids
        return self.params["E"][ids]

    def backward(self, dy):
        ids = self._cache
        g = self.grads["E"]
        g[...] = 0
        np.add.at(g, ids.ravel(), dy.reshape(-1, g.shape[1]))
        return [None]


@_register
class PositionalEncoding(Layer):
    type = "PositionalEncoding"
    label = "Positional encoding"
    category = "Sequence"
    symbol = "waveform"
    help = ("Adds fixed sine and cosine patterns that tell later layers (such as attention) where each time step "
            "lies in the sequence. No parameters.")

    def _build(self, shapes):
        self._sequence(shapes[0])
        self._table = None
        return shapes[0]

    def _pe(self, t, f):
        if self._table is None or self._table.shape != (t, f) or self._table.dtype != self.dtype:
            pos = np.arange(t)[:, None]
            i = np.arange(f)[None, :]
            ang = pos / np.power(10000.0, (2 * (i // 2)) / f)
            self._table = np.where(i % 2 == 0, np.sin(ang), np.cos(ang)).astype(self.dtype)
        return self._table

    def forward(self, xs, training=False):
        x = xs[0]
        return x + self._pe(x.shape[1], x.shape[2])

    def backward(self, dy):
        return [dy]

    def _flops(self, shapes):
        return _size(shapes[0])


@_register
class MultiHeadAttention(Layer):
    type = "MultiHeadAttention"
    label = "Multi-head attention"
    category = "Sequence"
    symbol = "eye"
    props_schema = (
        _prop("heads", "int", 2, "Heads", "Number of attention heads working in parallel.", min=1, max=256),
        _prop("key_dim", "int", 8, "Key size", "Size of the query/key/value vectors of each head.", min=1,
              max=10_000),
        _prop("causal", "bool", False, "Causal", "Each time step attends only to itself and earlier steps."),
        _prop("dropout", "float", 0.0, "Dropout", "Dropout rate on the attention weights during training.",
              min=0.0, max=0.9),
    )
    help = ("Self-attention over the time steps: every step builds a weighted mix of all (or, if causal, all "
            "earlier) steps. The output has the same shape as the input.")

    def _build(self, shapes):
        _, f = self._sequence(shapes[0])
        hd = self.props["heads"] * self.props["key_dim"]
        for k in ("q", "k", "v"):
            self.params["W" + k] = _init(self.rng, (f, hd), f, hd, "glorot_uniform")
            self.params["b" + k] = np.zeros(hd)
        self.params["Wo"] = _init(self.rng, (hd, f), hd, f, "glorot_uniform")
        self.params["bo"] = np.zeros(f)
        return shapes[0]

    def forward(self, xs, training=False):
        x = xs[0]
        n, t, f = x.shape
        h, dk = self.props["heads"], self.props["key_dim"]
        p = self.params
        x2 = x.reshape(n * t, f)

        def proj(k):
            return (x2 @ p["W" + k] + p["b" + k]).reshape(n, t, h, dk).transpose(0, 2, 1, 3)

        q, k, v = proj("q"), proj("k"), proj("v")
        scale = 1.0 / math.sqrt(dk)
        s = (q @ k.transpose(0, 1, 3, 2)) * scale
        if self.props["causal"]:
            s = np.where(np.triu(np.ones((t, t), dtype=bool), 1), -np.inf, s)
        a = _softmax(s)
        rate = self.props["dropout"]
        mask = None
        ad = a
        if training and rate > 0:
            mask = (self.rng.random(a.shape, dtype=self.dtype) >= rate) * self.dtype.type(1.0 / (1.0 - rate))
            ad = a * mask
        o2 = (ad @ v).transpose(0, 2, 1, 3).reshape(n * t, h * dk)
        y = (o2 @ p["Wo"] + p["bo"]).reshape(n, t, f)
        self._cache = (x2, q, k, v, a, ad, mask, o2, (n, t, f))
        return y

    def backward(self, dy):
        x2, q, k, v, a, ad, mask, o2, (n, t, f) = self._cache
        h, dk = self.props["heads"], self.props["key_dim"]
        p = self.params
        dy2 = dy.reshape(n * t, f)
        self._set_grad("Wo", o2.T @ dy2)
        self._set_grad("bo", dy2.sum(axis=0))
        do = (dy2 @ p["Wo"].T).reshape(n, t, h, dk).transpose(0, 2, 1, 3)
        da = do @ v.transpose(0, 1, 3, 2)
        dv = ad.transpose(0, 1, 3, 2) @ do
        if mask is not None:
            da = da * mask
        ds = a * (da - (da * a).sum(axis=-1, keepdims=True)) * (1.0 / math.sqrt(dk))
        dq = ds @ k
        dkk = ds.transpose(0, 1, 3, 2) @ q
        dx = None
        for name, d in (("q", dq), ("k", dkk), ("v", dv)):
            d2 = d.transpose(0, 2, 1, 3).reshape(n * t, h * dk)
            self._set_grad("W" + name, x2.T @ d2)
            self._set_grad("b" + name, d2.sum(axis=0))
            part = d2 @ p["W" + name].T
            dx = part if dx is None else dx + part
        return [dx.reshape(n, t, f)]

    def _flops(self, shapes):
        t, f = shapes[0]
        hd = self.props["heads"] * self.props["key_dim"]
        return 2 * t * f * hd * 4 + 4 * t * t * hd


@_register
class LastStep(Layer):
    type = "LastStep"
    label = "Last time step"
    category = "Sequence"
    symbol = "forward.end"
    help = "Keeps only the last time step of a sequence, e.g. to predict one value from a whole window."

    def _build(self, shapes):
        _, f = self._sequence(shapes[0])
        return (f,)

    def forward(self, xs, training=False):
        x = xs[0]
        self._cache = x.shape
        return x[:, -1]

    def backward(self, dy):
        dx = np.zeros(self._cache, dtype=dy.dtype)
        dx[:, -1] = dy
        return [dx]


# ---------------------------------------------------------------- merge

class _Merge(Layer):
    inputs = "many"
    category = "Merge"

    def _build(self, shapes):
        first = shapes[0]
        for s in shapes[1:]:
            if s != first:
                raise self._err(f"{self.label} needs inputs of equal shape, got "
                                + ", ".join(_fmt(x) for x in shapes))
        return first

    def _flops(self, shapes):
        return _size(shapes[0]) * (len(shapes) - 1)


@_register
class Add(_Merge):
    type = "Add"
    label = "Add"
    symbol = "plus.circle"
    help = "Adds its inputs element by element (e.g. for residual connections); all inputs need the same shape."

    def forward(self, xs, training=False):
        self._cache = len(xs)
        y = xs[0] + xs[1]
        for x in xs[2:]:
            y = y + x
        return y

    def backward(self, dy):
        return [dy] * self._cache


@_register
class Multiply(_Merge):
    type = "Multiply"
    label = "Multiply"
    symbol = "multiply.circle"
    help = "Multiplies its inputs element by element (gating); all inputs need the same shape."

    def forward(self, xs, training=False):
        self._cache = list(xs)
        y = xs[0] * xs[1]
        for x in xs[2:]:
            y = y * x
        return y

    def backward(self, dy):
        xs = self._cache
        out = []
        for i in range(len(xs)):
            g = dy
            for j, x in enumerate(xs):
                if j != i:
                    g = g * x
            out.append(g)
        return out


@_register
class Concatenate(_Merge):
    type = "Concatenate"
    label = "Concatenate"
    symbol = "arrow.triangle.merge"
    help = "Joins its inputs along the feature axis; all other dimensions must agree."

    def _build(self, shapes):
        first = shapes[0]
        for s in shapes[1:]:
            if len(s) != len(first) or s[:-1] != first[:-1]:
                raise self._err("Concatenate needs inputs that differ only in the feature count, got "
                                + ", ".join(_fmt(x) for x in shapes))
        return first[:-1] + (sum(s[-1] for s in shapes),)

    def forward(self, xs, training=False):
        self._cache = np.cumsum([x.shape[-1] for x in xs])[:-1]
        return np.concatenate(xs, axis=-1)

    def backward(self, dy):
        return np.split(dy, self._cache, axis=-1)

    def _flops(self, shapes):
        return 0


# ---------------------------------------------------------------- heads

def _sample_weights(sample_weight, lead, dtype):
    if sample_weight is None:
        return None
    w = np.asarray(sample_weight, dtype=dtype)
    if w.shape != lead:
        if w.ndim == 1 and lead and w.shape[0] == lead[0]:
            w = np.broadcast_to(w.reshape((-1,) + (1,) * (len(lead) - 1)), lead)
        else:
            raise ValueError(f"Sample weights of shape {w.shape} do not match {lead}")
    return w


class _Head(Layer):
    category = "Outputs"
    outputs = 0
    output_size = None    # number of outputs K, set from the data before build

    def _build(self, shapes):
        s = shapes[0]
        f = self._vector_or_sequence(s)
        k = self.output_size
        if not k or int(k) < 1:
            raise self._err("The number of outputs is not known yet (it is set from the training data)")
        k = int(k)
        self._check_k(k)
        self.params["W"] = _init(self.rng, (f, k), f, k, "glorot_uniform")
        self.params["b"] = np.zeros(k)
        return s[:-1] + (k,)

    def _check_k(self, k):
        pass

    def forward(self, xs, training=False):
        x = xs[0]
        w = self.params["W"]
        self._cache = x
        return (x.reshape(-1, w.shape[0]) @ w + self.params["b"]).reshape(x.shape[:-1] + (w.shape[1],))

    def backward(self, dz):
        x = self._cache
        w = self.params["W"]
        dz2 = dz.reshape(-1, w.shape[1])
        self._set_grad("W", x.reshape(-1, w.shape[0]).T @ dz2)
        self._set_grad("b", dz2.sum(axis=0))
        return [(dz2 @ w.T).reshape(x.shape)]

    def _flops(self, shapes):
        return 2 * _size(shapes[0]) * (self.output_size or 1)

    def _finish(self, z, per_sample, dldz, sample_weight):
        """Mean of the (weighted) per-sample losses and the matching gradient with respect to z."""
        lead = z.shape[:-1]
        count = max(int(np.prod(lead)), 1)
        w = _sample_weights(sample_weight, lead, z.dtype)
        if w is None:
            return float(per_sample.sum()) / count, (dldz / count).astype(z.dtype, copy=False)
        return float((w * per_sample).sum()) / count, (dldz * (w / count)[..., None]).astype(z.dtype, copy=False)

    def _targets(self, z, targets):
        y = np.asarray(targets)
        if y.shape == z.shape:
            return y
        if z.shape[-1] == 1 and y.shape == z.shape[:-1]:
            return y[..., None]
        raise ValueError(f"Targets of shape {y.shape} do not match the network output {z.shape}")


@_register
class RegressionHead(_Head):
    type = "RegressionHead"
    label = "Regression output"
    symbol = "chart.xyaxis.line"
    props_schema = (
        _prop("loss", "choice", "mse", "Loss", "mse: mean squared error; mae: mean absolute error (robust); "
              "huber: squared for small errors, absolute for large ones.", choices=("mse", "mae", "huber")),
        _prop("delta", "float", 1.0, "Huber delta", "Error size where the huber loss switches from squared to "
              "absolute.", min=1e-12),
    )
    help = ("Output layer for numeric targets: a linear layer with one output per target (per time step on "
            "sequences).")

    def loss_and_grad(self, z, targets, sample_weight=None):
        """Loss of the pre-activation output z against numeric targets; returns (loss, dloss/dz)."""
        y = self._targets(z, targets).astype(z.dtype, copy=False)
        r = z - y
        k = z.shape[-1]
        loss = self.props["loss"]
        if loss == "mse":
            per, d = (r * r).mean(axis=-1), (2.0 / k) * r
        elif loss == "mae":
            per, d = np.abs(r).mean(axis=-1), np.sign(r) / k
        else:
            delta = self.props["delta"]
            a = np.abs(r)
            quad = a <= delta
            per = np.where(quad, 0.5 * r * r, delta * (a - 0.5 * delta)).mean(axis=-1)
            d = np.where(quad, r, delta * np.sign(r)) / k
        return self._finish(z, per, d, sample_weight)

    def predict_transform(self, z):
        return z


@_register
class ClassificationHead(_Head):
    type = "ClassificationHead"
    label = "Classification output"
    symbol = "square.grid.3x3.topleft.filled"
    props_schema = (
        _prop("mode", "choice", "single", "Mode", "single: exactly one class per sample (softmax with cross "
              "entropy); multi: any number of labels per sample (independent sigmoids).",
              choices=("single", "multi")),
        _prop("class_weights", "choice", "none", "Class weights", "balanced: weight samples inversely to the "
              "frequency of their class so rare classes count as much as common ones.",
              choices=("none", "balanced")),
    )
    help = ("Output layer for classes: a linear layer with one score per class, turned into probabilities "
            "(per time step on sequences).")

    def _check_k(self, k):
        if self.props["mode"] == "single" and k < 2:
            raise self._err("Single-label classification needs at least two classes")

    def loss_and_grad(self, z, targets, sample_weight=None):
        """Cross entropy of the scores z; targets are class indices (0-based), one-hot rows or, for multi-label,
        0/1 indicator rows. Returns (loss, dloss/dz)."""
        k = z.shape[-1]
        if self.props["mode"] == "multi":
            y = self._targets(z, targets).astype(z.dtype, copy=False)
            per = (np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))).mean(axis=-1)
            return self._finish(z, per, (special.expit(z) - y) / k, sample_weight)
        zmax = z.max(axis=-1, keepdims=True)
        e = np.exp(z - zmax)
        se = e.sum(axis=-1, keepdims=True)
        p = e / se
        logz = np.log(se) + zmax
        y = np.asarray(targets)
        if y.shape == z.shape:
            t = y.astype(z.dtype, copy=False)
            per = (t * (logz - z)).sum(axis=-1)
            d = p * t.sum(axis=-1, keepdims=True) - t
        elif y.shape == z.shape[:-1]:
            if y.dtype.kind == "f" and (not np.all(np.isfinite(y)) or np.any(y != np.round(y))):
                raise ValueError("Class targets must be integer indices")
            if y.dtype.kind not in "iufb":
                raise ValueError("Class targets must be integer indices")
            idx = y.astype(np.intp)
            if idx.size and (idx.min() < 0 or idx.max() >= k):
                raise ValueError(f"Class indices must lie between 0 and {k - 1}")
            per = logz[..., 0] - np.take_along_axis(z, idx[..., None], axis=-1)[..., 0]
            d = p.copy()
            np.put_along_axis(d, idx[..., None], np.take_along_axis(d, idx[..., None], axis=-1) - 1, axis=-1)
        else:
            raise ValueError(f"Targets of shape {y.shape} do not match the network output {z.shape}")
        return self._finish(z, per, d, sample_weight)

    def predict_transform(self, z):
        """Class probabilities (softmax for single-label, sigmoid per label for multi-label)."""
        return special.expit(z) if self.props["mode"] == "multi" else _softmax(z)
