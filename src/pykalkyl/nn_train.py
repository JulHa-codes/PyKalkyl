"""Training for Network Lab (STUDIO.md, WP4): data preparation, optimizers, schedules and the training loop.

The spec sections `data` and `training` are checked and completed by `normalize_data_spec` and
`normalize_training`. `prepare(spec, arrays)` turns workspace arrays into a `Dataset` (samples, encoded
targets, splits, scalers fitted on the training split only). `train(net, dataset, training)` runs the
mini-batch loop (or full-batch L-BFGS) with validation, early stopping and live progress through `jobs`;
`fit(spec, arrays)` does all of it in one call.

Metric conventions (progress `metric`/`val_metric`, `History.metric`):

* regression and sequence tasks: R², the mean of the per-target coefficients of determination (time steps
  of per-step targets pooled). Target scaling is affine per target and R² is invariant under such maps, so
  the value computed on scaled outputs equals the R² in original units;
* classification: accuracy (single-label: argmax equals the class; multi-label: share of correct 0/1
  decisions at threshold 0.5).

Losses are the head loss on scaled targets plus the L2 penalties of the layers; the training `loss` of an
epoch is the mean of its mini-batch losses (training mode, sample weights applied), `val_loss` is computed
in inference mode without sample weights.
"""

import copy
import math
import time

import numpy as np

from . import jobs

TASKS = ("regression", "classification", "sequence")
LAYOUTS = ("table", "windows", "sequences")
WINDOW_MODES = ("many_to_one", "many_to_many")
SPLIT_METHODS = ("random", "chronological", "stratified")
SOURCES = ("file", "workspace")
SCALERS = ("standard", "minmax", "none")
OPTIMIZERS = ("sgd", "adam", "adamw", "rmsprop", "lbfgs")
SCHEDULES = ("constant", "step", "exponential", "cosine", "plateau")
MONITORS = ("val_loss", "loss", "val_metric", "metric")
DTYPES = ("float32", "float64")
SPLITS = ("train", "validation", "test")

DEFAULT_DATA = {
    "source": "file",
    "inputs": [],
    "targets": [],
    "layout": "table",
    "window": {"length": 20, "horizon": 1, "stride": 1, "mode": "many_to_one"},
    "split": {"method": None, "validation": 0.15, "test": 0.15, "seed": 0},
    "normalize": {"inputs": "standard", "targets": "standard"},
}

DEFAULT_TRAINING = {
    "optimizer": "adam", "learning_rate": 0.001, "epochs": 200, "batch_size": 32,
    "schedule": {"type": "constant", "step": 50, "factor": 0.5, "patience": 5, "min_lr": 1e-6},
    "early_stopping": {"enabled": True, "monitor": "val_loss", "patience": 20, "min_delta": 0.0,
                       "restore_best": True},
    "clip_norm": None, "weight_decay": 0.0, "momentum": 0.9, "nesterov": False, "seed": 0, "dtype": "float32",
}

# Training metrics are computed on at most this many training samples per epoch.
EVAL_SAMPLES = 4096
# Progress reports inside an epoch happen at most this often (seconds); the job throttles events as well.
PARTIAL_INTERVAL = 0.2
_JOB_STATUS = {"finished": "finished", "early_stopped": "finished", "stopped": "stopped", "failed": "failed"}


class TrainingError(ValueError):
    """The data or training settings cannot be used; `path` names the spec entry at fault."""

    def __init__(self, message, path=None):
        super().__init__(f"{path}: {message}" if path else message)
        self.message = message
        self.path = path


# ---------------------------------------------------------------- spec checks

def _int(value, path, lo=None, hi=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(value)) or float(value) != int(value):
        raise TrainingError("must be an integer", path)
    v = int(value)
    if lo is not None and v < lo:
        raise TrainingError(f"must be at least {lo}", path)
    if hi is not None and v > hi:
        raise TrainingError(f"must be at most {hi}", path)
    return v


def _float(value, path, lo=None, hi=None, lo_open=False, hi_open=False, none=False):
    if value is None and none:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(value)):
        raise TrainingError("must be a finite number" + (" or null" if none else ""), path)
    v = float(value)
    if lo is not None and (v < lo or (lo_open and v == lo)):
        raise TrainingError(f"must be {'greater than' if lo_open else 'at least'} {lo:g}", path)
    if hi is not None and (v > hi or (hi_open and v == hi)):
        raise TrainingError(f"must be {'less than' if hi_open else 'at most'} {hi:g}", path)
    return v


def _bool(value, path):
    if not isinstance(value, (bool, np.bool_)):
        raise TrainingError("must be true or false", path)
    return bool(value)


def _choice(value, path, choices):
    if value not in choices:
        raise TrainingError(f"must be one of {', '.join(choices)} (got {value!r})", path)
    return value


def _merge(defaults, given, path):
    out = copy.deepcopy(defaults)
    if given is None:
        return out
    if not isinstance(given, dict):
        raise TrainingError("must be an object", path)
    for key, value in given.items():
        if isinstance(defaults.get(key), dict):
            out[key] = _merge(defaults[key], value, f"{path}.{key}")
        else:
            out[key] = copy.deepcopy(value)
    return out


def _names(value, path):
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise TrainingError("must be a list of variable names", path)
    return [v.strip() for v in value]


def normalize_data_spec(data, task="regression"):
    """Return a completed copy of the spec's `data` section (defaults from STUDIO.md); raises TrainingError.

    The split method defaults to chronological for windows, stratified for classification and random
    otherwise. Empty input or target lists are allowed here (drafts); `prepare` requires them.

    Example: normalize_data_spec({"inputs": ["x"], "targets": ["y"]}, "regression")
    """
    task = _choice(task or "regression", "task", TASKS)
    d = _merge(DEFAULT_DATA, data, "data")
    d["source"] = _choice(d["source"], "data.source", SOURCES)
    d["inputs"] = _names(d["inputs"], "data.inputs")
    d["targets"] = _names(d["targets"], "data.targets")
    d["layout"] = _choice(d["layout"], "data.layout", LAYOUTS)
    w = d["window"]
    w["length"] = _int(w["length"], "data.window.length", 1)
    w["horizon"] = _int(w["horizon"], "data.window.horizon", 0)
    w["stride"] = _int(w["stride"], "data.window.stride", 1)
    w["mode"] = _choice(w["mode"], "data.window.mode", WINDOW_MODES)
    s = d["split"]
    if s["method"] is None:
        s["method"] = ("chronological" if d["layout"] == "windows"
                       else "stratified" if task == "classification" else "random")
    s["method"] = _choice(s["method"], "data.split.method", SPLIT_METHODS)
    s["validation"] = _float(s["validation"], "data.split.validation", 0.0, 1.0, hi_open=True)
    s["test"] = _float(s["test"], "data.split.test", 0.0, 1.0, hi_open=True)
    if s["validation"] + s["test"] >= 1.0:
        raise TrainingError("validation and test fractions must leave samples for training", "data.split")
    s["seed"] = _int(s["seed"], "data.split.seed", 0)
    if s["method"] == "stratified" and task != "classification":
        raise TrainingError("stratified splits need a classification task; use random or chronological",
                            "data.split.method")
    n = d["normalize"]
    n["inputs"] = _choice(n["inputs"], "data.normalize.inputs", SCALERS)
    n["targets"] = _choice(n["targets"], "data.normalize.targets", SCALERS)
    if d["layout"] == "sequences" and len(d["inputs"]) > 1:
        raise TrainingError("the sequences layout takes exactly one input array (N, T, F)", "data.inputs")
    return d


def normalize_training(training):
    """Return a completed copy of the spec's `training` section (defaults from STUDIO.md); raises TrainingError.

    `batch_size` null means full batch. Extra key `nesterov` (default false) applies to sgd.

    Example: normalize_training({"optimizer": "sgd", "learning_rate": 0.01})
    """
    t = _merge(DEFAULT_TRAINING, training, "training")
    t["optimizer"] = _choice(t["optimizer"], "training.optimizer", OPTIMIZERS)
    t["learning_rate"] = _float(t["learning_rate"], "training.learning_rate", 0.0, lo_open=True)
    t["epochs"] = _int(t["epochs"], "training.epochs", 1, 1_000_000)
    if t["batch_size"] is not None:
        t["batch_size"] = _int(t["batch_size"], "training.batch_size", 1)
    s = t["schedule"]
    s["type"] = _choice(s["type"], "training.schedule.type", SCHEDULES)
    s["step"] = _int(s["step"], "training.schedule.step", 1)
    s["factor"] = _float(s["factor"], "training.schedule.factor", 0.0, 1.0, lo_open=True)
    s["patience"] = _int(s["patience"], "training.schedule.patience", 0)
    s["min_lr"] = _float(s["min_lr"], "training.schedule.min_lr", 0.0)
    e = t["early_stopping"]
    e["enabled"] = _bool(e["enabled"], "training.early_stopping.enabled")
    e["monitor"] = _choice(e["monitor"], "training.early_stopping.monitor", MONITORS)
    e["patience"] = _int(e["patience"], "training.early_stopping.patience", 0)
    e["min_delta"] = _float(e["min_delta"], "training.early_stopping.min_delta", 0.0)
    e["restore_best"] = _bool(e["restore_best"], "training.early_stopping.restore_best")
    t["clip_norm"] = _float(t["clip_norm"], "training.clip_norm", 0.0, lo_open=True, none=True)
    t["weight_decay"] = _float(t["weight_decay"], "training.weight_decay", 0.0)
    t["momentum"] = _float(t["momentum"], "training.momentum", 0.0, 1.0, hi_open=True)
    t["nesterov"] = _bool(t["nesterov"], "training.nesterov")
    t["seed"] = _int(t["seed"], "training.seed", 0)
    t["dtype"] = _choice(t["dtype"], "training.dtype", DTYPES)
    return t


# ---------------------------------------------------------------- scaling

class Scaler:
    """Per-feature scaling over the last axis: standard (mean 0, std 1), minmax ([0, 1]) or none.

    Example: s = Scaler("standard").fit(x_train); s.inverse(s.transform(x))
    """

    def __init__(self, kind="none"):
        self.kind = _choice(kind, "scaler", SCALERS)
        self.offset = None
        self.scale = None

    def fit(self, x):
        x = np.asarray(x, dtype=np.float64)
        flat = x.reshape(-1, x.shape[-1]) if x.ndim > 1 else x.reshape(-1, 1)
        f = flat.shape[1]
        if self.kind == "none" or flat.shape[0] == 0:
            self.offset, self.scale = np.zeros(f), np.ones(f)
        elif self.kind == "standard":
            self.offset, self.scale = flat.mean(axis=0), flat.std(axis=0)
        else:
            lo, hi = flat.min(axis=0), flat.max(axis=0)
            self.offset, self.scale = lo, hi - lo
        tiny = 1e-12 * np.maximum(np.abs(self.offset), 1.0)
        self.scale = np.where(self.scale > tiny, self.scale, 1.0)
        return self

    def transform(self, x):
        if self.offset is None:
            return np.asarray(x, dtype=np.float64)
        return (np.asarray(x, dtype=np.float64) - self.offset) / self.scale

    def inverse(self, x):
        if self.offset is None:
            return np.asarray(x, dtype=np.float64)
        return np.asarray(x, dtype=np.float64) * self.scale + self.offset

    def state(self):
        """Plain arrays for an .npz file: kind (text), offset, scale (empty when not fitted)."""
        return {"kind": np.array(self.kind),
                "offset": np.zeros(0) if self.offset is None else np.asarray(self.offset, dtype=np.float64),
                "scale": np.zeros(0) if self.scale is None else np.asarray(self.scale, dtype=np.float64)}

    @classmethod
    def from_state(cls, state):
        s = cls(str(np.asarray(state["kind"]).item()))
        off, sc = np.asarray(state["offset"], dtype=np.float64), np.asarray(state["scale"], dtype=np.float64)
        if off.size:
            s.offset, s.scale = off, sc
        return s

    def __repr__(self):
        return f"Scaler({self.kind!r})"


# ---------------------------------------------------------------- reading workspace variables

def _is_categorical(value):
    return isinstance(value, dict) and value.get("type") == "categorical"


def _categorical_codes(value):
    """0-based codes (float, NaN for undefined) and the category names of a PyKalkyl categorical array."""
    codes = np.asarray(value["codes"], dtype=np.float64).reshape(value.get("shape") or (-1,))
    codes[codes == 0] = np.nan
    return codes - 1.0, [str(c) for c in value["categories"]]


def _text(item):
    if isinstance(item, str):
        return item
    if isinstance(item, np.ndarray) and item.dtype.kind in "US":
        try:
            from .cells_m26 import _character_text

            text = _character_text(item)
            if isinstance(text, str):
                return text
        except Exception:  # pragma: no cover - fallback for unusual text arrays
            pass
        return "".join(str(c) for c in item.ravel())
    return str(item)


def _variable(arrays, name, path):
    if not isinstance(arrays, dict) and not hasattr(arrays, "__getitem__"):
        raise TrainingError("data arrays must be a mapping of variable names to arrays")
    try:
        return arrays[name]
    except (KeyError, IndexError):
        raise TrainingError(f"variable '{name}' is not in the workspace", path) from None


def _numeric(value, name, path):
    if _is_categorical(value):
        return _categorical_codes(value)[0]
    a = np.asarray(value)
    if a.dtype.kind in "biuf":
        return a.astype(np.float64)
    if a.dtype.kind == "c":
        raise TrainingError(f"variable '{name}' is complex; networks need real numbers", path)
    try:
        return a.astype(np.float64)
    except (TypeError, ValueError):
        raise TrainingError(f"variable '{name}' must be numeric", path) from None


def _columns(a, name):
    """(N,) -> (N, 1) with names; (N, F) -> names name_1..name_F."""
    if a.ndim == 1:
        return a[:, None], [name]
    return a, [f"{name}_{j + 1}" for j in range(a.shape[1])]


def _encode_labels(value, name, path):
    """Class indices (float, NaN for missing values) and the sorted class labels."""
    if _is_categorical(value):
        return _categorical_codes(value)
    a = np.asarray(value)
    if a.dtype.kind == "O":
        items = list(a.ravel())
        missing = [it is None or (isinstance(it, float) and math.isnan(it)) for it in items]
        numbers = all(m or (isinstance(it, (int, float, bool, np.number, np.bool_)) and not isinstance(it, str))
                      for it, m in zip(items, missing))
        if numbers:
            a = np.array([np.nan if m else float(it) for it, m in zip(items, missing)]).reshape(a.shape)
        else:
            texts = ["" if m else _text(it).strip() for it, m in zip(items, missing)]
            a = np.array(texts, dtype=str).reshape(a.shape)
    if a.dtype.kind in "US":
        a = np.char.strip(a.astype(str))
        present = (a != "") & (a != "<undefined>")
        classes = np.unique(a[present])
        codes = np.full(a.shape, np.nan)
        codes[present] = np.searchsorted(classes, a[present])
        return codes, [str(c) for c in classes]
    if a.dtype.kind == "b":
        classes = np.unique(a)
        return np.searchsorted(classes, a).astype(np.float64), [bool(c) for c in classes]
    if a.dtype.kind not in "iuf":
        raise TrainingError(f"variable '{name}' cannot be used as class labels", path)
    a = a.astype(np.float64)
    present = np.isfinite(a)
    classes = np.unique(a[present])
    codes = np.full(a.shape, np.nan)
    codes[present] = np.searchsorted(classes, a[present])
    return codes, [int(c) if float(c).is_integer() else float(c) for c in classes]


def _numeric_targets(arrays, names, lead, path):
    """Concatenate numeric targets with leading shape `lead` along a last axis: (*lead, K) and column names."""
    blocks, cols = [], []
    for name in names:
        a = _numeric(_variable(arrays, name, path), name, path)
        if a.shape == lead:
            blocks.append(a[..., None])
            cols.append(name)
        elif a.ndim == len(lead) + 1 and a.shape[:-1] == lead:
            blocks.append(a)
            cols += [name] if a.shape[-1] == 1 else [f"{name}_{j + 1}" for j in range(a.shape[-1])]
        else:
            want = ", ".join(str(d) for d in lead)
            raise TrainingError(f"target '{name}' has shape {a.shape}; expected ({want}) or ({want}, K)", path)
    return np.concatenate(blocks, axis=-1), cols


def _class_targets(arrays, names, lead, multi, path):
    """Encoded class targets: indices (*lead) as float with NaN for missing, or 0/1 rows for multi-label."""
    if multi:
        y, cols = _numeric_targets(arrays, names, lead, path)
        ok = np.isnan(y) | (y == 0) | (y == 1)
        if not ok.all():
            raise TrainingError("multi-label targets must be 0/1 indicator columns", path)
        return y, cols, cols
    if len(names) != 1:
        raise TrainingError("single-label classification takes exactly one target variable", path)
    name = names[0]
    raw = _variable(arrays, name, path)
    if _is_categorical(raw) or isinstance(raw, (list, tuple)) or np.asarray(raw).dtype.kind in "OUSb":
        codes, classes = _encode_labels(raw, name, path)
        if codes.size == int(np.prod(lead)) and codes.shape != lead:
            codes = codes.reshape(lead)
        if codes.shape != lead:
            raise TrainingError(f"target '{name}' has shape {codes.shape}; expected {lead}", path)
        return codes, classes, [name]
    a = np.asarray(raw, dtype=np.float64)
    if a.ndim == len(lead) + 1 and a.shape[:-1] == lead and a.shape[-1] == 1:
        a = a[..., 0]
    if a.shape == lead:
        codes, classes = _encode_labels(a, name, path)
        return codes, classes, [name]
    if a.ndim == len(lead) + 1 and a.shape[:-1] == lead and a.shape[-1] >= 2:
        k = a.shape[-1]
        rows_ok = np.isnan(a).any(axis=-1) | (np.all((a == 0) | (a == 1), axis=-1) & (a.sum(axis=-1) == 1))
        if not rows_ok.all():
            raise TrainingError(f"target '{name}' looks like one-hot rows but some rows are not 0/1 with a "
                                "single 1; for several labels per sample use the multi mode of the "
                                "classification output", path)
        codes = np.where(np.isnan(a).any(axis=-1), np.nan, np.argmax(np.nan_to_num(a), axis=-1).astype(float))
        return codes, list(range(k)), [name]
    raise TrainingError(f"target '{name}' has shape {a.shape}; expected labels of shape {lead} or one-hot "
                        f"rows {lead + ('K',)}", path)


# ---------------------------------------------------------------- dataset

def _graph_info(graph):
    """(head type, head props, input type) from a spec graph, or Nones."""
    head_type, head_props, input_type = None, {}, None
    if isinstance(graph, dict):
        for node in graph.get("nodes") or []:
            if not isinstance(node, dict):
                continue
            if node.get("type") in ("RegressionHead", "ClassificationHead"):
                head_type, head_props = node["type"], node.get("props") or {}
            elif node.get("type") in ("FeatureInput", "SequenceInput", "TokenInput"):
                input_type = node["type"]
    return head_type, head_props, input_type


class _Samples:
    """All usable samples before splitting (internal)."""


def _collect(spec, arrays):
    if not isinstance(spec, dict):
        raise TrainingError("the network spec must be an object")
    task = _choice(spec.get("task") or "regression", "task", TASKS)
    data = normalize_data_spec(spec.get("data"), task)
    head_type, head_props, input_type = _graph_info(spec.get("graph"))
    classification = task == "classification"
    if head_type is not None and (head_type == "ClassificationHead") != classification:
        out = "a classification output" if head_type == "ClassificationHead" else "a regression output"
        raise TrainingError(f"the task is {task} but the network has {out}", "graph")
    multi = classification and head_props.get("mode", "single") == "multi"
    tokens = input_type == "TokenInput"
    if not data["inputs"]:
        raise TrainingError("choose at least one input variable", "data.inputs")
    if not data["targets"]:
        raise TrainingError("choose at least one target variable", "data.targets")
    layout, win = data["layout"], data["window"]
    notes = []
    per_step = False

    if layout == "table":
        blocks, fnames = [], []
        for name in data["inputs"]:
            a = _numeric(_variable(arrays, name, "data.inputs"), name, "data.inputs")
            if a.ndim > 2 or a.ndim == 0:
                raise TrainingError(f"input '{name}' has shape {a.shape}; the table layout needs (N,) or (N, F) "
                                    "arrays (use the sequences layout for (N, T, F))", "data.inputs")
            b, nm = _columns(a, name)
            blocks.append(b)
            fnames += nm
        n_rows = {b.shape[0] for b in blocks}
        if len(n_rows) != 1:
            raise TrainingError("all inputs must have the same number of rows", "data.inputs")
        x = np.concatenate(blocks, axis=1)
        lead = (x.shape[0],)
        time_index = np.arange(x.shape[0])
    elif layout == "sequences":
        name = data["inputs"][0]
        a = _numeric(_variable(arrays, name, "data.inputs"), name, "data.inputs")
        if a.ndim == 2 and not tokens:
            a = a[:, :, None]
        if (a.ndim != 2 if tokens else a.ndim != 3):
            want = "(N, T)" if tokens else "(N, T, F)"
            raise TrainingError(f"input '{name}' has shape {a.shape}; the sequences layout needs {want}",
                                "data.inputs")
        x = a
        fnames = [name] if tokens or a.shape[-1] == 1 else [f"{name}_{j + 1}" for j in range(a.shape[-1])]
        per_step = win["mode"] == "many_to_many"
        lead = (x.shape[0], x.shape[1]) if per_step else (x.shape[0],)
        time_index = np.arange(x.shape[0])
    else:  # windows
        blocks, fnames = [], []
        for name in data["inputs"]:
            a = _numeric(_variable(arrays, name, "data.inputs"), name, "data.inputs")
            if a.ndim > 2 or a.ndim == 0:
                raise TrainingError(f"input '{name}' has shape {a.shape}; the windows layout needs time series "
                                    "(T,) or (T, F)", "data.inputs")
            b, nm = _columns(a, name)
            blocks.append(b)
            fnames += nm
        if len({b.shape[0] for b in blocks}) != 1:
            raise TrainingError("all input series must have the same length", "data.inputs")
        series = np.concatenate(blocks, axis=1)
        if tokens:
            if series.shape[1] != 1:
                raise TrainingError("token inputs take one series of token ids", "data.inputs")
            series = series[:, 0]
        lead = (series.shape[0],)
        per_step = win["mode"] == "many_to_many"

    # targets (for windows first as series, then cut into windows)
    if classification:
        y, classes, tnames = _class_targets(arrays, data["targets"], lead, multi, "data.targets")
    else:
        y, tnames = _numeric_targets(arrays, data["targets"], lead, "data.targets")
        classes = None

    if layout == "windows":
        length, horizon, stride = win["length"], win["horizon"], win["stride"]
        t_len = series.shape[0]
        starts = np.arange(0, t_len - length - horizon + 1, stride)
        if starts.size == 0:
            raise TrainingError(f"the series has {t_len} steps, too few for windows of length {length} with "
                                f"horizon {horizon}", "data.window")
        steps = starts[:, None] + np.arange(length)
        x = series[steps]
        y = y[steps + horizon] if per_step else y[starts + length - 1 + horizon]
        time_index = starts + length - 1 + horizon
        if horizon == 0 and set(data["targets"]) & set(data["inputs"]):
            notes.append("The target is also an input and the horizon is 0: the network sees the value it "
                         "has to predict")

    # missing values
    n_all = x.shape[0]
    bad = ~np.isfinite(x.reshape(n_all, -1)).all(axis=1)
    bad |= np.isnan(np.asarray(y, dtype=np.float64).reshape(n_all, -1)).any(axis=1)
    if bad.any():
        keep = ~bad
        x, y, time_index = x[keep], y[keep], time_index[keep]
        what = "windows" if layout == "windows" else "samples"
        notes.append(f"Dropped {int(bad.sum())} of {n_all} {what} with missing values")
    if x.shape[0] == 0:
        raise TrainingError("no samples remain after removing missing values", "data")
    if tokens:
        if np.any(x != np.round(x)) or np.any(x < 0):
            raise TrainingError("token ids must be non-negative integers", "data.inputs")
        x = x.astype(np.int64)
    if classification and not multi:
        y = y.astype(np.int64)
        if len(classes) < 2:
            raise TrainingError(f"classification needs at least two classes; found {len(classes)}",
                                "data.targets")
        present = np.unique(y)
        if present.size < len(classes):
            missing = [str(classes[i]) for i in range(len(classes)) if i not in set(present.tolist())]
            notes.append(f"Classes without samples: {', '.join(missing)}")

    s = _Samples()
    s.task, s.data, s.classification, s.multi, s.tokens = task, data, classification, multi, tokens
    s.layout, s.window, s.per_step = layout, dict(win), per_step
    s.x, s.y, s.time_index, s.classes = x, y, time_index, classes
    s.feature_names, s.target_names = fnames, tnames
    s.balanced = classification and head_props.get("class_weights", "none") == "balanced"
    s.notes = notes
    return s


def _counts(n, val, test):
    n_test = int(round(test * n))
    n_val = int(round(val * n))
    if test > 0:
        n_test = max(n_test, 1)
    if val > 0:
        n_val = max(n_val, 1)
    if n - n_val - n_test < 1:
        raise TrainingError(f"{n} samples are not enough for the requested validation and test fractions",
                            "data.split")
    return n - n_val - n_test, n_val, n_test


def _split(samples, split):
    """Index arrays (train, validation, test) for the split settings; may add notes."""
    n = samples.x.shape[0]
    n_train, n_val, n_test = _counts(n, split["validation"], split["test"])
    rng = np.random.default_rng(split["seed"])
    method = split["method"]
    if method == "stratified" and (samples.multi or samples.per_step or not samples.classification):
        samples.notes.append("Stratified splits need one class per sample; used a random split")
        method = "random"
    if method == "chronological":
        order = np.arange(n)
        train, val, test = order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]
        return train, val, test
    if method == "random":
        order = rng.permutation(n)
    else:
        # Spread every class evenly over the order: key = (rank within class + jitter) / class size.
        y = samples.y
        key = np.empty(n)
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            idx = idx[rng.permutation(idx.size)]
            key[idx] = (np.arange(idx.size) + rng.random(idx.size)) / idx.size
        order = np.argsort(key, kind="stable")
    test, val, train = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]
    return np.sort(train), np.sort(val), np.sort(test)


class Dataset:
    """Prepared samples of a network spec: scaled inputs, encoded targets, splits and metadata.

    Splits: `x_train, y_train, x_val, y_val, x_test, y_test` (scaled inputs; scaled numeric targets or class
    indices / 0/1 rows), `y_train_raw, y_val_raw, y_test_raw` (targets in original units),
    `t_train, t_val, t_test` (time or row index of every sample), `sample_weight_train` (balanced class
    weights or None). Metadata: `task`, `classification`, `multi_label`, `tokens`, `layout`, `window`,
    `per_step`, `input_shape`, `output_size`, `classes`, `feature_names`, `target_names`, `x_scaler`,
    `y_scaler`, `notes`. A dataset made by `from_state` has the metadata only.
    """

    def __init__(self):
        self.task = "regression"
        self.classification = False
        self.multi_label = False
        self.tokens = False
        self.layout = "table"
        self.window = dict(DEFAULT_DATA["window"])
        self.per_step = False
        self.input_shape = None
        self.output_size = None
        self.classes = None
        self.feature_names = []
        self.target_names = []
        self.x_scaler = Scaler("none")
        self.y_scaler = Scaler("none")
        self.notes = []
        self.sample_weight_train = None
        for split in ("train", "val", "test"):
            for prefix in ("x_", "y_", "t_"):
                setattr(self, f"{prefix}{split}", None)
            setattr(self, f"y_{split}_raw", None)

    @staticmethod
    def _key(split):
        key = {"train": "train", "validation": "val", "val": "val", "test": "test"}.get(split)
        if key is None:
            raise ValueError(f"Unknown split '{split}'; use train, validation or test")
        return key

    def split(self, name):
        """(x, y, y_raw) of the split `train`, `validation` or `test` (None entries when not prepared)."""
        k = self._key(name)
        return getattr(self, f"x_{k}"), getattr(self, f"y_{k}"), getattr(self, f"y_{k}_raw")

    def n(self, name):
        x = getattr(self, f"x_{self._key(name)}")
        return 0 if x is None else int(x.shape[0])

    @property
    def metric_name(self):
        return "accuracy" if self.classification else "r2"

    def transform_inputs(self, x):
        if self.tokens:
            return np.asarray(x)
        return self.x_scaler.transform(x)

    def inverse_targets(self, y):
        """Network regression outputs (scaled) -> original units; classification outputs unchanged."""
        if self.classification:
            return np.asarray(y)
        return self.y_scaler.inverse(y)

    def summary(self):
        return {"samples": {s: self.n(s) for s in SPLITS}, "input_shape": self.input_shape,
                "output_size": self.output_size, "classes": self.classes, "features": self.feature_names,
                "targets": self.target_names, "notes": list(self.notes)}

    def state(self):
        """Metadata needed at prediction time as plain arrays (keys without dots; suitable for an .npz file)."""
        st = {
            "task": np.array(self.task), "classification": np.array(self.classification),
            "multi_label": np.array(self.multi_label), "tokens": np.array(self.tokens),
            "layout": np.array(self.layout), "per_step": np.array(self.per_step),
            "window_length": np.array(self.window["length"]), "window_horizon": np.array(self.window["horizon"]),
            "window_stride": np.array(self.window["stride"]), "window_mode": np.array(self.window["mode"]),
            "input_shape": np.array(self.input_shape, dtype=np.int64),
            "output_size": np.array(self.output_size, dtype=np.int64),
            "feature_names": np.array(self.feature_names, dtype=str),
            "target_names": np.array(self.target_names, dtype=str),
        }
        if self.classes is not None:
            st["classes"] = np.array(self.classes)
        for prefix, scaler in (("x_scaler", self.x_scaler), ("y_scaler", self.y_scaler)):
            for k, v in scaler.state().items():
                st[f"{prefix}/{k}"] = v
        return st

    @classmethod
    def from_state(cls, state):
        """Dataset holding the metadata of `state()` (no samples), e.g. after loading a saved model."""
        def item(key):
            return np.asarray(state[key]).item()

        d = cls()
        d.task = str(item("task"))
        d.classification = bool(item("classification"))
        d.multi_label = bool(item("multi_label"))
        d.tokens = bool(item("tokens"))
        d.layout = str(item("layout"))
        d.per_step = bool(item("per_step"))
        d.window = {"length": int(item("window_length")), "horizon": int(item("window_horizon")),
                    "stride": int(item("window_stride")), "mode": str(item("window_mode"))}
        d.input_shape = tuple(int(v) for v in np.asarray(state["input_shape"]).ravel())
        d.output_size = int(item("output_size"))
        d.feature_names = [str(v) for v in np.asarray(state["feature_names"]).ravel()]
        d.target_names = [str(v) for v in np.asarray(state["target_names"]).ravel()]
        if "classes" in state:
            d.classes = np.asarray(state["classes"]).tolist()
        d.x_scaler = Scaler.from_state({k: state[f"x_scaler/{k}"] for k in ("kind", "offset", "scale")})
        d.y_scaler = Scaler.from_state({k: state[f"y_scaler/{k}"] for k in ("kind", "offset", "scale")})
        return d

    def __repr__(self):
        sizes = ", ".join(f"{s} {self.n(s)}" for s in SPLITS)
        return f"<Dataset {self.task}, {self.layout}, input {self.input_shape}, outputs {self.output_size}, {sizes}>"


def _build(samples, idx_train, idx_val, idx_test, normalize):
    d = Dataset()
    d.task, d.classification, d.multi_label, d.tokens = (samples.task, samples.classification, samples.multi,
                                                         samples.tokens)
    d.layout, d.window, d.per_step = samples.layout, dict(samples.window), samples.per_step
    d.classes = None if samples.classes is None else list(samples.classes)
    d.feature_names, d.target_names = list(samples.feature_names), list(samples.target_names)
    d.notes = list(samples.notes)
    d.input_shape = tuple(int(v) for v in samples.x.shape[1:])
    if samples.classification:
        d.output_size = len(samples.target_names) if samples.multi else len(samples.classes)
    else:
        d.output_size = int(samples.y.shape[-1])
    d.x_scaler = Scaler("none" if samples.tokens else normalize["inputs"])
    d.y_scaler = Scaler("none" if samples.classification else normalize["targets"])
    if not samples.tokens:
        d.x_scaler.fit(samples.x[idx_train])
    if not samples.classification:
        d.y_scaler.fit(samples.y[idx_train])
    for key, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        idx = np.asarray(idx, dtype=np.int64)
        x, y = samples.x[idx], samples.y[idx]
        setattr(d, f"x_{key}", x if samples.tokens else d.x_scaler.transform(x))
        setattr(d, f"y_{key}_raw", y)
        setattr(d, f"y_{key}", y if samples.classification else d.y_scaler.transform(y))
        setattr(d, f"t_{key}", samples.time_index[idx])
    if samples.balanced:
        if samples.multi:
            d.notes.append("Balanced class weights apply to single-label classification only")
        else:
            k = len(samples.classes)
            counts = np.bincount(d.y_train.ravel(), minlength=k).astype(np.float64)
            present = counts > 0
            weights = np.zeros(k)
            weights[present] = counts.sum() / (present.sum() * counts[present])
            d.sample_weight_train = weights[d.y_train]
    return d


def prepare(spec, arrays):
    """Turn workspace arrays into a Dataset following the spec's `task`, `data` and (optional) `graph`.

    `arrays` maps variable names to arrays (or PyKalkyl categorical arrays for class labels). The graph's
    output layer decides single- or multi-label classification and balanced class weights; a token input
    keeps integer inputs unscaled.

    Example: prepare({"task": "regression", "data": {"inputs": ["x"], "targets": ["y"]}}, {"x": x, "y": y})
    """
    samples = _collect(spec, arrays)
    idx = _split(samples, samples.data["split"])
    return _build(samples, *idx, samples.data["normalize"])


# ---------------------------------------------------------------- optimizers

class Optimizer:
    """Base class: `step(params)` updates `net.parameters()` in place; `lr` may be changed between steps."""

    name = ""

    def __init__(self, lr=1e-3, weight_decay=0.0, clip_norm=None):
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.clip_norm = None if clip_norm is None else float(clip_norm)
        self.iterations = 0
        self.slots = {}

    def _slot(self, name, key, like):
        k = (name, key)
        s = self.slots.get(k)
        if s is None or s.shape != like.shape or s.dtype != like.dtype:
            s = self.slots[k] = np.zeros_like(like)
        return s

    def clip_factor(self, params):
        """Factor that scales the gradients to a global norm of at most `clip_norm`."""
        if not self.clip_norm:
            return 1.0
        total = math.sqrt(sum(float(np.sum(np.square(g, dtype=np.float64))) for _, _, g in params))
        return self.clip_norm / total if math.isfinite(total) and total > self.clip_norm else 1.0

    def step(self, params):
        self.iterations += 1
        c = self.clip_factor(params)
        for key, p, g in params:
            self._update(key, p, g if c == 1.0 else g * c)

    def _update(self, key, p, g):
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}(lr={self.lr:g})"


class SGD(Optimizer):
    """Stochastic gradient descent with (Nesterov) momentum; weight decay is added to the gradient."""

    name = "sgd"

    def __init__(self, lr=0.01, momentum=0.9, nesterov=False, weight_decay=0.0, clip_norm=None):
        super().__init__(lr, weight_decay, clip_norm)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)

    def _update(self, key, p, g):
        if self.weight_decay:
            g = g + self.weight_decay * p
        if self.momentum:
            v = self._slot("v", key, p)
            v *= self.momentum
            v += g
            g = g + self.momentum * v if self.nesterov else v
        p -= self.lr * g


class Adam(Optimizer):
    """Adaptive moments (bias-corrected); weight decay is added to the gradient."""

    name = "adam"
    decoupled = False

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.0, clip_norm=None):
        super().__init__(lr, weight_decay, clip_norm)
        self.beta1, self.beta2, self.epsilon = float(beta1), float(beta2), float(epsilon)

    def _update(self, key, p, g):
        if self.weight_decay:
            if self.decoupled:
                p -= (self.lr * self.weight_decay) * p
            else:
                g = g + self.weight_decay * p
        m, v = self._slot("m", key, p), self._slot("v", key, p)
        m *= self.beta1
        m += (1 - self.beta1) * g
        v *= self.beta2
        v += (1 - self.beta2) * (g * g)
        t = self.iterations
        step = self.lr * math.sqrt(1 - self.beta2 ** t) / (1 - self.beta1 ** t)
        p -= step * m / (np.sqrt(v) + self.epsilon)


class AdamW(Adam):
    """Adaptive moments with decoupled weight decay (parameters shrink by lr * weight_decay per step)."""

    name = "adamw"
    decoupled = True


class RMSprop(Optimizer):
    """Gradient divided by a running root mean square of recent gradients; weight decay added to the gradient."""

    name = "rmsprop"

    def __init__(self, lr=1e-3, rho=0.9, epsilon=1e-8, weight_decay=0.0, clip_norm=None):
        super().__init__(lr, weight_decay, clip_norm)
        self.rho, self.epsilon = float(rho), float(epsilon)

    def _update(self, key, p, g):
        if self.weight_decay:
            g = g + self.weight_decay * p
        s = self._slot("s", key, p)
        s *= self.rho
        s += (1 - self.rho) * (g * g)
        p -= self.lr * g / (np.sqrt(s) + self.epsilon)


def make_optimizer(training):
    """Optimizer for a normalized `training` section (None for lbfgs, which runs full batch)."""
    t = training
    lr, wd, clip = t["learning_rate"], t["weight_decay"], t["clip_norm"]
    name = t["optimizer"]
    if name == "sgd":
        return SGD(lr, t["momentum"], t["nesterov"], wd, clip)
    if name == "adam":
        return Adam(lr, weight_decay=wd, clip_norm=clip)
    if name == "adamw":
        return AdamW(lr, weight_decay=wd, clip_norm=clip)
    if name == "rmsprop":
        return RMSprop(lr, weight_decay=wd, clip_norm=clip)
    return None


# ---------------------------------------------------------------- schedules

class Schedule:
    """Learning rate per epoch (1-based).

    constant: lr; step: lr * factor**((epoch - 1) // step); exponential: lr * factor**(epoch - 1);
    cosine: from lr down to min_lr over all epochs; plateau: multiply by factor after `patience` (at least
    1) epochs without improvement of the monitored loss (`end_epoch`). All rates stay at or above min_lr
    (cosine and plateau end there; step and exponential are floored there).
    """

    def __init__(self, spec, lr, epochs):
        self.type = spec.get("type", "constant")
        self.base = float(lr)
        self.epochs = int(epochs)
        self.step = int(spec.get("step", 50))
        self.factor = float(spec.get("factor", 0.5))
        self.patience = int(spec.get("patience", 5))
        self.min_lr = float(spec.get("min_lr", 0.0))
        self.lr = self.base
        self._best = math.inf
        self._wait = 0

    def at(self, epoch):
        """Learning rate for `epoch` (for plateau the current rate)."""
        e = int(epoch) - 1
        if self.type == "constant":
            lr = self.base
        elif self.type == "step":
            lr = max(self.base * self.factor ** (e // self.step), min(self.min_lr, self.base))
        elif self.type == "exponential":
            lr = max(self.base * self.factor ** e, min(self.min_lr, self.base))
        elif self.type == "cosine":
            frac = min(e / max(self.epochs - 1, 1), 1.0)
            low = min(self.min_lr, self.base)
            lr = low + 0.5 * (self.base - low) * (1 + math.cos(math.pi * frac))
        else:
            lr = self.lr
        self.lr = lr
        return lr

    def end_epoch(self, value):
        """Plateau bookkeeping with the epoch's monitored loss; returns the rate for the next epoch."""
        if self.type != "plateau" or value is None or not math.isfinite(value):
            return self.lr
        if value < self._best:
            self._best, self._wait = value, 0
        else:
            self._wait += 1
            if self._wait >= max(self.patience, 1):
                self.lr = max(self.lr * self.factor, min(self.min_lr, self.base))
                self._wait = 0
        return self.lr


# ---------------------------------------------------------------- history

class History:
    """Per-epoch record of a training run.

    Lists `epoch, loss, val_loss, metric, val_metric, lr, time` (seconds since the start; None where a value
    is unknown), `best_epoch` (by the early-stopping monitor), `status` (finished, stopped, early_stopped,
    failed), `message`, `elapsed`, `metric_name` (r2 or accuracy), `monitor`.
    """

    KEYS = ("epoch", "loss", "val_loss", "metric", "val_metric", "lr", "time")

    def __init__(self, monitor="val_loss", metric_name="r2"):
        for key in self.KEYS:
            setattr(self, key, [])
        self.monitor = monitor
        self.metric_name = metric_name
        self.best_epoch = None
        self.best_value = None
        self.status = "running"
        self.message = ""
        self.elapsed = 0.0

    def __len__(self):
        return len(self.epoch)

    def last(self, key):
        values = getattr(self, key)
        return values[-1] if values else None

    def at_best(self, key):
        if self.best_epoch is None:
            return self.last(key)
        return getattr(self, key)[self.epoch.index(self.best_epoch)]

    def summary(self):
        """Final values for the job summary."""
        return {"status": self.status, "message": self.message, "epochs": len(self), "best_epoch": self.best_epoch,
                "loss": self.last("loss"), "val_loss": self.last("val_loss"), "metric": self.last("metric"),
                "val_metric": self.last("val_metric"), "metric_name": self.metric_name,
                "elapsed": self.elapsed}

    def to_dict(self):
        from .studio_files import json_safe

        out = {key: list(getattr(self, key)) for key in self.KEYS}
        out.update(best_epoch=self.best_epoch, best_value=self.best_value, monitor=self.monitor,
                   metric_name=self.metric_name, status=self.status, message=self.message, elapsed=self.elapsed)
        return json_safe(out)

    def __repr__(self):
        return f"<History {len(self)} epochs, {self.status}, best epoch {self.best_epoch}>"


# ---------------------------------------------------------------- training loop

def forward_batches(net, x, batch_size=1024):
    """Head outputs z (before the output transform) in inference mode, batch by batch."""
    n = x.shape[0]
    bs = max(int(batch_size), 1)
    if n <= bs:
        return net.forward(x, False)
    return np.concatenate([net.forward(x[i:i + bs], False) for i in range(0, n, bs)], axis=0)


def r2_score(y_true, y_pred):
    """Mean of the per-target R² over the last axis (other axes pooled); None if no target varies."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(yt.shape)
    k = yt.shape[-1] if yt.ndim > 1 else 1
    yt, yp = yt.reshape(-1, k), yp.reshape(-1, k)
    sst = ((yt - yt.mean(axis=0)) ** 2).sum(axis=0)
    ssr = ((yt - yp) ** 2).sum(axis=0)
    ok = sst > 0
    if not ok.any():
        return None
    return float(np.mean(1.0 - ssr[ok] / sst[ok]))


def accuracy_score(y_true, proba, multi=False):
    """Accuracy of probabilities `proba` against class indices (or 0/1 rows when `multi`)."""
    if multi:
        return float(np.mean((np.asarray(proba) > 0.5) == (np.asarray(y_true) > 0.5)))
    return float(np.mean(np.argmax(proba, axis=-1) == np.asarray(y_true)))


def _cast(net, x):
    return x if net.tokens else np.asarray(x, dtype=net.dtype)


class _Diverged(Exception):
    pass


class _Trainer:
    def __init__(self, net, dataset, tr, job):
        self.net, self.ds, self.tr, self.job = net, dataset, tr, job
        self.x = _cast(net, dataset.x_train)
        self.y = dataset.y_train
        self.sw = dataset.sample_weight_train
        self.has_val = dataset.n("validation") > 0
        self.xv = _cast(net, dataset.x_val) if self.has_val else None
        n = self.x.shape[0]
        if n > EVAL_SAMPLES:
            pick = np.sort(np.random.default_rng(tr["seed"] + 1).choice(n, EVAL_SAMPLES, replace=False))
            self.x_eval, self.y_eval = self.x[pick], self.y[pick]
        else:
            self.x_eval, self.y_eval = self.x, self.y
        es = tr["early_stopping"]
        monitor = es["monitor"]
        self.notes = []
        if monitor.startswith("val_") and not self.has_val:
            self.notes.append(f"No validation split; monitoring {monitor[4:]} instead of {monitor}")
            monitor = monitor[4:]
        self.monitor = monitor
        self.maximize = "metric" in monitor
        self.history = History(monitor, dataset.metric_name)
        self.schedule = Schedule(tr["schedule"], tr["learning_rate"], tr["epochs"])
        self.best_state = None
        self.wait = 0
        self.start = time.monotonic()
        self.last_partial = self.start

    def evaluate(self, x, y):
        """(loss incl. L2, metric) in inference mode."""
        z = forward_batches(self.net, x)
        loss = self.net.loss(z, y)[0] + self.net.l2_penalty()
        out = self.net.head.predict_transform(z)
        if self.ds.classification:
            metric = accuracy_score(y, out, self.ds.multi_label)
        else:
            metric = r2_score(y, out)
        return float(loss), metric

    def partial(self, epoch, running_loss, lr, batch, batches):
        if self.job is None:
            return
        now = time.monotonic()
        if now - self.last_partial < PARTIAL_INTERVAL:
            return
        self.last_partial = now
        h = self.history
        self.job.report(epoch - 1, loss=running_loss, val_loss=h.last("val_loss"), metric=h.last("metric"),
                        val_metric=h.last("val_metric"), lr=lr, batch=batch, batches=batches)

    def end_epoch(self, epoch, loss, lr, batches):
        """Validate, record, track the best weights and report; True when early stopping ends the run."""
        if loss is None or not math.isfinite(loss):
            raise _Diverged(epoch)
        _, metric = self.evaluate(self.x_eval, self.y_eval)
        val_loss = val_metric = None
        if self.has_val:
            val_loss, val_metric = self.evaluate(self.xv, self.ds.y_val)
            if not math.isfinite(val_loss):
                raise _Diverged(epoch)
        h = self.history
        for key, value in zip(History.KEYS, (epoch, loss, val_loss, metric, val_metric, lr,
                                             time.monotonic() - self.start)):
            getattr(h, key).append(value)
        value = {"loss": loss, "val_loss": val_loss, "metric": metric, "val_metric": val_metric}[self.monitor]
        es = self.tr["early_stopping"]
        improved = value is not None and math.isfinite(value) and (
            h.best_value is None
            or (value > h.best_value + es["min_delta"] if self.maximize else value < h.best_value - es["min_delta"]))
        if improved:
            h.best_value, h.best_epoch, self.wait = value, epoch, 0
            self.best_state = self.net.state()
        else:
            self.wait += 1
        self.schedule.end_epoch(val_loss if self.has_val else loss)
        if self.job is not None:
            self.job.report(epoch, loss=loss, val_loss=val_loss, metric=metric, val_metric=val_metric, lr=lr,
                            batch=batches, batches=batches)
        return es["enabled"] and self.wait >= es["patience"] and not improved

    def run_minibatch(self):
        tr, net = self.tr, self.net
        opt = make_optimizer(tr)
        rng = np.random.default_rng(tr["seed"])
        n = self.x.shape[0]
        bs = n if tr["batch_size"] is None else min(tr["batch_size"], n)
        batches = -(-n // bs)
        for epoch in range(1, tr["epochs"] + 1):
            lr = self.schedule.at(epoch)
            opt.lr = lr
            order = rng.permutation(n)
            total, count = 0.0, 0
            for b in range(batches):
                idx = order[b * bs:(b + 1) * bs]
                sw = None if self.sw is None else self.sw[idx]
                loss, _ = net.loss_and_grad(self.x[idx], self.y[idx], sw, training=True)
                if not math.isfinite(loss):
                    raise _Diverged(epoch)
                opt.step(net.parameters())
                total += loss * idx.size
                count += idx.size
                if b + 1 < batches:
                    self.partial(epoch, total / count, lr, b + 1, batches)
            if self.end_epoch(epoch, total / count, lr, batches):
                return True
        return False

    def run_lbfgs(self):
        from scipy.optimize import minimize

        net, tr = self.net, self.tr
        state = {"epoch": 0, "early": False}

        def fun(w):
            net.set_flat(w)
            loss, _ = net.loss_and_grad(self.x, self.y, self.sw, training=True)
            if not math.isfinite(loss):
                return 1e30, np.zeros_like(w)
            return float(loss), np.nan_to_num(net.flat_grad())

        def callback(intermediate_result):
            state["epoch"] += 1
            net.set_flat(intermediate_result.x)
            if self.end_epoch(state["epoch"], float(intermediate_result.fun), None, 1):
                state["early"] = True
                raise StopIteration

        result = minimize(fun, net.get_flat(), jac=True, method="L-BFGS-B", callback=callback,
                          options={"maxiter": tr["epochs"], "maxfun": max(15000, 20 * tr["epochs"])})
        if not state["early"]:
            net.set_flat(result.x)
            if state["epoch"] < tr["epochs"]:
                self.notes.append(f"L-BFGS ended after {state['epoch']} iterations: {result.message}")
        return state["early"]


def train(net, dataset, training=None, *, job=None):
    """Train `net` on `dataset` and return its History; never raises JobStopped.

    Mini-batches are drawn in a seeded random order every epoch (also for chronological splits, whose
    windows are independent samples). After each epoch the training metric (on up to 4096 training
    samples), the validation loss and metric are computed. Early stopping ends the run after `patience`
    epochs without improvement of the monitor; with `restore_best` the best weights are loaded at the end.
    A NaN or infinite loss ends the run with status failed and restores the best weights. When the job is
    stopped, the best weights are restored if `restore_best`, else the current ones are kept.

    Progress (`job.report`): step = epoch with keys loss, val_loss, metric, val_metric, lr, batch, batches;
    reports inside an epoch use step = completed epochs, the running mean loss and the last epoch's values.

    Example: history = train(net, dataset, {"epochs": 50, "learning_rate": 0.01})
    """
    tr = normalize_training(training)
    if np.dtype(tr["dtype"]) != net.dtype:
        net.astype(tr["dtype"])
    _check_network(net, dataset)
    t = _Trainer(net, dataset, tr, job)
    h = t.history
    restore = tr["early_stopping"]["restore_best"]
    try:
        with np.errstate(over="ignore", invalid="ignore"):    # divergence is detected from the loss
            early = t.run_lbfgs() if tr["optimizer"] == "lbfgs" else t.run_minibatch()
        h.status = "early_stopped" if early else "finished"
        if early:
            t.notes.insert(0, f"Early stopping after epoch {len(h)} ({h.monitor} did not improve for "
                              f"{tr['early_stopping']['patience']} epochs)")
        if restore and tr["early_stopping"]["enabled"] and t.best_state is not None:
            net.load_state(t.best_state)
            t.notes.append(f"Restored the weights of epoch {h.best_epoch}")
    except jobs.JobStopped:
        h.status = "stopped"
        t.notes.insert(0, f"Stopped by the user after {len(h)} epochs")
        if restore and t.best_state is not None:
            net.load_state(t.best_state)
            t.notes.append(f"Restored the weights of epoch {h.best_epoch}")
    except _Diverged as exc:
        h.status = "failed"
        t.notes.insert(0, f"The loss became NaN or infinite in epoch {exc.args[0]}; lower the learning rate "
                          "or set a gradient clipping norm")
        if t.best_state is not None:
            net.load_state(t.best_state)
            t.notes.append(f"Restored the weights of epoch {h.best_epoch}")
    h.elapsed = time.monotonic() - t.start
    h.message = ". ".join(t.notes)
    return h


def _check_network(net, dataset):
    if dataset.input_shape is not None and tuple(net.input_shape) != tuple(dataset.input_shape):
        if any(a is not None and a != b for a, b in zip(net.input_shape, dataset.input_shape)) \
                or len(net.input_shape) != len(dataset.input_shape):
            raise TrainingError(f"the network expects samples of shape {tuple(net.input_shape)} but the data has "
                                f"{tuple(dataset.input_shape)}")
    if dataset.output_size is not None and net.output_size != dataset.output_size:
        raise TrainingError(f"the network has {net.output_size} outputs but the data needs {dataset.output_size}")
    if dataset.classification != (net.task == "classification"):
        raise TrainingError("the output layer does not match the task (classification needs a classification "
                            "output, regression a regression output)", "graph")
    out_steps = len(net.shapes[net.head_id]) == 2
    if dataset.per_step and not out_steps:
        raise TrainingError("the targets have one value per time step (many_to_many) but the network returns "
                            "one value per sample; let the recurrent layers return sequences", "graph")
    if not dataset.per_step and out_steps:
        raise TrainingError("the network returns one value per time step but the targets have one value per "
                            "sample; add a last-time-step or global pooling layer before the output", "graph")
    if dataset.classification and dataset.multi_label != (net.head.props.get("mode") == "multi"):
        raise TrainingError("multi-label targets need the multi mode of the classification output", "graph")


def build_network(spec, dataset, seed=None, dtype=None):
    """Network from the spec graph sized by the dataset (seed and dtype default to the training section)."""
    from .nn_graph import Network

    tr = normalize_training(spec.get("training"))
    return Network(spec.get("graph"), dataset.input_shape, dataset.output_size,
                   seed=tr["seed"] if seed is None else seed, dtype=dtype or tr["dtype"])


def _normalized_spec(spec, seed=None):
    if not isinstance(spec, dict):
        raise TrainingError("the network spec must be an object")
    task = _choice(spec.get("task") or "regression", "task", TASKS)
    full = dict(spec)
    full["task"] = task
    full["data"] = normalize_data_spec(spec.get("data"), task)
    full["training"] = normalize_training(spec.get("training"))
    if seed is not None:
        full["training"]["seed"] = _int(seed, "seed", 0)
    return full


def fit(spec, arrays, *, verbose=False, seed=None):
    """Prepare the data, build the network and train it as a job; returns (net, dataset, history).

    The returned network also carries `spec`, `dataset` and `history` attributes for later reports.
    Stopping the job is not an error: the history then has status stopped.

    Example: net, data, history = fit(spec, {"X": X, "labels": labels})
    """
    full = _normalized_spec(spec, seed)
    name = str(full.get("name") or "network")
    dataset = prepare(full, arrays)
    tr = full["training"]
    net = build_network(full, dataset)
    with jobs.begin("training", f"Training {name}", total=tr["epochs"], tag=name, verbose=verbose) as job:
        history = train(net, dataset, tr, job=job)
        job.finish(_JOB_STATUS[history.status], history.summary())
    net.spec, net.dataset, net.history = full, dataset, history
    return net, dataset, history


# ---------------------------------------------------------------- cross-validation

class _OffsetJob:
    """Forwards reports of one fold to the cross-validation job with shifted steps."""

    def __init__(self, job, offset):
        self.job, self.offset = job, offset

    def report(self, step, **metrics):
        self.job.report(self.offset + step, **metrics)


def _folds(samples, pool, k, method, seed):
    rng = np.random.default_rng(seed)
    if method == "chronological" or samples.layout == "windows":
        return [part for part in np.array_split(pool, k)]
    if method == "stratified" and samples.classification and not samples.multi and not samples.per_step:
        folds = [[] for _ in range(k)]
        offset = 0
        y = samples.y[pool]
        for c in np.unique(y):
            idx = pool[y == c]
            idx = idx[rng.permutation(idx.size)]
            for j, i in enumerate(idx):
                folds[(offset + j) % k].append(i)
            offset += idx.size
        return [np.sort(np.array(f, dtype=np.int64)) for f in folds]
    perm = pool[rng.permutation(pool.size)]
    return [np.sort(part) for part in np.array_split(perm, k)]


def cross_validate(spec, arrays, k=5, *, verbose=False):
    """k-fold cross-validation over the training and validation samples (the test split stays out).

    Folds are contiguous blocks for windows or chronological splits, class-balanced for stratified splits
    and random otherwise. Each fold trains a fresh network (same seed) with the fold as validation split;
    metrics are computed in original units. Returns {"k", "metric", "folds": [{fold, n_train, n_val,
    status, epochs, best_epoch, ...metrics}], "mean": {...}, "std": {...}, "status"}.

    Example: cross_validate(spec, {"x": x, "y": y}, k=3)
    """
    from . import nn_metrics

    k = _int(k, "k", 2)
    full = _normalized_spec(spec)
    name = str(full.get("name") or "network")
    samples = _collect(full, arrays)
    split = full["data"]["split"]
    train_idx, val_idx, _ = _split(samples, split)
    pool = np.sort(np.concatenate([train_idx, val_idx]))
    if pool.size < k:
        raise TrainingError(f"{pool.size} samples are not enough for {k} folds", "k")
    folds = _folds(samples, pool, k, split["method"], split["seed"])
    tr = full["training"]
    records, status = [], "finished"
    with jobs.begin("training", f"Cross-validation {name}", total=k * tr["epochs"], tag=name,
                    verbose=verbose) as job:
        for f, fold in enumerate(folds):
            rest = np.setdiff1d(pool, fold)
            ds = _build(samples, rest, fold, np.zeros(0, dtype=np.int64), full["data"]["normalize"])
            net = build_network(full, ds)
            hist = train(net, ds, tr, job=_OffsetJob(job, f * tr["epochs"]))
            rec = {"fold": f + 1, "n_train": int(rest.size), "n_val": int(fold.size), "status": hist.status,
                   "epochs": len(hist), "best_epoch": hist.best_epoch}
            rec.update(nn_metrics.split_metrics(net, ds, "validation"))
            records.append(rec)
            if hist.status in ("stopped", "failed"):
                status = hist.status
                break
        keys = [key for key, v in records[0].items()
                if key not in ("fold", "n", "n_train", "n_val", "status", "epochs", "best_epoch")
                and isinstance(v, (int, float)) and not isinstance(v, bool)] if records else []
        mean, std = {}, {}
        for key in keys:
            vals = np.array([r[key] for r in records if isinstance(r.get(key), (int, float))], dtype=float)
            vals = vals[np.isfinite(vals)]
            mean[key] = float(vals.mean()) if vals.size else None
            std[key] = float(vals.std(ddof=1)) if vals.size > 1 else (0.0 if vals.size else None)
        result = {"k": k, "metric": "accuracy" if samples.classification else "r2", "folds": records,
                  "mean": mean, "std": std, "status": status}
        job.finish(_JOB_STATUS[status], {"status": status, "mean": mean})
    return result


# ---------------------------------------------------------------- prediction

def _as_dataset(dataset_state):
    if isinstance(dataset_state, Dataset):
        return dataset_state
    if isinstance(dataset_state, dict):
        return Dataset.from_state(dataset_state)
    raise TypeError("dataset_state must be a Dataset or the dict from Dataset.state()")


def predict(net, dataset_state, x, *, proba=False, batch_size=1024):
    """Network outputs in original units: regression values (inverse-scaled; (N,) for one target) or class
    labels (multi-label: 0/1 rows); class probabilities with `proba=True`.

    `x` holds raw (unscaled) samples shaped like the training samples. For the windows layout a raw series
    (T,) or (T, F) is also accepted and cut into windows with stride 1 (one prediction per window end).

    Example: predict(net, net.dataset, X_new)
    """
    d = _as_dataset(dataset_state)
    a = np.asarray(x)
    if a.dtype.kind not in "biuf":
        raise TypeError("Inputs must be numeric")
    shape = tuple(d.input_shape)
    if d.layout == "table" and a.ndim == 1 and len(shape) == 1:
        a = a[None, :] if shape[0] == a.shape[0] and shape[0] > 1 else a[:, None]
    elif d.layout == "windows" and a.ndim <= len(shape):
        series = a[:, None] if a.ndim == 1 and not d.tokens else a
        length = d.window["length"]
        if series.shape[0] < length:
            raise ValueError(f"The series needs at least {length} steps")
        a = series[np.arange(series.shape[0] - length + 1)[:, None] + np.arange(length)]
    elif d.layout == "sequences" and a.ndim == 2 and not d.tokens and len(shape) == 2 and shape[1] == 1:
        a = a[:, :, None]
    xs = d.transform_inputs(a.astype(np.float64) if not d.tokens else a)
    out = net.predict(_cast(net, xs), batch_size)
    if d.classification:
        if proba:
            return out
        if d.multi_label:
            return (out > 0.5).astype(np.int64)
        labels = np.asarray(d.classes) if d.classes is not None else np.arange(out.shape[-1])
        return labels[np.argmax(out, axis=-1)]
    y = d.inverse_targets(out)
    return y[..., 0] if y.shape[-1] == 1 else y
