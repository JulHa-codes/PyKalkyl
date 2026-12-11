"""Console API of Network Lab (catalog group "Network Lab", see STUDIO.md).

`network_train` prepares the data of a network specification, builds the
network and trains it; `network_predict`, `network_evaluate` and
`network_summary` use the trained network; `network_save` and `network_load`
store it in an .npz file (arrays and JSON text only, no pickled objects).
`network_create` builds an untrained network and `NetworkBuilder` writes the
layer graph of a specification in code, layer by layer. The scripts that
Network Lab generates use the same functions, so they run in PyKalkyl and in
plain Python alike.
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

MODEL_FORMAT = "pykalkyl-network-model"
MODEL_VERSION = 1
_INPUT_TYPES = ("FeatureInput", "SequenceInput", "TokenInput")
_HEAD_TYPES = ("RegressionHead", "ClassificationHead")


class _Text(str):
    """Text that the console shows as it is (not as a quoted string)."""

    def __repr__(self):
        return str(self)


# Layer graphs in code

class NetworkBuilder:
    """Write the layer graph of a network in code, one layer per line.

    `input(type)` adds the input layer, `add(type, *inputs, **props)` a layer
    fed by the given layers (merge layers take several inputs, ordered as
    given), `head(type, *inputs, **props)` the output layer and
    `connect(source, target, port)` an extra connection. Every call returns
    the id of the new layer, which later calls take as input. `id`, `name`
    and `at` (the canvas position in Network Lab) are optional. The finished
    graph is `builder.graph`, ready for the "graph" entry of a network
    specification.

    Example: g = NetworkBuilder(); h = g.add("Dense", g.input("FeatureInput"), units=8, activation="relu"); g.head("RegressionHead", h); graph = g.graph
    """

    def __init__(self):
        self.graph = {"nodes": [], "edges": []}
        self._counts = {}

    def _new_id(self):
        taken = {node["id"] for node in self.graph["nodes"]}
        number = len(self.graph["nodes"]) + 1
        while f"n{number}" in taken:
            number += 1
        return f"n{number}"

    def _new_name(self, layer_type):
        base = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", layer_type).lower()
        self._counts[base] = self._counts.get(base, 0) + 1
        return f"{base}_{self._counts[base]}"

    def _node(self, layer_type, inputs, name, id, at, props, extra):
        if not isinstance(layer_type, str) or not layer_type:
            raise TypeError("The layer type must be a name such as 'Dense'")
        ids = {node["id"] for node in self.graph["nodes"]}
        node_id = self._new_id() if id is None else str(id)
        if node_id in ids:
            raise ValueError(f"The graph already has a layer with id {node_id!r}")
        for source in inputs:
            if source not in ids:
                raise ValueError(f"Unknown input layer {source!r}; pass the id returned by an earlier call")
        values = dict(props or {})
        values.update(extra)
        x, y = (0, 0) if at is None else at
        self.graph["nodes"].append({"id": node_id, "type": layer_type,
                                    "name": self._new_name(layer_type) if name is None else str(name),
                                    "props": values, "x": x, "y": y})
        for port, source in enumerate(inputs):
            self.graph["edges"].append({"from": source, "to": node_id, "port": port})
        return node_id

    def input(self, layer_type="FeatureInput", *, name=None, id=None, at=None, props=None, **extra):
        """Add the input layer (FeatureInput, SequenceInput or TokenInput); returns its id."""
        if layer_type not in _INPUT_TYPES:
            raise ValueError(f"{layer_type!r} is not an input layer; use {', '.join(_INPUT_TYPES)}")
        return self._node(layer_type, (), name, id, at, props, extra)

    def add(self, layer_type, *inputs, name=None, id=None, at=None, props=None, **extra):
        """Add a layer fed by `inputs` (ids, in port order) with the given properties; returns its id."""
        return self._node(layer_type, inputs, name, id, at, props, extra)

    def head(self, layer_type, *inputs, name=None, id=None, at=None, props=None, **extra):
        """Add the output layer (RegressionHead or ClassificationHead); returns its id."""
        if layer_type not in _HEAD_TYPES:
            raise ValueError(f"{layer_type!r} is not an output layer; use {', '.join(_HEAD_TYPES)}")
        return self._node(layer_type, inputs, name, id, at, props, extra)

    def connect(self, source, target, port=0):
        """Add a connection from layer `source` to input `port` of layer `target`."""
        ids = {node["id"] for node in self.graph["nodes"]}
        for node_id in (source, target):
            if node_id not in ids:
                raise ValueError(f"Unknown layer {node_id!r}")
        self.graph["edges"].append({"from": source, "to": target, "port": int(port)})

    def __repr__(self):
        return f"<NetworkBuilder {len(self.graph['nodes'])} layers, {len(self.graph['edges'])} connections>"


# Specifications and data

def _definition(path):
    """Globals of a definition script <name>_net.py written by Network Lab."""
    import runpy

    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"No network definition script at {path}")
    definition = runpy.run_path(str(path.resolve()))
    if not callable(definition.get("network_spec")) and not isinstance(definition.get("SPEC"), dict):
        raise ValueError(f"{path.name} is not a Network Lab definition script (it defines no SPEC)")
    return definition


def _definition_spec(definition):
    if callable(definition.get("network_spec")):
        return definition["network_spec"]()
    return definition["SPEC"]


def _data_names(spec):
    data = spec.get("data") or {}
    names = []
    for key in ("inputs", "targets"):
        value = data.get(key) or []
        names += [value] if isinstance(value, str) else list(value)
    return list(dict.fromkeys(names))


def _default_data(spec, caller):
    """Data of a specification when none is given: the data file or the calling workspace."""
    from .studio_files import load_arrays

    names = _data_names(spec)
    caller = caller if caller is not None else {}
    source = (spec.get("data") or {}).get("source", "file")
    name = spec.get("name") or "network"
    if source == "file":
        path = Path.cwd() / f"{name}_data.npz"
        if path.is_file():
            stored = load_arrays(path)
            missing = [item for item in names if item not in stored]
            if missing:
                raise ValueError(f"{path.name} lacks {', '.join(missing)}")
            return {item: stored[item] for item in names}
    missing = [item for item in names if item not in caller]
    if missing:
        where = (f"neither in {name}_data.npz in the working directory nor in the workspace"
                 if source == "file" else "not in the workspace")
        raise ValueError(f"The data variables {', '.join(missing)} are {where}; pass the data as a dict")
    return {item: caller[item] for item in names}


def _arrays(spec, data, caller):
    from .studio_files import load_arrays

    if isinstance(data, (str, os.PathLike)):
        return load_arrays(Path(data).expanduser())
    if data is None:
        return _default_data(spec, caller)
    if not isinstance(data, dict):
        raise TypeError("data must be a dict of arrays, the path of an .npz file or None")
    return data


def _has_samples(dataset):
    return dataset is not None and getattr(dataset, "x_train", None) is not None


# Console functions

def network_create(spec_or_graph, input_shape=None, output_size=None, *, seed=0):
    """Build an untrained network from a layer graph or a network specification.

    `spec_or_graph` is a specification dict (its "graph" and training dtype
    are used), a graph dict {"nodes", "edges"} or a NetworkBuilder.
    `input_shape` is the shape of one sample without the sample axis, for
    example (4,) for four features or (20, 3) for windows of 20 steps with
    3 features; `output_size` is the number of targets or classes. `seed`
    fixes the initial weights. Raises an error listing every problem when
    the graph is not valid. The network predicts in scaled units; use
    network_train to prepare data and train it.

    Example: g = NetworkBuilder(); g.head("RegressionHead", g.add("Dense", g.input("FeatureInput"), units=4)); net = network_create(g, (3,), 1)
    """
    from .nn_graph import Network

    dtype = "float32"
    spec = None
    if isinstance(spec_or_graph, NetworkBuilder):
        graph = spec_or_graph.graph
    elif isinstance(spec_or_graph, dict) and "graph" in spec_or_graph:
        spec = spec_or_graph
        graph = spec["graph"]
        dtype = (spec.get("training") or {}).get("dtype", dtype)
    elif isinstance(spec_or_graph, dict):
        graph = spec_or_graph
    else:
        raise TypeError("spec_or_graph must be a network specification, a graph dict or a NetworkBuilder")
    if input_shape is None or output_size is None:
        raise ValueError("network_create needs input_shape and output_size; network_train takes them from the data")
    if isinstance(input_shape, (int, np.integer)):
        input_shape = (int(input_shape),)
    net = Network(graph, tuple(input_shape), output_size, seed=seed, dtype=dtype)
    net.spec, net.dataset, net.history = spec, None, None
    return net


def network_train(spec, data=None, *, verbose=False):
    """Prepare the data, build the network of a Network Lab specification and train it.

    `spec` is the specification (a dict with name, task, data, graph and
    training) or the path of a definition script <name>_net.py written by
    Network Lab. `data` maps the input and target variable names to arrays
    or is the path of an .npz file. Without `data` the values come from the
    definition script, from <name>_data.npz in the working directory (data
    source "file") or from the calling workspace. Training reports its
    progress as a job (the desktop shows it live; `verbose` prints it).
    Returns the trained network; net.history holds the epochs, net.dataset
    the prepared splits and scalers and net.spec the full specification.
    A stopped run keeps the best weights found so far.

    Example: x = linspace(-1, 1, 40); net = network_train({"name": "line", "data": {"inputs": ["x"], "targets": ["y"]}, "graph": {"nodes": [{"id": "n1", "type": "FeatureInput"}, {"id": "n2", "type": "RegressionHead"}], "edges": [{"from": "n1", "to": "n2"}]}, "training": {"epochs": 5, "learning_rate": 0.05}}, {"x": x, "y": 2*x + 1})
    """
    from . import nn_train

    caller = sys._getframe(1).f_globals
    if isinstance(spec, (str, os.PathLike)):
        definition = _definition(spec)
        spec = _definition_spec(definition)
        if data is None:
            load = definition["load_data"]
            source = (spec.get("data") or {}).get("source", "file")
            data = load(caller) if source == "workspace" else load()
    elif not isinstance(spec, dict):
        raise TypeError("spec must be a network specification dict or the path of a definition script")
    arrays = _arrays(spec, data, caller)
    net, _, _ = nn_train.fit(spec, arrays, verbose=verbose)
    return net


def network_predict(net, x, *, proba=False):
    """Predictions of a trained network for new samples, in original units.

    `x` holds raw (unscaled) samples shaped like the training samples, for
    example (N, F) for a table; for the windows layout a raw series is cut
    into windows (one prediction per window end). Regression returns values
    in the units of the targets ((N,) for one target); classification
    returns class labels, or the class probabilities with `proba=True`.

    Example: x = linspace(-1, 1, 40); net = network_train({"name": "line", "data": {"inputs": ["x"], "targets": ["y"]}, "graph": {"nodes": [{"id": "n1", "type": "FeatureInput"}, {"id": "n2", "type": "RegressionHead"}], "edges": [{"from": "n1", "to": "n2"}]}, "training": {"epochs": 5, "learning_rate": 0.05}}, {"x": x, "y": 2*x + 1}); y = network_predict(net, [0.0, 0.5])
    """
    from . import nn_train

    _check_net(net)
    dataset = getattr(net, "dataset", None)
    if dataset is not None:
        return nn_train.predict(net, dataset, x, proba=proba)
    out = net.predict(np.asarray(x, dtype=np.float64))
    if net.task == "classification" and not proba:
        return np.argmax(out, axis=-1)
    return out[..., 0] if out.shape[-1] == 1 else out


def _check_net(net):
    from .nn_graph import Network

    if not isinstance(net, Network):
        raise TypeError("net must be a network from network_train, network_load or network_create")


def _rescaled(dataset, saved):
    """Use the scalers of the trained network for a freshly prepared dataset."""
    if saved is None:
        return dataset
    if dataset.output_size != saved.output_size or dataset.classes != saved.classes:
        raise ValueError("The data do not match the trained network (other targets or classes)")
    for key in ("train", "val", "test"):
        x = getattr(dataset, f"x_{key}")
        if x is not None and not dataset.tokens:
            setattr(dataset, f"x_{key}", saved.x_scaler.transform(dataset.x_scaler.inverse(x)))
        y_raw = getattr(dataset, f"y_{key}_raw")
        if y_raw is not None and not dataset.classification:
            setattr(dataset, f"y_{key}", saved.y_scaler.transform(y_raw))
    dataset.x_scaler, dataset.y_scaler = saved.x_scaler, saved.y_scaler
    return dataset


def evaluation_dataset(net, data=None, caller=None):
    """Dataset to evaluate `net` on: its own splits, or `data` prepared like the training data."""
    from . import nn_train

    dataset = getattr(net, "dataset", None)
    if data is None and _has_samples(dataset):
        return dataset
    spec = getattr(net, "spec", None)
    if not isinstance(spec, dict):
        raise ValueError("The network has no specification; train it with network_train or load it with "
                         "network_load")
    arrays = _arrays(spec, data, caller)
    return _rescaled(nn_train.prepare(spec, arrays), dataset)


def network_evaluate(net, data=None, *, figures=(), show=True):
    """Validation report of a trained network: metrics per split, per target or class, confusion matrix.

    The report holds loss and R², RMSE, MAE and MAPE (regression) or
    accuracy, precision, recall, F1 and AUC (classification) for the
    training, validation and test splits, per-target or per-class tables,
    the confusion matrix, ROC and precision-recall curves, the learning
    history and the permutation importance of the inputs. A network fresh
    from network_train is evaluated on its own splits; for a loaded network
    give `data` (dict or .npz path; default: <name>_data.npz in the working
    directory or the calling workspace). `figures` names figures to draw
    ("learning", "parity", "residuals", "histogram", "confusion", "roc",
    "pr", "sequence", "importance", or "all"); their numbers are in
    report["figures"]. `show` prints the report. Returns the report dict.

    Example: x = linspace(-1, 1, 40); net = network_train({"name": "line", "data": {"inputs": ["x"], "targets": ["y"]}, "graph": {"nodes": [{"id": "n1", "type": "FeatureInput"}, {"id": "n2", "type": "RegressionHead"}], "edges": [{"from": "n1", "to": "n2"}]}, "training": {"epochs": 5, "learning_rate": 0.05}}, {"x": x, "y": 2*x + 1}); rep = network_evaluate(net, show=False)
    """
    from . import nn_metrics

    _check_net(net)
    caller = sys._getframe(1).f_globals
    dataset = evaluation_dataset(net, data, caller)
    if isinstance(figures, str):
        figures = nn_metrics.FIGURES if figures == "all" else (figures,)
    report = nn_metrics.report(net, dataset, getattr(net, "history", None), figures=list(figures or ()))
    if show:
        print(format_report(report, _net_name(net)), end="")
    return report


def _net_name(net):
    spec = getattr(net, "spec", None)
    return str(spec.get("name") or "") if isinstance(spec, dict) else ""


def network_summary(net):
    """Layer table of a network with output shapes and parameter counts, plus the training result.

    Returns the text (the console shows it as it is); print() it in scripts.

    Example: g = NetworkBuilder(); g.head("RegressionHead", g.add("Dense", g.input("FeatureInput"), units=4)); network_summary(network_create(g, (3,), 1))
    """
    _check_net(net)
    name = _net_name(net)
    title = f"Network {name}" if name else "Network"
    lines = [f"{title} ({net.task}, input {tuple(net.input_shape)}, {net.output_size} output"
             f"{'s' if net.output_size != 1 else ''})", "", net.summary_text()]
    dataset = getattr(net, "dataset", None)
    if _has_samples(dataset):
        sizes = ", ".join(f"{split} {dataset.n(split)}" for split in ("train", "validation", "test"))
        lines += ["", f"Samples: {sizes}"]
    history = getattr(net, "history", None)
    if history is not None and len(history):
        metric = "accuracy" if history.metric_name == "accuracy" else "R2"
        lines += ["", f"Training: {history.status} after {len(history)} epochs ({_number(history.elapsed, 3)} s), "
                      f"best epoch {history.best_epoch}",
                  f"  loss {_number(history.at_best('loss'))}, validation loss {_number(history.at_best('val_loss'))}, "
                  f"{metric} {_number(history.at_best('metric'), 4)}, "
                  f"validation {metric} {_number(history.at_best('val_metric'), 4)}"]
        if history.message:
            lines.append(f"  {history.message}")
    return _Text("\n".join(lines))


# Saving and loading

def network_save(net, file):
    """Save a trained network to an .npz file: weights, specification, data scalers and history.

    The file holds plain arrays and JSON text only (no pickled objects), so
    it can be read anywhere; network_load restores the network ready for
    network_predict and network_evaluate. Returns the file path.

    Example: x = linspace(-1, 1, 40); net = network_train({"name": "line", "data": {"inputs": ["x"], "targets": ["y"]}, "graph": {"nodes": [{"id": "n1", "type": "FeatureInput"}, {"id": "n2", "type": "RegressionHead"}], "edges": [{"from": "n1", "to": "n2"}]}, "training": {"epochs": 5, "learning_rate": 0.05}}, {"x": x, "y": 2*x + 1}); network_save(net, "line_model.npz")
    """
    from .studio_files import json_safe, save_arrays

    _check_net(net)
    path = Path(file).expanduser()
    if not path.suffix:
        path = path.with_suffix(".npz")
    spec = getattr(net, "spec", None)
    if not isinstance(spec, dict):
        spec = {"name": "network", "task": net.task, "graph": net.graph}
    arrays = {"__format__": np.array(MODEL_FORMAT), "__version__": np.array(MODEL_VERSION),
              "__spec__": np.array(json.dumps(json_safe(spec), ensure_ascii=False)),
              "__network__": np.array(json.dumps({"input_shape": list(net.input_shape),
                                                  "output_size": net.output_size, "seed": json_safe(net.seed),
                                                  "dtype": str(net.dtype)}))}
    for key, value in net.state().items():
        arrays[f"weights/{key}"] = value
    dataset = getattr(net, "dataset", None)
    if dataset is not None:
        for key, value in dataset.state().items():
            arrays[f"dataset/{key}"] = value
    history = getattr(net, "history", None)
    if history is not None:
        for key in history.KEYS:
            arrays[f"history/{key}"] = np.array([np.nan if value is None else float(value)
                                                 for value in getattr(history, key)], dtype=np.float64)
        meta = {key: getattr(history, key) for key in ("best_epoch", "best_value", "monitor", "metric_name",
                                                       "status", "message", "elapsed")}
        arrays["__history__"] = np.array(json.dumps(json_safe(meta), ensure_ascii=False))
    return save_arrays(path, arrays)


def _history(arrays):
    from .nn_train import History

    meta = json.loads(str(arrays["__history__"]))
    history = History(meta.get("monitor") or "val_loss", meta.get("metric_name") or "r2")
    for key in History.KEYS:
        values = arrays.get(f"history/{key}", np.zeros(0))
        items = [None if not np.isfinite(value) else float(value) for value in values]
        if key == "epoch":
            items = [None if value is None else int(value) for value in items]
        setattr(history, key, items)
    for key in ("best_epoch", "best_value", "status", "message", "elapsed"):
        if key in meta:
            setattr(history, key, meta[key])
    return history


def network_load(file):
    """Load a network saved by network_save (or by a Network Lab train script).

    The network is ready for network_predict (original units and class
    labels) and network_summary; network_evaluate needs the data again.
    net.spec, net.history and net.dataset (scalers and class labels) are
    restored as well.

    Example: x = linspace(-1, 1, 40); net = network_train({"name": "line", "data": {"inputs": ["x"], "targets": ["y"]}, "graph": {"nodes": [{"id": "n1", "type": "FeatureInput"}, {"id": "n2", "type": "RegressionHead"}], "edges": [{"from": "n1", "to": "n2"}]}, "training": {"epochs": 5, "learning_rate": 0.05}}, {"x": x, "y": 2*x + 1}); network_save(net, "line_model.npz"); net2 = network_load("line_model.npz")
    """
    from .nn_graph import Network
    from .nn_train import Dataset
    from .studio_files import load_arrays

    path = Path(file).expanduser()
    if not path.is_file() and not path.suffix and path.with_suffix(".npz").is_file():
        path = path.with_suffix(".npz")
    arrays = load_arrays(path)
    if str(arrays.get("__format__", "")) != MODEL_FORMAT:
        raise ValueError(f"{path.name} is not a saved PyKalkyl network")
    spec = json.loads(str(arrays["__spec__"]))
    info = json.loads(str(arrays["__network__"]))
    net = Network(spec["graph"], tuple(info["input_shape"]), info["output_size"], seed=info.get("seed") or 0,
                  dtype=info.get("dtype", "float32"))
    net.load_state({key[len("weights/"):]: value for key, value in arrays.items() if key.startswith("weights/")})
    dataset_state = {key[len("dataset/"):]: value for key, value in arrays.items() if key.startswith("dataset/")}
    net.spec = spec
    net.dataset = Dataset.from_state(dataset_state) if dataset_state else None
    net.history = _history(arrays) if "__history__" in arrays else None
    return net


# Report text

def _number(value, digits=6):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _table(header, rows, indent="  "):
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows)]
    lines = []
    for row in (header, *rows):
        cells = [str(cell).ljust(width) if index == 0 else str(cell).rjust(width)
                 for index, (cell, width) in enumerate(zip(row, widths))]
        lines.append(indent + "  ".join(cells).rstrip())
    return lines


_SPLIT_LABELS = (("train", "training"), ("validation", "validation"), ("test", "test"))


def format_report(report, name=""):
    """Readable text of a network report (the dict of `network_evaluate`)."""
    task = report.get("task") or ""
    title = f"Network report{' ' + name if name else ''} ({task})"
    lines = [title, "=" * len(title)]
    status = report.get("status")
    if status is not None:
        lines.append(f"  training     {status}, {report.get('epochs')} epochs, best epoch {report.get('best_epoch')}, "
                     f"{_number(report.get('elapsed'), 3)} s")
    lines += [f"  parameters   {report.get('total_params')}", ""]
    metrics = report.get("metrics") or {}
    classification = report.get("classes") is not None or task == "classification"
    if classification:
        header = ("split", "n", "loss", "accuracy", "precision", "recall", "F1", "F1 weighted", "AUC")
        keys = ("loss", "accuracy", "precision", "recall", "f1", "f1_weighted", "auc")
    else:
        header = ("split", "n", "loss", "R2", "RMSE", "MAE", "MAPE %")
        keys = ("loss", "r2", "rmse", "mae", "mape")
    rows = [(label, values.get("n"), *(_number(values.get(key), 5) for key in keys))
            for split, label in _SPLIT_LABELS if (values := metrics.get(split))]
    if rows:
        lines += ["Metrics"] + _table(header, rows) + [""]
    per_target = report.get("per_target") or []
    if len(per_target) > 1:
        rows = [(item["name"], *(_number(item.get(key), 5) for key in ("r2", "rmse", "mae", "mape")))
                for item in per_target]
        lines += ["Per target"] + _table(("target", "R2", "RMSE", "MAE", "MAPE %"), rows) + [""]
    per_class = report.get("per_class") or []
    if per_class:
        rows = [(str(item["label"]), *(_number(item.get(key), 4) for key in ("precision", "recall", "f1")),
                 item.get("support"), _number(item.get("auc"), 4)) for item in per_class]
        lines += ["Per class"] + _table(("class", "precision", "recall", "F1", "support", "AUC"), rows) + [""]
    confusion = report.get("confusion")
    if confusion and confusion.get("matrix"):
        labels = [str(label) for label in confusion["labels"]]
        rows = [(label, *row) for label, row in zip(labels, confusion["matrix"])]
        lines += ["Confusion matrix (rows: true class, columns: predicted class)"]
        lines += _table(("", *labels), rows) + [""]
    importance = report.get("importance") or []
    if importance:
        rows = [(item["feature"], _number(item["mean"], 4), _number(item["std"], 3)) for item in importance[:10]]
        lines += ["Input importance (drop of the metric when the input is shuffled)"]
        lines += _table(("input", "mean", "std"), rows) + [""]
    if report.get("figures"):
        lines += [f"Figures: {', '.join(str(number) for number in report['figures'])}", ""]
    return "\n".join(lines).rstrip() + "\n"
