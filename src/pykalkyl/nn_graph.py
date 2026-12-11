"""Network graphs for Network Lab (STUDIO.md, WP3): validation, shape inference and the trainable network.

A graph is the spec's `{"nodes": [...], "edges": [...]}`: nodes carry `id`, `type`, `name`, `props` (and
canvas positions `x`/`y`, ignored here); edges carry `from`, `to` and the input `port` of the target (merge
inputs are ordered by port). Version 1 allows exactly one input node and exactly one head.

`validate` and `infer_shapes` never raise for user errors; they report `Diagnostic`s. `Network` raises
`GraphError` (with the diagnostics) when the graph is not valid.
"""

import heapq
from dataclasses import dataclass

import numpy as np

from . import nn_layers
from .nn_layers import LayerError

INPUT_TYPES = ("FeatureInput", "SequenceInput", "TokenInput")
HEAD_TYPES = ("RegressionHead", "ClassificationHead")


@dataclass(frozen=True)
class Diagnostic:
    """A problem in the graph; `node` is the node id or None for the graph as a whole."""

    node: object
    message: str

    def to_dict(self):
        return {"node": self.node, "message": self.message}


class GraphError(ValueError):
    """The graph cannot be turned into a network; `diagnostics` lists the problems."""

    def __init__(self, message, diagnostics=()):
        super().__init__(message)
        self.diagnostics = list(diagnostics)


def _shape_arg(shape):
    if shape is None:
        return None
    if isinstance(shape, (int, np.integer)):
        shape = (shape,)
    out = []
    for d in shape:
        if d is None:
            out.append(None)
        elif isinstance(d, (bool, np.bool_)) or int(d) != d or int(d) < 1:
            raise ValueError("dimensions must be positive integers or None")
        else:
            out.append(int(d))
    if not out:
        raise ValueError("shape must have at least one dimension")
    return tuple(out)


class _Analysis:
    def __init__(self):
        self.ids = []
        self.nodes = {}
        self.layers = {}
        self.types = {}
        self.preds = {}
        self.succs = {}
        self.topo = []
        self.diagnostics = []
        self.errors = {}
        self.shapes = {}
        self.input_id = None
        self.head_id = None

    def diag(self, node, message):
        self.diagnostics.append(Diagnostic(node, message))
        if node is not None:
            self.errors.setdefault(node, message)


def _analyze(graph, input_shape=None, output_size=None, seed=0, build=True):
    an = _Analysis()
    if not isinstance(graph, dict):
        an.diag(None, "The graph must be an object with 'nodes' and 'edges'")
        return an
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    if not isinstance(nodes, list) or not isinstance(edges, list):
        an.diag(None, "The graph needs lists of nodes and edges")
        return an

    # nodes and layers
    for i, raw in enumerate(nodes):
        if not isinstance(raw, dict) or raw.get("id") in (None, ""):
            an.diag(None, f"Node {i + 1} has no id")
            continue
        nid = str(raw["id"])
        if nid in an.nodes:
            an.diag(nid, f"Duplicate node id '{nid}'")
            continue
        an.ids.append(nid)
        an.nodes[nid] = raw
        an.types[nid] = raw.get("type")
        try:
            layer = nn_layers.create_layer(raw.get("type"), raw.get("name") or nid, raw.get("props") or {})
            layer.dtype = np.dtype(np.float64)
        except LayerError as exc:
            an.diag(nid, exc.message)
            layer = None
        an.layers[nid] = layer
    index = {n: i for i, n in enumerate(an.ids)}

    # edges
    incoming = {n: [] for n in an.ids}
    outgoing = {n: [] for n in an.ids}
    for j, e in enumerate(edges):
        if not isinstance(e, dict):
            an.diag(None, f"Connection {j + 1} is not an object")
            continue
        src, dst = str(e.get("from")), str(e.get("to"))
        if src not in an.nodes or dst not in an.nodes:
            an.diag(dst if dst in an.nodes else (src if src in an.nodes else None),
                    f"Connection {j + 1} refers to an unknown node")
            continue
        port = e.get("port", 0)
        if port is None:
            port = 0
        if isinstance(port, bool) or not isinstance(port, (int, float, np.integer)) or port != int(port) or port < 0:
            an.diag(dst, f"Connection {j + 1} has an invalid input port")
            continue
        if src == dst:
            an.diag(src, "A layer cannot be connected to itself")
            continue
        incoming[dst].append((int(port), j, src))
        outgoing[src].append(dst)
    for n in an.ids:
        inc = sorted(incoming[n])
        ports = [p for p, _, _ in inc]
        for p in sorted({p for p in ports if ports.count(p) > 1}):
            an.diag(n, f"Several connections use input port {p}")
        an.preds[n] = [s for _, _, s in inc]
        an.succs[n] = outgoing[n]

    # one input, one head
    inputs = [n for n in an.ids if an.types[n] in INPUT_TYPES]
    heads = [n for n in an.ids if an.types[n] in HEAD_TYPES]
    if not inputs:
        an.diag(None, "The network needs an input layer (feature, sequence or token input)")
    elif len(inputs) > 1:
        an.diag(None, f"Only one input layer is supported, found {len(inputs)}")
        for n in inputs[1:]:
            an.diag(n, "Additional input layer (only one is supported)")
    if not heads:
        an.diag(None, "The network needs an output layer (regression or classification output)")
    elif len(heads) > 1:
        an.diag(None, f"Only one output layer is supported, found {len(heads)}")
        for n in heads[1:]:
            an.diag(n, "Additional output layer (only one is supported)")
    if len(inputs) == 1:
        an.input_id = inputs[0]
    if len(heads) == 1:
        an.head_id = heads[0]

    # arity
    for n in an.ids:
        cls = nn_layers.layer_class(an.types[n])
        if cls is None:
            continue
        k, out = len(an.preds[n]), len(an.succs[n])
        if cls.inputs == 0:
            if k:
                an.diag(n, "An input layer cannot receive connections")
        elif cls.inputs == 1:
            if k == 0:
                an.diag(n, "Input is not connected")
            elif k > 1:
                an.diag(n, f"{cls.label} takes exactly one input but has {k} connections; use a merge layer")
        elif k < 2:
            an.diag(n, f"{cls.label} needs at least two incoming connections")
        if cls.outputs == 0 and out:
            an.diag(n, "An output layer cannot feed other layers")
        elif cls.outputs and not out:
            an.diag(n, "Output is not connected")

    # token ids may only feed embeddings
    for n in an.ids:
        if an.types[n] == "TokenInput":
            for m in an.succs[n]:
                if an.types[m] != "Embedding":
                    an.diag(m, "Token ids can only feed an embedding layer")
        elif an.types[n] == "Embedding" and an.preds[n]:
            if any(an.types[p] != "TokenInput" for p in an.preds[n]):
                an.diag(n, "An embedding must directly follow a token input")

    # topological order (Kahn; ties broken by node order) and cycles
    indeg = {n: len(an.preds[n]) for n in an.ids}
    heap = [(index[n], n) for n in an.ids if indeg[n] == 0]
    heapq.heapify(heap)
    while heap:
        _, n = heapq.heappop(heap)
        an.topo.append(n)
        for m in an.succs[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                heapq.heappush(heap, (index[m], m))
    done = set(an.topo)
    cyclic = [n for n in an.ids if n not in done]
    for n in cyclic:
        an.diag(n, "Part of a cycle; connections must run from the input towards the output")

    # reachability
    if an.input_id is not None:
        seen, stack = {an.input_id}, [an.input_id]
        while stack:
            for m in an.succs[stack.pop()]:
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        for n in an.ids:
            if n not in seen and n not in cyclic and an.preds[n] and an.types[n] not in INPUT_TYPES:
                an.diag(n, "Not connected to the input layer")
    if an.head_id is not None:
        seen, stack = {an.head_id}, [an.head_id]
        while stack:
            for m in an.preds[stack.pop()]:
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        for n in an.ids:
            if n not in seen and n not in cyclic and an.succs[n]:
                an.diag(n, "Does not lead to the output layer")

    if not build:
        return an

    # shapes, best effort per node
    try:
        shape = _shape_arg(input_shape)
    except (TypeError, ValueError) as exc:
        an.diag(None, f"Invalid input shape {input_shape!r}: {exc}")
        shape = None
    k_out = None
    if output_size is not None:
        if isinstance(output_size, bool) or int(output_size) != output_size or int(output_size) < 1:
            an.diag(None, f"Invalid number of outputs {output_size!r}")
        else:
            k_out = int(output_size)
    seeds = np.random.SeedSequence(seed).spawn(max(len(an.topo), 1))
    for pos, n in enumerate(an.topo):
        layer = an.layers[n]
        an.shapes[n] = None
        if layer is None or shape is None:
            continue
        cls = type(layer)
        if cls.inputs == 0:
            in_shapes = [shape]
        else:
            ps = an.preds[n]
            if (cls.inputs == 1 and len(ps) != 1) or (cls.inputs == "many" and len(ps) < 2):
                continue
            if any(an.shapes.get(p) is None for p in ps):
                continue
            in_shapes = [an.shapes[p] for p in ps]
        if layer.type == "Embedding":
            src = an.layers.get(an.preds[n][0])
            if src is None or src.type != "TokenInput":
                continue
            layer.vocabulary = src.props["vocabulary"]
        elif an.preds[n] and any(an.types[p] == "TokenInput" for p in an.preds[n]):
            continue
        if layer.type in HEAD_TYPES:
            if k_out is None:
                continue
            layer.output_size = k_out
        try:
            an.shapes[n] = layer.build(in_shapes, np.random.default_rng(seeds[pos]))
        except (LayerError, ValueError, TypeError) as exc:
            an.diag(n, getattr(exc, "message", None) or str(exc))
    return an


def _format(diagnostics, analysis=None):
    lines = []
    for d in diagnostics:
        label = None
        if d.node is not None and analysis is not None and d.node in analysis.nodes:
            label = analysis.nodes[d.node].get("name") or d.node
        lines.append(f"- {label}: {d.message}" if label else f"- {d.message}")
    return "Invalid network:\n" + "\n".join(lines)


def validate(graph, input_shape=None, output_size=None):
    """Check a graph and return a list of Diagnostic (empty when valid). Never raises for user errors.

    Without `input_shape` only the structure is checked; with it, shapes are inferred and mismatches reported.
    The head is only built when `output_size` is given.

    Example: validate({"nodes": [{"id": "a", "type": "FeatureInput"}], "edges": []})
    """
    return list(_analyze(graph, input_shape, output_size).diagnostics)


def infer_shapes(graph, input_shape, output_size=None):
    """Best-effort shapes and parameter counts per node for live badges in the editor.

    Returns {"nodes": {id: {"shape", "params", "flops", "error"}}, "total_params", "flops_per_sample",
    "diagnostics" (list of {"node", "message"})}. Shapes exclude the batch axis; nodes behind an error get
    shape None.

    Example: infer_shapes(graph, (4,), 3)
    """
    an = _analyze(graph, input_shape, output_size)
    out, total, flops = {}, 0, 0
    for n in an.ids:
        layer, shape = an.layers[n], an.shapes.get(n)
        params = layer.num_params() if layer is not None and shape is not None else 0
        fl = layer.flops() if layer is not None and shape is not None else 0
        out[n] = {"shape": shape, "params": params, "flops": fl, "error": an.errors.get(n)}
        total += params
        flops += fl
    return {"nodes": out, "total_params": total, "flops_per_sample": flops,
            "diagnostics": [d.to_dict() for d in an.diagnostics]}


class Network:
    """A trainable network built from a graph.

    `input_shape` is the sample shape without batch axis ((F,), (T, F) or (T,) for token ids) and
    `output_size` the number of head outputs K (targets or classes), both known from the data.

    Example: Network({"nodes": [...], "edges": [...]}, (4,), 3)
    """

    def __init__(self, graph, input_shape, output_size, seed=0, dtype="float32"):
        d = np.dtype(dtype)
        if d not in (np.float32, np.float64):
            raise ValueError("dtype must be float32 or float64")
        an = _analyze(graph, input_shape, output_size, seed)
        if an.diagnostics:
            raise GraphError(_format(an.diagnostics, an), an.diagnostics)
        self.graph = graph
        self.input_shape = _shape_arg(input_shape)
        self.output_size = int(output_size)
        self.seed = seed
        self.order = list(an.topo)
        self.layers = {n: an.layers[n] for n in self.order}
        self.preds = {n: list(an.preds[n]) for n in self.order}
        self.shapes = {n: an.shapes[n] for n in self.order}
        self.input_id, self.head_id = an.input_id, an.head_id
        self.input_layer = self.layers[self.input_id]
        self.head = self.layers[self.head_id]
        self.task = "classification" if self.head.type == "ClassificationHead" else "regression"
        self.tokens = self.input_layer.type == "TokenInput"
        self.dtype = d
        self.astype(d)

    # ------------------------------------------------------------ basics

    def astype(self, dtype):
        """Convert all parameters, gradients and buffers to float32 or float64."""
        self.dtype = np.dtype(dtype)
        for layer in self.layers.values():
            layer.astype(self.dtype)
        return self

    @property
    def total_params(self):
        return int(sum(layer.num_params() for layer in self.layers.values()))

    @property
    def flops_per_sample(self):
        return int(sum(layer.flops() for layer in self.layers.values()))

    def _prepare(self, x):
        a = np.asarray(x)
        if self.tokens:
            if a.dtype.kind == "f":
                if not np.all(np.isfinite(a)) or np.any(a != np.round(a)):
                    raise ValueError("Token ids must be integers")
            elif a.dtype.kind not in "iub":
                raise ValueError("Token ids must be integers")
            a = a.astype(np.intp, copy=False)
        else:
            a = a.astype(self.dtype, copy=False)
        expected = self.input_shape
        if a.ndim != len(expected) + 1 or any(e is not None and e != s for e, s in zip(expected, a.shape[1:])):
            want = ", ".join("T" if e is None else str(e) for e in expected)
            raise ValueError(f"Input data has shape {a.shape}; the network expects (N, {want})")
        return a

    # ------------------------------------------------------------ passes

    def forward(self, x, training=False):
        """Run the network; returns the head's pre-activation output z of shape (N, K) or (N, T, K)."""
        x = self._prepare(x)
        outs = {}
        last_use = {}
        for pos, n in enumerate(self.order):
            for p in self.preds[n]:
                last_use[p] = pos
        for pos, n in enumerate(self.order):
            xs = [x] if n == self.input_id else [outs[p] for p in self.preds[n]]
            outs[n] = self.layers[n].forward(xs, training)
            for p in self.preds[n]:
                if last_use.get(p) == pos:
                    del outs[p]
        return outs[self.head_id]

    def backward(self, dz, l2=True):
        """Backpropagate dloss/dz through the network (gradients of fan-out nodes are summed).

        Fills every layer's `grads` (plus the L2 terms when `l2`) and returns the gradient with respect to
        the input data (None for token ids).
        """
        dys = {self.head_id: np.asarray(dz, dtype=self.dtype)}
        dx_in = None
        for n in reversed(self.order):
            layer = self.layers[n]
            dy = dys.pop(n, None)
            if dy is None:
                layer.zero_grads()
                continue
            dxs = layer.backward(dy)
            if n == self.input_id:
                dx_in = dxs[0]
                continue
            for p, dx in zip(self.preds[n], dxs):
                if dx is not None:
                    dys[p] = dx if p not in dys else dys[p] + dx
        if l2:
            for layer in self.layers.values():
                layer.add_l2_grads()
        return dx_in

    def l2_penalty(self):
        return float(sum(layer.l2_penalty() for layer in self.layers.values()))

    def loss(self, z, y, sample_weight=None):
        """Head loss of outputs z (without L2) and its gradient: (loss, dz)."""
        return self.head.loss_and_grad(z, y, sample_weight)

    def loss_and_grad(self, x, y, sample_weight=None, training=True):
        """Forward pass, head loss and backward pass in one call; returns (loss including L2, z).

        Gradients are left in the layers (see `parameters`, `flat_grad`).
        """
        z = self.forward(x, training)
        loss, dz = self.head.loss_and_grad(z, y, sample_weight)
        self.backward(dz)
        return loss + self.l2_penalty(), z

    def predict(self, x, batch_size=1024):
        """Transformed outputs (class probabilities or regression values) in inference mode, batch by batch."""
        x = self._prepare(x)
        n = x.shape[0]
        bs = max(int(batch_size), 1)
        if n <= bs:
            return self.head.predict_transform(self.forward(x, False))
        return np.concatenate([self.head.predict_transform(self.forward(x[i:i + bs], False))
                               for i in range(0, n, bs)], axis=0)

    # ------------------------------------------------------------ parameters and state

    def parameters(self):
        """List of (key "node_id/param", array, grad) in topological order."""
        return [(f"{n}/{k}", layer.params[k], layer.grads[k])
                for n, layer in self.layers.items() for k in layer.params]

    def zero_grads(self):
        for layer in self.layers.values():
            layer.zero_grads()

    def get_flat(self):
        """All parameters as one float64 vector (e.g. for L-BFGS)."""
        ps = [p.ravel() for _, p, _ in self.parameters()]
        return np.concatenate(ps).astype(np.float64) if ps else np.zeros(0)

    def set_flat(self, vec):
        """Write a vector from `get_flat` back into the parameters (in place)."""
        vec = np.asarray(vec, dtype=np.float64).ravel()
        total = sum(p.size for _, p, _ in self.parameters())
        if vec.size != total:
            raise ValueError(f"Expected {total} values, got {vec.size}")
        off = 0
        for _, p, _ in self.parameters():
            p[...] = vec[off:off + p.size].reshape(p.shape)
            off += p.size

    def flat_grad(self):
        """All gradients as one float64 vector in `get_flat` order."""
        gs = [g.ravel() for _, _, g in self.parameters()]
        return np.concatenate(gs).astype(np.float64) if gs else np.zeros(0)

    def state(self):
        """Copies of all parameters and buffers (BatchNorm running statistics), keyed "node_id/name"."""
        out = {}
        for n, layer in self.layers.items():
            for k, v in layer.params.items():
                out[f"{n}/{k}"] = v.copy()
            for k, v in layer.buffers.items():
                out[f"{n}/{k}"] = v.copy()
        return out

    def load_state(self, state):
        """Load arrays saved by `state`; keys and shapes must match exactly."""
        targets = {}
        for n, layer in self.layers.items():
            for store in (layer.params, layer.buffers):
                for k in store:
                    targets[f"{n}/{k}"] = (store, k)
        missing = sorted(set(targets) - set(state))
        extra = sorted(set(state) - set(targets))
        if missing or extra:
            parts = []
            if missing:
                parts.append("missing " + ", ".join(missing))
            if extra:
                parts.append("unexpected " + ", ".join(extra))
            raise ValueError("State does not match the network: " + "; ".join(parts))
        for key, (store, k) in targets.items():
            v = np.asarray(state[key])
            if v.shape != store[k].shape:
                raise ValueError(f"State entry {key} has shape {v.shape}, expected {store[k].shape}")
        for key, (store, k) in targets.items():
            store[k][...] = np.asarray(state[key], dtype=self.dtype)

    # ------------------------------------------------------------ reports

    def summary(self):
        """One row per node: id, node (name), type, shape (without batch axis), params."""
        return [{"id": n, "node": layer.name, "type": layer.type, "shape": self.shapes[n],
                 "params": layer.num_params()} for n, layer in self.layers.items()]

    def summary_text(self):
        """Printable layer table with totals."""
        rows = [(r["node"], r["type"], nn_layers._fmt(r["shape"]), f"{r['params']:,}") for r in self.summary()]
        head = ("Layer", "Type", "Output shape", "Parameters")
        widths = [max(len(head[i]), *(len(r[i]) for r in rows)) for i in range(4)]
        line = "  ".join(h.ljust(w) for h, w in zip(head, widths))
        out = [line, "-" * len(line)]
        out += ["  ".join(c.ljust(w) if i < 3 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
                for r in rows]
        out.append("-" * len(line))
        out.append(f"Total parameters: {self.total_params:,}")
        out.append(f"Operations per sample: {self.flops_per_sample:,}")
        return "\n".join(out)

    def __str__(self):
        return self.summary_text()

    def __repr__(self):
        return f"<Network {self.task}, {len(self.order)} layers, {self.total_params} parameters>"

    # ------------------------------------------------------------ checking

    def gradcheck(self, x, y, sample_weight=None, eps=1e-6, max_checks=200, seed=0, inputs=True):
        """Compare backpropagated gradients with central differences in float64; returns the max relative error.

        Random layers (dropout) reuse the same random numbers in every evaluation; parameters (the same array
        objects), buffers, random generators and the dtype are restored afterwards. Gradients are not
        meaningful afterwards; run a fresh backward pass before using them.
        """
        saved_dtype, saved_state = self.dtype, self.state()
        saved_arrays = {n: (dict(layer.params), dict(layer.grads), dict(layer.buffers))
                        for n, layer in self.layers.items()}
        rng_states = {n: layer.rng.bit_generator.state for n, layer in self.layers.items()}

        def restore_rngs():
            for n, layer in self.layers.items():
                layer.rng.bit_generator.state = rng_states[n]

        def objective(xv):
            restore_rngs()
            z = self.forward(xv, True)
            return self.head.loss_and_grad(z, y, sample_weight)[0] + self.l2_penalty()

        try:
            self.astype(np.float64)
            xv = self._prepare(x).copy()
            restore_rngs()
            z = self.forward(xv, True)
            _, dz = self.head.loss_and_grad(z, y, sample_weight)
            dx = self.backward(dz)
            params = self.parameters()
            grads = [g.copy() for _, _, g in params]
            rng = np.random.default_rng(seed)
            sizes = np.array([p.size for _, p, _ in params], dtype=np.int64)
            total = int(sizes.sum())
            picks = []
            if total:
                flat = rng.choice(total, size=min(total, int(max_checks)), replace=False)
                offsets = np.concatenate([[0], np.cumsum(sizes)])
                for f in flat:
                    a = int(np.searchsorted(offsets, f, side="right") - 1)
                    picks.append((params[a][1], int(f - offsets[a]), float(grads[a].flat[int(f - offsets[a])])))
            worst = 0.0
            for arr, j, analytic in picks:
                old = arr.flat[j]
                arr.flat[j] = old + eps
                fp = objective(xv)
                arr.flat[j] = old - eps
                fm = objective(xv)
                arr.flat[j] = old
                worst = max(worst, _rel_err(analytic, (fp - fm) / (2 * eps)))
            if inputs and dx is not None and not self.tokens:
                idx = rng.choice(xv.size, size=min(xv.size, max(int(max_checks) // 2, 1)), replace=False)
                for j in idx:
                    old = xv.flat[j]
                    xv.flat[j] = old + eps
                    fp = objective(xv)
                    xv.flat[j] = old - eps
                    fm = objective(xv)
                    xv.flat[j] = old
                    worst = max(worst, _rel_err(float(dx.flat[j]), (fp - fm) / (2 * eps)))
            return worst
        finally:
            for n, layer in self.layers.items():       # put the original arrays back (optimizers may hold them)
                for store, saved in zip((layer.params, layer.grads, layer.buffers), saved_arrays[n]):
                    store.update(saved)
                layer.dtype = saved_dtype
            self.dtype = saved_dtype
            self.load_state(saved_state)
            restore_rngs()


def _rel_err(a, n, floor=1e-3):
    """Relative error |a - n| / max(|a|, |n|, floor); the floor keeps near-zero gradients from inflating it."""
    return abs(a - n) / max(abs(a), abs(n), floor)
