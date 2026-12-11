"""Construction, validation, editing and matrix views of CPU graphs."""

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse

from .array_tools import _entries
from .catalog import _integer


@dataclass(frozen=True, slots=True)
class _Graph:
    directed: bool
    count: int
    ends: np.ndarray
    weights: np.ndarray | None
    names: tuple[str, ...] | None

    def value(self):
        return {
            "GraphType": "digraph" if self.directed else "graph",
            "NodeCount": self.count,
            "EndNodes": self.ends + 1,
            "Weights": None if self.weights is None else self.weights.copy(),
            "NodeNames": None if self.names is None else list(self.names),
        }

    def node_ids(self, values):
        raw = _entries(values, "Nodes")
        if _is_text(raw):
            if self.names is None:
                raise ValueError("The graph has no node names")
            lookup = {name: i for i, name in enumerate(self.names)}
            try:
                return np.array([lookup[name] for name in raw], dtype=np.intp)
            except KeyError as error:
                raise ValueError(f"Unknown node {error.args[0]!r}") from None
        return _indices(raw, self.count, "Node")

    def node_id(self, value):
        ids = self.node_ids(value)
        if len(ids) != 1:
            raise ValueError("Supply one node")
        return int(ids[0])

    def labels(self, indices, *, by_name=False):
        if by_name:
            return np.asarray(self.names, dtype=str)[indices]
        return np.asarray(indices) + 1

    def edge_data(self):
        return self.weights if self.weights is not None else np.ones(len(self.ends), dtype=float)

    def selected_edges(self, indices):
        weights = None if self.weights is None else self.weights[indices]
        return replace(self, ends=self.ends[indices], weights=weights)

    def arcs(self):
        nonloop = self.ends[:, 0] != self.ends[:, 1]
        if self.directed:
            return self.ends, np.arange(len(self.ends))
        return (
            np.concatenate((self.ends, self.ends[nonloop, ::-1])),
            np.concatenate((np.arange(len(self.ends)), np.flatnonzero(nonloop))),
        )


def is_graph_model(value):
    """Recognize a graph payload before validating its fields."""
    kind = value.get("GraphType") if isinstance(value, dict) else None
    return isinstance(kind, str) and kind in {"graph", "digraph"}


def _normal_edges(ends, directed, weights):
    if len(ends):
        ends = ends if directed else np.sort(ends, axis=1)
        order = np.lexsort((ends[:, 1], ends[:, 0]))
        ends = ends[order]
        if weights is not None:
            weights = weights[order]
    return ends, weights


def _model(directed, count, ends, weights=None, names=None):
    ends, weights = _normal_edges(ends, directed, weights)
    return _Graph(directed, count, ends, weights, names)


def _graph(value, *, directed=None):
    if not is_graph_model(value) or value.keys() != {"GraphType", "NodeCount", "EndNodes", "Weights", "NodeNames"}:
        raise ValueError("Graph or digraph payload is required")
    is_directed = value["GraphType"] == "digraph"
    if directed is not None and directed != is_directed:
        raise ValueError("Directed graph is required" if directed else "An undirected graph is required")
    count = _integer(value["NodeCount"], 0, "Node count")
    raw_ends = np.asarray(value["EndNodes"])
    if raw_ends.shape == (0,):
        raw_ends = raw_ends.reshape(0, 2)
    if raw_ends.ndim != 2 or raw_ends.shape[1] != 2:
        raise ValueError("EndNodes must have two columns")
    ends = _indices(raw_ends.ravel(), count, "Node").reshape(-1, 2)
    if not is_directed:
        ends = np.sort(ends, axis=1)
    names = _names(value["NodeNames"])
    if names is not None and len(names) != count:
        raise ValueError("Supply one name per node")
    specified = value["Weights"]
    weights = _weights(specified, len(ends))
    if weights is None and specified is not None:
        if len(ends):
            raise ValueError("Graph weights must match the edge count")
        weights = np.empty(0)
    return _Graph(is_directed, count, ends, weights, names)


def _indices(values, count, label):
    raw = np.asarray(values)
    limit = np.iinfo(np.intp).max
    above_limit = np.any(raw >= float(limit) + 1) if raw.dtype.kind == "f" else (
        raw.dtype.kind in "iu" and np.any(raw > limit))
    if (raw.dtype.kind not in "iuf" or not np.isfinite(raw).all()
            or np.any(raw != np.trunc(raw)) or np.any(raw < 1)
            or above_limit or (count is not None and np.any(raw > count))):
        raise ValueError(f"{label} indices must be valid positive integers")
    return raw.astype(np.intp) - 1


def _is_text(values):
    values = np.asarray(values)
    return values.dtype.kind == "U" or (values.dtype.kind == "O" and values.size
                                       and all(isinstance(s, str) for s in values.flat))


def _names(values):
    if values is None:
        return None
    result = tuple(_entries(np.asarray(values, dtype=object), "Node names"))
    if (any(not isinstance(name, str) or not name for name in result)
            or len(set(result)) != len(result)):
        raise ValueError("Node names must be unique, nonempty strings")
    return result


def _weights(values, count):
    if values is None:
        return None
    raw = _entries(values, "Weights")
    if not len(raw):
        return None
    if raw.dtype.kind not in "biuf" or not np.isfinite(raw).all() or len(raw) not in {1, count}:
        raise ValueError("Supply a finite real weight per edge or one scalar weight")
    return np.broadcast_to(raw, (count,)).astype(float)


def _endpoints(s, t):
    first, second = _entries(s, "Source nodes"), _entries(t, "Target nodes")
    if len(first) != len(second) and len(first) != 1 and len(second) != 1:
        raise ValueError("Source and target lengths must agree unless one is scalar")
    first, second = np.broadcast_arrays(first, second)
    return first, second


def _named_edges(s, t, names, *, grow):
    if ((len(s) and not _is_text(s)) or (len(t) and not _is_text(t))
            or np.any(s == "") or np.any(t == "")):
        raise ValueError("Use either numeric indices or nonempty text names for both endpoints")
    known = {name: i for i, name in enumerate(names)}
    for values in (s, t):
        for name in values:
            if grow:
                known.setdefault(name, len(known))
            elif name not in known:
                raise ValueError(f"Unknown node {name!r}")
    return np.array([(known[x], known[y]) for x, y in zip(s, t)], dtype=np.intp).reshape(-1, 2), tuple(known)


def _edge_input(s, t, names, num):
    s, t = _endpoints(s, t)
    if _is_text(s) or _is_text(t):
        ends, names = _named_edges(s, t, names or (), grow=names is None)
        if num is not None and num != len(names):
            raise ValueError("Provide names for each graph node")
        count = len(names)
    else:
        ends = np.column_stack((_indices(s, None, "Node"), _indices(t, None, "Node")))
        needed = int(ends.max(initial=-1)) + 1
        count = len(names) if names is not None else needed if num is None else num
        if count < needed or (num is not None and num != count):
            raise ValueError("The declared node count does not include all edge endpoints")
    return ends, count, names


def _from_adjacency(a, directed, names, order):
    if not sparse.issparse(a):
        a = np.asarray(a)
        if a.shape == (0,):
            a = a.reshape(0, 0)
        elif a.ndim == 0 and a.dtype.kind in "biuf":
            a = a.reshape(1, 1)
    if (len(a.shape) != 2 or a.shape[0] != a.shape[1] or a.dtype.kind not in "biuf"
            or (names is not None and len(names) != a.shape[0])):
        raise ValueError("Supply a square real adjacency matrix and optional matching node names")
    matrix = sparse.csr_matrix(a, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if not np.isfinite(matrix.data).all():
        raise ValueError("Adjacency entries must be finite")
    if order is not None and directed:
        raise ValueError("A triangle option is only valid for undirected graphs")
    if not directed:
        if order is None and (matrix != matrix.T).nnz:
            raise ValueError("An undirected adjacency matrix must be symmetric or select upper/lower")
        matrix = sparse.tril(matrix) if order == "lower" else sparse.triu(matrix)
    matrix = matrix.tocoo()
    ends = np.stack((matrix.row, matrix.col), axis=1)
    weighted = None if matrix.dtype.kind == "b" else matrix.data.astype(float, copy=False)
    return ends, a.shape[0], weighted


def _construct(directed, args, names, num, order, omit_self_loops):
    if args and len(args) >= 2 and isinstance(args[-1], str) and args[-1] == "omitselfloops":
        omit_self_loops, args = True, args[:-1]
    if args and len(args) >= 2 and isinstance(args[-1], str) and args[-1] in {"upper", "lower"}:
        order, args = args[-1], args[:-1]
    if order not in (None, "upper", "lower"):
        raise ValueError("Select the upper or lower triangle of the adjacency matrix")
    num = None if num is None else _integer(num, 0, "Node count")
    if not args:
        ends, count, names = _edge_input([], [], _names(names), num)
        return _model(directed, count, ends, None, names).value()

    first = args[0]
    shape = np.shape(first)
    matrix_call = len(args) == 1 or (len(args) == 2 and len(shape) == 2 and shape[0] == shape[1]
                                      and _is_text(args[1]))
    if matrix_call:
        if len(args) == 2:
            if names is not None:
                raise ValueError("Specify node names once")
            names = args[1]
        names = _names(names)
        ends, count, weights = _from_adjacency(first, directed, names, order)
        if num is not None and num != count:
            raise ValueError("Node count must match the adjacency matrix")
    else:
        if order is not None or len(args) > 4:
            raise TypeError("Supply an adjacency matrix or source, target, optional weights and nodes")
        if len(args) == 4:
            if names is not None or num is not None:
                raise ValueError("Specify nodes once")
            if _is_text(args[3]):
                names = args[3]
            else:
                num = _integer(args[3], 0, "Node count")
        ends, count, names = _edge_input(args[0], args[1], _names(names), num)
        weights = _weights(args[2], len(ends)) if len(args) >= 3 else None
    if omit_self_loops:
        keep = ends[:, 0] != ends[:, 1]
        ends = ends[keep]
        if weights is not None:
            weights = weights[keep]
    return _model(directed, count, ends, weights, names).value()


def graph(*args, nodenames=None, num=None, order=None, omitselfloops=False):
    """Construct an undirected graph from an adjacency matrix or 1-based endpoint vectors.

    Supply optional weights and a node count or names. Logical adjacency matrices
    are unweighted. Select a triangle with 'upper' or 'lower' and omit loops if needed.

    Example: graph([1, 2, 2], [2, 3, 4], [4, 1, 2], 5)
    """
    return _construct(False, args, nodenames, num, order, omitselfloops)


def digraph(*args, nodenames=None, num=None, omitselfloops=False):
    """Construct a digraph from an adjacency matrix or 1-based source and target vectors.

    Optional weights, a node count or names, and 'omitselfloops' are supported.

    Example: digraph(['in', 'relay'], ['relay', 'out'], [2, 1])
    """
    return _construct(True, args, nodenames, num, None, omitselfloops)


def numnodes(g):
    """Return the number of nodes, including isolated nodes.

    Example: numnodes(graph([1, 2], [2, 3], [], 5))
    """
    return _graph(g).count


def numedges(g):
    """Return the number of edges, counting loops and parallel edges individually.

    Example: numedges(digraph([1, 1], [2, 2]))
    """
    return len(_graph(g).ends)


def adjacency(g, weights=None):
    """Return a sparse binary adjacency, or weighted adjacency for a simple graph.

    Pass 'weighted' to use stored weights or supply a real weight vector.

    Example: adjacency(graph([1, 2], [2, 3], [0, 5]), 'weighted')
    """
    g = _graph(g)
    arcs, edge_ids = g.arcs()
    weighted = weights is not None
    if weighted:
        if len(np.unique(g.ends, axis=0)) != len(g.ends):
            raise ValueError("Weighted adjacency requires a graph without parallel edges")
        if isinstance(weights, str):
            if weights != "weighted":
                raise ValueError("Use 'weighted' or a vector of edge weights")
            values = g.edge_data()
        else:
            values = _weights(weights, len(g.ends))
            if values is None:
                raise ValueError("Supply edge weights")
        data = values[edge_ids]
    else:
        data = np.ones(len(arcs), dtype=float)
    matrix = sparse.csc_matrix((data, (arcs[:, 0], arcs[:, 1])), shape=(g.count, g.count))
    if not weighted:
        matrix.data.fill(1)
    return matrix


def incidence(g):
    """Return a sparse node-by-edge incidence matrix with -1 at the source and +1 at the target.

    Undirected edges use their canonical endpoint order. Self-loops are undefined.

    Example: incidence(digraph([3, 1], [1, 2]))
    """
    g = _graph(g)
    if np.any(g.ends[:, 0] == g.ends[:, 1]):
        raise ValueError("Graph incidence is undefined for self-loops")
    n = len(g.ends)
    edges = np.arange(n)
    return sparse.csc_matrix(
        (np.r_[-np.ones(n), np.ones(n)], (g.ends.T.ravel(), np.tile(edges, 2))),
        shape=(g.count, n),
    )


def _degree(g, node_ids, directed, column):
    g = _graph(g, directed=directed)
    ends = g.ends.ravel() if column is None else g.ends[:, column]
    values = np.bincount(ends, minlength=g.count)
    return values if node_ids is None else values[g.node_ids(node_ids)]


def degree(g, node_ids=None):
    """Return undirected node degrees. Each self-loop contributes two.

    Example: degree(graph([1, 1, 2], [1, 2, 3]), [1, 3])
    """
    return _degree(g, node_ids, False, None)


def indegree(g, node_ids=None):
    """Count incoming directed edges for all nodes or selected nodes.

    Example: indegree(digraph([1, 2, 3], [2, 2, 1]))
    """
    return _degree(g, node_ids, True, 1)


def outdegree(g, node_ids=None):
    """Count outgoing directed edges for all nodes or selected nodes.

    Example: outdegree(digraph([1, 1, 2], [2, 3, 3]))
    """
    return _degree(g, node_ids, True, 0)


def _neighbor_nodes(value, node_id, directed, *, incoming=False):
    g = _graph(value, directed=directed)
    node = g.node_id(node_id)
    if g.directed:
        which = 1 if incoming else 0
        result = g.ends[g.ends[:, which] == node, 1 - which]
    else:
        result = np.r_[g.ends[g.ends[:, 0] == node, 1], g.ends[g.ends[:, 1] == node, 0]]
    return g.labels(np.unique(result), by_name=_is_text(node_id))


def predecessors(g, node_id):
    """Return unique directed predecessors by 1-based index or name.

    Example: predecessors(digraph(['a', 'b'], 'c'), 'c')
    """
    return _neighbor_nodes(g, node_id, True, incoming=True)


def successors(g, node_id):
    """Return unique directed successors by 1-based index or name.

    Example: successors(digraph([1, 1, 3], [2, 3, 2]), 1)
    """
    return _neighbor_nodes(g, node_id, True)


def graph_neighbors(g, node_id):
    """Return the adjacent nodes of an undirected graph."""
    return _neighbor_nodes(g, node_id, False)


def _subgraph(g, nodes):
    lookup = np.full(g.count, -1, dtype=np.intp)
    lookup[nodes] = np.arange(len(nodes))
    ends = lookup[g.ends]
    keep = np.all(ends >= 0, axis=1)
    names = None if g.names is None else tuple(g.names[i] for i in nodes)
    weights = None if g.weights is None else g.weights[keep]
    return _model(g.directed, len(nodes), ends[keep], weights, names)


def subgraph(g, node_ids):
    """Return the induced graph for selected nodes, in selection order.

    A logical mask selects nodes in ascending index order.

    Example: subgraph(graph([1, 2, 2], [2, 3, 4], [5, 2, 7]), [4, 2, 3])
    """
    g = _graph(g)
    raw = _entries(node_ids, "Nodes")
    if raw.dtype.kind == "b":
        if len(raw) != g.count:
            raise ValueError("The logical mask must have one element per node")
        nodes = np.flatnonzero(raw)
    else:
        nodes = g.node_ids(raw)
        if len(np.unique(nodes)) != len(nodes):
            raise ValueError("Select each node once")
    return _subgraph(g, nodes).value()


def addedge(g, s, t, w=None):
    """Return a copy of a graph with new edges, growing existing node names or count as needed.

    Added edges default to weight one in an existing weighted graph.

    Example: addedge(graph([1, 2], [2, 3], [4, 2]), 3, 5, 0.5)
    """
    g = _graph(g)
    s, t = _endpoints(s, t)
    if _is_text(s) or _is_text(t):
        if g.names is None and g.count:
            raise ValueError("Use indices when adding edges to unnamed nodes")
        ends, names = _named_edges(s, t, g.names or (), grow=True)
        count = len(names)
    else:
        ends = np.column_stack((_indices(s, None, "Node"), _indices(t, None, "Node")))
        count = max(g.count, int(ends.max(initial=-1)) + 1)
        names = g.names
        if names is not None and count != g.count:
            raise ValueError("Use names to add nodes to a named graph")
    added = _weights(w, len(ends))
    if g.weights is None and added is None:
        weights = None
    else:
        weights = np.concatenate((g.edge_data(), np.ones(len(ends)) if added is None else added))
    return _model(g.directed, count, np.concatenate((g.ends, ends)), weights, names).value()


def addnode(g, nodes):
    """Return a graph with new isolated nodes, specified by count or unique names.

    Example: addnode(graph(['a'], ['b']), ['c', 'd'])
    """
    g = _graph(g)
    if _is_text(nodes):
        additions = _names(nodes)
        if g.names is None and g.count:
            raise ValueError("Supply a count for an unnamed graph")
        current = g.names or ()
        if set(current) & set(additions):
            raise ValueError("New node names must be unique")
        names = current + additions
        return replace(g, count=len(names), names=names).value()
    count = _integer(nodes, 0, "Nodes to add")
    if g.names is not None and count:
        raise ValueError("Supply names for new nodes in a named graph")
    return replace(g, count=g.count + count).value()


def rmedge(g, s, t=None):
    """Remove edges by 1-based edge ID or by endpoint pairs.

    Endpoint removal includes every parallel edge connecting a selected pair.

    Example: rmedge(graph([1, 1, 2], [2, 2, 3]), 1, 2)
    """
    g = _graph(g)
    if t is None:
        indices = _indices(_entries(s, "Edges"), len(g.ends), "Edge")
        keep = np.ones(len(g.ends), dtype=bool)
        keep[indices] = False
    else:
        first, second = _endpoints(s, t)
        ends = np.column_stack((g.node_ids(first), g.node_ids(second)))
        if not g.directed:
            ends = np.sort(ends, axis=1)
        remove = set(map(tuple, ends))
        keep = np.fromiter((tuple(edge) not in remove for edge in g.ends), dtype=bool, count=len(g.ends))
    return g.selected_edges(keep).value()
