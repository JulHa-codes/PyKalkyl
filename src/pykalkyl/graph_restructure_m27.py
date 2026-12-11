"""Find and edit graph routes and reduce directed reachability structures."""

from collections import defaultdict

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .array_tools import _entries
from .graph_model_m26 import _graph, _indices, _is_text, _model, _subgraph
from .graph_traversal_m26 import _arclists, _topological
from .statistical_learning import _outputs


def _edge_lookup(value):
    result = defaultdict(list)
    for edge, (source, target) in enumerate(value.ends):
        result[(source, target)].append(edge)
    return result


def _node_pairs(value, source, target):
    left, right = np.broadcast_arrays(value.node_ids(source), value.node_ids(target))
    if not value.directed:
        left, right = np.minimum(left, right), np.maximum(left, right)
    return zip(left, right)


def edgecount(g, s, t):
    """Count edges, including parallel edges, connecting each requested node pair.

    Example: edgecount(graph([1, 1, 2], [2, 2, 3]), [1, 2], 2)
    """
    value = _graph(g)
    lookup = _edge_lookup(value)
    return np.array([len(lookup[pair]) for pair in _node_pairs(value, s, t)], dtype=np.intp)


def findedge(g, *args, nargout=None):
    """Find endpoints by 1-based edge index, or edge IDs for node pairs.

    Missing pairs yield zero. When requested, a second pair-query output
    gives the 1-based input pair associated with each returned edge.

    Example: findedge(graph([1, 1, 2], [2, 2, 3]), [1, 2], 2, nargout=2)
    """
    value = _graph(g)
    if len(args) < 2:
        ids = slice(None) if not args else _indices(_entries(args[0], "Edge IDs"), len(value.ends), "Edge")
        result = value.ends[ids] + 1
        return _outputs(2 if nargout is None else nargout, result[:, 0], result[:, 1])
    if len(args) != 2:
        raise TypeError("Supply edge IDs or a pair of node arguments")
    lookup = _edge_lookup(value)
    edges, groups = [], []
    for i, pair in enumerate(_node_pairs(value, *args), start=1):
        ids = lookup[pair]
        edges.extend([edge + 1 for edge in ids] if ids else [0])
        groups.extend([i] * max(1, len(ids)))
    return _outputs(1 if nargout is None else nargout, np.asarray(edges, dtype=np.intp),
                    np.asarray(groups, dtype=np.intp))


def findnode(g, nodeID):
    """Look up node names or indices, returning zero for missing nodes.

    Example: findnode(graph('left', 'right'), ['right', 'unknown'])
    """
    value = _graph(g)
    raw = np.asarray(nodeID)
    if _is_text(raw):
        ids = {name: i for i, name in enumerate(value.names or (), start=1)}
        result = np.fromiter((ids.get(name, 0) for name in raw.ravel()), dtype=np.intp, count=raw.size)
        return result.reshape(raw.shape)[()]
    if raw.dtype.kind not in "iuf":
        raise ValueError("Supply names or numeric node indices")
    valid = np.isfinite(raw) & (raw >= 1) & (raw <= value.count) & (raw == np.trunc(raw))
    return np.where(valid, raw, 0).astype(np.intp)[()]


def flipedge(g, *args):
    """Reverse all directed edges, a vector of edge IDs, or selected endpoint pairs.

    Example: flipedge(digraph([1, 2], [2, 3]), 1)
    """
    value = _graph(g, directed=True)
    ends = value.ends.copy()
    if len(args) == 0:
        selected = slice(None)
    elif len(args) == 1:
        selected = _indices(_entries(args[0], "Edge IDs"), len(ends), "Edge")
    elif len(args) == 2:
        lookup = _edge_lookup(value)
        selected = np.array([edge for pair in _node_pairs(value, *args) for edge in lookup[pair]], dtype=np.intp)
    else:
        raise TypeError("Supply edge IDs or a pair of node arguments")
    ends[selected] = ends[selected, ::-1]
    return _model(True, value.count, ends, value.weights, value.names).value()


def _incident(g, nodeID, incoming, nargout):
    value = _graph(g, directed=True if incoming else None)
    node = value.node_id(nodeID)
    ends = value.ends
    if value.directed:
        axis = int(incoming)
        selected = np.flatnonzero(ends[:, axis] == node)
        others = ends[selected, 1 - axis]
    else:
        selected = np.flatnonzero(np.any(ends == node, axis=1))
        others = np.where(ends[selected, 0] == node, ends[selected, 1], ends[selected, 0])
    return _outputs(nargout, selected + 1, value.labels(others, by_name=_is_text(nodeID)))


def inedges(g, nodeID, *, nargout=1):
    """Return edges entering a directed node, with optional predecessor labels.

    Example: inedges(digraph([1, 2], [3, 3]), 3, nargout=2)
    """
    return _incident(g, nodeID, True, nargout)


def outedges(g, nodeID, *, nargout=1):
    """Return edges leaving a node, with optional labels for the opposite endpoints.

    Example: outedges(graph([1, 1], [2, 3]), 1, nargout=2)
    """
    return _incident(g, nodeID, False, nargout)


def ismultigraph(g):
    """Test whether a graph has parallel edges between the same pair of nodes.

    Example: ismultigraph(graph([1, 2], [2, 1]))
    """
    value = _graph(g)
    return bool(len(np.unique(value.ends, axis=0)) != len(value.ends))


def laplacian(g):
    """Return the sparse, unweighted Laplacian of a simple undirected graph.

    Example: laplacian(graph([1, 2], [2, 3]))
    """
    value = _graph(g, directed=False)
    if len(np.unique(value.ends, axis=0)) != len(value.ends) or np.any(value.ends[:, 0] == value.ends[:, 1]):
        raise ValueError("A loop-free undirected graph without parallel edges is required")
    arcs, _ = value.arcs()
    matrix = sparse.coo_matrix((np.ones(len(arcs)), arcs.T), shape=(value.count, value.count))
    return csgraph.laplacian(matrix).tocsc()


def reordernodes(g, order, *, nargout=1):
    """Permute graph nodes, optionally returning the permutation of edge rows.

    Example: reordernodes(graph([1, 2], [2, 3], [4, 7]), [3, 2, 1], nargout=2)
    """
    value = _graph(g)
    nodes = value.node_ids(order)
    if len(nodes) != value.count or len(np.unique(nodes)) != value.count:
        raise ValueError("Supply a complete node permutation")
    inverse = np.argsort(nodes)
    ends = inverse[value.ends]
    if not value.directed:
        ends = np.sort(ends, axis=1)
    idx = np.lexsort((ends[:, 1], ends[:, 0]))
    names = None if value.names is None else tuple(value.names[node] for node in nodes)
    weights = None if value.weights is None else value.weights[idx]
    result = _model(value.directed, value.count, ends[idx], weights, names).value()
    return _outputs(nargout, result, idx + 1)


def rmnode(g, nodeIDs):
    """Remove nodes and their incident edges while keeping surviving node order.

    Example: rmnode(graph([1, 2, 3], [2, 3, 4]), 1)
    """
    value = _graph(g)
    mask = np.ones(value.count, dtype=bool)
    mask[value.node_ids(nodeIDs)] = False
    return _subgraph(value, np.flatnonzero(mask)).value()


def simplify(g, method="first", selfloopflag="omitselfloops", *, nargout=1):
    """Collapse parallel edges using first, last, min, max, sum, or mean.

    Set selfloopflag to keepselfloops to retain one edge per loop. Additional
    outputs give the edge mapping and the multiplicity of each output edge.

    Example: simplify(graph([1, 1, 2], [2, 2, 3], [3, 5, 8]), 'sum', nargout=3)
    """
    value = _graph(g)
    if method in ("omitselfloops", "keepselfloops"):
        method, selfloopflag = "first", method
    methods = {"first", "last", "min", "max", "sum", "mean"}
    if method not in methods or selfloopflag not in ("omitselfloops", "keepselfloops"):
        raise ValueError("Use first, last, min, max, sum, or mean and a self-loop flag")
    lookup = _edge_lookup(value)
    groups = [lookup[pair] for pair in sorted(lookup)
              if pair[0] != pair[1] or selfloopflag == "keepselfloops"]
    data, ends, weights, counts = value.edge_data(), [], [], []
    mapping = np.zeros(len(value.ends), dtype=np.intp)
    for i, ids in enumerate(groups, start=1):
        edge_values = data[ids]
        if method == "first":
            weight = edge_values[0]
        elif method == "last":
            weight = edge_values[-1]
        else:
            weight = getattr(np, method)(edge_values)
        ends.append(value.ends[ids[0]])
        weights.append(weight)
        counts.append(len(ids))
        mapping[ids] = i
    result_weights = None if value.weights is None and method != "sum" else np.asarray(weights)
    result = _model(value.directed, value.count, np.asarray(ends, dtype=np.intp).reshape(-1, 2),
                    result_weights, value.names)
    return _outputs(nargout, result.value(), mapping, np.asarray(counts, dtype=np.intp))


def _strong(value):
    matrix = sparse.csr_matrix((np.ones(len(value.ends)), value.ends.T), shape=(value.count, value.count))
    count, labels = csgraph.connected_components(matrix, directed=True, connection="strong")
    if count:
        first = np.full(count, value.count, dtype=np.intp)
        np.minimum.at(first, labels, np.arange(value.count))
        labels = np.argsort(np.argsort(first))[labels]
    cond_edges = labels[value.ends]
    cond_edges = np.unique(cond_edges[cond_edges[:, 0] != cond_edges[:, 1]], axis=0)
    return labels, _model(True, count, cond_edges)


def condensation(g):
    """Collapse each strongly connected directed component to a node, forming a DAG.

    Example: condensation(digraph([1, 2, 2, 3], [2, 1, 3, 4]))
    """
    _, result = _strong(_graph(g, directed=True))
    return result.value()


def _dag_reachability(value):
    order = _topological(value, True)
    links = _arclists(value)
    reachable = [set() for _ in range(value.count)]
    for source in reversed(order):
        for target, _ in links[source]:
            reachable[source].add(target)
            reachable[source].update(reachable[target])
    return order, links, reachable


def transclosure(g):
    """Return the directed reachability graph, with one edge per reachable distinct pair.

    Example: transclosure(digraph([1, 2], [2, 3]))
    """
    value = _graph(g, directed=True)
    labels, condensed = _strong(value)
    _, _, reach = _dag_reachability(condensed)
    nodes = [np.flatnonzero(labels == label) for label in range(condensed.count)]
    ends = [(source, target) for source in range(value.count)
            for component in sorted({labels[source], *reach[labels[source]]})
            for target in nodes[component] if source != target]
    return _model(True, value.count, np.asarray(ends, dtype=np.intp).reshape(-1, 2), names=value.names).value()


def transreduction(g):
    """Return a minimum-edge directed graph with the same reachability between distinct nodes.

    Strong components are represented by directed cycles. The component DAG
    is reduced by removing edges for which an alternative route exists.

    Example: transreduction(digraph([1, 1, 2], [2, 3, 3]))
    """
    value = _graph(g, directed=True)
    labels, condensed = _strong(value)
    order, links, reachable = _dag_reachability(condensed)
    positions = np.argsort(order)
    nodes = [np.flatnonzero(labels == label) for label in range(condensed.count)]
    ends = [(node, successor) for group in nodes if len(group) > 1
            for node, successor in zip(group, np.roll(group, -1))]
    for source, arcs in enumerate(links):
        reached = set()
        for target in sorted((t for t, _ in arcs), key=positions.__getitem__):
            if target not in reached:
                ends.append((nodes[source][0], nodes[target][0]))
                reached.add(target)
                reached.update(reachable[target])
    return _model(True, value.count, np.asarray(ends, dtype=np.intp).reshape(-1, 2), names=value.names).value()
