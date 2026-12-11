"""Shortest paths and minimum spanning trees and forests."""

from collections import deque
from dataclasses import replace
from heapq import heapify, heappop, heappush

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .graph_model_m26 import _graph, _is_text, _model
from .graph_traversal_m26 import _Components, _arclists, _options, _roots, _topological
from .statistical_learning import _outputs


def _routing(g, method):
    arcs, edge_ids = g.arcs()
    data = np.ones(len(arcs)) if method == "unweighted" else g.edge_data()[edge_ids]
    if len(arcs):
        # A shortest route across parallel edges uses the lightest edge.
        # For equal weights, use the earliest stored edge (1-based externally).
        order = np.lexsort((edge_ids, data, arcs[:, 1], arcs[:, 0]))
        distinct = np.r_[True, np.any(arcs[order[1:]] != arcs[order[:-1]], axis=1)]
        order = order[distinct]
        arcs, data, edge_ids = arcs[order], data[order], edge_ids[order]
    counts = np.bincount(arcs[:, 0], minlength=g.count)
    offsets = np.r_[0, np.cumsum(counts)]
    matrix = sparse.csr_matrix((data, arcs[:, 1], offsets), shape=(g.count, g.count))
    return matrix, edge_ids


def _dag_routes(matrix, order, sources, predecessors):
    distances = np.full((len(sources), matrix.shape[0]), np.inf)
    pred = np.full(distances.shape, -1, dtype=np.intp) if predecessors else None
    distances[np.arange(len(sources)), sources] = 0
    for node in order:
        start, end = matrix.indptr[node:node + 2]
        for child, weight in zip(matrix.indices[start:end], matrix.data[start:end]):
            length = distances[:, node] + weight
            improved = length < distances[:, child]
            distances[improved, child] = length[improved]
            if predecessors:
                pred[improved, child] = node
    return distances, pred


def _routes(g, sources, method, *, predecessors):
    if method not in {"auto", "unweighted", "positive", "mixed", "acyclic"}:
        raise ValueError("Unknown shortest-path method")
    negative = g.weights is not None and np.any(g.weights < 0)
    if method == "auto":
        method = "mixed" if negative and g.directed else "positive"
        if g.weights is None:
            method = "unweighted"
    if method == "positive" and negative:
        raise ValueError("Use nonnegative weights for Dijkstra routing")
    if method in {"mixed", "acyclic"} and not g.directed:
        raise ValueError("The mixed and acyclic methods require a directed graph")
    matrix, ids = _routing(g, method)
    if method == "acyclic":
        order = _topological(g, False)
        if order is None:
            raise ValueError("The acyclic method requires a directed acyclic graph")
        lengths, parent = _dag_routes(matrix, order, sources, predecessors)
    elif len(sources):
        algorithm = csgraph.bellman_ford if method == "mixed" else csgraph.dijkstra
        try:
            result = algorithm(matrix, directed=True, indices=sources,
                               return_predecessors=predecessors, unweighted=method == "unweighted")
        except csgraph.NegativeCycleError:
            raise ValueError("A reachable negative cycle makes shortest paths undefined") from None
        if predecessors:
            lengths, parent = result
        else:
            lengths, parent = result, None
    else:
        lengths = np.empty((0, g.count), dtype=float)
        parent = np.empty((0, g.count), dtype=np.intp) if predecessors else None
    return lengths, parent, matrix, ids


def _node_arg(g, value):
    if value is None or isinstance(value, str) and value == "all":
        return np.arange(g.count)
    return g.node_ids(value)


def _edge_id(matrix, edge_ids, src, dst):
    start, end = matrix.indptr[src:src + 2]
    offset = np.searchsorted(matrix.indices[start:end], dst)
    return int(edge_ids[start + offset])


def _path(pred, start, finish, matrix, ids):
    nodes, edges = [int(finish)], []
    while nodes[-1] != start:
        child = nodes[-1]
        parent = pred[child]
        if parent < 0:
            return [], []
        edges.append(_edge_id(matrix, ids, parent, child))
        nodes.append(int(parent))
    return nodes[::-1], edges[::-1]


def _routing_options(s, t, args, **options):
    if isinstance(s, str) and s in options:
        return None, None, _options((s, t, *args), **options)
    if isinstance(t, str) and t in options:
        return s, None, _options((t, *args), **options)
    return s, t, _options(args, **options)


def distances(g, s=None, t=None, *args, Method="auto"):
    """Return the matrix of shortest distances from selected sources to selected targets.

    Omit either selection or pass 'all' to use every node. Unreachable nodes
    have infinite distance. Select auto, unweighted, positive, mixed or acyclic routing.

    Example: distances(digraph([1, 2], [2, 3], [2, 4]), [1, 2], [2, 3])
    """
    s, t, options = _routing_options(s, t, args, Method=Method)
    g = _graph(g)
    lengths, _, _, _ = _routes(g, _node_arg(g, s), options["Method"], predecessors=False)
    return lengths[:, _node_arg(g, t)]


def shortestpath(g, s, t, *args, Method="auto", nargout=1):
    """Return a shortest path and optional distance and original 1-based edge IDs.

    Use node IDs or names. Unreachable targets return an empty path and infinity.

    Example: shortestpath(graph([1, 2, 1], [2, 3, 3], [1, 2, 9]), 1, 3, nargout=3)
    """
    options = _options(args, Method=Method)
    g = _graph(g)
    start, finish = g.node_id(s), g.node_id(t)
    lengths, parent, matrix, ids = _routes(g, [start], options["Method"], predecessors=True)
    nodes, edges = _path(parent[0], start, finish, matrix, ids)
    labels = g.labels(np.asarray(nodes, dtype=np.intp), by_name=_is_text(s) and _is_text(t))
    return _outputs(nargout, labels, lengths[0, finish], np.asarray(edges, dtype=np.intp) + 1)


def shortestpathtree(g, s, t=None, *args, Method="auto", OutputForm="tree", nargout=1):
    """Return a directed shortest-path tree, predecessor vector or per-node path list.

    Supply one source or one target. Request optional distances and original
    edge IDs (or an edge mask for tree output). 'all' selects all nodes.

    Example: shortestpathtree(graph([1, 2, 1], [2, 3, 3], [1, 2, 9]), 1, OutputForm='vector', nargout=3)
    """
    options = dict(Method=Method, OutputForm=OutputForm)
    if isinstance(t, str) and t in options:
        args, t = (t, *args), None
    options = _options(args, **options)
    output = options["OutputForm"]
    if output not in {"tree", "vector", "cell"}:
        raise ValueError("Use tree, vector or cell output")
    g = _graph(g)
    sources, targets = _node_arg(g, s), _node_arg(g, t)
    reverse = len(sources) != 1
    if reverse and len(targets) != 1:
        raise ValueError("Specify one source or one target")
    root, goals = (targets[0], sources) if reverse else (sources[0], targets)
    route_graph = replace(g, ends=g.ends[:, ::-1]) if reverse and g.directed else g
    lengths, parent, matrix, ids = _routes(route_graph, [root], options["Method"], predecessors=True)
    lengths, parent = lengths[0], parent[0]
    if output == "cell":
        by_name = (_is_text(s) and _is_text(t) and not (isinstance(t, str) and t == "all")
                   and not (isinstance(s, str) and s == "all"))
        paths, edgepaths = [], []
        for goal in goals:
            nodes, edges = _path(parent, root, goal, matrix, ids)
            if reverse:
                nodes, edges = nodes[::-1], edges[::-1]
            paths.append(g.labels(np.asarray(nodes, dtype=np.intp), by_name=by_name))
            edgepaths.append(np.asarray(edges, dtype=np.intp) + 1)
        return _outputs(nargout, paths, lengths[goals], edgepaths)

    used = np.zeros(g.count, dtype=bool)
    used[root] = True
    for goal in goals:
        node = goal
        while parent[node] >= 0 and not used[node]:
            used[node] = True
            node = parent[node]
    destinations = np.flatnonzero(used & (parent >= 0))
    origins = parent[destinations]
    selected = np.array([_edge_id(matrix, ids, u, v) for u, v in zip(origins, destinations)], dtype=np.intp)
    if output == "vector":
        pred, edge = np.full(g.count, np.nan), np.full(g.count, np.nan)
        pred[root] = 0
        pred[destinations] = origins + 1
        edge[destinations] = selected + 1
        return _outputs(nargout, pred, lengths[goals], edge)

    ends = np.column_stack((destinations, origins) if reverse else (origins, destinations))
    cost = None if g.weights is None else g.weights[selected]
    tree = _model(True, g.count, ends, cost, g.names).value()
    included = np.zeros(len(g.ends), dtype=bool)
    included[selected] = True
    return _outputs(nargout, tree, lengths[goals], included)


def _prim(g, weights, roots):
    links = _arclists(g)
    seen = np.zeros(g.count, dtype=bool)
    parent = np.full(g.count, np.nan)
    chosen = []
    for root in roots:
        if seen[root]:
            continue
        parent[root] = 0
        seen[root] = True
        queue = [(weights[edge], edge, root, other) for other, edge in links[root] if not seen[other]]
        heapify(queue)
        while queue:
            _, edge, previous, node = heappop(queue)
            if seen[node]:
                continue
            chosen.append(edge)
            parent[node] = previous + 1
            seen[node] = True
            for other, eid in links[node]:
                if not seen[other]:
                    heappush(queue, (weights[eid], eid, node, other))
    return np.array(chosen, dtype=np.intp), parent


def _kruskal(g, weights, roots):
    components = _Components(g.count)
    choices = np.array([i for i in np.argsort(weights, kind="stable") if components.join(*g.ends[i])],
                       dtype=np.intp)
    forest = g.selected_edges(choices)
    links = _arclists(forest)
    parent = np.full(g.count, np.nan)
    keep = []
    for root in roots:
        if not np.isnan(parent[root]):
            continue
        parent[root] = 0
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for other, edge in links[node]:
                if np.isnan(parent[other]):
                    parent[other] = node + 1
                    keep.append(choices[edge])
                    queue.append(other)
    return np.array(keep, dtype=np.intp), parent


def minspantree(g, *args, Method="dense", Type="tree", Root=1, nargout=1):
    """Find a minimum spanning tree or forest of an undirected graph.

    Method='dense' uses Prim, Method='sparse' uses Kruskal. Supply an optional
    root and request two outputs to receive the predecessor vector.

    Example: minspantree(graph([1, 2, 1], [2, 3, 3], [1, 2, 9]), nargout=2)
    """
    options = _options(args, Method=Method, Type=Type, Root=Root)
    g = _graph(g, directed=False)
    method, kind, root = options["Method"], options["Type"], options["Root"]
    if method not in {"dense", "sparse"} or kind not in {"tree", "forest"}:
        raise ValueError("Select dense or sparse method and tree or forest output")
    if g.count == 0:
        return _outputs(nargout, g.value(), np.empty(0))
    start = g.node_id(root)
    roots = _roots(g.count, start) if kind == "forest" else (start,)
    algorithm = _prim if method == "dense" else _kruskal
    chosen, parent = algorithm(g, g.edge_data(), roots)
    # Return graph-table order independently of traversal order.
    return _outputs(nargout, g.selected_edges(np.sort(chosen)).value(), parent)
