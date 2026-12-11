"""Graph equivalence and maximum flows for weighted or parallel edges."""

from collections import Counter, defaultdict, deque

import numpy as np

from .array_tools import _entries
from .graph_model_m26 import _graph, _is_text, _model
from .graph_traversal_m26 import _options
from .statistical_learning import _outputs


def _variable_set(variables, supported, category):
    if variables is None:
        return False
    selected = set(_entries(variables, category))
    if not selected <= {supported}:
        raise ValueError(f"The supported {category} selector is {supported!r}")
    return bool(selected)


def _adjacent(value, weighted):
    destinations = [defaultdict(list) for _ in range(value.count)]
    origins = [defaultdict(list) for _ in range(value.count)]
    values = value.edge_data() if weighted else np.ones(len(value.ends), dtype=int)
    for (source, target), weight in zip(value.ends, values):
        destinations[source][target].append(weight)
        origins[target][source].append(weight)
        if not value.directed and source != target:
            destinations[target][source].append(weight)
            origins[source][target].append(weight)
    return tuple([{k: tuple(sorted(v)) for k, v in row.items()} for row in items]
                 for items in (destinations, origins))


def _colors(first, second, named, neighbors):
    n = first.count
    names = (*first.names, *second.names) if named else (None,) * (2*n)
    codes = {}
    labels = [codes.setdefault(name, len(codes)) for name in names]
    links = [tuple([{k + group*n: v for k, v in side[i].items()} for side in pair])
             for group, pair in enumerate(neighbors) for i in range(n)]
    while True:
        codes = {}
        refined = []
        for node, adjacent in enumerate(links):
            signature = (labels[node], *(tuple(sorted((labels[k], weight) for k, weight in row.items()))
                                         for row in adjacent))
            refined.append(codes.setdefault(signature, len(codes)))
        if Counter(refined[:n]) != Counter(refined[n:]):
            return None
        if refined == labels:
            return labels
        labels = refined


def _graph_mapping(first, second, named, weighted):
    n = first.count
    if (first.directed != second.directed or n != second.count or len(first.ends) != len(second.ends)
            or (named and (first.names is None or second.names is None))
            or (weighted and (first.weights is None or second.weights is None))):
        return None
    pair = [(_adjacent(value, weighted)) for value in (first, second)]
    left, right = pair
    colors = _colors(first, second, named, pair)
    if colors is None:
        return None
    groups = defaultdict(list)
    for i, mark in enumerate(colors[n:]):
        groups[mark].append(i)
    nodes = sorted(range(n), key=lambda i: (len(groups[colors[i]]), -len(left[0][i]), i))
    mapping = np.full(n, -1, dtype=np.intp)
    inverse = mapping.copy()

    def compatible(i, j):
        if inverse[j] >= 0:
            return False
        for origins, targets in zip(left, right):
            a, b = origins[i], targets[j]
            if a.get(i) != b.get(j):
                return False
            if any(b.get(mapping[u]) != fingerprint for u, fingerprint in a.items() if mapping[u] >= 0):
                return False
            if any(a.get(inverse[v]) != fingerprint for v, fingerprint in b.items() if inverse[v] >= 0):
                return False
        return True

    frames = [iter(groups[colors[nodes[0]]])] if n else []
    while frames:
        level = len(frames) - 1
        node = nodes[level]
        candidate = next(frames[-1], None)
        if candidate is None:
            frames.pop()
            if frames:
                parent = nodes[level - 1]
                inverse[mapping[parent]] = -1
                mapping[parent] = -1
        elif compatible(node, candidate):
            mapping[node], inverse[candidate] = candidate, node
            if level + 1 == n:
                return mapping
            frames.append(iter(groups[colors[nodes[level + 1]]]))
    return mapping if n == 0 else None


def _isomorphism(g1, g2, args, Nodes, Edges):
    options = _options(args, NodeVariables=Nodes, EdgeVariables=Edges)
    named = _variable_set(options["NodeVariables"], "Name", "node variable")
    weighted = _variable_set(options["EdgeVariables"], "Weight", "edge variable")
    a, b = _graph(g1), _graph(g2)
    return a, b, weighted, _graph_mapping(a, b, named, weighted)


def isisomorphic(g1, g2, *args, NodeVariables=None, EdgeVariables=None):
    """Test exact graph equivalence under a relabeling of nodes and parallel edges.

    Select NodeVariables='Name' and EdgeVariables='Weight' to preserve metadata.

    Example: isisomorphic(graph([1, 2], [2, 3]), graph([1, 1], [2, 3]))
    """
    return _isomorphism(g1, g2, args, NodeVariables, EdgeVariables)[3] is not None


def isomorphism(g1, g2, *args, NodeVariables=None, EdgeVariables=None, nargout=1):
    """Return a 1-based node permutation and optional edge permutation between graphs.

    Return empty arrays when no isomorphism exists. Node names and weights
    are optional matching variables.

    Example: isomorphism(graph([1, 2], [2, 3]), graph([1, 1], [2, 3]), nargout=2)
    """
    a, b, weighted, mapping = _isomorphism(g1, g2, args, NodeVariables, EdgeVariables)
    if mapping is None:
        empty = np.empty(0, dtype=np.intp)
        return _outputs(nargout, empty, empty.copy())
    if nargout == 1:
        return mapping + 1
    lookup = defaultdict(deque)
    for edge, (source, target) in enumerate(b.ends):
        key = (source, target, b.weights[edge] if weighted else 1)
        lookup[key].append(edge + 1)
    permutation = []
    for edge, (source, target) in enumerate(mapping[a.ends]):
        if not a.directed:
            source, target = min(source, target), max(source, target)
        key = source, target, a.weights[edge] if weighted else 1
        permutation.append(lookup[key].popleft())
    return _outputs(nargout, mapping + 1, np.asarray(permutation, dtype=np.intp))


def _augmenting_flow(capacities, source, sink):
    residual = [dict(row) for row in capacities]
    for u, row in enumerate(capacities):
        for v in row:
            residual[v].setdefault(u, 0.0)
    amount = 0.0
    n = len(residual)
    while True:
        parent = np.full(n, -1, dtype=np.intp)
        queue = deque([source])
        parent[source] = source
        while queue and parent[sink] < 0:
            node = queue.popleft()
            for target, volume in residual[node].items():
                if volume > 0 and parent[target] < 0:
                    parent[target] = node
                    queue.append(target)
        if parent[sink] < 0:
            return amount, residual, parent >= 0
        route = []
        node = sink
        while node != source:
            prior = parent[node]
            route.append((prior, node))
            node = prior
        increment = min(residual[u][v] for u, v in route)
        for u, v in route:
            residual[u][v] -= increment
            residual[v][u] += increment
        amount += increment


def maxflow(g, s, t, algorithm=None, *, nargout=1):
    """Find maximum flow with nonnegative real capacities and optional minimum cut.

    Uses shortest augmenting paths. Optional outputs are the positive-flow
    directed graph and the source/target sets of a minimum cut.

    Example: maxflow(digraph([1, 1, 2, 3], [2, 3, 4, 4], [4, 2, 3, 3]), 1, 4, nargout=4)
    """
    value = _graph(g)
    if algorithm not in (None, "augmentpath") or algorithm and not value.directed:
        raise ValueError("Only the augmentpath option is supported for directed graphs")
    source, sink = value.node_id(s), value.node_id(t)
    if source == sink:
        raise ValueError("Source and target must be different nodes")
    weights = value.edge_data()
    if np.any(weights < 0):
        raise ValueError("Flow capacities must be nonnegative")
    capacities = [defaultdict(float) for _ in range(value.count)]
    arcs, edge_ids = value.arcs()
    for (u, v), weight in zip(arcs, weights[edge_ids]):
        if u != v and weight:
            capacities[u][v] += float(weight)
    if any(not np.isfinite(weight) for row in capacities for weight in row.values()):
        raise ValueError("Total capacity between nodes exceeds the floating-point range")
    amount, residual, reachable = _augmenting_flow(capacities, source, sink)
    if nargout == 1:
        return amount
    remaining = [{v: max(0.0, weight - residual[u][v]) for v, weight in row.items()}
                 for u, row in enumerate(capacities)]
    ends, flows = [], []
    for (u, v), weight in zip(arcs, weights[edge_ids]):
        flow = min(remaining[u].get(v, 0.0), weight)
        if flow > 0:
            remaining[u][v] -= flow
            ends.append((u, v))
            flows.append(flow)
    selected = _model(True, value.count, np.asarray(ends, dtype=np.intp).reshape(-1, 2),
                      np.asarray(flows), value.names).value()
    by_name = _is_text(s) or _is_text(t)
    return _outputs(nargout, amount, selected, value.labels(np.flatnonzero(reachable), by_name=by_name),
                    value.labels(np.flatnonzero(~reachable), by_name=by_name))
