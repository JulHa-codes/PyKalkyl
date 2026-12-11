"""Degree, shortest-path, random-walk and spectral centrality scores."""

from heapq import heappop, heappush

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .array_tools import _entries
from .catalog import _integer
from .graph_model_m26 import _graph
from .graph_traversal_m26 import _arclists, _options


def _edge_values(values, count, name, lower):
    if values is None:
        return np.ones(count, dtype=float)
    data = _entries(values, name)
    if (len(data) != count or data.dtype.kind not in "iuf" or not np.isfinite(data).all()
            or np.any(data < lower) or (name == "Cost" and np.any(data == 0))):
        sign = "positive" if name == "Cost" else "nonnegative"
        raise ValueError(f"Supply one finite {sign} value per edge for {name}")
    return data.astype(float)


def _closeness(value, costs, direction):
    arcs, ids = value.arcs()
    if direction == "incloseness":
        arcs = arcs[:, ::-1]
    # Distances use the least-cost edge among parallel arcs.
    order = np.lexsort((costs[ids], arcs[:, 1], arcs[:, 0]))
    arcs, data = arcs[order], costs[ids[order]]
    mask = np.r_[True, np.any(arcs[1:] != arcs[:-1], axis=1)] if len(arcs) else np.empty(0, bool)
    matrix = sparse.csr_matrix((data[mask], arcs[mask].T), shape=(value.count, value.count))
    score = np.zeros(value.count)
    for source in range(value.count):
        distance = csgraph.dijkstra(matrix, indices=source)
        finite = np.isfinite(distance)
        total = distance[finite].sum()
        if total > 0:
            fraction = (np.count_nonzero(finite) - 1) / (value.count - 1)
            score[source] = fraction**2 / total
    return score


def _betweenness(value, costs):
    n = value.count
    links = _arclists(value)
    score = np.zeros(n)
    for source in range(n):
        parents = [[] for _ in range(n)]
        frequency = [0] * n
        frequency[source] = 1
        distance = np.full(n, np.inf)
        distance[source] = 0
        stack, queue = [], [(0.0, source)]
        while queue:
            dist, node = heappop(queue)
            if dist > distance[node]:
                continue
            stack.append(node)
            for target, edge in links[node]:
                candidate = dist + costs[edge]
                if candidate < distance[target]:
                    distance[target] = candidate
                    frequency[target] = frequency[node]
                    parents[target] = [node]
                    heappush(queue, (candidate, target))
                elif candidate == distance[target]:
                    frequency[target] += frequency[node]
                    parents[target].append(node)
        dependency = np.zeros(n)
        for node in reversed(stack):
            for parent in parents[node]:
                dependency[parent] += (frequency[parent] / frequency[node]) * (1 + dependency[node])
            if node != source:
                score[node] += dependency[node]
    return score if value.directed else score / 2


def _power(start, action, tolerance, iterations):
    for _ in range(iterations):
        next_value = action(start)
        magnitude = np.sum(next_value)
        if not magnitude:
            return np.zeros_like(start)
        next_value /= magnitude
        difference = np.max(np.abs(next_value - start))
        start = next_value
        if difference <= tolerance:
            break
    return start


def _spectral(value, weights, kind, follow, tolerance, iterations):
    n = value.count
    if n == 0:
        return np.empty(0)
    arcs, ids = value.arcs()
    matrix = sparse.csr_matrix((weights[ids], arcs.T), shape=(n, n))
    matrix.eliminate_zeros()
    start = np.full(n, 1/n)
    if kind == "pagerank":
        strength = np.asarray(matrix.sum(axis=1)).ravel()
        inverse = np.divide(1, strength, out=np.zeros(n), where=strength > 0)
        transition = (sparse.diags(inverse) @ matrix).T.tocsr()

        def walk(scores):
            return follow * (transition @ scores) + ((1 - follow) + follow * scores[strength == 0].sum()) / n

        return _power(start, walk, tolerance, iterations)
    if kind in ("hubs", "authorities"):
        if matrix.nnz:
            matrix.data /= matrix.data.max()
        a, b = (matrix, matrix.T) if kind == "hubs" else (matrix.T, matrix)
        return _power(start, lambda scores: a @ (b @ scores), tolerance, iterations)
    _, comps = csgraph.connected_components(matrix, directed=False)
    scores = np.zeros(n)
    for group in np.unique(comps):
        ids = np.flatnonzero(comps == group)
        block = matrix[ids][:, ids]
        shift = float(np.max(np.asarray(block.sum(axis=1)), initial=0))
        fraction = len(ids) / n
        if shift > 0:
            s = np.full(len(ids), 1/len(ids))
            local = _power(s, lambda scores: block @ scores + shift*scores, tolerance, iterations)
            scores[ids] = local * fraction
        else:
            scores[ids] = 1/n
    return scores


def centrality(g, type, *args, Cost=None, Importance=None, FollowProbability=.85, Tolerance=1e-4,
               MaxIterations=100):
    """Compute a graph centrality using optional edge costs or priorities.

    Supports degree, in/outdegree, closeness, in/outcloseness, betweenness,
    pagerank, eigenvector, hubs and authorities.

    Example: centrality(digraph([1, 1, 2], [2, 3, 3]), 'outdegree')
    """
    value = _graph(g)
    options = _options(args, Cost=Cost, Importance=Importance, FollowProbability=FollowProbability,
                       Tolerance=Tolerance, MaxIterations=MaxIterations)
    undirected = ("degree", "closeness", "eigenvector")
    directed = ("indegree", "outdegree", "incloseness", "outcloseness", "hubs", "authorities")
    if type not in (*undirected, *directed, "betweenness", "pagerank"):
        raise ValueError("Unknown centrality type")
    if (value.directed and type in undirected) or (not value.directed and type in directed):
        raise ValueError("The chosen centrality is unavailable for this graph direction")
    paths = ("closeness", "incloseness", "outcloseness", "betweenness")
    if type in paths:
        if options["Importance"] is not None:
            raise ValueError("Use Cost for shortest-path centrality")
        weights = _edge_values(options["Cost"], len(value.ends), "Cost", 0)
        if type == "betweenness":
            scores = _betweenness(value, weights)
        else:
            scores = _closeness(value, weights, type)
    else:
        if options["Cost"] is not None:
            raise ValueError("Use Importance for edge-weighted centrality")
        weights = _edge_values(options["Importance"], len(value.ends), "Importance", 0)
        if type in ("degree", "indegree", "outdegree"):
            ends = value.ends.ravel() if type == "degree" else value.ends[:, int(type == "indegree")]
            scores = np.bincount(ends, weights=np.repeat(weights, 2) if type == "degree" else weights,
                                 minlength=value.count)
        else:
            follow, tol = float(options["FollowProbability"]), float(options["Tolerance"])
            count = _integer(options["MaxIterations"], 1, "MaxIterations")
            if not 0 <= follow <= 1 or not np.isfinite(tol) or not tol > 0:
                raise ValueError("FollowProbability must lie in [0,1] and Tolerance must be positive")
            scores = _spectral(value, weights, type, follow, tol, count)
    return scores.reshape(-1, 1)
