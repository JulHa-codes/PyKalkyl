"""Simple graph path and cycle enumeration and block-cut decompositions."""

from collections import deque
from itertools import islice

import numpy as np

from .catalog import _integer
from .container_types_m26 import CellArray
from .graph_model_m26 import _graph, _is_text, _model
from .graph_restructure_m27 import _strong
from .graph_traversal_m26 import _Components, _arclists, _options
from .statistical_learning import _outputs


def _walks(links, source, target, low, high, cycle, directed):
    """Generate simple paths without recursion or duplicate undirected cycles."""
    if source == target and not cycle:
        if low == 0:
            yield (source,), ()
        return
    if high == 0:
        return
    nodes, edges = [source], []
    visited = {source}
    frames = [iter(links[source])]
    while frames:
        candidate = next(frames[-1], None)
        if candidate is None:
            frames.pop()
            visited.remove(nodes.pop())
            if edges:
                edges.pop()
            continue
        next_node, edge = candidate
        length = len(edges) + 1
        if next_node == target:
            if length < low:
                continue
            if cycle and not directed and edges and edges[0] >= edge:
                continue
            yield tuple(nodes if cycle else [*nodes, target]), (*edges, edge)
        elif length < high and next_node not in visited and (not cycle or next_node >= source):
            nodes.append(next_node)
            edges.append(edge)
            visited.add(next_node)
            frames.append(iter(links[next_node]))


def _limits(low, high, count, max_length, cycle=False):
    low = _integer(low, int(cycle), "Minimum length")
    high = max_length if high == np.inf else min(_integer(high, int(cycle), "Maximum length"), max_length)
    count = None if count == np.inf else _integer(count, 0, "Maximum count")
    return low, high, count


def _path_result(value, rows, by_name, nargout):
    count = len(rows)
    paths = CellArray((count, 1), (value.labels(np.asarray(nodes, dtype=np.intp), by_name=by_name)
                                  for nodes, _ in rows))
    edge_ids = CellArray((count, 1), (np.asarray(edges, dtype=np.intp) + 1 for _, edges in rows))
    return _outputs(nargout, paths, edge_ids)


def allpaths(g, s, t, *args, MinPathLength=0, MaxPathLength=np.inf, MaxNumPaths=np.inf, nargout=1):
    """List all simple paths between two graph nodes, optionally with edge IDs.

    MinPathLength, MaxPathLength and MaxNumPaths limit the enumeration.

    Example: allpaths(digraph([1, 1, 2], [2, 3, 3]), 1, 3, nargout=2)
    """
    value = _graph(g)
    options = _options(args, MinPathLength=MinPathLength, MaxPathLength=MaxPathLength, MaxNumPaths=MaxNumPaths)
    low, high, count = _limits(options["MinPathLength"], options["MaxPathLength"], options["MaxNumPaths"],
                               value.count - 1)
    links = _arclists(value)
    source, target = value.node_id(s), value.node_id(t)
    rows = list(islice(_walks(links, source, target, low, high, False, value.directed), count))
    return _path_result(value, rows, _is_text(s) or _is_text(t), nargout)


def allcycles(g, *args, MinCycleLength=1, MaxCycleLength=np.inf, MaxNumCycles=np.inf, nargout=1):
    """List elementary directed or undirected cycles, including loops and parallel-edge cycles.

    MinCycleLength, MaxCycleLength and MaxNumCycles bound the returned cycles.

    Example: allcycles(graph([1, 1, 2], [2, 3, 3]), nargout=2)
    """
    value = _graph(g)
    options = _options(args, MinCycleLength=MinCycleLength, MaxCycleLength=MaxCycleLength,
                       MaxNumCycles=MaxNumCycles)
    low, high, count = _limits(options["MinCycleLength"], options["MaxCycleLength"], options["MaxNumCycles"],
                               value.count, cycle=True)
    if value.directed:
        labels, _ = _strong(value)
        links = [[(target, edge) for target, edge in arcs if labels[source] == labels[target]]
                 for source, arcs in enumerate(_arclists(value))]
    else:
        blocks, _ = _blocks(value)
        eligible = np.zeros(len(value.ends), dtype=bool)
        for ids in blocks:
            if len(ids) > 1 or (ids and value.ends[ids[0], 0] == value.ends[ids[0], 1]):
                eligible[ids] = True
        links = [[(target, edge) for target, edge in arcs if eligible[edge]] for arcs in _arclists(value)]
    rows = (row for source in range(value.count)
            for row in _walks(links, source, source, low, high, True, value.directed))
    return _path_result(value, list(islice(rows, count)), False, nargout)


def cyclebasis(g, *, nargout=1):
    """Return a fundamental cycle basis of an undirected graph and optional edge IDs.

    Example: cyclebasis(graph([1, 1, 2, 3], [2, 3, 3, 4]), nargout=2)
    """
    value = _graph(g, directed=False)
    forest = _Components(value.count)
    branches = [[] for _ in range(value.count)]
    chords = []
    for edge, (a, b) in enumerate(value.ends):
        if forest.join(a, b):
            branches[a].append((b, edge))
            branches[b].append((a, edge))
        else:
            chords.append(edge)
    result = []
    for edge in chords:
        source, target = value.ends[edge]
        queue = deque([source])
        previous = {source: (source, -1)}
        while target not in previous:
            current = queue.popleft()
            for node, tree_edge in branches[current]:
                if node not in previous:
                    previous[node] = current, tree_edge
                    queue.append(node)
        nodes, edges = [target], []
        while nodes[-1] != source:
            parent, tree_edge = previous[nodes[-1]]
            nodes.append(parent)
            edges.append(tree_edge)
        result.append((nodes[::-1], [*edges[::-1], edge]))
    return _path_result(value, result, False, nargout)


def _blocks(value):
    links = _arclists(value)
    discover = np.full(value.count, -1, dtype=np.intp)
    low = discover.copy()
    cut = np.zeros(value.count, dtype=bool)
    parent = discover.copy()
    degree = np.zeros_like(discover)
    visited = np.zeros(len(value.ends), dtype=bool)
    blocks, stack = [], []
    clock = 0
    for root in range(value.count):
        if discover[root] >= 0:
            continue
        discover[root] = low[root] = clock
        clock += 1
        frames = [(root, -1, iter(links[root]))]
        while frames:
            node, entering, arcs = frames[-1]
            candidate = next(arcs, None)
            if candidate is None:
                frames.pop()
                prior = parent[node]
                if prior < 0:
                    cut[node] = degree[node] > 1
                    continue
                low[prior] = min(low[prior], low[node])
                if low[node] >= discover[prior]:
                    cut[prior] = cut[prior] or parent[prior] >= 0
                    edges = [stack.pop()]
                    while edges[-1] != entering:
                        edges.append(stack.pop())
                    blocks.append(sorted(edges))
            else:
                target, edge = candidate
                if visited[edge]:
                    continue
                visited[edge] = True
                if target == node:
                    blocks.append([edge])
                else:
                    stack.append(edge)
                    if discover[target] < 0:
                        parent[target] = node
                        degree[node] += 1
                        discover[target] = low[target] = clock
                        clock += 1
                        frames.append((target, edge, iter(links[target])))
                    else:
                        low[node] = min(low[node], discover[target])
    return sorted(blocks, key=lambda edges: edges[0]), np.flatnonzero(cut)


def _block_nodes(value, blocks):
    groups = [np.unique(value.ends[edges]) for edges in blocks]
    assigned = np.zeros(value.count, dtype=bool)
    assigned[value.ends.ravel()] = True
    groups.extend(np.array([node], dtype=np.intp) for node in np.flatnonzero(~assigned))
    return groups


def biconncomp(g, *args, OutputForm="vector", nargout=1):
    """Compute undirected edge biconnected components and optional cut vertices.

    Use OutputForm='cell' for node IDs in each block, including isolated nodes.

    Example: biconncomp(graph([1, 1, 2, 3], [2, 3, 3, 4]), nargout=2)
    """
    value = _graph(g, directed=False)
    form = _options(args, OutputForm=OutputForm)["OutputForm"]
    blocks, cuts = _blocks(value)
    if form == "vector":
        result = np.zeros(len(value.ends), dtype=np.intp)
        for label, edges in enumerate(blocks, start=1):
            result[edges] = label
    elif form == "cell":
        groups = _block_nodes(value, blocks)
        result = CellArray((len(groups), 1), (group + 1 for group in groups))
    else:
        raise ValueError("OutputForm must be 'vector' or 'cell'")
    return _outputs(nargout, result, cuts + 1)


def bctree(g, *, nargout=1):
    """Return the block-cut forest and optional mapping from original nodes.

    Block nodes appear first, followed by original articulation vertices.

    Example: bctree(graph([1, 1, 2, 3], [2, 3, 3, 4]), nargout=2)
    """
    value = _graph(g, directed=False)
    blocks, cuts = _blocks(value)
    groups = _block_nodes(value, blocks)
    mapping = np.zeros(value.count, dtype=np.intp)
    cut_ids = {node: i for i, node in enumerate(cuts, start=len(groups))}
    edges = []
    for block, group in enumerate(groups):
        for node in group:
            if node in cut_ids:
                edges.append((block, cut_ids[node]))
            else:
                mapping[node] = block
    for node, i in cut_ids.items():
        mapping[node] = i
    tree = _model(False, len(groups) + len(cuts), np.asarray(edges, dtype=np.intp).reshape(-1, 2))
    return _outputs(nargout, tree.value(), mapping + 1)
