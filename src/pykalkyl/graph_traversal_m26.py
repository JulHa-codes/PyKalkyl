"""Graph traversal, connected components and acyclic ordering."""

from collections import deque
from heapq import heapify, heappop, heappush

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from .array_tools import _entries
from .graph_model_m26 import _graph, _is_text, _subgraph
from .statistical_learning import _outputs


def _options(args, **options):
    if len(args) % 2:
        raise TypeError("Graph options require name-value pairs")
    seen = set()
    for name, value in zip(args[::2], args[1::2]):
        if not isinstance(name, str) or name not in options or name in seen:
            raise ValueError(f"Unknown or repeated graph option {name!r}")
        options[name] = value
        seen.add(name)
    return options


def _arclists(g):
    arcs, ids = g.arcs()
    lists = [[] for _ in range(g.count)]
    for (s, t), i in zip(arcs, ids):
        lists[s].append((int(t), int(i)))
    for row in lists:
        row.sort()
    return lists


def _roots(n, first=None):
    if first is not None:
        yield first
    yield from (i for i in range(n) if i != first)


_NODE_EVENTS = ("startnode", "discovernode", "finishnode")
_EDGE_EVENTS = ("edgetonew", "edgetodiscovered", "edgetofinished")


def _search(g, s, events, restart, depth_first, nargout):
    g = _graph(g)
    s_id = g.node_id(s)
    if not isinstance(restart, (bool, np.bool_)):
        raise ValueError("Restart must be a scalar logical")
    by_name = _is_text(s)
    valid = _NODE_EVENTS + _EDGE_EVENTS
    flags = tuple(_entries(events, "Events"))
    if flags == ("allevents",):
        flags = valid
    if not flags or any(flag not in valid for flag in flags):
        raise ValueError("Unknown graph traversal event")
    if len(flags) != 1 or flags[0] not in _EDGE_EVENTS:
        if nargout != 1:
            raise ValueError("A second output is supported for a single edge event")
    elif nargout not in (1, 2):
        raise ValueError("Edge events return one or two outputs")

    links = _arclists(g)
    state = np.zeros(g.count, dtype=np.uint8)
    seen_edges = np.zeros(len(g.ends), dtype=bool) if not g.directed else None
    log = []

    def record(event, node, target=-1, edge=-1):
        if event in flags:
            log.append((event, node, target, edge))

    def advance(node, target, edge):
        if seen_edges is not None:
            if seen_edges[edge]:
                return False
            seen_edges[edge] = True
        record(_EDGE_EVENTS[state[target]], node, target, edge)
        if state[target] == 0:
            record("discovernode", target)
            state[target] = 1
            return True
        return False

    for root in (_roots(g.count, s_id) if restart else (s_id,)):
        if state[root] != 0:
            continue
        record("startnode", root)
        record("discovernode", root)
        state[root] = 1
        if depth_first:
            frames = [(root, iter(links[root]))]
            while frames:
                node, edges = frames[-1]
                pair = next(edges, None)
                if pair is None:
                    frames.pop()
                    state[node] = 2
                    record("finishnode", node)
                elif advance(node, *pair):
                    target, _ = pair
                    frames.append((target, iter(links[target])))
        else:
            queue = deque([root])
            while queue:
                node = queue.popleft()
                for target, edge in links[node]:
                    if advance(node, target, edge):
                        queue.append(target)
                state[node] = 2
                record("finishnode", node)

    if len(flags) == 1 and flags[0] in _NODE_EVENTS:
        nodes = np.array([entry[1] for entry in log], dtype=np.intp)
        return g.labels(nodes, by_name=by_name)
    if len(flags) == 1:
        pairs = np.array([(node, target) for _, node, target, _ in log], dtype=np.intp).reshape(-1, 2)
        indices = np.array([edge + 1 for _, _, _, edge in log], dtype=np.intp)
        return _outputs(nargout, g.labels(pairs, by_name=by_name), indices)
    # Column-oriented, JSON-compatible equivalents of the event table fields.
    rows = {"Event": [], "Node": [], "Edge": [], "EdgeIndex": []}
    for event, node, target, edge in log:
        rows["Event"].append(event)
        if target == -1:
            rows["Node"].append(g.names[node] if by_name else node + 1)
            rows["Edge"].append(None)
            rows["EdgeIndex"].append(None)
        else:
            rows["Node"].append(None)
            rows["Edge"].append([g.names[node], g.names[target]] if by_name else [node + 1, target + 1])
            rows["EdgeIndex"].append(edge + 1)
    return rows


def bfsearch(g, s, events="discovernode", *args, Restart=False, nargout=1):
    """Traverse a graph breadth first, returning visited nodes or selected events.

    Use 'allevents' or a list of event names for event columns, and Restart=True
    to continue in other components. A single edge event can return edge IDs.

    Example: bfsearch(graph([1, 1, 2], [2, 3, 4]), 1)
    """
    if isinstance(events, str) and events == "Restart":
        args, events = (events, *args), "discovernode"
    options = _options(args, Restart=Restart)
    return _search(g, s, events, options["Restart"], False, nargout)


def dfsearch(g, s, events="discovernode", *args, Restart=False, nargout=1):
    """Traverse a graph depth first with the event and restart options of bfsearch.

    Example: dfsearch(digraph([1, 1, 2], [2, 3, 4]), 1, 'edgetonew', nargout=2)
    """
    if isinstance(events, str) and events == "Restart":
        args, events = (events, *args), "discovernode"
    options = _options(args, Restart=Restart)
    return _search(g, s, events, options["Restart"], True, nargout)


def _topological(g, stable):
    links = _arclists(g)
    if stable:
        indegree = np.bincount(g.ends[:, 1], minlength=g.count)
        active = np.flatnonzero(indegree == 0).tolist()
        heapify(active)
        order = []
        while active:
            node = heappop(active)
            order.append(node)
            for child, _ in links[node]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    heappush(active, child)
        return np.array(order, dtype=np.intp) if len(order) == g.count else None
    states = np.zeros(g.count, dtype=np.uint8)
    finished = []
    for root in range(g.count):
        if states[root]:
            continue
        states[root] = 1
        frames = [(root, iter(links[root]))]
        while frames:
            node, edges = frames[-1]
            pair = next(edges, None)
            if pair is None:
                frames.pop()
                states[node] = 2
                finished.append(node)
                continue
            target, _ = pair
            if states[target] == 1:
                return None
            if states[target] == 0:
                states[target] = 1
                frames.append((target, iter(links[target])))
    return np.array(finished[::-1], dtype=np.intp)


def toposort(g, *args, Order="fast", nargout=1):
    """Topologically sort a digraph using DFS or the smallest available 1-based IDs.

    Use Order='stable' for smallest-ID ordering. Optionally return the reordered graph.

    Example: toposort(digraph([1, 1, 2], [2, 3, 4]), Order='stable', nargout=2)
    """
    options = _options(args, Order=Order)
    if options["Order"] not in {"fast", "stable"}:
        raise ValueError("Use 'fast' or 'stable' topological ordering")
    g = _graph(g, directed=True)
    sorted_ids = _topological(g, options["Order"] == "stable")
    if sorted_ids is None:
        raise ValueError("Topological ordering requires an acyclic directed graph")
    if nargout == 1:
        return sorted_ids + 1
    return _outputs(nargout, sorted_ids + 1, _subgraph(g, sorted_ids).value())


def isdag(g):
    """Test whether a directed graph has no directed cycles.

    Example: isdag(digraph([1, 2, 3], [2, 1, 4]))
    """
    return _topological(_graph(g, directed=True), False) is not None


class _Components:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, item):
        while item != self.parent[item]:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, a, b):
        u, v = self.find(a), self.find(b)
        if u == v:
            return False
        if self.size[u] < self.size[v]:
            u, v = v, u
        self.parent[v] = u
        self.size[u] += self.size[v]
        return True


def hascycles(g):
    """Test a directed or undirected graph for cycles, including self-loops.

    Two parallel undirected edges also form a cycle.

    Example: hascycles(graph([1, 2, 3], [2, 3, 1]))
    """
    g = _graph(g)
    if g.directed:
        return _topological(g, False) is None
    components = _Components(g.count)
    return any(not components.join(a, b) for a, b in g.ends)


def conncomp(g, *args, Type="strong", OutputForm="vector", nargout=1):
    """Label graph components, or return their node lists and optional sizes.

    Directed components default to strong. Type='weak' ignores direction.

    Example: conncomp(digraph([1, 2, 3], [2, 1, 4], [], 5), Type='weak', nargout=2)
    """
    options = _options(args, Type=Type, OutputForm=OutputForm)
    method, output = options["Type"], options["OutputForm"]
    if method not in {"weak", "strong"} or output not in {"vector", "cell"}:
        raise ValueError("Use weak or strong connectivity and vector or cell output")
    g = _graph(g)
    a, b = g.ends.T
    matrix = sparse.csr_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(g.count, g.count))
    count, labels = csgraph.connected_components(matrix, directed=g.directed, connection=method)
    if g.directed and method == "strong":
        # SciPy labels SCCs in reverse topological order; number them in topological order.
        labels = count - 1 - labels
    sizes = np.bincount(labels, minlength=count)
    if output == "cell":
        order = np.argsort(labels, kind="stable") + 1
        groups = list(np.split(order, np.cumsum(sizes)[:-1])) if count else []
    else:
        groups = labels + 1
    return _outputs(nargout, groups, sizes)
