"""Core graph commands introduced in M26."""

from .graph_model_m26 import (
    addnode, addedge, adjacency, degree, digraph, graph, graph_neighbors, incidence,
    indegree, is_graph_model, numedges, numnodes, outdegree, predecessors, rmedge,
    subgraph, successors,
)
from .graph_paths_m26 import distances, minspantree, shortestpath, shortestpathtree
from .graph_traversal_m26 import bfsearch, conncomp, dfsearch, hascycles, isdag, toposort


def numeric_graphs_m26_groups():
    return {
        "Graphs and networks": (
            graph, digraph, numnodes, numedges, adjacency, incidence, degree, indegree, outdegree,
            predecessors, successors, bfsearch, dfsearch, conncomp, distances, shortestpath,
            shortestpathtree, minspantree, toposort, isdag, hascycles, subgraph, addedge, addnode, rmedge,
        ),
    }
