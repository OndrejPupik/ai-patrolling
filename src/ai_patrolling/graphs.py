"""Graph builders for patrolling environments.

Every builder returns a `networkx.Graph` where each node has a `pos`
attribute (x, y) used for layout/rendering, and each edge has a `weight`
attribute (travel cost/time). The patrol environment is agnostic to how
the graph was built -- it only needs these two attributes.
"""

from __future__ import annotations

import math

import networkx as nx


def _set_weights_from_pos(graph: nx.Graph) -> nx.Graph:
    """Set edge weight = Euclidean distance between endpoint positions."""
    for u, v in graph.edges:
        (x1, y1) = graph.nodes[u]["pos"]
        (x2, y2) = graph.nodes[v]["pos"]
        graph.edges[u, v]["weight"] = math.dist((x1, y1), (x2, y2))
    return graph


def cycle_graph(n: int = 8) -> nx.Graph:
    """n nodes arranged evenly on a circle, each connected to its neighbors."""
    graph = nx.cycle_graph(n)
    for i in range(n):
        angle = 2 * math.pi * i / n
        graph.nodes[i]["pos"] = (math.cos(angle), math.sin(angle))
    return _set_weights_from_pos(graph)


def grid_graph(rows: int = 4, cols: int = 4) -> nx.Graph:
    """Rectangular grid, 4-connected, nodes relabeled to plain ints."""
    graph = nx.grid_2d_graph(rows, cols)
    for (r, c) in graph.nodes:
        graph.nodes[(r, c)]["pos"] = (float(c), float(r))
    graph = nx.convert_node_labels_to_integers(graph, label_attribute="rc")
    return _set_weights_from_pos(graph)


def star_graph(n: int = 8) -> nx.Graph:
    """One hub node connected to n spokes arranged around it."""
    graph = nx.star_graph(n)
    graph.nodes[0]["pos"] = (0.0, 0.0)
    for i in range(1, n + 1):
        angle = 2 * math.pi * (i - 1) / n
        graph.nodes[i]["pos"] = (math.cos(angle), math.sin(angle))
    return _set_weights_from_pos(graph)


def random_graph(n: int = 12, radius: float = 0.35, seed: int | None = None) -> nx.Graph:
    """Random geometric graph: nodes scattered in [0,1]^2, edges within `radius`.

    Retries with a growing radius until the graph is connected, since a
    disconnected graph has nodes the agent can never reach.
    """
    r = radius
    for _ in range(20):
        graph = nx.random_geometric_graph(n, r, seed=seed)
        if nx.is_connected(graph):
            return _set_weights_from_pos(graph)
        r *= 1.2
    raise RuntimeError("could not build a connected random graph; try a larger radius")


BUILDERS = {
    "cycle": cycle_graph,
    "grid": grid_graph,
    "star": star_graph,
    "random": random_graph,
}


def make_graph(kind: str, **kwargs) -> nx.Graph:
    """Dispatch to one of the named builders above."""
    if kind not in BUILDERS:
        raise ValueError(f"unknown graph kind {kind!r}, choose from {list(BUILDERS)}")
    return BUILDERS[kind](**kwargs)
