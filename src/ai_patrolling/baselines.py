"""Non-learned baseline policies, for comparison against trained agents.

`CyclicPolicy` follows a fixed closed tour of the graph forever. For a
single patrolling agent this is close to optimal for minimizing *max*
idleness: every node is revisited at most once per lap, so no node's
idleness can exceed the lap's total travel time. Nothing here learns from
the environment -- it's computed once from the graph itself.
"""

from __future__ import annotations

import networkx as nx


def build_patrol_route(graph: nx.Graph) -> list[int]:
    """A closed walk (list of node ids) that visits every node at least once.

    Built from networkx's TSP approximation, which also handles graphs
    that aren't fully connected pairwise (e.g. a star or grid) by routing
    through intermediate nodes as needed -- every consecutive pair in the
    result is a real edge in `graph`, so this is a sequence of legal moves.
    """
    tour = nx.approximation.traveling_salesman_problem(graph, weight="weight", cycle=True)
    assert tour[0] == tour[-1], "expected a closed tour"
    assert all(graph.has_edge(u, v) for u, v in zip(tour, tour[1:])), (
        "TSP approximation returned a non-edge; graph may not be connected"
    )
    return tour[:-1]  # drop the duplicated closing node; looping wraps around


class CyclicPolicy:
    """Steps through a fixed route in order, looping forever.

    Stateless w.r.t. the observation -- it assumes the environment was
    reset with `start_node=route[0]` so the policy's position in the route
    always matches the agent's actual node.
    """

    def __init__(self, graph: nx.Graph):
        self.route = build_patrol_route(graph)

    def reset(self):
        self._i = 0

    def act(self) -> int:
        self._i = (self._i + 1) % len(self.route)
        return self.route[self._i]
