"""Matplotlib drawing for a single frame of the patrol environment.

Kept separate from env.py so the env itself stays readable: `draw()` just
takes plain data (graph, agent position, idleness vector) and paints it
onto an existing Axes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def draw(ax, graph: nx.Graph, agent_node: int, idleness: np.ndarray, time: float, cmap_name: str = "YlOrRd"):
    """Draw the graph with nodes colored by idleness and the agent ringed in blue."""
    ax.clear()
    pos = nx.get_node_attributes(graph, "pos")

    scale = max(float(idleness.max()), 1.0)
    norm = np.clip(idleness / scale, 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    node_colors = [cmap(v) for v in norm]

    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#999999", width=1.5)
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8, font_color="black")
    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_color=node_colors, node_size=500,
        edgecolors="black", linewidths=1.0,
    )

    agent_xy = pos[agent_node]
    ax.scatter(
        [agent_xy[0]], [agent_xy[1]], s=900, facecolors="none",
        edgecolors="#1f6feb", linewidths=2.5, zorder=5,
    )

    ax.set_title(
        f"t={time:.1f}  mean idleness={idleness.mean():.2f}  max idleness={idleness.max():.2f}",
        fontsize=10,
    )
    ax.set_aspect("equal")
    ax.axis("off")
