"""The patrolling Gymnasium environment.

Problem setup (standard graph-idleness formulation, see Machado et al. 2002
and the Portugal & Rocha patrolling survey): an agent walks a graph, one
node at a time. Every node has an "idleness" counter -- how much time has
passed since it was last visited. Idleness grows everywhere while the agent
is elsewhere, and resets to zero on the node the agent currently occupies.
The agent's job is to keep idleness low everywhere, i.e. revisit nodes
regularly instead of camping on a few.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from ai_patrolling.rendering import draw


REWARD_MODES = ("mean", "max_cleared")


class PatrolEnv(gym.Env):
    """
    reward_mode:
      "mean"        -- reward = -mean(idleness) each step. Optimizes average
                        staleness across the graph; doesn't directly care
                        which node is worst.
      "max_cleared" -- reward = the idleness value just cleared (how stale
                        the node you moved to was, right before resetting
                        it to 0). Directly rewards visiting whatever node
                        has been neglected longest, which is what actually
                        drives down *max* idleness; also much less sparse
                        than reward = -max(idleness) would be, since it's
                        tied to the action just taken instead of whichever
                        node happens to be worst right now.
    Both modes still apply the -1 invalid-move penalty.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        graph: nx.Graph,
        max_steps: int = 200,
        start_node: int | None = None,
        render_mode: str | None = None,
        reward_mode: str = "mean",
    ):
        assert set(graph.nodes) == set(range(graph.number_of_nodes())), (
            "graph nodes must be labeled 0..N-1 (see ai_patrolling.graphs builders)"
        )
        assert reward_mode in REWARD_MODES, f"reward_mode must be one of {REWARD_MODES}"
        self.graph = graph
        self.n = graph.number_of_nodes()
        self.max_steps = max_steps
        self.start_node = start_node
        self.render_mode = render_mode
        self.reward_mode = reward_mode

        self._neighbors = [sorted(graph.neighbors(i)) for i in range(self.n)]

        self.action_space = spaces.Discrete(self.n)
        self.observation_space = spaces.Dict(
            {
                "agent_node": spaces.Discrete(self.n),
                "idleness": spaces.Box(low=0.0, high=np.inf, shape=(self.n,), dtype=np.float32),
            }
        )

        self._fig = None
        self._ax = None

    def _valid_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.n, dtype=bool)
        mask[self._neighbors[self.agent_node]] = True
        return mask

    # sb3-contrib's MaskablePPO looks for this method by this exact name.
    def action_masks(self) -> np.ndarray:
        return self._valid_action_mask()

    def _get_obs(self) -> dict:
        return {"agent_node": self.agent_node, "idleness": self.idleness.copy()}

    def _get_info(self) -> dict:
        return {
            "mean_idleness": float(self.idleness.mean()),
            "max_idleness": float(self.idleness.max()),
            "time": self.time,
            "action_mask": self._valid_action_mask(),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_node = (
            self.start_node if self.start_node is not None else int(self.np_random.integers(self.n))
        )
        self.idleness = np.zeros(self.n, dtype=np.float32)
        self.time = 0.0
        self.steps = 0

        if self.render_mode == "human":
            self._render_frame()
        return self._get_obs(), self._get_info()

    def step(self, action: int):
        action = int(action)
        neighbors = self._neighbors[self.agent_node]

        moved = action in neighbors
        if moved:
            elapsed = self.graph.edges[self.agent_node, action]["weight"]
            self.agent_node = action
            invalid_penalty = 0.0
        else:
            # Invalid move: stay put, lose a bit of time, take a penalty.
            elapsed = 1.0
            invalid_penalty = -1.0

        self.idleness += elapsed
        self.time += elapsed
        # Staleness of the arrived-at node right before it resets -- 0 if we
        # didn't actually move anywhere (invalid action).
        cleared_idleness = float(self.idleness[self.agent_node]) if moved else 0.0
        self.idleness[self.agent_node] = 0.0
        self.steps += 1

        if self.reward_mode == "mean":
            reward = -float(self.idleness.mean()) + invalid_penalty
        else:  # "max_cleared"
            reward = cleared_idleness + invalid_penalty
        terminated = False
        truncated = self.steps >= self.max_steps

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()
        return None

    def _render_frame(self):
        import matplotlib.pyplot as plt

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(6, 6))
            if self.render_mode == "human":
                plt.ion()

        draw(self._ax, self.graph, self.agent_node, self.idleness, self.time)

        if self.render_mode == "human":
            self._fig.canvas.draw()
            self._fig.canvas.flush_events()
            plt.pause(0.001)
            return None

        self._fig.canvas.draw()
        buf = np.asarray(self._fig.canvas.buffer_rgba())
        return buf[:, :, :3].copy()

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
            self._fig = None
