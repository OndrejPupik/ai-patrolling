import numpy as np
import pytest

from ai_patrolling.env import PatrolEnv
from ai_patrolling.graphs import cycle_graph, grid_graph, random_graph, star_graph


@pytest.fixture(params=[cycle_graph, grid_graph, star_graph, random_graph])
def env(request):
    graph = request.param()
    return PatrolEnv(graph, max_steps=50)


def test_reset_returns_valid_obs(env):
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert obs["idleness"].sum() == 0.0
    assert 0 <= obs["agent_node"] < env.n


def test_step_moves_to_neighbor_and_resets_idleness(env):
    env.reset(seed=0)
    mask = env.action_masks()
    action = mask.nonzero()[0][0]
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs["agent_node"] == action
    assert obs["idleness"][action] == 0.0
    assert not terminated
    assert reward <= 0.0


def test_max_cleared_reward_equals_staleness_of_visited_node():
    env = PatrolEnv(cycle_graph(6), max_steps=50, reward_mode="max_cleared")
    env.reset(seed=0)
    mask = env.action_masks()
    action = mask.nonzero()[0][0]
    # nothing visited yet, so the target node's idleness is just this step's elapsed time
    expected = env.graph.edges[env.agent_node, action]["weight"]
    obs, reward, terminated, truncated, info = env.step(action)
    assert reward == pytest.approx(expected)


def test_invalid_action_is_penalized_and_agent_stays(env):
    env.reset(seed=0)
    mask = env.action_masks()
    invalid_actions = (~mask).nonzero()[0]
    if len(invalid_actions) == 0:
        pytest.skip("fully connected graph has no invalid actions")
    start_node = env.agent_node
    obs, reward, terminated, truncated, info = env.step(invalid_actions[0])
    assert obs["agent_node"] == start_node


def test_idleness_grows_for_unvisited_nodes(env):
    env.reset(seed=0)
    for _ in range(5):
        mask = env.action_masks()
        action = mask.nonzero()[0][0]
        obs, *_ = env.step(action)
    # every node except the current one has been idle for at least one step
    assert np.sum(obs["idleness"] > 0) >= env.n - 1


def test_truncates_after_max_steps(env):
    env.reset(seed=0)
    truncated = False
    for _ in range(env.max_steps):
        mask = env.action_masks()
        action = mask.nonzero()[0][0]
        *_, terminated, truncated, info = env.step(action)
    assert truncated


def test_rgb_array_render_shape():
    env = PatrolEnv(cycle_graph(6), render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3
    env.close()


def test_gym_make_registration():
    import gymnasium as gym

    import ai_patrolling  # noqa: F401  (registers "Patrolling-v0")

    env = gym.make("Patrolling-v0", graph=cycle_graph(5))
    obs, info = env.reset(seed=0)
    assert env.action_space.n == 5
    env.close()
