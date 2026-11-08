import pytest

from ai_patrolling.baselines import CyclicPolicy, build_patrol_route
from ai_patrolling.env import PatrolEnv
from ai_patrolling.graphs import cycle_graph, grid_graph, random_graph, star_graph


@pytest.fixture(params=[cycle_graph, grid_graph, star_graph, random_graph])
def graph(request):
    return request.param()


def test_route_covers_every_node_via_real_edges(graph):
    route = build_patrol_route(graph)
    assert set(route) == set(graph.nodes)
    loop = route[1:] + route[:1]
    for u, v in zip(route, loop):
        assert graph.has_edge(u, v)


def test_cyclic_policy_bounds_max_idleness_by_tour_length(graph):
    policy = CyclicPolicy(graph)
    policy.reset()
    route = policy.route
    tour_length = sum(
        graph.edges[u, v]["weight"] for u, v in zip(route, route[1:] + route[:1])
    )

    env = PatrolEnv(graph, max_steps=10 * len(route), start_node=route[0])
    obs, info = env.reset(seed=0)
    max_seen = 0.0
    for _ in range(env.max_steps):
        obs, reward, terminated, truncated, info = env.step(policy.act())
        max_seen = max(max_seen, info["max_idleness"])
    env.close()

    # a small numerical slack for float accumulation over many steps
    assert max_seen <= tour_length + 1e-6
