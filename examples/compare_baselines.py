"""Compare the random policy against the fixed-tour CyclicPolicy baseline.

    uv run python examples/compare_baselines.py --graph grid --rows 4 --cols 4
    uv run python examples/compare_baselines.py --graph star --n 9 --out cyclic.gif
"""

from __future__ import annotations

import argparse

import imageio.v2 as imageio
import numpy as np

from ai_patrolling.baselines import CyclicPolicy
from ai_patrolling.env import PatrolEnv
from ai_patrolling.graphs import make_graph


def run_random(graph, steps, seed, render=False):
    env = PatrolEnv(graph, max_steps=steps, render_mode="rgb_array" if render else None)
    obs, info = env.reset(seed=seed)
    frames = [env.render()] if render else []
    max_idleness_seen = 0.0
    for _ in range(steps):
        mask = info["action_mask"]
        action = env.np_random.choice(mask.nonzero()[0])
        obs, reward, terminated, truncated, info = env.step(action)
        max_idleness_seen = max(max_idleness_seen, info["max_idleness"])
        if render:
            frames.append(env.render())
    env.close()
    return info["mean_idleness"], max_idleness_seen, frames


def run_cyclic(graph, steps, seed, render=False):
    policy = CyclicPolicy(graph)
    policy.reset()
    env = PatrolEnv(
        graph, max_steps=steps, start_node=policy.route[0],
        render_mode="rgb_array" if render else None,
    )
    obs, info = env.reset(seed=seed)
    frames = [env.render()] if render else []
    max_idleness_seen = 0.0
    for _ in range(steps):
        action = policy.act()
        obs, reward, terminated, truncated, info = env.step(action)
        max_idleness_seen = max(max_idleness_seen, info["max_idleness"])
        if render:
            frames.append(env.render())
    env.close()
    return info["mean_idleness"], max_idleness_seen, frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default="grid", choices=["cycle", "grid", "star", "random"])
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="if set, save the cyclic policy's rollout here as a GIF")
    args = parser.parse_args()

    if args.graph == "grid":
        graph = make_graph("grid", rows=args.rows, cols=args.cols)
    elif args.graph == "random":
        graph = make_graph("random", n=args.n, seed=args.seed)
    else:
        graph = make_graph(args.graph, n=args.n)

    render = args.out is not None
    rand_mean, rand_max, _ = run_random(graph, args.steps, args.seed, render=False)
    cyc_mean, cyc_max, cyc_frames = run_cyclic(graph, args.steps, args.seed, render=render)

    route = CyclicPolicy(graph).route
    route_loop = route[1:] + route[:1]
    route_len = sum(graph.edges[u, v]["weight"] for u, v in zip(route, route_loop))

    print(f"{'policy':<10} {'mean idleness':>14} {'max idleness':>14}")
    print(f"{'random':<10} {rand_mean:>14.2f} {rand_max:>14.2f}")
    print(f"{'cyclic':<10} {cyc_mean:>14.2f} {cyc_max:>14.2f}")
    print(f"\ncyclic tour length (upper bound on its max idleness): {route_len:.2f}")

    if render:
        imageio.mimsave(args.out, cyc_frames, fps=10)
        print(f"saved cyclic policy rollout to {args.out}")


if __name__ == "__main__":
    main()
