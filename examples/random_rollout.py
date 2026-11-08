"""Run a random policy on the patrol env and save the rollout as a GIF.

    uv run python examples/random_rollout.py --graph grid --rows 4 --cols 4
    uv run python examples/random_rollout.py --graph cycle --n 10
"""

from __future__ import annotations

import argparse

import imageio.v2 as imageio

from ai_patrolling.env import PatrolEnv
from ai_patrolling.graphs import make_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default="grid", choices=["cycle", "grid", "star", "random"])
    parser.add_argument("--n", type=int, default=10, help="node count (cycle/star/random)")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="rollout.gif")
    args = parser.parse_args()

    if args.graph == "grid":
        graph = make_graph("grid", rows=args.rows, cols=args.cols)
    elif args.graph == "random":
        graph = make_graph("random", n=args.n, seed=args.seed)
    else:
        graph = make_graph(args.graph, n=args.n)

    env = PatrolEnv(graph, max_steps=args.steps, render_mode="rgb_array")
    obs, info = env.reset(seed=args.seed)

    frames = [env.render()]
    total_reward = 0.0
    for _ in range(args.steps):
        mask = info["action_mask"]
        valid_actions = mask.nonzero()[0]
        action = env.np_random.choice(valid_actions)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        frames.append(env.render())
        if terminated or truncated:
            break

    env.close()
    imageio.mimsave(args.out, frames, fps=env.metadata["render_fps"])
    print(f"saved {len(frames)} frames to {args.out}")
    print(f"total reward: {total_reward:.2f}, final mean idleness: {info['mean_idleness']:.2f}")


if __name__ == "__main__":
    main()
