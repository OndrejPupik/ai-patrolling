# ai-patrolling

A Gymnasium environment for the graph-patrolling problem, meant as the base
for an RL agent later.

## The problem

An agent walks a graph, one node at a time. Every node tracks its
**idleness**: how much time has passed since the agent last visited it.
Idleness rises everywhere while the agent is elsewhere, and drops to 0 on
whatever node it currently occupies. The agent's job is to keep idleness
low *everywhere*, which means cycling through the graph instead of
camping near a few nodes. This is the standard formulation from the
multi-robot patrolling literature (Machado et al. 2002; see the Portugal &
Rocha survey for an overview) — it's a continuing task with no natural
"done" state, so episodes are just truncated after `max_steps`.

Per step, with elapsed time `Δt` = the weight of the edge the agent moves
along:

```
idleness[i] += Δt                for every node i
idleness[agent_node] = 0         after the move
reward = -mean(idleness)         (+ a -1 penalty for an invalid move)
```

Minimizing `-reward` summed over an episode is equivalent to minimizing
average idleness over time, the most common patrolling objective.

## Layout

- `src/ai_patrolling/graphs.py` — graph builders (`cycle`, `grid`, `star`,
  `random`). Each returns a `networkx.Graph` with a `pos` attribute per
  node (for layout) and a `weight` attribute per edge (travel cost).
- `src/ai_patrolling/env.py` — `PatrolEnv`, the Gymnasium env. Also
  registered as `"Patrolling-v0"`.
- `src/ai_patrolling/rendering.py` — matplotlib drawing: nodes colored by
  idleness (pale = fresh, dark red = stale), agent marked with a blue ring.
- `examples/random_rollout.py` — runs a random policy and saves a GIF.
- `tests/test_env.py` — sanity checks (reset/step shapes, idleness growth,
  invalid-move handling, truncation, rendering, `gym.make` registration).

## Environment API

- **Action space**: `Discrete(N)` — the node id to move to next. If it
  isn't a neighbor of the current node, the agent stays put and takes a
  small penalty instead of moving (no illegal state transitions). Valid
  neighbors are exposed via `env.action_masks()` / `info["action_mask"]`
  for use with action-masked algorithms (e.g. sb3-contrib's MaskablePPO).
- **Observation space**: `Dict({"agent_node": Discrete(N), "idleness":
  Box(0, inf, (N,))})`.
- **Reward**: `-mean(idleness)` per step, so an episode's cumulative
  reward is `-sum(mean idleness)`.

## Running things

```bash
uv run pytest
uv run python examples/random_rollout.py --graph grid --rows 4 --cols 4 --steps 100
```

The random-policy GIF is a baseline, not a solution — it visits nodes
without any regard for which ones are stale, so idleness grows unbounded
over a long episode. That gap is exactly what an RL policy (next step)
should close.
