# Mean idleness = damage from random attackers

This note proves that **minimising mean idleness over time is the same as
minimising the expected damage done by attackers who strike at random
places and random times**. It then shows how the two rewards in
`PatrolEnv` (`reward_mode="mean_idleness"` and `reward_mode="attacker"`)
relate to that result.

Contents:

1. Setup and notation
2. Tool 1: a uniform random choice gives an average
3. Tool 2: the sawtooth identity for one node
4. Theorem 1: one random attacker
5. Theorem 2: a stream of random attackers (what the env simulates)
6. The per-step version and what the env's rewards actually compute
7. What the result says about good patrols
8. Bonus: the discount factor is also an attacker
9. Nodes whose idleness grows faster (weighted nodes)
10. Assumptions, and what happens when they fail
11. Numerical check

---

## 1. Setup and notation

- The graph has $n$ nodes. An episode runs over the time interval $[0, T]$,
  where $T$ is total elapsed time (`env.time` at the end), not the number of
  steps.
- The patroller moves along edges. A node counts as **visited** at the
  moment the patroller *arrives* on it. Travelling along an edge visits
  nothing.
- At $t = 0$ the env sets every node's idleness to 0. We treat that as a
  "virtual visit" of every node at time 0.

For one node $v$, list its visit times:

$$
0 = t_0 < t_1 < t_2 < \dots < t_m \le T,
$$

and also set $t_{m+1} = T$ (the end of the episode). The **gaps** between
consecutive times are

$$
g_k = t_{k+1} - t_k, \qquad k = 0, 1, \dots, m .
$$

The gaps cover the whole episode with no overlap, so

$$
\sum_{k=0}^{m} g_k = T .
$$

We need two functions of time for each node:

- **Idleness** $I_v(t)$: the time since the last visit.
  For $t \in [t_k, t_{k+1})$,
  $$I_v(t) = t - t_k .$$
  It starts at 0 right after a visit and grows with slope 1.

- **Time to detection** $D_v(t)$: the time from $t$ until the next visit,
  or until the end of the episode, whichever comes first.
  For $t \in [t_k, t_{k+1})$,
  $$D_v(t) = t_{k+1} - t .$$
  It starts at $g_k$ right after a visit and falls with slope 1 to 0.

The **mean idleness** at time $t$ is

$$
\bar I(t) = \frac{1}{n}\sum_{v} I_v(t).
$$

---

## 2. Tool 1: a uniform random choice gives an average

**Discrete choice.** If $V$ is one of the $n$ nodes, each with probability
$\frac1n$, then for any function $f$,

$$
\mathbb{E}[f(V)] = \sum_v P(V = v)\, f(v) = \frac{1}{n}\sum_v f(v).
$$

**Continuous choice.** If $\tau$ is a moment chosen uniformly from $[0, T]$,
then for any (integrable) function $f$,

$$
\mathbb{E}[f(\tau)] = \frac{1}{T}\int_0^T f(t)\,dt .
$$

*Why.* "Uniform on $[0,T]$" means a constant probability density $c$. Total
probability must be 1, so $\int_0^T c\,dt = cT = 1$, which gives
$c = \frac1T$. The expectation is $\int_0^T c\, f(t)\,dt$.

*Same thing as a limit of the discrete case.* Cut $[0,T]$ into $M$ slices of
width $\Delta t = T/M$, with a point $s_j$ in slice $j$. The attacker lands in
each slice with probability $\frac1M = \frac{\Delta t}{T}$, so

$$
\mathbb{E}[f(\tau)] \approx \sum_{j=1}^{M} \frac{1}{M}\, f(s_j)
= \frac{1}{T}\sum_{j=1}^{M} f(s_j)\,\Delta t
\;\xrightarrow{M\to\infty}\; \frac{1}{T}\int_0^T f(t)\,dt .
$$

The last step is the definition of the integral (a Riemann sum).
So $\frac1T \int_0^T$ is just "the average over time", in the same way that
$\frac1n\sum_v$ is "the average over nodes".

**Both at once.** If $V$ and $\tau$ are independent, the joint probability
splits into a product, and so does the average:

$$
\mathbb{E}[f(V, \tau)] = \frac{1}{n}\sum_v \frac{1}{T}\int_0^T f(v, t)\,dt .
$$

---

## 3. Tool 2: the sawtooth identity for one node

**Lemma.** For every node $v$,

$$
\int_0^T I_v(t)\,dt \;=\; \int_0^T D_v(t)\,dt \;=\; \frac12 \sum_{k=0}^{m} g_k^2 .
$$

**Proof.** Split $[0, T]$ into the gaps $[t_k, t_{k+1})$ and integrate over
one gap at a time. (The value at the single instants $t_k$ doesn't change an
integral.)

Idleness on gap $k$: substitute $s = t - t_k$, so $s$ runs from $0$ to $g_k$:

$$
\int_{t_k}^{t_{k+1}} (t - t_k)\,dt = \int_0^{g_k} s\,ds = \frac{g_k^2}{2}.
$$

Time to detection on gap $k$: substitute $s = t_{k+1} - t$, so $s$ runs from
$g_k$ down to $0$ (with $dt = -ds$, which flips the limits back):

$$
\int_{t_k}^{t_{k+1}} (t_{k+1} - t)\,dt = \int_0^{g_k} s\,ds = \frac{g_k^2}{2}.
$$

Adding up over all gaps $k = 0, \dots, m$ gives the lemma. $\blacksquare$

**Picture.** On each gap, $I_v$ is a rising ramp and $D_v$ is the same ramp
mirrored in time. Both are right triangles with base $g_k$ and height $g_k$:

```
 I_v(t)                          D_v(t)
   |      /|                       |\
   |     / |    /|                 | \      |\
   |    /  |   / |                 |  \     | \
   |   /   |  /  |                 |   \    |  \
   |__/____|_/___|___ t            |____\___|___\___ t
     t_k  t_{k+1} t_{k+2}           t_k  t_{k+1} t_{k+2}

   each tooth has area g_k^2 / 2 in both pictures
```

**Note on the ends of the episode.** Because idleness starts at 0 (the
virtual visit at $t = 0$) and $D_v$ is capped at $T$ (the last gap ends at
$t_{m+1} = T$), the first and last gaps are full triangles too. With these
conventions the identity is **exact**: there are no boundary terms.
The conventions match the simulation in the env: there are no attacks
before $t = 0$, and only damage done before the episode ends is counted.

---

## 4. Theorem 1: one random attacker

**Attacker model.**

- It picks a node $V$ uniformly at random and a moment $\tau$ uniformly at
  random in $[0, T]$.
- Its choices are independent of each other and of the patrol (it does not
  watch the patroller).
- It does 1 unit of damage per unit of time from $\tau$ until the
  patroller next arrives on $V$ (or the episode ends). So its total damage is
  $D_V(\tau)$.

**Theorem 1.** For a given patrol,

$$
\mathbb{E}\big[D_V(\tau)\big]
\;=\; \frac{1}{T}\int_0^T \bar I(t)\,dt
\;=\; \frac{1}{2nT}\sum_v \sum_k g_{v,k}^2 .
$$

In words: the expected damage of a random attacker equals the time-average
of the mean idleness.

**Proof.**

$$
\begin{aligned}
\mathbb{E}\big[D_V(\tau)\big]
&= \frac{1}{n}\sum_v \frac{1}{T}\int_0^T D_v(t)\,dt
  && \text{(Tool 1, both at once)} \\
&= \frac{1}{n}\sum_v \frac{1}{T}\int_0^T I_v(t)\,dt
  && \text{(Lemma, one node at a time)} \\
&= \frac{1}{T}\int_0^T \frac{1}{n}\sum_v I_v(t)\,dt
  && \text{(swap a finite sum and an integral)} \\
&= \frac{1}{T}\int_0^T \bar I(t)\,dt . && \blacksquare
\end{aligned}
$$

The second form in the theorem comes from writing each integral as
$\frac12\sum_k g_{v,k}^2$ (the Lemma).

**If the patrol is random** (e.g. a stochastic policy), the statement holds
for every possible patrol path. Because the attacker is independent of the
patrol, we can average both sides over the patrol paths too:

$$
\mathbb{E}[\text{damage}] = \mathbb{E}_{\text{patrol}}\!\left[\frac{1}{T}\int_0^T \bar I(t)\,dt\right].
$$

**The other natural damage model.** If instead the attacker is charged the
idleness at the moment it arrives ("how stale was the information about this
node?"), its damage is $I_V(\tau)$, and the same answer follows directly
from Tool 1, without the Lemma.

---

## 5. Theorem 2: a stream of random attackers

This is what `reward_mode="attacker"` simulates.

**Attacker model.**

- Attacks start at random times forming a **Poisson process** with rate
  $\lambda$ (`attack_rate`): on average $\lambda$ attacks per unit of time,
  and the numbers of attacks starting in non-overlapping time intervals are
  independent.
- Each attack picks a node uniformly at random, independently of everything
  else.
- Each active attack does 1 unit of damage per unit of time until the
  patroller arrives on its node. That catches every attack on the node.
- The patrol does not depend on the attacks. (In the env the agent only
  observes idleness, never the attacks, so this holds.)

**Theorem 2.** The expected total damage over the episode is

$$
\mathbb{E}[\text{total damage}] \;=\; \lambda \int_0^T \bar I(t)\,dt .
$$

So the expected damage *per unit of time* is $\lambda$ times the
time-average mean idleness.

Below are two proofs. The first builds on Theorem 1. The second explains
directly *why* idleness is the right quantity.

### Proof A: reduce to Theorem 1

Let $N$ be the number of attacks in $[0, T]$. For a Poisson process,
$\mathbb{E}[N] = \lambda T$, and a standard property says:

> Given $N = N_0$, the $N_0$ start times are independent and uniform on
> $[0, T]$.

Each attack also picks a uniform node independently. So, given $N = N_0$,
every attack is exactly the single attacker of Theorem 1, and

$$
\mathbb{E}[\text{total damage} \mid N = N_0]
= N_0 \cdot \frac{1}{T}\int_0^T \bar I(t)\,dt .
$$

Averaging over $N$:

$$
\mathbb{E}[\text{total damage}]
= \mathbb{E}[N] \cdot \frac{1}{T}\int_0^T \bar I(t)\,dt
= \lambda T \cdot \frac{1}{T}\int_0^T \bar I(t)\,dt
= \lambda \int_0^T \bar I(t)\,dt . \qquad \blacksquare
$$

### Proof B: count the active attacks at each moment

1. **Attacks on one node.** Each attack goes to node $v$ with probability
   $\frac1n$. Randomly splitting a Poisson process like this ("thinning")
   gives a Poisson process again, so attacks on node $v$ arrive at rate
   $\lambda / n$.

2. **Active attacks on one node at time $t$.** The patroller catches every
   attack on $v$ when it visits $v$. So the attacks on $v$ still active at
   time $t$ are exactly those that started since the last visit, in a
   window of length $I_v(t)$. Call their number $A_v(t)$. The number of
   Poisson arrivals in a window of length $\ell$ has mean
   $\text{rate} \times \ell$, so

   $$
   \mathbb{E}[A_v(t)] = \frac{\lambda}{n}\, I_v(t).
   $$

   **This is the key fact: the expected number of uncaught attacks on a
   node is proportional to its idleness.**

3. **Damage rate.** Every active attack does 1 damage per unit of time, so
   at time $t$ damage builds up at rate $\sum_v A_v(t)$, and

   $$
   \text{total damage} = \int_0^T \sum_v A_v(t)\,dt .
   $$

4. **Take expectations.** Everything is non-negative, so the expectation can
   move inside the integral (Tonelli's theorem):

   $$
   \mathbb{E}[\text{total damage}]
   = \int_0^T \sum_v \mathbb{E}[A_v(t)]\,dt
   = \int_0^T \sum_v \frac{\lambda}{n} I_v(t)\,dt
   = \lambda \int_0^T \bar I(t)\,dt . \qquad \blacksquare
   $$

---

## 6. The per-step version and what the env's rewards compute

### Expected damage during one step

Consider one env step that starts at time $a$ and takes $\Delta$ time
(the edge weight, or 1 for an illegal move). During the step the
patroller is travelling, so no node is visited until the very end, and
**every node's idleness grows with slope 1**:

$$
\bar I(a + s) = \bar I(a) + s, \qquad 0 \le s < \Delta .
$$

Here $\bar I(a)$ is the mean idleness at the start of the step, which is
`env.idleness.mean()` just before `step()` is called. Proof B, applied to
$[a, a+\Delta]$ instead of $[0, T]$, gives

$$
\mathbb{E}[\text{damage in the step}]
= \lambda\int_a^{a+\Delta} \bar I(t)\,dt
= \lambda\int_0^{\Delta} \big(\bar I(a) + s\big)\,ds
= \lambda\left(\Delta\,\bar I(a) + \frac{\Delta^2}{2}\right).
$$

That is a rectangle ($\Delta \times \bar I(a)$) plus a triangle
($\frac{\Delta^2}{2}$): the area under the mean-idleness line during the
step.

So the `"attacker"` reward is a random sample whose average is

$$
\mathbb{E}[r_{\text{attacker}}] = -\lambda\left(\Delta\,\bar I(a) + \frac{\Delta^2}{2}\right)
$$

(plus the $-1$ penalty for an illegal move, which isn't part of the attacker
model).

### What `reward_mode="mean_idleness"` computes

That mode returns $r_k = -\bar I^{k}$, where $\bar I^{k}$ is the mean
idleness **after** step $k$, after the destination node is reset to 0.
It is one snapshot per step, whatever the step's duration.

Write $c_{k+1} = \Delta_{k+1}\bar I^{k} + \frac{\Delta_{k+1}^2}{2}$ for the
exact cost (area) of step $k+1$, which starts right after step $k$ ends.

**Case 1: every step takes time 1.** Then $c_{k+1} = \bar I^{k} + \frac12$.
Over an episode of $K$ steps, using $\bar I^{0} = 0$:

$$
\sum_{k=0}^{K-1} c_{k+1}
= \sum_{k=1}^{K-1} \bar I^{k} + \frac{K}{2}
= -\sum_{k=1}^{K} r_k \;-\; \bar I^{K} \;+\; \frac{K}{2}.
$$

The two objectives differ only by the constant $\frac K2$ (which no policy
can change) and the single last snapshot $\bar I^{K}$ (one term out of $K$).
So with unit edge weights the mean-idleness reward and the random attacker
rank policies the same way, apart from that last-step edge effect.

**Case 2: edges have different lengths** (the `graphs.py` builders set
weight = Euclidean distance). Then the snapshot reward gives **every step
the same weight**, while the attacker cost weights each step by how long it
lasts ($\Delta$ and $\Delta^2$). The snapshot reward corresponds to an
attacker who picks a uniformly random *step*, not a uniformly random
*moment*. A step along a long edge counts once in the reward even though
attackers keep doing damage the whole time. The two objectives can then
prefer different policies.

Two practical consequences:

- To get the time-correct objective without the noise of the simulation,
  use the expected value from above as the reward:
  $r = -\left(\Delta\,\bar I(a) + \frac{\Delta^2}{2}\right)$.
- Episodes end after a fixed number of **steps**, so different policies
  cover different amounts of **time**. To compare policies fairly, divide
  the total cost by total time (`env.time`), not by the number of steps.

---

## 7. What the result says about good patrols

By Theorem 1, node $v$ contributes

$$
\frac{1}{T}\int_0^T I_v(t)\,dt = \frac{1}{2T}\sum_k g_{v,k}^2
$$

to the average. The cost is **quadratic in the gaps**. Two consequences:

**One long gap is worse than several short ones.** Splitting a gap of
length $g$ into two halves changes its cost from $\frac{g^2}{2}$ to
$2\cdot\frac{(g/2)^2}{2} = \frac{g^2}{4}$, which halves it.

**For a fixed number of visits, equal gaps are best.** Suppose node $v$
has $m+1$ gaps (fixed) that add up to $T$. The Cauchy–Schwarz inequality
gives

$$
T^2 = \left(\sum_{k=0}^{m} 1\cdot g_k\right)^2
\le \left(\sum_{k=0}^{m} 1^2\right)\left(\sum_{k=0}^{m} g_k^2\right)
= (m+1)\sum_{k=0}^{m} g_k^2 ,
$$

with equality exactly when all $g_k$ are equal. Therefore

$$
\frac{1}{2T}\sum_k g_k^2 \;\ge\; \frac{T}{2(m+1)} = \frac{\bar g}{2},
$$

where $\bar g = T/(m+1)$ is the node's average gap. **A node's average
idleness is at least half its average revisit time, with equality only for
perfectly regular visits.** Regular cyclic tours, like the TSP-tour baseline,
reach this bound for every node at once, which is why they do so well.

---

## 8. Bonus: the discount factor is also an attacker

RL algorithms such as PPO maximise the discounted return
$\sum_k \gamma^k r_k$ with $0 < \gamma < 1$. Suppose the attacker strikes at
a random **step** $K$ with

$$
P(K = k) = (1-\gamma)\gamma^k, \qquad k = 0, 1, 2, \dots
$$

(a geometric distribution; these probabilities add up to 1). Then

$$
\sum_k \gamma^k r_k
= \frac{1}{1-\gamma}\sum_k (1-\gamma)\gamma^k r_k
= \frac{1}{1-\gamma}\,\mathbb{E}_K[r_K].
$$

So maximising the discounted return is the same as defending against an
attacker who strikes at a geometrically distributed step, on average
$\frac{\gamma}{1-\gamma}$ steps in, and so favours the early part of
the episode. The uniform-in-time attacker of Theorems 1 and 2 corresponds to
the limit $\gamma \to 1$ (the average-reward setting). Note that $K$ counts
steps, not time, so with uneven edge lengths this is again "random step"
rather than "random moment".

---

## 9. Nodes whose idleness grows faster (weighted nodes)

Suppose some nodes matter more, and we model that by making their idleness
grow faster: node $v$ has a weight $w_v > 0$ and

$$
I_v(t) = w_v\,(t - t_k) \qquad \text{for } t \in [t_k, t_{k+1}).
$$

For example $w_v = 2$ means $v$'s idleness grows twice as fast. The
objective is still the time-average of the mean idleness,
$\frac1T\int_0^T \bar I(t)\,dt$ with $\bar I = \frac1n\sum_v I_v$.

**The equivalence still holds**, but the attacker has to "know" about the
weights. Each gap of node $v$ now contributes

$$
\int_{t_k}^{t_{k+1}} w_v\,(t - t_k)\,dt = w_v\,\frac{g_k^2}{2},
$$

which is the old triangle scaled by $w_v$. Any attacker whose damage on
node $v$ is also scaled by $w_v$ matches it. There are two natural choices.

**Option 1: attacks on important nodes do more damage.** Keep the attacker
of Theorem 1 (uniform node, uniform time), but an attack on $v$ does $w_v$
damage per unit of time, so its damage is $w_v D_v(\tau)$. Then, exactly as
in Theorem 1,

$$
\mathbb{E}[w_V D_V(\tau)]
= \frac1n\sum_v \frac1T\int_0^T w_v D_v(t)\,dt
= \frac1n\sum_v \frac1T\sum_k w_v\frac{g_{v,k}^2}{2}
= \frac1T\int_0^T \bar I(t)\,dt .
$$

**Option 2: important nodes are attacked more often.** Attacks still do
1 damage per unit of time, but the attacker picks node $v$ with probability
$p_v = w_v / W$, where $W = \sum_u w_u$. Then

$$
\mathbb{E}[D_V(\tau)]
= \sum_v \frac{w_v}{W}\,\frac1T\int_0^T D_v(t)\,dt
= \frac{1}{W}\sum_v \frac1T\sum_k w_v \frac{g_{v,k}^2}{2}
= \frac{n}{W}\cdot\frac1T\int_0^T \bar I(t)\,dt .
$$

The constant $\frac nW$ doesn't depend on the patrol, so it ranks patrols
exactly the same way. For the Poisson stream (Theorem 2), this means attacks
on node $v$ arrive at rate $\lambda w_v / W$. In Proof B the expected number
of active attacks on $v$ becomes $\frac{\lambda w_v}{W}\cdot(t - t_k) =
\frac{\lambda}{W} I_v(t)$, which is again proportional to that node's
(weighted) idleness.

**Per-step formula.** During a step every node's idleness grows at its own
rate $w_v$, so the mean grows at rate $\bar w = \frac1n\sum_v w_v$ and the
area under it during a step of length $\Delta$ is

$$
\Delta\,\bar I(a) + \bar w\,\frac{\Delta^2}{2}.
$$

**What changes for good patrols.** Section 7 becomes: node $v$'s cost is
$\frac{w_v}{2T}\sum_k g_{v,k}^2 \ge \frac{w_v \bar g_v}{2}$. Important nodes
should be visited more often. If you could choose each node's revisit
frequency $f_v$ freely, with only the total number of visits fixed,
minimising $\sum_v \frac{w_v}{2 f_v}$ gives $f_v \propto \sqrt{w_v}$
(a Lagrange-multiplier calculation). So a node whose idleness grows
**4 times** faster should be visited about **2 times** as often, not
4 times. In a real graph travel distances also constrain the frequencies,
but the square-root rule is a useful guide.

---

## 10. Assumptions, and what happens when they fail

| Assumption | If it fails |
|---|---|
| Attacker picks nodes uniformly | If node $v$ is chosen with probability $p_v$, the same proofs give the **weighted** mean idleness $\sum_v p_v I_v(t)$ instead of $\frac1n\sum_v I_v(t)$ (see section 9). |
| Attacker picks the time uniformly (or a Poisson stream) | Other timing gives other time weights, e.g. the geometric attacker in section 8. |
| Attacker does not watch the patrol | An attacker who observes the patrol can wait for the longest gap. Then the right objective is about the **worst** gap (max idleness), and it becomes a game (Stackelberg game), not an average. |
| The patrol does not react to attacks | If the agent could see attacks and react, $A_v(t)$ would no longer have mean $\frac{\lambda}{n}I_v(t)$, and Proof B breaks. The env hides attacks from the agent. |
| Damage grows linearly with time | If, say, an attack succeeds only when it stays uncaught for at least $d$ time, the expected damage becomes proportional to $\sum_k \max(0,\, g_k - d)$, which is a different objective. The simulation can still handle it; only the closed formula changes. |
| A visit catches every attack on the node | If catching is uncertain, idleness should only partly reset on a visit. |

---

## 11. Numerical check

Simulated attacker damage per unit of time, compared with
$\lambda \cdot \frac{1}{T}\int_0^T \bar I(t)\,dt$ computed exactly from the
per-step formula in section 6. $\lambda = 2$ and 200,000 steps per run:

| Graph | Policy | Simulated damage / time | $\lambda\,\times$ avg mean idleness |
|---|---|---|---|
| grid 4×4 | random walk | 48.37 | 48.42 |
| grid 4×4 | TSP tour | 16.88 | 16.89 |
| random, 12 nodes | random walk | 11.38 | 11.26 |
| random, 12 nodes | TSP tour | 3.89 | 3.88 |

The columns agree to within about 1%, which is the size of the simulation's
random noise.
