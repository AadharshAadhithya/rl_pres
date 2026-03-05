# Tutorial: From Game Theory to PSRO and Deep Cognitive Hierarchies

This document accompanies the interactive animations and explains the concepts from:

> Lanctot et al. (2017). *A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning.* NIPS 2017.

---

## Running Example: Grid Pursuit-Evasion

Throughout this tutorial we use a single game: **Grid Pursuit-Evasion** on a 5×5 grid.

- **Pursuer (Red, Player 1)**: wants to occupy the same cell as the Evader.
- **Evader (Blue, Player 2)**: wants to avoid being caught for T steps.
- **Actions**: {Up, Down, Left, Right, Stay} — chosen simultaneously.
- **Reward**: +1 for Pursuer on catch, −1 on timeout; zero-sum (Evader gets the negative).

This game is zero-sum, finite, and simultaneous. It has a clean single-step normal-form representation (5 actions each → 5×5 payoff matrix) and a rich multi-step extensive form (game tree of depth T).

---

## 1. Normal-Form Games

A **normal-form game** is a tuple (Π, U, n) where:
- n is the number of players.
- Π = (Π₁, ..., Πₙ) is the set of pure strategies (actions) for each player.
- U: Π → ℝⁿ is the payoff function mapping joint strategy profiles to rewards.

### Example: Single-Step Pursuit

Consider the Pursuer and Evader both standing adjacent on a 1D line. Each chooses simultaneously: move Left (L) or move Right (R). If they land on the same cell, Pursuer wins (+1). Otherwise Evader wins (+1 for Evader = −1 for Pursuer).

Payoff matrix (Pursuer's reward; Evader's = negative):

|          | Evader: L | Evader: R |
|----------|-----------|-----------|
| **Pursuer: L** | +1        | −1        |
| **Pursuer: R** | −1        | +1        |

This is the **Matching Pennies** structure. There is no pure strategy Nash equilibrium.

### Pure Strategy Best Response

Given a fixed opponent strategy, a **best response** (BR) is the strategy that maximizes your payoff. In the table above:
- If Evader plays L, Pursuer's BR is L (payoff +1 vs −1).
- If Evader plays R, Pursuer's BR is R.
- If Pursuer plays L, Evader's BR is R.
- If Pursuer plays R, Evader's BR is L.

Pure best responses **cycle** — they never settle. This motivates mixed strategies.

### Mixed Strategies and Nash Equilibrium

A **mixed strategy** σᵢ ∈ Δ(Πᵢ) is a probability distribution over pure strategies. Each player *independently* randomizes.

**Nash Equilibrium**: a joint strategy profile σ* where no player can improve their expected payoff by deviating unilaterally:
> σᵢ* ∈ argmax_{σᵢ} Eᵤ[U(σᵢ, σ₋ᵢ*)] for all i.

**Nash's theorem** (1950): every finite game has at least one Nash equilibrium (possibly in mixed strategies).

For Matching Pennies / single-step pursuit, the unique NE is:
> σ*_Pursuer = (0.5 L, 0.5 R), σ*_Evader = (0.5 L, 0.5 R)

Both players must randomize uniformly — any predictable bias is exploitable.

### Zero-Sum Games

In zero-sum games (∀π, U₁(π) + U₂(π) = 0), finding the NE is equivalent to solving a linear program (minimax theorem). The value V* satisfies:
> V* = max_{σ₁} min_{σ₂} U₁(σ₁, σ₂) = min_{σ₂} max_{σ₁} U₁(σ₁, σ₂)

**NashConv** (exploitability) measures how far a strategy profile is from NE:
> NashConv(σ) = Σᵢ max_{σᵢ'} [Uᵢ(σᵢ', σ₋ᵢ) − Uᵢ(σᵢ, σ₋ᵢ)]

NashConv = 0 if and only if σ is a Nash equilibrium.

---

## 2. Extensive-Form Games

**Extensive-form games** extend normal-form games to handle sequential decisions. They are represented as a game tree where:
- Each **node** is a decision point for some player (or a chance node).
- Each **edge** is an action.
- **Leaves** have payoff vectors.
- **Information sets** group nodes that a player cannot distinguish (modeling partial observability).

### Single-Step vs Multi-Step Pursuit

The 5×5 pursuit game played for T=5 steps is an extensive-form game. At each step, both players simultaneously choose an action. The resulting game tree has:
- Branching factor: 5 (Pursuer) × 5 (Evader) = 25 per step
- Depth: T = 5
- Total leaves: 25⁵ ≈ 10 million

The **normal-form equivalent** enumerates all possible *strategies* (complete contingency plans):
- A pure strategy specifies an action for every possible history.
- For T=5 with 5 actions: Pursuer has 5^(1 + 5 + 25 + ...) strategies — exponentially many.

This exponential blowup is why algorithms typically work directly in the extensive form rather than converting.

### Minimax and Backward Induction

In perfect-information zero-sum extensive games, **backward induction** (minimax) finds the optimal strategy:
1. At each leaf, assign payoffs.
2. Working backward: at Pursuer nodes, take the max; at Evader nodes, take the min.

With imperfect information (Pursuer doesn't know Evader's exact position), backward induction requires **counterfactual regret minimization** (CFR) or similar methods.

---

## 3. Independent Reinforcement Learning (InRL) and the JPC Problem

### InRL Setup

In **Independent RL**, each agent treats the other agents as part of the environment and learns a policy using standard single-agent RL (e.g., Q-learning, policy gradients). Agents ignore each other's learning processes.

**Problem**: The environment is non-stationary from each agent's perspective (because the opponent is also learning). This violates the Markov assumption and convergence guarantees break down.

### Joint Policy Correlation (JPC)

A subtler problem: even if InRL converges, the resulting policies **overfit** to the co-training partner.

To measure this, define the **JPC matrix**: Run D independent training instances, producing policy pairs (π₁ᵈ, π₂ᵈ) for d = 1, ..., D. The (d₁, d₂) entry of the JPC matrix is the average return when Player 1 uses π₁^{d₁} and Player 2 uses π₂^{d₂}.

- **Diagonal entries** (d₁ = d₂): policies that trained together — high returns.
- **Off-diagonal entries** (d₁ ≠ d₂): policies from different runs — typically much lower returns.

The **Average Proportional Loss** R₋ = (D̄ − Ō) / D̄ quantifies this gap (D̄ = mean diagonal, Ō = mean off-diagonal). In the paper's Laser Tag experiments, InRL achieves R₋ = 0.34 even on a relatively observable map — policies lose 34% return when paired with an independently trained partner.

**Why does this happen?** InRL policies implicitly learn to coordinate on arbitrary conventions (e.g., always go left at the T-junction). Two independently trained agents pick different conventions and fail to coordinate at test time.

---

## 4. Double Oracle (DO) Algorithm

**Double Oracle** (McMahan et al., 2003) is an iterative algorithm for solving two-player normal-form games by maintaining a *restricted* game and expanding it with best responses.

### Algorithm

```
Initialize: Π^0 = {π₁^0, π₂^0} (one strategy per player)
Repeat:
  1. Solve restricted game G^t = (Π^t, U|_{Π^t}) for Nash equilibrium σ*,t
  2. For each player i:
       π_i^{t+1} ← BR_i(σ*,t_{-i})   [best response to opponent's NE strategy]
  3. Π^{t+1} = Π^t ∪ {π_1^{t+1}, π_2^{t+1}}
Until: π_i^{t+1} ∈ Π^t for all i  [no new strategies found]
Output: σ*,t (Nash equilibrium of the full game)
```

### Key Properties

- **Convergence**: Guaranteed to converge to the NE of the full game in finite steps (since the strategy space is finite).
- **Efficiency**: In practice, the restricted game stays small because only the strategies in the NE support need to be added.
- **Limitation 1**: Requires enumerating exact best responses from the full strategy space.
- **Limitation 2**: In the worst case (e.g., Rock-Paper-Scissors), must enumerate the full strategy space.
- **Limitation 3**: Assumes a finite, enumerable strategy space.

### Trace on Single-Step Pursuit (5×5 grid, center positions)

Full payoff matrix is 5×5 (one row per Pursuer action, one column per Evader action).

**Iteration 0**: Start with Π¹ = {Stay}, Π² = {Stay}. Restricted game is 1×1. NE = (Stay, Stay). BR₁(Stay) = Move_toward. BR₂(Stay) = Move_away.

**Iteration 1**: Restricted game is 2×2. Solve → mixed NE. BRs add more actions. Continue until all 5 actions are included or NE stabilizes.

---

## 5. Policy-Space Response Oracles (PSRO)

PSRO is the central algorithm of the paper. It generalizes Double Oracle by:
1. **Replacing pure actions with policies** (parameterized functions Πᵢ → ℝ^|A|).
2. **Using RL as the best-response oracle** (approximate, not exact).
3. **Making the meta-solver pluggable** (any algorithm that computes a strategy over the policy pool).

### Algorithm (from paper)

```
Input: initial policy sets Π for all players
Compute expected utilities U^Π for each joint π ∈ Π
Initialize meta-strategies σᵢ = UNIFORM(Πᵢ)

For each epoch e ∈ {1, 2, ...}:
  For each player i:
    For many episodes:
      Sample π_{-i} ~ σ_{-i}
      Train oracle π'ᵢ over ρ ~ (π'ᵢ, π_{-i})
    Πᵢ ← Πᵢ ∪ {π'ᵢ}
  Compute missing entries in U^Π from Π
  Compute meta-strategy σ from U^Π
Output: current solution strategy σᵢ for player i
```

### The Empirical Game

PSRO maintains an **empirical game**: a payoff tensor U^Π of size |Π₁| × |Π₂| × ... × |Πₙ| containing the expected utility for each joint policy profile. Entries are estimated by simulation.

After K epochs, each player has K policies and the empirical game is a K×...×K tensor (K^n entries for n players).

### PSRO as a Generalization

The paper shows PSRO subsumes several prior algorithms via different meta-solvers:

| Algorithm | Meta-solver σ_{-i} |
|-----------|---------------------|
| Independent RL (InRL) | σ_{-i} = (0, 0, ..., 1) — always use latest policy |
| Iterated Best Response (IBR) | σ_{-i} = (0, 0, ..., 1) — use latest policy |
| Fictitious Play | σ_{-i} = (1/K, ..., 1/K) — uniform over all policies |
| Double Oracle | σ_{-i} = NE of empirical game; n=2 players |
| PSRO (general) | σ_{-i} = any meta-solver (NE, PRD, etc.) |

### Why PSRO is Better than DO

1. **Infinite policy space**: DO requires exact enumeration; PSRO uses RL to find approximate best responses in continuous spaces.
2. **Generalization**: RL policies (neural nets or function approximators) generalize across states, while DO's tabular strategies memorize.
3. **Approximate oracles**: PSRO can use any RL algorithm — exact BRs not required.

### Why PSRO is Better than InRL

1. **Avoids overfitting**: The meta-strategy distributes opponent sampling across all policies, not just the latest one.
2. **Game-theoretic guarantees**: With an exact oracle and NE meta-solver, PSRO converges to the game's NE.
3. **Measurable progress**: NashConv of the empirical game is tracked across epochs.

---

## 6. Meta-Strategy Solvers

A **meta-strategy solver** takes the empirical game (Π, U^Π) and outputs a distribution σᵢ over each player's policy pool. Three solvers are studied in the paper:

### Regret Matching (RM)

Maintains cumulative regret Rᵢ(π) for each policy π. Updates probabilities proportional to positive regret:
> σᵢ(π) ∝ max(0, Rᵢ(π))

Converges to correlated equilibrium in self-play. Simple and well-understood from online learning.

### Hedge (Multiplicative Weights)

Multiplicative weight update:
> σᵢ^{t+1}(π) ∝ σᵢ^t(π) · exp(η · uᵢ(π, σ_{-i}^t))

Where η is a learning rate. Converges to NE in zero-sum games.

### Projected Replicator Dynamics (PRD)

Continuous replicator dynamics with an exploration projection. For two players with U^Π = (A, B):
> dxₖ/dt = xₖ[(Ay)ₖ − x^T Ay]
> dy_k/dt = yₖ[(B^T x)ₖ − x^T By]

The **projection** P(·) enforces a minimum probability of γ/(K+1) on each policy ("γ-exploratory simplex"), preventing strategy collapse. PRD is the recommended solver in the paper.

### Role of γ (Exploration Parameter)

Setting γ > 0 forces the meta-strategy to assign non-zero weight to all policies. This prevents the "fictitious play problem" where the solver repeatedly adds the same best response strategy. A lower bound of γ/(K+1) on each policy's probability ensures unbiased exploration.

---

## 7. Deep Cognitive Hierarchies (DCH)

### Motivation

PSRO runs epochs sequentially. Each epoch requires retraining an oracle from scratch, because after updating the meta-strategy, the opponent distribution changes. In complex environments, this is expensive.

Additionally, the empirical payoff tensor U^Π has Kⁿ entries — exponential in the number of players.

### DCH: Parallel PSRO with Fixed Levels

DCH introduces a **level structure** with K+1 levels. For an n-player game:
- Run n×K processes in parallel.
- Process (i, k) trains one oracle policy π_{i,k} for player i at level k.
- Level-0 agents: uniform random (fixed, never trained).
- Level-k agents train against a **mixture of policies from levels 0 to k-1**.

Each process maintains:
- Its own oracle policy π_{i,k}
- Its own meta-strategy σ_{i,k} (over its level-and-below pool)
- Copies of other agents' policies at levels ≤ k (read from shared disk periodically)

### DCH Algorithm (simplified)

```
For player i, level k (running in parallel):
  While not terminated:
    Load other players' oracles at levels ≤ k
    Load/update meta-strategies σ_{i,k}
    Sample π_{-i} ~ σ_{-i,k}   [mixture of lower-level policies]
    Train π_{i,k} via RL against π_{-i}
    Every T_ms steps: update meta-strategy σ_{i,k}
Output: σ_{i,K} (meta-strategy at highest level)
```

### DCH vs PSRO: Space Complexity

| Algorithm | Space for policies | Payoff tensor |
|-----------|-------------------|---------------|
| PSRO (K epochs, n players) | nK | K^n (exponential) |
| DCH (K levels, n players) | nK | O(n · nK · K) = O(n²K²) |

DCH achieves O(n²K²) by using **decoupled meta-solvers** — each process computes its own meta-strategy without needing the full joint payoff tensor.

### Decoupled Meta-Strategy Solvers

In DCH, meta-solvers receive only bandit-style feedback: after playing π_{i,k} against sampled opponents, the observed reward is used to update σ_{i,k}. This is "partial information" in the multi-armed bandit sense. DCH uses:
- Decoupled Regret Matching
- Exp3 (decoupled Hedge)
- Decoupled PRD

### Results

From the paper:
- DCH (level 10) reduces JPC loss R₋ from 34.2% (InRL) to 5.5% on Laser Tag small2.
- On small4 (less observable): R₋ drops from 71.7% (InRL) to 15.0% (DCH).
- In Leduc Poker: PSRO/DCH converge faster than NFSP at the start, though NFSP achieves slightly lower NashConv in later stages.
- PSRO/DCH outperform NFSP when playing against fixed (non-NE) opponents, suggesting they produce more robust counter-strategies.

---

## 8. Connections and Takeaways

### The Unified Framework

The paper's central insight is that PSRO is a **meta-algorithm**: it separates the *oracle problem* (how to find a good policy against a fixed opponent distribution) from the *meta-game problem* (how to combine policies into a good overall strategy). Any RL algorithm can serve as the oracle; any meta-solver can handle the meta-game.

| Dimension | Double Oracle | PSRO | DCH |
|-----------|--------------|------|-----|
| Strategy space | Finite, enumerable | Infinite, parameterized | Infinite, parameterized |
| Oracle | Exact BR | Approximate BR (RL) | Approximate BR (RL) |
| Meta-solver | NE | Any (NE, PRD, RM) | Decoupled (bandit-style) |
| Execution | Sequential | Sequential | Parallel |
| Space | Polynomial | Exponential in K | Polynomial in K |

### Practical Implications

1. **Don't use InRL for coordination games**: JPC will cause brittle policies at test time.
2. **PSRO is the practical algorithm**: use PRD with γ ≈ 0.4 as the meta-solver.
3. **DCH for scale**: when the number of players or policy levels is large, DCH's decoupled structure avoids the exponential payoff tensor.
4. **RL oracle quality matters**: more training per epoch → better approximate BR → faster PSRO convergence.

### Connection to Cognitive Hierarchy Theory

DCH is related to the **cognitive hierarchy model** (Camerer, Ho & Chong, 2004) from behavioral game theory:
- Humans reason in levels: level-0 acts randomly, level-k best-responds to a mixture of levels 0 to k-1.
- Empirically, human play is well-approximated by level-2 thinking.
- DCH uses this structure not to predict human behavior, but to generate **diverse, robust policies** that cover the strategy space at multiple levels of sophistication.
