# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

Interactive presentation on the NIPS 2017 paper *"A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning"* (Lanctot et al.), covering Policy-Space Response Oracles (PSRO) and Deep Cognitive Hierarchies (DCH). Deliverables are iframe-embeddable HTML animations and a tutorial document.

## Architecture

**All computation is pure JavaScript** — no Python, no build step, no server required. Files open directly via `file://` protocol.

- **RL oracle**: Tabular Q-learning (625-state grid, runs in ~1s in browser)
- **NE solver**: Support enumeration + Gaussian elimination; replicator dynamics fallback
- **Meta-solvers**: Regret Matching, Hedge (multiplicative weights), PRD with γ-projection — all in vanilla JS

## File Structure

```
docs/tutorial.md          — Conceptual tutorial (NFG → EFG → InRL/JPC → DO → PSRO → DCH)
animations/
  01_normal_form.html     — Interactive payoff matrix, best responses, NE finder
  02_extensive_form.html  — Clickable game tree, info sets, minimax
  03_inrl_jpc.html        — Train 6 InRL pairs, display JPC matrix, compute R-minus
  04_double_oracle.html   — Step-through DO algorithm on pursuit game
  05_psro.html            — PSRO with live Q-learning oracle, empirical game growing
  06_meta_solvers.html    — RM vs Hedge vs PRD on probability simplex
  07_dch.html             — DCH hierarchy: train levels, demo level-k play
paper/                    — Source PDF
```

## Pedagogical Game: Grid Pursuit-Evasion

5×5 grid, 2 players, simultaneous moves. Pursuer (Red) tries to catch Evader (Blue).
- State space: 625 joint states (5×5×5×5), stored as flat arrays
- `stateIdx(pr,pc,er,ec) = pr*125 + pc*25 + er*5 + ec`
- Actions: `[[-1,0],[1,0],[0,-1],[0,1],[0,0]]` (Up/Down/Left/Right/Stay)
- All animations reuse this game for narrative continuity

## Iframe Embedding

```html
<iframe src="animations/04_double_oracle.html" width="900" height="600" frameborder="0"></iframe>
```

## Presentation Order

01 → 02 → 03 (JPC problem) → 04 (DO) → 05 (PSRO) → 06 (meta-solvers) → 07 (DCH)

## Design Conventions

- Dark background: `#1a1a2e` / `#16213e` / `#0f3460`
- Red = Pursuer / Player 1, Blue = Evader / Player 2
- Accent: `#55efc4` (NE/convergence), `#fdcb6e` (warnings/training), `#e94560` (actions)
- All animations have step-through buttons for presenter-controlled pacing
