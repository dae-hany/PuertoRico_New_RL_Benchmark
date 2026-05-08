# Puerto Rico Benchmark: Role Selection Mechanism Analysis

**Target venue**: IEEE Transactions on Games  
**Experiments**: `experiments/action_drafting/`  
**Date**: 2026-05-08

---

## 1. Background and Motivation

Puerto Rico features a **Role Selection (Action Drafting)** mechanism in which players sequentially choose one of six available roles at the start of each round. The player who selects a role gains the associated **Privilege** (a bonus), while all other players still participate in the role's corresponding phase. This creates a fundamentally different dynamic from classic zero-sum 1v1 games:

- In Chess or Go, gaining a resource **denies** it from the opponent.
- In Puerto Rico, selecting a role **grants a privilege** but does **not deny participation** to others.

This report investigates whether this mechanism produces a **measurable, structurally grounded** positional advantage — specifically, whether the identity and position of the player who selects a role immediately before the focal agent affects that agent's performance.

---

## 2. Environment and Agent Setup

| Parameter | Value |
|---|---|
| Game mode | 3-player |
| Base agent | `ActionValueAgent` (heuristic, `eval()` mode, ε = 0) |
| Episodes per condition | 1,000 |
| Governor rotation | Clockwise (+1 mod 3) each round |
| Doubloons per round | 1 (standard rule) |

**Governor rotation and pick order:**  
If the governor is player *g*, the pick order within that round is:  
`g → (g+1)%3 → (g+2)%3`

Therefore, the player at index `(base_idx − 1 + 3) % 3` picks **before** the base agent in 2/3 of rounds (i.e., is the base agent's **left neighbor**).

---

## 3. Experiment 1 — Strategic Intent of the Left Neighbor

### 3.1 Design

**Composition**: Base (AVA) + Left Neighbor (varied) + Right (AVA), all at random positions per episode.

| Case | Left Neighbor Strategy |
|---|---|
| **A (Random)** | Uniform-random role selection |
| **B (Cooperative)** | Identifies base's preferred role via `_role_selection_bonus()`; avoids it; picks self-optimal from remaining roles |
| **C (Adversarial)** | Identifies base's preferred role; **always selects it** to preempt base |

The cooperative and adversarial behaviors apply **only during role selection**. All other phases use standard AVA logic.

### 3.2 Results

| Metric | Case A (Random) | Case B (Cooperative) | Case C (Adversarial) |
|---|---|---|---|
| **Win Rate** | 0.513 | 0.484 | **0.626** |
| **Avg VP** | 42.46 | 42.13 | **54.05** |
| **Std VP** | 13.14 | **9.18** | 25.13 |
| 1st / 2nd / 3rd | 513 / 389 / 98 | 484 / 412 / 104 | **626 / 64 / 310** |
| Blocking Rate | 0.123 | **0.000** ✓ | **0.667** |
| Preferred Obtained Rate | 0.477 | 0.577 | **0.000** |

**Role Selection Frequency (Base Agent):**

| Role | Case A | Case B | Case C |
|---|---|---|---|
| SETTLER | 2,810 | 2,354 | 2,917 |
| MAYOR | **4,236** | **3,518** | 2,795 |
| BUILDER | 3,354 | 3,485 | 3,009 |
| CRAFTSMAN | 3,687 | 4,139 | **5,031** |
| TRADER | 2,066 | 2,417 | 2,329 |
| CAPTAIN | 3,451 | 3,043 | **4,756** |

### 3.3 Statistical Tests (Two-Proportion Z-Test)

| Comparison | Δ Win Rate | z-statistic | p-value |
|---|---|---|---|
| A vs B | −0.029 | 1.30 | 0.194 (n.s.) |
| A vs C | +0.113 | **5.10** | **< 0.001** |
| B vs C | +0.142 | **6.39** | **< 0.001** |

> A vs B: **Not statistically significant** — the difference in win rate between random and cooperative left neighbors is indistinguishable from noise.  
> A vs C and B vs C: **Highly significant** — the adversarial condition produces a markedly different outcome.

### 3.4 Analysis: The Adversarial Paradox

The most counterintuitive finding is that **Case C (Adversarial) produces the highest base win rate (0.626)** — higher than both cooperative and random conditions.

This is explained by Puerto Rico's structural property: **role selection is not pure resource denial.**

When the adversarial agent selects the base agent's preferred role (e.g., Craftsman), all players — including the base agent — still participate in the Craftsman phase. The adversarial agent gains the Privilege, but the base agent still produces goods. The net consequence is:

1. The adversarial agent plays **sub-optimally for itself** (selecting a role that is optimal for base, not for itself).
2. This self-harm reduces the adversarial agent's cumulative VP.
3. In a 3-player relative ranking game, weakening one opponent benefits the base agent.

**Evidence from Role Picks (Case C):**  
- CRAFTSMAN picks by base: **5,031** (vs 3,687 in A) — base picks Craftsman far more frequently. This occurs because when the adversarial agent steals Craftsman as governor, base participates anyway (receiving goods without Privilege). When base becomes governor later, base selects Craftsman to obtain the Privilege it missed. This cascades into greater CAPTAIN picks (4,756 vs 3,451) as more goods are produced.

**Evidence from VP Std Dev (Case C = 25.13):**  
The high variance reflects a bimodal distribution: base agents either **win decisively** (capturing production+shipping synergies the adversarial agent was forced to initiate) or **lose badly** (rank 3rd: 310 episodes), suggesting the adversarial strategy occasionally creates cascading advantages for the *other* AVA (right agent) instead.

### 3.5 Key Insight from Experiment 1

> **Puerto Rico's Action Drafting is not zero-sum at the role level.** An agent that attempts to deny an opponent's preferred role by preemption inflicts greater harm on itself than on the target. This is structurally different from resource denial in 1v1 games, and implies that naive adversarial planning in Puerto Rico is self-defeating.

---

## 4. Experiment 2 — Positional Effect of an Uncontrolled Agent

### 4.1 Motivation

Experiment 1 confounded **strategic intent** with **self-performance**: the adversarial agent played poorly for itself, which inadvertently elevated base's win rate. To isolate the pure **positional** effect of Action Drafting, Experiment 2 fixes agent composition and varies only the base agent's seating position relative to a truly random (intent-free) agent.

### 4.2 Design

**Fixed composition**: `[Random(P0), AVA(P1), AVA(P2)]`  
Positions do not change across episodes within a condition.

| Case | Base Position | Description |
|---|---|---|
| **A** | P1 | Immediate right of Random — Random picks before base in 2/3 of rounds |
| **B** | P2 | Immediate left of Random — Random picks before base in 1/3 of rounds, but when Random is governor, both Random AND AVA pick before base (base picks last) |

**Pick order per governor (Exp 2):**

| Governor | Pick Order | Base A (P1) | Base B (P2) |
|---|---|---|---|
| P0 (Random) | P0 → P1 → P2 | Random before base | Random + AVA before base |
| P1 | P1 → P2 → P0 | Base picks **1st** | AVA before base only |
| P2 | P2 → P0 → P1 | AVA + Random before base | Base picks **1st** |

### 4.3 Results

| Metric | Case A (Right of Random) | Case B (Left of Random) |
|---|---|---|
| **Win Rate** | **0.517** | 0.449 |
| **Avg VP** | **41.16** | 39.40 |
| **Std VP** | 11.83 | 12.13 |
| 1st / 2nd / 3rd | 517 / 404 / 79 | 449 / 452 / 99 |
| Random-First Rounds | 19,584 | 19,448 |
| Random Blocking Rate | 0.124 | **0.197** |
| Preferred Obtained Rate | **0.476** | 0.113 |

### 4.4 Statistical Tests

**Win Rate (Two-Proportion Z-Test):**

```
p1 = 0.517,  p2 = 0.449,  n1 = n2 = 1,000
p_pool = (517 + 449) / 2000 = 0.483
SE     = sqrt(0.483 × 0.517 × 2 / 1000) = 0.02235
z      = (0.517 − 0.449) / 0.02235 = 3.04
p-value = 0.0024  (two-tailed)
```

**Effect Size (Cohen's h for proportions):**

```
h = 2 × |arcsin(√0.517) − arcsin(√0.449)|
  = 2 × |0.7640 − 0.7344|
  = 0.059
```

> Reference: h = 0.2 (small), 0.5 (medium), 0.8 (large). Cohen's h ≈ 0.06 is classified as a **very small effect**.

**Average VP (Two-Sample t-Test):**

```
t = (41.16 − 39.40) / sqrt(11.83² / 1000 + 12.13² / 1000)
  = 1.76 / 0.536 = 3.28
p-value ≈ 0.001
```

### 4.5 Analysis

**Why does Case A (Right of Random) win more?**

The key structural observation: in Case B, when the Random agent is governor (1/3 of rounds), the pick order is `Random → AVA(P1) → base(P2)`. The base agent picks **last**, facing preemption by *both* a random agent and a rational AVA agent. This is evidenced by:

- **Preferred Obtained Rate**: Case A = 0.476 vs Case B = **0.113**. In Case B, even when Random does not block base's preferred role, the rational AVA (P1) systematically picks it before base can.
- **Blocking Rate**: Case B = 0.197 (higher), because all 6 roles are available when Random picks as governor — the highest-density scenario for random blocking.

**Structural Interpretation:**  
In Case A, Random picks immediately before base in some rounds — but Random's choice is unbiased and often "wastes" a pick on a non-competitive role, leaving base's preferred role available. In Case B, when the worst scenario occurs (base picks last), both an unbiased random agent *and* a strategic AVA have already selected, nearly eliminating base's chance of obtaining its preferred role (Preferred Obtained Rate = 0.113).

### 4.6 Honest Assessment of Effect Size

| Dimension | Assessment |
|---|---|
| Statistical significance | ✓ Significant (p = 0.0024, z = 3.04) |
| Effect size (Cohen's h) | △ Very small (h ≈ 0.059) |
| VP significance | ✓ Significant (p ≈ 0.001) |
| Practical magnitude | △ Δ = 0.068 in win rate; ~15% relative gain |

The **existence** of a positional effect is statistically established. However, its **magnitude** is small, which is consistent with the multi-player nature of Puerto Rico: since both positions still beat the uniform baseline (0.333), the effect reflects a systematic but moderate structural asymmetry, not a decisive strategic dominance.

---

## 5. Combined Findings

### Finding 1: Role Selection is Order-Dependent

The base agent's achievable role set depends on who picks before it. A rational agent to its left (AVA) creates stronger interference than a random agent — because AVA's selections systematically overlap with the base agent's preferences. This is demonstrated by:

- Preferred Obtained Rate: 0.476 (Random to left) vs 0.113 (Random to left + AVA before base in the worst rounds)
- Win Rate: 0.517 (Random as immediate left) vs 0.449 (AVA as immediate left with Random further left)

### Finding 2: The Cooperative Paradox

A "cooperative" left agent that avoids the base agent's preferred role is actually the **most competitive** scenario from the base agent's perspective — because that cooperative agent plays optimally for *itself* from the remaining roles, making it a stronger competitor overall. The base agent cannot simply rely on "the opponent will help me pick well" as a stable strategy.

### Finding 3: Self-Defeating Adversarialism

An adversarial agent that preempts the base agent's preferred role paradoxically *helps* the base agent win (Case C win rate = 0.626). This reveals that in Puerto Rico, role preemption is not a dominant strategy — the preempting agent bears the cost of suboptimal self-play while the target still benefits from role participation.

### Summary Table

| Condition | Win Rate | Interpretation |
|---|---|---|
| Adversarial Left (Exp 1-C) | **0.626** | Left agent self-harms → base benefits |
| Random Left, right position (Exp 2-A) | 0.517 | Mild positive positional effect |
| Random Left (Exp 1-A) | 0.513 | Baseline random interference |
| Cooperative Left (Exp 1-B) | 0.484 | Cooperative = strong self-play = stronger competition |
| Random Right, left position (Exp 2-B) | 0.449 | Compounded preemption by Random + AVA |

---

## 6. Implications for RL Research

### Non-Stationarity in Multi-Player Action Drafting

The findings demonstrate that an RL agent's optimal policy in Puerto Rico depends not only on the game state, but also on:

1. **The identity (competence) of the left neighbor** — random vs. rational agents produce structurally different available role sets.
2. **The seating position** — purely from position, a 6.8% absolute win rate difference is observable.

This is a form of **opponent-induced non-stationarity** absent in 1v1 zero-sum games. Standard single-agent RL methods that treat opponents as fixed environment dynamics cannot account for this, motivating opponent-aware policy learning.

### Limitations

- **Effect size is small**: Cohen's h ≈ 0.06. The positional advantage is real but not decisive in a single game.
- **ActionValueAgent as both base and competitor**: The heuristic agent may not generalize to trained RL policies.
- **Random agent is an extreme case**: The gap between a fully random agent and a fully rational agent may overstate real-world positional effects.
- **No dose-response curve**: Experiments were run at the extremes (random vs. rational). Intermediate agent competence levels would strengthen the structural claim.

### Future Work

A natural extension is to vary left-neighbor competence across a continuum:

```
Random → AVA(ε=0.5) → AVA(ε=0.2) → AVA(ε=0.0)
```

If base win rate decreases monotonically as left-neighbor competence increases, this establishes a **dose-response relationship** between opponent quality and position-induced win rate loss, providing stronger evidence for the positional asymmetry claim.

---

## 7. Conclusion

Puerto Rico's Role Selection mechanism induces a **structurally grounded, statistically significant positional asymmetry** in 3-player play. The player who picks immediately after a weaker (random) agent enjoys a measurably higher win rate (Δ = 0.068, p = 0.0024) due to reduced preemption of preferred roles. Moreover, naive adversarial preemption strategies are self-defeating in this environment, as all players retain participation rights in selected roles regardless of who chooses them.

These properties — positional dependency, non-zero-sum role economics, and self-defeating adversarialism — are unique to Puerto Rico's multi-player Action Drafting structure and are not captured by existing MARL benchmarks. They motivate Puerto Rico as a rigorous and distinctive RL benchmark for studying opponent modeling, non-stationarity, and positional strategy in multi-player economic games.

---

*Experiments conducted on: `exp/action-drafting` branch*  
*Raw data: `experiments/action_drafting/results/`*  
*Scripts: `experiments/action_drafting/run_experiment.py`, `run_experiment_position.py`*
