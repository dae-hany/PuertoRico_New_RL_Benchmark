# ActionValueAgent (AVA) — implementation reference

English reference for the heuristic baseline, replacing an internal
Korean-language design note. The **authoritative source is the code**:
`agents/action_value_agent.py`; class-level constants sit at the top of
`ActionValueAgent`, and each `bonus(a)` term is one `_*_bonus` method.
This document maps the paper's description (Supplementary, "ActionValueAgent
(AVA) Details") onto those symbols.

## Structure

For every legal action `a` in state `s`:

```
score(a) = H(s) + bonus(a),      act = argmax_a score(a)
H(s)     = V_realized(s) + decay · V_potential(s),   decay = 1 − game_progress
```

- `H(s)` — `_compute_heuristic`: realized VP (chips + building VP + activated
  large-building bonuses) plus decayed potential value (goods, doubloons,
  production capacity, commercial buildings, infrastructure).
- `bonus(a)` — per-action increments, dispatched by phase in
  `_estimate_action_value`: `_role_selection_bonus`, `_plantation_bonus`,
  `_building_bonus`, `_shipping_bonus`, `_store_bonus`, `_trade_bonus`.
- Role selection uses only the selector's own state (empty slots, doubloons,
  production capacity, held goods, doubloons accrued on the role) — AVA is
  the self-gain (Δ⁺) approximation baseline of the paper and never models Ξ.

## Key constants (names as in code)

| Constant | Value | Meaning |
|---|---|---|
| `_DOUBLOON_TO_VP` | 0.25 | doubloon → VP conversion (4 doubloons ≈ 1 VP) |
| `_SHIPPING_SUCCESS_PROB` | 0.7 | conservative probability that held goods ship |
| `_EXPECTED_ROLE_USES_BASE` | 51/6 ≈ 8.5 | expected uses per role under a uniform-selection assumption |
| `_GOOD_TRADE_PRICES` | 0/1/2/3/4 | trading-house prices (corn…coffee) |
| `_GOOD_UNIT_VALUES` | 1.0 each | holding value of a good, `max(1.0, price·0.25)` |
| `_GOOD_TRADE_BONUS` | per good | selling-intent increment used by `_trade_bonus` |
| `_COMMERCIAL_ABILITY_VALUES` | per building | e.g. Small Market = 0.25 (its +1 doubloon) |
| `_BUILDING_TO_ROLE` | map | which role activates each building's ability |
| `COLONIST_DISCOUNT` (in `_compute_infrastructure_value`) | 0.5 | value haircut for unoccupied slots |

Whether the doubloons accrued on an unselected role count toward the role
bonus is a constructor flag (`use_role_doubloon_value`, default on), separated
for ablation. During BC data collection a 10% ε-greedy is enabled
(`epsilon=0.10`, private RNG); ε is **disabled at evaluation** (see
`CHANGES.md`, defect D4).

`ActionValueAgentSimple` is the same agent with `bonus(a)` replaced by an
infinitesimal random tie-break — i.e. pure `H(s)` greedy; it is not used in
any published table.

## Known, disclosed limitation

The Wharf's ability is under-valued by the shipping heuristic (internal
defect 11). It is deliberately **left unfixed** so the baseline is identical
before and after the revision; the decision was locked in the preregistration
addendum (decision ⑥) before any rerun result was viewed.
