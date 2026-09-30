"""Bootstrap helpers shared by the Claude-stage analyses.

Percentile intervals, 20,000 replicates. Resampling keeps the sampling
structure: training seeds are drawn independently within each arm, evaluation
decks (or source games) are drawn once per replicate and applied to every arm,
mode and checkpoint.
"""
from __future__ import annotations

import numpy as np

REPLICATES = 20000
RNG_SEED = 20261001


def interval(samples, level=0.95):
    lo, hi = np.percentile(samples, [50 * (1 - level), 100 - 50 * (1 - level)])
    return [float(lo), float(hi)]


def summarize(point, samples):
    return {"estimate": float(point), "ci95": interval(samples)}


def cluster_weights(rng, n, size):
    """Multinomial resampling weights for n clusters, `size` replicates."""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=size).astype(np.float64)


def seed_indices(rng, n, size):
    return rng.integers(0, n, size=(size, n))


def arm_mean_samples(values, deck_weights, seed_index):
    """values: array [seed, deck] (deck-level means for one arm and one cell).
    Returns replicate means after resampling seeds and decks."""
    # per replicate: weighted deck mean for each seed, then mean over drawn seeds
    per_seed = values @ deck_weights.T / deck_weights.sum(axis=1)   # [seed, rep]
    reps = np.arange(deck_weights.shape[0])
    return per_seed[seed_index, reps[:, None]].mean(axis=1)
