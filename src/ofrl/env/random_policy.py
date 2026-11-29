"""Mask-only uniform baseline over valid MultiDiscrete action triples."""

import numpy as np
from numpy.typing import NDArray

from ofrl.env.features import LAND_ACTION, SEA_ACTIONS, TROOP_FRACTIONS, ObservationArrays


def masked_random_actions(
    obs_batch: ObservationArrays, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Draw uniformly over legal triples, including ignored slots of targetless actions."""
    action_mask = obs_batch["action_mask"].astype(bool)
    present = obs_batch["neighbor_mask"].astype(bool)
    land = present & obs_batch["land_target_mask"].astype(bool)
    sea = present & obs_batch["sea_target_mask"].astype(bool)
    num_envs, max_neighbors = present.shape
    counts = np.full(action_mask.shape, max_neighbors, dtype=np.int64)
    counts[:, LAND_ACTION] = land.sum(axis=1)
    counts[:, SEA_ACTIONS] = sea.sum(axis=1, keepdims=True)
    counts *= action_mask
    cumulative = counts.cumsum(axis=1)
    # Every target choice has the same number of fraction buckets.
    draw = rng.integers(cumulative[:, -1])
    kinds = (cumulative > draw[:, None]).argmax(axis=1)
    rows = np.arange(num_envs)
    ranks = draw - cumulative[rows, kinds] + counts[rows, kinds]
    targets = ranks.copy()
    for i, kind in enumerate(kinds):
        if kind == LAND_ACTION:
            targets[i] = np.flatnonzero(land[i])[ranks[i]]
        elif kind in SEA_ACTIONS:
            targets[i] = np.flatnonzero(sea[i])[ranks[i]]
    buckets = rng.integers(len(TROOP_FRACTIONS), size=num_envs)
    return np.column_stack((kinds, targets, buckets))
