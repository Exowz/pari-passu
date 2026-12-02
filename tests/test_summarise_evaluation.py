import math
import sys
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from summarise_evaluation import (
    arm_contrast,
    comparison_stats,
    condition_contrast,
    deduplicate,
    seed_win_rates,
)


def test_deduplicate_keeps_first_and_rejects_conflicts() -> None:
    games = pl.DataFrame(
        {
            "checkpoint_sha256": ["hash"] * 4,
            "condition": ["train", "train", "shuffled", "train"],
            "game_index": [0, 0, 0, 1],
            "win": [1, 1, 0, 0],
            "source": ["first", "duplicate", "other condition", "other game"],
        }
    )
    assert deduplicate(games)["source"].to_list() == ["first", "other condition", "other game"]
    conflict = games.with_columns(win=pl.Series([1, 0, 0, 0]))
    with pytest.raises(ValueError, match="Conflicting win values"):
        deduplicate(conflict)


def test_seed_win_rates_use_each_checkpoints_games_in_its_condition() -> None:
    games = pl.DataFrame(
        {
            "arm": ["glpe"] * 5,
            "condition": ["train", "train", "train", "train", "shuffled"],
            "seed": [0, 0, 0, 1, 0],
            "checkpoint_sha256": ["a", "a", "b", "c", "a"],
            "win": [1, 0, 1, 0, 0],
        }
    )
    rates = seed_win_rates(games).sort("condition", "seed", "checkpoint_sha256")
    assert rates.select("condition", "seed", "checkpoint_sha256", "games", "win_rate").rows() == [
        ("shuffled", 0, "a", 1, 0.0),
        ("train", 0, "a", 2, 0.5),
        ("train", 0, "b", 1, 1.0),
        ("train", 1, "c", 1, 0.0),
    ]


def test_condition_contrast_pairs_shared_indices_for_the_same_checkpoint() -> None:
    a = pl.DataFrame(
        {
            "seed": [0, 0, 0, 1],
            "checkpoint_sha256": ["a", "a", "a", "b"],
            "game_index": [0, 1, 2, 0],
            "engine_seed": [10, 11, 12, 10],
            "win": [0, 1, 1, 1],
        }
    )
    b = pl.DataFrame(
        {
            "seed": [0, 0, 0, 1],
            "checkpoint_sha256": ["a", "a", "a", "c"],
            "game_index": [3, 2, 1, 0],
            "engine_seed": [10, 20, 21, 10],
            "win": [1, 1, 0, 0],
        }
    )
    assert condition_contrast(a, b).rows() == [(0, 0.5, 2)]


def test_arm_contrast_pairs_training_seeds_and_shared_engine_seeds() -> None:
    a = pl.DataFrame(
        {
            "seed": [0, 0, 0, 1, 2],
            "game_index": [0, 1, 2, 0, 0],
            "engine_seed": [10, 11, 12, 10, 10],
            "win": [False, True, True, False, True],
        }
    )
    b = pl.DataFrame(
        {
            "seed": [0, 0, 0, 1, 3],
            "game_index": [0, 1, 2, 2, 0],
            "engine_seed": [11, 12, 13, 10, 10],
            "win": [False, True, True, True, False],
        }
    )
    pairs = arm_contrast(a, b)
    assert pairs.rows() == [(0, 0.5, 2), (1, -1.0, 1)]
    assert comparison_stats(pairs)["games_per_seed"] == 1.5


def test_five_seed_interval_matches_hand_calculation() -> None:
    pairs = pl.DataFrame({"diff": [0.0, 0.1, 0.2, 0.3, 0.4], "games": [10] * 5})
    stats = comparison_stats(pairs)
    half_width = 1.3444 * math.sqrt(0.10 / 4) / math.sqrt(5)
    assert stats["diff"] == pytest.approx(0.2)
    assert stats["ci_low"] == pytest.approx(0.2 - half_width)
    assert stats["ci_high"] == pytest.approx(0.2 + half_width)


@pytest.mark.parametrize(
    ("diffs", "expected"),
    [
        ([0.2, 0.3], True),
        ([-0.3, -0.2], True),
        ([-0.2, 0.3], False),
        ([0.0, 0.0], False),
        ([0.3], False),
        ([], False),
    ],
)
def test_excludes_zero(diffs: list[float], expected: bool) -> None:
    pairs = pl.DataFrame({"diff": diffs, "games": [10] * len(diffs)})
    stats = comparison_stats(pairs)
    assert stats["excludes_zero"] is expected
    if len(diffs) < 2:
        assert stats["ci_low"] is None
        assert stats["ci_high"] is None
