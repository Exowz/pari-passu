"""Regression tests for recording and cloning OpenFront demonstrations."""

from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pytest
import torch

from ofrl.agents.normalize import RewardScaler
from ofrl.bc import clone, load_samples
from ofrl.demos import DEMO_SEED_MIN, observation_schema, record
from ofrl.env.bridge import Action, Bridge, Demonstration, ResetConfig
from ofrl.env.config import EnvConfig
from ofrl.env.features import encode_demonstration
from ofrl.env.openfront import OpenFrontEnv
from ofrl.evaluate import load_plan as load_evaluation
from ofrl.queue import load_plan
from ofrl.train import _warm_start, make_policy
from ofrl.train_config import load_config
from ofrl.tune import load_plan as load_tuning

ROOT = Path(__file__).resolve().parents[1]


def test_demonstrator_preserves_spawn_and_ignores_actions() -> None:
    config: ResetConfig = {
        "map": "big_plains",
        "seed": DEMO_SEED_MIN,
        "numNations": 4,
        "numTribes": 11,
        "maxTicks": 60,
    }
    with Bridge() as bridge:
        baseline = bridge.reset(config)
        baseline_step = bridge.step([{"type": "noop"}])
        assert "demonstration" not in baseline_step
        config["demonstrator"] = {"difficulty": "Medium"}
        assert bridge.reset(config) == baseline
        first = [bridge.step([{"type": "noop"}]) for _ in range(6)]
        assert any(
            step["demonstration"]["decisions"] or step["demonstration"]["untranslated"]
            for step in first
            if "demonstration" in step
        )
        assert bridge.reset(config) == baseline
        attack: Action = {
            "type": "attack",
            "targetPlayerId": baseline["obs"][0]["neighbors"][0]["id"],
            "troopFraction": 1.0,
        }
        assert [bridge.step([attack]) for _ in range(6)] == first
        del config["demonstrator"]
        assert bridge.reset(config) == baseline
        assert bridge.step([{"type": "noop"}]) == baseline_step


@pytest.mark.parametrize("order", ["sorted", "shuffled"])
def test_attack_label_uses_pre_step_neighbor_order(order: str) -> None:
    config = EnvConfig.model_validate(
        {
            "maps": ["big_plains"],
            "max_ticks": 600,
            "num_nations": 4,
            "num_tribes": 11,
            "neighbor_order": order,
        }
    )
    env = OpenFrontEnv(config, game_seeds=[DEMO_SEED_MIN], demonstrator="Medium")
    try:
        obs, info = env.reset()
        done = False
        attack_labels = 0
        while not done:
            ids = cast(tuple[str, ...], info["neighbor_ids"])
            next_obs, _, terminated, truncated, info = env.step(np.zeros(3, dtype=np.int64))
            demo = cast(Demonstration, info["demonstration"])
            for decision in demo["decisions"]:
                action = decision["action"]
                label = encode_demonstration(action, ids, obs)
                if label is not None and label[0] == 1:
                    _, slot, _ = label
                    assert ids[slot] == action.get("targetPlayerId")
                    assert obs["action_mask"][1] and obs["land_target_mask"][slot]
                    attack_labels += 1
            obs = next_obs
            done = terminated or truncated
        assert attack_labels
    finally:
        env.close()


def test_recording_is_reproducible(tmp_path: Path) -> None:
    config = EnvConfig(max_ticks=120, num_tribes=4, neighbor_order="shuffled", observation="human")
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    assert record(config, first, games=2) == record(config, second, games=2)
    frame = pl.read_parquet(first)
    assert frame.equals(pl.read_parquet(second))
    assert pl.read_parquet_metadata(first)["ofrl.demonstrator"] == "Medium"
    for row in frame.iter_rows(named=True):
        kind = row["kind"]
        if kind is not None:
            assert row["action_mask"][kind]
        if kind in (1, 2):
            mask = "land_target_mask" if kind == 1 else "sea_target_mask"
            assert row[mask][row["target"]]
            assert row["neighbor_mask"][row["target"]]


def test_cloning_learns_all_heads_and_warm_starts(tmp_path: Path) -> None:
    config = load_config(
        ROOT / "configs/smoke.toml",
        ["env.max_neighbors=2", "ppo.learning_rate=0.01", "ppo.gamma=0.5", "scale_rewards=false"],
    )
    env = config.env
    assert isinstance(env, EnvConfig)
    rows: list[dict[str, object]] = []
    for seed in range(10):
        for step in range(20):
            kind, target, bucket = step % 2 + 1, step // 2 % 2, step // 4
            rows.append(
                {
                    "seed": seed,
                    "step": step,
                    "reward": 1.0,
                    "kind": kind,
                    "target": target,
                    "bucket": bucket,
                    "self": [float(kind), float(target), float(bucket), *([0.0] * 31)],
                    "neighbors": [[0.0] * 11, [0.0] * 11],
                    "neighbor_mask": [1, 1],
                    "action_mask": [1, 1, 1, *([0] * 14)],
                    "land_target_mask": [1, 1],
                    "sea_target_mask": [1, 1],
                }
            )
    demos = tmp_path / "synthetic.parquet"
    pl.DataFrame(rows).cast(pl.Schema(observation_schema(env))).write_parquet(demos)
    samples = load_samples(demos, config)
    assert len(samples.validation_indices) == 20
    assert len(set((samples.validation_indices // 20).tolist())) == 1
    torch.testing.assert_close(samples.returns[18:21], torch.tensor([1.5, 1.0, 2.0]))
    out = tmp_path / "runs" / "bc" / "synthetic"
    metrics = clone(config, demos, out, root=tmp_path, epochs=40, patience=8, batch_size=32)
    for head in ("type", "target", "troops"):
        assert metrics[f"train_{head}_accuracy"] >= 0.99
        assert metrics[f"validation_{head}_accuracy"] >= 0.99
    for split in ("train", "validation"):
        assert metrics[f"{split}_expert_non_noop_rate"] == 1
        assert metrics[f"{split}_clone_non_noop_probability"] >= 0.99
        assert metrics[f"{split}_non_noop_recall"] >= 0.99
    assert metrics["reward_scale"] == 1
    policy = make_policy(config)
    normalizer, _ = _warm_start("runs/bc/synthetic", tmp_path, config, policy)
    assert normalizer is not None
    assert normalizer["moments.self.count"].item() == len(samples.train_indices)
    wrong = load_config(
        ROOT / "configs/smoke.toml", ["env.max_neighbors=2", 'model.encoder="glpe"']
    )
    with pytest.raises(ValueError, match=r"Incompatible init_from.*encoder"):
        _warm_start("runs/bc/synthetic", tmp_path, wrong, make_policy(wrong))


def test_all_plans_and_configs_load() -> None:
    for path in (ROOT / "configs").rglob("*.toml"):
        load_config(path)
    for path in (ROOT / "plans").glob("*.toml"):
        if path.name.startswith("eval_"):
            load_evaluation(path)
        elif path.name == "tune.toml":
            load_tuning(path)
        else:
            load_plan(path, ROOT)
    jobs = load_plan(ROOT / "plans/bc_train.toml", ROOT)
    assert {job.config.run_name for job in jobs} == {
        f"bc_{variant}_seed{seed}" for variant in ("glpe", "mlp_sorted") for seed in range(5)
    }


def test_cloning_scales_returns_using_only_training_games(tmp_path: Path) -> None:
    config = load_config(
        ROOT / "configs/smoke.toml", ["env.max_neighbors=1", "ppo.gamma=0.5", "scale_rewards=true"]
    )
    env = config.env
    assert isinstance(env, EnvConfig)
    by_seed = {1: [1.0, 3.0], 2: [20.0, 40.0], 3: [2.0, 6.0]}
    rows = [
        {
            "seed": seed,
            "step": step,
            "reward": reward,
            "kind": 0,
            "target": 0,
            "bucket": 0,
            "self": [0.0] * 34,
            "neighbors": [[0.0] * 11],
            "neighbor_mask": [0],
            "action_mask": [1, *([0] * 16)],
            "land_target_mask": [0],
            "sea_target_mask": [0],
        }
        for seed, rewards in by_seed.items()
        for step, reward in enumerate(rewards)
    ]
    demos = tmp_path / "rewards.parquet"
    pl.DataFrame(rows[::-1]).cast(pl.Schema(observation_schema(env))).write_parquet(demos)
    samples = load_samples(demos, config)
    training_seeds = sorted({i // 2 + 1 for i in samples.train_indices.tolist()})
    scaler = RewardScaler(config.ppo.gamma)
    for seed in training_seeds:
        scaler.scale(torch.tensor(by_seed[seed])[:, None], torch.tensor([[False], [True]]))
    assert samples.reward_scale == pytest.approx(scaler.denominator.item())
    raw_returns = torch.tensor(
        [value for first, last in by_seed.values() for value in (first + 0.5 * last, last)]
    )
    torch.testing.assert_close(samples.returns, raw_returns / scaler.denominator)
