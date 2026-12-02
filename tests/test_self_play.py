"""Frozen opponents, paired evaluation, and training transitions."""

import hashlib
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from ofrl.env import openfront
from ofrl.env.bridge import Action, Bridge, GameResponse, Observation, ResetConfig, StepResponse
from ofrl.env.config import EnvConfig, SelfPlayConfig
from ofrl.env.openfront import OpenFrontEnv
from ofrl.env.self_play import OpponentPool
from ofrl.evaluate import Condition, EvaluationPlan, _evaluate
from ofrl.queue import load_plan
from ofrl.train import make_policy, train
from ofrl.train_config import TrainConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def _checkpoint(path: Path, *, glpe: bool = False, steps: int = 10) -> Path:
    config = TrainConfig.model_validate(
        {
            "env": {
                "observation": "human" if glpe else "fair",
                "neighbor_order": "arbitrary" if glpe else "sorted",
                "max_neighbors": 24 if glpe else 16,
            },
            "model": {"encoder": "glpe" if glpe else "mlp", "width": 16},
        }
    )
    torch.save(
        {
            "config": config.model_dump(mode="json"),
            "steps": steps,
            "policy": make_policy(config).state_dict(),
        },
        path,
    )
    return path


def test_pool_refresh_and_frozen_cache(tmp_path: Path) -> None:
    initial = _checkpoint(tmp_path / "initial.pt", steps=9_000)
    snapshots = tmp_path / "snapshots"
    pool = OpponentPool(
        SelfPlayConfig(opponents=2, pool=str(snapshots), latest_share=1, refresh_games=2),
        initial,
        paired=False,
    )
    with pytest.raises(ValueError, match="checkpoint pool is empty"):
        OpponentPool(pool.config, None, paired=False).reset(np.random.SeedSequence(0), None)
    pool.reset(np.random.SeedSequence(0), None)
    cached_initial = pool.cache[initial]
    assert [opponent.path for opponent in pool.lineup] == [initial, initial]
    snapshots.mkdir()
    new = _checkpoint(snapshots / "checkpoint_0000000100.pt", steps=100)
    pool.reset(np.random.SeedSequence(1), None)
    assert [opponent.path for opponent in pool.lineup] == [initial, initial]
    pool.reset(np.random.SeedSequence(2), None)
    assert [opponent.path for opponent in pool.lineup] == [new, new]
    assert pool.paths == [initial, new]
    assert pool.cache[initial] is cached_initial


def test_existing_queue_job_digests_are_unchanged() -> None:
    plans = (
        "phase_a",
        "phase_a_tuned",
        "phase_b_train",
        "phase_c_train",
        "phase_d_ablations",
        "world_train",
    )
    rows = [
        (path.name, job.name, job.digest)
        for name in plans
        for path in [ROOT / "plans" / f"{name}.toml"]
        for job in load_plan(path, ROOT)
    ]
    assert len(rows) == 135
    assert hashlib.sha256(repr(rows).encode()).hexdigest() == (
        "44b85fecbd646afa565a02e600e519d72059d38c1172b5a8d11fecf587eb6af8"
    )


def test_disabled_self_play_preserves_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[ResetConfig] = []

    class RecordingBridge(Bridge):
        def reset(self, config: ResetConfig) -> GameResponse:
            requests.append(config)
            return super().reset(config)

    monkeypatch.setattr(openfront, "Bridge", RecordingBridge)
    entries = []
    for config in (EnvConfig(), EnvConfig(self_play=None)):
        with closing(OpenFrontEnv(config)) as env:
            entries.append(env.reset(seed=7))
    assert (
        requests[0]
        == requests[1]
        == {
            "map": "plains",
            "numAgents": 1,
            "numNations": 0,
            "numTribes": 8,
            "difficulty": "Medium",
            "rewardWeights": EnvConfig().reward_weights.bridge_weights(),
            "seed": int(np.random.SeedSequence(7, spawn_key=(0,)).generate_state(1)[0]),
        }
    )
    assert entries[0][1] == entries[1][1]
    for key, array in entries[0][0].items():
        np.testing.assert_array_equal(array, entries[1][0][key])


def test_heterogeneous_opponents_and_learner_death(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlp = _checkpoint(tmp_path / "mlp.pt")
    glpe = _checkpoint(tmp_path / "glpe.pt", glpe=True, steps=20)
    steps = 0

    class RecordingBridge(Bridge):
        def reset(self, config: ResetConfig) -> GameResponse:
            assert config.get("numAgents") == 3
            return super().reset(config)

        def step(self, actions: Sequence[Action], ticks_per_step: int = 10) -> StepResponse:
            nonlocal steps
            assert len(actions) == 3
            response = super().step(actions, ticks_per_step)
            steps += 1
            if steps == 12:
                response["rewards"] = [5.0, 10.0, 20.0]
                response["terminated"] = [True, False, False]
                response["gameInfo"]["outcome"] = ["loss", None, None]
            return response

    from ofrl.env import self_play

    original = self_play.decode_action
    decoded = []

    def checked_decode(
        action: object,
        ordered_ids: Sequence[str],
        raw_obs: Observation,
        *,
        max_neighbors: int | None = None,
        info: dict[str, bool] | None = None,
    ) -> Action:
        result = original(action, ordered_ids, raw_obs, max_neighbors=max_neighbors, info=info)
        assert info is not None and not info.get("invalid_action")
        decoded.append(result["type"])
        return result

    monkeypatch.setattr(openfront, "Bridge", RecordingBridge)
    monkeypatch.setattr(self_play, "decode_action", checked_decode)
    cfg = EnvConfig(self_play=SelfPlayConfig(opponents=2, pool=(str(mlp), str(glpe))))
    with closing(OpenFrontEnv(cfg, game_seeds=[202], game_indices=[0])) as env:
        env.reset()
        action = np.zeros(3, dtype=np.int64)
        for _ in range(11):
            _, _, terminated, truncated, _ = env.step(action)
            assert not terminated and not truncated
        _, reward, terminated, truncated, info = env.step(action)
        assert reward == 5.0 and terminated and not truncated
        assert info["outcome"] == "loss"
        assert info["agent_outcomes"] == ("loss", None, None)
        assert info["opponent_checkpoints"] == (
            {"path": str(mlp), "steps": 10},
            {"path": str(glpe), "steps": 20},
        )
        assert len(decoded) == 24


@pytest.mark.slow
def test_fixed_opponents_are_paired_across_worker_counts(tmp_path: Path) -> None:
    learner = _checkpoint(tmp_path / "learner.pt")
    first = _checkpoint(tmp_path / "first.pt", glpe=True)
    second = _checkpoint(tmp_path / "second.pt")
    plan = EvaluationPlan(
        checkpoints=[learner.name],
        csv=Path("games.csv"),
        base_seed=317,
        games=3,
        num_envs=1,
        max_ticks=80,
        conditions=[
            Condition(
                name="paired",
                self_play=SelfPlayConfig(
                    opponents=1, pool=(first.name, second.name), latest_share=1
                ),
            )
        ],
    )
    a = _evaluate(plan, tmp_path, tmp_path / "a.parquet", [False]).sort("game_index")
    b = _evaluate(
        plan.model_copy(update={"num_envs": 2}), tmp_path, tmp_path / "b.parquet", [False]
    ).sort("game_index")
    assert a.equals(b)
    assert a["agent_1_checkpoint"].to_list() == [str(first), str(second), str(first)]
    assert a["agent_0_outcome"].to_list() == a["outcome"].to_list()


@pytest.mark.slow
def test_training_promotes_to_self_play(tmp_path: Path) -> None:
    smoke = load_config(ROOT / "configs/smoke.toml", ["learner_device=cpu"])
    start = train(smoke, tmp_path)
    config = load_config(
        ROOT / "configs/smoke.toml",
        {
            "learner_device": "cpu",
            "total_steps": 2048,
            "init_from": str(start / "checkpoint.pt"),
            "snapshot_every_steps": 512,
            "curriculum": [
                {"difficulty": "Easy", "until_steps": 128},
                {"difficulty": "Easy", "self_play": {"opponents": 2, "pool": "self"}},
            ],
        },
    )
    run = train(config, tmp_path)
    games = pl.read_parquet(run / "games.parquet")
    assert games.filter(pl.col("stage") == 0)["opponent_checkpoints"].null_count() > 0
    played = games.filter(pl.col("stage") == 1)
    assert played.height > 0
    assert played["opponent_checkpoints"].list.len().to_list() == [2] * played.height
    assert played["agent_outcomes"].list.first().to_list() == played["outcome"].to_list()
    assert any(
        Path(opponent["path"]).parent == run / "snapshots"
        for lineup in played["opponent_checkpoints"].to_list()
        for opponent in lineup
    )
