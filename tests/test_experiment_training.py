"""Device, checkpoint and curriculum coverage for the trainer."""

import hashlib
import sys
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
import polars as pl
import pytest
import torch
from gymnasium.vector import AsyncVectorEnv
from test_train import CONFIGS

import ofrl.train as trainer
from ofrl.agents.actor_critic import Policy
from ofrl.env.config import EnvConfig
from ofrl.env.openfront import make_vec_env
from ofrl.queue import Event, Manifest, Status
from ofrl.train_config import CurriculumStage, TrainConfig, apply_overrides, load_config


@pytest.mark.slow
def test_two_cpu_copies_match_single_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(CONFIGS / "smoke.toml", ["learner_device=cpu"])
    single = trainer.train(config, tmp_path)

    sync = trainer._sync_actor
    syncs = []

    def check_sync(learner: Policy, actor: Policy) -> None:
        assert actor is not learner
        sync(learner, actor)
        torch.testing.assert_close(actor.state_dict(), learner.state_dict(), rtol=0, atol=0)
        syncs.append(True)

    monkeypatch.setattr(trainer, "_sync_actor", check_sync)
    double = trainer.train(config, tmp_path, _force_actor_copy=True)
    assert len(syncs) == 3  # Initial copy and one after each of the two updates.
    expected = torch.load(single / "checkpoint.pt", weights_only=True)
    actual = torch.load(double / "checkpoint.pt", weights_only=True)
    torch.testing.assert_close(actual["policy"], expected["policy"], rtol=0, atol=0)


@pytest.mark.slow
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_hybrid_mps_checkpoint_is_on_cpu(tmp_path: Path) -> None:
    config = load_config(CONFIGS / "smoke.toml", ["actor_device=cpu", "learner_device=mps"])
    run = trainer.train(config, tmp_path)
    metrics = pl.read_parquet(run / "metrics.parquet")
    assert metrics["steps"].to_list() == [64, 128]
    for key in ("policy_loss", "value_loss", "rollout_seconds", "update_seconds"):
        assert metrics[key].is_finite().all()
    checkpoint = torch.load(run / "checkpoint.pt", weights_only=True)
    assert all(value.device.type == "cpu" for value in checkpoint["policy"].values())
    assert all(
        value.device.type == "cpu"
        for state in checkpoint["optimizer"]["state"].values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )
    cpu = config.model_copy(update={"learner_device": "cpu", "total_steps": 192})
    trainer.train(cpu, tmp_path, checkpoint)
    assert torch.load(run / "checkpoint.pt", weights_only=True)["steps"] == 192


@pytest.mark.slow
def test_snapshots_and_legacy_device_checkpoint(tmp_path: Path) -> None:
    saved_config = tmp_path / "legacy.toml"
    saved_config.write_text('device = "cpu"\n' + (CONFIGS / "smoke.toml").read_text())
    config = load_config(saved_config, ["snapshot_every_steps=128", "total_steps=192"])
    assert config.actor_device == config.learner_device == "cpu"
    assert TrainConfig.model_validate({"device": "auto"}).learner_device == "auto"
    # A run that ends before its snapshot interval still gets a final snapshot.
    run = trainer.train(config, tmp_path)
    snapshots = sorted((run / "snapshots").glob("*.pt"))
    assert [path.name for path in snapshots] == [
        "checkpoint_0000000128.pt",
        "checkpoint_0000000192.pt",
    ]
    for path, steps in zip(snapshots, (128, 192), strict=True):
        checkpoint = torch.load(path, weights_only=True)
        assert checkpoint["steps"] == steps
        policy = trainer.make_policy(config)
        policy.load_state_dict(checkpoint["policy"])
    legacy = torch.load(run / "checkpoint.pt", weights_only=True)
    legacy["config"].pop("actor_device")
    legacy["config"].pop("learner_device")
    legacy["config"]["device"] = "cpu"
    for key in ("stage", "stage_starts", "stage_outcomes"):
        legacy.pop(key)
    legacy_path = tmp_path / "legacy.pt"
    torch.save(legacy, legacy_path)
    restored = torch.load(legacy_path, map_location="cpu", weights_only=True)
    extended = TrainConfig.model_validate({**restored["config"], "total_steps": 256})
    portable_root = tmp_path / "other_machine"
    resumed = trainer.train(extended, portable_root, restored)
    assert torch.load(resumed / "checkpoint.pt", weights_only=True)["steps"] == 256
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{portable_root / 'mlflow.db'}")
    assert client.get_run(resumed.name).data.tags["resumed_from_run_id"] == run.name


@pytest.mark.slow
def test_curriculum_changes_env_and_resumes_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(
        CONFIGS / "smoke.toml",
        {
            "learner_device": "cpu",
            "snapshot_every_steps": 64,
            "total_steps": 128,
            "curriculum": [
                {"difficulty": "Easy", "until_steps": 64},
                {"difficulty": "Medium", "num_tribes": 5},
            ],
        },
    )
    settings = []

    def observed_make_vec(
        env: EnvConfig,
        workers: int,
        *,
        learner_handles_sigint: bool,
        engine_seed_offset: int,
        engine_max_ticks: int | None,
    ) -> AsyncVectorEnv:
        assert engine_max_ticks is None
        settings.append((env.difficulty, env.num_tribes, engine_seed_offset))
        return make_vec_env(
            env,
            workers,
            learner_handles_sigint=learner_handles_sigint,
            engine_seed_offset=engine_seed_offset,
        )

    monkeypatch.setattr(trainer, "make_vec_env", observed_make_vec)
    run = trainer.train(config, tmp_path)
    snapshots = sorted((run / "snapshots").glob("*.pt"))
    assert [path.name for path in snapshots] == [
        "checkpoint_0000000064.pt",
        "checkpoint_0000000128.pt",
    ]
    assert settings == [("Easy", 4, 2**32), ("Medium", 5, 2**33)]
    assert pl.read_parquet(run / "metrics.parquet")["stage"].to_list() == [0, 1]
    assert set(pl.read_parquet(run / "games.parquet")["stage"]) == {0, 1}
    early = torch.load(snapshots[0], weights_only=True)
    final = torch.load(snapshots[1], weights_only=True)
    assert early["stage"] == final["stage"] == 1
    for snapshot, steps in ((early, 64), (final, 128)):
        assert snapshot["observation_normalizer"]["moments.self.count"].item() == steps
        assert snapshot["reward_scaler"]["moments.count"].item() == steps
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    params = client.get_run(run.name).data.params
    assert params["stage_0_start_steps"] == "0"
    assert params["stage_1_start_steps"] == "64"
    assert [metric.value for metric in client.get_metric_history(run.name, "stage")] == [0, 1]

    settings.clear()
    resumed = trainer.train(config, tmp_path, early)
    assert resumed != run  # The later metric in the original run causes a fork.
    assert settings == [("Medium", 5, 2**33)]
    assert pl.read_parquet(resumed / "metrics.parquet")["stage"].to_list() == [1]


def test_promotion_requires_a_full_window_of_stage_games() -> None:
    stage = CurriculumStage(difficulty="Easy", promote_at=0.75, window=4)
    assert not trainer.should_promote(stage, 128, deque(["win", "win", "win"]))
    assert not trainer.should_promote(stage, 128, deque(["win", "win", "loss", "timeout"]))
    assert trainer.should_promote(stage, 128, deque(["loss", "win", "win", "win", "timeout"]))


def test_mps_checkpoint_can_resume_without_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert trainer.resolve_device("auto").type == "cpu"
    assert trainer.resolve_device("mps", resuming=True).type == "cpu"
    with pytest.raises(ValueError, match="MPS is unavailable"):
        trainer.resolve_device("mps")


@pytest.mark.parametrize(
    "curriculum",
    [
        [],
        [{"difficulty": "Easy"}, {"difficulty": "Hard"}],
        [{"difficulty": "Easy", "until_steps": 100}],
        [{"difficulty": "Easy", "until_steps": 100, "promote_at": 0.5}, {"difficulty": "Hard"}],
        [{"difficulty": "Easy", "until_steps": 200}, {"difficulty": "Hard"}],
        [{"difficulty": "Hard", "until_steps": 64}, {"difficulty": "Easy"}],
        [
            {"difficulty": "Easy", "until_steps": 100},
            {"difficulty": "Medium", "until_steps": 64},
            {"difficulty": "Hard"},
        ],
    ],
)
def test_invalid_curricula_are_rejected(curriculum: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match=r"[Cc]urriculum|stage"):
        TrainConfig.model_validate({"total_steps": 128, "curriculum": curriculum})


@pytest.mark.slow
def test_warm_start_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(
        CONFIGS / "smoke.toml", ["learner_device=cpu", "num_envs=1", "total_steps=32"]
    )
    source_run = trainer.train(config, tmp_path)
    source_path = source_run / "checkpoint.pt"
    source = torch.load(source_path, weights_only=True)
    warm = apply_overrides(
        config.model_dump(),
        {
            "init_from": str(source_path.relative_to(tmp_path)),
            "seed": 19,
            "env.max_ticks": None,
            "engine_max_ticks": 40,
        },
    )
    for field, value, difference in (
        ("model.encoder", "glpe", "encoder"),
        ("model.width", 64, "width"),
        ("env.max_neighbors", 32, "max_neighbors"),
        ("env.observation", "human", "observation"),
        ("env.neighbor_order", "arbitrary", "neighbor_order"),
    ):
        changed = apply_overrides(warm.model_dump(), {field: value})
        with pytest.raises(ValueError, match=f"{difference}: checkpoint="):
            trainer.train(changed, tmp_path)

    @contextmanager
    def stop_after_setup() -> Iterator[list[bool]]:
        yield [True]

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "_interrupt_flag", stop_after_setup)
        initialized_run = trainer.train(warm, tmp_path)
    assert initialized_run != source_run
    initialized_path = initialized_run / "checkpoint.pt"
    initialized = torch.load(initialized_path, weights_only=True)
    assert initialized["steps"] == initialized["updates"] == initialized["stage"] == 0
    assert initialized["optimizer"]["state"] == {}
    assert initialized["reward_scaler"]["moments.count"].item() == 0
    assert not torch.equal(initialized["torch_rng"], source["torch_rng"])
    for key in ("policy", "observation_normalizer"):
        torch.testing.assert_close(initialized[key], source[key], rtol=0, atol=0)
    assert initialized["config"]["init_from"] == warm.init_from
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    tags = client.get_run(initialized_run.name).data.tags
    assert tags["init_from"] == warm.init_from
    assert tags["init_from_checkpoint"] == str(source_path)
    assert tags["init_from_sha256"] == hashlib.sha256(source_path.read_bytes()).hexdigest()
    assert tags["init_from_steps"] == "32"

    source_path.unlink()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(initialized_path)])
    trainer.main()
    resumed = torch.load(initialized_path, weights_only=True)
    assert resumed["steps"] == 32
    assert resumed["updates"] == 1
    assert resumed["run_id"] == initialized["run_id"]
    assert resumed["config"]["init_from"] == warm.init_from
    assert resumed["observation_normalizer"]["moments.self.count"].item() == 64
    assert any(
        not torch.equal(weights, initialized["policy"][name])
        for name, weights in resumed["policy"].items()
    )


def test_init_from_uses_latest_completed_run(tmp_path: Path) -> None:
    manifest = Manifest(tmp_path)
    manifest.runs.mkdir()
    events: tuple[tuple[str, Status], ...] = (
        ("first", "completed"),
        ("second", "completed"),
        ("third", "running"),
    )
    for run_id, status in events:
        manifest.record(
            Event("source", "hash", status, 32, run_id, "t", "t", "log", "attempt", None)
        )
    manifest.record(
        Event("pending", "hash", "running", 0, "pending", "t", "t", "log", "attempt", None)
    )
    expected = manifest.runs / "second" / "checkpoint.pt"
    with pytest.raises(FileNotFoundError, match="Missing init_from checkpoint"):
        trainer._initial_checkpoint_path("source", tmp_path)
    expected.parent.mkdir()
    expected.touch()
    assert trainer._initial_checkpoint_path("source", tmp_path) == expected
    with pytest.raises(ValueError, match=r"pending.*no completed queue event"):
        trainer._initial_checkpoint_path("pending", tmp_path)


def test_repository_toml_loads() -> None:
    from ofrl.evaluate import load_plan as load_evaluation
    from ofrl.queue import load_plan as load_queue
    from ofrl.tune import load_plan as load_tune

    root = CONFIGS.parent
    for path in sorted(CONFIGS.rglob("*.toml")):
        load_config(path)
    for path in sorted((root / "plans").glob("*.toml")):
        if path.stem.startswith("eval_"):
            load_evaluation(path)
        elif path.stem == "tune":
            load_tune(path)
        else:
            load_queue(path, root)
