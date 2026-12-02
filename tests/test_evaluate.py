"""Check the evaluation CLI, paired games, resume and the CSV contract."""

import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from gymnasium.vector import AutoresetMode, SyncVectorEnv
from test_env import runs_unix_only
from test_train import CONFIGS

import ofrl.evaluate as evaluator
import ofrl.train as trainer
from ofrl.agents.policy import OpenFrontPolicy
from ofrl.env.bridge import Bridge, GameResponse, ResetConfig
from ofrl.env.config import EnvConfig
from ofrl.env.features import ObservationArrays
from ofrl.env.openfront import OpenFrontEnv, make_vec_env
from ofrl.evaluate import (
    _NUKE_COLUMNS,
    _SCHEMA,
    Condition,
    EvaluationPlan,
    _checkpoint_paths,
    _evaluation_env,
    engine_seed,
    fixed_slots,
    load_plan,
)
from ofrl.queue import Event, Manifest
from ofrl.train_config import load_config

ROOT = CONFIGS.parent


@runs_unix_only
@pytest.mark.slow
def test_evaluator_cli_paired_seeds_greedy_and_resume(
    tmp_path: Path,
) -> None:
    smoke = load_config(CONFIGS / "smoke.toml", ["learner_device=cpu", "snapshot_every_steps=64"])
    run = trainer.train(smoke, tmp_path)
    set_config = load_config(
        CONFIGS / "smoke.toml",
        ["learner_device=cpu", "model.encoder=deepsets", "env.max_ticks=null"],
    )
    set_run = trainer.train(set_config, tmp_path)
    plan = tmp_path / "tiny.toml"
    plan.write_text(
        f"""
checkpoints = [
  "runs/{run.name}/checkpoint.pt",
  "runs/{run.name}/snapshots/checkpoint_0000000128.pt",
  "runs/{set_run.name}/checkpoint.pt",
]
base_seed = 19
games = 3
num_envs = 2
max_ticks = 110
csv = "results/tiny.csv"
action_selection = "greedy"

[[conditions]]
name = "train"

[[conditions]]
name = "more_neighbors"
set_encoders_only = true
[conditions.overrides]
max_neighbors = 128
"""
    )

    def evaluate() -> str:
        return subprocess.check_output(
            [sys.executable, "-m", "ofrl.evaluate", str(plan)],
            cwd=tmp_path,
            text=True,
            timeout=60,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

    output = evaluate()
    assert output.count("requires a set encoder") == 2
    csv = tmp_path / "results/tiny.csv"
    frame = pl.read_csv(csv)
    assert frame.columns == list(_SCHEMA)
    assert frame.height == 12
    assert frame.select(_NUKE_COLUMNS.keys()).dtypes == [pl.Int64] * 5
    assert frame.select(_NUKE_COLUMNS.keys()).row(0) == (0, 0, 0, 0, 0)
    assert frame["observation"].to_list() == ["fair"] * 12
    train = frame.filter(pl.col("condition") == "train")
    seeds = [engine_seed(19, index) for index in range(3)]
    for name in train["checkpoint"].unique():
        assert train.filter(pl.col("checkpoint") == name)["engine_seed"].to_list() == seeds
    assert (
        frame.filter(pl.col("condition") == "more_neighbors")["max_neighbors"].to_list()
        == [128] * 3
    )
    assert frame["outcome"].to_list() == ["timeout"] * frame.height
    assert frame.filter(pl.col("encoder") == "mlp")["max_ticks"].to_list() == [100] * 6
    assert frame.filter(pl.col("encoder") == "deepsets")["max_ticks"].to_list() == [110] * 6
    assert frame["ticks_survived"].to_list() == frame["max_ticks"].to_list()
    assert frame["map"].to_list() == ["plains"] * frame.height
    assert (frame["raw_return"] - frame["potential_shaping"]).abs().max() == pytest.approx(0.0)
    identical = train.filter(pl.col("encoder") == "mlp").partition_by("checkpoint")
    assert (
        identical[0]
        .drop("checkpoint", "checkpoint_sha256")
        .equals(identical[1].drop("checkpoint", "checkpoint_sha256"))
    )

    training_seeds: set[int] = set()
    for worker in range(smoke.num_envs):
        env = OpenFrontEnv(smoke.stage_env(0), worker)
        try:
            for _ in range(4):
                _, info = env.reset()
                training_seeds.add(int(str(info["engine_seed"])))
        finally:
            env.close()
    assert training_seeds.isdisjoint(seeds)

    parquet = tmp_path / "results/raw/tiny.parquet"
    original = csv.read_bytes()
    mtime = parquet.stat().st_mtime_ns
    evaluate()
    assert parquet.stat().st_mtime_ns == mtime
    assert csv.read_bytes() == original

    # Resume older results with a missing game and a different worker count.
    rows = pl.read_parquet(parquet)
    omitted = rows.row(0, named=True)
    rows.filter(
        (pl.col("checkpoint") != omitted["checkpoint"])
        | (pl.col("condition") != omitted["condition"])
        | (pl.col("game_index") != omitted["game_index"])
    ).drop("observation", *_NUKE_COLUMNS).write_parquet(parquet)
    plan.write_text(plan.read_text().replace("num_envs = 2", "num_envs = 1"))
    evaluate()
    resumed = pl.read_parquet(parquet)
    assert resumed.select(_NUKE_COLUMNS.keys()).dtypes == [pl.Int64] * 5
    assert resumed.select(_NUKE_COLUMNS.keys()).row(resumed.height - 1) == tuple(
        omitted[name] for name in _NUKE_COLUMNS
    )
    assert all(resumed[name].null_count() == rows.height - 1 for name in _NUKE_COLUMNS)
    assert (
        resumed.drop(*_NUKE_COLUMNS)
        .sort("checkpoint", "checkpoint_sha256", "condition", "game_index")
        .equals(
            rows.drop(*_NUKE_COLUMNS).sort(
                "checkpoint", "checkpoint_sha256", "condition", "game_index"
            )
        )
    )


@pytest.mark.slow
def test_engine_only_evaluation_cap_preserves_training_observations() -> None:
    config = load_config(CONFIGS / "smoke.toml", ["env.max_ticks=null", "env.ticks_per_step=1"])
    eval_config = _evaluation_env(config, 0, Condition(name="train"))
    assert eval_config.max_ticks is None
    cap = 256
    action = np.zeros(3, dtype=np.int64)

    with closing(OpenFrontEnv(config.stage_env(0))) as training:
        expected, training_info = training.reset()
        seed = int(str(training_info["engine_seed"]))
        with closing(
            make_vec_env(eval_config, 1, game_seeds=[[seed]], engine_max_ticks=cap)
        ) as evaluation:
            actual_batch, info = evaluation.reset()
            assert info["engine_seed"][0] == seed
            for key, array in expected.items():
                np.testing.assert_array_equal(actual_batch[key][0], array)

            for step in range(1, cap + 1):
                expected, _, terminated, truncated, _ = training.step(action)
                assert not (terminated or truncated)
                actual_batch, _, eval_terminated, eval_truncated, info = evaluation.step(
                    action[None, :]
                )
                assert not eval_terminated[0]
                assert bool(eval_truncated[0]) == (step == cap)
                actual = (
                    info["final_obs"][0]
                    if eval_truncated[0]
                    else {key: batch[0] for key, batch in actual_batch.items()}
                )
                for key, array in expected.items():
                    np.testing.assert_array_equal(actual[key], array)
            assert info["final_info"]["outcome"][0] == "timeout"


@pytest.mark.slow
def test_training_engine_cap_preserves_tick_feature() -> None:
    config = load_config(CONFIGS / "smoke.toml", ["env.max_ticks=null", "env.ticks_per_step=1"])
    cap = 24
    capped = config.model_copy(update={"engine_max_ticks": cap, "num_envs": 1})
    action = np.zeros(3, dtype=np.int64)
    with closing(OpenFrontEnv(config.stage_env(0))) as training:
        expected, training_info = training.reset()
    with closing(trainer._make_env(capped, 0, 0)) as training:
        actual_batch, info = training.reset()
        assert info["engine_seed"][0] == training_info["engine_seed"]
        for key, array in expected.items():
            np.testing.assert_array_equal(actual_batch[key][0], array)
        for step in range(1, cap + 1):
            actual_batch, _, terminated, truncated, info = training.step(action[None, :])
            assert not terminated[0]
            assert bool(truncated[0]) == (step == cap)
            actual = (
                info["final_obs"][0]
                if truncated[0]
                else {key: batch[0] for key, batch in actual_batch.items()}
            )
            assert actual["self"][26] == pytest.approx(step / (step + 1000))
        assert info["final_info"]["episode_stats"][0]["ticksSurvived"] == cap


@pytest.mark.slow
def test_fair_evaluation_counts_inbound_nuke(monkeypatch: pytest.MonkeyPatch) -> None:
    class NukeBridge(Bridge):
        def reset(self, config: ResetConfig) -> GameResponse:
            return super().reset({**config, "testNuke": {"nation": 0, "type": "atomBomb"}})

    class NukeEnv(OpenFrontEnv):
        def reset(
            self, *, seed: int | None = None, options: dict[str, object] | None = None
        ) -> tuple[ObservationArrays, dict[str, object]]:
            if self._bridge is None:
                self._bridge = NukeBridge(_test_nuke=True)
            return super().reset(seed=seed, options=options)

    def test_env(
        config: EnvConfig,
        workers: int,
        *,
        learner_handles_sigint: bool,
        game_seeds: list[list[int]],
        engine_max_ticks: int,
        collect_nuke_metrics: bool,
    ) -> SyncVectorEnv:
        assert workers == 1 and learner_handles_sigint
        return SyncVectorEnv(
            [
                lambda: NukeEnv(
                    config,
                    game_seeds=game_seeds[0],
                    engine_max_ticks=engine_max_ticks,
                    collect_nuke_metrics=collect_nuke_metrics,
                )
            ],
            autoreset_mode=AutoresetMode.SAME_STEP,
        )

    monkeypatch.setattr(evaluator, "make_vec_env", test_env)
    config = load_config(
        CONFIGS / "smoke.toml",
        [
            "env.maps=['big_plains']",
            "env.num_nations=1",
            "env.num_tribes=0",
            "env.ticks_per_step=2",
        ],
    )
    policy = trainer.make_policy(config)
    assert isinstance(policy, OpenFrontPolicy)
    env = config.stage_env(0)
    assert env.observation == "fair"
    plan = EvaluationPlan(
        checkpoints=["unused.pt"],
        conditions=[Condition(name="train")],
        csv=Path("unused.csv"),
        base_seed=0,
        games=1,
        num_envs=1,
        action_selection="greedy",
    )
    [rows] = evaluator._games(policy, {}, env, plan, [0], [False], engine_max_ticks=120)
    [row] = rows
    assert row["nuke_warning_steps"] > 0
    assert row["max_inbound_nukes"] == 1
    assert row["max_neighbor_silo_level"] == 1
    assert row["silos_built"] == row["sam_launchers_built"] == 0


def test_phase_b_plan_loads() -> None:
    plan = load_plan(ROOT / "plans/eval_phase_b.toml")
    assert plan.games == 200
    assert [condition.name for condition in plan.conditions] == [
        "train",
        "shuffled",
        "hard",
        "unseen_pangaea",
        "unseen_oceania",
        "more_neighbors",
        "crowded",
        "crowded_more_neighbors",
    ]
    assert plan.queue_plan == [Path("plans/phase_a.toml"), Path("plans/phase_b_train.toml")]


def test_order_plan_pairs_with_phase_b_plan() -> None:
    order = load_plan(ROOT / "plans/eval_order.toml")
    phase_b = load_plan(ROOT / "plans/eval_phase_b.toml")
    assert [condition.overrides for condition in order.conditions] == [
        {"neighbor_order": "arbitrary"},
        {"neighbor_order": "sorted"},
    ]
    assert order.csv != phase_b.csv
    for field in ("base_seed", "games", "max_ticks", "action_selection", "queue_plan"):
        assert getattr(order, field) == getattr(phase_b, field)


def test_queue_plans_select_completed_runs_from_every_plan(tmp_path: Path) -> None:
    (tmp_path / "smoke.toml").write_text((CONFIGS / "smoke.toml").read_text())
    for plan_name, stem in (("a.toml", "alpha"), ("b.toml", "beta")):
        (tmp_path / plan_name).write_text(
            f'[[jobs]]\nconfig = "smoke.toml"\nseeds = [0]\nname = "{stem}{{seed}}"\n'
        )
    manifest = Manifest(tmp_path)
    for run_name, run_id in (("alpha0", "runa"), ("beta0", "runb"), ("other0", "runc")):
        (tmp_path / "runs" / run_id).mkdir(parents=True)
        (tmp_path / "runs" / run_id / "checkpoint.pt").touch()
        manifest.record(
            Event(run_name, "hash", "completed", 1, run_id, "t", "t", "log", "attempt", None)
        )
    (tmp_path / "runs" / "rund").mkdir()
    (tmp_path / "runs" / "rund" / "checkpoint.pt").touch()

    def selected(queue_plan: object) -> list[str]:
        plan = EvaluationPlan.model_validate(
            {
                "checkpoints": ["runs/*/checkpoint.pt"],
                "conditions": [{"name": "train"}],
                "csv": "out.csv",
                "base_seed": 1,
                "queue_plan": queue_plan,
            }
        )
        return [path.parent.name for path in _checkpoint_paths(plan, tmp_path)]

    assert selected("a.toml") == ["runa"]
    assert selected(["a.toml", "b.toml"]) == ["runa", "runb"]
    assert selected(None) == ["runa", "runb", "runc", "rund"]


def test_phase_c_plan_loads() -> None:
    plan = load_plan(ROOT / "plans/eval_phase_c.toml")
    assert [condition.name for condition in plan.conditions] == [
        "easy",
        "medium",
        "hard",
        "impossible",
    ]
    assert plan.queue_plan == [Path("plans/phase_c_train.toml")]


def test_phase_c_order_plan_pairs_with_phase_c_plan() -> None:
    order = load_plan(ROOT / "plans/eval_phase_c_order.toml")
    phase_c = load_plan(ROOT / "plans/eval_phase_c.toml")
    assert [condition.overrides for condition in order.conditions] == [
        {"difficulty": difficulty, "neighbor_order": neighbor_order}
        for difficulty in ("Medium", "Hard")
        for neighbor_order in ("shuffled", "arbitrary")
    ]
    assert order.csv != phase_c.csv
    for field in ("base_seed", "games", "max_ticks", "action_selection", "queue_plan"):
        assert getattr(order, field) == getattr(phase_c, field)


def test_world_plan_keeps_training_tick_feature() -> None:
    plan = load_plan(ROOT / "plans/eval_world.toml")
    assert plan.queue_plan == [Path("plans/phase_a.toml")]
    assert [condition.overrides for condition in plan.conditions] == [
        {"maps": ["world"]},
        {"maps": ["world"], "neighbor_order": "shuffled"},
    ]
    assert all("max_ticks" not in condition.overrides for condition in plan.conditions)
    assert plan.max_ticks == 15_000


def test_world_c_plan_loads() -> None:
    plan = load_plan(ROOT / "plans/eval_world_c.toml")
    assert plan.queue_plan == [Path("plans/world_train.toml")]
    assert [condition.name for condition in plan.conditions] == [
        "world_medium",
        "world_hard",
        "world_medium_shuffled",
        "world_online",
    ]
    assert all("max_ticks" not in condition.overrides for condition in plan.conditions)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (["model.encoder=mlp"], True),
        (["model.encoder=mlp", "model.target_head=pointer"], True),
        (["model.encoder=glpe"], False),
        (["model.encoder=glpe", "model.target_head=slot"], True),
    ],
)
def test_fixed_slots_covers_slot_heads(overrides: list[str], expected: bool) -> None:
    config = load_config(CONFIGS / "smoke.toml", ["learner_device=cpu", *overrides])
    assert fixed_slots(config) is expected
