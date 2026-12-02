"""End-to-end exercises for the real trainer and its outputs."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import mlflow
import polars as pl
import pytest
import torch
from gymnasium.vector import AsyncVectorEnv
from test_env import _PidOpenFrontEnv, _process_exists, _wait_until, unix_only

import ofrl.env.openfront as openfront
import ofrl.train as trainer
from ofrl.env.config import EnvConfig
from ofrl.train_config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.slow
def test_openfront_trainer_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nodes: set[int] = set()

    class ObservedVectorEnv(AsyncVectorEnv):
        def close_extras(self, timeout: float | None = None, terminate: bool = False) -> None:
            nodes.update(self.get_attr("node_pid"))
            super().close_extras(timeout=timeout, terminate=terminate)

    def make_vec_env(
        config: EnvConfig,
        num_envs: int,
        *,
        learner_handles_sigint: bool = False,
        engine_seed_offset: int = 0,
        engine_max_ticks: int | None = None,
    ) -> AsyncVectorEnv:
        monkeypatch.setattr(openfront, "AsyncVectorEnv", ObservedVectorEnv)
        return openfront.make_vec_env(
            config,
            num_envs,
            learner_handles_sigint=learner_handles_sigint,
            engine_seed_offset=engine_seed_offset,
            engine_max_ticks=engine_max_ticks,
        )

    monkeypatch.setattr(openfront, "OpenFrontEnv", _PidOpenFrontEnv)
    monkeypatch.setattr(trainer, "make_vec_env", make_vec_env)
    config = load_config(CONFIGS / "smoke.toml")
    run = trainer.train(config, tmp_path)

    metrics_path = run / "metrics.parquet"
    games_path = run / "games.parquet"
    checkpoint_path = run / "checkpoint.pt"
    metrics = pl.read_parquet(metrics_path)
    games = pl.read_parquet(games_path)
    assert metrics["steps"].to_list() == [64, 128]
    assert metrics["invalid_action_rate"].sum() == 0
    assert games.height > 0
    assert games["outcome"].to_list() == ["timeout"] * games.height
    shaping = games["reward_components"].struct.field("potentialShaping")
    torch.testing.assert_close(
        torch.tensor(games["raw_return"].to_list()), torch.tensor(shaping.to_list())
    )
    min_ticks = games["episode_stats"].struct.field("ticksSurvived").min()
    assert isinstance(min_ticks, int) and min_ticks >= 100

    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert checkpoint["steps"] == 128
    assert checkpoint["observation_normalizer"]["moments.self.count"].item() == 128
    assert checkpoint["reward_scaler"]["moments.count"].item() == 128
    continued = config.model_copy(update={"total_steps": 192})
    assert trainer.train(continued, tmp_path, checkpoint) == run
    assert pl.read_parquet(metrics_path)["steps"].to_list() == [64, 128, 192]
    assert pl.read_parquet(games_path).height > games.height
    assert torch.load(checkpoint_path, weights_only=True)["steps"] == 192

    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow_run = client.get_run(run.name)
    assert mlflow_run.info.status == "FINISHED"
    assert mlflow_run.data.params["env.max_ticks"] == "100"
    history = client.get_metric_history(run.name, "policy_loss")
    assert sorted(metric.step for metric in history) == [64, 128, 192]
    assert len(nodes) == 4
    assert _wait_until(lambda: not any(map(_process_exists, nodes)))


@pytest.mark.slow
def test_cartpole_reaches_450_with_the_trainer(tmp_path: Path) -> None:
    config = load_config(CONFIGS / "cartpole.toml")
    assert config.seed == 0
    run = trainer.train(config, tmp_path)
    metrics = pl.read_parquet(run / "metrics.parquet")
    qualified = metrics.filter(
        (pl.col("steps") <= 150_000) & (pl.col("mean_raw_return_last_20") >= 450)
    )
    assert qualified.height > 0
    games = pl.read_parquet(run / "games.parquet")
    recent_return = games["raw_return"].tail(20).mean()
    assert isinstance(recent_return, float) and recent_return >= 450


@pytest.mark.slow
@unix_only
def test_ctrl_c_checkpoints_and_closes_workers(tmp_path: Path) -> None:
    learner = tmp_path / "learner.py"
    learner.write_text(
        """
import json
from pathlib import Path
from time import monotonic, sleep

import ofrl.env.openfront as openfront
import ofrl.train as trainer
from gymnasium.vector import AsyncVectorEnv
from ofrl.train_config import load_config
from test_env import _PidOpenFrontEnv


class SteppingOpenFrontEnv(_PidOpenFrontEnv):
    def step(self, action):
        # Hold the first rollout step until the parent sends SIGINT.
        stepping = Path("stepping")
        if self.env_index == 0 and not stepping.exists():
            stepping.touch()
            deadline = monotonic() + 15
            while not Path("continue-step").exists():
                if monotonic() >= deadline:
                    raise TimeoutError("Parent did not release the rollout step")
                sleep(0.01)
        return super().step(action)


class ObservedVectorEnv(AsyncVectorEnv):
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        Path("pids.tmp").write_text(json.dumps([
            *[process.pid for process in self.processes], *self.get_attr("node_pid")
        ]))
        Path("pids.tmp").rename("pids.json")
        return result


if __name__ == "__main__":
    import sys

    openfront.OpenFrontEnv = SteppingOpenFrontEnv
    openfront.AsyncVectorEnv = ObservedVectorEnv
    config = load_config(Path(sys.argv[1]), ["total_steps=1000000", "checkpoint_every=10000"])
    trainer.train(config, Path.cwd())
"""
    )
    with subprocess.Popen(
        [sys.executable, str(learner), str(CONFIGS / "smoke.toml")],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent)},
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:

        def started() -> bool:
            return (tmp_path / "stepping").exists() or process.poll() is not None

        try:
            # Cold imports and two workers can exceed 20 seconds under shared CPU load.
            assert _wait_until(started, timeout=60)
            assert process.poll() is None, process.communicate()[0]
            pids: list[int] = json.loads((tmp_path / "pids.json").read_text())
            assert len(pids) == 4 and all(map(_process_exists, pids))
            os.killpg(process.pid, signal.SIGINT)
            (tmp_path / "continue-step").touch()
            output, _ = process.communicate(timeout=10)
            assert process.returncode == 0, output
            assert "mlflow.agent.hint" not in output
            (path,) = tmp_path.glob("runs/*/checkpoint.pt")
            steps = torch.load(path, weights_only=True)["steps"]
            assert steps == 64  # The first rollout completed and was checkpointed.
            assert pl.read_parquet(path.with_name("metrics.parquet"))["steps"][-1] == steps
            assert _wait_until(lambda: not any(map(_process_exists, pids)))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)


@pytest.mark.slow
@pytest.mark.parametrize("encoder", ["deepsets", "glpe", "attention"])
def test_set_encoder_trains_two_updates(encoder: str, tmp_path: Path) -> None:
    config = load_config(
        CONFIGS / "smoke.toml",
        [f"model.encoder={encoder}", "model.width=match", "env.neighbor_order=shuffled"],
    )
    run = trainer.train(config, tmp_path)
    metrics = pl.read_parquet(run / "metrics.parquet")
    assert metrics["steps"].to_list() == [64, 128]
    assert metrics["invalid_action_rate"].sum() == 0
    for column in (
        "policy_loss",
        "value_loss",
        "approx_kl",
        "entropy_type",
        "entropy_target",
        "entropy_troops",
    ):
        assert metrics[column].is_finite().all()
    checkpoint = torch.load(run / "checkpoint.pt", weights_only=True)
    assert checkpoint["updates"] == 2
    assert checkpoint["config"]["model"]["encoder"] == encoder
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    params = client.get_run(run.name).data.params
    assert (
        int(params["model_width"]) == checkpoint["policy"]["encoder.self_embedding.weight"].shape[0]
    )
