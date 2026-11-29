"""Train a policy locally and record update and episode data."""

import argparse
import os
import random
import signal
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector import AutoresetMode, SyncVectorEnv, VectorEnv
from numpy.typing import NDArray

from ofrl.agents.actor_critic import Policy
from ofrl.agents.normalize import ObservationNormalizer, RewardScaler
from ofrl.agents.policy import CartPolePolicy, OpenFrontPolicy, parameter_count
from ofrl.agents.ppo import Collector, ppo_update, tensor_observation
from ofrl.env.features import NUM_ACTIONS
from ofrl.env.openfront import make_vec_env
from ofrl.train_config import TrainConfig, apply_overrides, load_config


def resolve_device(requested: str) -> torch.device:
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch session")
    return torch.device("cpu" if requested == "auto" else requested)


def make_policy(config: TrainConfig) -> Policy:
    if config.env == "cartpole":
        width = config.model.width
        assert isinstance(width, int)
        return CartPolePolicy(4, 2, width)
    return OpenFrontPolicy.from_config(config.model, config.env.max_neighbors)


def _cartpole() -> gym.Env:
    return gym.make("CartPole-v1")


def _make_env(config: TrainConfig, steps: int) -> VectorEnv:
    if config.env == "cartpole":
        return SyncVectorEnv([_cartpole] * config.num_envs, autoreset_mode=AutoresetMode.SAME_STEP)
    env_config = config.env.model_copy(update={"seed": config.env.seed + config.seed + steps})
    return make_vec_env(env_config, config.num_envs, learner_handles_sigint=True)


class Games:
    """Track raw rewards and distinguish terminal info from autoreset info."""

    def __init__(self, envs: int, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.recent = deque(rows[-100:], maxlen=100)
        self.returns = np.zeros(envs)
        self.lengths = np.zeros(envs, dtype=np.int64)
        self.components: list[defaultdict[str, float]] = [defaultdict(float) for _ in range(envs)]
        self.invalid = 0

    def observe(
        self,
        rewards: NDArray[np.floating],
        terminated: NDArray[np.bool_],
        truncated: NDArray[np.bool_],
        info: dict[str, Any],
    ) -> None:
        self.returns += rewards
        self.lengths += 1
        done = terminated | truncated
        self.invalid += int(np.count_nonzero(info.get("invalid_action", False)))
        final = info.get("final_info", {})
        self.invalid += int(np.count_nonzero(final.get("invalid_action", False)))
        for source in (info, final):
            if "reward_components" in source:
                active = source["_reward_components"] & (done if source is final else ~done)
                for i in np.flatnonzero(active):
                    for key, value in source["reward_components"][i].items():
                        self.components[i][key] += value
        for i in np.flatnonzero(done):
            outcome = (
                final["outcome"][i] if "outcome" in final else "timeout" if truncated[i] else "loss"
            )
            episode_stats = (
                dict(final["episode_stats"][i])
                if "episode_stats" in final and final["_episode_stats"][i]
                else None
            )
            if episode_stats is not None and not episode_stats["successfulBuildCounts"]:
                # Parquet cannot encode a struct with no fields.
                episode_stats["successfulBuildCounts"] = None
            row = {
                "env_index": int(i),
                "outcome": outcome,
                "length": int(self.lengths[i]),
                "raw_return": float(self.returns[i]),
                "reward_components": dict(self.components[i]) or None,
                "episode_stats": episode_stats,
            }
            self.rows.append(row)
            self.recent.append(row)
            self.returns[i] = self.lengths[i] = 0
            self.components[i].clear()

    def metrics(self) -> dict[str, float]:
        result = {"games_finished": float(len(self.rows))}
        if self.recent:
            n = len(self.recent)
            result.update(
                mean_raw_return=sum(row["raw_return"] for row in self.recent) / n,
                mean_length=sum(row["length"] for row in self.recent) / n,
            )
            for outcome in ("win", "loss", "timeout"):
                result[f"{outcome}_rate"] = (
                    sum(row["outcome"] == outcome for row in self.recent) / n
                )
            latest = list(self.recent)[-20:]
            if len(latest) == 20:
                result["mean_raw_return_last_20"] = sum(row["raw_return"] for row in latest) / 20
        return result


def _flatten(values: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for key, value in values.items():
        path = prefix + key
        if isinstance(value, dict):
            yield from _flatten(value, path + ".")
        else:
            yield path, value


@contextmanager
def _interrupt_flag() -> Iterator[list[bool]]:
    # Finish the current update so the checkpoint and both logs agree.
    interrupted = [False]

    def request_stop(_signum: int, _frame: object) -> None:
        interrupted[0] = True

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        yield interrupted
    finally:
        signal.signal(signal.SIGINT, previous)


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    import polars as pl

    temporary = path.with_suffix(".tmp")
    if not rows and path.name == "games.parquet":
        frame = pl.DataFrame(
            schema={
                "env_index": pl.Int64,
                "outcome": pl.String,
                "length": pl.Int64,
                "raw_return": pl.Float64,
                "reward_components": pl.Null,
                "episode_stats": pl.Null,
            }
        )
    else:
        frame = pl.DataFrame(rows, infer_schema_length=None)
    frame.write_parquet(temporary)
    temporary.replace(path)


def train(config: TrainConfig, root: Path, checkpoint: dict[str, Any] | None = None) -> Path:
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow
    import polars as pl

    device = resolve_device(config.device)
    root = root.resolve()
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    mlflow.set_experiment("pari-passu")
    torch.set_num_threads(1)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    policy = make_policy(config).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.ppo.learning_rate, eps=1e-5)
    steps = updates = 0
    if checkpoint is not None:
        steps, updates = checkpoint["steps"], checkpoint["updates"]
        policy.load_state_dict(checkpoint["policy"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"])

    run_id = checkpoint["run_id"] if checkpoint is not None else None
    resume_from = run_id
    if run_id is not None:
        previous_metrics = root / "runs" / run_id / "metrics.parquet"
        if previous_metrics.exists():
            recorded = pl.read_parquet(previous_metrics, columns=["steps"])["steps"]
            if len(recorded) and recorded[-1] > steps:
                run_id = None
    run_dir: Path | None = None
    with (
        _interrupt_flag() as interrupted,
        mlflow.start_run(run_id, run_name=config.run_name) as run,
    ):
        run_dir = root / "runs" / run.info.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = run_dir / "metrics.parquet"
        games_path = run_dir / "games.parquet"
        metrics: list[dict[str, Any]] = (
            pl.read_parquet(metrics_path).to_dicts()
            if run_id is not None and metrics_path.exists()
            else []
        )
        games = Games(
            config.num_envs,
            pl.read_parquet(games_path).to_dicts()
            if run_id is not None and games_path.exists()
            else [],
        )
        if run_id is None:
            if resume_from is not None:
                mlflow.set_tags({"resumed_from_run_id": resume_from, "resumed_from_step": steps})
            mlflow.log_params(
                {
                    **dict(_flatten(config.model_dump(mode="json"))),
                    "parameter_count": parameter_count(policy),
                    "resolved_device": str(device),
                }
            )
        width = (
            policy.encoder.hidden_size
            if isinstance(policy, OpenFrontPolicy)
            else config.model.width
        )
        mlflow.log_param("model_width", width)

        env = _make_env(config, steps)
        try:
            obs, _ = env.reset(seed=config.seed + steps if config.env == "cartpole" else None)
            observation = tensor_observation(obs)
            normalizer = (
                ObservationNormalizer(observation) if config.normalize_observations else None
            )
            scaler = RewardScaler(config.ppo.gamma) if config.scale_rewards else None
            if checkpoint is not None:
                if normalizer is not None:
                    normalizer.load_state_dict(checkpoint["observation_normalizer"])
                if scaler is not None:
                    scaler.load_state_dict(checkpoint["reward_scaler"])
            collector = Collector(
                env, policy, device, observation, normalizer, scaler, games.observe
            )

            def save() -> None:
                _write_table(games_path, games.rows)
                temporary = run_dir / "checkpoint.tmp"
                torch.save(
                    {
                        "policy": policy.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "observation_normalizer": normalizer.state_dict() if normalizer else None,
                        "reward_scaler": scaler.state_dict() if scaler else None,
                        "config": config.model_dump(mode="json"),
                        "steps": steps,
                        "updates": updates,
                        "run_id": run.info.run_id,
                        "torch_rng": torch.get_rng_state(),
                    },
                    temporary,
                )
                temporary.replace(run_dir / "checkpoint.pt")

            while steps < config.total_steps and not interrupted[0]:
                started = perf_counter()
                ppo = config.ppo
                progress = steps / config.total_steps if ppo.linear_decay else 0
                learning_rate = ppo.learning_rate * (1 - progress)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                games.invalid = 0
                rollout = collector.collect(ppo)
                update_started = perf_counter()
                scores = ppo_update(policy, optimizer, rollout, ppo)
                if device.type == "mps":
                    torch.mps.synchronize()
                update_seconds = perf_counter() - update_started
                kinds = rollout.actions if config.env == "cartpole" else rollout.actions[:, 0]
                count = 2 if config.env == "cartpole" else NUM_ACTIONS
                distribution = torch.bincount(kinds.cpu(), minlength=count) / config.batch_size
                scores.update(
                    games.metrics(),
                    learning_rate=learning_rate,
                    invalid_action_rate=games.invalid / config.batch_size,
                    env_steps_per_second=config.batch_size / rollout.env_seconds,
                    training_steps_per_second=config.batch_size / (perf_counter() - started),
                    update_seconds=update_seconds,
                )
                scores.update(
                    {f"action_type_{i}": rate for i, rate in enumerate(distribution.tolist())}
                )
                steps += config.batch_size
                updates += 1
                metrics.append({"steps": steps, "update": updates, **scores})
                _write_table(metrics_path, metrics)
                mlflow.log_metrics(scores, step=steps)
                if updates % config.checkpoint_every == 0:
                    save()
                if updates == 1 or updates % 10 == 0 or steps >= config.total_steps:
                    raw_return = scores.get("mean_raw_return", float("nan"))
                    print(
                        f"{steps:,} steps | return {raw_return:.2f} | "
                        f"{scores['training_steps_per_second']:,.0f} steps/s",
                        flush=True,
                    )
            save()
        finally:
            env.close()
    assert run_dir is not None
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--resume", type=Path, help="Path to a checkpoint from this trainer")
    args = parser.parse_args()
    if args.config is None and args.resume is None:
        parser.error("provide --config or --resume")
    checkpoint = (
        torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    )
    if args.config is not None:
        config = load_config(args.config, args.overrides)
    else:
        assert checkpoint is not None
        config = apply_overrides(checkpoint["config"], args.overrides)
    print(train(config, Path.cwd(), checkpoint))


if __name__ == "__main__":
    main()
