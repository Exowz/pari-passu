"""Train a policy locally and record update and episode data."""

import argparse
import hashlib
import os
import random
import signal
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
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
from ofrl.env.openfront import EVALUATION_SEED_MIN, make_vec_env
from ofrl.locks import lock_file
from ofrl.train_config import CurriculumStage, TrainConfig, apply_overrides, load_config


def resolve_device(requested: str, *, resuming: bool = False) -> torch.device:
    if requested == "mps" and not torch.backends.mps.is_available():
        if resuming:
            return torch.device("cpu")
        raise ValueError("MPS is unavailable in this PyTorch session")
    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(requested)


def make_policy(config: TrainConfig) -> Policy:
    if config.env == "cartpole":
        width = config.model.width
        assert isinstance(width, int)
        return CartPolePolicy(4, 2, width, model=config.model)
    return OpenFrontPolicy.from_config(
        config.model, config.env.max_neighbors, config.env.observation
    )


def _cartpole() -> gym.Env:
    return gym.make("CartPole-v1")


def _make_env(
    config: TrainConfig, steps: int, stage: int, *, run_dir: Path | None = None
) -> VectorEnv:
    if config.env == "cartpole":
        return SyncVectorEnv([_cartpole] * config.num_envs, autoreset_mode=AutoresetMode.SAME_STEP)
    env_config = config.stage_env(stage).model_copy(
        update={"seed": config.env.seed + config.seed + steps}
    )
    offset = 0
    if config.curriculum is not None:
        # Distinct 32-bit seed ranges per stage, below the evaluation range.
        offset = (stage + 1) * 2**32
        assert offset < EVALUATION_SEED_MIN
        if env_config.record_dir is not None:
            env_config = env_config.model_copy(
                update={"record_dir": env_config.record_dir / f"stage-{stage}-steps-{steps}"}
            )
    self_play_args = {}
    if (self_play := env_config.self_play) is not None:
        assert run_dir is not None
        root = run_dir.parent.parent
        pool = self_play.pool
        if isinstance(pool, str):
            pool = str(run_dir / "snapshots" if pool == "self" else root / pool)
        else:
            pool = tuple(str(root / path) for path in pool)
        env_config = env_config.model_copy(
            update={"self_play": self_play.model_copy(update={"pool": pool})}
        )
        if config.init_from is not None:
            self_play_args["self_play_initial"] = _initial_checkpoint_path(config.init_from, root)
    return make_vec_env(
        env_config,
        config.num_envs,
        learner_handles_sigint=True,
        engine_seed_offset=offset,
        engine_max_ticks=config.engine_max_ticks,
        **self_play_args,
    )


class Games:
    """Track raw rewards and distinguish terminal info from autoreset info."""

    def __init__(self, envs: int, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        for row in rows:
            row.setdefault("stage", 0)
        self.recent = deque(rows[-100:], maxlen=100)
        self.returns = np.zeros(envs)
        self.lengths = np.zeros(envs, dtype=np.int64)
        self.components: list[defaultdict[str, float]] = [defaultdict(float) for _ in range(envs)]
        self.invalid = 0
        self.stage = 0
        self.stage_outcomes: deque[str] = deque(maxlen=0)

    def start_stage(self, stage: int, window: int, outcomes: list[str]) -> None:
        self.stage = stage
        self.stage_outcomes = deque(outcomes, maxlen=window)
        self.returns.fill(0)
        self.lengths.fill(0)
        for components in self.components:
            components.clear()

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
                "stage": self.stage,
                "env_index": int(i),
                "outcome": outcome,
                "length": int(self.lengths[i]),
                "raw_return": float(self.returns[i]),
                "reward_components": dict(self.components[i]) or None,
                "episode_stats": episode_stats,
            }
            if "opponent_checkpoints" in final and final["_opponent_checkpoints"][i]:
                row["opponent_checkpoints"] = list(final["opponent_checkpoints"][i])
                row["agent_outcomes"] = list(final["agent_outcomes"][i])
            self.rows.append(row)
            self.recent.append(row)
            self.stage_outcomes.append(outcome)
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


def should_promote(stage: CurriculumStage, steps: int, outcomes: deque[str]) -> bool:
    if stage.until_steps is not None:
        return steps >= stage.until_steps
    if stage.promote_at is None or len(outcomes) < stage.window:
        return False
    recent = list(outcomes)[-stage.window :]
    return recent.count("win") / stage.window >= stage.promote_at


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
                "stage": pl.Int64,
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


def _cpu_tensors(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tensors(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu_tensors(item) for item in value)
    return value


@contextmanager
def _start_run(root: Path, run_id: str | None, name: str) -> Iterator[Any]:
    import mlflow
    from mlflow.exceptions import MlflowException

    # SQLite store initialization and first experiment creation can race.
    lock_path = root / "runs" / ".mlflow.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        lock_file(lock)
        mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
        mlflow.set_experiment("pari-passu")
        if run_id is not None:
            try:
                mlflow.MlflowClient().get_run(run_id)
            except MlflowException as error:
                if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
                # A portable checkpoint may arrive without its tracking database.
                run_id = None
        run = mlflow.start_run(run_id, run_name=name)
    with run:
        yield run


def _sync_actor(learner: Policy, actor: Policy) -> None:
    if actor is not learner:
        actor.load_state_dict(learner.state_dict())


def _initial_checkpoint_path(source: str, root: Path) -> Path:
    if "/" in source and not source.endswith(".pt"):
        path = (root / Path(source).expanduser() / "checkpoint.pt").resolve()
    elif source.endswith(".pt"):
        path = (root / Path(source).expanduser()).resolve()
    else:
        from ofrl.queue import Manifest

        event = Manifest(root).completed.get(source)
        if event is None:
            raise ValueError(f"init_from run {source!r} has no completed queue event")
        if event.mlflow_run_id is None:
            raise ValueError(f"Completed init_from run {source!r} has no MLflow run ID")
        path = (root / "runs" / event.mlflow_run_id / "checkpoint.pt").resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing init_from checkpoint for {source!r}: {path}")
    return path


def _policy_signature(config: TrainConfig, policy: Policy) -> dict[str, object]:
    env = config.env
    return {
        "encoder": config.model.encoder,
        "target_head": config.model.resolved_target_head
        if isinstance(policy, OpenFrontPolicy)
        else None,
        "width": policy.encoder.hidden_size
        if isinstance(policy, OpenFrontPolicy)
        else config.model.width,
        "max_neighbors": None if env == "cartpole" else env.max_neighbors,
        "observation": env if env == "cartpole" else env.observation,
        "neighbor_order": None if env == "cartpole" else env.neighbor_order,
    }


def _warm_start(
    source: str, root: Path, config: TrainConfig, policy: Policy
) -> tuple[dict[str, Any] | None, dict[str, str]]:
    path = _initial_checkpoint_path(source, root)
    with path.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    source_config = TrainConfig.model_validate(checkpoint["config"])
    with torch.device("meta"):
        source_policy = make_policy(source_config)
    expected = _policy_signature(config, policy)
    actual = _policy_signature(source_config, source_policy)
    differences = [
        f"{key}: checkpoint={actual[key]!r}, new run={value!r}"
        for key, value in expected.items()
        if actual[key] != value
    ]
    if differences:
        raise ValueError(f"Incompatible init_from checkpoint {path}: {', '.join(differences)}")
    policy.load_state_dict(checkpoint["policy"], strict=True)
    return checkpoint.get("observation_normalizer"), {
        "init_from": source,
        "init_from_checkpoint": str(path),
        "init_from_sha256": sha256,
        "init_from_steps": str(checkpoint["steps"]),
    }


def train(
    config: TrainConfig,
    root: Path,
    checkpoint: dict[str, Any] | None = None,
    *,
    run_id_file: Path | None = None,
    _force_actor_copy: bool = False,
    study: str | None = None,
    trial: int | None = None,
    report_every_steps: int | None = None,
) -> Path:
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow
    import polars as pl

    actor_device = resolve_device(config.actor_device, resuming=checkpoint is not None)
    learner_device = resolve_device(config.learner_device, resuming=checkpoint is not None)
    print(f"actor_device={actor_device} learner_device={learner_device}", flush=True)
    uses_mps = "mps" in (actor_device.type, learner_device.type)
    root = root.resolve()
    torch.set_num_threads(1)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    policy = make_policy(config)
    initial_normalizer, initial_tags = (
        _warm_start(config.init_from, root, config, policy)
        if checkpoint is None and config.init_from is not None
        else (None, {})
    )
    actor = (
        deepcopy(policy).to(actor_device)
        if actor_device != learner_device or _force_actor_copy
        else policy
    )
    policy.to(learner_device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.ppo.learning_rate, eps=1e-5)
    steps = updates = 0
    if checkpoint is not None:
        steps, updates = checkpoint["steps"], checkpoint["updates"]
        policy.load_state_dict(checkpoint["policy"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if uses_mps and "mps_rng" in checkpoint:
            torch.mps.set_rng_state(checkpoint["mps_rng"])
    _sync_actor(policy, actor)

    stage = int(checkpoint.get("stage", 0)) if checkpoint else 0
    stage_starts: list[int] = list(checkpoint.get("stage_starts", [0])) if checkpoint else [0]
    if stage >= len(config.curriculum or [None]):
        raise ValueError(f"Checkpoint stage {stage} is absent from the curriculum")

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
        _start_run(root, run_id, config.run_name) as run,
    ):
        active_run_id = str(run.info.run_id)
        if run_id != active_run_id:
            run_id = None
        run_dir = root / "runs" / active_run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        if run_id_file is not None:
            temporary = run_id_file.with_suffix(".tmp")
            temporary.write_text(run.info.run_id)
            temporary.replace(run_id_file)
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
        curriculum = config.curriculum
        if curriculum is not None:
            outcomes = checkpoint.get("stage_outcomes", []) if checkpoint else []
            games.start_stage(stage, curriculum[stage].window, outcomes)
            mlflow.log_params(
                {f"stage_{index}_start_steps": start for index, start in enumerate(stage_starts)}
            )
        devices = {
            "resolved_actor_device": str(actor_device),
            "resolved_learner_device": str(learner_device),
        }
        if run_id is None:
            if resume_from is not None:
                mlflow.set_tags({"resumed_from_run_id": resume_from, "resumed_from_step": steps})
            mlflow.log_params(
                {
                    **dict(_flatten(config.model_dump(mode="json"))),
                    "parameter_count": parameter_count(policy),
                    **devices,
                }
            )
        mlflow.set_tags({**devices, **initial_tags})
        if study is not None:
            mlflow.set_tags({"study": study, "trial": trial})
        width = (
            policy.encoder.hidden_size
            if isinstance(policy, OpenFrontPolicy)
            else config.model.width
        )
        mlflow.log_param("model_width", width)

        env = _make_env(config, steps, stage, run_dir=run_dir)
        try:
            obs, _ = env.reset(seed=config.seed + steps if config.env == "cartpole" else None)
            observation = tensor_observation(obs)
            normalizer = (
                ObservationNormalizer(observation) if config.normalize_observations else None
            )
            scaler = RewardScaler(config.ppo.gamma) if config.scale_rewards else None
            if normalizer is not None:
                if checkpoint is not None:
                    normalizer.load_state_dict(checkpoint["observation_normalizer"])
                elif initial_normalizer is not None:
                    normalizer.load_state_dict(initial_normalizer)
            if scaler is not None and checkpoint is not None:
                scaler.load_state_dict(checkpoint["reward_scaler"])
            collector = Collector(
                env, actor, actor_device, observation, normalizer, scaler, games.observe
            )
            saved_steps = -1

            def save(*, snapshot: bool = False) -> None:
                nonlocal saved_steps
                _write_table(games_path, games.rows)
                temporary = run_dir / "checkpoint.tmp"
                torch.save(
                    _cpu_tensors(
                        {
                            "policy": policy.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "observation_normalizer": normalizer.state_dict()
                            if normalizer
                            else None,
                            "reward_scaler": scaler.state_dict() if scaler else None,
                            "config": config.model_dump(mode="json"),
                            "steps": steps,
                            "updates": updates,
                            "run_id": run.info.run_id,
                            "torch_rng": torch.get_rng_state(),
                            **({"mps_rng": torch.mps.get_rng_state()} if uses_mps else {}),
                            "stage": stage,
                            "stage_starts": stage_starts,
                            "stage_outcomes": list(games.stage_outcomes),
                        }
                    ),
                    temporary,
                )
                if snapshot:
                    snapshots = run_dir / "snapshots"
                    snapshots.mkdir(exist_ok=True)
                    path = snapshots / f"checkpoint_{steps:010d}.pt"
                    if not path.exists():
                        os.link(temporary, path)
                temporary.replace(run_dir / "checkpoint.pt")
                saved_steps = steps

            while steps < config.total_steps and not interrupted[0]:
                started = perf_counter()
                ppo = config.ppo
                progress = steps / config.total_steps if ppo.linear_decay else 0
                learning_rate = ppo.learning_rate * (1 - progress)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                games.invalid = 0
                rollout_started = perf_counter()
                rollout = collector.collect(ppo)
                update_started = perf_counter()
                learning_rollout = (
                    rollout.to(learner_device) if actor_device != learner_device else rollout
                )
                scores = ppo_update(policy, optimizer, learning_rollout, ppo)
                if learner_device.type == "mps":
                    torch.mps.synchronize()
                update_seconds = perf_counter() - update_started
                _sync_actor(policy, actor)
                kinds = rollout.actions if config.env == "cartpole" else rollout.actions[:, 0]
                count = 2 if config.env == "cartpole" else NUM_ACTIONS
                distribution = torch.bincount(kinds.cpu(), minlength=count) / config.batch_size
                scores.update(
                    games.metrics(),
                    learning_rate=learning_rate,
                    invalid_action_rate=games.invalid / config.batch_size,
                    env_steps_per_second=config.batch_size / rollout.env_seconds,
                    training_steps_per_second=config.batch_size / (perf_counter() - started),
                    rollout_seconds=update_started - rollout_started,
                    update_seconds=update_seconds,
                    stage=stage,
                )
                scores.update(
                    {f"action_type_{i}": rate for i, rate in enumerate(distribution.tolist())}
                )
                previous_steps = steps
                steps += config.batch_size
                updates += 1
                metrics.append({"steps": steps, "update": updates, **scores})
                if report_every_steps is not None and (
                    steps >= config.total_steps
                    or steps // report_every_steps > previous_steps // report_every_steps
                ):
                    # Publish the game rows before the metrics that reference them.
                    _write_table(games_path, games.rows)
                _write_table(metrics_path, metrics)
                mlflow.log_metrics(scores, step=steps)
                interval = config.snapshot_every_steps
                snapshot = interval is not None and (
                    steps >= config.total_steps or steps // interval > previous_steps // interval
                )
                promote = (
                    steps < config.total_steps
                    and curriculum is not None
                    and stage + 1 < len(curriculum)
                    and should_promote(curriculum[stage], steps, games.stage_outcomes)
                )
                if promote:
                    assert curriculum is not None
                    stage += 1
                    stage_starts.append(steps)
                    games.start_stage(stage, curriculum[stage].window, [])
                    if scaler is not None:
                        # New episodes start with zero discounted return. Keep the moments.
                        scaler.discounted = None
                if promote or snapshot or updates % config.checkpoint_every == 0:
                    save(snapshot=snapshot)
                if promote:
                    mlflow.log_param(f"stage_{stage}_start_steps", steps)
                    env.close()
                    if not interrupted[0]:
                        env = _make_env(config, steps, stage, run_dir=run_dir)
                        obs, _ = env.reset()
                        collector = Collector(
                            env,
                            actor,
                            actor_device,
                            tensor_observation(obs),
                            normalizer,
                            scaler,
                            games.observe,
                        )
                if updates == 1 or updates % 10 == 0 or steps >= config.total_steps:
                    raw_return = scores.get("mean_raw_return", float("nan"))
                    print(
                        f"{steps:,} steps | return {raw_return:.2f} | "
                        f"{scores['training_steps_per_second']:,.0f} steps/s",
                        flush=True,
                    )
            if saved_steps != steps:
                save(
                    snapshot=config.snapshot_every_steps is not None and steps >= config.total_steps
                )
        finally:
            env.close()
    assert run_dir is not None
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    config_source = parser.add_mutually_exclusive_group()
    config_source.add_argument("--config", type=Path)
    config_source.add_argument("--resolved-config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--resume", type=Path, help="Path to a checkpoint from this trainer")
    parser.add_argument("--run-id-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--study", help=argparse.SUPPRESS)
    parser.add_argument("--trial", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--report-every-steps", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.report_every_steps is not None and args.report_every_steps < 1:
        parser.error("--report-every-steps must be positive")
    if args.config is None and args.resume is None and args.resolved_config is None:
        parser.error("provide --config or --resume")
    checkpoint = (
        torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    )
    if args.resolved_config is not None:
        if args.overrides:
            parser.error("--set cannot be used with --resolved-config")
        config = TrainConfig.model_validate_json(args.resolved_config.read_text())
    elif args.config is not None:
        config = load_config(args.config, args.overrides)
    else:
        assert checkpoint is not None
        config = apply_overrides(checkpoint["config"], args.overrides)
    print(
        train(
            config,
            Path.cwd(),
            checkpoint,
            run_id_file=args.run_id_file,
            study=args.study,
            trial=args.trial,
            report_every_steps=args.report_every_steps,
        )
    )


if __name__ == "__main__":
    main()
