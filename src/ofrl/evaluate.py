"""Evaluate saved OpenFront policies on paired, local games.

The Parquet and CSV contain one row per checkpoint, condition and game:

- checkpoint, checkpoint_sha256: repository-relative path and content identity.
- run_name, variant, encoder: training run name, policy variant and architecture.
- training_neighbor_order, training_seed, training_max_neighbors: training settings.
- observation: checkpoint training observation mode (fair or human).
- checkpoint_steps: cumulative environment steps at the saved update.
- condition: evaluation condition name from the plan.
- map, difficulty, num_nations, num_tribes: actual map and bot settings.
- max_neighbors: observation capacity.
- max_ticks: effective engine tick cap. The plan fallback applies when the
  condition's environment has no cap and leaves its tick-progress feature unchanged.
- game_index, engine_seed: zero-based paired game index and exact bridge reset seed.
- action_selection: sample or greedy, applied separately at each action head.
- outcome, win: win/loss/timeout and a boolean for a win.
- agent_N_outcome: outcome at the learner's final step in self-play. Null means
  the opponent was still playing when the learner was eliminated.
- agent_N_checkpoint, agent_N_checkpoint_steps: the frozen checkpoint for each
  opponent (agent 1 onward).
- ticks_survived: engine ticks alive.
- peak_territory_share, final_territory_share: fractions of total map tiles.
- kills, final_gold: opponents killed and gold at game end.
- raw_return: sum of unscaled step rewards.
- kill_credit, death_penalty, winner_bonus, potential_shaping: summed engine rewards
  for each component, with the weights from the evaluation environment.
- mean_real_neighbors, max_real_neighbors: full list sizes across acted-on observations.
- truncated_neighbor_step_share: fraction of actions taken with more real neighbours
  than max_neighbors.
- plan_hash: fingerprint of the evaluation settings, used to validate a resumed plan.
- nuke_warning_steps: actions taken while at least one atom bomb, hydrogen bomb or MIRV
  was in flight at the agent's territory.
- max_inbound_nukes: peak simultaneous inbound count across game observations.
- silos_built, sam_launchers_built: successful builds reported in the agent's episode stats.
- max_neighbor_silo_level: highest missile-silo level reported for any neighbour.

Plan paths and checkpoint globs are relative to the repository root.
"""

import argparse
import hashlib
import io
import json
import os
import tomllib
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import polars as pl
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ofrl.agents.normalize import ObservationNormalizer
from ofrl.agents.policy import OpenFrontPolicy
from ofrl.agents.ppo import tensor_observation
from ofrl.env.config import EnvConfig, SelfPlayConfig
from ofrl.env.openfront import EVALUATION_SEED_MIN, make_vec_env
from ofrl.locks import lock_file
from ofrl.queue import Manifest
from ofrl.queue import load_plan as load_queue_plan
from ofrl.train import _initial_checkpoint_path, _interrupt_flag, make_policy
from ofrl.train_config import TrainConfig, apply_overrides

# "EVAL", used to derive a stream separate from all training worker streams.
_EVALUATION_TAG = 0x4556414C
_COMPONENTS = {
    "killCredit": "kill_credit",
    "deathPenalty": "death_penalty",
    "winnerBonus": "winner_bonus",
    "potentialShaping": "potential_shaping",
}
_NUKE_COLUMNS = {
    "nuke_warning_steps": pl.Int64,
    "max_inbound_nukes": pl.Int64,
    "silos_built": pl.Int64,
    "sam_launchers_built": pl.Int64,
    "max_neighbor_silo_level": pl.Int64,
}
_SCHEMA = {
    "checkpoint": pl.String,
    "checkpoint_sha256": pl.String,
    "run_name": pl.String,
    "variant": pl.String,
    "encoder": pl.String,
    "training_neighbor_order": pl.String,
    "training_seed": pl.Int64,
    "training_max_neighbors": pl.Int64,
    "observation": pl.String,
    "checkpoint_steps": pl.Int64,
    "condition": pl.String,
    "map": pl.String,
    "difficulty": pl.String,
    "num_nations": pl.Int64,
    "num_tribes": pl.Int64,
    "max_neighbors": pl.Int64,
    "max_ticks": pl.Int64,
    "game_index": pl.Int64,
    "engine_seed": pl.Int64,
    "action_selection": pl.String,
    "outcome": pl.String,
    "win": pl.Boolean,
    "ticks_survived": pl.Int64,
    "peak_territory_share": pl.Float64,
    "final_territory_share": pl.Float64,
    "kills": pl.Int64,
    "final_gold": pl.Int64,
    "raw_return": pl.Float64,
    **dict.fromkeys(_COMPONENTS.values(), pl.Float64),
    "mean_real_neighbors": pl.Float64,
    "max_real_neighbors": pl.Int64,
    "truncated_neighbor_step_share": pl.Float64,
    "plan_hash": pl.String,
    **_NUKE_COLUMNS,
}
_KEY = ("checkpoint", "checkpoint_sha256", "condition", "game_index")


class Condition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    overrides: dict[str, Any] = Field(default_factory=dict)
    games: int | None = Field(default=None, gt=0)
    set_encoders_only: bool = False
    run_names: list[str] | None = Field(default=None, min_length=1)
    self_play: SelfPlayConfig | None = None

    @model_validator(mode="after")
    def validate_overrides(self) -> "Condition":
        env = apply_overrides({}, {"env": self.overrides}).env
        assert isinstance(env, EnvConfig)
        if env.self_play is not None:
            if self.self_play is not None:
                raise ValueError("Set evaluation self_play only once")
            self.self_play = env.self_play
            self.overrides = {
                key: value
                for key, value in self.overrides.items()
                if key.partition(".")[0] != "self_play"
            }
        if self.self_play is not None and (
            isinstance(self.self_play.pool, str) or not self.self_play.pool
        ):
            raise ValueError("Evaluation self_play requires a nonempty fixed checkpoint list")
        return self


class EvaluationPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoints: list[str] = Field(min_length=1)
    conditions: list[Condition] = Field(min_length=1)
    csv: Path
    # One queue plan or several: only their completed runs are evaluated.
    queue_plan: Path | list[Path] | None = None
    base_seed: int = Field(ge=0)
    games: int = Field(default=200, gt=0)
    num_envs: int = Field(default=16, gt=0)
    max_ticks: int = Field(default=6_000, gt=0)
    action_selection: Literal["sample", "greedy"] = "sample"

    @model_validator(mode="after")
    def unique_conditions(self) -> "EvaluationPlan":
        names = {condition.name for condition in self.conditions}
        if len(names) != len(self.conditions):
            raise ValueError("Evaluation condition names must be unique")
        return self


def load_plan(path: Path) -> EvaluationPlan:
    with path.open("rb") as file:
        return EvaluationPlan.model_validate(tomllib.load(file))


def engine_seed(base_seed: int, game_index: int) -> int:
    """Reserve the upper half of JavaScript's safe integer range for evaluation."""
    sequence = np.random.SeedSequence([base_seed, _EVALUATION_TAG, game_index])
    value = int(sequence.generate_state(1, dtype=np.uint64)[0])
    return EVALUATION_SEED_MIN + (value % EVALUATION_SEED_MIN)


def fixed_slots(config: TrainConfig) -> bool:
    """Whether the policy has one unit per neighbour slot, so max_neighbors cannot change.

    MLP inputs and slot target heads are both sized to the training max_neighbors.
    """
    return config.model.encoder == "mlp" or config.model.resolved_target_head == "slot"


def _checkpoint_paths(plan: EvaluationPlan, root: Path) -> list[Path]:
    allowed: set[Path] | None = None
    if plan.queue_plan is not None:
        manifest = Manifest(root)
        allowed = set()
        queue_plans = plan.queue_plan if isinstance(plan.queue_plan, list) else [plan.queue_plan]
        for queue_plan in queue_plans:
            for job in load_queue_plan(root / queue_plan, root):
                event = manifest.latest.get(job.name)
                if event and event.status == "completed" and event.mlflow_run_id:
                    allowed.add(root / "runs" / event.mlflow_run_id)

    paths: set[Path] = set()
    for pattern in plan.checkpoints:
        path = Path(pattern)
        if path.is_absolute():
            matches = Path(path.anchor).glob(str(path.relative_to(path.anchor)))
        else:
            matches = root.glob(pattern)
        for match in matches:
            if match.is_file() and (
                allowed is None or any(match.is_relative_to(parent) for parent in allowed)
            ):
                paths.add(match.resolve())
    if not paths:
        raise ValueError("No evaluation checkpoints matched the plan")
    return sorted(paths)


def _evaluation_env(config: TrainConfig, stage: int, condition: Condition) -> EnvConfig:
    base = config.stage_env(stage)
    values = {"env": base.model_dump()}
    values["env"]["record_dir"] = None
    values["env"]["self_play"] = condition.self_play
    changed = apply_overrides(values, {"env": condition.overrides}).env
    assert isinstance(changed, EnvConfig)
    return changed


@dataclass
class Game:
    index: int
    engine_seed: int
    map_name: str
    raw_return: float = 0.0
    steps: int = 0
    neighbors_total: int = 0
    neighbors_max: int = 0
    neighbors_truncated: int = 0
    nuke_warning_steps: int = 0
    max_inbound_nukes: int = 0
    max_neighbor_silo_level: int = 0
    components: dict[str, float] = field(default_factory=lambda: dict.fromkeys(_COMPONENTS, 0.0))

    def record_step(
        self,
        reward: float,
        components: dict[str, float],
        neighbors: int,
        slots: int,
        inbound_nukes: int,
        neighbor_silo_level: int,
    ) -> None:
        self.raw_return += reward
        self.steps += 1
        self.neighbors_total += neighbors
        self.neighbors_max = max(self.neighbors_max, neighbors)
        self.neighbors_truncated += int(neighbors > slots)
        self.nuke_warning_steps += int(inbound_nukes > 0)
        self.max_inbound_nukes = max(self.max_inbound_nukes, inbound_nukes)
        self.max_neighbor_silo_level = max(self.max_neighbor_silo_level, neighbor_silo_level)
        for name in self.components:
            self.components[name] += components[name]

    def row(self, final: dict[str, Any], territory: float, worker: int) -> dict[str, Any]:
        stats = final["episode_stats"][worker]
        outcome = final["outcome"][worker]
        builds = stats["successfulBuildCounts"]
        self_play = {}
        if "agent_outcomes" in final:
            for index, result in enumerate(final["agent_outcomes"][worker]):
                self_play[f"agent_{index}_outcome"] = result
            for index, opponent in enumerate(final["opponent_checkpoints"][worker], start=1):
                self_play[f"agent_{index}_checkpoint"] = opponent["path"]
                self_play[f"agent_{index}_checkpoint_steps"] = opponent["steps"]
        return {
            **self_play,
            "game_index": self.index,
            "engine_seed": self.engine_seed,
            "map": self.map_name,
            "outcome": outcome,
            "win": outcome == "win",
            "ticks_survived": stats["ticksSurvived"],
            "peak_territory_share": stats["peakTerritoryShare"],
            "final_territory_share": territory,
            "kills": stats["kills"],
            "final_gold": stats["finalGold"],
            "raw_return": self.raw_return,
            **{column: self.components[key] for key, column in _COMPONENTS.items()},
            "mean_real_neighbors": self.neighbors_total / self.steps,
            "max_real_neighbors": self.neighbors_max,
            "truncated_neighbor_step_share": self.neighbors_truncated / self.steps,
            "nuke_warning_steps": self.nuke_warning_steps,
            "max_inbound_nukes": max(self.max_inbound_nukes, int(final["inbound_nukes"][worker])),
            "silos_built": builds.get("missile_silo", 0),
            "sam_launchers_built": builds.get("sam_launcher", 0),
            "max_neighbor_silo_level": max(
                self.max_neighbor_silo_level, int(final["neighbor_silo_level"][worker])
            ),
        }


class PairedGames(TypedDict, total=False):
    game_indices: list[list[int]]


def _games(
    policy: OpenFrontPolicy,
    checkpoint: dict[str, Any],
    config: EnvConfig,
    plan: EvaluationPlan,
    indices: list[int],
    interrupted: list[bool],
    *,
    engine_max_ticks: int,
) -> Iterator[list[dict[str, Any]]]:
    workers = min(plan.num_envs, len(indices))
    schedules = [deque(indices[worker::workers]) for worker in range(workers)]
    seeds = [[engine_seed(plan.base_seed, index) for index in lane] for lane in schedules]
    paired: PairedGames = {}
    if config.self_play is not None:
        paired["game_indices"] = [list(lane) for lane in schedules]
    env = make_vec_env(
        config,
        workers,
        learner_handles_sigint=True,
        game_seeds=seeds,
        engine_max_ticks=engine_max_ticks,
        collect_nuke_metrics=True,
        **paired,
    )
    generators = [torch.Generator() for _ in schedules]

    def start(worker: int, info: dict[str, Any]) -> Game | None:
        if not schedules[worker]:
            return None
        game = Game(
            schedules[worker].popleft(),
            int(info["engine_seed"][worker]),
            str(info["map"][worker]),
        )
        generators[worker].manual_seed(game.engine_seed)
        return game

    try:
        obs, info = env.reset()
        games = [start(worker, info) for worker in range(workers)]
        remaining = len(indices)
        normalizer_state = checkpoint.get("observation_normalizer")
        normalizer = None
        if normalizer_state is not None:
            normalizer = ObservationNormalizer(tensor_observation(obs))
            normalizer.load_state_dict(normalizer_state)
            normalizer.eval()
        while remaining and not interrupted[0]:
            counts = info["real_neighbor_count"]
            inbound = info["inbound_nukes"]
            silo_levels = info["neighbor_silo_level"]
            with torch.inference_mode():
                inputs = tensor_observation(obs)
                if normalizer is not None:
                    inputs = normalizer(inputs)
                greedy = plan.action_selection == "greedy"
                actions, _, _ = policy.act(
                    inputs, greedy=greedy, generators=None if greedy else generators
                )
            obs, rewards, terminated, truncated, info = env.step(actions.numpy())
            finished = terminated | truncated
            rows: list[dict[str, Any]] = []
            for worker, game in enumerate(games):
                if game is None:
                    continue
                source = info["final_info"] if finished[worker] else info
                game.record_step(
                    float(rewards[worker]),
                    source["reward_components"][worker],
                    int(counts[worker]),
                    config.max_neighbors,
                    int(inbound[worker]),
                    int(silo_levels[worker]),
                )
                if finished[worker]:
                    territory = float(info["final_obs"][worker]["self"][0])
                    rows.append(game.row(source, territory, worker))
                    games[worker] = start(worker, info)
                    remaining -= 1
            if rows:
                yield rows
    finally:
        env.close()


def _atomic_export(frame: pl.DataFrame, path: Path, *, csv: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    if csv:
        frame.write_csv(temporary)
    else:
        frame.write_parquet(temporary)
    temporary.replace(path)


def _evaluate(
    plan: EvaluationPlan, root: Path, parquet: Path, interrupted: list[bool]
) -> pl.DataFrame:
    num_opponents = max(
        (condition.self_play.opponents for condition in plan.conditions if condition.self_play),
        default=0,
    )
    extra = {}
    if num_opponents:
        extra["agent_0_outcome"] = pl.String
        for index in range(1, num_opponents + 1):
            extra[f"agent_{index}_outcome"] = pl.String
            extra[f"agent_{index}_checkpoint"] = pl.String
            extra[f"agent_{index}_checkpoint_steps"] = pl.Int64
    schema = {**_SCHEMA, **extra}
    frame = pl.read_parquet(parquet) if parquet.exists() else pl.DataFrame(schema=schema)
    if "observation" not in frame.columns:
        # Existing results predate human view. Preserve column order for vstack.
        frame = frame.with_columns(pl.lit("fair").alias("observation"))
    else:
        frame = frame.with_columns(pl.col("observation").fill_null("fair"))
    frame = frame.with_columns(
        pl.lit(None, dtype=dtype).alias(name)
        for name, dtype in {**_NUKE_COLUMNS, **extra}.items()
        if name not in frame.columns
    ).select(schema.keys())
    settings = plan.model_dump(
        mode="json", exclude={"checkpoints", "queue_plan", "csv", "num_envs"}
    )
    for condition in settings["conditions"]:
        for key in ("run_names", "self_play"):
            if condition[key] is None:
                del condition[key]
        if "self_play" in condition:
            del condition["self_play"]["latest_share"]
    # Results from before the engine-only cap may contain shifted policy inputs.
    settings["engine_only_tick_cap"] = True
    plan_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if frame.height and frame["plan_hash"].unique().to_list() != [plan_hash]:
        raise ValueError(
            f"Evaluation settings or observation handling changed for results at {parquet}"
        )
    done = set(frame.select(_KEY).iter_rows())
    torch.set_num_threads(1)
    for path in _checkpoint_paths(plan, root):
        if interrupted[0]:
            break
        content = path.read_bytes()
        identity = (os.path.relpath(path, root), hashlib.sha256(content).hexdigest())
        checkpoint = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
        config = TrainConfig.model_validate(checkpoint["config"])
        if config.env == "cartpole":
            raise ValueError(f"OpenFront evaluation requires an OpenFront checkpoint: {path}")
        policy = make_policy(config)
        assert isinstance(policy, OpenFrontPolicy)
        policy.load_state_dict(checkpoint["policy"])
        policy.eval()
        encoder = config.model.encoder
        order = config.env.neighbor_order
        variant = f"mlp_{order}" if encoder == "mlp" else encoder
        if encoder != "mlp" and config.env.max_neighbors > 16:
            variant += "_full"
        for condition in plan.conditions:
            if interrupted[0]:
                break
            if condition.run_names is not None and config.run_name not in condition.run_names:
                continue
            if condition.set_encoders_only and fixed_slots(config):
                print(
                    f"Skipping {config.run_name} / {condition.name}: "
                    "requires a set encoder with a pointer head"
                )
                continue
            indices = [
                index
                for index in range(condition.games or plan.games)
                if (*identity, condition.name, index) not in done
            ]
            if not indices:
                continue
            env = _evaluation_env(config, checkpoint.get("stage", 0), condition)
            if (self_play := env.self_play) is not None:
                assert isinstance(self_play.pool, tuple)
                paths = []
                for entry in self_play.pool:
                    path = root / Path(entry).expanduser()
                    if path.is_dir():
                        raise ValueError(f"Evaluation opponent must be a checkpoint file: {path}")
                    paths.append(
                        path.resolve() if path.is_file() else _initial_checkpoint_path(entry, root)
                    )
                env = env.model_copy(
                    update={
                        "self_play": self_play.model_copy(update={"pool": tuple(map(str, paths))})
                    }
                )
            if env.observation != config.env.observation:
                raise ValueError(f"{condition.name} changes the checkpoint's observation mode")
            engine_max_ticks = env.max_ticks if env.max_ticks is not None else plan.max_ticks
            if fixed_slots(config) and env.max_neighbors != config.env.max_neighbors:
                raise ValueError(f"{condition.name} changes the policy's fixed max_neighbors")
            metadata = {
                "checkpoint": identity[0],
                "checkpoint_sha256": identity[1],
                "run_name": config.run_name,
                "variant": variant,
                "encoder": encoder,
                "training_neighbor_order": order,
                "training_seed": config.seed,
                "training_max_neighbors": config.env.max_neighbors,
                "observation": config.env.observation,
                "checkpoint_steps": checkpoint["steps"],
                "condition": condition.name,
                "difficulty": env.difficulty,
                "num_nations": env.num_nations,
                "num_tribes": env.num_tribes,
                "max_neighbors": env.max_neighbors,
                "max_ticks": engine_max_ticks,
                "action_selection": plan.action_selection,
                "plan_hash": plan_hash,
            }
            for rows in _games(
                policy,
                checkpoint,
                env,
                plan,
                indices,
                interrupted,
                engine_max_ticks=engine_max_ticks,
            ):
                frame.vstack(
                    pl.DataFrame([{**metadata, **row} for row in rows], schema=schema),
                    in_place=True,
                )
                _atomic_export(frame, parquet)
            print(f"{config.run_name} / {condition.name}: {path.name}", flush=True)
    if not parquet.exists():
        _atomic_export(frame, parquet)
    return frame


def evaluate(plan: EvaluationPlan, root: Path, name: str) -> Path:
    root = root.resolve()
    parquet = root / "results" / "raw" / f"{name}.parquet"
    csv = root / plan.csv
    if csv.resolve() == parquet.resolve():
        raise ValueError("The CSV and Parquet must have distinct paths")
    parquet.parent.mkdir(parents=True, exist_ok=True)
    with parquet.with_suffix(".lock").open("a") as lock, _interrupt_flag() as interrupted:
        try:
            lock_file(lock, blocking=False)
        except BlockingIOError as exc:
            raise ValueError(f"Evaluation plan {name!r} is already running") from exc
        frame = _evaluate(plan, root, parquet, interrupted)
        _atomic_export(frame.sort(_KEY), csv, csv=True)
        if interrupted[0]:
            raise KeyboardInterrupt
    return csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved OpenFront policies.")
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    try:
        print(evaluate(load_plan(args.plan), Path.cwd(), args.plan.stem))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
