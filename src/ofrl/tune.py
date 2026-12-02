"""Tune each encoder in its own local Optuna study.

Use TPESampler(seed=sampler_seed + network index, multivariate=True) and
MedianPruner(n_startup_trials=5, n_warmup_steps=report_every_steps).

PPO space: learning rate 5e-5 to 1e-3 (log), entropy 1e-4 to 5e-2 (log),
clip 0.1 to 0.3, gamma {0.99, 0.995, 0.999}, GAE lambda 0.9 to 0.99, epochs
{2, 4, 8}, minibatches {4, 8, 16}, rollout steps {128, 256, 512}, gradient
norm 0.25 to 1.0, and value coefficient 0.25 to 1.0.
Model space: orthogonal, Xavier uniform, or PyTorch initialisation, hidden
gain 0.5 to 2.0, policy gain 1e-3 to 1.0 (log), and value gain 0.1 to 1.0.
GLPE and attention search 1 to 3 layers, and attention searches 2, 4, or 8
heads. All trials use the matched parameter budget.
"""

import argparse
import csv
import io
import json
import signal
import subprocess
import sys
import tomllib
from collections import deque
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from time import sleep
from typing import Any, Self

import optuna
import polars as pl
from optuna.trial import BaseTrial, FrozenTrial, Trial, TrialState
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ofrl.agents.model_config import DEFAULT_MODEL, INIT_FIELDS, EncoderKind
from ofrl.agents.ppo import PPOConfig
from ofrl.locks import lock_file
from ofrl.queue import _SAFE_NAME, launch_trainer
from ofrl.train import _interrupt_flag
from ofrl.train_config import TrainConfig, _override_items, apply_overrides, load_config

type Param = str | int | float
_PPO_FIELDS = (
    "learning_rate",
    "entropy_coef",
    "clip",
    "gamma",
    "gae_lambda",
    "epochs",
    "minibatches",
    "rollout_steps",
    "max_grad_norm",
    "value_coef",
)
_ARCH_FIELDS: dict[EncoderKind, tuple[str, ...]] = {
    "mlp": (),
    "deepsets": (),
    "glpe": ("glpe_layers",),
    "attention": ("attention_layers", "heads"),
}
_COLUMNS = (
    *(f"ppo.{field}" for field in _PPO_FIELDS),
    *(f"model.{field}" for field in chain(INIT_FIELDS, *_ARCH_FIELDS.values())),
)


class Network(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
    config: Path


class TunePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    storage: Path
    csv: Path
    trials: int = Field(gt=0)
    trial_steps: int = Field(gt=0)
    report_every_steps: int = Field(gt=0)
    objective_games: int = Field(gt=0)
    sampler_seed: int = Field(ge=0, lt=2**32)
    overrides: dict[str, Any] = Field(default_factory=dict)
    networks: list[Network] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_networks(self) -> Self:
        if len({network.name for network in self.networks}) != len(self.networks):
            raise ValueError("Network names must be unique")
        if self.sampler_seed + len(self.networks) > 2**32:
            raise ValueError("Sampler seed plus each network index must fit in 32 bits")
        return self


def load_plan(path: Path) -> TunePlan:
    with path.open("rb") as file:
        return TunePlan.model_validate(tomllib.load(file))


def sample(trial: BaseTrial, encoder: EncoderKind) -> dict[str, Param]:
    params: dict[str, Param] = {
        "ppo.learning_rate": trial.suggest_float("ppo.learning_rate", 5e-5, 1e-3, log=True),
        "ppo.entropy_coef": trial.suggest_float("ppo.entropy_coef", 1e-4, 5e-2, log=True),
        "ppo.clip": trial.suggest_float("ppo.clip", 0.1, 0.3),
        "ppo.gamma": trial.suggest_categorical("ppo.gamma", [0.99, 0.995, 0.999]),
        "ppo.gae_lambda": trial.suggest_float("ppo.gae_lambda", 0.9, 0.99),
        "ppo.epochs": trial.suggest_categorical("ppo.epochs", [2, 4, 8]),
        "ppo.minibatches": trial.suggest_categorical("ppo.minibatches", [4, 8, 16]),
        "ppo.rollout_steps": trial.suggest_categorical("ppo.rollout_steps", [128, 256, 512]),
        "ppo.max_grad_norm": trial.suggest_float("ppo.max_grad_norm", 0.25, 1.0),
        "ppo.value_coef": trial.suggest_float("ppo.value_coef", 0.25, 1.0),
        "model.init": trial.suggest_categorical("model.init", ["orthogonal", "xavier", "torch"]),
        "model.hidden_gain": trial.suggest_float("model.hidden_gain", 0.5, 2.0),
        "model.policy_gain": trial.suggest_float("model.policy_gain", 1e-3, 1.0, log=True),
        "model.value_gain": trial.suggest_float("model.value_gain", 0.1, 1.0),
    }
    for field in _ARCH_FIELDS[encoder]:
        key = f"model.{field}"
        params[key] = trial.suggest_categorical(key, [2, 4, 8] if field == "heads" else [1, 2, 3])
    return params


def baseline(encoder: EncoderKind) -> dict[str, Param]:
    ppo = PPOConfig()
    return {
        **{f"ppo.{field}": getattr(ppo, field) for field in _PPO_FIELDS},
        **{
            f"model.{field}": getattr(DEFAULT_MODEL, field)
            for field in (*INIT_FIELDS, *_ARCH_FIELDS[encoder])
        },
    }


def trial_config(
    base: TrainConfig, params: dict[str, Param], plan: TunePlan, name: str, number: int
) -> TrainConfig:
    return apply_overrides(
        base.model_dump(mode="json"),
        {
            **params,
            **dict(_override_items(plan.overrides)),
            "model.width": "match",
            "total_steps": plan.trial_steps,
            "run_name": _run_name(name, number),
            "seed": 100 + number,
        },
    )


def _run_name(name: str, number: int) -> str:
    return f"tune_{name}_trial{number:03d}"


@dataclass(frozen=True)
class Search:
    name: str
    base: TrainConfig
    study: optuna.Study

    def trials(self) -> list[FrozenTrial]:
        return self.study.get_trials(deepcopy=False)

    def best(self) -> FrozenTrial | None:
        if any(trial.state == TrialState.COMPLETE for trial in self.trials()):
            return self.study.best_trial
        return None


def _open_studies(plan: TunePlan, root: Path) -> list[Search]:
    path = (root / plan.storage).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(f"sqlite:///{path}")
    return [
        Search(
            network.name,
            load_config(root / network.config),
            optuna.create_study(
                study_name=f"tune_{network.name}",
                storage=storage,
                direction="maximize",
                sampler=optuna.samplers.TPESampler(
                    seed=plan.sampler_seed + index, multivariate=True
                ),
                pruner=optuna.pruners.MedianPruner(
                    n_startup_trials=5, n_warmup_steps=plan.report_every_steps
                ),
                load_if_exists=True,
            ),
        )
        for index, network in enumerate(plan.networks)
    ]


def _counts(trials: list[FrozenTrial]) -> tuple[int, int]:
    counted = [trial for trial in trials if not trial.user_attrs.get("stale")]
    return (
        sum(trial.state.is_finished() for trial in counted),
        sum(trial.state == TrialState.FAIL for trial in counted),
    )


def _toml_value(value: Any) -> str:
    if isinstance(value, dict):
        return (
            "{ " + ", ".join(f"{key} = {_toml_value(item)}" for key, item in value.items()) + " }"
        )
    if isinstance(value, list):
        return "[" + ", ".join(map(_toml_value, value)) + "]"
    return json.dumps(value, ensure_ascii=False)


def _write_outputs(searches: list[Search], plan: TunePlan, root: Path) -> None:
    path = root / plan.csv
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "network",
                "trial",
                "state",
                "value",
                "intermediate_values",
                "steps_reached",
                *_COLUMNS,
                "run_name",
                "mlflow_run_id",
                "duration_seconds",
            ]
        )
        for search in searches:
            trials = search.trials()
            for trial in trials:
                writer.writerow(
                    [
                        search.name,
                        trial.number,
                        trial.state.name,
                        trial.value,
                        json.dumps(trial.intermediate_values),
                        trial.user_attrs.get("steps", 0),
                        *(trial.params.get(key) for key in _COLUMNS),
                        _run_name(search.name, trial.number),
                        trial.user_attrs.get("run_id"),
                        trial.duration.total_seconds() if trial.duration else None,
                    ]
                )
            best = search.best()
            if best is not None and _counts(trials)[0] >= plan.trials:
                config = apply_overrides(
                    search.base.model_dump(mode="json"),
                    {
                        **best.params,
                        **{
                            key: value
                            for key, value in _override_items(plan.overrides)
                            if key in best.params
                        },
                        "model.width": "match",
                    },
                )
                values = config.model_dump(mode="json", exclude_none=True)
                output = root / "configs" / "tuned" / f"{search.name}.toml"
                output.parent.mkdir(parents=True, exist_ok=True)
                pending = output.with_suffix(".tmp")
                pending.write_text(
                    f"# Trial {best.number}, objective {best.value}\n"
                    + "".join(f"{key} = {_toml_value(value)}\n" for key, value in values.items()),
                    encoding="utf-8",
                )
                pending.replace(output)
    temporary.replace(path)


@dataclass
class RunningTrial:
    search: Search
    trial: Trial
    attempt: Path
    process: subprocess.Popen[bytes]
    next_report: int
    run_id: str | None = None
    steps: int = 0
    pruned: bool = False
    interrupted: bool = False

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)


def _attempt(root: Path, name: str, number: int) -> Path:
    return root / "runs" / ".tune" / _run_name(name, number)


def _launch(
    search: Search, plan: TunePlan, root: Path, command: list[str], lock_fd: int
) -> RunningTrial | None:
    trial = search.study.ask()
    name = _run_name(search.name, trial.number)
    log = root / "runs" / "logs" / f"{name}.log"
    try:
        config = trial_config(
            search.base, sample(trial, search.base.model.encoder), plan, search.name, trial.number
        )
        attempt = _attempt(root, search.name, trial.number)
        attempt.mkdir(parents=True, exist_ok=True)
        (attempt / "config.json").write_text(config.model_dump_json())
        (attempt / "run-id").unlink(missing_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        process = launch_trainer(
            command,
            root,
            attempt,
            log,
            lock_fd,
            [
                "--study",
                search.study.study_name,
                "--trial",
                str(trial.number),
                "--report-every-steps",
                str(plan.report_every_steps),
            ],
        )
    except (OSError, ValueError) as exc:
        _fail(search, trial, str(exc))
        return None
    return RunningTrial(search, trial, attempt, process, plan.report_every_steps)


def _progress(attempt: Path, root: Path) -> tuple[str | None, pl.DataFrame]:
    pointer = attempt / "run-id"
    if not pointer.exists():
        return None, pl.DataFrame()
    run_id = pointer.read_text().strip()
    if not _SAFE_NAME.fullmatch(run_id):
        raise ValueError(f"Invalid MLflow run ID in {pointer}")
    metrics = root / "runs" / run_id / "metrics.parquet"
    if not metrics.exists():
        return run_id, pl.DataFrame()
    frame = _read_table(metrics, ["steps", "games_finished"])
    return run_id, pl.DataFrame() if frame is None else frame


def _read_table(path: Path, columns: list[str]) -> pl.DataFrame | None:
    """Read a table the trainer may be replacing, or None if it is not readable yet."""
    try:
        # One read of the bytes: the trainer renames a new file into place at any time.
        return pl.read_parquet(io.BytesIO(path.read_bytes()), columns=columns)
    except (OSError, pl.exceptions.PolarsError):
        return None


def _is_baseline(trial: BaseTrial | FrozenTrial) -> bool:
    return bool(trial.user_attrs.get("baseline"))


def _win_rate(games: pl.Series, count: int, window: int) -> float | None:
    recent = games[max(0, count - window) : count]
    return float((recent == "win").sum()) / len(recent) if len(recent) else None


def _observe(child: RunningTrial, plan: TunePlan, root: Path, *, code: int | None) -> float | None:
    exited = code is not None
    child.run_id, metrics = _progress(child.attempt, root)
    if metrics.is_empty() or child.run_id is None:
        return None
    child.steps = int(metrics["steps"][-1])
    if not exited and (child.pruned or child.interrupted or child.steps < child.next_report):
        return None
    path = root / "runs" / child.run_id / "games.parquet"
    table = _read_table(path, ["outcome"]) if path.exists() else None
    if table is None and exited and path.exists():
        sleep(0.5)
        table = _read_table(path, ["outcome"])
    if table is None and not exited:
        return None
    games = pl.Series() if table is None else table["outcome"]
    while (
        not child.pruned
        and not child.interrupted
        and child.next_report <= min(child.steps, plan.trial_steps)
    ):
        milestone = child.next_report
        reached = metrics.filter(pl.col("steps") >= milestone).row(0, named=True)
        rate = _win_rate(games, int(reached["games_finished"]), plan.objective_games)
        child.next_report += plan.report_every_steps
        if rate is None:
            continue
        child.trial.report(rate, milestone)
        if (
            not _is_baseline(child.trial)
            and code in (None, 0)
            and reached["steps"] < plan.trial_steps
            and child.trial.should_prune()
        ):
            child.pruned = True
            child.stop()
    return _win_rate(games, len(games), plan.objective_games) if exited else None


def _fail(search: Search, trial: Trial, reason: str) -> None:
    trial.set_user_attr("error", reason)
    search.study.tell(trial, state=TrialState.FAIL)
    print(f"{_run_name(search.name, trial.number)}: failed ({reason})", flush=True)


def _poll(child: RunningTrial, plan: TunePlan, root: Path) -> bool:
    code = child.process.poll()
    value = _observe(child, plan, root, code=code)
    if code is None:
        return False

    child.trial.set_user_attr("steps", child.steps)
    child.trial.set_user_attr("run_id", child.run_id)
    if child.pruned:
        child.search.study.tell(child.trial, state=TrialState.PRUNED)
    elif child.interrupted and child.steps < plan.trial_steps:
        # Keep RUNNING until the next invocation records the interruption as stale.
        pass
    elif code == 0 and child.steps >= plan.trial_steps and value is not None:
        child.search.study.tell(child.trial, value)
    else:
        _fail(child.search, child.trial, f"exit {code}, {child.steps:,} steps, objective {value}")
    return True


def _recover(search: Search, root: Path) -> None:
    trials = search.trials()
    for trial in trials:
        if trial.state == TrialState.RUNNING:
            run_id, metrics = _progress(_attempt(root, search.name, trial.number), root)
            live = Trial(search.study, trial._trial_id)
            live.set_user_attr("run_id", run_id)
            live.set_user_attr("steps", int(metrics["steps"][-1]) if len(metrics) else 0)
            live.set_user_attr("stale", True)
            search.study.tell(live, state=TrialState.FAIL)
    # The baseline runs again if a crash or an interruption left it unfinished.
    if not any(
        _is_baseline(trial) and not trial.user_attrs.get("stale") for trial in search.trials()
    ):
        search.study.enqueue_trial(
            baseline(search.base.model.encoder), user_attrs={"baseline": True}
        )


def run_search(plan: TunePlan, root: Path, jobs: int, *, command: list[str] | None = None) -> int:
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    root = root.resolve()
    storage = (root / plan.storage).resolve()
    storage.parent.mkdir(parents=True, exist_ok=True)
    command = command or [sys.executable, "-m", "ofrl.train"]
    with storage.with_suffix(storage.suffix + ".lock").open("a") as lock:
        try:
            lock_file(lock, blocking=False)
        except BlockingIOError as exc:
            raise ValueError("This tuning storage already has an active search or trainer") from exc
        searches = _open_studies(plan, root)
        for search in searches:
            _recover(search, root)
        _write_outputs(searches, plan, root)
        order = deque(searches)
        active: list[RunningTrial] = []
        with _interrupt_flag() as interrupted:
            try:
                while True:
                    for child in active[:]:
                        if interrupted[0] and not child.interrupted and not child.pruned:
                            child.interrupted = True
                            child.stop()
                        if _poll(child, plan, root):
                            active.remove(child)
                            _write_outputs(searches, plan, root)
                    if interrupted[0]:
                        if not active:
                            return 130
                    else:
                        for _ in range(len(order)):
                            if len(active) >= jobs or interrupted[0]:
                                break
                            search = order.popleft()
                            order.append(search)
                            running = [child for child in active if child.search is search]
                            finished, failed = _counts(search.trials())
                            if (
                                finished + len(running) >= plan.trials
                                or failed + len(running) >= 3
                                or any(_is_baseline(child.trial) for child in running)
                            ):
                                continue
                            child = _launch(search, plan, root, command, lock.fileno())
                            if child is None:
                                _write_outputs(searches, plan, root)
                            else:
                                active.append(child)
                        if not active and all(
                            finished >= plan.trials or failed >= 3
                            for finished, failed in (
                                _counts(search.trials()) for search in searches
                            )
                        ):
                            break
                    if active:
                        sleep(0.1)
            finally:
                for child in active:
                    if not child.pruned and not child.interrupted:
                        child.stop()
                for child in active:
                    child.process.wait()

        failed_searches = [search.name for search in searches if _counts(search.trials())[1] >= 3]
        for name in failed_searches:
            print(f"{name}: stopped after 3 failed trials", file=sys.stderr)
        return int(bool(failed_searches))


def print_status(plan: TunePlan, root: Path) -> None:
    for search in _open_studies(plan, root):
        trials = search.trials()
        finished, _ = _counts(trials)
        pruned = sum(trial.state == TrialState.PRUNED for trial in trials)
        failed = sum(trial.state == TrialState.FAIL for trial in trials)
        running = sum(trial.state == TrialState.RUNNING for trial in trials)
        best = search.best()
        score = f"{best.value} (trial {best.number})" if best else "-"
        print(
            f"{search.name}: {finished} finished, {pruned} pruned, {failed} failed, "
            f"{running} running, best {score}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    try:
        plan = load_plan(args.plan)
        root = Path.cwd()
        if args.status:
            print_status(plan, root)
        else:
            raise SystemExit(run_search(plan, root, args.jobs))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
