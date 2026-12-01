"""Run and resume a local experiment plan. Paths in plans are repository-relative."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tomllib
from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from string import Formatter
from time import sleep
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ofrl.agents.model_config import DEFAULT_MODEL, INIT_FIELDS
from ofrl.train import _interrupt_flag
from ofrl.train_config import TrainConfig, _override_items, load_config

type Status = Literal["running", "completed", "interrupted", "failed"]
_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


class PlanJob(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: Path
    seeds: list[int] = Field(min_length=1)
    overrides: dict[str, Any] | list[str] = Field(default_factory=dict)
    name: str = "{config_stem}_seed{seed}"


class QueuePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    jobs: list[PlanJob] = Field(min_length=1)


@dataclass(frozen=True)
class Job:
    config: TrainConfig
    digest: str

    @property
    def name(self) -> str:
        return self.config.run_name


def _format_template(template: str, fields: dict[str, str | int]) -> str:
    for _, field, _, _ in Formatter().parse(template):
        if field is not None and field not in fields:
            raise ValueError(f"Unknown template field {field!r}")
    try:
        return template.format_map(fields)
    except (KeyError, IndexError) as exc:
        raise ValueError(f"Unknown template field {exc}") from exc


def _format_override(value: Any, fields: dict[str, str | int]) -> Any:
    if isinstance(value, str):
        return _format_template(value, fields)
    if isinstance(value, list):
        return [_format_override(item, fields) for item in value]
    if isinstance(value, dict):
        return {key: _format_override(item, fields) for key, item in value.items()}
    return value


def load_plan(path: Path, root: Path) -> list[Job]:
    with path.open("rb") as file:
        plan = QueuePlan.model_validate(tomllib.load(file))
    jobs: dict[str, Job] = {}
    for entry in plan.jobs:
        items = list(_override_items(entry.overrides))
        for seed in entry.seeds:
            fields: dict[str, str | int] = {"config_stem": entry.config.stem, "seed": seed}
            name = _format_template(entry.name, fields)
            if not _SAFE_NAME.fullmatch(name) or name in jobs:
                raise ValueError(f"Invalid or duplicate run name {name!r}")
            overrides = {key: _format_override(value, fields) for key, value in items}
            config = load_config(root / entry.config, {**overrides, "seed": seed, "run_name": name})
            resolved = config.model_dump(mode="json")
            # Preserve the manifest identity of jobs queued before observation modes.
            env = resolved["env"]
            if isinstance(env, dict) and env["observation"] == "fair":
                del env["observation"]
            if isinstance(env, dict) and env["self_play"] is None:
                del env["self_play"]
            for stage in resolved["curriculum"] or []:
                if stage["self_play"] is None:
                    del stage["self_play"]
            del resolved["bc_patience"]
            for field in ("init_from", "engine_max_ticks"):
                if resolved[field] is None:
                    del resolved[field]
            for field in INIT_FIELDS:
                if resolved["model"][field] == getattr(DEFAULT_MODEL, field):
                    del resolved["model"][field]
            canonical = json.dumps(resolved, sort_keys=True)
            jobs[name] = Job(config, hashlib.sha256(canonical.encode()).hexdigest())
    return list(jobs.values())


@dataclass(frozen=True)
class Event:
    run_name: str
    config_hash: str
    status: Status
    steps: int
    mlflow_run_id: str | None
    started_at: str
    timestamp: str
    log_path: str
    attempt: str
    checkpoint: str | None
    last_win_rate: float | None = None
    returncode: int | None = None


@dataclass(frozen=True)
class Progress:
    run_id: str | None = None
    checkpoint: Path | None = None
    steps: int = 0
    win_rate: float | None = None


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()


class Manifest:
    def __init__(self, root: Path, *, repair: bool = False) -> None:
        self.root = root
        self.runs = root / "runs"
        self.path = self.runs / "queue.jsonl"
        self.latest: dict[str, Event] = {}
        self.completed: dict[str, Event] = {}
        if self.path.exists():
            # A crash can leave a partial final line. The previous event still
            # describes the last durable attempt.
            data = self.path.read_bytes()
            lines = data.splitlines(keepends=True)
            if lines and not lines[-1].endswith(b"\n"):
                partial = lines.pop()
                if repair:
                    with self.path.open("r+b") as file:
                        file.truncate(len(data) - len(partial))
            for line in lines:
                event = Event(**json.loads(line))
                self._index(event)

    def record(self, event: Event) -> None:
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(event)) + "\n")
            file.flush()
            os.fsync(file.fileno())
        self._index(event)

    def _index(self, event: Event) -> None:
        self.latest[event.run_name] = event
        if event.status == "completed":
            self.completed[event.run_name] = event

    def attempt_dir(self, attempt: str) -> Path:
        return self.runs / ".queue" / attempt

    def progress(self, event: Event | None, *, live: bool = False) -> Progress:
        if event is None:
            return Progress()
        if event.status != "running":
            return Progress(
                event.mlflow_run_id,
                self.root / event.checkpoint if event.checkpoint else None,
                event.steps,
                event.last_win_rate,
            )

        import polars as pl
        import torch

        pointer = self.attempt_dir(event.attempt) / "run-id"
        run_id = pointer.read_text().strip() if pointer.exists() else event.mlflow_run_id
        if run_id is not None and not _SAFE_NAME.fullmatch(run_id):
            raise ValueError(f"Invalid MLflow run id for {event.run_name!r}")
        run_dir = self.runs / run_id if run_id else None
        path = self.root / event.checkpoint if event.checkpoint else None
        steps = event.steps
        resume_run_id = event.mlflow_run_id
        if run_dir is not None:
            candidates = list((run_dir / "snapshots").glob("checkpoint_*.pt"))
            latest = run_dir / "checkpoint.pt"
            if latest.is_file():
                state = torch.load(latest, map_location="cpu", weights_only=True)
                if state["steps"] >= steps:
                    path, steps, resume_run_id = latest, state["steps"], run_id
            if candidates:
                snapshot = max(candidates, key=lambda candidate: int(candidate.stem.split("_")[-1]))
                if int(snapshot.stem.split("_")[-1]) > steps:
                    state = torch.load(snapshot, map_location="cpu", weights_only=True)
                    path, steps, resume_run_id = snapshot, state["steps"], run_id

        if run_dir is None or not (run_dir / "metrics.parquet").is_file():
            run_dir = self.runs / resume_run_id if resume_run_id else None
        win_rate = event.last_win_rate
        if run_dir is not None and (run_dir / "metrics.parquet").is_file():
            metrics = pl.read_parquet(run_dir / "metrics.parquet")
            if len(metrics) and live:
                steps = max(steps, int(metrics["steps"][-1]))
            if "win_rate" in metrics.columns:
                rates = metrics.filter(pl.col("steps") <= steps)["win_rate"].drop_nulls()
                if len(rates):
                    win_rate = float(rates[-1])
        return Progress(resume_run_id if path else run_id, path, steps, win_rate)


@dataclass
class RunningJob:
    job: Job
    event: Event
    process: subprocess.Popen[bytes]
    stop_requested: bool = False


def _launch(
    job: Job,
    progress: Progress,
    manifest: Manifest,
    command: list[str],
    lock_fd: int,
) -> RunningJob:
    attempt = uuid4().hex
    attempt_dir = manifest.attempt_dir(attempt)
    attempt_dir.mkdir(parents=True)
    config_path = attempt_dir / "config.json"
    config_path.write_text(job.config.model_dump_json())
    log_path = manifest.runs / "logs" / f"{job.name}.log"
    log_path.parent.mkdir(exist_ok=True)
    now = _timestamp()
    event = Event(
        job.name,
        job.digest,
        "running",
        progress.steps,
        progress.run_id,
        now,
        now,
        str(log_path.relative_to(manifest.root)),
        attempt,
        str(progress.checkpoint.relative_to(manifest.root)) if progress.checkpoint else None,
        progress.win_rate,
    )
    manifest.record(event)
    with log_path.open("ab") as log:
        log.write(f"\n[{now}] {job.name}, starting at step {progress.steps}\n".encode())
    extra = ["--resume", str(progress.checkpoint)] if progress.checkpoint is not None else []
    process = launch_trainer(command, manifest.root, attempt_dir, log_path, lock_fd, extra)
    return RunningJob(job, event, process)


def launch_trainer(
    command: list[str],
    root: Path,
    attempt_dir: Path,
    log_path: Path,
    lock_fd: int,
    extra: list[str],
) -> subprocess.Popen[bytes]:
    args = [
        *command,
        "--resolved-config",
        str(attempt_dir / "config.json"),
        "--run-id-file",
        str(attempt_dir / "run-id"),
        *extra,
    ]
    with log_path.open("ab") as log:
        return subprocess.Popen(
            args,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(lock_fd,),
        )


def _finish(
    manifest: Manifest,
    job: Job,
    event: Event,
    progress: Progress,
    status: Status,
    returncode: int | None,
) -> None:
    # Keep the attempt's checkpoint even when its child exits unsuccessfully.
    path = progress.checkpoint
    if status == "completed" and path is not None and path.parent.name == "snapshots":
        # If a trainer died between publishing a snapshot and updating latest,
        # make the recovered final checkpoint available at the normal entry point.
        latest = path.parent.parent / "checkpoint.pt"
        temporary = latest.with_suffix(".recovered")
        temporary.unlink(missing_ok=True)
        os.link(path, temporary)
        temporary.replace(latest)
        path = latest
    manifest.record(
        Event(
            job.name,
            job.digest,
            status,
            progress.steps,
            progress.run_id,
            event.started_at,
            _timestamp(),
            event.log_path,
            event.attempt,
            str(path.relative_to(manifest.root)) if path else None,
            progress.win_rate,
            returncode,
        )
    )
    suffix = f" (see {event.log_path})" if status == "failed" else ""
    print(f"{job.name}: {status} at {progress.steps:,} steps{suffix}", flush=True)


def print_status(jobs: list[Job], root: Path) -> None:
    lock_path = root / "runs" / ".queue.lock"
    running = False
    if lock_path.exists():
        with lock_path.open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                running = True
    manifest = Manifest(root)
    width = max(len("Run name"), *(len(job.name) for job in jobs))
    print(f"{'Run name':<{width}}  {'Status':<12}  {'Steps done / total':>23}  Last win rate")
    for job in jobs:
        event = manifest.latest.get(job.name)
        status = event.status if event else "pending"
        progress = manifest.progress(event, live=running)
        if status == "running" and not running:
            status = "completed" if progress.steps >= job.config.total_steps else "interrupted"
        rate = f"{progress.win_rate:.1%}" if progress.win_rate is not None else "-"
        steps = f"{progress.steps:,} / {job.config.total_steps:,}"
        print(f"{job.name:<{width}}  {status:<12}  {steps:>23}  {rate}")


def run_queue(
    jobs: list[Job],
    root: Path,
    concurrency: int,
    *,
    retry_failed: bool = False,
    command: list[str] | None = None,
) -> int:
    if concurrency < 1:
        raise ValueError("--jobs must be positive")
    root = root.resolve()
    runs = root / "runs"
    runs.mkdir(exist_ok=True)
    command = command or [sys.executable, "-m", "ofrl.train"]
    with (runs / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("A queue or one of its trainers is already running") from exc
        manifest = Manifest(root, repair=True)
        for job in jobs:
            previous = manifest.latest.get(job.name)
            if previous is not None and previous.config_hash != job.digest:
                raise ValueError(f"Resolved config changed for {job.name!r}")
        pending = deque(jobs)
        active: list[RunningJob] = []
        failed = False
        with _interrupt_flag() as interrupted:
            try:
                while pending or active:
                    while pending and len(active) < concurrency and not interrupted[0]:
                        job = pending.popleft()
                        event = manifest.latest.get(job.name)
                        if event and (
                            event.status == "completed"
                            or (event.status == "failed" and not retry_failed)
                        ):
                            continue
                        progress = manifest.progress(event)
                        if (
                            event
                            and event.status == "running"
                            and progress.steps >= job.config.total_steps
                        ):
                            _finish(manifest, job, event, progress, "completed", None)
                            continue
                        if progress.checkpoint is not None and not progress.checkpoint.is_file():
                            raise ValueError(
                                f"Missing checkpoint for {job.name!r}: {progress.checkpoint}"
                            )
                        active.append(_launch(job, progress, manifest, command, lock.fileno()))
                    for child in active[:]:
                        code = child.process.poll()
                        if code is None:
                            if interrupted[0] and not child.stop_requested:
                                child.process.send_signal(signal.SIGINT)
                                child.stop_requested = True
                            continue
                        progress = manifest.progress(child.event)
                        status: Status
                        if child.stop_requested:
                            status = (
                                "completed"
                                if code == 0 and progress.steps >= child.job.config.total_steps
                                else "interrupted"
                            )
                        elif code != 0:
                            status = "failed"
                            failed = True
                        else:
                            status = (
                                "completed"
                                if progress.steps >= child.job.config.total_steps
                                else "interrupted"
                            )
                        _finish(manifest, child.job, child.event, progress, status, code)
                        active.remove(child)
                    if interrupted[0] and not active:
                        return 130
                    if active and (len(active) >= concurrency or not pending or interrupted[0]):
                        sleep(0.1)
            finally:
                # Exceptions in the supervisor also leave children a chance to checkpoint.
                for child in active:
                    if child.process.poll() is None and not child.stop_requested:
                        child.process.send_signal(signal.SIGINT)
                for child in active:
                    child.process.wait()
        return int(failed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    try:
        jobs = load_plan(args.plan, root)
        if args.status:
            print_status(jobs, root)
        else:
            raise SystemExit(run_queue(jobs, root, args.jobs, retry_failed=args.retry_failed))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
