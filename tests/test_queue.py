"""Use isolated fake trainers to exercise the local queue supervisor."""

import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from test_env import _process_exists, _wait_until, runs_unix_only, unix_only
from test_train import CONFIGS

from ofrl.queue import Manifest, load_plan, print_status, run_queue

FAKE_TRAINER = """
import argparse
import json
import os
import signal
import time
from pathlib import Path

import polars as pl
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--resolved-config", type=Path)
parser.add_argument("--run-id-file", type=Path)
parser.add_argument("--resume", type=Path)
args = parser.parse_args()
config = json.loads(args.resolved_config.read_text())
name = config["run_name"]
steps = config["total_steps"]
path = Path("runs") / name
path.mkdir(exist_ok=True)
if args.resume:
    resumed = torch.load(args.resume, weights_only=True)["steps"]
    (path / "resumed").write_text(str(resumed))

stop = False

def request_stop(signum, frame):
    global stop
    stop = True

signal.signal(signal.SIGINT, request_stop)
args.run_id_file.write_text(name)
(path / "ready").write_text(str(os.getpid()))
if Path("hold").exists():
    deadline = time.monotonic() + 20
    while not stop and not Path("release").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("test failed to release fake trainer")
        time.sleep(0.01)
if Path(f"fail-{name}").exists():
    raise ValueError("Fake training error")
if (Path(f"partial-{name}").exists() and not args.resume) or stop:
    steps //= 2
checkpoint = path / "checkpoint.pt"
torch.save({"steps": steps}, checkpoint)
pl.DataFrame({"steps": [steps], "win_rate": [0.75]}).write_parquet(path / "metrics.parquet")
"""


@pytest.fixture
def fake_plan(tmp_path: Path) -> tuple[Path, list[str]]:
    config = tmp_path / "smoke.toml"
    config.write_text((CONFIGS / config.name).read_text())
    plan = tmp_path / "queue.toml"
    plan.write_text(
        """
[[jobs]]
config = "smoke.toml"
seeds = [0, 1]
name = "{config_stem}-{seed}"
[jobs.overrides]
total_steps = 128
learner_device = "cpu"
"""
    )
    trainer = tmp_path / "fake_trainer.py"
    trainer.write_text(FAKE_TRAINER)
    return plan, [sys.executable, str(trainer)]


@runs_unix_only
def test_queue_skips_completed_and_resumes_interrupted(
    tmp_path: Path, fake_plan: tuple[Path, list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    plan, command = fake_plan
    jobs = load_plan(plan, tmp_path)
    (tmp_path / "partial-smoke-0").touch()
    assert run_queue(jobs, tmp_path, 1, command=command) == 0
    manifest = Manifest(tmp_path)
    assert manifest.latest["smoke-0"].status == "interrupted"
    assert manifest.latest["smoke-0"].steps == 64
    assert manifest.latest["smoke-1"].status == "completed"
    assert run_queue(jobs, tmp_path, 1, command=command) == 0
    assert (tmp_path / "runs/smoke-0/resumed").read_text() == "64"
    manifest = Manifest(tmp_path)
    assert manifest.latest["smoke-0"].status == "completed"
    assert manifest.latest["smoke-1"].status == "completed"
    previous = manifest.path.read_bytes()
    assert len(previous.splitlines()) == 6
    assert run_queue(jobs, tmp_path, 1, command=command) == 0
    assert manifest.path.read_bytes() == previous
    print_status(jobs, tmp_path)
    assert "75.0%" in capsys.readouterr().out
    plan.write_text(plan.read_text().replace("128", "256"))
    with pytest.raises(ValueError, match="Resolved config changed"):
        run_queue(load_plan(plan, tmp_path), tmp_path, 1, command=command)


@runs_unix_only
def test_failure_is_recorded_and_other_jobs_continue(
    tmp_path: Path, fake_plan: tuple[Path, list[str]]
) -> None:
    plan, command = fake_plan
    jobs = load_plan(plan, tmp_path)
    fail = tmp_path / "fail-smoke-0"
    fail.touch()
    assert run_queue(jobs, tmp_path, 1, command=command) == 1
    manifest = Manifest(tmp_path)
    event = manifest.latest["smoke-0"]
    assert event.status == "failed"
    assert event.returncode == 1
    assert "Fake training error" in (tmp_path / event.log_path).read_text()
    assert manifest.latest["smoke-1"].status == "completed"
    fail.unlink()
    assert run_queue(jobs, tmp_path, 1, command=command) == 0
    assert Manifest(tmp_path).latest["smoke-0"].status == "failed"
    assert run_queue(jobs, tmp_path, 1, retry_failed=True, command=command) == 0
    assert Manifest(tmp_path).latest["smoke-0"].status == "completed"


@unix_only
def test_parallel_jobs_and_ctrl_c(tmp_path: Path, fake_plan: tuple[Path, list[str]]) -> None:
    plan, command = fake_plan
    hold = tmp_path / "hold"
    hold.touch()
    supervisor = tmp_path / "supervisor.py"
    supervisor.write_text(
        """
import sys
from pathlib import Path

from ofrl.queue import load_plan, run_queue

plan = Path(sys.argv[1])
root = Path.cwd()
raise SystemExit(run_queue(load_plan(plan, root), root, 2, command=sys.argv[2:]))
"""
    )
    processes = [tmp_path / f"runs/smoke-{seed}/ready" for seed in (0, 1)]
    with subprocess.Popen(
        [sys.executable, str(supervisor), str(plan), *command],
        cwd=tmp_path,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        try:
            assert _wait_until(lambda: all(path.exists() for path in processes), timeout=15)
            pids = [int(path.read_text()) for path in processes]
            assert all(map(_process_exists, pids))
            process.send_signal(signal.SIGINT)
            output, _ = process.communicate(timeout=15)
            assert process.returncode == 130, output
            assert all(not _process_exists(pid) for pid in pids)
        finally:
            if process.poll() is None:
                (tmp_path / "release").touch()
                process.communicate(timeout=15)
    manifest = Manifest(tmp_path)
    assert [event.status for event in manifest.latest.values()] == ["interrupted"] * 2
    assert [event.steps for event in manifest.latest.values()] == [64] * 2
    assert len({event.mlflow_run_id for event in manifest.latest.values()}) == 2
    hold.unlink()
    assert run_queue(load_plan(plan, tmp_path), tmp_path, 2, command=command) == 0
    assert [event.status for event in Manifest(tmp_path).latest.values()] == ["completed"] * 2
    assert (tmp_path / "runs/smoke-1/resumed").read_text() == "64"


@runs_unix_only
def test_queue_recovers_a_manifest_left_running(
    tmp_path: Path, fake_plan: tuple[Path, list[str]]
) -> None:
    plan, command = fake_plan
    jobs = load_plan(plan, tmp_path)
    (tmp_path / "partial-smoke-0").touch()
    assert run_queue(jobs, tmp_path, 1, command=command) == 0
    path = Manifest(tmp_path).path
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    # Lose the first completion record and leave a torn line at the end.
    lines = [line for line in lines if line["run_name"] != "smoke-0" or line["status"] == "running"]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines) + '{"run_name"')
    assert run_queue(jobs, tmp_path, 1, command=command) == 0
    assert Manifest(tmp_path).latest["smoke-0"].status == "completed"
    assert (tmp_path / "runs/smoke-0/resumed").read_text() == "64"


def test_phase_a_plan_loads_and_run_names_are_unique() -> None:
    root = CONFIGS.parent
    jobs = load_plan(root / "plans/phase_a.toml", root)
    assert len(jobs) == len({job.name for job in jobs}) == 30
    for job in jobs:
        config = job.config
        env = config.stage_env(0)
        assert config.total_steps == 2_000_000
        assert config.snapshot_every_steps == 250_000
        assert (env.maps, env.difficulty, env.num_nations, env.num_tribes) == (
            ["big_plains"],
            "Medium",
            4,
            11,
        )


def test_phase_b_training_plan_loads() -> None:
    root = CONFIGS.parent
    jobs = load_plan(root / "plans/phase_b_train.toml", root)
    assert len(jobs) == len({job.name for job in jobs}) == 15
    for job in jobs:
        env = job.config.stage_env(0)
        assert job.config.model.encoder in {"deepsets", "glpe", "attention"}
        assert env.max_neighbors == 128
        assert (env.maps, env.difficulty, env.num_nations, env.num_tribes) == (
            ["big_plains"],
            "Medium",
            4,
            11,
        )


def test_phase_c_curriculum_plan_loads() -> None:
    root = CONFIGS.parent
    jobs = load_plan(root / "plans/phase_c_train.toml", root)
    assert len(jobs) == len({job.name for job in jobs}) == 15
    arms = {job.name.rsplit("_seed", 1)[0]: job.config for job in jobs}
    assert arms["curriculum_glpe_human"].stage_env(0).observation == "human"
    assert arms["curriculum_glpe_fair"].stage_env(0).observation == "fair"
    assert arms["curriculum_mlp_sorted_human"].model.encoder == "mlp"
    for job in jobs:
        config = job.config
        assert config.total_steps == 5_000_000
        assert config.curriculum is not None
        assert [stage.difficulty for stage in config.curriculum] == [
            "Easy",
            "Medium",
            "Hard",
            "Impossible",
        ]
        assert config.stage_env(0).max_neighbors == 16


def test_override_templates_are_resolved_per_seed(tmp_path: Path) -> None:
    root = CONFIGS.parent
    path = tmp_path / "jobs.toml"
    template = """
[[jobs]]
config = "configs/smoke.toml"
seeds = [1, 2]
[jobs.overrides]
init_from = "{config_stem}_previous_seed{seed}"
env.record_dir = "replays/{seed}"
"""
    path.write_text(template)
    first, second = load_plan(path, root)
    assert first.config.init_from == "smoke_previous_seed1"
    assert second.config.init_from == "smoke_previous_seed2"
    assert second.config.stage_env(0).record_dir == Path("replays/2")
    path.write_text(template.replace("_previous_", "_other_"))
    assert load_plan(path, root)[0].digest != first.digest
    path.write_text(template.replace("{seed}", "{missing}"))
    with pytest.raises(ValueError, match="Unknown template field 'missing'"):
        load_plan(path, root)


def test_world_plan_continues_each_phase_c_run() -> None:
    root = CONFIGS.parent
    jobs = load_plan(root / "plans/world_train.toml", root)
    assert len(jobs) == 15
    for job in jobs:
        arm_seed = job.name.removeprefix("world_")
        assert job.config.init_from == f"curriculum_{arm_seed}"
        assert job.config.curriculum is None
        assert job.config.engine_max_ticks == 15_000
        env = job.config.stage_env(0)
        assert env.maps == ["world"]
        assert env.max_ticks is None
        assert env.observation == ("fair" if "fair" in job.name else "human")


def test_explicit_target_heads_change_job_digest(tmp_path: Path) -> None:
    root = CONFIGS.parent
    path = tmp_path / "jobs.toml"
    template = """
[[jobs]]
config = "configs/smoke.toml"
seeds = [1]
"""
    path.write_text(template)
    (default,) = load_plan(path, root)
    digests = {default.digest}
    for head in ("slot", "pointer"):
        path.write_text(template + f'[jobs.overrides]\nmodel.target_head = "{head}"\n')
        (job,) = load_plan(path, root)
        assert job.config.model.target_head == head
        digests.add(job.digest)
    assert len(digests) == 3
