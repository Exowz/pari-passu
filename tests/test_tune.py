"""Initialisation compatibility and tuning from sampled config to training artifacts."""

import csv
import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
import optuna
import polars as pl
import pytest
import torch
from optuna.trial import TrialState
from test_env import runs_unix_only
from torch import nn

from ofrl import tune
from ofrl.agents import encoders, policy
from ofrl.agents.model_config import EncoderKind, ModelConfig
from ofrl.queue import load_plan as load_queue
from ofrl.train import make_policy
from ofrl.train_config import TrainConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_search_space() -> None:
    plan = tune.load_plan(ROOT / "plans/tune.toml")
    study = optuna.create_study()
    for network in plan.networks:
        base = load_config(ROOT / network.config)
        encoder = base.model.encoder
        fixed = optuna.trial.FixedTrial(tune.baseline(encoder))
        real = study.ask()
        for trial in (fixed, real):
            params = tune.sample(trial, encoder)
            config = tune.trial_config(base, params, plan, network.name, 0)
            assert config.model.width == "match"
            assert ("model.glpe_layers" in params) == (encoder == "glpe")
            assert ("model.attention_layers" in params) == (encoder == "attention")
            assert ("model.heads" in params) == (encoder == "attention")
        assert tune.sample(fixed, encoder) == tune.baseline(encoder)
        assert base.ppo == tune.trial_config(base, fixed.params, plan, network.name, 0).ppo
        study.tell(real, 0.0)


@pytest.mark.parametrize("encoder", ["mlp", "deepsets", "glpe", "attention"])
def test_initialization_matches_legacy(
    encoder: EncoderKind, monkeypatch: pytest.MonkeyPatch
) -> None:
    def make() -> policy.OpenFrontPolicy:
        torch.manual_seed(42)
        return policy.OpenFrontPolicy.from_config(ModelConfig(encoder=encoder, width=16), 16)

    actual = make()
    default = ModelConfig(encoder=encoder, width=16)
    explicit = default.model_copy(update={"target_head": default.resolved_target_head})
    torch.manual_seed(42)
    torch.testing.assert_close(
        policy.OpenFrontPolicy.from_config(explicit, 16).state_dict(),
        actual.state_dict(),
        rtol=0,
        atol=0,
    )

    def legacy_hidden(modules: Any, _model: ModelConfig) -> None:
        for module in modules:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=2**0.5)
                nn.init.zeros_(module.bias)

    # The legacy constructor calls type, value, target, and troop heads in this order.
    old_gains = iter((0.01, 1.0, 0.01, 0.01))

    def legacy_output(inputs: int, outputs: int, _model: ModelConfig, _gain: float) -> nn.Linear:
        layer = nn.Linear(inputs, outputs)
        nn.init.orthogonal_(layer.weight, gain=next(old_gains))
        nn.init.zeros_(layer.bias)
        return layer

    monkeypatch.setattr(encoders, "_initialize", legacy_hidden)
    monkeypatch.setattr(policy, "_initialize", legacy_hidden)
    monkeypatch.setattr(policy, "_output", legacy_output)
    legacy_weights = make().state_dict()
    torch.testing.assert_close(actual.state_dict(), legacy_weights, rtol=0, atol=0)
    monkeypatch.undo()
    checkpoint_config = TrainConfig.model_validate({"model": {"encoder": encoder, "width": 16}})
    make_policy(checkpoint_config).load_state_dict(legacy_weights)


def test_initialization_schemes_and_gains() -> None:
    def make(**values: Any) -> policy.OpenFrontPolicy:
        torch.manual_seed(42)
        return policy.OpenFrontPolicy.from_config(ModelConfig(width=16, **values), 16)

    normal = make()
    xavier = make(init="xavier")
    torch_default = make(init="torch")
    torch.testing.assert_close(
        torch_default.state_dict(),
        make(init="torch", hidden_gain=0.5, policy_gain=0.5, value_gain=0.5).state_dict(),
        rtol=0,
        atol=0,
    )
    assert torch.count_nonzero(torch_default.type_head.bias)
    assert not torch.count_nonzero(xavier.type_head.bias)
    assert not torch.equal(xavier.type_head.weight, normal.type_head.weight)
    assert not torch.equal(xavier.value_head.weight, torch_default.value_head.weight)
    for scheme in ("orthogonal", "xavier"):
        baseline = make(init=scheme)
        scaled = make(init=scheme, hidden_gain=2 * 2**0.5, policy_gain=0.02, value_gain=2)
        for key, weight in baseline.state_dict().items():
            factor = 2 if key.endswith(".weight") and "embedding" not in key else 1
            torch.testing.assert_close(scaled.state_dict()[key], weight * factor, rtol=0, atol=0)


def test_queue_digests_are_unchanged() -> None:
    expected = {
        "phase_a": "ee372ea524c897ae0f70f4b7814dcf7133fac6793841108cd001f931c095f0cf",
        "phase_b_train": "432c158475038a128fa9c0a8d24de8800f93a2158a5b52f9cda0541fb789220e",
        "phase_c_train": "e36da3bce9d41be240df4aec308645477bf213cb8757696683e078df0034cbd5",
        "world_train": "a7aa2964c9d5bda3c71875790fc7f7281249d7b8b1eb52ef7b3c8319201edd5c",
    }
    for name, digest in expected.items():
        jobs = load_queue(ROOT / "plans" / f"{name}.toml", ROOT)
        assert hashlib.sha256("".join(job.digest for job in jobs).encode()).hexdigest() == digest


_FAKE_TRAINER = """\
import argparse
import json
import signal
from pathlib import Path
from time import sleep

import polars as pl

parser = argparse.ArgumentParser()
for flag in ('resolved-config', 'run-id-file', 'study'):
    parser.add_argument('--' + flag)
parser.add_argument('--trial', type=int)
parser.add_argument('--report-every-steps', type=int)
args = parser.parse_args()
config = json.loads(Path(args.resolved_config).read_text())
name = config['run_name']
assert config['seed'] == 100 + args.trial
assert name == f'{args.study}_trial{args.trial:03d}'
with Path('launches').open('a') as log:
    print(name, file=log)
if args.study == 'tune_first' and args.trial == 1:
    raise SystemExit(2)
run = Path('runs') / name
run.mkdir(parents=True)
def stop(*unused):
    (run / 'stopped').touch()
    raise SystemExit(0)
signal.signal(signal.SIGINT, stop)
pointer = Path(args.run_id_file)
pointer.with_suffix('.tmp').write_text(name)
pointer.with_suffix('.tmp').replace(pointer)
def publish(steps, counts, outcomes):
    for name, data in (
        ('games', {'outcome': outcomes}),
        ('metrics', {'steps': steps, 'games_finished': counts}),
    ):
        temporary = run / f'{name}.tmp'
        pl.DataFrame(data).write_parquet(temporary)
        temporary.replace(run / f'{name}.parquet')
publish([10], [2], ['win', 'loss'])
if (args.study == 'tune_second' and args.trial == 1) or Path('hold').exists():
    sleep(20)
publish([10, 23, 30], [2, 4, 5], ['win', 'loss', 'win', 'win', 'loss'])
"""


def make_plan(*names: str, **values: Any) -> tune.TunePlan:
    settings = {
        "trials": 2,
        "trial_steps": 30,
        "report_every_steps": 10,
        "objective_games": 2,
        **values,
    }
    return tune.TunePlan(
        storage=Path("runs/optuna.db"),
        csv=Path("results/tuning.csv"),
        sampler_seed=0,
        networks=[tune.Network(name=name, config=ROOT / "configs/smoke.toml") for name in names],
        **settings,
    )


@runs_unix_only
def test_scheduler_resume_prune_fail_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = make_plan("first", "second", trials=3)
    fake = tmp_path / "fake.py"
    fake.write_text(_FAKE_TRAINER)
    command = [sys.executable, str(fake)]

    def prune(trial: optuna.Trial) -> bool:
        return trial.study.study_name == "tune_second" and trial.number == 1

    monkeypatch.setattr(optuna.Trial, "should_prune", prune)
    assert tune.run_search(plan, tmp_path, 1, command=command) == 0
    assert (tmp_path / "launches").read_text().splitlines() == [
        "tune_first_trial000",
        "tune_second_trial000",
        "tune_first_trial001",
        "tune_second_trial001",
        "tune_first_trial002",
        "tune_second_trial002",
    ]
    assert (tmp_path / "runs/tune_second_trial001/stopped").is_file()
    searches = tune._open_studies(plan, tmp_path)
    assert [trial.state for trial in searches[0].trials()] == [
        TrialState.COMPLETE,
        TrialState.FAIL,
        TrialState.COMPLETE,
    ]
    assert [trial.state for trial in searches[1].trials()] == [
        TrialState.COMPLETE,
        TrialState.PRUNED,
        TrialState.COMPLETE,
    ]
    assert searches[0].study.best_trial.intermediate_values == {10: 0.5, 20: 1.0, 30: 0.5}
    assert [search.study.best_value for search in searches] == [0.5, 0.5]

    stale = searches[0].study.ask()
    resumed = plan.model_copy(update={"trials": 4})
    assert tune.run_search(resumed, tmp_path, 2, command=command) == 0
    assert set((tmp_path / "launches").read_text().splitlines()[-2:]) == {
        "tune_first_trial004",
        "tune_second_trial003",
    }
    old = searches[0].trials()[stale.number]
    assert old.state == TrialState.FAIL and old.user_attrs["stale"]
    assert tune._counts(searches[0].trials()) == (4, 1)
    with (tmp_path / plan.csv).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 9
    assert json.loads(rows[0]["intermediate_values"]) == {"10": 0.5, "20": 1.0, "30": 0.5}
    assert rows[0]["mlflow_run_id"] == "tune_first_trial000"
    assert rows[0]["steps_reached"] == "30"
    assert rows[0]["model.heads"] == ""
    for search in searches:
        path = tmp_path / "configs/tuned" / f"{search.name}.toml"
        assert path.read_text().startswith("# Trial 0, objective 0.5")
        assert load_config(path).model.width == "match"
    tune.print_status(resumed, tmp_path)
    assert "first: 4 finished, 0 pruned, 2 failed, 0 running, best 0.5 (trial 0)" in (
        capsys.readouterr().out
    )


@runs_unix_only
def test_interrupt_stops_all_trainers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = make_plan("left", "right", trials=1)
    fake = tmp_path / "fake.py"
    fake.write_text(_FAKE_TRAINER)
    hold = tmp_path / "hold"
    hold.touch()
    interrupted = [False]

    @contextmanager
    def interrupt_flag() -> Iterator[list[bool]]:
        yield interrupted

    poll = tune._poll
    ready: set[str] = set()

    def poll_and_interrupt(child: tune.RunningTrial, plan: tune.TunePlan, root: Path) -> bool:
        finished = poll(child, plan, root)
        if child.steps:
            ready.add(child.search.name)
        if len(ready) == 2:
            interrupted[0] = True
        return finished

    monkeypatch.setattr(tune, "_interrupt_flag", interrupt_flag)
    monkeypatch.setattr(tune, "_poll", poll_and_interrupt)
    assert tune.run_search(plan, tmp_path, 2, command=[sys.executable, str(fake)]) == 130
    assert len(list((tmp_path / "runs").glob("*/stopped"))) == 2
    for search in tune._open_studies(plan, tmp_path):
        assert [trial.state for trial in search.trials()] == [TrialState.RUNNING]
        tune._recover(search, tmp_path)
        trials = search.trials()
        assert [trial.state for trial in trials] == [TrialState.FAIL, TrialState.WAITING]
        assert tune._is_baseline(trials[1])
        assert tune._counts(trials) == (0, 0)


def test_read_table_tolerates_a_file_being_replaced(tmp_path: Path) -> None:
    path = tmp_path / "metrics.parquet"
    pl.DataFrame({"steps": [10], "games_finished": [2]}).write_parquet(path)
    assert tune._read_table(path, ["steps"]) is not None
    path.write_bytes(path.read_bytes()[:-20])
    assert tune._read_table(path, ["steps"]) is None
    assert tune._read_table(tmp_path / "missing.parquet", ["steps"]) is None


@runs_unix_only
@pytest.mark.slow
def test_short_real_trial(tmp_path: Path) -> None:
    plan = make_plan(
        "smoke",
        trials=1,
        trial_steps=2048,
        report_every_steps=512,
        overrides={"learner_device": "cpu"},
    )
    assert tune.run_search(plan, tmp_path, 1) == 0
    trial = tune._open_studies(plan, tmp_path)[0].study.best_trial
    run_id = trial.user_attrs["run_id"]
    assert trial.user_attrs["steps"] == 2048
    assert set(trial.intermediate_values) == {512, 1024, 1536, 2048}
    assert trial.value is not None and 0 <= trial.value <= 1
    run = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}").get_run(run_id)
    assert run.data.tags["study"] == "tune_smoke"
    assert run.data.tags["trial"] == "0"
    assert load_config(tmp_path / "configs/tuned/smoke.toml").model.width == "match"
