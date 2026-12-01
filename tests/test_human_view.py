"""Check fair compatibility and human-view training through the real engine."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from ofrl.agents.model_config import EncoderKind
from ofrl.env.config import EnvConfig, ObservationMode
from ofrl.env.openfront import OpenFrontEnv
from ofrl.evaluate import Condition, EvaluationPlan, evaluate
from ofrl.evaluate import load_plan as load_evaluation_plan
from ofrl.queue import load_plan as load_queue_plan
from ofrl.train import train
from ofrl.train_config import TrainConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs/smoke.toml"


def test_fair_view_bytes_match_previous_seeded_game() -> None:
    config = EnvConfig(num_nations=1, num_tribes=3, max_ticks=100)
    digest = sha256()
    action = np.zeros(3, dtype=np.int64)
    with closing(OpenFrontEnv(config)) as env:
        obs, _ = env.reset(seed=42)
        for _ in range(8):
            for _, value in sorted(obs.items()):
                digest.update(value.tobytes())
            obs, *_ = env.step(action)
    # Captured from the pre-human-view environment at the same seed and actions.
    assert digest.hexdigest() == "86b9980f0457bafb2f700b62f6d1b3439b6ef8be755132a5fca20f06272dae71"


@pytest.mark.slow
@pytest.mark.parametrize("encoder", ("mlp", "deepsets", "glpe", "attention"))
def test_human_view_trains_resumes_and_evaluates(encoder: EncoderKind, tmp_path: Path) -> None:
    config = load_config(
        SMOKE, ["learner_device=cpu", "env.observation=human", f"model.encoder={encoder}"]
    )
    run = train(config, tmp_path)
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    normalizer = checkpoint["observation_normalizer"]
    assert normalizer["moments.self.mean"].shape == (40,)
    assert normalizer["moments.neighbors.mean"].shape == (23,)
    resumed_config = TrainConfig.model_validate(
        {**checkpoint["config"], "total_steps": config.total_steps + config.batch_size}
    )
    resumed = train(resumed_config, tmp_path, checkpoint)
    saved = torch.load(resumed / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert saved["steps"] == resumed_config.total_steps
    assert saved["observation_normalizer"]["moments.self.count"] > normalizer["moments.self.count"]
    _evaluate_one(resumed / "checkpoint.pt", tmp_path, encoder, "human")


@pytest.mark.slow
def test_checkpoint_without_observation_mode_still_evaluates(tmp_path: Path) -> None:
    run = train(load_config(SMOKE, ["learner_device=cpu"]), tmp_path)
    path = run / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    del checkpoint["config"]["env"]["observation"]
    torch.save(checkpoint, path)
    _evaluate_one(path, tmp_path, "mlp", "fair")


def _evaluate_one(
    checkpoint: Path, root: Path, encoder: EncoderKind, observation: ObservationMode
) -> None:
    plan = EvaluationPlan(
        checkpoints=[str(checkpoint.relative_to(root))],
        conditions=[Condition(name="train")],
        base_seed=3,
        games=1,
        num_envs=1,
        csv=Path("results/smoke.csv"),
    )
    evaluate(plan, root, "smoke")
    frame = pl.read_csv(root / plan.csv)
    assert frame["encoder"].to_list() == [encoder]
    assert frame["observation"].to_list() == [observation]
    assert frame["outcome"].to_list() == ["timeout"]


@pytest.mark.parametrize("path", sorted((ROOT / "plans").glob("*.toml")), ids=lambda p: p.stem)
def test_repository_plan_loads(path: Path) -> None:
    if path.name.startswith("eval_"):
        assert load_evaluation_plan(path).conditions
    elif path.stem == "tune":
        from ofrl.tune import load_plan

        assert load_plan(path).networks
    else:
        assert load_queue_plan(path, ROOT)
