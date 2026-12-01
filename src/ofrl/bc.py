"""Fit an OpenFront policy and critic on recorded demonstrations."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import polars as pl
import torch
from torch import Tensor

from ofrl.agents.actor_critic import TensorObs
from ofrl.agents.normalize import ObservationNormalizer, RewardScaler
from ofrl.agents.policy import OpenFrontPolicy
from ofrl.demos import observation_schema
from ofrl.env.config import EnvConfig
from ofrl.env.features import LAND_ACTION, NUM_ACTIONS, SEA_ACTIONS, TROOP_FRACTIONS
from ofrl.train import _policy_signature, _start_run, make_policy
from ofrl.train_config import TrainConfig, load_config

_HEADS = ("type", "target", "troops")


@dataclass(frozen=True)
class Samples:
    obs: TensorObs
    labels: Tensor
    labelled: Tensor
    returns: Tensor
    reward_scale: float
    train_indices: Tensor
    validation_indices: Tensor


def load_samples(path: Path, config: TrainConfig) -> Samples:
    if config.env == "cartpole":
        raise ValueError("Cloning requires OpenFront")
    metadata = pl.read_parquet_metadata(path)
    if "ofrl.env" in metadata:
        recorded = EnvConfig.model_validate_json(metadata["ofrl.env"])
        for attr in ("observation", "neighbor_order", "max_neighbors"):
            if getattr(recorded, attr) != getattr(config.env, attr):
                raise ValueError(f"Demonstration {attr} does not match the policy config")
    shapes = observation_schema(config.env)
    frame = pl.read_parquet(path).sort(["seed", "step"])
    obs = {
        key: torch.from_numpy(frame[key].cast(dtype).to_numpy(writable=True))
        for key, dtype in shapes.items()
    }
    labelled = torch.from_numpy(frame["kind"].is_not_null().to_numpy(writable=True))
    labels = torch.from_numpy(
        frame.select("kind", "target", "bucket").fill_null(0).to_numpy(writable=True)
    ).long()
    kind, target, bucket = labels.unbind(-1)
    if (
        ((kind < 0) | (kind >= NUM_ACTIONS))
        | ((target < 0) | (target >= config.env.max_neighbors))
        | ((bucket < 0) | (bucket >= len(TROOP_FRACTIONS)))
    ).any():
        raise ValueError("Demonstration labels are outside the action space")
    land = kind == LAND_ACTION
    targeted = land | torch.isin(kind, torch.tensor(SEA_ACTIONS))
    target_mask = (
        torch.where(land[:, None], obs["land_target_mask"], obs["sea_target_mask"]).bool()
        & obs["neighbor_mask"].bool()
    )
    legal_kind = obs["action_mask"].gather(1, kind[:, None]).squeeze(1).bool()
    legal_target = target_mask.gather(1, target[:, None]).squeeze(1)
    if (labelled & (~legal_kind | (targeted & ~legal_target))).any():
        raise ValueError("Demonstration labels must be legal under the recorded masks")
    seeds = frame["seed"].to_numpy()
    games = np.unique(seeds)
    if len(games) < 2:
        raise ValueError("Cloning needs at least two recorded games for a game-level split")
    rng = np.random.default_rng(config.seed)
    held_out = rng.permutation(games)[: max(1, round(0.1 * len(games)))]
    validation = np.isin(seeds, held_out)

    rewards = frame["reward"].to_numpy()
    done = np.ones(len(seeds), dtype=np.bool_)
    done[:-1] = seeds[:-1] != seeds[1:]
    reward_scale = 1.0
    if config.scale_rewards:
        scaler = RewardScaler(config.ppo.gamma)
        train_rewards = torch.tensor(rewards[~validation], dtype=torch.float32)
        train_done = torch.from_numpy(done[~validation])
        # Feed the training games through one time-major rollout lane.
        scaler.scale(train_rewards[:, None], train_done[:, None])
        reward_scale = scaler.denominator.item()
        rewards = rewards / reward_scale

    steps = frame["step"].to_numpy()
    returns = np.empty(len(rewards), dtype=np.float32)
    future = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        if done[i]:
            future = 0.0
        elif steps[i] + 1 != steps[i + 1]:
            raise ValueError("Demonstration rewards must cover every step of each game")
        future = float(rewards[i]) + config.ppo.gamma * future
        returns[i] = future

    return Samples(
        obs,
        labels,
        labelled,
        torch.from_numpy(returns),
        reward_scale,
        torch.from_numpy(np.flatnonzero(~validation)),
        torch.from_numpy(np.flatnonzero(validation)),
    )


def _subset(obs: TensorObs, indices: Tensor) -> TensorObs:
    return {key: value[indices] for key, value in obs.items()}


def _epoch(
    policy: OpenFrontPolicy,
    samples: Samples,
    indices: Tensor,
    batch_size: int,
    value_coef: float,
    normalizer: ObservationNormalizer | None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    policy.train(training)
    if training:
        indices = indices[torch.randperm(len(indices))]
    total = torch.zeros((3, 3), dtype=torch.float64)
    value_error = 0.0
    expert_non_noop = matching_non_noop = 0
    non_noop_probability = 0.0
    with torch.set_grad_enabled(training):
        for batch in indices.split(batch_size):
            obs = _subset(samples.obs, batch)
            if normalizer is not None:
                obs = normalizer(obs)
            action = samples.labels[batch]
            labelled = samples.labelled[batch]
            heads, applies, values = policy.demonstration_heads(obs, action)
            labels = action.unbind(-1)
            use = [head_applies & labelled for head_applies in applies]
            counts = torch.stack([mask.sum() for mask in use])
            losses = torch.stack(
                [
                    -head.log_prob(label).masked_fill(~mask, 0).sum()
                    for head, label, mask in zip(heads, labels, use, strict=True)
                ]
            )
            predicted = [head.log_probs.argmax(-1) for head in heads]
            correct = torch.stack(
                [
                    ((prediction == label) & mask).sum()
                    for prediction, label, mask in zip(predicted, labels, use, strict=True)
                ]
            )
            error = (values - samples.returns[batch]).square().sum()
            if optimizer is not None:
                loss = (losses / counts.clamp_min(1)).sum() + value_coef * error / len(batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += torch.stack((losses.detach(), correct, counts))
            value_error += error.detach().item()
            if not training:
                non_noop = labelled & (labels[0] != 0)
                expert_non_noop += int(non_noop.sum())
                matching_non_noop += int((non_noop & (predicted[0] == labels[0])).sum())
                non_noop_probability += heads[0].probs[:, 1:].sum(dim=-1)[labelled].sum().item()
    losses, correct, counts = total
    means = losses / counts.clamp_min(1)
    value_loss = value_error / len(indices)
    metrics = {"loss": means.sum().item() + value_coef * value_loss, "value_loss": value_loss}
    for i, head in enumerate(_HEADS):
        metrics[f"{head}_labels"] = counts[i].item()
        if counts[i]:
            metrics[f"{head}_accuracy"] = (correct[i] / counts[i]).item()
    if not training:
        # A rate with no eligible labels is reported as zero.
        labelled_count = max(counts[0].item(), 1)
        metrics.update(
            expert_non_noop_rate=expert_non_noop / labelled_count,
            clone_non_noop_probability=non_noop_probability / labelled_count,
            non_noop_recall=matching_non_noop / max(expert_non_noop, 1),
        )
    return metrics


def clone(
    config: TrainConfig,
    demos: Path,
    out: Path,
    *,
    root: Path,
    epochs: int = 50,
    batch_size: int = 256,
    patience: int | None = None,
) -> dict[str, float]:
    patience = patience if patience is not None else config.bc_patience or 5
    if min(epochs, batch_size, patience) < 1:
        raise ValueError("Epochs, batch size and patience must be positive")
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    policy = make_policy(config)
    if not isinstance(policy, OpenFrontPolicy):
        raise ValueError("Cloning requires OpenFront")
    samples = load_samples(demos, config)
    normalizer = ObservationNormalizer(samples.obs) if config.normalize_observations else None
    if normalizer is not None:
        for batch in samples.train_indices.split(batch_size):
            normalizer.update(_subset(samples.obs, batch))

    optimizer = torch.optim.Adam(policy.parameters(), lr=config.ppo.learning_rate)
    value_coef = config.ppo.value_coef or 0.5
    best_loss = float("inf")
    epoch = best_epoch = 0
    best_metrics: dict[str, float] = {}
    out.mkdir(parents=True, exist_ok=True)
    signature = _policy_signature(config, policy)
    with _start_run(root.resolve(), None, out.name) as run:
        mlflow.set_tag("bc", "true")
        mlflow.log_params(
            {
                **signature,
                "demo_file": str(demos),
                "batch_size": batch_size,
                "patience": patience,
                "gamma": config.ppo.gamma,
                "value_coef": value_coef,
            }
        )
        for epoch in range(1, epochs + 1):
            _epoch(
                policy,
                samples,
                samples.train_indices,
                batch_size,
                value_coef,
                normalizer,
                optimizer,
            )
            validation = _epoch(
                policy, samples, samples.validation_indices, batch_size, value_coef, normalizer
            )
            mlflow.log_metrics(
                {f"validation_{key}": value for key, value in validation.items()}, step=epoch
            )
            if validation["loss"] < best_loss:
                best_loss = validation["loss"]
                best_epoch = epoch
                best_metrics = {f"validation_{key}": value for key, value in validation.items()}
                staged = out / "checkpoint.tmp"
                torch.save(
                    {
                        "config": config.model_dump(mode="json"),
                        "policy": policy.state_dict(),
                        "observation_normalizer": normalizer.state_dict() if normalizer else None,
                        "steps": 0,
                        "run_id": run.info.run_id,
                    },
                    staged,
                )
                staged.replace(out / "checkpoint.pt")
            if epoch - best_epoch >= patience:
                break

        if not best_epoch:
            raise ValueError("No finite validation loss")
        checkpoint = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
        policy.load_state_dict(checkpoint["policy"])
        train = _epoch(policy, samples, samples.train_indices, batch_size, value_coef, normalizer)
        metrics = {
            **best_metrics,
            **{f"train_{key}": value for key, value in train.items()},
            "epochs": float(epoch),
            "best_epoch": float(best_epoch),
            "seconds": perf_counter() - start,
            "reward_scale": samples.reward_scale,
            "train_steps": float(len(samples.train_indices)),
            "validation_steps": float(len(samples.validation_indices)),
        }
        mlflow.log_metrics(metrics, step=epoch + 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--demos", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int)
    args = parser.parse_args()
    metrics = clone(
        load_config(args.config),
        args.demos,
        args.out,
        root=Path.cwd(),
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
