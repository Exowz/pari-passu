"""Vector rollout collection, generalized advantage estimation and PPO updates."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from gymnasium.vector import AutoresetMode, VectorEnv
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor
from torch.optim import Optimizer

from ofrl.agents.actor_critic import Policy, TensorObs
from ofrl.agents.normalize import ObservationNormalizer, RewardScaler

type ArrayObs = NDArray[np.generic] | dict[str, NDArray[np.generic]]
type StepObserver = Callable[
    [NDArray[np.floating], NDArray[np.bool_], NDArray[np.bool_], dict[str, Any]], None
]


class PPOConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    rollout_steps: int = Field(default=256, gt=0)
    epochs: int = Field(default=4, gt=0)
    minibatches: int = Field(default=8, gt=0)
    learning_rate: float = Field(default=2.5e-4, gt=0)
    linear_decay: bool = True
    gamma: float = Field(default=0.995, ge=0, le=1)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    clip: float = Field(default=0.2, gt=0, lt=1)
    value_coef: float = Field(default=0.5, ge=0)
    clip_value: bool = True
    entropy_coef: float = Field(default=0.01, ge=0)
    max_grad_norm: float = Field(default=0.5, gt=0)
    normalize_advantages: bool = True
    target_kl: float | None = Field(default=None, gt=0)


def tensor_observation(obs: ArrayObs) -> TensorObs:
    arrays = obs if isinstance(obs, dict) else {"observation": obs}
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


def generalized_advantage(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Inputs are time-major. For truncations next_values holds the final state's value."""
    deltas = rewards + gamma * next_values.masked_fill(terminated, 0) - values
    continued = ~(terminated | truncated)
    advantages = torch.empty_like(deltas)
    tail = torch.zeros_like(deltas[0])
    for step in reversed(range(len(deltas))):
        tail = deltas[step] + gamma * gae_lambda * tail.masked_fill(~continued[step], 0)
        advantages[step] = tail
    return advantages, advantages + values


@dataclass
class Rollout:
    observations: TensorObs
    actions: Tensor
    log_probs: Tensor
    values: Tensor
    advantages: Tensor
    returns: Tensor
    env_seconds: float

    def to(self, device: torch.device) -> "Rollout":
        return Rollout(
            {key: value.to(device) for key, value in self.observations.items()},
            self.actions.to(device),
            self.log_probs.to(device),
            self.values.to(device),
            self.advantages.to(device),
            self.returns.to(device),
            self.env_seconds,
        )


class Collector:
    """Build a PPO buffer from a vector environment using SAME_STEP autoreset."""

    def __init__(
        self,
        env: VectorEnv,
        policy: Policy,
        device: torch.device,
        observation: TensorObs,
        normalizer: ObservationNormalizer | None,
        reward_scaler: RewardScaler | None,
        observe_step: StepObserver,
    ) -> None:
        if env.metadata.get("autoreset_mode") != AutoresetMode.SAME_STEP:
            raise ValueError("PPO rollout collection requires SAME_STEP autoreset")
        self.env = env
        self.policy = policy
        self.device = device
        self.observation = observation
        self.normalizer = normalizer
        self.reward_scaler = reward_scaler
        self.observe_step = observe_step

    def _normalized(self, obs: TensorObs) -> TensorObs:
        normalized = self.normalizer(obs) if self.normalizer else obs
        return {key: value.to(self.device) for key, value in normalized.items()}

    @torch.no_grad()
    def collect(self, config: PPOConfig) -> Rollout:
        started = perf_counter()
        raw_obs: dict[str, list[Tensor]] = {key: [] for key in self.observation}
        inputs: dict[str, list[Tensor]] = {key: [] for key in self.observation}
        actions: list[Tensor] = []
        log_probs: list[Tensor] = []
        values: list[Tensor] = []
        rewards: list[Tensor] = []
        terminations: list[Tensor] = []
        truncations: list[Tensor] = []
        final_indices: list[tuple[int, int]] = []
        final_obs: dict[str, list[Tensor]] = {key: [] for key in self.observation}

        for step in range(config.rollout_steps):
            normalized = self._normalized(self.observation)
            for key, tensor in normalized.items():
                inputs[key].append(tensor)
                if self.normalizer:
                    raw_obs[key].append(self.observation[key])
            action, log_prob, value = self.policy.act(normalized)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(value)
            obs, reward, terminated, truncated, info = self.env.step(action.cpu().numpy())
            rewards.append(torch.as_tensor(reward, dtype=torch.float32))
            terminations.append(torch.from_numpy(terminated))
            truncations.append(torch.from_numpy(truncated))
            for index in np.flatnonzero(truncated & ~terminated):
                final_indices.append((step, int(index)))
                for key, tensor in tensor_observation(info["final_obs"][index]).items():
                    final_obs[key].append(tensor)
            self.observe_step(reward, terminated, truncated, info)
            self.observation = tensor_observation(obs)

        env_seconds = perf_counter() - started
        bootstrap = self.policy.value(self._normalized(self.observation))
        next_values = torch.stack([*values[1:], bootstrap]).cpu()
        if final_indices:
            final_batch = {key: torch.stack(tensors) for key, tensors in final_obs.items()}
            final_values = self.policy.value(self._normalized(final_batch)).cpu()
            steps, envs = zip(*final_indices, strict=True)
            next_values[list(steps), list(envs)] = final_values
        if self.normalizer:
            self.normalizer.update({key: torch.cat(tensors) for key, tensors in raw_obs.items()})

        reward_batch = torch.stack(rewards)
        terminated_batch = torch.stack(terminations)
        truncated_batch = torch.stack(truncations)
        if self.reward_scaler:
            reward_batch = self.reward_scaler.scale(
                reward_batch, terminated_batch | truncated_batch
            )
        value_batch = torch.stack(values).cpu()
        advantages, returns = generalized_advantage(
            reward_batch,
            value_batch,
            next_values,
            terminated_batch,
            truncated_batch,
            config.gamma,
            config.gae_lambda,
        )
        return Rollout(
            {key: torch.cat(tensors) for key, tensors in inputs.items()},
            torch.cat(actions),
            torch.cat(log_probs),
            value_batch.flatten(),
            advantages.flatten(),
            returns.flatten(),
            env_seconds,
        ).to(self.device)


def ppo_update(
    policy: Policy, optimizer: Optimizer, rollout: Rollout, config: PPOConfig
) -> dict[str, float]:
    size = len(rollout.actions)
    device = rollout.actions.device
    minibatch_size = size // config.minibatches
    scores: list[Tensor] = []
    entropies: dict[str, Tensor] = {}
    for _ in range(config.epochs):
        for index in torch.randperm(size, device=device).split(minibatch_size):
            obs = {key: value[index] for key, value in rollout.observations.items()}
            current = policy.evaluate(obs, rollout.actions[index])
            log_ratio = current.log_prob - rollout.log_probs[index]
            ratio = log_ratio.exp()
            advantage = rollout.advantages[index]
            if config.normalize_advantages:
                advantage = (advantage - advantage.mean()) / (advantage.std(correction=0) + 1e-8)
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
            policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()

            returns = rollout.returns[index]
            squared_error = (current.value - returns).square()
            if config.clip_value:
                old_values = rollout.values[index]
                clipped_values = old_values + (current.value - old_values).clamp(
                    -config.clip, config.clip
                )
                squared_error = torch.maximum(squared_error, (clipped_values - returns).square())
            value_loss = 0.5 * squared_error.mean()
            entropies = {head: entropy.mean() for head, entropy in current.entropies.items()}
            entropy = torch.stack(list(entropies.values())).sum()
            with torch.no_grad():
                kl = (ratio - 1 - log_ratio).mean()
                clip_fraction = ((ratio - 1).abs() > config.clip).float().mean()
                scores.append(
                    torch.stack((policy_loss, value_loss, kl, clip_fraction, *entropies.values()))
                )
            if config.target_kl is not None and kl.item() > config.target_kl:
                break
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
        else:
            continue
        break

    names = ("policy_loss", "value_loss", "approx_kl", "clip_fraction")
    metrics = dict(
        zip(
            (*names, *(f"entropy_{head}" for head in entropies)),
            torch.stack(scores).mean(0).tolist(),
            strict=True,
        )
    )
    variance = rollout.returns.var(correction=0).item()
    residual = (rollout.returns - rollout.values).var(correction=0).item()
    metrics["explained_variance"] = 1 - residual / variance if variance > 0 else 0.0
    return metrics
