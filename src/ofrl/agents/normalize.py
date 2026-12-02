"""Merge batch moments and keep padding out of observation statistics."""

from typing import cast

import torch
from torch import Tensor, nn

from ofrl.agents.actor_critic import TensorObs


class RunningMoments(nn.Module):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("variance", torch.ones(shape, dtype=torch.float64))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        self.mean: Tensor
        self.variance: Tensor
        self.count: Tensor

    @torch.no_grad()
    def update(self, samples: Tensor) -> None:
        size = samples.shape[0]
        if not size:
            return
        variance, mean = torch.var_mean(samples.detach().cpu().double(), dim=0, correction=0)
        count = self.count + size
        weight = size / count
        delta = mean - self.mean
        self.mean.add_(delta * weight)
        self.variance.copy_(
            (1 - weight) * self.variance
            + weight * variance
            + weight * (1 - weight) * delta.square()
        )
        self.count.copy_(count)

    def normalize(self, values: Tensor) -> Tensor:
        mean = self.mean.to(values)
        variance = self.variance.to(values)
        return ((values - mean) * (variance + 1e-8).rsqrt()).clamp(-10, 10)


class ObservationNormalizer(nn.Module):
    def __init__(self, observation: TensorObs) -> None:
        super().__init__()
        self.moments = nn.ModuleDict(
            {
                key: RunningMoments((observation[key].shape[-1],))
                for key in ("self", "neighbors", "observation")
                if key in observation
            }
        )

    def update(self, obs: TensorObs) -> None:
        for key, moments in self.moments.items():
            samples = obs[key]
            if key == "neighbors":
                samples = samples[obs["neighbor_mask"].bool()]
            cast(RunningMoments, moments).update(samples.reshape(-1, samples.shape[-1]))

    def forward(self, obs: TensorObs) -> TensorObs:
        normalized = obs.copy()
        for key, moments in self.moments.items():
            normalized[key] = cast(RunningMoments, moments).normalize(obs[key])
        if "neighbors" in normalized:
            normalized["neighbors"] = normalized["neighbors"].masked_fill(
                ~obs["neighbor_mask"].bool().unsqueeze(-1), 0
            )
        return normalized


class RewardScaler(nn.Module):
    def __init__(self, gamma: float) -> None:
        super().__init__()
        self.gamma = gamma
        self.moments = RunningMoments(())
        self.discounted: Tensor | None = None

    @property
    def denominator(self) -> Tensor:
        return (self.moments.variance.float() + 1e-8).sqrt()

    def scale(self, rewards: Tensor, done: Tensor) -> Tensor:
        discounted = self.discounted
        if discounted is None:
            discounted = torch.zeros_like(rewards[0])
        returns = []
        for reward, finished in zip(rewards, done, strict=True):
            discounted = discounted * self.gamma + reward
            returns.append(discounted)
            discounted = discounted.masked_fill(finished, 0)
        self.discounted = discounted
        self.moments.update(torch.cat(returns))
        return rewards / self.denominator
