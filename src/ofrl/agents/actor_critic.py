"""Shared policy interface for batched actor-critic training."""

from abc import ABC, abstractmethod
from typing import NamedTuple

from torch import Tensor, nn

type TensorObs = dict[str, Tensor]


class Evaluation(NamedTuple):
    log_prob: Tensor
    value: Tensor
    entropies: dict[str, Tensor]


class Policy(nn.Module, ABC):
    @abstractmethod
    def act(self, obs: TensorObs) -> tuple[Tensor, Tensor, Tensor]:
        """Sample actions and return them with joint log-probabilities and state values."""

    @abstractmethod
    def evaluate(self, obs: TensorObs, action: Tensor) -> Evaluation:
        """Evaluate stored actions with the current parameters."""

    @abstractmethod
    def value(self, obs: TensorObs) -> Tensor:
        """Return one scalar state value per batch row."""
