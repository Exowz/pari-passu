"""Training configuration and typed TOML overrides."""

import tomllib
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ofrl.agents.model_config import ModelConfig
from ofrl.agents.ppo import PPOConfig
from ofrl.env.config import EnvConfig


class TrainConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    env: EnvConfig | Literal["cartpole"] = Field(default_factory=EnvConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    num_envs: int = Field(default=16, gt=0)
    total_steps: int = Field(default=10_000_000, gt=0)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    device: Literal["auto", "cpu", "mps"] = "auto"
    run_name: str = Field(default="baseline_mlp_sorted", min_length=1)
    normalize_observations: bool = True
    scale_rewards: bool = True
    checkpoint_every: int = Field(default=25, gt=0)

    @model_validator(mode="before")
    @classmethod
    def migrate_hidden_size(cls, values: Any) -> Any:
        # Legacy TOML files and checkpoints stored the width at the top level.
        if isinstance(values, dict) and "hidden_size" in values:
            values = dict(values)
            width = values.pop("hidden_size")
            model = values.setdefault("model", {})
            if isinstance(model, dict):
                values["model"] = {"width": width, **model}
        return values

    @model_validator(mode="after")
    def validate_training(self) -> Self:
        if self.batch_size % self.ppo.minibatches:
            raise ValueError("num_envs * ppo.rollout_steps must divide evenly into ppo.minibatches")
        if self.env == "cartpole" and (self.model.encoder != "mlp" or self.model.width == "match"):
            raise ValueError("CartPole requires an MLP with a numeric width")
        return self

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.ppo.rollout_steps


def load_config(path: Path, overrides: list[str] | None = None) -> TrainConfig:
    with path.open("rb") as file:
        values: dict[str, Any] = tomllib.load(file)
    return apply_overrides(values, overrides)


def apply_overrides(values: dict[str, Any], overrides: list[str] | None) -> TrainConfig:
    values = deepcopy(values)
    for override in overrides or ():
        key, separator, raw = override.partition("=")
        if not separator or not all(key.split(".")):
            raise ValueError(f"Expected key=value, got {override!r}")
        if raw == "null":
            value = None
        else:
            try:
                value = tomllib.loads(f"value = {raw}")["value"]
            except tomllib.TOMLDecodeError:
                value = raw
        prefix, *suffix = key.split(".")
        destination = values
        for name in suffix:
            nested = destination.setdefault(prefix, {})
            if not isinstance(nested, dict):
                raise ValueError(f"Unknown configuration path {key!r}")
            destination = nested
            prefix = name
        destination[prefix] = value
    return TrainConfig.model_validate(values)
