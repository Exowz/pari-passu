"""Training configuration and typed TOML overrides."""

import tomllib
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ofrl.agents.model_config import ModelConfig
from ofrl.agents.ppo import PPOConfig
from ofrl.env.config import Difficulty, EnvConfig, SelfPlayConfig


class CurriculumStage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    difficulty: Difficulty
    num_nations: int | None = Field(default=None, ge=0)
    num_tribes: int | None = Field(default=None, ge=0)
    self_play: SelfPlayConfig | None = None
    until_steps: int | None = Field(default=None, gt=0)
    promote_at: float | None = Field(default=None, ge=0, le=1)
    window: int = Field(default=500, gt=0)


class TrainConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    env: EnvConfig | Literal["cartpole"] = Field(default_factory=EnvConfig)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    num_envs: int = Field(default=16, gt=0)
    total_steps: int = Field(default=10_000_000, gt=0)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    actor_device: Literal["cpu", "mps"] = "cpu"
    learner_device: Literal["auto", "cpu", "mps"] = "auto"
    run_name: str = Field(default="baseline_mlp_sorted", min_length=1)
    init_from: str | None = None
    bc_patience: int | None = Field(default=None, gt=0)
    engine_max_ticks: int | None = Field(default=None, gt=0)
    normalize_observations: bool = True
    scale_rewards: bool = True
    checkpoint_every: int = Field(default=25, gt=0)
    snapshot_every_steps: int | None = Field(default=None, gt=0)
    curriculum: list[CurriculumStage] | None = Field(default=None, min_length=1)

    @model_validator(mode="before")
    @classmethod
    def migrate_device(cls, values: Any) -> Any:
        if isinstance(values, dict) and "device" in values:
            values = dict(values)
            device = values.pop("device")
            values.setdefault("actor_device", "cpu" if device == "auto" else device)
            values.setdefault("learner_device", device)
        return values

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
    def match_default_human_width(self) -> Self:
        if (
            isinstance(self.env, EnvConfig)
            and self.env.observation == "human"
            and "width" not in self.model.model_fields_set
        ):
            object.__setattr__(self, "model", self.model.model_copy(update={"width": "match"}))
        return self

    @model_validator(mode="after")
    def validate_training(self) -> Self:
        if self.batch_size % self.ppo.minibatches:
            raise ValueError("num_envs * ppo.rollout_steps must divide evenly into ppo.minibatches")
        if self.env == "cartpole" and (self.model.encoder != "mlp" or self.model.width == "match"):
            raise ValueError("CartPole requires an MLP with a numeric width")
        if self.curriculum is not None:
            if self.env == "cartpole":
                raise ValueError("A curriculum requires OpenFront")
            last_limit = 0
            last_difficulty = 0
            difficulties = ("Easy", "Medium", "Hard", "Impossible")
            for index, stage in enumerate(self.curriculum):
                difficulty = difficulties.index(stage.difficulty)
                if difficulty < last_difficulty:
                    raise ValueError("Curriculum stages must keep or increase difficulty")
                last_difficulty = difficulty
                rules = int(stage.until_steps is not None) + int(stage.promote_at is not None)
                expected = int(index < len(self.curriculum) - 1)
                if rules != expected:
                    raise ValueError(
                        "Each non-final stage needs one ending rule, and the final stage has none"
                    )
                if stage.until_steps is not None:
                    if not last_limit < stage.until_steps < self.total_steps:
                        raise ValueError(
                            "Curriculum until_steps must increase and stay below total_steps"
                        )
                    last_limit = stage.until_steps
        return self

    def stage_env(self, index: int) -> EnvConfig:
        assert isinstance(self.env, EnvConfig)
        if self.curriculum is None:
            return self.env
        stage = self.curriculum[index]
        # Omitted opponent counts use the base environment settings.
        overrides = stage.model_dump(
            include={"difficulty", "num_nations", "num_tribes"}, exclude_none=True
        )
        if stage.self_play is not None:
            overrides["self_play"] = stage.self_play
        return self.env.model_copy(update=overrides)

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.ppo.rollout_steps


def load_config(path: Path, overrides: list[str] | dict[str, Any] | None = None) -> TrainConfig:
    with path.open("rb") as file:
        values: dict[str, Any] = tomllib.load(file)
    return apply_overrides(values, overrides)


def _override_items(
    overrides: list[str] | dict[str, Any], prefix: str = ""
) -> Iterator[tuple[str, Any]]:
    if isinstance(overrides, dict):
        for key, value in overrides.items():
            if isinstance(value, dict):
                yield from _override_items(value, f"{prefix}{key}.")
            else:
                yield f"{prefix}{key}", value
        return
    for override in overrides:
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
        yield key, value


def apply_overrides(
    values: dict[str, Any], overrides: list[str] | dict[str, Any] | None
) -> TrainConfig:
    values = deepcopy(values)
    for key, value in _override_items(overrides or []):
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
