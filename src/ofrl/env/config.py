"""Validated configuration for local OpenFront games."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

from ofrl.env.bridge import RewardWeights

type ObservationMode = Literal["fair", "human"]
type NeighborOrder = Literal["sorted", "arbitrary", "shuffled"]
type Difficulty = Literal["Easy", "Medium", "Hard", "Impossible"]

MapName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# A checkpoint file, a snapshot directory, a run name, or "self".
CheckpointRef = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class RewardConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    win: FiniteFloat = 1
    death: FiniteFloat = -1
    kill: FiniteFloat = 1
    territory: FiniteFloat = 100

    def bridge_weights(self) -> RewardWeights:
        return {
            "win": self.win,
            "death": self.death,
            "kill": self.kill,
            "territory": self.territory,
        }


class SelfPlayConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    opponents: int = Field(ge=1)
    pool: CheckpointRef | tuple[CheckpointRef, ...]
    latest_share: float = Field(default=0.5, ge=0, le=1)
    refresh_games: int = Field(default=4, ge=1)


class EnvConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    maps: list[MapName] = Field(default_factory=lambda: ["plains"], min_length=1)
    num_nations: int = Field(default=0, ge=0)
    num_tribes: int = Field(default=8, ge=0)
    difficulty: Difficulty = "Medium"
    ticks_per_step: int = Field(default=10, gt=0)
    max_ticks: int | None = Field(default=None, gt=0)
    reward_weights: RewardConfig = Field(default_factory=RewardConfig)
    max_neighbors: int = Field(default=16, gt=0)
    observation: ObservationMode = "fair"
    neighbor_order: NeighborOrder = "sorted"
    seed: int = Field(default=0, ge=0)
    record_dir: Path | None = None
    self_play: SelfPlayConfig | None = None
