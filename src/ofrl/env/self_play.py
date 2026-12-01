"""Frozen checkpoint opponents owned by one environment worker."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ofrl.agents.normalize import ObservationNormalizer
from ofrl.agents.policy import OpenFrontPolicy
from ofrl.env.bridge import Action, GameResponse, Observation
from ofrl.env.config import EnvConfig, SelfPlayConfig
from ofrl.env.features import FeatureState, build_observation, decode_action, order_neighbors


@dataclass
class FrozenPolicy:
    policy: OpenFrontPolicy
    config: EnvConfig
    steps: int
    normalizer: ObservationNormalizer | None

    @classmethod
    def load(cls, path: Path) -> "FrozenPolicy":
        from ofrl.train_config import TrainConfig

        state = torch.load(path, map_location="cpu", weights_only=True)
        config = TrainConfig.model_validate(state["config"])
        if not isinstance(config.env, EnvConfig):
            raise ValueError(f"Self-play requires an OpenFront checkpoint: {path}")
        env = config.stage_env(state.get("stage", 0))
        policy = OpenFrontPolicy.from_config(config.model, env.max_neighbors, env.observation)
        policy.load_state_dict(state["policy"])
        policy.eval()
        normalizer = None
        if (moments := state.get("observation_normalizer")) is not None:
            normalizer = ObservationNormalizer(
                {key: moments[f"moments.{key}.mean"] for key in ("self", "neighbors")}
            )
            normalizer.load_state_dict(moments)
            normalizer.eval()
        return cls(policy, env, int(state["steps"]), normalizer)


@dataclass
class Opponent:
    path: Path
    frozen: FrozenPolicy
    order_rng: np.random.Generator
    ranks: dict[str, float]


class OpponentPool:
    def __init__(self, config: SelfPlayConfig, initial: Path | None, *, paired: bool) -> None:
        self.config = config
        self.initial = initial
        self.paired = paired
        self.cache: dict[Path, FrozenPolicy] = {}
        self.paths: list[Path] = []
        self.lineup: list[Opponent] = []
        self.generator = torch.Generator()
        self.games = 0

    def _refresh(self) -> None:
        pool = self.config.pool
        if isinstance(pool, str):
            if pool == "self":
                raise ValueError("Self-play pool 'self' requires a training run directory")
            directory = Path(pool)
            if directory.exists() and not directory.is_dir():
                raise ValueError(f"Self-play pool must be a directory: {directory}")
            paths = [path for path in directory.glob("*.pt") if path.is_file()]
        else:
            paths = [Path(path) for path in pool]
        if self.initial is not None:
            paths.append(self.initial)
        paths = [path.resolve() for path in paths]
        if not paths:
            raise ValueError(f"Self-play checkpoint pool is empty: {pool!r}; supply init_from")
        # File age works across checkpoints whose step counters belong to different runs.
        self.paths = (
            paths
            if self.paired
            else sorted(set(paths), key=lambda path: (path.stat().st_mtime_ns, path))
        )

    def reset(self, game_seed: np.random.SeedSequence, paired_index: int | None) -> None:
        if not self.paths or (
            isinstance(self.config.pool, str) and self.games % self.config.refresh_games == 0
        ):
            self._refresh()
        self.games += 1
        self.generator.manual_seed(int(game_seed.generate_state(1, dtype=np.uint64)[0]))
        draw_seed, *order_seeds = game_seed.spawn(1 + self.config.opponents)
        rng = np.random.default_rng(draw_seed)
        self.lineup.clear()
        for slot, order_seed in enumerate(order_seeds):
            if paired_index is not None:
                path = self.paths[(paired_index + slot) % len(self.paths)]
            elif len(self.paths) == 1 or rng.random() < self.config.latest_share:
                path = self.paths[-1]
            else:
                path = self.paths[rng.integers(len(self.paths) - 1)]
            if path not in self.cache:
                self.cache[path] = FrozenPolicy.load(path)
            self.lineup.append(
                Opponent(path, self.cache[path], np.random.default_rng(order_seed), {})
            )

    def start(self, observations: Sequence[Observation]) -> None:
        for opponent, raw in zip(self.lineup, observations, strict=True):
            if opponent.frozen.config.neighbor_order == "arbitrary":
                opponent.ranks = {
                    player["id"]: opponent.order_rng.random() for player in raw["allPlayers"]
                }

    @torch.no_grad()
    def actions(self, response: GameResponse) -> list[Action]:
        actions: list[Action] = [{"type": "noop"} for _ in self.lineup]
        batches: dict[Path, list[int]] = defaultdict(list)
        for i, opponent in enumerate(self.lineup):
            if response["gameInfo"]["outcome"][i + 1] is None:
                batches[opponent.path].append(i)
        for path, slots in batches.items():
            frozen = self.cache[path]
            config = frozen.config
            observations = []
            targets = []
            for slot in slots:
                opponent = self.lineup[slot]
                raw = response["obs"][slot + 1]
                indices = order_neighbors(
                    raw,
                    config.max_neighbors,
                    config.neighbor_order,
                    opponent.order_rng,
                    opponent.ranks,
                )
                targets.append(tuple(raw["neighbors"][i]["id"] for i in indices))
                observations.append(
                    build_observation(
                        raw,
                        FeatureState(
                            config.max_neighbors, config.max_ticks, indices, config.observation
                        ),
                    )
                )
            inputs = {
                key: torch.from_numpy(np.stack([obs[key] for obs in observations]))
                for key in observations[0]
            }
            if frozen.normalizer is not None:
                inputs = frozen.normalizer(inputs)
            sampled, _, _ = frozen.policy.act(inputs, generators=[self.generator] * len(slots))
            for slot, action, ids in zip(slots, sampled.numpy(), targets, strict=True):
                actions[slot] = decode_action(
                    action,
                    ids,
                    response["obs"][slot + 1],
                    max_neighbors=config.max_neighbors,
                    info={},
                )
        return actions
