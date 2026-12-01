"""Gymnasium interface to one local OpenFront game per worker."""

import os
import signal
from collections import UserDict
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from numpy.typing import NDArray

from ofrl.env.bridge import Bridge, GameResponse, Observation, ResetConfig
from ofrl.env.config import Difficulty, EnvConfig
from ofrl.env.features import (
    NUM_ACTIONS,
    TROOP_FRACTIONS,
    FeatureState,
    ObservationArrays,
    build_observation,
    decode_action,
    feature_sizes,
    order_neighbors,
)

if TYPE_CHECKING:
    from ofrl.env.self_play import OpponentPool

_AGENT_INDEX = 0
EVALUATION_SEED_MIN = 2**52


def _nuke_metrics(raw: Observation) -> tuple[int, int]:
    incoming = raw["incomingNukes"]
    inbound = sum(incoming[kind]["count"] for kind in ("atomBomb", "hydrogenBomb", "mirv"))
    silo_level = max(
        (neighbor["unitLevels"]["missileSilo"] for neighbor in raw["neighbors"]), default=0
    )
    return inbound, silo_level


class OpenFrontEnv(gym.Env[ObservationArrays, NDArray[np.int64]]):
    """One learner playing against built-in bots and optional frozen opponents."""

    def __init__(
        self,
        config: EnvConfig,
        env_index: int = 0,
        *,
        game_seeds: Sequence[int] | None = None,
        engine_seed_offset: int = 0,
        engine_max_ticks: int | None = None,
        collect_nuke_metrics: bool = False,
        self_play_initial: Path | None = None,
        game_indices: Sequence[int] | None = None,
        demonstrator: Difficulty | None = None,
    ) -> None:
        self.config = config
        self._demonstrator: Difficulty | None = demonstrator
        self._collect_nuke_metrics = collect_nuke_metrics
        self.env_index = env_index
        self._game_seeds = game_seeds
        self._game_indices = game_indices
        self._self_play_initial = self_play_initial
        self._opponents: OpponentPool | None = None
        self._response: GameResponse | None = None
        self._engine_seed_offset = engine_seed_offset
        self._engine_max_ticks = config.max_ticks if engine_max_ticks is None else engine_max_ticks
        self.action_space = spaces.MultiDiscrete(
            [NUM_ACTIONS, config.max_neighbors, len(TROOP_FRACTIONS)]
        )
        n = config.max_neighbors
        self_features, neighbor_features = feature_sizes(config.observation)
        # 710 bounds log1p of any finite JavaScript number.
        observation_space = spaces.Dict(
            {
                "self": spaces.Box(0, 710, shape=(self_features,), dtype=np.float32),
                "neighbors": spaces.Box(-8, 710, shape=(n, neighbor_features), dtype=np.float32),
                "neighbor_mask": spaces.MultiBinary(n),
                "action_mask": spaces.MultiBinary(NUM_ACTIONS),
                "land_target_mask": spaces.MultiBinary(n),
                "sea_target_mask": spaces.MultiBinary(n),
            }
        )
        # Gymnasium 1.4 types Dict as a dictionary of spaces rather than samples.
        self.observation_space = cast(spaces.Space[ObservationArrays], observation_space)
        # AsyncVectorEnv constructs a dummy env in the learner to inspect spaces.
        self._bridge: Bridge | None = None
        worker_seed = np.random.SeedSequence([config.seed, env_index])
        self._base_seed = int(worker_seed.generate_state(1, dtype=np.uint64)[0])
        self._game_number = 0
        self._record_number = 0
        self._raw_obs: Observation | None = None
        self._neighbor_ids: tuple[str, ...] = ()
        self._player_ranks: dict[str, float] = {}
        self._order_rng: np.random.Generator | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[ObservationArrays, dict[str, object]]:
        if seed is not None:
            super().reset(seed=seed)
            self._base_seed = seed
            self._game_number = 0
        elif self._game_number == 0:
            super().reset(seed=self._base_seed)
        else:
            super().reset()
        self._raw_obs = None
        self._response = None
        # Use an independent 32-bit engine seed for each game. Explicit Gym
        # reseeding restarts the sequence, while replay filenames stay unique.
        game_seed = np.random.SeedSequence(self._base_seed, spawn_key=(self._game_number,))
        engine_seed = self._engine_seed_offset + int(game_seed.generate_state(1)[0])
        map_rng = self.np_random
        if self._game_seeds is not None:
            # SAME_STEP can reset a spare slot after its last scheduled game.
            # Every scheduled game is independent of the worker and its history.
            engine_seed = self._game_seeds[min(self._game_number, len(self._game_seeds) - 1)]
            game_seed = np.random.SeedSequence(engine_seed)
            map_rng = np.random.default_rng(game_seed)
        config = self.config
        order_seed = game_seed.spawn(1)[0]
        if config.self_play is not None:
            if self._opponents is None:
                import torch

                from ofrl.env.self_play import OpponentPool

                torch.set_num_threads(1)
                self._opponents = OpponentPool(
                    config.self_play, self._self_play_initial, paired=self._game_indices is not None
                )
            paired_index = None
            if self._game_indices is not None:
                paired_index = self._game_indices[
                    min(self._game_number, len(self._game_indices) - 1)
                ]
            self._opponents.reset(game_seed.spawn(1)[0], paired_index)
        request: ResetConfig = {
            "map": config.maps[map_rng.integers(len(config.maps))],
            "numAgents": 1 + (config.self_play.opponents if config.self_play is not None else 0),
            "numNations": config.num_nations,
            "numTribes": config.num_tribes,
            "difficulty": config.difficulty,
            "rewardWeights": config.reward_weights.bridge_weights(),
            "seed": engine_seed,
        }
        if self._demonstrator is not None:
            request["demonstrator"] = {"difficulty": self._demonstrator}
        if self._engine_max_ticks is not None:
            request["maxTicks"] = self._engine_max_ticks
        if config.record_dir is not None:
            path = config.record_dir / f"env-{self.env_index}-game-{self._record_number}.jsonl"
            request["recordPath"] = str(path)
            self._record_number += 1

        if self._bridge is None:
            self._bridge = Bridge()
        response = self._bridge.reset(request)
        if self._opponents is not None:
            self._opponents.start(response["obs"][1:])
        self._game_number += 1
        # Keep map draws independent of how many times neighbours were permuted.
        self._order_rng = np.random.default_rng(order_seed)
        if config.neighbor_order == "arbitrary":
            self._player_ranks = {
                player["id"]: self._order_rng.random()
                for player in response["obs"][_AGENT_INDEX]["allPlayers"]
            }
        obs, info = self._observe(response)
        info.update(map=request["map"], engine_seed=engine_seed)
        return obs, info

    def _observe(self, response: GameResponse) -> tuple[ObservationArrays, dict[str, object]]:
        if self._opponents is not None:
            self._response = response
        raw = response["obs"][_AGENT_INDEX]
        config = self.config
        assert self._order_rng is not None
        indices = order_neighbors(
            raw, config.max_neighbors, config.neighbor_order, self._order_rng, self._player_ranks
        )
        ids = tuple(raw["neighbors"][i]["id"] for i in indices)
        self._neighbor_ids = ids
        self._raw_obs = raw
        info: dict[str, object] = {
            "neighbor_ids": ids,
            "real_neighbor_count": len(raw["neighbors"]),
            "outcome": response["gameInfo"]["outcome"][_AGENT_INDEX],
            "reward_components": UserDict(response["rewardComponents"][_AGENT_INDEX]),
        }
        if self._collect_nuke_metrics:
            info["inbound_nukes"], info["neighbor_silo_level"] = _nuke_metrics(raw)
        observation = build_observation(
            raw, FeatureState(config.max_neighbors, config.max_ticks, indices, config.observation)
        )
        return observation, info

    def step(
        self, action: NDArray[np.int64]
    ) -> tuple[ObservationArrays, float, bool, bool, dict[str, object]]:
        if self._bridge is None or self._raw_obs is None:
            raise ResetNeeded("Call reset before stepping an OpenFront game")
        flags: dict[str, bool] = {}
        decoded = decode_action(
            action,
            self._neighbor_ids,
            self._raw_obs,
            max_neighbors=self.config.max_neighbors,
            info=flags,
        )
        actions = [decoded]
        if self._opponents is not None:
            assert self._response is not None
            actions.extend(self._opponents.actions(self._response))
        response = self._bridge.step(actions, self.config.ticks_per_step)
        obs, info = self._observe(response)
        info.update(flags)
        if "demonstration" in response:
            info["demonstration"] = response["demonstration"]
        # Gym batches UserDict as one object, preserving nullable or mixed numeric fields.
        info["last_action"] = UserDict(response["lastAction"][_AGENT_INDEX])
        if "episodeStats" in response:
            info["episode_stats"] = UserDict(response["episodeStats"][_AGENT_INDEX])
        terminated = response["terminated"][_AGENT_INDEX]
        truncated = response["truncated"][_AGENT_INDEX]
        if terminated or truncated:
            self._raw_obs = None
            if self._opponents is not None:
                info["opponent_checkpoints"] = tuple(
                    {"path": str(opponent.path), "steps": opponent.frozen.steps}
                    for opponent in self._opponents.lineup
                )
                info["agent_outcomes"] = tuple(response["gameInfo"]["outcome"])
        return obs, response["rewards"][_AGENT_INDEX], terminated, truncated, info

    def close(self) -> None:
        self._raw_obs = None
        self._response = None
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None


def _make_worker_env(factory: Callable[[], OpenFrontEnv], learner_pid: int) -> OpenFrontEnv:
    if os.getpid() != learner_pid:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    return factory()


def make_vec_env(
    config: EnvConfig,
    num_envs: int,
    *,
    learner_handles_sigint: bool = False,
    game_seeds: Sequence[Sequence[int]] | None = None,
    engine_seed_offset: int = 0,
    engine_max_ticks: int | None = None,
    collect_nuke_metrics: bool = False,
    self_play_initial: Path | None = None,
    game_indices: Sequence[Sequence[int]] | None = None,
) -> AsyncVectorEnv:
    """Worker i derives its base seed from SeedSequence([config.seed, i]).

    Spawn workers so they do not inherit another worker's pipe. If a worker
    exits abruptly, EOF on the bridge's stdin lets Node shut itself down.
    An explicit engine_max_ticks caps the game independently of tick features.
    """
    if game_seeds is not None and (
        len(game_seeds) != num_envs or any(not seeds for seeds in game_seeds)
    ):
        raise ValueError("Supply at least one scheduled seed per worker")
    if game_indices is not None and (
        game_seeds is None
        or len(game_indices) != num_envs
        or any(
            len(indices) != len(seeds)
            for indices, seeds in zip(game_indices, game_seeds, strict=True)
        )
    ):
        raise ValueError("Supply a paired game index for every scheduled seed")
    env_fns: list[Callable[[], OpenFrontEnv]] = [
        partial(
            OpenFrontEnv,
            config,
            i,
            game_seeds=game_seeds[i] if game_seeds is not None else None,
            engine_seed_offset=engine_seed_offset,
            engine_max_ticks=engine_max_ticks,
            collect_nuke_metrics=collect_nuke_metrics,
            self_play_initial=self_play_initial,
            game_indices=game_indices[i] if game_indices is not None else None,
        )
        for i in range(num_envs)
    ]
    if learner_handles_sigint:
        # The trainer finishes and checkpoints its update before closing workers.
        env_fns = [partial(_make_worker_env, factory, os.getpid()) for factory in env_fns]
    return AsyncVectorEnv(
        env_fns, context="spawn", shared_memory=True, autoreset_mode=AutoresetMode.SAME_STEP
    )
