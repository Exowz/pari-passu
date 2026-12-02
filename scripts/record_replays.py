"""Record replays of a trained agent for videos and figures.

Usage:
    python scripts/record_replays.py results/agents/glpe.pt --games 0 1 2
    python scripts/record_replays.py results/agents/glpe.pt --games 5 --difficulty Hard

Each game index uses the engine seed of the same `game_index` in the evaluation CSVs
(`--base-seed 317` by default), and actions are sampled with the evaluator's per-game random
generator. A replay of game 5 under a condition therefore replays row `game_index == 5` of that
condition, so interesting games can be picked from the CSV first.

Writes one JSON Lines file per game to `--out` (default `replays/<agent name>/`):
- `header`: map name, width, height, seed, the reset config, the players (id, name, kind) and
  `landMask`, the land tiles of the map.
- `snapshot`, every 10 ticks (one agent step): per player `tiles`, `troops`, `gold`, `alive`, and
  `ownership`, the owner of every tile (0 for nobody, otherwise 1 + the player's index in the
  header list).
- `action`, after every agent step: the tick, the agent's id and what it did.

`landMask` and `ownership` are run-length encoded by `encodeTiles` in `engine/env_server.ts`.
"""

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ofrl.agents.normalize import ObservationNormalizer
from ofrl.agents.policy import OpenFrontPolicy
from ofrl.agents.ppo import tensor_observation
from ofrl.env.config import EnvConfig
from ofrl.env.openfront import OpenFrontEnv
from ofrl.evaluate import engine_seed
from ofrl.train import make_policy
from ofrl.train_config import TrainConfig, apply_overrides

ROOT = Path(__file__).resolve().parents[1]


def load_agent(path: Path) -> tuple[OpenFrontPolicy, dict[str, Any], TrainConfig]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = TrainConfig.model_validate(checkpoint["config"])
    policy = make_policy(config)
    if not isinstance(policy, OpenFrontPolicy):
        raise SystemExit(f"{path} is not an OpenFront agent")
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    return policy, checkpoint, config


def replay_env(config: TrainConfig, args: argparse.Namespace, out: Path) -> EnvConfig:
    stages = len(config.curriculum or [None])
    values: dict[str, Any] = {"env": config.stage_env(stages - 1).model_dump()}
    overrides: dict[str, Any] = {"record_dir": out}
    if args.map:
        overrides["maps"] = [args.map]
    if args.difficulty:
        overrides["difficulty"] = args.difficulty
    if args.tribes is not None:
        overrides["num_tribes"] = args.tribes
    env = apply_overrides(values, {"env": overrides}).env
    assert isinstance(env, EnvConfig)
    return env


def record(
    policy: OpenFrontPolicy,
    checkpoint: dict[str, Any],
    env_config: EnvConfig,
    seed: int,
    args: argparse.Namespace,
) -> tuple[str, int]:
    env = OpenFrontEnv(env_config, 0, game_seeds=[seed], engine_max_ticks=args.max_ticks)
    generator = torch.Generator()
    generator.manual_seed(seed)
    try:
        obs, _ = env.reset()
        normalizer = None
        if checkpoint.get("observation_normalizer") is not None:
            normalizer = ObservationNormalizer(tensor_observation(_batch(obs)))
            normalizer.load_state_dict(checkpoint["observation_normalizer"])
            normalizer.eval()
        while True:
            with torch.inference_mode():
                inputs = tensor_observation(_batch(obs))
                if normalizer is not None:
                    inputs = normalizer(inputs)
                actions, _, _ = policy.act(
                    inputs,
                    greedy=args.greedy,
                    generators=None if args.greedy else [generator],
                )
            obs, _, terminated, truncated, info = env.step(actions[0].numpy())
            if terminated or truncated:
                stats = info["episode_stats"]
                assert isinstance(stats, Mapping)
                return str(info["outcome"]), int(stats["ticksSurvived"])
    finally:
        env.close()


def _batch(obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: value[None] for key, value in obs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Record replays of a trained agent.")
    parser.add_argument("agent", type=Path, help="checkpoint, for example results/agents/glpe.pt")
    parser.add_argument("--games", type=int, nargs="+", default=[0], help="evaluation game indices")
    parser.add_argument("--base-seed", type=int, default=317)
    parser.add_argument("--map", default=None, help="default: the agent's training map")
    parser.add_argument("--difficulty", choices=["Easy", "Medium", "Hard", "Impossible"])
    parser.add_argument("--tribes", type=int, default=None, help="for example 40 for crowded")
    parser.add_argument("--max-ticks", type=int, default=6_000)
    parser.add_argument("--greedy", action="store_true", help="most likely action, no sampling")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    policy, checkpoint, config = load_agent(args.agent)
    out = (args.out or ROOT / "replays" / args.agent.stem).resolve()
    env_config = replay_env(config, args, out)
    for index in args.games:
        seed = engine_seed(args.base_seed, index)
        game_dir = out / f"game-{index:03d}"
        outcome, ticks = record(
            policy,
            checkpoint,
            env_config.model_copy(update={"record_dir": game_dir}),
            seed,
            args,
        )
        files = sorted(game_dir.glob("*.jsonl"))
        # Only the first reset is the scheduled game.
        for extra in files[1:]:
            extra.unlink()
        target = out / f"game-{index:03d}.jsonl"
        files[0].replace(target)
        game_dir.rmdir()
        shown = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
        print(f"game {index}: {outcome} after {ticks} ticks -> {shown}")


if __name__ == "__main__":
    main()
