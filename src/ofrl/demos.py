"""Record policy observations and decisions from the built-in nation AI."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import cast

import numpy as np
import polars as pl

from ofrl.env.bridge import Demonstration, Outcome
from ofrl.env.config import Difficulty, EnvConfig
from ofrl.env.features import NUM_ACTIONS, encode_demonstration, feature_sizes
from ofrl.env.openfront import EVALUATION_SEED_MIN, OpenFrontEnv
from ofrl.train_config import load_config

DEMO_SEED_MIN = EVALUATION_SEED_MIN // 2
DIFFICULTIES: tuple[Difficulty, ...] = ("Easy", "Medium", "Hard", "Impossible")


def observation_schema(env: EnvConfig) -> dict[str, pl.DataType]:
    own, neighbor = feature_sizes(env.observation)
    slots = env.max_neighbors
    return {
        "self": pl.Array(pl.Float32, own),
        "neighbors": pl.Array(pl.Float32, (slots, neighbor)),
        "neighbor_mask": pl.Array(pl.Int8, slots),
        "action_mask": pl.Array(pl.Int8, NUM_ACTIONS),
        "land_target_mask": pl.Array(pl.Int8, slots),
        "sea_target_mask": pl.Array(pl.Int8, slots),
    }


@dataclass
class Coverage:
    translated: Counter[str] = field(default_factory=Counter)
    untranslated: Counter[str] = field(default_factory=Counter)
    masked: Counter[str] = field(default_factory=Counter)
    dropped_multiple: int = 0
    unlabelled: int = 0
    steps: int = 0

    def merge(self, other: "Coverage") -> None:
        self.translated.update(other.translated)
        self.untranslated.update(other.untranslated)
        self.masked.update(other.masked)
        self.dropped_multiple += other.dropped_multiple
        self.unlabelled += other.unlabelled
        self.steps += other.steps


def record_game(env: OpenFrontEnv, seed: int) -> tuple[pl.DataFrame, Coverage]:
    obs, info = env.reset()
    assert info["engine_seed"] == seed
    coverage = Coverage()
    rows: list[dict[str, object]] = []
    noop = np.zeros(3, dtype=np.int64)
    while True:
        ids = cast(Sequence[str], info["neighbor_ids"])
        next_obs, reward, terminated, truncated, info = env.step(noop)
        demo = cast(Demonstration, info["demonstration"])
        coverage.untranslated.update(demo["untranslated"])
        labels: list[tuple[int, int, int]] = []
        for decision in demo["decisions"]:
            name = decision["execution"]
            coverage.translated[name] += 1
            label = encode_demonstration(decision["action"], ids, obs)
            if label is None:
                coverage.masked[name] += 1
            else:
                labels.append(label)
        coverage.dropped_multiple += max(len(labels) - 1, 0)
        if labels:
            kind, target, bucket = labels[0]
        elif not demo["decisions"] and not demo["untranslated"]:
            kind, target, bucket = 0, 0, 0
        else:
            # Preserve the reward sequence for the critic when no policy label fits.
            kind, target, bucket = None, None, None
            coverage.unlabelled += 1
        rows.append(
            {
                "seed": seed,
                "step": coverage.steps,
                **{key: values.tolist() for key, values in obs.items()},
                "kind": kind,
                "target": target,
                "bucket": bucket,
                "reward": reward,
            }
        )
        coverage.steps += 1
        obs = next_obs
        if terminated or truncated:
            outcome = cast(Outcome, info["outcome"])
            break
    frame = pl.DataFrame(
        rows,
        schema={
            "seed": pl.Int64,
            "step": pl.Int32,
            **observation_schema(env.config),
            "kind": pl.Int16,
            "target": pl.Int16,
            "bucket": pl.Int16,
            "reward": pl.Float64,
        },
    ).with_columns(pl.lit(outcome).alias("outcome"))
    return frame, coverage


def _record_lane(
    lane: Sequence[int],
    *,
    config: EnvConfig,
    difficulty: Difficulty,
    max_ticks: int | None,
    directory: Path,
) -> Coverage:
    env = OpenFrontEnv(config, game_seeds=lane, engine_max_ticks=max_ticks, demonstrator=difficulty)
    coverage = Coverage()
    try:
        for seed in lane:
            frame, stats = record_game(env, seed)
            frame.write_parquet(directory / f"{seed}.parquet")
            coverage.merge(stats)
    finally:
        env.close()
    return coverage


def record(
    config: EnvConfig,
    out: Path,
    *,
    games: int,
    difficulty: Difficulty = "Medium",
    jobs: int = 1,
    seed_offset: int = 0,
    max_ticks: int | None = None,
) -> Coverage:
    if games < 1 or jobs < 1:
        raise ValueError("Games and jobs must be positive")
    if seed_offset < 0 or DEMO_SEED_MIN + seed_offset + games > EVALUATION_SEED_MIN:
        raise ValueError("Recording seeds must stay in the demonstration range")
    config = config.model_copy(update={"record_dir": None})
    seeds = range(DEMO_SEED_MIN + seed_offset, DEMO_SEED_MIN + seed_offset + games)
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = min(jobs, games)
    with TemporaryDirectory(dir=out.parent) as temp:
        directory = Path(temp)
        worker = partial(
            _record_lane,
            config=config,
            difficulty=difficulty,
            max_ticks=max_ticks,
            directory=directory,
        )
        if jobs == 1:
            coverage = worker(seeds)
        else:
            coverage = Coverage()
            with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
                for stats in pool.map(worker, (seeds[i::jobs] for i in range(jobs))):
                    coverage.merge(stats)
        staged = directory / "demos.parquet"
        pl.scan_parquet([directory / f"{seed}.parquet" for seed in seeds]).sink_parquet(
            staged,
            metadata={
                "ofrl.env": config.model_dump_json(),
                "ofrl.demonstrator": difficulty,
                "ofrl.coverage": json.dumps(vars(coverage), sort_keys=True),
                "ofrl.engine_max_ticks": json.dumps(max_ticks),
            },
        )
        staged.replace(out)
    return coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--games", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", default=1, type=int)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="Medium")
    parser.add_argument("--seed-offset", default=0, type=int)
    parser.add_argument("--opponent-difficulty", choices=DIFFICULTIES)
    args = parser.parse_args()
    config = load_config(args.config)
    if config.env == "cartpole":
        parser.error("Recording requires OpenFront")
    env = config.env
    if args.opponent_difficulty is not None:
        env = env.model_copy(update={"difficulty": args.opponent_difficulty})
    start = perf_counter()
    coverage = record(
        env,
        args.out,
        games=args.games,
        difficulty=args.difficulty,
        jobs=args.jobs,
        seed_offset=args.seed_offset,
        max_ticks=config.engine_max_ticks,
    )
    print(json.dumps({**vars(coverage), "seconds": perf_counter() - start}, indent=2))


if __name__ == "__main__":
    main()
