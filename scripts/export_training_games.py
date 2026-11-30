"""Export every training game of the given queue plans to one Parquet file.

Usage: python scripts/export_training_games.py plans/phase_a.toml plans/phase_b_train.toml
       [--out results/training_games.parquet]

One row per finished training game, with the phase (the plan's file name), run, variant, seed,
the training step at which the game ended, the curriculum stage, the outcome and return, the
reward components, and the game statistics: action counts by type, successful builds by
building, troops sent, peak territory share, ticks survived, kills and final gold. Games are
played by the stochastic training policy on training seeds, so these are learning-time data,
not the paired evaluation games of `results/evaluation_results.csv`.
"""

import argparse
from pathlib import Path

import polars as pl
from summarise_training import ROOT, game_steps, run_ids


def export_run(phase: str, name: str, run_id: str) -> pl.DataFrame:
    variant, seed = name.rsplit("_seed", 1)
    run = ROOT / "runs" / run_id
    games = pl.read_parquet(run / "games.parquet")
    steps = game_steps(pl.read_parquet(run / "metrics.parquet"), games.height)
    stats = games["episode_stats"].struct.unnest()
    nested = [column for column, dtype in stats.schema.items() if isinstance(dtype, pl.Struct)]
    for column in nested:
        stats = stats.with_columns(pl.col(column).struct.unnest().name.prefix(f"{column}_")).drop(
            column
        )
    rewards = games["reward_components"].struct.unnest().select(pl.all().name.prefix("reward_"))
    head = games.select(
        pl.lit(phase).alias("phase"),
        pl.lit(name).alias("run_name"),
        pl.lit(variant).alias("variant"),
        pl.lit(int(seed)).alias("training_seed"),
        pl.lit(run_id).alias("mlflow_run_id"),
        pl.int_range(pl.len()).alias("game"),
        pl.Series("steps", steps),
        pl.col("stage") if "stage" in games.columns else pl.lit(0).alias("stage"),
        "outcome",
        (pl.col("outcome") == "win").alias("win"),
        "length",
        "raw_return",
    )
    return pl.concat([head, rewards, stats], how="horizontal")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export training games to Parquet.")
    parser.add_argument("plans", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "training_games.parquet")
    args = parser.parse_args()
    frames = [
        export_run(plan.stem, name, run_id)
        for plan in args.plans
        for name, run_id in sorted(run_ids(plan).items())
    ]
    frame = pl.concat(frames, how="diagonal_relaxed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(args.out, compression="zstd")
    print(f"{frame.height} games from {len(frames)} runs -> {args.out}")
    print(frame.group_by("phase", "variant").len().sort("phase", "variant"))


if __name__ == "__main__":
    main()
