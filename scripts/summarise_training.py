"""Summarise the training runs of a queue plan: per-seed results, learning curves and a figure.

Usage: python scripts/summarise_training.py plans/phase_a.toml [--out results] [--prefix phase_a]

Reads `runs/queue.jsonl` for the runs the plan names, then each run's `games.parquet` and
`metrics.parquet`. Win rates are training-time rates (stochastic policy, training seeds), not
the paired evaluation games of `ofrl.evaluate`. Intervals are 75% t-intervals over seeds.

Writes `{prefix}_seeds.csv` (one row per run), `{prefix}_curves.csv` (win rate per run and
100k-step bucket) and `figures/{prefix}_learning_curves.png` under `--out`.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from numpy.typing import NDArray

from ofrl.queue import load_plan

ROOT = Path(__file__).resolve().parents[1]
BUCKET = 100_000
FINAL_WINDOW = 200_000
CONFIDENCE = 0.75
# Student t quantile 0.875 by degrees of freedom (75% two-sided), so SciPy is not needed.
T_875 = {
    1: 2.4142,
    2: 1.6036,
    3: 1.4226,
    4: 1.3444,
    5: 1.3009,
    6: 1.2733,
    7: 1.2543,
    8: 1.2403,
    9: 1.2297,
}
ORDER = ("mlp_arbitrary", "mlp_shuffled", "mlp_sorted", "deepsets", "glpe", "attention")


def run_ids(plan: Path) -> dict[str, str]:
    """Latest completed MLflow run id for each run the plan names."""
    names = {job.name for job in load_plan(plan, ROOT)}
    found: dict[str, str] = {}
    for line in (ROOT / "runs" / "queue.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["run_name"] in names and event["status"] == "completed":
            found[event["run_name"]] = event["mlflow_run_id"]
    missing = names - found.keys()
    if missing:
        raise SystemExit(f"Runs not completed yet: {', '.join(sorted(missing))}")
    return found


def game_steps(metrics: pl.DataFrame, games: int) -> NDArray[np.int64]:
    """Training step at which each logged game finished (games_finished is cumulative)."""
    cumulative = metrics["games_finished"].fill_null(strategy="forward").fill_null(0)
    per_update = np.diff(cumulative.to_numpy().astype(np.int64), prepend=0)
    steps = np.repeat(metrics["steps"].to_numpy(), per_update)
    if len(steps) != games:
        raise ValueError(f"metrics count {len(steps)} games but games.parquet has {games}")
    return steps


def summarise_run(name: str, run_id: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    variant, seed = name.rsplit("_seed", 1)
    run = ROOT / "runs" / run_id
    games = pl.read_parquet(run / "games.parquet")
    steps = game_steps(pl.read_parquet(run / "metrics.parquet"), games.height)
    win = (games["outcome"] == "win").to_numpy().astype(float)
    peak = games["episode_stats"].struct.field("peakTerritoryShare").to_numpy()
    total = int(steps.max())
    final = steps > total - FINAL_WINDOW
    bucket = np.minimum((steps - 1) // BUCKET, max(total // BUCKET - 1, 0))
    curve = [
        {
            "variant": variant,
            "seed": int(seed),
            "steps": int((k + 1) * BUCKET),
            "win_rate": float(win[bucket == k].mean()),
            "games": int((bucket == k).sum()),
        }
        for k in range(int(bucket.max()) + 1)
    ]
    rolling = np.convolve(win, np.ones(500) / 500, mode="valid")
    reached = np.nonzero(rolling >= 0.10)[0]
    row: dict[str, object] = {
        "run_name": name,
        "mlflow_run_id": run_id,
        "variant": variant,
        "seed": int(seed),
        "steps": total,
        "games": games.height,
        "final_win_rate": float(win[final].mean()),
        "mean_win_rate": float(np.mean([c["win_rate"] for c in curve])),
        "final_peak_territory_share": float(peak[final].mean()),
        "steps_to_10pct_win": int(steps[reached[0] + 499]) if len(reached) else None,
    }
    return row, curve


def interval(values: NDArray[np.float64]) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return float(values.mean()) if len(values) else math.nan, math.nan
    t = T_875.get(len(values) - 1, 1.15)
    return float(values.mean()), t * float(values.std(ddof=1)) / math.sqrt(len(values))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise the training runs of a queue plan.")
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--prefix", default=None)
    parser.add_argument(
        "--opponents",
        default="Medium bots",
        help="figure title, for example 'Easy, then Medium, then Hard bots' for a curriculum",
    )
    args = parser.parse_args()
    prefix = args.prefix or args.plan.stem

    rows, curves = [], []
    for name, run_id in sorted(run_ids(args.plan).items()):
        row, curve = summarise_run(name, run_id)
        rows.append(row)
        curves.extend(curve)
    seeds = pl.DataFrame(rows).sort("variant", "seed")
    curve_frame = pl.DataFrame(curves)
    args.out.mkdir(parents=True, exist_ok=True)
    seeds.write_csv(args.out / f"{prefix}_seeds.csv")
    curve_frame.write_csv(args.out / f"{prefix}_curves.csv")

    variants = [v for v in ORDER if v in seeds["variant"]] + sorted(
        set(seeds["variant"]) - set(ORDER)
    )
    print("| Variant | Final win rate | Mean win rate | Final peak territory | Steps to 10% wins |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for variant in variants:
        s = seeds.filter(pl.col("variant") == variant)
        cells = []
        for column in ("final_win_rate", "mean_win_rate", "final_peak_territory_share"):
            mean, half = interval(s[column].to_numpy().astype(float))
            cells.append(f"{100 * mean:.1f}% ± {100 * half:.1f}")
        reach = s["steps_to_10pct_win"].drop_nulls().to_numpy().astype(float)
        mean, half = interval(reach)
        cells.append(
            f"{mean / 1e3:.0f}k ± {half / 1e3:.0f}k ({len(reach)}/{s.height})"
            if len(reach)
            else f"never (0/{s.height})"
        )
        print(f"| {variant} | " + " | ".join(cells) + " |")

    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for variant in variants:
        c = curve_frame.filter(pl.col("variant") == variant)
        x = np.sort(c["steps"].unique().to_numpy())
        band = [interval(c.filter(pl.col("steps") == s)["win_rate"].to_numpy()) for s in x]
        mean = np.array([b[0] for b in band])
        half = np.array([b[1] for b in band])
        style = "--" if "mlp" in variant else "-"
        (line,) = axis.plot(x / 1e6, 100 * mean, style, label=variant)
        axis.fill_between(
            x / 1e6,
            100 * (mean - half),
            100 * (mean + half),
            color=line.get_color(),
            alpha=0.15,
            linewidth=0,
        )
    axis.set(
        xlabel="Training steps (millions)",
        ylabel="Win rate (%)",
        title=f"Win rate against {args.opponents}, mean of {seeds['seed'].n_unique()} seeds, "
        f"{CONFIDENCE:.0%} interval",
    )
    axis.grid(alpha=0.3)
    axis.legend(frameon=False)
    (args.out / "figures").mkdir(exist_ok=True)
    figure.savefig(args.out / "figures" / f"{prefix}_learning_curves.png", dpi=200)


if __name__ == "__main__":
    main()
