"""Write evaluation win rates and paired contrasts with 75% intervals over training seeds."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
from summarise_training import T_875 as T_875
from summarise_training import interval

ROOT = Path(__file__).resolve().parents[1]
INPUTS = (
    "evaluation_results.csv",
    "eval_tuned.csv",
    "eval_ablations.csv",
    "eval_head_sorted.csv",
    "eval_bc.csv",
    "eval_self_play.csv",
    "eval_tuned_unseen.csv",
)
GAME_KEY = ("checkpoint_sha256", "condition", "game_index")
INPUT_COLUMNS = (
    *GAME_KEY,
    "run_name",
    "engine_seed",
    "win",
    "peak_territory_share",
    "final_territory_share",
)
ENCODERS = ("mlp_sorted", "mlp_shuffled", "mlp_arbitrary", "deepsets", "glpe", "attention")
GLPE_AND_MLP = ("glpe", "mlp_sorted")
ORDER_CONDITIONS = ("shuffled", "arbitrary_order", "sorted_order")
ARM_FAMILIES = {
    "encoders": (
        (
            ("tuned_glpe", "tuned_mlp_sorted"),
            ("tuned_attention", "tuned_mlp_sorted"),
            ("tuned_deepsets", "tuned_mlp_sorted"),
            ("tuned_mlp_shuffled", "tuned_mlp_sorted"),
            ("tuned_attention", "tuned_glpe"),
        ),
        ("train", "shuffled"),
    ),
    "tuning": (tuple((f"tuned_{encoder}", encoder) for encoder in ENCODERS), None),
    "target_head": (
        (
            ("ablation_mlp_pointer", "tuned_mlp_sorted"),
            ("ablation_glpe_slot_sorted", "tuned_glpe"),
            ("ablation_glpe_slot", "tuned_glpe"),
        ),
        ("train", "shuffled", "arbitrary_order", "crowded"),
    ),
    "reward": (
        tuple(
            (f"reward_{reward}_{encoder}", f"tuned_{encoder}")
            for encoder in GLPE_AND_MLP
            for reward in ("shaping_only", "win_only")
        ),
        ("train", "shuffled"),
    ),
    "self_play": (
        tuple((f"self_play_{encoder}", f"tuned_{encoder}") for encoder in GLPE_AND_MLP),
        ("medium_nations",),
    ),
    "bc": (
        tuple((f"bc_{encoder}", f"tuned_{encoder}") for encoder in GLPE_AND_MLP),
        ("train", "shuffled", "hard", "crowded"),
    ),
}
DESCRIPTIONS = {
    "order": "Evaluation order minus training order.",
    "encoders": "Paired comparisons between tuned encoders.",
    "tuning": "Tuned checkpoints minus their default counterparts.",
    "target_head": "Target head ablations minus tuned baselines.",
    "reward": "Single-component rewards minus tuned baselines.",
    "self_play": "Self-play checkpoints minus their starting checkpoints on medium nations.",
    "bc": "Behaviour-cloning warm starts minus tuned baselines.",
    "unseen": "Win rates on held-out maps.",
}
WIN_SCHEMA = {
    "arm": pl.String,
    "condition": pl.String,
    "seeds": pl.Int64,
    "games": pl.Int64,
    "win_rate": pl.Float64,
    "ci_low": pl.Float64,
    "ci_high": pl.Float64,
    "peak_territory": pl.Float64,
    "final_territory": pl.Float64,
}
COMPARISON_SCHEMA = {
    "family": pl.String,
    "comparison": pl.String,
    "arm_a": pl.String,
    "arm_b": pl.String,
    "condition_a": pl.String,
    "condition_b": pl.String,
    "seeds": pl.Int64,
    "games_per_seed": pl.Float64,
    "diff": pl.Float64,
    "ci_low": pl.Float64,
    "ci_high": pl.Float64,
    "excludes_zero": pl.Boolean,
}


def deduplicate(games: pl.DataFrame) -> pl.DataFrame:
    conflicts = (
        games.group_by(GAME_KEY)
        .agg(pl.col("win").n_unique().alias("win_values"))
        .filter(pl.col("win_values") > 1)
    )
    if not conflicts.is_empty():
        raise ValueError(
            f"Conflicting win values for evaluation game {conflicts.row(0, named=True)}"
        )
    return games.unique(subset=GAME_KEY, keep="first", maintain_order=True)


def load_games(results: Path) -> pl.DataFrame:
    games = deduplicate(
        pl.concat([pl.read_csv(results / name, columns=INPUT_COLUMNS) for name in INPUTS])
    ).with_columns(
        arm=pl.col("run_name").str.replace(r"_seed\d+$", ""),
        seed=pl.col("run_name").str.extract(r"_seed(\d+)$").cast(pl.Int64),
        condition=pl.col("condition").str.replace(r"^(vs_.*)_seed\d+$", "${1}"),
    )
    invalid = games.filter(pl.col("seed").is_null())
    if not invalid.is_empty():
        raise ValueError(f"Expected a training seed suffix in {invalid['run_name'][0]!r}")
    return games


def seed_win_rates(games: pl.DataFrame) -> pl.DataFrame:
    return games.group_by("arm", "condition", "seed", "checkpoint_sha256").agg(
        games=pl.len(),
        win_rate=pl.col("win").mean(),
    )


def bounds(values: pl.Series) -> tuple[float | None, float | None, float | None]:
    mean, half_width = interval(values.to_numpy().astype(np.float64))
    if math.isnan(mean):
        return None, None, None
    if math.isnan(half_width):
        return mean, None, None
    return mean, mean - half_width, mean + half_width


def win_rates(games: pl.DataFrame) -> pl.DataFrame:
    rates = seed_win_rates(games).partition_by("arm", "condition", as_dict=True)
    territory = games.group_by("arm", "condition").agg(
        peak_territory=pl.col("peak_territory_share").mean(),
        final_territory=pl.col("final_territory_share").mean(),
    )
    rows = []
    for (arm, condition), checkpoints in rates.items():
        seeds = checkpoints.group_by("seed").agg(pl.col("win_rate").mean())
        mean, low, high = bounds(seeds["win_rate"])
        rows.append((arm, condition, seeds.height, checkpoints["games"].sum(), mean, low, high))
    rate_schema = {
        key: value for key, value in WIN_SCHEMA.items() if key not in territory.columns[2:]
    }
    return (
        pl.DataFrame(rows, schema=rate_schema, orient="row")
        .join(territory, on=["arm", "condition"])
        .select(*WIN_SCHEMA)
        .sort("arm", "condition")
    )


def condition_contrast(a: pl.DataFrame, b: pl.DataFrame) -> pl.DataFrame:
    """Compare two conditions of one arm by checkpoint and game index."""
    keys = ["seed", "checkpoint_sha256", "game_index"]
    return paired_differences(a, b, keys)


def arm_contrast(a: pl.DataFrame, b: pl.DataFrame) -> pl.DataFrame:
    """Compare two arms in one condition by training seed and engine seed."""
    return paired_differences(a, b, ["seed", "engine_seed"])


def paired_differences(a: pl.DataFrame, b: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    return (
        a.select(*keys, "win")
        .join(b.select(*keys, "win"), on=keys, validate="1:1")
        .group_by("seed")
        .agg(
            diff=(pl.col("win").cast(pl.Float64) - pl.col("win_right").cast(pl.Float64)).mean(),
            games=pl.len(),
        )
        .sort("seed")
    )


def comparison_stats(pairs: pl.DataFrame) -> dict[str, object]:
    mean, low, high = bounds(pairs["diff"])
    return {
        "seeds": pairs.height,
        "games_per_seed": pairs["games"].mean(),
        "diff": mean,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": low is not None and high is not None and (low > 0 or high < 0),
    }


def comparisons(games: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    groups = games.partition_by("arm", "condition", as_dict=True)
    conditions_by_arm: dict[str, set[str]] = {}
    for arm, condition in games.select("arm", "condition").unique().iter_rows():
        if not condition.startswith(("vs_", "unseen_")):
            conditions_by_arm.setdefault(arm, set()).add(condition)

    requests = [
        ("order", arm, arm, condition, "train")
        for arm, present in sorted(conditions_by_arm.items())
        for condition in ORDER_CONDITIONS
        if condition in present
    ]
    warnings = []
    for family, (arms, conditions) in ARM_FAMILIES.items():
        for arm_a, arm_b in arms:
            if conditions is None:
                missing = [arm for arm in (arm_a, arm_b) if arm not in conditions_by_arm]
                if missing:
                    warnings.append(
                        f"Warning: {family}: {arm_a} minus {arm_b} skipped; "
                        f"no data for {' and '.join(missing)}"
                    )
            shared = conditions_by_arm.get(arm_a, set()) & conditions_by_arm.get(arm_b, set())
            requests.extend(
                (family, arm_a, arm_b, condition, condition)
                for condition in (sorted(shared) if conditions is None else conditions)
            )

    rows = []
    for family, arm_a, arm_b, condition_a, condition_b in requests:
        a, b = groups.get((arm_a, condition_a)), groups.get((arm_b, condition_b))
        label_a, label_b = f"{arm_a} ({condition_a})", f"{arm_b} ({condition_b})"
        if a is None or b is None:
            missing_labels = " and ".join(
                label for side, label in ((a, label_a), (b, label_b)) if side is None
            )
            warnings.append(
                f"Warning: {family}: {label_a} minus {label_b} skipped; "
                f"no data for {missing_labels}"
            )
            continue
        pairs = condition_contrast(a, b) if family == "order" else arm_contrast(a, b)
        if pairs.is_empty():
            warnings.append(f"Warning: {family}: {label_a} minus {label_b} has no paired games")
        label = f"{condition_a} - {condition_b}" if family == "order" else f"{arm_a} - {arm_b}"
        rows.append(
            {
                "family": family,
                "comparison": label,
                "arm_a": arm_a,
                "arm_b": arm_b,
                "condition_a": condition_a,
                "condition_b": condition_b,
                **comparison_stats(pairs),
            }
        )
    return pl.DataFrame(rows, schema=COMPARISON_SCHEMA), warnings


def markdown_table(frame: pl.DataFrame) -> list[str]:
    headers = [column for column in frame.columns if column not in ("ci_low", "ci_high")]
    headers.insert(headers.index("diff" if "diff" in headers else "win_rate") + 1, "75% interval")
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.iter_rows(named=True):
        cells = []
        for column in headers:
            value = row.get(column)
            if column == "75% interval":
                low, high = row["ci_low"], row["ci_high"]
                cells.append(f"[{low:.1%}, {high:.1%}]" if low is not None else "")
            elif value is None:
                cells.append("")
            elif column in ("win_rate", "diff", "peak_territory", "final_territory"):
                cells.append(f"{value:.1%}")
            elif column == "games_per_seed":
                cells.append(f"{value:g}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def markdown(rates: pl.DataFrame, contrasts: pl.DataFrame) -> str:
    unseen = pl.col("condition").str.starts_with("unseen_")
    head_to_head = pl.col("condition").str.starts_with("vs_")
    lines = [
        "## Win rates",
        "",
        "Mean win rates and 75% intervals over training seeds.",
        "",
        *markdown_table(rates.filter(~unseen & ~head_to_head)),
    ]
    for family, description in DESCRIPTIONS.items():
        table = (
            rates.filter(unseen)
            if family == "unseen"
            else contrasts.filter(pl.col("family") == family).drop("family")
        )
        lines.extend(["", f"## {family}", "", description, "", *markdown_table(table)])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "summary")
    args = parser.parse_args()
    games = load_games(args.results)
    rates = win_rates(games)
    contrasts, warnings = comparisons(games)
    for warning in warnings:
        print(warning, file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    rates.write_csv(args.out / "win_rates.csv")
    contrasts.write_csv(args.out / "comparisons.csv")
    (args.out / "tables.md").write_text(markdown(rates, contrasts), encoding="utf-8")


if __name__ == "__main__":
    main()
