"""Shared paths, statistics, colours and plotting helpers for the analysis notebooks.

Every notebook imports this module, so the slide figures share one style: the order-free
networks in colour, the MLPs in greys, win rates in percent and 75% t-intervals over the five
training seeds.
"""

import math
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUMMARY = RESULTS / "summary"
FIGURES = RESULTS / "figures"

# Student t quantile 0.875 (75% two-sided) by degrees of freedom, as in scripts/summarise_training.
T_875 = {1: 2.4142, 2: 1.6036, 3: 1.4226, 4: 1.3444, 5: 1.3009, 6: 1.2733, 7: 1.2543}

# The order-free networks take the first three categorical hues; the MLPs are greys, darkest
# for the strongest one, so the two families read apart at a glance and in greyscale print.
NETWORK_COLOURS = {
    "attention": "#2a78d6",
    "glpe": "#eb6834",
    "deepsets": "#1baf7a",
    "mlp_sorted": "#3d3c39",
    "mlp_shuffled": "#7d7b75",
    "mlp_arbitrary": "#b3b1a9",
}
NETWORK_LABELS = {
    "attention": "Attention",
    "glpe": "GLPE",
    "deepsets": "DeepSets",
    "mlp_sorted": "MLP, sorted order",
    "mlp_shuffled": "MLP, shuffled every step",
    "mlp_arbitrary": "MLP, arbitrary order",
}
NETWORK_SHORT = {
    "attention": "Attention",
    "glpe": "GLPE",
    "deepsets": "DeepSets",
    "mlp_sorted": "MLP sorted",
    "mlp_shuffled": "MLP shuffled",
    "mlp_arbitrary": "MLP arbitrary",
}
NETWORKS = tuple(NETWORK_LABELS)
CONDITION_LABELS = {
    "train": "Train setting",
    "shuffled": "Shuffled order",
    "arbitrary_order": "Arbitrary order",
    "sorted_order": "Sorted order",
    "crowded": "40 tribes (crowded)",
    "more_neighbors": "More neighbours",
    "crowded_more_neighbors": "Crowded, more neighbours",
    "hard": "Hard bots",
    "unseen_pangaea": "Pangaea (unseen)",
    "unseen_oceania": "Oceania (unseen)",
    "medium_nations": "Medium nations",
}
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def use_style() -> None:
    """Matplotlib defaults for slide figures: light surface, recessive axes, readable text."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 11,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": GRID,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "legend.fontsize": 10,
            "lines.linewidth": 2.0,
            "text.color": INK,
        }
    )


def save(figure: Figure, name: str) -> Path:
    """Write a slide figure to results/figures/<name>.png and return its path."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    figure.savefig(path, bbox_inches="tight")
    return path


def arm(run_name: pl.Expr) -> pl.Expr:
    """Run name without its `_seed<N>` suffix."""
    return run_name.str.replace(r"_seed\d+$", "")


def network_of(arm_name: str) -> str | None:
    """The network an arm uses (`tuned_glpe` -> `glpe`), or None if the name has none."""
    for network in sorted(NETWORKS, key=len, reverse=True):
        if re.search(rf"(^|_){network}(_|$)", arm_name):
            return network
    return None


def colour_of(arm_name: str) -> str:
    network = network_of(arm_name)
    return NETWORK_COLOURS[network] if network else INK_MUTED


def interval(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Mean and 75% t-interval half-width over seeds."""
    array = np.asarray(values, dtype=float)
    array = array[~np.isnan(array)]
    if len(array) == 0:
        return math.nan, math.nan
    if len(array) < 2:
        return float(array.mean()), math.nan
    t = T_875.get(len(array) - 1, 1.15)
    return float(array.mean()), t * float(array.std(ddof=1)) / math.sqrt(len(array))


def seed_rates(games: pl.DataFrame, by: Iterable[str], value: str = "win") -> pl.DataFrame:
    """Per-seed means of `value`, then the mean and 75% interval over seeds for each group.

    `games` needs `training_seed` and the `by` columns. Returns the `by` columns with `seeds`,
    `games`, `mean`, `ci_low` and `ci_high`.
    """
    keys = list(by)
    per_seed = games.group_by([*keys, "training_seed"]).agg(
        pl.col(value).cast(pl.Float64).mean().alias("value"), pl.len().alias("games")
    )
    rows: list[dict[str, object]] = []
    for group, frame in per_seed.group_by(keys, maintain_order=True):
        mean, half = interval(frame["value"].to_numpy())
        row: dict[str, object] = dict(zip(keys, group, strict=True))
        row.update(
            seeds=frame.height,
            games=int(frame["games"].sum()),
            mean=mean,
            ci_low=mean - half,
            ci_high=mean + half,
        )
        rows.append(row)
    return pl.DataFrame(rows).sort(keys)


def read_games(name: str, columns: Sequence[str] | None = None) -> pl.DataFrame:
    """One evaluation CSV of results/ with an `arm` column added."""
    frame = pl.read_csv(RESULTS / name, columns=list(columns) if columns else None)
    return frame.with_columns(arm(pl.col("run_name")).alias("arm"))


def win_rates() -> pl.DataFrame:
    return pl.read_csv(SUMMARY / "win_rates.csv")


def comparisons() -> pl.DataFrame:
    return pl.read_csv(SUMMARY / "comparisons.csv")


def rate(table: pl.DataFrame, arm_name: str, condition: str) -> dict[str, float] | None:
    """Win rate row of summary/win_rates.csv for one arm and condition, or None."""
    rows = table.filter((pl.col("arm") == arm_name) & (pl.col("condition") == condition))
    if rows.is_empty():
        return None
    row = rows.row(0, named=True)
    return {key: float(row[key]) for key in ("win_rate", "ci_low", "ci_high")}


def percent_axis(axis: Axes, which: str = "y", limit: float | None = None) -> None:
    """Label an axis that holds percentages (0 to 100) with a % sign."""
    formatter = PercentFormatter(xmax=100, decimals=0)
    target = axis.yaxis if which == "y" else axis.xaxis
    target.set_major_formatter(formatter)
    if limit is not None:
        (axis.set_ylim if which == "y" else axis.set_xlim)(0, limit)


def difference_plot(
    axis: Axes,
    rows: pl.DataFrame,
    labels: Sequence[str],
    colours: Sequence[str] | None = None,
) -> None:
    """Paired differences as points with their 75% interval as whiskers, one row each.

    `rows` holds `diff`, `ci_low` and `ci_high` as fractions, in the order of `labels` (top to
    bottom). Points whose interval excludes zero are filled, the others hollow.
    """
    n = rows.height
    y = np.arange(n)[::-1]
    for index, row in enumerate(rows.iter_rows(named=True)):
        colour = colours[index] if colours else INK
        excludes = row["ci_low"] > 0 or row["ci_high"] < 0
        axis.plot(
            [100 * row["ci_low"], 100 * row["ci_high"]],
            [y[index], y[index]],
            color=colour,
            linewidth=2,
            solid_capstyle="round",
        )
        axis.plot(
            100 * row["diff"],
            y[index],
            "o",
            markersize=9,
            markerfacecolor=colour if excludes else SURFACE,
            markeredgecolor=colour,
            markeredgewidth=2,
        )
        axis.annotate(
            f"{100 * row['diff']:+.1f}",
            (100 * row["ci_high"], y[index]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color=INK_SECONDARY,
        )
    axis.axvline(0, color=INK_MUTED, linewidth=1, zorder=0)
    axis.set_yticks(y, labels)
    axis.set_ylim(-0.7, n - 0.3)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Difference in win rate (percentage points), 75% interval")


def bar_labels(axis: Axes, x: Sequence[float], values: Sequence[float], dy: float = 1.0) -> None:
    """Write each value (a fraction) as a percentage above its bar."""
    for xi, value in zip(x, values, strict=True):
        axis.annotate(
            f"{100 * value:.1f}%",
            (xi, 100 * value + dy),
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK_SECONDARY,
        )
