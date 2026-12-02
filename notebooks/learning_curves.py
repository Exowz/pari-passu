# ruff: noqa: B018
# pyright: reportUnusedExpression=false
# marimo shows the last expression of a cell, so a bare name there is the cell's output.

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import common
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    common.use_style()
    return common, mo, np, pl, plt


@app.cell
def _(mo):
    mo.md("""
    # Learning curves

    Training win rate per run in 100k-step buckets, mean over the 5 seeds with a 75%
    t-interval band. These are training games (stochastic policy, training seeds), not the
    paired evaluation games.

    Sources: `results/phase_a_curves.csv`, `phase_b_curves.csv`, `phase_c_curves.csv`,
    `world_curves.csv`, and `results/training_games.parquet` for the curriculum levels.
    """)


@app.cell
def _(common, np, pl):
    def curve_band(curves, variant):
        """Steps, mean win rate and 75% half-width over seeds for one variant, in percent."""
        _rows = curves.filter(pl.col("variant") == variant)
        _steps = np.sort(_rows["steps"].unique().to_numpy())
        _bands = [
            common.interval(_rows.filter(pl.col("steps") == s)["win_rate"].to_numpy())
            for s in _steps
        ]
        _mean = 100 * np.array([b[0] for b in _bands])
        _half = 100 * np.nan_to_num(np.array([b[1] for b in _bands]))
        return _steps, _mean, _half

    def draw(axis, curves, variant, colour, label, style="-", alpha=1.0):
        _steps, _mean, _half = curve_band(curves, variant)
        axis.plot(_steps / 1e6, _mean, style, color=colour, label=label, alpha=alpha)
        axis.fill_between(
            _steps / 1e6,
            _mean - _half,
            _mean + _half,
            color=colour,
            alpha=0.15 * alpha,
            linewidth=0,
        )

    phase_a = pl.read_csv(common.RESULTS / "phase_a_curves.csv")
    phase_b = pl.read_csv(common.RESULTS / "phase_b_curves.csv")
    phase_c = pl.read_csv(common.RESULTS / "phase_c_curves.csv")
    world = pl.read_csv(common.RESULTS / "world_curves.csv")
    return draw, phase_a, phase_b, phase_c, world


@app.cell
def _(common, draw, phase_a, plt):
    _fig, _ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    for _network in common.NETWORKS:
        draw(
            _ax,
            phase_a,
            _network,
            common.NETWORK_COLOURS[_network],
            common.NETWORK_LABELS[_network],
            "--" if _network.startswith("mlp") else "-",
        )
    common.percent_axis(_ax, "y")
    _ax.set_ylim(0, 50)
    _ax.set_xlabel("Training steps (millions)")
    _ax.set_ylabel("Training win rate")
    _ax.legend(loc="upper left", ncol=2)
    _ax.set_title("Phase A: every set encoder ends above every MLP")
    common.save(_fig, "phase_a_learning_curves")
    _fig


@app.cell
def _(common, draw, phase_a, phase_b, plt):
    _fig, _ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    for _network in ("attention", "glpe", "deepsets"):
        _colour = common.NETWORK_COLOURS[_network]
        draw(
            _ax,
            phase_b,
            f"{_network}_full",
            _colour,
            f"{common.NETWORK_LABELS[_network]}, all neighbours",
        )
        draw(
            _ax,
            phase_a,
            _network,
            _colour,
            f"{common.NETWORK_LABELS[_network]}, 16 neighbours",
            ":",
            0.6,
        )
    common.percent_axis(_ax, "y")
    _ax.set_ylim(0, 50)
    _ax.set_xlabel("Training steps (millions)")
    _ax.set_ylabel("Training win rate")
    _ax.legend(loc="upper left", ncol=2, fontsize=9)
    _ax.set_title("Phase B: seeing every neighbour instead of 16 ends at the same level")
    common.save(_fig, "phase_b_learning_curves")
    _fig


@app.cell
def _(common, pl):
    # Level each Phase C run plays at, per 100k-step bucket (0 Easy to 3 Impossible).
    _levels = {"Easy": 0, "Medium": 1, "Hard": 2, "Impossible": 3}
    curriculum_levels = (
        pl.scan_parquet(common.RESULTS / "training_games.parquet")
        .filter(pl.col("phase") == "phase_c_train")
        .select("variant", "training_seed", "steps", "difficulty")
        .with_columns(
            ((pl.col("steps") - 1) // 100_000 * 100_000 + 100_000).alias("bucket"),
            pl.col("difficulty").replace_strict(_levels, return_dtype=pl.Int64).alias("level"),
        )
        .group_by("variant", "training_seed", "bucket")
        .agg(pl.col("level").max())
        .group_by("variant", "bucket")
        .agg(pl.col("level").mean())
        .sort("variant", "bucket")
        .collect()
    )
    return (curriculum_levels,)


@app.cell
def _(common, curriculum_levels, draw, phase_c, pl, plt):
    _arms = {
        "curriculum_glpe_human": ("glpe", "-", "GLPE, human view"),
        "curriculum_glpe_fair": ("glpe", ":", "GLPE, fair view"),
        "curriculum_mlp_sorted_human": ("mlp_sorted", "--", "MLP sorted, human view"),
    }
    _fig, (_top, _bottom) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.2, 1]},
    )
    for _arm, (_network, _style, _label) in _arms.items():
        _colour = common.NETWORK_COLOURS[_network]
        draw(_top, phase_c, _arm, _colour, _label, _style)
        _level = curriculum_levels.filter(pl.col("variant") == _arm)
        _bottom.plot(_level["bucket"] / 1e6, _level["level"], _style, color=_colour, label=_label)
    common.percent_axis(_top, "y")
    _top.set_ylim(0, 80)
    _top.set_ylabel("Training win rate\nat the current level")
    _top.legend(loc="upper right")
    _top.set_title("Phase C: curriculum from Easy to Impossible bots")
    _bottom.set_yticks([0, 1, 2, 3], ["Easy", "Medium", "Hard", "Impossible"])
    _bottom.set_ylim(-0.2, 3.2)
    _bottom.set_ylabel("Mean level\nover seeds")
    _bottom.set_xlabel("Training steps (millions)")
    common.save(_fig, "phase_c_learning_curves")
    _fig


@app.cell
def _(common, draw, plt, world):
    _arms = {
        "world_glpe_human": ("glpe", "-", "GLPE, human view"),
        "world_glpe_fair": ("glpe", ":", "GLPE, fair view"),
        "world_mlp_sorted_human": ("mlp_sorted", "--", "MLP sorted, human view"),
    }
    _fig, _ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    for _arm, (_network, _style, _label) in _arms.items():
        draw(_ax, world, _arm, common.NETWORK_COLOURS[_network], _label, _style)
    common.percent_axis(_ax, "y")
    _ax.set_ylim(-0.5, 10)
    _ax.set_xlabel("Training steps on the world map (millions), after Phase C")
    _ax.set_ylabel("Training win rate")
    _ax.legend(loc="upper left")
    _ax.set_title("World map: no agent learns to win there in 1M steps")
    common.save(_fig, "world_learning_curves")
    _fig


if __name__ == "__main__":
    app.run()
