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
    # How far do the tuned agents generalise?

    The tuned agents trained on `big_plains` with 11 tribes, 4 Medium nations and at most
    16 neighbours in view. They are evaluated on a crowded map (40 tribes), with more
    neighbours in view than in training (only the set encoders can take them), against
    Hard bots, and on two real maps they never saw (Pangaea and Oceania, 20 games per
    checkpoint instead of 200).

    Sources: `results/summary/win_rates.csv`, built from `eval_tuned.csv` and
    `eval_tuned_unseen.csv`.
    """)


@app.cell
def _(common, pl):
    win_rates = common.win_rates()
    conditions = ["train", "crowded", "more_neighbors", "hard", "unseen_pangaea", "unseen_oceania"]
    tuned_arms = [f"tuned_{n}" for n in common.NETWORKS]
    generalisation_table = (
        win_rates.filter(pl.col("arm").is_in(tuned_arms) & pl.col("condition").is_in(conditions))
        .pivot(on="condition", index="arm", values="win_rate")
        .select("arm", *[c for c in conditions])
    )
    generalisation_table
    return conditions, tuned_arms, win_rates


@app.cell
def _(common, conditions, np, plt, tuned_arms, win_rates):
    from itertools import pairwise as _pairwise

    _fig, _ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    _x = np.arange(len(conditions))
    _offsets = np.linspace(-0.2, 0.2, len(tuned_arms))
    for _arm, _offset in zip(tuned_arms, _offsets, strict=True):
        _network = _arm.removeprefix("tuned_")
        _colour = common.NETWORK_COLOURS[_network]
        _points: list[tuple[int, float]] = []
        for _i, _condition in enumerate(conditions):
            _row = common.rate(win_rates, _arm, _condition)
            if _row is None:
                continue
            _points.append((_i, 100 * _row["win_rate"]))
            _ax.plot(
                [_x[_i] + _offset] * 2,
                [100 * _row["ci_low"], 100 * _row["ci_high"]],
                color=_colour,
                linewidth=1.5,
            )
        # Join only neighbouring conditions that both exist, so a missing condition (the MLPs
        # cannot take more neighbours) shows as a gap rather than as a line across it.
        for (_i, _a), (_j, _b) in _pairwise(_points):
            if _j == _i + 1:
                _ax.plot(
                    [_x[_i] + _offset, _x[_j] + _offset],
                    [_a, _b],
                    color=_colour,
                    linewidth=1.2,
                    alpha=0.5,
                )
        _ax.plot(
            [_x[_i] + _offset for _i, _ in _points],
            [_v for _, _v in _points],
            "o",
            color=_colour,
            markersize=7,
            label=common.NETWORK_LABELS[_network],
        )
    _ax.set_xticks(_x, [common.CONDITION_LABELS[c].replace(" (", "\n(") for c in conditions])
    _ax.grid(axis="x", visible=False)
    common.percent_axis(_ax, "y")
    _ax.set_ylim(-1, 62)
    _ax.set_ylabel("Win rate")
    _ax.axvspan(3.5, 5.5, color=common.GRID, alpha=0.45, zorder=0, linewidth=0)
    _ax.text(
        4.5,
        58,
        "Maps never seen in training",
        ha="center",
        fontsize=9.5,
        color=common.INK_SECONDARY,
    )
    _ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    _ax.set_title(
        "Attention and GLPE hold up in crowds and with more neighbours;\n"
        "Hard bots and unseen maps beat every network"
    )
    common.save(_fig, "generalisation")
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## Unseen maps, every arm

    20 games per checkpoint and map (100 per arm), so these rates are coarse.
    """)


@app.cell
def _(pl, win_rates):
    (
        win_rates.filter(pl.col("condition").str.starts_with("unseen_"))
        .pivot(on="condition", index="arm", values="win_rate")
        .sort("arm")
    )


if __name__ == "__main__":
    app.run()
