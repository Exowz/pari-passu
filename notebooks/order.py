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
    # Does neighbour order matter?

    The shuffle test: every tuned network is evaluated in the setting it was trained in and
    again with its neighbours shuffled at every step. An order-free network must not move;
    an MLP that learned to rely on the sort order should collapse.

    Source: `results/summary/win_rates.csv` and `results/summary/comparisons.csv` (family
    `order`), built from `eval_tuned.csv`. 1,000 games per cell (5 seeds x 200 games), mean
    over seeds with a 75% t-interval.
    """)


@app.cell
def _(common):
    win_rates = common.win_rates()
    comparisons = common.comparisons()
    tuned_arms = [f"tuned_{network}" for network in common.NETWORKS]
    return comparisons, tuned_arms, win_rates


@app.cell
def _(common, pl, tuned_arms, win_rates):
    order_table = (
        win_rates.filter(
            pl.col("arm").is_in(tuned_arms)
            & pl.col("condition").is_in(["train", "shuffled", "arbitrary_order", "sorted_order"])
        )
        .pivot(on="condition", index="arm", values="win_rate")
        .with_columns(
            pl.col("arm")
            .replace_strict({f"tuned_{n}": common.NETWORK_LABELS[n] for n in common.NETWORKS})
            .alias("network")
        )
    )
    order_table


@app.cell
def _(common, np, plt, tuned_arms, win_rates):
    # Slide figure: train setting against shuffled order, one row per tuned network.
    _fig, _ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
    _y = np.arange(len(tuned_arms))[::-1]
    for _i, _arm in enumerate(tuned_arms):
        _colour = common.colour_of(_arm)
        _train = common.rate(win_rates, _arm, "train")
        _shuffled = common.rate(win_rates, _arm, "shuffled")
        assert _train is not None and _shuffled is not None
        _ax.plot(
            [100 * _train["win_rate"], 100 * _shuffled["win_rate"]],
            [_y[_i], _y[_i]],
            color=_colour,
            linewidth=2,
            alpha=0.45,
        )
        for _row, _filled, _offset in ((_train, True, 0.12), (_shuffled, False, -0.12)):
            _ax.plot(
                [100 * _row["ci_low"], 100 * _row["ci_high"]],
                [_y[_i] + _offset] * 2,
                color=_colour,
                linewidth=1.5,
            )
            _ax.plot(
                100 * _row["win_rate"],
                _y[_i] + _offset,
                "o",
                markersize=10,
                markerfacecolor=_colour if _filled else common.SURFACE,
                markeredgecolor=_colour,
                markeredgewidth=2,
            )
        _ax.annotate(
            f"{100 * _train['win_rate']:.1f}% to {100 * _shuffled['win_rate']:.1f}%",
            (max(100 * _train["ci_high"], 100 * _shuffled["ci_high"]), _y[_i]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color=common.INK_SECONDARY,
        )
    _ax.set_yticks(_y, [common.NETWORK_LABELS[a.removeprefix("tuned_")] for a in tuned_arms])
    _ax.grid(axis="y", visible=False)
    _ax.set_xlim(-2, 72)
    common.percent_axis(_ax, "x")
    _ax.set_xlabel("Win rate against Medium bots")
    _ax.plot([], [], "o", color=common.INK_SECONDARY, label="Train setting")
    _ax.plot(
        [],
        [],
        "o",
        markerfacecolor=common.SURFACE,
        markeredgecolor=common.INK_SECONDARY,
        markeredgewidth=2,
        label="Neighbours shuffled",
    )
    _ax.legend(loc="lower right")
    _ax.set_title("Shuffling the neighbours only breaks the MLP that relied on their order")
    _fig.text(
        0.0,
        -0.04,
        "Set encoders and the shuffled MLP train on shuffled order, so their two points are the"
        " same games. order_differences.png shows the fixed orders they never saw.",
        fontsize=8.5,
        color=common.INK_MUTED,
    )
    common.save(_fig, "shuffle_test")
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## Paired differences

    Each checkpoint against itself under every neighbour order it was not trained on, minus
    its train setting. Filled points: the 75% interval excludes zero. The set encoders and
    the shuffled MLP train on shuffled order, so for them the shuffled condition is the same
    games as the train setting (difference exactly 0) and only the fixed orders are shown.
    """)


@app.cell
def _(common, comparisons, pl, plt, tuned_arms):
    _rows = comparisons.filter(
        (pl.col("family") == "order")
        & pl.col("arm_a").is_in(tuned_arms)
        & (pl.col("condition_b") == "train")
    )
    # Only the orders a network never saw in training: the set encoders train on shuffled order,
    # each MLP on its own order, so those contrasts are the same games and exactly zero.
    _training_order = {
        "attention": "shuffled",
        "glpe": "shuffled",
        "deepsets": "shuffled",
        "mlp_sorted": "sorted_order",
        "mlp_shuffled": "shuffled",
        "mlp_arbitrary": "arbitrary_order",
    }
    _ordered = []
    _labels = []
    _colours = []
    for _arm in tuned_arms:
        for _condition in ("shuffled", "arbitrary_order", "sorted_order"):
            if _training_order[_arm.removeprefix("tuned_")] == _condition:
                continue
            _match = _rows.filter((pl.col("arm_a") == _arm) & (pl.col("condition_a") == _condition))
            if _match.is_empty():
                continue
            _ordered.append(_match)
            _labels.append(
                f"{common.NETWORK_SHORT[_arm.removeprefix('tuned_')]}: "
                f"{common.CONDITION_LABELS[_condition].lower()}"
            )
            _colours.append(common.colour_of(_arm))
    order_differences = pl.concat(_ordered)
    _fig, _ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    common.difference_plot(_ax, order_differences, _labels, _colours)
    _ax.set_title("Change when the neighbour order differs from training")
    common.save(_fig, "order_differences")
    _fig
    return (order_differences,)


@app.cell
def _(order_differences):
    order_differences.select("arm_a", "condition_a", "diff", "ci_low", "ci_high", "excludes_zero")


if __name__ == "__main__":
    app.run()
