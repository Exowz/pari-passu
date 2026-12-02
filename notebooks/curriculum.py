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
    # Phase C: does the curriculum agent still need its neighbour order?

    Three curriculum arms (5 seeds, 5M steps, Easy up to Impossible nations): GLPE with the
    human view, GLPE with the fair view, and the sorted MLP with the human view. Each is
    evaluated at every difficulty, then at Medium and Hard with the neighbours in a
    different order from training (GLPE trains on shuffled order, the MLP on sorted order).

    Sources: `results/evaluation_phase_c.csv` and `results/evaluation_phase_c_order.csv`,
    200 games per checkpoint and condition, mean over seeds with a 75% t-interval computed
    here (these files are not in `summary/`).
    """)


@app.cell
def _(common, pl):
    _levels = common.read_games(
        "evaluation_phase_c.csv", ["run_name", "training_seed", "condition", "win"]
    )
    _orders = common.read_games(
        "evaluation_phase_c_order.csv", ["run_name", "training_seed", "condition", "win"]
    )
    # The train-order games at Medium and Hard are the plain `medium` and `hard` conditions.
    _train_order = {
        "curriculum_mlp_sorted_human": "sorted",
        "curriculum_glpe_human": "shuffled",
        "curriculum_glpe_fair": "shuffled",
    }
    phase_c_levels = common.seed_rates(_levels, ["arm", "condition"])
    phase_c_orders = common.seed_rates(
        pl.concat(
            [
                _levels.filter(pl.col("condition").is_in(["medium", "hard"])).with_columns(
                    pl.col("arm").replace_strict(_train_order).alias("order"),
                    pl.col("condition").alias("difficulty"),
                ),
                _orders.with_columns(
                    pl.col("condition").str.extract(r"_(\w+)$").alias("order"),
                    pl.col("condition").str.extract(r"^(\w+?)_").alias("difficulty"),
                ),
            ],
            how="diagonal_relaxed",
        ),
        ["arm", "difficulty", "order"],
    )
    arms = {
        "curriculum_glpe_human": ("glpe", "-", "GLPE, human view"),
        "curriculum_glpe_fair": ("glpe", ":", "GLPE, fair view"),
        "curriculum_mlp_sorted_human": ("mlp_sorted", "--", "MLP sorted, human view"),
    }
    return arms, phase_c_levels, phase_c_orders


@app.cell
def _(phase_c_levels, phase_c_orders):
    phase_c_levels, phase_c_orders


@app.cell
def _(arms, common, np, phase_c_levels, phase_c_orders, pl, plt):
    _fig, (_left, _right) = plt.subplots(
        1, 2, figsize=(12.5, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.25]}
    )
    _difficulties = ["easy", "medium", "hard", "impossible"]
    _x = np.arange(len(_difficulties))
    for _arm, (_network, _style, _label) in arms.items():
        _colour = common.NETWORK_COLOURS[_network]
        _rows = phase_c_levels.filter(pl.col("arm") == _arm)
        _values = [_rows.filter(pl.col("condition") == d).row(0, named=True) for d in _difficulties]
        _left.plot(
            _x,
            [100 * v["mean"] for v in _values],
            _style,
            marker="o",
            color=_colour,
            label=_label,
            markersize=7,
        )
        for _xi, _v in zip(_x, _values, strict=True):
            _left.plot(
                [_xi, _xi], [100 * _v["ci_low"], 100 * _v["ci_high"]], color=_colour, linewidth=1.5
            )
    _left.set_xticks(_x, [d.capitalize() for d in _difficulties])
    _left.grid(axis="x", visible=False)
    common.percent_axis(_left, "y")
    _left.set_ylim(0, 105)
    _left.set_ylabel("Win rate")
    _left.set_xlabel("Nation difficulty")
    _left.legend(loc="upper right")
    _left.set_title("Win rate by difficulty, training order", fontsize=11.5)

    _orders = ["train", "arbitrary", "shuffled"]
    _groups = [(_arm, _difficulty) for _difficulty in ("medium", "hard") for _arm in arms]
    _gx = np.arange(len(_groups))
    _width = 0.26
    for _k, _order in enumerate(_orders):
        for _g, (_arm, _difficulty) in enumerate(_groups):
            _network = arms[_arm][0]
            _colour = common.NETWORK_COLOURS[_network]
            _train_order = "sorted" if _network == "mlp_sorted" else "shuffled"
            _wanted = _train_order if _order == "train" else _order
            if _order == "shuffled" and _train_order == "shuffled":
                continue  # same games as the train order
            _row = phase_c_orders.filter(
                (pl.col("arm") == _arm)
                & (pl.col("difficulty") == _difficulty)
                & (pl.col("order") == _wanted)
            ).row(0, named=True)
            _xi = _gx[_g] + (_k - 1) * _width
            _right.bar(
                _xi,
                100 * _row["mean"],
                width=_width - 0.03,
                color=_colour,
                alpha=(1.0, 0.55, 0.3)[_k],
                hatch=(None, None, "////")[_k],
                edgecolor=_colour,
                linewidth=0,
            )
            _right.plot(
                [_xi, _xi],
                [100 * _row["ci_low"], 100 * _row["ci_high"]],
                color=common.INK_SECONDARY,
                linewidth=1.2,
            )
            if _row["mean"] >= 0.03:
                _right.annotate(
                    f"{100 * _row['mean']:.0f}%",
                    (_xi, 100 * _row["ci_high"]),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.5,
                    color=common.INK_SECONDARY,
                )
    _right.set_xticks(
        _gx,
        [f"{arms[a][2].replace(', ', chr(10))}\n{d.capitalize()}" for a, d in _groups],
        fontsize=8.5,
    )
    _right.grid(axis="x", visible=False)
    common.percent_axis(_right, "y")
    _right.set_ylim(0, 62)
    _right.axvline(2.5, color=common.GRID, linewidth=1)
    _right.bar(0, 0, color=common.INK_SECONDARY, label="Training order")
    _right.bar(0, 0, color=common.INK_SECONDARY, alpha=0.55, label="Arbitrary order")
    _right.bar(
        0,
        0,
        color=common.INK_SECONDARY,
        alpha=0.3,
        hatch="////",
        edgecolor=common.INK_SECONDARY,
        linewidth=0,
        label="Shuffled (MLP only)",
    )
    _right.legend(loc="upper right", fontsize=9)
    _right.set_title("Medium and Hard under other neighbour orders", fontsize=11.5)
    _fig.suptitle(
        "The curriculum MLP's Medium lead comes from the sort order: shuffled, it drops to 4%",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    common.save(_fig, "phase_c_orders")
    _fig


if __name__ == "__main__":
    app.run()
