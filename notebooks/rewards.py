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
    # Which part of the reward carries the learning?

    GLPE and the sorted MLP retrained with the tuned settings and only one part of the
    reward: the win reward alone, or the shaping alone (territory potential, kills and
    death penalty), against the full reward of the tuned runs.

    Sources: `results/summary/win_rates.csv` and `results/summary/comparisons.csv` (family
    `reward`), built from `eval_tuned.csv` and `eval_ablations.csv`.
    """)


@app.cell
def _(common):
    win_rates = common.win_rates()
    comparisons = common.comparisons()
    rewards = {
        "tuned": "Full reward",
        "reward_shaping_only": "Shaping only",
        "reward_win_only": "Win only",
    }
    networks = ("glpe", "mlp_sorted")
    return comparisons, networks, rewards, win_rates


@app.cell
def _(common, networks, np, plt, rewards, win_rates):
    _fig, _ax = plt.subplots(figsize=(8, 4.3), constrained_layout=True)
    _x = np.arange(len(rewards))
    _width = 0.36
    for _j, _network in enumerate(networks):
        _colour = common.NETWORK_COLOURS[_network]
        _shift = (_j - 0.5) * _width
        for _i, _prefix in enumerate(rewards):
            _row = common.rate(win_rates, f"{_prefix}_{_network}", "train")
            assert _row is not None
            _ax.bar(
                _x[_i] + _shift,
                100 * _row["win_rate"],
                width=_width - 0.03,
                color=_colour,
                label=common.NETWORK_LABELS[_network] if _i == 0 else None,
            )
            _ax.errorbar(
                _x[_i] + _shift,
                100 * _row["win_rate"],
                yerr=[
                    [100 * (_row["win_rate"] - _row["ci_low"])],
                    [100 * (_row["ci_high"] - _row["win_rate"])],
                ],
                color=common.INK_SECONDARY,
                linewidth=1.2,
            )
            _ax.annotate(
                f"{100 * _row['win_rate']:.1f}%",
                (_x[_i] + _shift, 100 * _row["ci_high"]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=common.INK_SECONDARY,
            )
    _ax.set_xticks(_x, list(rewards.values()))
    _ax.grid(axis="x", visible=False)
    common.percent_axis(_ax, "y")
    _ax.set_ylim(0, 60)
    _ax.set_ylabel("Win rate, train setting")
    _ax.legend(loc="upper right")
    _ax.set_title("Shaping carries the learning: the win reward alone is too sparse")
    common.save(_fig, "rewards")
    _fig


@app.cell
def _(common, comparisons, networks, pl, plt):
    _rows = []
    _labels = []
    _colours = []
    for _network in networks:
        for _reward, _name in (("shaping_only", "shaping only"), ("win_only", "win only")):
            _rows.append(
                comparisons.filter(
                    (pl.col("family") == "reward")
                    & (pl.col("arm_a") == f"reward_{_reward}_{_network}")
                    & (pl.col("condition_a") == "train")
                )
            )
            _labels.append(f"{common.NETWORK_LABELS[_network]}, {_name}")
            _colours.append(common.NETWORK_COLOURS[_network])
    reward_differences = pl.concat(_rows)
    _fig, _ax = plt.subplots(figsize=(8.5, 3.2), constrained_layout=True)
    common.difference_plot(_ax, reward_differences, _labels, _colours)
    _ax.set_title("One reward part minus the full reward, train setting")
    common.save(_fig, "reward_differences")
    _fig
    return (reward_differences,)


@app.cell
def _(reward_differences):
    reward_differences.select("arm_a", "arm_b", "diff", "ci_low", "ci_high", "excludes_zero")


if __name__ == "__main__":
    app.run()
