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
    # Default against tuned settings

    Each network was retrained (5 seeds, 2M steps) with the best settings of its own Optuna
    search. Both versions play the same paired evaluation games in the train setting.

    Sources: `results/summary/win_rates.csv` and `results/summary/comparisons.csv` (family
    `tuning`) for the evaluation, `results/tuning.csv` for the 80 search trials.
    """)


@app.cell
def _(common):
    win_rates = common.win_rates()
    comparisons = common.comparisons()
    tuning = common.pl.read_csv(common.RESULTS / "tuning.csv")
    return comparisons, tuning, win_rates


@app.cell
def _(common, np, plt, win_rates):
    _fig, _ax = plt.subplots(figsize=(9, 4.4), constrained_layout=True)
    _x = np.arange(len(common.NETWORKS))
    _width = 0.36
    for _i, _network in enumerate(common.NETWORKS):
        _colour = common.NETWORK_COLOURS[_network]
        for _arm, _shift, _alpha in (
            (_network, -_width / 2, 0.35),
            (f"tuned_{_network}", _width / 2, 1.0),
        ):
            _row = common.rate(win_rates, _arm, "train")
            assert _row is not None, _arm
            _ax.bar(
                _x[_i] + _shift,
                100 * _row["win_rate"],
                width=_width - 0.03,
                color=_colour,
                alpha=_alpha,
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
                f"{100 * _row['win_rate']:.0f}%",
                (_x[_i] + _shift, 100 * _row["ci_high"]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=common.INK_SECONDARY,
            )
    _ax.set_xticks(_x, [common.NETWORK_LABELS[n].replace(", ", "\n") for n in common.NETWORKS])
    _ax.grid(axis="x", visible=False)
    common.percent_axis(_ax, "y")
    _ax.set_ylim(0, 65)
    _ax.set_ylabel("Win rate, train setting")
    _ax.bar(0, 0, color=common.INK_SECONDARY, alpha=0.35, label="Default settings")
    _ax.bar(0, 0, color=common.INK_SECONDARY, label="Tuned settings")
    _ax.legend(loc="upper right")
    _ax.set_title("Tuning helps attention, GLPE and the shuffled MLP, not DeepSets")
    common.save(_fig, "default_vs_tuned")
    _fig


@app.cell
def _(common, comparisons, pl, plt):
    _rows = []
    for _network in common.NETWORKS:
        _rows.append(
            comparisons.filter(
                (pl.col("family") == "tuning")
                & (pl.col("arm_a") == f"tuned_{_network}")
                & (pl.col("condition_a") == "train")
            )
        )
    tuning_differences = pl.concat(_rows)
    _fig, _ax = plt.subplots(figsize=(8.5, 3.8), constrained_layout=True)
    common.difference_plot(
        _ax,
        tuning_differences,
        [common.NETWORK_LABELS[n] for n in common.NETWORKS],
        [common.NETWORK_COLOURS[n] for n in common.NETWORKS],
    )
    _ax.set_title("Tuned minus default, train setting")
    common.save(_fig, "tuning_differences")
    _fig
    return (tuning_differences,)


@app.cell
def _(tuning_differences):
    tuning_differences.select("arm_a", "arm_b", "diff", "ci_low", "ci_high", "excludes_zero")


@app.cell
def _(mo):
    mo.md("""
    ## The search

    20 trials of 1M steps per network, one training seed per trial. The objective
    (`value`) is the training win rate at the end of the trial; pruned trials stopped
    early and keep their last reported value. The line is the best value so far.
    """)


@app.cell
def _(tuning):
    tuning.group_by("network", "state").len().sort("network", "state")


@app.cell
def _(common, pl, plt, tuning):
    _networks = [n for n in common.NETWORKS if n in tuning["network"].unique().to_list()]
    _fig, _axes = plt.subplots(
        1, len(_networks), figsize=(3.1 * len(_networks), 3.4), sharey=True, constrained_layout=True
    )
    for _ax, _network in zip(_axes, _networks, strict=True):
        _trials = tuning.filter(pl.col("network") == _network).sort("trial")
        _colour = common.NETWORK_COLOURS[_network]
        _complete = _trials.filter(pl.col("state") == "COMPLETE")
        _pruned = _trials.filter(pl.col("state") != "COMPLETE")
        _ax.plot(
            _complete["trial"],
            100 * _complete["value"],
            "o",
            color=_colour,
            markersize=7,
            label="Complete",
        )
        _ax.plot(
            _pruned["trial"],
            100 * _pruned["value"].fill_null(0),
            "x",
            color=common.INK_MUTED,
            markersize=7,
            markeredgewidth=2,
            label="Pruned",
        )
        _best = _trials["value"].fill_null(0).cum_max()
        _ax.step(_trials["trial"], 100 * _best, where="post", color=_colour, linewidth=2)
        _ax.set_title(common.NETWORK_LABELS[_network], fontsize=11)
        _ax.set_xlabel("Trial")
    common.percent_axis(_axes[0], "y")
    _axes[0].set_ylabel("Trial objective\n(training win rate)")
    _axes[-1].legend(loc="upper left")
    _fig.suptitle(
        "Optuna trials over time, best so far as a line", x=0.01, ha="left", fontweight="bold"
    )
    common.save(_fig, "tuning_trials")
    _fig


if __name__ == "__main__":
    app.run()
