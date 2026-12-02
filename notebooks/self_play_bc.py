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
    # Do self-play or behaviour cloning beat plain PPO?

    - **Self-play**: GLPE and the sorted MLP, started from their tuned checkpoints, trained
      against frozen copies of themselves, then evaluated against the Medium nations they
      were trained with (`medium_nations`) and head to head (one opponent agent on the map).
    - **Behaviour cloning**: PPO started from a clone of the engine's own nation AI instead
      of from scratch, 2M steps, evaluated on the usual conditions.

    Sources: `results/summary/win_rates.csv`, `results/summary/comparisons.csv` (families
    `self_play` and `bc`) and `results/eval_self_play.csv` for the head-to-head games.
    """)


@app.cell
def _(common):
    win_rates = common.win_rates()
    comparisons = common.comparisons()
    self_play = common.read_games("eval_self_play.csv")
    return comparisons, self_play, win_rates


@app.cell
def _(common, pl, self_play):
    # Head to head: agent 0 is the self-play GLPE; agent 1 is its starting checkpoint or the
    # self-play sorted MLP of the same seed. Games neither agent wins go to the bots.
    _games = self_play.filter(pl.col("condition").str.starts_with("vs_")).with_columns(
        pl.col("condition").str.replace(r"_seed\d+$", "").alias("opponent"),
        (pl.col("agent_0_outcome") == "win").alias("agent_win"),
        (pl.col("agent_1_outcome") == "win").fill_null(False).alias("opponent_win"),
    )
    _agent = common.seed_rates(_games, ["opponent"], "agent_win").rename({"mean": "agent"})
    _opponent = common.seed_rates(_games, ["opponent"], "opponent_win").select(
        "opponent", pl.col("mean").alias("opponent_agent")
    )
    head_to_head = _agent.join(_opponent, on="opponent").with_columns(
        (1 - pl.col("agent") - pl.col("opponent_agent")).alias("bots")
    )
    head_to_head
    return (head_to_head,)


@app.cell
def _(common, head_to_head, np, pl, plt, win_rates):
    _fig, (_left, _middle, _right) = plt.subplots(
        1, 3, figsize=(13, 4.4), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.15]}
    )

    def _bars(axis, pairs, condition, title):
        _x = np.arange(len(pairs))
        _width = 0.36
        for _i, (_network, _arms) in enumerate(pairs.items()):
            _colour = common.NETWORK_COLOURS[_network]
            for _j, (_arm, _alpha) in enumerate(zip(_arms, (1.0, 0.45), strict=True)):
                _row = common.rate(win_rates, _arm, condition)
                assert _row is not None, _arm
                _xi = _x[_i] + (_j - 0.5) * _width
                axis.bar(
                    _xi, 100 * _row["win_rate"], width=_width - 0.03, color=_colour, alpha=_alpha
                )
                axis.errorbar(
                    _xi,
                    100 * _row["win_rate"],
                    yerr=[
                        [100 * (_row["win_rate"] - _row["ci_low"])],
                        [100 * (_row["ci_high"] - _row["win_rate"])],
                    ],
                    color=common.INK_SECONDARY,
                    linewidth=1.2,
                )
                axis.annotate(
                    f"{100 * _row['win_rate']:.1f}%",
                    (_xi, 100 * _row["ci_high"]),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color=common.INK_SECONDARY,
                )
        axis.set_xticks(_x, [common.NETWORK_LABELS[n] for n in pairs])
        axis.grid(axis="x", visible=False)
        axis.set_ylim(0, 60)
        common.percent_axis(axis, "y")
        axis.set_title(title, fontsize=11.5)

    _bars(
        _left,
        {
            "glpe": ("tuned_glpe", "self_play_glpe"),
            "mlp_sorted": ("tuned_mlp_sorted", "self_play_mlp_sorted"),
        },
        "medium_nations",
        "Self-play, against Medium nations",
    )
    _left.set_ylabel("Win rate")
    _left.bar(0, 0, color=common.INK_SECONDARY, label="Tuned PPO")
    _left.bar(0, 0, color=common.INK_SECONDARY, alpha=0.45, label="Self-play")
    _left.legend(loc="upper right")
    _bars(
        _middle,
        {"glpe": ("tuned_glpe", "bc_glpe"), "mlp_sorted": ("tuned_mlp_sorted", "bc_mlp_sorted")},
        "train",
        "Behaviour-cloning start, train setting",
    )
    _middle.bar(0, 0, color=common.INK_SECONDARY, label="Tuned PPO")
    _middle.bar(0, 0, color=common.INK_SECONDARY, alpha=0.45, label="Cloning start")
    _middle.legend(loc="upper right")

    _labels = {
        "vs_starting_glpe": "vs its starting\nGLPE checkpoint",
        "vs_self_play_mlp_sorted": "vs the self-play\nsorted MLP",
    }
    _y = np.arange(len(_labels))[::-1]
    for _i, _opponent in enumerate(_labels):
        _row = head_to_head.filter(pl.col("opponent") == _opponent).row(0, named=True)
        _left_edge = 0.0
        for _part, _colour, _alpha in (
            ("agent", common.NETWORK_COLOURS["glpe"], 1.0),
            ("opponent_agent", common.INK_SECONDARY, 1.0),
            ("bots", common.GRID, 1.0),
        ):
            _value = 100 * _row[_part]
            _right.barh(
                _y[_i],
                _value,
                left=_left_edge,
                color=_colour,
                alpha=_alpha,
                height=0.55,
                edgecolor=common.SURFACE,
                linewidth=2,
            )
            if _value >= 4:
                _right.text(
                    _left_edge + _value / 2,
                    _y[_i],
                    f"{_value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=common.SURFACE if _part != "bots" else common.INK_SECONDARY,
                )
            _left_edge += _value
    _right.set_yticks(_y, list(_labels.values()))
    _right.set_xlim(0, 100)
    common.percent_axis(_right, "x")
    _right.grid(visible=False)
    _right.set_title("Self-play GLPE head to head: who wins the game", fontsize=11.5)
    _right.barh(0, 0, color=common.NETWORK_COLOURS["glpe"], label="Self-play GLPE")
    _right.barh(0, 0, color=common.INK_SECONDARY, label="Other agent")
    _right.barh(0, 0, color=common.GRID, label="A bot")
    _right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    _fig.suptitle(
        "Neither self-play nor a cloned start improves on tuned PPO",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    common.save(_fig, "self_play_bc")
    _fig


@app.cell
def _(common, comparisons, pl, plt):
    _rows = comparisons.filter(
        (pl.col("family") == "self_play")
        | ((pl.col("family") == "bc") & pl.col("condition_a").is_in(["train", "hard"]))
    ).sort("family", "arm_a", "condition_a", descending=[True, False, True])
    _labels = [
        f"{'Self-play' if r['family'] == 'self_play' else 'Cloning start'} "
        f"{common.NETWORK_SHORT[common.network_of(r['arm_a']) or 'glpe']}, "
        f"{common.CONDITION_LABELS[r['condition_a']].lower()}"
        for r in _rows.iter_rows(named=True)
    ]
    _colours = [common.colour_of(a) for a in _rows["arm_a"]]
    _fig, _ax = plt.subplots(figsize=(8.5, 3.8), constrained_layout=True)
    common.difference_plot(_ax, _rows, _labels, _colours)
    _ax.set_title("Self-play or cloning start minus tuned PPO")
    common.save(_fig, "self_play_bc_differences")
    _fig


if __name__ == "__main__":
    app.run()
