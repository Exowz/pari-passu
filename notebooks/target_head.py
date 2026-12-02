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
    # Does order-freedom come from the encoder or from the target head?

    Four arms, each under the train setting and with the neighbours shuffled:

    - sorted MLP with its slot head (one output per neighbour position),
    - the same MLP with a pointer head (one score per neighbour, shared weights),
    - GLPE with a slot head, trained on sorted order,
    - GLPE with its pointer head (the tuned baseline).

    Source: `results/summary/win_rates.csv` and `results/summary/comparisons.csv` (families
    `target_head` and `order`), built from `eval_tuned.csv`, `eval_ablations.csv` and
    `eval_head_sorted.csv`.
    """)


@app.cell
def _(common):
    win_rates = common.win_rates()
    comparisons = common.comparisons()
    head_arms = {
        "tuned_mlp_sorted": "MLP encoder\nslot head",
        "ablation_mlp_pointer": "MLP encoder\npointer head",
        "ablation_glpe_slot_sorted": "GLPE encoder\nslot head",
        "tuned_glpe": "GLPE encoder\npointer head",
    }

    def head_colour(arm_name: str) -> str:
        # Colour by encoder, so both MLP arms share the MLP grey and both GLPE arms the orange.
        return common.NETWORK_COLOURS["glpe" if "glpe" in arm_name else "mlp_sorted"]

    return comparisons, head_arms, head_colour, win_rates


@app.cell
def _(common, head_arms, head_colour, np, plt, win_rates):
    _fig, _ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
    _x = np.arange(len(head_arms))
    _width = 0.36
    for _i, _arm in enumerate(head_arms):
        _colour = head_colour(_arm)
        for _condition, _shift, _hatch, _alpha in (
            ("train", -_width / 2, None, 1.0),
            ("shuffled", _width / 2, "////", 0.35),
        ):
            _row = common.rate(win_rates, _arm, _condition)
            assert _row is not None
            _ax.bar(
                _x[_i] + _shift,
                100 * _row["win_rate"],
                width=_width - 0.03,
                color=_colour,
                alpha=_alpha,
                hatch=_hatch,
                edgecolor=_colour,
                linewidth=0,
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
                capsize=0,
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
    _ax.set_xticks(_x, list(head_arms.values()))
    _ax.grid(axis="x", visible=False)
    common.percent_axis(_ax, "y")
    _ax.set_ylim(0, 60)
    _ax.set_ylabel("Win rate against Medium bots")
    _ax.bar(0, 0, color=common.INK_SECONDARY, label="Train setting")
    _ax.bar(
        0,
        0,
        color=common.INK_SECONDARY,
        alpha=0.35,
        hatch="////",
        edgecolor=common.INK_SECONDARY,
        linewidth=0,
        label="Neighbours shuffled",
    )
    _ax.legend(loc="upper left")
    _ax.set_title("Only an order-free encoder with a pointer head survives shuffling")
    common.save(_fig, "target_head")
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## Paired differences

    Top: each ablation minus its tuned baseline in the train setting. Bottom: each arm
    shuffled minus train (the same checkpoint in two conditions).
    """)


@app.cell
def _(common, comparisons, head_arms, head_colour, pl, plt):
    _contrasts = [
        (
            "target_head",
            "ablation_mlp_pointer",
            "tuned_mlp_sorted",
            "train",
            "train",
            "Pointer head minus slot head, MLP",
        ),
        (
            "target_head",
            "ablation_glpe_slot_sorted",
            "tuned_glpe",
            "train",
            "train",
            "Slot head (sorted) minus pointer head, GLPE",
        ),
    ]
    _contrasts += [
        (
            "order",
            _arm,
            _arm,
            "shuffled",
            "train",
            f"{head_arms[_arm].replace(chr(10), ', ')}: shuffled minus train",
        )
        for _arm in head_arms
    ]
    _rows = []
    _labels = []
    _colours = []
    for _family, _a, _b, _ca, _cb, _label in _contrasts:
        _match = comparisons.filter(
            (pl.col("family") == _family)
            & (pl.col("arm_a") == _a)
            & (pl.col("arm_b") == _b)
            & (pl.col("condition_a") == _ca)
            & (pl.col("condition_b") == _cb)
        )
        assert _match.height == 1, (_family, _a, _b, _ca, _cb)
        _rows.append(_match)
        _labels.append(_label)
        _colours.append(head_colour(_a))
    head_differences = pl.concat(_rows)
    _fig, _ax = plt.subplots(figsize=(9, 4.4), constrained_layout=True)
    common.difference_plot(_ax, head_differences, _labels, _colours)
    _ax.set_title("Order-freedom needs both the encoder and the head")
    common.save(_fig, "target_head_differences")
    _fig
    return (head_differences,)


@app.cell
def _(head_differences):
    head_differences.select("family", "arm_a", "arm_b", "condition_a", "diff", "ci_low", "ci_high")


if __name__ == "__main__":
    app.run()
