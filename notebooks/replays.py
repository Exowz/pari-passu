# pyright: reportUnusedExpression=false
# marimo shows the last expression of a cell, so a bare name there is the cell's output.

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import common
    import marimo as mo
    import polars as pl

    return common, mo, pl


@app.cell
def _(mo):
    mo.md("""
    # Picking games to replay

    `scripts/record_replays.py` replays game `n` of an agent with the engine seed of row
    `game_index == n` of the evaluation CSVs, so interesting games are picked here first,
    then recorded for two agents on the same index.

    The agents are the best Phase A checkpoints in `results/agents/` (`agents.csv` gives
    their run and SHA-256). Their train-setting games are in `evaluation_results.csv`.
    """)


@app.cell
def _(common, pl):
    agents = pl.read_csv(common.RESULTS / "agents" / "agents.csv")
    _games = pl.read_csv(
        common.RESULTS / "evaluation_results.csv",
        columns=[
            "checkpoint_sha256",
            "condition",
            "game_index",
            "win",
            "peak_territory_share",
            "final_territory_share",
            "ticks_survived",
        ],
    ).filter(pl.col("condition") == "train")
    agent_games = _games.join(
        agents.select("sha256", "variant"), left_on="checkpoint_sha256", right_on="sha256"
    ).drop("checkpoint_sha256", "condition")
    agents.select("agent", "run_name", "train_win_rate")
    return (agent_games,)


@app.cell
def _(agent_games, pl):
    paired = agent_games.filter(pl.col("variant").is_in(["glpe", "mlp_sorted"])).pivot(
        on="variant",
        index="game_index",
        values=["win", "peak_territory_share", "final_territory_share", "ticks_survived"],
    )
    candidates = {
        # GLPE wins quickly where the sorted MLP loses.
        "glpe_wins_mlp_loses": paired.filter(pl.col("win_glpe") & ~pl.col("win_mlp_sorted")).sort(
            "ticks_survived_glpe"
        ),
        # GLPE holds most of the map but runs out of time (a close loss).
        "glpe_close_loss": paired.filter(
            ~pl.col("win_glpe") & (pl.col("ticks_survived_glpe") >= 6000)
        ).sort("peak_territory_share_glpe", descending=True),
        # A big swing: GLPE peaks high then is wiped out, while the MLP wins.
        "glpe_swing_mlp_wins": paired.filter(
            ~pl.col("win_glpe")
            & pl.col("win_mlp_sorted")
            & (pl.col("final_territory_share_glpe") == 0)
        ).sort("peak_territory_share_glpe", descending=True),
    }
    {name: frame.head(5) for name, frame in candidates.items()}


@app.cell
def _(mo):
    mo.md("""
    ## The games in `results/videos/`

    | Game | GLPE | Sorted MLP | Why |
    | --- | --- | --- | --- |
    | 27 | wins at tick 1,420 | eliminated at tick 1,607 | fastest GLPE win the MLP loses |
    | 55 | 72% of the land at its peak, time limit | eliminated at tick 1,261 | close loss |
    | 149 | 70% of the land, then eliminated at tick 2,755 | wins at tick 2,610 | big swing |

    Each replay reproduced the outcome and length of its evaluation row. Commands:

    ```bash
    uv run python scripts/record_replays.py results/agents/glpe.pt --games 27 55 149
    uv run python scripts/record_replays.py results/agents/mlp_sorted.pt --games 27 55 149
    uv run python scripts/render_replay.py replays/glpe/game-027.jsonl \\
        replays/mlp_sorted/game-027.jsonl --titles GLPE "MLP, sorted order" \\
        --out results/videos/game_027_glpe_vs_mlp_sorted.gif
    ```

    Game 55 runs to the 6,000-tick limit, so it is rendered with `--every 3` (one snapshot in
    three) to keep the GIF under 3 MB.
    """)


if __name__ == "__main__":
    app.run()
