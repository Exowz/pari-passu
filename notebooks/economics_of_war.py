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
    # Economics of war

    How does an agent split its effort between economy and military as it gets better, and
    does that differ by network?

    **Data.** `results/training_games.parquet`: one row per training game of Phases A, B
    and C (941,576 games), with the training step, the outcome, the actions the agent took
    (`actionCounts_*`), the buildings that were actually built (`successfulBuildCounts_*`),
    the troops it sent (`totalTroopsSent`) and its gold at the end (`finalGold`). A missing
    count means zero. These are training games: the stochastic policy on training seeds,
    not the paired evaluation games.

    **Economy** is cities and factories built and gold kept; **military** is attacks,
    troops sent, defence posts and missile silos. Counts are divided by the number of agent
    decisions in the game (one decision every 10 ticks), so a longer game does not count
    as more effort. Intervals are 75% t-intervals over the 5 training seeds.

    The last section uses `results/evaluation_world_c.csv` for nukes and defences on the
    real world map, the only map where nations build silos and SAM launchers.
    """)


@app.cell
def _(common, pl):
    _counts = [
        "actionCounts_attack",
        "actionCounts_retreat",
        "actionCounts_noop",
        "actionCounts_build",
        "actionCounts_upgrade",
        "actionCounts_delete_unit",
        "successfulBuildCounts_city",
        "successfulBuildCounts_factory",
        "successfulBuildCounts_defense_post",
        "successfulBuildCounts_missile_silo",
    ]
    games = (
        pl.scan_parquet(common.RESULTS / "training_games.parquet")
        .with_columns(pl.col(_counts).fill_null(0))
        .with_columns(
            pl.sum_horizontal([c for c in _counts if c.startswith("action")]).alias("decisions"),
            (pl.col("successfulBuildCounts_city") + pl.col("successfulBuildCounts_factory")).alias(
                "economic_builds"
            ),
            (
                pl.col("successfulBuildCounts_defense_post")
                + pl.col("successfulBuildCounts_missile_silo")
            ).alias("military_builds"),
            (pl.col("actionCounts_build") + pl.col("actionCounts_upgrade")).alias("build_actions"),
        )
        .with_columns(
            (100 * pl.col("economic_builds") / pl.col("decisions")).alias("economic_per_100"),
            (100 * pl.col("military_builds") / pl.col("decisions")).alias("military_per_100"),
            (pl.col("totalTroopsSent") / pl.col("decisions") / 1000).alias("troops_k_per_decision"),
            (pl.col("finalGold") / 1000).alias("gold_k"),
            (pl.col("actionCounts_attack") / pl.col("decisions")).alias("attack_share"),
            (pl.col("actionCounts_retreat") / pl.col("decisions")).alias("retreat_share"),
            (pl.col("build_actions") / pl.col("decisions")).alias("build_share"),
            (pl.col("actionCounts_noop") / pl.col("decisions")).alias("noop_share"),
            # 200k-step buckets; the few games past 2M steps join the last bucket.
            ((pl.col("steps") - 1) // 200_000 * 200_000 + 200_000)
            .clip(upper_bound=2_000_000)
            .alias("bucket"),
        )
        .filter(pl.col("decisions") > 0)
        .collect()
    )
    phase_a = games.filter(pl.col("phase") == "phase_a")
    return games, phase_a


@app.cell
def _(games, pl):
    # What gets built at all: silos and factories are almost absent on big_plains.
    games.group_by("phase").agg(
        pl.len().alias("games"),
        *[
            (pl.col(f"successfulBuildCounts_{b}") > 0).mean().alias(f"share_with_{b}")
            for b in ("city", "factory", "defense_post", "missile_silo")
        ],
    ).sort("phase")


@app.cell
def _(mo):
    mo.md("""
    ## 1. The action mix over training (Phase A)

    Share of the agent's decisions by type, per 200k-step bucket, pooled over the 5 seeds.
    Building and upgrading are the economic actions (a build can also be a defence post or a
    silo, see section 2 for what was actually built).
    """)


@app.cell
def _(common, np, phase_a, pl, plt):
    _parts = {
        "attack_share": ("Attack", "#e34948"),
        "retreat_share": ("Retreat", "#eda100"),
        "build_share": ("Build or upgrade", "#1baf7a"),
        "delete_share": ("Delete a unit", "#6250d6"),
        "noop_share": ("Wait", "#d6d4cd"),
    }
    _mix = (
        phase_a.group_by("variant", "bucket")
        .agg(
            pl.col("decisions").sum().alias("n"),
            pl.col("actionCounts_attack").sum().alias("attack_share"),
            pl.col("actionCounts_retreat").sum().alias("retreat_share"),
            pl.col("build_actions").sum().alias("build_share"),
            pl.col("actionCounts_delete_unit").sum().alias("delete_share"),
            pl.col("actionCounts_noop").sum().alias("noop_share"),
        )
        .with_columns([(pl.col(c) / pl.col("n")).alias(c) for c in _parts])
        .sort("variant", "bucket")
    )
    _fig, _axes = plt.subplots(
        2, 3, figsize=(12, 6), sharex=True, sharey=True, constrained_layout=True
    )
    for _ax, _network in zip(_axes.flat, common.NETWORKS, strict=True):
        _rows = _mix.filter(pl.col("variant") == _network)
        _x = _rows["bucket"].to_numpy() / 1e6
        _stack = np.vstack([100 * _rows[c].to_numpy() for c in _parts])
        _ax.stackplot(
            _x,
            _stack,
            colors=[v[1] for v in _parts.values()],
            labels=[v[0] for v in _parts.values()],
            edgecolor=common.SURFACE,
            linewidth=0.8,
        )
        _ax.set_title(
            common.NETWORK_LABELS[_network], fontsize=11, color=common.NETWORK_COLOURS[_network]
        )
        _ax.set_ylim(0, 100)
        _ax.set_xlim(_x.min(), _x.max())
        _ax.grid(visible=False)
    for _ax in _axes[:, 0]:
        common.percent_axis(_ax, "y")
        _ax.set_ylabel("Share of decisions")
    for _ax in _axes[1]:
        _ax.set_xlabel("Training steps (millions)")
    _handles, _labels = _axes[0, 0].get_legend_handles_labels()
    _fig.legend(_handles[::-1], _labels[::-1], loc="outside right center")
    _fig.suptitle(
        "What the agents spend their decisions on, Phase A",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    common.save(_fig, "economics_action_mix")
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## 2. Economy and military effort as the agents improve (Phase A)

    Per 200k-step bucket: cities and factories built, defence posts and silos built (both
    per 100 decisions), troops sent per decision and gold at the end of the game. Mean over
    seeds of the per-seed game means, 75% band.
    """)


@app.cell
def _(common, phase_a, pl, plt):
    _metrics = {
        "economic_per_100": "Cities and factories\nper 100 decisions",
        "military_per_100": "Defence posts and silos\nper 100 decisions",
        "troops_k_per_decision": "Troops sent per decision\n(thousands)",
        "gold_k": "Gold at the end of the game\n(thousands)",
    }
    _fig, _axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, constrained_layout=True)
    for _ax, (_metric, _label) in zip(_axes.flat, _metrics.items(), strict=True):
        _rates = common.seed_rates(phase_a, ["variant", "bucket"], _metric)
        for _network in common.NETWORKS:
            _rows = _rates.filter(pl.col("variant") == _network).sort("bucket")
            _x = _rows["bucket"].to_numpy() / 1e6
            _colour = common.NETWORK_COLOURS[_network]
            _ax.plot(
                _x,
                _rows["mean"],
                "--" if _network.startswith("mlp") else "-",
                color=_colour,
                label=common.NETWORK_LABELS[_network],
            )
            _ax.fill_between(
                _x, _rows["ci_low"], _rows["ci_high"], color=_colour, alpha=0.12, linewidth=0
            )
        _ax.set_ylabel(_label)
        _ax.set_ylim(bottom=0)
    for _ax in _axes[1]:
        _ax.set_xlabel("Training steps (millions)")
    _axes[0, 0].legend(loc="upper left", fontsize=9)
    _fig.suptitle(
        "As they improve, the set encoders trade defence posts for cities and send more troops",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    common.save(_fig, "economics_over_training")
    _fig


@app.cell
def _(mo):
    mo.md("""
    ## 3. Winners against losers, end of Phase A

    Games of the last 400k steps (1.6M to 2M) of the networks that win often enough to
    compare. Per seed, the mean over won games and over lost games; then the mean over
    seeds. Won games last longer, which is why everything is per decision.
    """)


@app.cell
def _(common, np, phase_a, pl, plt):
    _late = phase_a.filter(pl.col("steps") > 1_600_000)
    _networks = ("attention", "glpe", "deepsets", "mlp_sorted")
    _metrics = {
        "economic_per_100": "Cities and factories\nper 100 decisions",
        "military_per_100": "Defence posts\nper 100 decisions",
        "troops_k_per_decision": "Troops sent per decision\n(thousands)",
        "gold_k": "Final gold (thousands)",
    }
    winners_losers = pl.concat(
        [
            common.seed_rates(
                _late.filter(pl.col("variant").is_in(_networks)), ["variant", "win"], _metric
            ).with_columns(pl.lit(_metric).alias("metric"))
            for _metric in _metrics
        ]
    )
    _fig, _axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    _x = np.arange(len(_networks))
    for _ax, (_metric, _label) in zip(_axes, _metrics.items(), strict=True):
        for _won, _shift, _alpha in ((False, -0.19, 0.4), (True, 0.19, 1.0)):
            _rows = winners_losers.filter((pl.col("metric") == _metric) & (pl.col("win") == _won))
            for _i, _network in enumerate(_networks):
                _row = _rows.filter(pl.col("variant") == _network).row(0, named=True)
                _colour = common.NETWORK_COLOURS[_network]
                _ax.bar(_x[_i] + _shift, _row["mean"], width=0.35, color=_colour, alpha=_alpha)
                _ax.plot(
                    [_x[_i] + _shift] * 2,
                    [_row["ci_low"], _row["ci_high"]],
                    color=common.INK_SECONDARY,
                    linewidth=1.2,
                )
        _ax.set_xticks(_x, [common.NETWORK_SHORT[n] for n in _networks], fontsize=9)
        _ax.grid(axis="x", visible=False)
        _ax.set_title(_label, fontsize=10.5)
    _axes[0].bar(0, 0, color=common.INK_SECONDARY, alpha=0.4, label="Lost games")
    _axes[0].bar(0, 0, color=common.INK_SECONDARY, label="Won games")
    _axes[0].legend(loc="upper left", fontsize=9)
    _fig.suptitle(
        "Won games: more troops sent, fewer defence posts, the same rate of cities",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    common.save(_fig, "economics_winners_losers")
    _fig
    return (winners_losers,)


@app.cell
def _(pl, winners_losers):
    winners_losers.select(
        "metric", "variant", "win", "seeds", "games", "mean", "ci_low", "ci_high"
    ).sort("metric", "variant", pl.col("win"))


@app.cell
def _(mo):
    mo.md("""
    ## 4. Does the economic share predict the win rate across runs?

    One point per Phase A run (30 runs): the economic and military intensity of its games
    in the last 400k steps against its win rate over the same games. A run-level
    association, not a causal effect: better policies both win more and build more, and
    much of the correlation comes from the gap between network families (the weak MLPs sit
    together in the bottom left).
    """)


@app.cell
def _(common, np, phase_a, pl, plt):
    run_profiles = (
        phase_a.filter(pl.col("steps") > 1_600_000)
        .group_by("run_name", "variant")
        .agg(
            pl.col("win").mean().alias("win_rate"),
            pl.col("economic_per_100").mean(),
            pl.col("military_per_100").mean(),
            pl.col("troops_k_per_decision").mean(),
        )
        .sort("run_name")
    )
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, constrained_layout=True)
    _labels = {
        "economic_per_100": "Cities and factories per 100 decisions",
        "military_per_100": "Defence posts per 100 decisions",
        "troops_k_per_decision": "Troops sent per decision (thousands)",
    }
    for _ax, (_metric, _label) in zip(_axes, _labels.items(), strict=True):
        for _network in common.NETWORKS:
            _rows = run_profiles.filter(pl.col("variant") == _network)
            _ax.scatter(
                _rows[_metric],
                100 * _rows["win_rate"],
                s=55,
                color=common.NETWORK_COLOURS[_network],
                edgecolor=common.SURFACE,
                linewidth=1.5,
                label=common.NETWORK_LABELS[_network],
            )
        _r = np.corrcoef(run_profiles[_metric].to_numpy(), run_profiles["win_rate"].to_numpy())[
            0, 1
        ]
        _ax.set_xlabel(_label)
        _ax.set_title(f"Pearson r = {_r:+.2f} over 30 runs", fontsize=10.5)
    common.percent_axis(_axes[0], "y")
    _axes[0].set_ylabel("Training win rate, last 400k steps")
    _axes[-1].legend(loc="upper left", fontsize=8.5)
    _fig.suptitle(
        "Across runs, winning goes with more cities, more troops and fewer defence posts",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=13,
    )
    common.save(_fig, "economics_runs")
    _fig
    return (run_profiles,)


@app.cell
def _(np, run_profiles):
    {
        _metric: float(np.corrcoef(run_profiles[_metric], run_profiles["win_rate"])[0, 1])
        for _metric in ("economic_per_100", "military_per_100", "troops_k_per_decision")
    }


@app.cell
def _(mo):
    mo.md("""
    ## 5. Harder opponents (Phase C curriculum)

    The same measures per curriculum level, over every game each arm played at that level.
    """)


@app.cell
def _(common, games, pl):
    _phase_c = games.filter(pl.col("phase") == "phase_c_train")
    curriculum_profile = pl.concat(
        [
            common.seed_rates(_phase_c, ["variant", "difficulty"], _metric).with_columns(
                pl.lit(_metric).alias("metric")
            )
            for _metric in (
                "win",
                "economic_per_100",
                "military_per_100",
                "troops_k_per_decision",
                "gold_k",
            )
        ]
    )
    curriculum_profile.pivot(on="metric", index=["variant", "difficulty"], values="mean").sort(
        "variant",
        pl.col("difficulty").replace_strict(
            {"Easy": 0, "Medium": 1, "Hard": 2, "Impossible": 3}, return_dtype=pl.Int64
        ),
    )


@app.cell
def _(mo):
    mo.md("""
    ## 6. Nukes and defences on the world map

    `evaluation_world_c.csv`: the Phase C arms after 1M more steps on the world map, 500
    games per arm and condition (5 seeds x 100). No agent wins there. Only the human view
    shows incoming nukes and silos.

    The four conditions must not be pooled: for the GLPE arms, which train on shuffled
    order, `world_medium_shuffled` repeats `world_medium` game for game, so pooling would
    count those games twice. The figure uses `world_medium`, the setup the agents trained
    in, and gives the share pooled over its 500 games with the counts on each bar; the
    tables below add the mean over seeds and the other conditions.
    """)


@app.cell
def _(common, pl):
    world = common.read_games("evaluation_world_c.csv").with_columns(
        (pl.col("max_inbound_nukes") > 0).alias("nuked"),
        (pl.col("silos_built") > 0).alias("built_silo"),
        (pl.col("sam_launchers_built") > 0).alias("built_sam"),
    )
    # Which arms replay world_medium exactly under world_medium_shuffled.
    _key = ["checkpoint_sha256", "game_index"]
    _columns = ["peak_territory_share", "max_inbound_nukes", "sam_launchers_built", "silos_built"]
    duplicate_shuffled = {
        _arm: world.filter((pl.col("arm") == _arm) & (pl.col("condition") == "world_medium"))
        .sort(_key)
        .select(_columns)
        .equals(
            world.filter((pl.col("arm") == _arm) & (pl.col("condition") == "world_medium_shuffled"))
            .sort(_key)
            .select(_columns)
        )
        for _arm in sorted(world["arm"].unique().to_list())
    }
    world_counts = (
        world.group_by("arm", "condition")
        .agg(
            pl.len().alias("games"),
            pl.col("nuked").sum().alias("nuked_games"),
            pl.col("built_silo").sum().alias("silo_games"),
            pl.col("built_sam").filter(pl.col("nuked")).sum().alias("sam_after_nuke"),
        )
        .with_columns(
            (pl.col("nuked_games") / pl.col("games")).alias("nuked"),
            (pl.col("silo_games") / pl.col("games")).alias("built_silo"),
            (pl.col("sam_after_nuke") / pl.col("nuked_games")).alias("sam_if_nuked"),
        )
        .sort("arm", "condition")
    )
    duplicate_shuffled
    return world, world_counts


@app.cell
def _(world_counts):
    # Every condition; world_medium_shuffled is a copy of world_medium for the GLPE arms.
    world_counts


@app.cell
def _(common, pl, world):
    # Mean over seeds of each seed's share in world_medium. A seed with few nuked games weighs
    # as much as the others, so this can differ from the pooled share.
    _medium = world.filter(pl.col("condition") == "world_medium")
    pl.concat(
        [
            common.seed_rates(_medium, ["arm"], "nuked").with_columns(
                pl.lit("nuked").alias("metric")
            ),
            common.seed_rates(_medium, ["arm"], "built_silo").with_columns(
                pl.lit("built_silo").alias("metric")
            ),
            common.seed_rates(_medium.filter(pl.col("nuked")), ["arm"], "built_sam").with_columns(
                pl.lit("sam_if_nuked").alias("metric")
            ),
        ]
    ).sort("metric", "arm")


@app.cell
def _(common, np, pl, plt, world_counts):
    _medium = world_counts.filter(pl.col("condition") == "world_medium")
    _arms = {
        "world_glpe_human": ("glpe", 1.0, "GLPE, human view"),
        "world_glpe_fair": ("glpe", 0.45, "GLPE, fair view"),
        "world_mlp_sorted_human": ("mlp_sorted", 1.0, "MLP sorted, human view"),
    }
    _metrics = {
        "nuked": ("nuked_games", "games", "Games where it is nuked"),
        "built_silo": ("silo_games", "games", "Games where it builds a silo"),
        "sam_if_nuked": (
            "sam_after_nuke",
            "nuked_games",
            "Nuked games where it\nbuilds a SAM launcher",
        ),
    }
    _fig, _ax = plt.subplots(figsize=(10, 4.3), constrained_layout=True)
    _x = np.arange(len(_metrics))
    _width = 0.26
    for _k, (_arm, (_network, _alpha, _label)) in enumerate(_arms.items()):
        _colour = common.NETWORK_COLOURS[_network]
        _row = _medium.filter(pl.col("arm") == _arm).row(0, named=True)
        for _i, (_metric, (_count, _total, _)) in enumerate(_metrics.items()):
            _xi = _x[_i] + (_k - 1) * _width
            _ax.bar(
                _xi,
                100 * _row[_metric],
                width=_width - 0.03,
                color=_colour,
                alpha=_alpha,
                label=_label if _i == 0 else None,
            )
            _ax.annotate(
                f"{100 * _row[_metric]:.0f}%\n{_row[_count]}/{_row[_total]}",
                (_xi, 100 * _row[_metric]),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                color=common.INK_SECONDARY,
            )
    _ax.set_xticks(_x, [v[2] for v in _metrics.values()])
    _ax.grid(axis="x", visible=False)
    common.percent_axis(_ax, "y")
    _ax.set_ylim(0, 30)
    _ax.set_ylabel("Share of games, world_medium")
    _ax.legend(loc="upper center")
    _ax.set_title(
        "World map: GLPE with the human view is the arm that answers nukes with SAM launchers"
    )
    _fig.text(
        0.0,
        -0.04,
        "world_medium only, 500 games per arm, pooled over seeds. Mean over seeds for the SAM"
        " share of GLPE with the human view: 18%, mostly from two seeds.",
        fontsize=8.5,
        color=common.INK_MUTED,
    )
    common.save(_fig, "economics_world_nukes")
    _fig


if __name__ == "__main__":
    app.run()
