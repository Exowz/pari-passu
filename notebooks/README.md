# Analysis notebooks

marimo notebooks, one per question. They read the committed files in `results/` with Polars,
draw the slide figures with Matplotlib and save them to `results/figures/` as PNG. Nothing here
trains or evaluates an agent.

```bash
uv run marimo edit notebooks              # open them
uv run python notebooks/order.py          # or run one as a script: it writes its figures
```

`common.py` is not a notebook: it holds the paths, the colours (order-free networks in colour,
MLPs in greys), the 75% t-interval over seeds (t = 1.3444 for 5 seeds) and the plotting helpers
every notebook shares.

## Notebooks and figures

| Notebook | Question | Figures | Data |
| --- | --- | --- | --- |
| `order.py` | Does neighbour order matter? | `shuffle_test`, `order_differences` | `summary/win_rates.csv`, `summary/comparisons.csv` |
| `target_head.py` | Encoder or target head? | `target_head`, `target_head_differences` | same |
| `tuning.py` | Default against tuned settings, and the search | `default_vs_tuned`, `tuning_differences`, `tuning_trials` | same, `tuning.csv` |
| `rewards.py` | Which reward part carries the learning? | `rewards`, `reward_differences` | same |
| `self_play_bc.py` | Self-play and a cloned start against tuned PPO | `self_play_bc`, `self_play_bc_differences` | same, `eval_self_play.csv` |
| `generalisation.py` | Crowds, more neighbours, Hard bots, unseen maps | `generalisation` | `summary/win_rates.csv` |
| `learning_curves.py` | Learning curves with 75% bands | `phase_a_learning_curves`, `phase_b_learning_curves`, `phase_c_learning_curves`, `world_learning_curves` | `*_curves.csv`, `training_games.parquet` |
| `curriculum.py` | Phase C by difficulty and under other orders | `phase_c_orders` | `evaluation_phase_c*.csv` |
| `economics_of_war.py` | Economy against military as agents improve | `economics_action_mix`, `economics_over_training`, `economics_winners_losers`, `economics_runs`, `economics_world_nukes` | `training_games.parquet`, `evaluation_world_c.csv` |
| `replays.py` | Which games to replay | none (see `results/videos/`) | `evaluation_results.csv`, `agents/agents.csv` |

Win rates and paired differences come from `results/summary/` as they are; only the Phase C
files, the head-to-head self-play games and the training games are summarised here, with the
same 75% t-interval over the 5 training seeds.

## Economics of war: what the training games show

All from `training_games.parquet`, counts per 100 agent decisions so that longer games do not
count as more effort.

- **Missile silos and factories are almost never built on `big_plains`**: silos in fewer than 0.01%
  of Phase A games, factories in 4%. The economy is cities, the military side is defence posts,
  attacks and troops.
- **As the set encoders improve they trade defence posts for cities and send more troops.**
  From the first to the last 200k steps of Phase A, GLPE goes from 0.08 to 0.67 cities and
  factories per 100 decisions, from 1.72 to 0.78 defence posts and from 10.8k to 22.7k troops
  sent per decision. The sorted MLP follows the same path (0.60 cities, 1.05 defence posts,
  22.4k troops at the end). The two weak MLPs (arbitrary and shuffled order) keep building
  defence posts (1.90 and 1.66) and send about 13k troops per decision.
- **Won games are more aggressive, not more economic.** In the last 400k steps of Phase A, for
  each of attention, GLPE, DeepSets and the sorted MLP, won games have the same rate of cities
  as lost games (GLPE 0.68 in both), fewer defence posts on average (GLPE 0.50 against 0.90;
  the intervals overlap for attention) and more troops sent per decision (GLPE 27.8k against
  19.8k, all four networks clearly).
- **Across the 30 Phase A runs**, the win rate of the last 400k steps correlates with cities
  per 100 decisions (r = +0.89), troops sent per decision (r = +0.90) and, negatively, with
  defence posts (r = -0.87). Much of that comes from the gap between the strong networks and
  the two weak MLPs, and it is an association, not a causal effect.
- **World map** (`evaluation_world_c.csv`, `world_medium` only): GLPE with the human view is
  nuked in 116 of its 500 games and builds a SAM launcher in 22% of those (25 games, 22 of
  them from seeds 1 and 2; 18% averaged over the seeds). GLPE with the fair view never does
  (0 of 47) and the sorted MLP with the human view does in 5% (4 of 81). The four world
  conditions are not pooled: for the GLPE arms `world_medium_shuffled` repeats
  `world_medium` game for game.

## Replay videos

`results/videos/` holds three games played by the best Phase A GLPE and sorted MLP checkpoints
on the same engine seeds, chosen in `replays.py`. Record with `scripts/record_replays.py` and
render with `scripts/render_replay.py` (GIF through Pillow, MP4 if ffmpeg is installed).
