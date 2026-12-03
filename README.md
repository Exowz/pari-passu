<div align="center">

# Pari Passu

### _Order-free reinforcement learning agents for a real strategy game_

<p><em>Does our agent care in which order it sees its neighbours?</em></p>

![Status](https://img.shields.io/badge/status-complete-success?style=flat)
![Version](https://img.shields.io/badge/version-1.0.0-blue?style=flat)
![License](https://img.shields.io/badge/license-AGPL--3.0-brightgreen?style=flat)
![School](https://img.shields.io/badge/Albert_School_%C3%97_Mines_Paris_--_PSL-MSc_Data_%26_AI-2F6B4F?style=flat)

<p><em>Built with the tools and technologies:</em></p>

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-0081A5?style=flat)
![Node.js](https://img.shields.io/badge/Node.js-26-5FA04E?style=flat&logo=node.js&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-engine_bridge-3178C6?style=flat&logo=typescript&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-2.14-E92063?style=flat&logo=pydantic&logoColor=white)

![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2?style=flat&logo=mlflow&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-5.1-4B8BBE?style=flat)
![Polars](https://img.shields.io/badge/Polars-2.2-CD792C?style=flat&logo=polars&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-2.0-FFF000?style=flat&logo=duckdb&logoColor=black)
![marimo](https://img.shields.io/badge/marimo-0.26-1C7ED6?style=flat)
![uv](https://img.shields.io/badge/uv-Ruff_%C2%B7_pytest-DE5FE9?style=flat&logo=uv&logoColor=white)

---

### 🎓 Reinforcement Learning project 2026

**Albert School × Mines Paris - PSL** | MSc Data & AI

**[🎞️ Slides](https://exowz.github.io/pari-passu/) · [📊 Results](#results) · [🏗️ Architecture](#architecture)**

</div>

---

## Table of contents

- [Project goal](#project-goal)
- [Results](#results)
- [Method](#method)
  - [1. The game and what the agent sees](#1-the-game-and-what-the-agent-sees)
  - [2. Order-sensitive and order-free networks](#2-order-sensitive-and-order-free-networks)
  - [3. PPO, written from scratch](#3-ppo-written-from-scratch)
  - [4. Reward](#4-reward)
  - [5. A fair comparison](#5-a-fair-comparison)
  - [6. Paired evaluation](#6-paired-evaluation)
  - [7. Economics of war](#7-economics-of-war)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Installation and usage](#installation-and-usage)
- [Technical decisions](#technical-decisions)
- [Team](#team)
- [Credits and licence](#credits-and-licence)

---

## Project goal

Pari Passu trains its own **PPO agent to play [OpenFront](https://openfront.io/)**, a real-time multiplayer war for territory, through the game's **real headless engine**, offline, against the engine's built-in bots.

Each step the agent chooses whom to attack among its neighbours. The game hands those neighbours over as a **list**, and a list has a first place. The usual workaround is to sort it (land neighbours first, then by size) and feed it to an ordinary network, which then has separate weights for every slot. One neighbour growing a little can reorder three slots while nothing changes on the board.

The project asks one question: **does building order-independence into the policy beat the sorting workaround**, in learning speed, final strength, and generalisation to new maps and more neighbours?

- **Order-sensitive**: a multilayer perceptron, trained on sorted, arbitrary and shuffled lists.
- **Order-free**: DeepSets, GLPE and self-attention encoders with a **pointer target head**, all permutation equivariant by construction and checked by unit tests.

> In finance, *pari passu* means creditors rank equally: nobody is paid first because of where they stand in the line. Here, no neighbour gets priority because it comes first in the list.

---

## Results

All numbers come from `results/summary/`. Each network plays **1,000 paired games** against the Medium bots (5 training seeds × 200 games), on the **same engine seeds**, so the comparisons are game by game. Intervals are **75% Student t-intervals over the five training seeds**.

### Win rate under each neighbour order

| Network | Order it trained on | Every network sorted | Every network shuffled |
| --- | ---: | ---: | ---: |
| Attention | **52.2%** | 47.2% | 52.2% |
| GLPE | **45.2%** | 45.6% | 45.2% |
| DeepSets | 24.6% | 23.5% | 24.6% |
| MLP, sorted | 22.2% | 22.2% | **0.1%** |
| MLP, shuffled | 20.5% | 8.4% | 20.5% |
| MLP, arbitrary order | 2.0% | 6.8% | 0.1% |

- **The sorted MLP learned the sort order, not the neighbours**: shuffled, it falls from 22.2% to one win in a thousand (−22.1 points, [−26.1, −18.1]).
- **Order-free networks keep their wins** under any order. The MLP trained on shuffled lists does not: augmentation teaches tolerance, not symmetry.
- **About twice the wins**: GLPE wins +23.0 points more than the sorted MLP [+18.4, +27.6], attention +30.0 [+22.2, +37.8]. Attention also beats GLPE, by +7.0 [+0.4, +13.6]. DeepSets is no better than the sorted MLP (+2.4, [−8.3, +13.1]): order-free is not enough on its own.

### Which part does the work

| Variant | Training order | Shuffled |
| --- | ---: | ---: |
| MLP, slot head | 22.2% | 0.1% |
| MLP, pointer head | 42.0% | 23.8% |
| GLPE, slot head (trained sorted) | 27.8% | 2.4% |
| GLPE, pointer head | 45.2% | 45.2% |

The pointer head lifts the sorted MLP by +19.8 points [+11.9, +27.7], but that MLP still loses 18.2 points when shuffled, and GLPE with a slot head collapses like the MLP. **The symmetry needs the whole policy: an order-free encoder and an order-free head.**

### What did not help

| GLPE variant | Win rate | Minus full reward, points |
| --- | ---: | ---: |
| Full reward (tuned) | 45.2% | |
| Shaping only | 41.4% | −3.8 [−9.3, +1.7] |
| Win reward only | 15.9% | −29.3 [−35.5, −23.1] |
| Self-play against frozen copies | 41.8% | −3.4 [−7.1, +0.3] |
| Warm start cloned from the game's bots | 44.0% | −1.2 [−6.0, +3.6] |

### Limits

- **A bigger list**: with 128 neighbour slots instead of 16, GLPE still wins 44.5%.
- **A harder opponent**: against the Hard bots the best network (attention) wins 4.2%.
- **A new map**: on two unseen real-world maps (Pangaea, Oceania) every network wins 0 to 1 game in 100.

---

## Method

### 1. The game and what the agent sees

OpenFront runs headless through our own TypeScript bridge (`engine/env_server.ts`). Every few ticks the agent picks:

- one of **17 action types** (attack, build, retreat, wait, …), masked to the legal ones;
- a **target**: one of its visible neighbours;
- a **share of its army** to send: 20%, 40%, 60%, 80% or 100%.

Each neighbour is a row of **11 features**: its share of the map, its troops, its troops relative to ours, our shared border, and what kind of player it is (tribe, nation, agent, wilderness). The engine sends every neighbour (up to about 115 on real maps); the networks keep 16 and mask the empty slots.

### 2. Order-sensitive and order-free networks

**MLP**: the 16 rows are concatenated into one input of 176 numbers, so every slot `k` has its own weights:

```
h = Σ_{k=1}^{16} W_k · x_(k)          x_(k) ∈ ℝ^11, the neighbour in slot k
```

**DeepSets**: the same map φ for every neighbour, a masked mean over the real ones, then ρ. The agent's own embedding `s` is appended to every neighbour row and to the summary:

```
h = ρ( [ mean_{j ∈ N} φ([x_j; s]) ; s ] )
```

**GLPE**, from our teacher's paper (Xu et al., [*Centralized Permutation Equivariant Policy for Cooperative Multi-Agent Reinforcement Learning*](https://arxiv.org/abs/2508.11706)): a local part with shared weights plus a pooled summary of the group, stacked in layers (same inputs `[x_j; s]`):

```
f(x)_i = v(x_i) + tanh( v_pool( mean_{j ∈ N} x_j ) )
```

**Self-attention**: a Transformer encoder over the neighbours, with no positional encoding.

**Pointer target head**: instead of one output per slot, one shared scorer gives each neighbour embedding `e_j` a score, given the global embedding `g` and the chosen action type `a`, followed by a softmax over the real neighbours:

```
s_j = wᵀ tanh( Q [g; a] + K e_j )          π(j) = softmax_{j ∈ N}(s_j)
```

With an order-free encoder and the pointer head, shuffling the neighbours with any permutation σ shuffles the target distribution the same way and leaves the rest of the policy unchanged:

```
π_target(σx) = σ · π_target(x)          π_type(σx) = π_type(x)          V(σx) = V(x)
```

`tests/test_encoders.py` checks these properties, padding included.

### 3. PPO, written from scratch

A factored, masked actor-critic (action type, target, troop share), trained with the clipped PPO objective and generalised advantage estimation:

```
L(θ) = E_t[ min( r_t(θ) Â_t, clip(r_t(θ), 1 − ε, 1 + ε) Â_t ) ]          r_t(θ) = π_θ(a_t | s_t) / π_θ_old(a_t | s_t)
Â_t = Σ_{l ≥ 0} (γλ)^l δ_{t+l}                                      δ_t = r_t + γ V(s_{t+1}) − V(s_t)
```

Rollouts come from vectorised Gymnasium workers, one Node engine per worker. Every run trains for 2M steps on `big_plains` against 4 Medium nations and 11 tribes, with 5 seeds per network.

### 4. Reward

Four terms, from the engine:

```
r_t = 1 · (opponents newly eliminated / opponents at start)      kill credit
    − 1 · [agent eliminated]                                      death penalty
    + 1 · [agent wins]                                            win bonus
    + 100 · (territory share_t − territory share_{t−1})           shaping
```

### 5. A fair comparison

- The **same PPO** for every network.
- The **same parameter budget**, matched within 5% for every encoder and head (`test_target_head_pairs`).
- **Tuned per architecture**: 20 Optuna trials each for the MLP, DeepSets, GLPE and attention (TPE sampler, median pruner, 1M steps per trial) over learning rate, entropy, clip, γ, λ, epochs, minibatches, rollout length, gradient norm, value coefficient, initialisation and depth. The arbitrary and shuffled MLPs reuse the sorted MLP's settings.

### 6. Paired evaluation

`ofrl.evaluate` plays every checkpoint on the same engine seeds (base seed 317, 200 games per checkpoint and condition) under each condition: the training order, sorted, arbitrary and shuffled lists, more neighbours, more tribes, Hard bots and unseen maps. A difference between two networks is first averaged within each training seed over the same games, then a 75% Student t-interval is taken across the five seeds (t = 1.3444, 4 degrees of freedom). `scripts/summarise_evaluation.py` writes `results/summary/`.

### 7. Economics of war

`notebooks/economics_of_war.py` reads every Phase A training game and counts what the agents spend their decisions on, per 100 decisions so that long games do not count more:

- **Over training**, GLPE's defence posts fall from 1.72 to 0.78 per 100 decisions, its cities rise from 0.08 to 0.67, and the troops it sends per decision double, from 10.8k to 22.7k.
- **Within GLPE**, late in training, wins have the same rate of cities as losses (0.68), about half the defence posts (0.50 against 0.90) and 40% more troops sent (27.8k against 19.8k).
- **Across the 30 runs**, win rate correlates with troops sent (r = +0.90), cities (+0.89) and, negatively, defence posts (−0.87). These are associations, not causes.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        LEARNER (Python)                       │
│  ofrl.train · PPO (PyTorch) · masked factored actor-critic   │
│  encoders: MLP · DeepSets · GLPE · attention · pointer head  │
│  configs: Pydantic + TOML · runs tracked in MLflow (local)   │
│  ofrl.queue (job plans) · ofrl.tune (Optuna, per network)    │
└──────────────────────┬───────────────────────────────────────┘
                       │ Gymnasium vector env (spawned workers)
┌──────────────────────▼───────────────────────────────────────┐
│                 ENVIRONMENT (ofrl.env)                        │
│  OpenFrontEnv · features (11 per neighbour, 16 slots, mask)  │
│  neighbour order: sorted / arbitrary / shuffled · self-play  │
│  Bridge: JSON lines over stdin/stdout, protocol pari-passu/1 │
└──────────────────────┬───────────────────────────────────────┘
                       │ one Node process per worker
┌──────────────────────▼───────────────────────────────────────┐
│                ENGINE BRIDGE (TypeScript, Node 26)            │
│  engine/env_server.ts · reset with seed · step · rewards     │
│  every neighbour with kind and border length · win check     │
│  terminated / truncated / outcome per agent · replays        │
└──────────────────────┬───────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────┐
│           OPENFRONT ENGINE (vendor/openfront-rl, AGPL-3.0)    │
│  the real game core, headless, offline, built-in bots        │
└──────────────────────────────────────────────────────────────┘

   evaluation CSV and Parquet → Polars and DuckDB → results/summary/ → marimo notebooks → figures
```

---

## Project structure

```
Pari-Passu/
├── justfile                    # setup, fix, check, test, train, queue, evaluate, tune, summary
├── flake.nix                   # Nix dev shell (optional)
├── pyproject.toml · uv.lock
├── engine/
│   └── env_server.ts           # our game bridge, protocol pari-passu/1
├── src/ofrl/
│   ├── env/                    # bridge, OpenFrontEnv, features, config, self-play, random policy
│   ├── agents/                 # encoders, policy and heads, PPO, distributions, normalisation
│   ├── train.py · train_config.py
│   ├── queue.py                # runs a plan of training jobs, resumes interrupted ones
│   ├── tune.py                 # Optuna search per network
│   ├── evaluate.py             # paired evaluation under each condition
│   ├── demos.py · bc.py        # demonstrations and the cloned warm start
│   └── locks.py
├── configs/                    # one TOML per experiment (tuned/, ablations/, self_play/, human/)
├── plans/                      # training queues and evaluation plans
├── scripts/                    # summaries, replays (record, render), benchmarks, smoke test
├── notebooks/                  # marimo analysis, one per question, writes results/figures/
├── results/
│   ├── summary/                # win_rates.csv, comparisons.csv, tables.md
│   ├── raw/                    # per-game evaluation rows (Parquet)
│   ├── figures/ · videos/      # slide figures and replay GIFs
│   ├── agents/                 # final checkpoints
│   └── evaluation_results.csv  # one row per evaluation game
├── tests/                      # pytest, including real engine games and symmetry tests
└── vendor/openfront-rl/        # the upstream harness and engine (git submodule)
```

---

## Installation and usage

### Prerequisites

- [git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/), [Node.js 26](https://nodejs.org/) and [just](https://just.systems/)
- With Nix, `direnv allow` provides all of them.

### Setup

```bash
git clone --recurse-submodules <repo-url> Pari-Passu
cd Pari-Passu
just setup
just test
```

Without `just`:

```bash
git submodule update --init --depth 1
(cd vendor/openfront-rl && npm ci --ignore-scripts)
uv sync --locked
uv run pytest
```

The analysis notebooks and replays also run on Windows; training, tuning and evaluation runs need macOS or Linux.

### Commands

| Command | What it does |
| --- | --- |
| `just setup` | Install the engine and Python packages from lockfiles |
| `just fix` | Format and apply safe lint fixes |
| `just check` | Format check, lint and type check (read-only) |
| `just test` | Run the 238 tests, including real engine games |
| `just queue plans/phase_a_tuned.toml` | Reproduce the final runs: every tuned network, 5 seeds, Medium bots (resumable) |
| `just train configs/tuned/glpe.toml` | Train one network from its config (the config's own settings, Easy bots by default) |
| `just tune plans/tune.toml` | Search hyperparameters for each network |
| `just evaluate plans/eval_tuned.toml` | Play the paired evaluation games |
| `just summary` | Rebuild `results/summary/` from the evaluation files |
| `just bench` | Time engine steps with 16 games on `big_plains` |

### Analysis and replays

```bash
uv run marimo edit notebooks                                         # open the analysis notebooks
uv run python scripts/record_replays.py results/agents/glpe.pt --games 27
uv run python scripts/render_replay.py replays/glpe/game-027.jsonl --out results/videos/glpe_27.gif
```

### Speed

With 16 games in parallel: about 12,000 steps per second on `plains`, about 5,500 on `big_plains` with 4 nations and 11 tribes, and about 30 times slower on real-world maps.

---

## Technical decisions

### Why our own engine bridge?
The upstream harness's Python side no longer matches its own server. Ours returns `terminated`, `truncated` and an `outcome` per agent, registers the engine's own win check, sends every neighbour with its kind and border length, and makes every game reproducible from its seed. Ordering, truncation and padding for the networks happen in Python, where the experiment controls them.

### Why PPO from scratch?
The policy has a factored action (type, target, troop share) with masks on each part, and the comparison needs two interchangeable target heads. Writing PPO ourselves kept every network on exactly the same algorithm.

### Why sorted order as the baseline?
Sorting is the standard workaround for feeding a set to a fixed-size network. Testing it under shuffling shows what it hides.

### Why paired games and 75% intervals?
Every network plays the same engine seeds, so map and opponent luck cancel out in each difference. With five training seeds per network, a 75% Student t-interval over the seeds is the honest uncertainty across training runs.

### Why tune every network and match parameter counts?
A gap between networks should come from their structure, not from a better learning rate or more weights: each architecture gets its own search and the same parameter budget.

### Why train on generated maps?
Real-world maps run about 30 times slower. Training on `big_plains` keeps the 30-run experiments feasible; the real maps serve as unseen tests.

### Why offline only?
Agents train and play only against the engine's built-in bots, never on live servers.

---

## Team

- **Mathew Kristoffer Ewan KAPOOR**: engine bridge, environment, PPO, networks, symmetry tests, training and tuning
- **Khadidja ADDI**: analysis notebooks and figures, the economics of war, replay videos

MSc Data & AI · Albert School × Mines Paris - PSL · 2026

---

## Credits and licence

The game engine is [OpenFront](https://github.com/openfrontio/OpenFrontIO) through the [openfront-rl](https://github.com/josh-freeman/openfront-rl) harness, included as a submodule. Both are AGPL-3.0, and so is this repository.

The GLPE layer follows Xu et al., *Centralized Permutation Equivariant Policy for Cooperative Multi-Agent Reinforcement Learning*, [arXiv:2508.11706](https://arxiv.org/abs/2508.11706).

---

**Version**: 1.0.0
**Last updated**: December 2026
**Status**: ✅ Complete
