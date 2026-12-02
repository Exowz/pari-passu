# Pari Passu command contract.

engine := "vendor/openfront-rl"

# List recipes
default:
    @just --list

# Install everything from lockfiles (idempotent)
setup:
    git submodule update --init --depth 1
    cd {{engine}} && npm ci --ignore-scripts --no-audit --no-fund
    uv sync --locked

# Open the analysis notebooks
dev:
    uv run marimo edit notebooks

# Format and apply safe lint fixes
fix:
    uv run ruff format
    uv run ruff check --fix

# Read-only checks: formatting, lint, types
check:
    uv run ruff format --check
    uv run ruff check
    uv run basedpyright

# Unit and engine tests (local only)
test:
    uv run pytest

# Time random-agent games: just smoke 16 1000 big_plains 11 4
smoke envs="1" steps="1000" map="plains" tribes="8" nations="0":
    uv run python scripts/smoke_test.py --envs {{envs}} --steps {{steps}} --map {{map}} --tribes {{tribes}} --nations {{nations}}

# Time the vectorised Gymnasium environment with a masked random policy
bench envs="16" steps="2000" map="big_plains" tribes="11" nations="4":
    uv run python scripts/bench_env.py --envs {{envs}} --steps {{steps}} --map {{map}} --tribes {{tribes}} --nations {{nations}}

# Everything CI runs
ci: check test

# Train a policy with optional dotted overrides
[positional-arguments]
train config="configs/baseline_mlp_sorted.toml" *args:
    shift; uv run python -m ofrl.train --config {{quote(config)}} "$@"

# Compare the complete policies against the default MLP parameter budget
params:
    uv run python scripts/param_table.py

# Run a local experiment queue or inspect its progress
[positional-arguments]
queue plan="plans/phase_a.toml" *args:
    queue_plan={{quote(plan)}}; shift; uv run python -m ofrl.queue "${queue_plan#plan=}" "$@"

# Evaluate checkpoints on a fixed set of paired games
evaluate plan="plans/eval_phase_b.toml":
    eval_plan={{quote(plan)}}; uv run python -m ofrl.evaluate "${eval_plan#plan=}"

# Tune each network on the Phase A setting
[positional-arguments]
tune plan="plans/tune.toml" *args:
    tune_plan={{quote(plan)}}; shift; uv run python -m ofrl.tune "${tune_plan#plan=}" "$@"

# Record games from the built-in nation demonstrator
[positional-arguments]
demos config *args:
    shift; uv run python -m ofrl.demos {{quote(config)}} "$@"

# Fit a policy and critic to recorded games
[positional-arguments]
bc config *args:
    shift; uv run python -m ofrl.bc {{quote(config)}} "$@"

# Summarise evaluation games into final tables
summary:
    uv run python scripts/summarise_evaluation.py
