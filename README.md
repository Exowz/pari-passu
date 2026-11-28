# Pari Passu

Deep Reinforcement Learning course project, MSc Data & AI for Finance (Albert School x Mines Paris PSL). Team: Ewan and Khadidja.

We train our own PPO agent to play [OpenFront](https://openfront.io/), a multiplayer territory-conquest strategy game, through its real headless engine. The agent sees its neighbours as an unordered list, and we test whether networks designed to ignore that order learn faster and generalise better than a standard network.

## Setup

You need git, [uv](https://docs.astral.sh/uv/), Node.js 26 and [just](https://just.systems/). With Nix, `direnv allow` provides all of them.

```bash
git clone --recurse-submodules <repo-url> Pari-Passu
cd Pari-Passu
just setup
just test
```

Without `just`, run the steps by hand:

```bash
git submodule update --init --depth 1
(cd vendor/openfront-rl && npm ci --ignore-scripts)
uv sync --locked
uv run pytest
```

## Commands

| Command | What it does |
| --- | --- |
| `just setup` | Install the engine and Python packages from lockfiles |
| `just fix` | Format and apply safe lint fixes |
| `just check` | Format check, lint and type check (read-only) |
| `just test` | Run the tests, including a short game |
| `just smoke 16 1000 big_plains 11 4` | Time random-agent games (envs, steps, map, tribes, nations) |

## Credits and licence

The game engine is [OpenFront](https://github.com/openfrontio/OpenFrontIO) through the [openfront-rl](https://github.com/josh-freeman/openfront-rl) harness, included as a submodule. Both are AGPL-3.0, and so is this repository.
