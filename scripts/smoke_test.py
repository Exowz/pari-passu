"""Smoke test: play OpenFront games with a random, mask-respecting agent and time them.

Usage:
    uv run python scripts/smoke_test.py --envs 1 --steps 2000
    uv run python scripts/smoke_test.py --envs 16 --map big_plains --tribes 11 --nations 4
"""

import argparse
import random
import time
from collections import Counter
from multiprocessing import Pool
from typing import TypedDict

from ofrl.env.bridge import Bridge, Outcome, ResetConfig, random_action


class SmokeResult(TypedDict):
    seed: int
    reset_s: float
    steps: int
    step_s: float
    games_finished: int
    agent_deaths: int
    outcomes: Counter[Outcome]
    reward_parts: dict[str, float]
    max_neighbors_seen: int


def run(args: tuple[int, int, str, int, int]) -> SmokeResult:
    """Play random games for max_steps steps in one server and report timings and rewards."""
    seed, max_steps, map_name, tribes, nations = args
    rng = random.Random(seed)
    config: ResetConfig = {
        "map": map_name,
        "numAgents": 1,
        "numTribes": tribes,
        "numNations": nations,
        "difficulty": "Easy",
        "seed": seed,
    }
    steps, games, deaths, max_neighbors = 0, 0, 0, 0
    outcomes: Counter[Outcome] = Counter()
    reward_parts: dict[str, float] = {}
    with Bridge() as bridge:
        t0 = time.perf_counter()
        obs = bridge.reset(config)["obs"][0]
        reset_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        while steps < max_steps:
            resp = bridge.step([random_action(obs, rng)])
            steps += 1
            obs = resp["obs"][0]
            parts = resp["rewardComponents"][0]
            for key in ("killCredit", "deathPenalty", "winnerBonus", "potentialShaping"):
                reward_parts[key] = reward_parts.get(key, 0.0) + parts[key]
            max_neighbors = max(max_neighbors, len(obs["neighbors"]))
            if resp["gameDone"]:
                games += 1
                deaths += int(not obs["alive"])
                outcome = resp["gameInfo"]["outcome"][0]
                assert outcome is not None
                outcomes[outcome] += 1
                config["seed"] = seed + games * 65_536
                obs = bridge.reset(config)["obs"][0]
        step_s = time.perf_counter() - t1
    return {
        "seed": seed,
        "reset_s": reset_s,
        "steps": steps,
        "step_s": step_s,
        "games_finished": games,
        "agent_deaths": deaths,
        "outcomes": outcomes,
        "reward_parts": reward_parts,
        "max_neighbors_seen": max_neighbors,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--envs", type=int, default=1)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--map", default="plains")
    p.add_argument("--tribes", type=int, default=8)
    p.add_argument("--nations", type=int, default=0)
    a = p.parse_args()
    t0 = time.perf_counter()
    with Pool(a.envs) as pool:
        jobs = [(s, a.steps, a.map, a.tribes, a.nations) for s in range(a.envs)]
        results = pool.map(run, jobs)
    wall = time.perf_counter() - t0
    total_steps = sum(r["steps"] for r in results)
    games = sum(r["games_finished"] for r in results)
    deaths = sum(r["agent_deaths"] for r in results)
    print(f"envs={a.envs} map={a.map} tribes={a.tribes} nations={a.nations}")
    print(f"games finished: {games}, random agent died in {deaths}")
    wins = sum(r["outcomes"]["win"] for r in results)
    losses = sum(r["outcomes"]["loss"] for r in results)
    timeouts = sum(r["outcomes"]["timeout"] for r in results)
    print(f"outcomes: {wins} wins, {losses} losses, {timeouts} timeouts")
    print(f"max neighbours seen: {max(r['max_neighbors_seen'] for r in results)}")
    print(f"reward parts (env 0): {results[0]['reward_parts']}")
    print(f"steps/s per env: {[round(r['steps'] / r['step_s']) for r in results]}")
    print(f"steps/s total (stepping only): {sum(r['steps'] / r['step_s'] for r in results):.0f}")
    print(f"steps/s total (including startup): {total_steps / wall:.0f}")


if __name__ == "__main__":
    main()
