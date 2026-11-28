"""Smoke test: play OpenFront games with a random, mask-respecting agent and time them.

Usage:
    uv run python scripts/smoke_test.py --envs 1 --steps 2000
    uv run python scripts/smoke_test.py --envs 16 --map big_plains --tribes 11 --nations 4
"""

import argparse
import contextlib
import json
import random
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

HARNESS = Path(__file__).resolve().parent.parent / "vendor" / "openfront-rl"

BUILD = {
    4: "city",
    5: "factory",
    6: "defense_post",
    7: "port",
    8: "sam_launcher",
    9: "missile_silo",
    10: "warship",
}
NUKE = {11: "atom_bomb", 12: "hydrogen_bomb", 13: "mirv"}


class Server:
    """One headless OpenFront game, driven over JSON lines on stdin/stdout."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            # tsx as a loader: the tsx CLI opens an IPC socket, which sandboxes may block
            ["node", "--no-deprecation", "--import", "tsx", "rl/env_server.ts"],
            cwd=HARNESS,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready = json.loads(self._readline())
        if ready.get("status") != "ready":
            raise RuntimeError(f"server not ready: {ready}")

    def _readline(self) -> str:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            assert self.proc.stderr is not None
            raise RuntimeError("server died: " + self.proc.stderr.read()[-2000:])
        return line

    def send(self, msg: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self._readline())
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.send({"cmd": "close"})
        self.proc.kill()


def random_action(obs: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Pick a uniformly random action among those the action mask allows."""
    valid = [i for i, ok in enumerate(obs["actionMask"]) if ok]
    a = rng.choice(valid)
    neighbors = obs["neighbors"][:16]
    land = [i for i, ok in enumerate(obs["landTargetMask"]) if ok and i < len(neighbors)]
    sea = [i for i, ok in enumerate(obs["seaTargetMask"]) if ok and i < len(neighbors)]
    frac = rng.choice([0.2, 0.4, 0.6, 0.8, 1.0])
    if a == 1 and land:
        target = neighbors[rng.choice(land)]["id"]
        return {"type": "attack", "targetPlayerId": target, "troopFraction": frac}
    if a == 2 and sea:
        target = neighbors[rng.choice(sea)]["id"]
        return {"type": "boat_attack", "targetPlayerId": target, "troopFraction": frac}
    if a == 3:
        return {"type": "retreat"}
    if a in BUILD:
        return {"type": "build", "unitType": BUILD[a]}
    if a in NUKE and sea:
        target = neighbors[rng.choice(sea)]["id"]
        return {"type": "launch_nuke", "nukeType": NUKE[a], "targetPlayerId": target}
    if a == 15:
        return {"type": "upgrade"}
    if a == 16:
        return {"type": "delete_unit"}
    return {"type": "noop"}


def run(args: tuple[int, int, str, int, int]) -> dict[str, Any]:
    """Play random games for `max_steps` steps in one server and report timings and rewards."""
    seed, max_steps, map_name, tribes, nations = args
    rng = random.Random(seed)
    config = {
        "map": map_name,
        "numAgents": 1,
        "numTribes": tribes,
        "numNations": nations,
        "difficulty": "Easy",
    }
    srv = Server()
    t0 = time.perf_counter()
    obs = srv.send({"cmd": "reset", "config": config})["obs"][0]
    reset_s = time.perf_counter() - t0
    steps, games, deaths, max_neighbors = 0, 0, 0, 0
    reward_parts: dict[str, float] = {}
    t1 = time.perf_counter()
    while steps < max_steps:
        action = random_action(obs, rng)
        resp = srv.send({"cmd": "step", "actions": [action], "ticksPerStep": 10})
        steps += 1
        obs = resp["obs"][0]
        for k, v in resp.get("rewardComponents", [{}])[0].items():
            reward_parts[k] = reward_parts.get(k, 0.0) + v
        max_neighbors = max(max_neighbors, len(obs.get("neighbors", [])))
        if resp["gameDone"]:
            games += 1
            deaths += int(not obs.get("alive", False))
            obs = srv.send({"cmd": "reset", "config": config})["obs"][0]
    step_s = time.perf_counter() - t1
    srv.close()
    return {
        "seed": seed,
        "reset_s": reset_s,
        "steps": steps,
        "step_s": step_s,
        "games_finished": games,
        "agent_deaths": deaths,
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
    print(f"max neighbours seen: {max(r['max_neighbors_seen'] for r in results)}")
    print(f"reward parts (env 0): {results[0]['reward_parts']}")
    print(f"steps/s per env: {[round(r['steps'] / r['step_s']) for r in results]}")
    print(f"steps/s total (stepping only): {sum(r['steps'] / r['step_s'] for r in results):.0f}")
    print(f"steps/s total (including startup): {total_steps / wall:.0f}")


if __name__ == "__main__":
    main()
