"""Benchmark the vectorised OpenFront environment with the masked random policy."""

import argparse
import time
from collections import Counter

import numpy as np

from ofrl.env.config import EnvConfig
from ofrl.env.openfront import make_vec_env
from ofrl.env.random_policy import masked_random_actions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2000, help="steps per environment")
    parser.add_argument("--map", default="big_plains")
    parser.add_argument("--tribes", type=int, default=11)
    parser.add_argument("--nations", type=int, default=4)
    args = parser.parse_args()
    if args.envs < 1 or args.steps < 1:
        parser.error("--envs and --steps must be positive")
    config = EnvConfig(
        maps=[args.map], num_tribes=args.tribes, num_nations=args.nations, difficulty="Easy"
    )
    rng = np.random.default_rng(config.seed)
    outcomes: Counter[str] = Counter()
    invalid = 0
    env = make_vec_env(config, args.envs)
    try:
        obs, _ = env.reset()
        started = time.perf_counter()
        for _ in range(args.steps):
            obs, _, terminated, truncated, info = env.step(masked_random_actions(obs, rng))
            if "invalid_action" in info:
                invalid += int(info["invalid_action"].sum())
            if (terminated | truncated).any():
                final = info["final_info"]
                outcomes.update(final["outcome"][final["_outcome"]].tolist())
                invalid += int(final["invalid_action"].sum())
        elapsed = time.perf_counter() - started
    except KeyboardInterrupt:
        env.close(terminate=True)
        raise
    finally:
        env.close()

    steps = args.steps * args.envs
    print(f"envs={args.envs} map={args.map} tribes={args.tribes} nations={args.nations}")
    print(f"steps/s: {steps / elapsed:,.0f} ({steps:,} steps in {elapsed:.2f}s, startup excluded)")
    print(f"games finished: {outcomes.total()}")
    print(
        f"outcomes: {outcomes['win']} wins, {outcomes['loss']} losses, "
        f"{outcomes['timeout']} timeouts"
    )
    print(f"invalid actions: {invalid / steps:.2%} ({invalid}/{steps})")


if __name__ == "__main__":
    main()
