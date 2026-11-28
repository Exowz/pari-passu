"""The headless OpenFront engine starts, resets and steps through a game."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from smoke_test import HARNESS, Server, random_action

pytestmark = pytest.mark.skipif(
    not (HARNESS / "node_modules" / "tsx").exists(),
    reason="engine not installed: run `just setup`",
)


def test_engine_resets_and_steps() -> None:
    srv = Server()
    try:
        config = {"map": "plains", "numAgents": 1, "numTribes": 4, "difficulty": "Easy"}
        obs = srv.send({"cmd": "reset", "config": config})["obs"][0]
        assert obs["alive"]
        assert len(obs["actionMask"]) == 17
        rng = random.Random(0)
        for _ in range(20):
            resp = srv.send({"cmd": "step", "actions": [random_action(obs, rng)]})
            obs = resp["obs"][0]
            assert len(resp["rewards"]) == 1
        assert obs["tick"] > 0
    finally:
        srv.close()
