"""Integration tests over the headless bridge's JSON-lines protocol."""

import json
import random
from collections import Counter
from math import log1p
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from ofrl.env.bridge import (
    HARNESS,
    Action,
    Bridge,
    Observation,
    ResetConfig,
    StepResponse,
    random_action,
)
from ofrl.env.features import FeatureState, build_observation

pytestmark = pytest.mark.skipif(
    not (HARNESS / "node_modules" / "tsx").exists(),
    reason="engine not installed: run `just setup`",
)

PLAINS: ResetConfig = {"map": "plains", "numTribes": 4, "difficulty": "Easy", "seed": 0}
NATIONS: ResetConfig = {"map": "big_plains", "numNations": 4, "difficulty": "Easy", "seed": 0}
NOOP: Action = {"type": "noop"}


def test_bridge_resets_and_steps() -> None:
    with Bridge() as bridge:
        assert bridge.ready == {"status": "ready", "protocol": "pari-passu/1"}
        obs = bridge.reset(PLAINS)["obs"][0]
        assert obs["alive"]
        assert len(obs["actionMask"]) == 17
        rng = random.Random(0)
        for _ in range(20):
            response = bridge.step([random_action(obs, rng)])
            obs = response["obs"][0]
            assert len(response["rewards"]) == 1
        assert obs["tick"] == 200


@pytest.mark.slow
def test_full_neighbors_and_masks() -> None:
    with Bridge() as bridge:
        obs = bridge.reset({**NATIONS, "numTribes": 11})["obs"][0]
        rng = random.Random(0)
        for _ in range(200):
            neighbors = obs["neighbors"]
            assert len(obs["landTargetMask"]) == len(obs["seaTargetMask"]) == len(neighbors)
            order = [(not n["isLandNeighbor"], -n["tiles"]) for n in neighbors]
            assert order == sorted(order)
            for n in neighbors:
                assert n["kind"] in {"tribe", "nation", "wilderness"}
                assert (n["borderLength"] > 0) == n["isLandNeighbor"]
            # Isolate a legal target beyond the old boundary to exercise the
            # Python sampler even when the random policy rarely selects it.
            for index, allowed in enumerate(obs["landTargetMask"][16:], start=16):
                if allowed:
                    only_target = [int(i == index) for i in range(len(neighbors))]
                    only_attack = [i == 1 for i in range(17)]
                    action = random_action(
                        {**obs, "landTargetMask": only_target, "actionMask": only_attack}, rng
                    )
                    assert action.get("targetPlayerId") == neighbors[index]["id"]
                    return
            response = bridge.step([random_action(obs, rng)])
            obs = response["obs"][0]
            if response["gameDone"]:
                break
    pytest.fail("Never observed an attackable neighbor beyond slot 16")


@pytest.mark.slow
def test_random_win_and_episode_stats() -> None:
    with Bridge() as bridge:
        for seed in range(5):
            obs = bridge.reset({**PLAINS, "seed": seed})["obs"][0]
            rng = random.Random(seed)
            counts: Counter[str] = Counter()
            total_troops = 0.0
            response: StepResponse | None = None
            for _ in range(400):
                action = random_action(obs, rng)
                response = bridge.step([action])
                last_action = response["lastAction"][0]
                assert last_action["type"] == action["type"]
                counts[action["type"]] += 1
                total_troops += last_action["troopsSent"]
                obs = response["obs"][0]
                if response["gameDone"]:
                    break
            assert response is not None
            if response["gameInfo"]["outcome"] == ["win"]:
                break
        else:
            pytest.fail("Random agent did not win for any of the test seeds")
        assert response is not None
        assert response["rewardComponents"][0]["winnerBonus"] == 1
        assert response["terminated"] == [True]
        assert response["truncated"] == [False]
        assert "episodeStats" in response
        stats = response["episodeStats"][0]
        assert stats["actionCounts"] == counts
        assert stats["totalTroopsSent"] == total_troops > 0
        assert 0 < sum(stats["successfulBuildCounts"].values()) <= counts["build"]
        assert stats["peakTerritoryShare"] >= obs["territoryPct"]
        assert stats["ticksSurvived"] == obs["tick"]
        assert stats["finalGold"] == obs["myGold"]
        again = bridge.step([NOOP])
        assert again["gameInfo"] == response["gameInfo"]
        assert again["rewardComponents"][0]["winnerBonus"] == 0


def test_last_player_standing_and_reward_weights() -> None:
    config: ResetConfig = {
        **PLAINS,
        "numTribes": 1,
        "seed": 23,
        "rewardWeights": {"win": 3, "kill": 2, "territory": 0},
    }
    with Bridge() as bridge:
        obs = bridge.reset(config)["obs"][0]
        assert any(neighbor["kind"] == "tribe" for neighbor in obs["neighbors"])
        rng = random.Random(23)
        for _ in range(100):
            response = bridge.step([random_action(obs, rng)])
            obs = response["obs"][0]
            if response["gameDone"]:
                assert response["gameInfo"]["anyAgentBeatBots"]
                assert response["gameInfo"]["outcome"] == ["win"]
                assert obs["territoryPct"] < 0.8
                assert response["rewards"] == [5]
                return
    pytest.fail("Random agent did not eliminate the last tribe")


@pytest.mark.slow
def test_loss() -> None:
    with Bridge() as bridge:
        obs = bridge.reset(NATIONS)["obs"][0]
        rng = random.Random(0)
        response: StepResponse | None = None
        for _ in range(400):
            response = bridge.step([random_action(obs, rng)])
            obs = response["obs"][0]
            if response["gameDone"]:
                break
    assert response is not None and response["gameDone"]
    assert not obs["alive"]
    assert response["gameInfo"]["outcome"] == ["loss"]
    assert response["rewardComponents"][0]["deathPenalty"] == -1
    assert response["terminated"] == [True]
    assert response["truncated"] == [False]
    assert obs["neighbors"] == obs["landTargetMask"] == obs["seaTargetMask"] == []


def test_timeout() -> None:
    with Bridge() as bridge:
        bridge.reset({**PLAINS, "maxTicks": 13, "numAgents": 2})
        response = bridge.step([NOOP, NOOP])
        assert not response["gameDone"]
        response = bridge.step([NOOP, NOOP])
    assert response["gameDone"]
    assert response["dones"] == [True, True]
    assert response["terminated"] == [False, False]
    assert response["truncated"] == [True, True]
    assert response["gameInfo"]["outcome"] == ["timeout", "timeout"]
    assert response["gameInfo"]["tickCount"] == 13


def test_determinism_across_processes_and_resets() -> None:
    config: ResetConfig = {**NATIONS, "numTribes": 11}
    with Bridge() as first, Bridge() as second:
        for _ in range(2):
            reset = first.reset(config)
            assert second.reset(config)["obs"] == reset["obs"]
            obs = reset["obs"][0]
            rng = random.Random(20)
            for _ in range(60):
                actions = [random_action(obs, rng)]
                step = first.step(actions)
                assert step == second.step(actions)
                obs = step["obs"][0]
        expected = first.reset(config)["obs"]
        assert first.reset({**config, "seed": 1})["obs"] != expected


def test_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    record_path = Path("replays/game.jsonl")
    with Bridge() as bridge:
        reset = bridge.reset(
            {**PLAINS, "maxTicks": 10, "recordPath": str(record_path), "recordEveryTicks": 3}
        )
        target = reset["obs"][0]["neighbors"][reset["obs"][0]["landTargetMask"].index(1)]["id"]
        step = bridge.step([{"type": "attack", "targetPlayerId": target, "troopFraction": 0.4}])
    header, initial, action, *snapshots = map(json.loads, record_path.read_text().splitlines())
    assert header["type"] == "header"
    assert header["seed"] == PLAINS.get("seed")
    assert header["map"] == PLAINS.get("map")
    assert header["config"]["recordEveryTicks"] == 3
    assert len(header["players"]) == 5
    assert {player["kind"] for player in header["players"]} == {"agent", "tribe"}
    size = header["width"] * header["height"]
    assert sum(count for _, count in header["landMask"]) == size
    assert [record["tick"] for record in [initial, *snapshots]] == [0, 3, 6, 9]
    for snapshot in [initial, *snapshots]:
        assert snapshot["type"] == "snapshot"
        owners = [owner for owner, count in snapshot["ownership"] for _ in range(count)]
        assert len(owners) == size
        assert max(owners) <= len(header["players"])
        counts = Counter(owners)
        for i, player in enumerate(snapshot["players"], start=1):
            assert player["id"] == header["players"][i - 1]["id"]
            assert counts[i] == player["tiles"]
    assert action["type"] == "action"
    assert action["actionType"] == "attack"
    assert action["tick"] == 0
    assert action["targetId"] == target
    assert action["troopFraction"] == 0.4
    assert action["succeeded"]
    assert action["troopsSent"] == step["lastAction"][0]["troopsSent"] > 0


def test_nuke_fixture_requires_explicit_flag() -> None:
    with Bridge() as bridge, pytest.raises(RuntimeError, match="requires the explicit"):
        bridge.reset({**NATIONS, "testNuke": {"nation": 0, "type": "atomBomb"}})


@pytest.mark.parametrize("kind", ("atomBomb", "hydrogenBomb", "mirv"))
def test_inbound_nuke_counts_down_and_clears(
    kind: Literal["atomBomb", "hydrogenBomb", "mirv"], tmp_path: Path
) -> None:
    replay = tmp_path / "nuke.jsonl"
    config: ResetConfig = {
        **NATIONS,
        "numNations": 1,
        "maxTicks": 500,
        "recordPath": str(replay),
        "testNuke": {"nation": 0, "type": kind},
    }
    with Bridge(_test_nuke=True) as bridge:
        obs = bridge.reset(config)["obs"][0]
        rows = [json.loads(line) for line in replay.read_text().splitlines()]
        nation = next(n for n in obs["neighbors"] if n["id"] == "nation_0")
        recorded = next(p for p in rows[1]["players"] if p["id"] == nation["id"])
        assert nation["gold"] == recorded["gold"] > 0
        expected = dict.fromkeys(nation["unitLevels"], 0)
        assert nation["unitLevels"] == {**expected, "missileSilo": 1}
        wilderness = [n for n in obs["neighbors"] if n["kind"] == "wilderness"]
        assert wilderness
        for pocket in wilderness:
            assert pocket["gold"] == pocket["maxTroops"] == pocket["attackingTroops"] == 0
            assert not pocket["isAllied"]
            assert pocket["unitLevels"] == expected

        def self_vector(raw: Observation) -> NDArray[np.float32 | np.int8]:
            return build_observation(raw, FeatureState(16, None, (), "human"))["self"]

        assert self_vector(obs)[39] == 1.0
        previous: int | None = None
        flight_ticks = 0
        feature_index = ("atomBomb", "hydrogenBomb", "mirv").index(kind) + 36
        for _ in range(500):
            obs = bridge.step([NOOP], ticks_per_step=1)["obs"][0]
            threat = obs["incomingNukes"][kind]
            ticks = threat["ticksToImpact"]
            vector = self_vector(obs)
            if ticks is None:
                assert threat == {"count": 0, "ticksToImpact": None}
                assert vector[feature_index] == 0
                assert vector[39] == 1.0
                if previous is not None:
                    assert previous == 1
                    break
                continue
            assert threat["count"] == 1
            assert vector[feature_index] == pytest.approx(log1p(1))
            assert vector[39] == pytest.approx(ticks / (ticks + 100))
            if previous is not None:
                assert ticks == previous - 1
            previous = ticks
            flight_ticks += 1
        else:
            pytest.fail(f"{kind} failed to launch and clear")
        assert flight_ticks > 1
