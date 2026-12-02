"""Pure feature, action and random-policy checks."""

from math import log1p

import numpy as np
import pytest
from numpy.typing import NDArray

import ofrl.env.openfront as openfront
from ofrl.env.bridge import Action, GameResponse, Neighbor, Observation, PlayerKind, ResetConfig
from ofrl.env.config import EnvConfig, NeighborOrder
from ofrl.env.features import (
    FeatureState,
    ObservationArrays,
    build_observation,
    decode_action,
    order_neighbors,
)
from ofrl.env.openfront import OpenFrontEnv
from ofrl.env.random_policy import masked_random_actions


@pytest.fixture
def raw_obs() -> Observation:
    kinds: tuple[PlayerKind, ...] = ("tribe", "nation", "wilderness", "agent")
    neighbors: list[Neighbor] = [
        {
            "id": kind,
            "name": kind,
            "kind": kind,
            "tiles": 40 - i * 10,
            "troops": (4 - i) * 100 if kind != "wilderness" else 0,
            "alive": True,
            "relation": 0,
            "isLandNeighbor": i < 3,
            "distance": 0,
            "borderLength": (3 - i) * 4,
            "gold": 400 if kind != "wilderness" else 0,
            "maxTroops": 2000 if kind != "wilderness" else 0,
            "attackingTroops": 100 if kind != "wilderness" else 0,
            "isAllied": kind == "agent",
            "unitLevels": {
                "city": 2 if kind != "wilderness" else 0,
                "factory": 0,
                "port": 0,
                "missileSilo": 0,
                "samLauncher": 0,
                "warship": 0,
                "defensePost": 0,
            },
        }
        for i, kind in enumerate(kinds)
    ]
    return {
        "tick": 10,
        "alive": True,
        "myTiles": 10,
        "myTroops": 100,
        "myGold": 1000,
        "maxTroops": 3000,
        "attackingTroops": 50,
        "incomingNukes": {
            "atomBomb": {"count": 0, "ticksToImpact": None},
            "hydrogenBomb": {"count": 2, "ticksToImpact": 10},
            "mirv": {"count": 1, "ticksToImpact": 20},
        },
        "mapWidth": 10,
        "mapHeight": 10,
        "neighbors": neighbors,
        "units": [{"type": "City", "tile": 1, "x": 1, "y": 1}],
        "borderTiles": [],
        "incomingAttacks": 1,
        "outgoingAttacks": 0,
        "allPlayers": [],
        "totalMapTiles": 100,
        "territoryPct": 0.1,
        "hasSilo": False,
        "hasPort": False,
        "hasSAM": False,
        "numWarships": 0,
        "numNukes": 0,
        "lastBuildResult": "success",
        "lastActionSucceeded": True,
        "actionMask": [True] * 17,
        "landTargetMask": [1, 0, 1, 0],
        "seaTargetMask": [0, 1, 0, 1],
    }


def test_engine_seeds_are_distinct_across_runs_and_workers(
    raw_obs: Observation, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine_seeds: list[int] = []

    class SeedRecordingBridge:
        def reset(self, config: ResetConfig) -> GameResponse:
            assert "seed" in config
            engine_seeds.append(config["seed"])
            return {
                "obs": [raw_obs],
                "rewards": [0],
                "rewardComponents": [
                    {"killCredit": 0, "deathPenalty": 0, "winnerBonus": 0, "potentialShaping": 0}
                ],
                "dones": [False],
                "terminated": [False],
                "truncated": [False],
                "gameDone": False,
                "gameInfo": {
                    "anyAgentBeatBots": False,
                    "numAgentsAliveAtEnd": 1,
                    "tickCount": 0,
                    "winner": None,
                    "outcome": [None],
                },
            }

    monkeypatch.setattr(openfront, "Bridge", SeedRecordingBridge)
    for run_seed in range(5):
        config = EnvConfig(seed=run_seed)
        for env_index in range(16):
            env = OpenFrontEnv(config, env_index=env_index)
            for _ in range(3):
                env.reset()
    assert len(set(engine_seeds)) == len(engine_seeds) == 240


def test_shapes_padding_and_scaling(raw_obs: Observation) -> None:
    obs = build_observation(raw_obs, FeatureState(6, 20, range(4)))
    env = OpenFrontEnv(EnvConfig(max_neighbors=6))
    assert env.observation_space.contains(obs)
    assert obs["self"].shape == (34,)
    assert obs["neighbors"].shape == (6, 11)
    assert obs["self"].dtype == obs["neighbors"].dtype == np.float32
    assert obs["action_mask"].shape == (17,)
    np.testing.assert_array_equal(obs["neighbor_mask"], [1, 1, 1, 1, 0, 0])
    for key in ("neighbor_mask", "land_target_mask", "sea_target_mask", "action_mask"):
        assert obs[key].dtype == np.int8
    for key in ("neighbors", "land_target_mask", "sea_target_mask"):
        assert not obs[key][4:].any()
    np.testing.assert_allclose(
        obs["self"][[0, 1, 2, 3, 16, 26, 28, 32, 33]],
        [0.1, log1p(100), log1p(1000), log1p(1), log1p(1), 0.5, 1, 1, log1p(4)],
    )
    np.testing.assert_allclose(
        obs["neighbors"][0],
        [0.4, log1p(400), log1p(400) - log1p(100), 0, 1, 0, log1p(12), 1, 0, 0, 0],
    )


@pytest.mark.parametrize("order", ["sorted", "arbitrary", "shuffled"])
def test_truncation_order_and_action_targets(raw_obs: Observation, order: NeighborOrder) -> None:
    sorted_obs = build_observation(raw_obs, FeatureState(3, None, range(3)))
    ranks = {"tribe": 0.9, "nation": 0.3, "agent": 0.1}
    selected = order_neighbors(raw_obs, 3, order, np.random.default_rng(2), ranks)
    obs = build_observation(raw_obs, FeatureState(3, None, selected))
    ids = tuple(raw_obs["neighbors"][i]["id"] for i in selected)

    assert sorted(selected) == [0, 1, 2]
    if order == "sorted":
        assert list(selected) == [0, 1, 2]
    else:
        assert list(selected) != [0, 1, 2]
    for key in ("neighbors", "land_target_mask", "sea_target_mask"):
        np.testing.assert_array_equal(obs[key], sorted_obs[key][list(selected)])

    info: dict[str, bool] = {}
    types: tuple[tuple[int, str, Action], ...] = (
        (1, "land_target_mask", {"type": "attack", "troopFraction": 0.6}),
        (2, "sea_target_mask", {"type": "boat_attack", "troopFraction": 0.6}),
        (11, "sea_target_mask", {"type": "launch_nuke", "nukeType": "atom_bomb"}),
        (12, "sea_target_mask", {"type": "launch_nuke", "nukeType": "hydrogen_bomb"}),
        (13, "sea_target_mask", {"type": "launch_nuke", "nukeType": "mirv"}),
        (14, "sea_target_mask", {"type": "move_warship"}),
    )
    for kind, mask, expected in types:
        for slot, target_id in enumerate(ids):
            action = decode_action([kind, slot, 2], ids, raw_obs, info=info)
            if obs[mask][slot]:
                assert action == {**expected, "targetPlayerId": target_id}
                assert not info["invalid_action"]
            else:
                assert action == {"type": "noop"}
                assert info["invalid_action"]


def test_arbitrary_order_is_stable_for_players(raw_obs: Observation) -> None:
    def player_order(obs: Observation, seed: int) -> list[str]:
        rng = np.random.default_rng(seed)
        ranks = {name: rng.random() for name in ("tribe", "nation", "agent")}
        return [
            obs["neighbors"][i]["id"]
            for i in order_neighbors(obs, 4, "arbitrary", rng, ranks)
            if obs["neighbors"][i]["kind"] != "wilderness"
        ]

    reordered: Observation = {**raw_obs, "neighbors": raw_obs["neighbors"][::-1]}
    assert player_order(raw_obs, 0) == player_order(reordered, 0)
    assert player_order(raw_obs, 0) != player_order(raw_obs, 1)

    rng = np.random.default_rng(0)
    ranks = {"tribe": 0.2, "nation": 0.5, "agent": 0.8}
    arbitrary = [list(order_neighbors(raw_obs, 4, "arbitrary", rng, ranks)) for _ in range(12)]
    assert len({row.index(2) for row in arbitrary}) > 1
    assert all([i for i in row if i != 2] == [0, 1, 3] for row in arbitrary)
    shuffled = [tuple(order_neighbors(raw_obs, 4, "shuffled", rng, ranks)) for _ in range(12)]
    assert len(set(shuffled)) > 1


def test_invalid_actions_and_lost_target_types(raw_obs: Observation) -> None:
    raw_obs["actionMask"][4] = False
    obs = build_observation(raw_obs, FeatureState(1, None, range(1)))
    assert obs["action_mask"][1] == 1
    assert not obs["action_mask"][[2, 11, 12, 13, 14]].any()
    assert raw_obs["actionMask"][2]

    ids = ("tribe",)
    invalid_inputs: tuple[object, ...] = (
        [4, 0, 1],  # Masked type
        [2, 0, 1],  # No legal sea target
        [1, 1, 1],  # Padding
        [1, 2, 1],
        [1, -1, 1],
        [17, 0, 1],
        [-1, 0, 1],
        [1, 0, 5],
        [1, 0, -1],
        [1.0, 0, 1],
        [1, 0],
        [1, 0, 1, 0],
        np.array([[1, 0, 0]], dtype=np.int64),
        None,
    )
    info: dict[str, bool] = {}
    for invalid in invalid_inputs:
        assert decode_action(invalid, ids, raw_obs, max_neighbors=2, info=info) == {"type": "noop"}
        assert info["invalid_action"]
    assert decode_action([0, 1, 2], ids, raw_obs, max_neighbors=2, info=info) == {"type": "noop"}
    assert not info["invalid_action"]


def test_random_actions_are_valid_with_different_masks(raw_obs: Observation) -> None:
    states = (FeatureState(4, None, range(4)), FeatureState(4, None, range(0)))
    first, second = (build_observation(raw_obs, state) for state in states)
    batch: ObservationArrays = {key: np.stack((first[key], second[key])) for key in first}
    rng = np.random.default_rng(2)
    ids = (("tribe", "nation", "wilderness", "agent"), ())
    first_kinds: set[int] = set()
    for _ in range(100):
        sampled: NDArray[np.int64] = masked_random_actions(batch, rng)
        assert sampled.shape == (2, 3)
        assert sampled.dtype == np.int64
        first_kinds.add(int(sampled[0, 0]))
        for action, ordered_ids in zip(sampled, ids, strict=True):
            info: dict[str, bool] = {}
            decode_action(action, ordered_ids, raw_obs, info=info)
            assert not info["invalid_action"]
    assert {1, 2, 11, 12, 13, 14} <= first_kinds


def test_human_features_append_and_keep_target_masks_aligned(raw_obs: Observation) -> None:
    indices = (3, 2, 0, 1)
    fair = build_observation(raw_obs, FeatureState(6, None, indices))
    human = build_observation(raw_obs, FeatureState(6, None, indices, "human"))
    env = OpenFrontEnv(EnvConfig(max_neighbors=6, observation="human"))
    assert env.observation_space.contains(human)
    np.testing.assert_array_equal(human["self"][:34], fair["self"])
    np.testing.assert_array_equal(human["neighbors"][:, :11], fair["neighbors"])
    for key in ("neighbor_mask", "action_mask", "land_target_mask", "sea_target_mask"):
        np.testing.assert_array_equal(human[key], fair[key])
    np.testing.assert_allclose(
        human["self"][34:], [log1p(3000), 1 / 3, 0, log1p(2), log1p(1), 10 / 110]
    )
    np.testing.assert_allclose(
        human["neighbors"][0, 11:],
        [log1p(400), log1p(400) - log1p(1000), log1p(2000), 0.5, 1, log1p(2), *([0] * 6)],
    )
    assert not human["neighbors"][4:].any()
