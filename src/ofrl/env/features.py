"""Transform one bridge observation into the fixed policy view.

| Vector | Index | Feature | Scaling or encoding |
| --- | --- | --- | --- |
| self | 0 | Territory share | Owned tiles / map tiles (bridge territoryPct) |
| self | 1, 2 | Troops, gold | log1p |
| self | 3, 4 | Incoming, outgoing attacks | log1p |
| self | 5-8 | Transport, Warship, Shell, SAMMissile counts | log1p per type |
| self | 9-12 | Port, Atom Bomb, Hydrogen Bomb, Trade Ship counts | log1p per type |
| self | 13-16 | Missile Silo, Defense Post, SAM Launcher, City counts | log1p per type |
| self | 17-20 | MIRV, MIRV Warhead, Train, Factory counts | log1p per type |
| self | 21-23 | Has silo, port, SAM | 0 or 1 |
| self | 24, 25 | Warships, nukes | log1p |
| self | 26 | Tick progress | min(tick / max_ticks, 1) with a limit, else tick / (tick + 1000) |
| self | 27-31 | Last build result | One-hot: none, success, invalid_tile, no_tile, no_port |
| self | 32 | Last action succeeded | 0 or 1 |
| self | 33 | Neighbour count before truncation | log1p |
| neighbors | 0 | Tile share | Tiles / map tiles |
| neighbors | 1 | Troops | log1p |
| neighbors | 2 | Troops relative to ours | log((1 + theirs) / (1 + ours)), clipped to [-8, 8] |
| neighbors | 3 | Relation | Bridge enum: hostile 0, distrustful 1, neutral 2, friendly 3 |
| neighbors | 4 | Is land neighbour | 0 or 1 |
| neighbors | 5 | Distance | Bridge Manhattan distance / (width + height) |
| neighbors | 6 | Border length | log1p |
| neighbors | 7-10 | Kind | One-hot: tribe, nation, agent, wilderness |

Human mode appends these features after the fair view:

| Vector | Index | Feature | Scaling or encoding |
| --- | --- | --- | --- |
| self | 34 | Maximum troops | log1p |
| self | 35 | Attacking share | Attacking / (stationed + attacking), 0 if empty |
| self | 36-38 | Inbound atom, hydrogen, MIRV counts | log1p per type |
| self | 39 | Ticks t to nearest impact | t / (t + 100), or 1 with no flight |
| neighbors | 11 | Gold | log1p |
| neighbors | 12 | Gold relative to ours | log((1 + theirs) / (1 + ours)), clipped to [-8, 8] |
| neighbors | 13 | Maximum troops | log1p |
| neighbors | 14 | Attacking share | Same as self index 35 |
| neighbors | 15 | Allied with us | 0 or 1 |
| neighbors | 16-18 | City, Factory, Port levels | log1p per type |
| neighbors | 19-22 | Missile Silo, SAM Launcher, Warship, Defense Post levels | log1p per type |

All feature arrays are float32. Masks are int8 with values 0 and 1.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import log1p
from operator import index

import numpy as np
from numpy.typing import NDArray

from ofrl.env.bridge import Action, Neighbor, Observation
from ofrl.env.config import NeighborOrder, ObservationMode

UNIT_TYPES = (
    "Transport",
    "Warship",
    "Shell",
    "SAMMissile",
    "Port",
    "Atom Bomb",
    "Hydrogen Bomb",
    "Trade Ship",
    "Missile Silo",
    "Defense Post",
    "SAM Launcher",
    "City",
    "MIRV",
    "MIRV Warhead",
    "Train",
    "Factory",
)
_BUILD_RESULTS = ("none", "success", "invalid_tile", "no_tile", "no_port")
_KIND_FEATURES = {
    "tribe": (1, 0, 0, 0),
    "nation": (0, 1, 0, 0),
    "agent": (0, 0, 1, 0),
    "wilderness": (0, 0, 0, 1),
}
NUM_ACTIONS = 17
TROOP_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
LAND_ACTION = 1
SEA_ACTIONS = (2, 11, 12, 13, 14)

_ACTIONS: tuple[Action, ...] = (
    {"type": "noop"},
    {"type": "attack"},
    {"type": "boat_attack"},
    {"type": "retreat"},
    {"type": "build", "unitType": "city"},
    {"type": "build", "unitType": "factory"},
    {"type": "build", "unitType": "defense_post"},
    {"type": "build", "unitType": "port"},
    {"type": "build", "unitType": "sam_launcher"},
    {"type": "build", "unitType": "missile_silo"},
    {"type": "build", "unitType": "warship"},
    {"type": "launch_nuke", "nukeType": "atom_bomb"},
    {"type": "launch_nuke", "nukeType": "hydrogen_bomb"},
    {"type": "launch_nuke", "nukeType": "mirv"},
    {"type": "move_warship"},
    {"type": "upgrade"},
    {"type": "delete_unit"},
)

type ObservationArrays = dict[str, NDArray[np.float32 | np.int8]]


def feature_sizes(observation: ObservationMode) -> tuple[int, int]:
    """Return the widths of the self vector and each neighbour row."""
    return (40, 23) if observation == "human" else (34, 11)


def _attacking_share(stationed: float, attacking: float) -> float:
    total = stationed + attacking
    return attacking / total if total > 0 else 0.0


def _human_self(raw: Observation) -> tuple[float, ...]:
    threats = raw["incomingNukes"]
    ordered = (threats["atomBomb"], threats["hydrogenBomb"], threats["mirv"])
    nearest = min(
        (ticks for threat in ordered if (ticks := threat["ticksToImpact"]) is not None),
        default=None,
    )
    return (
        log1p(raw["maxTroops"]),
        _attacking_share(raw["myTroops"], raw["attackingTroops"]),
        *(log1p(threat["count"]) for threat in ordered),
        nearest / (nearest + 100) if nearest is not None else 1.0,
    )


def _human_neighbor(neighbor: Neighbor, own_gold: float) -> tuple[float, ...]:
    gold = log1p(neighbor["gold"])
    levels = neighbor["unitLevels"]
    return (
        gold,
        min(8, max(-8, gold - own_gold)),
        log1p(neighbor["maxTroops"]),
        _attacking_share(neighbor["troops"], neighbor["attackingTroops"]),
        float(neighbor["isAllied"]),
        log1p(levels["city"]),
        log1p(levels["factory"]),
        log1p(levels["port"]),
        log1p(levels["missileSilo"]),
        log1p(levels["samLauncher"]),
        log1p(levels["warship"]),
        log1p(levels["defensePost"]),
    )


@dataclass(frozen=True, slots=True)
class FeatureState:
    max_neighbors: int
    max_ticks: int | None
    neighbor_indices: Sequence[int]
    observation: ObservationMode = "fair"


def order_neighbors(
    raw_obs: Observation,
    max_neighbors: int,
    order: NeighborOrder,
    rng: np.random.Generator,
    player_ranks: Mapping[str, float],
) -> Sequence[int]:
    """Select in bridge order first, then permute only the selected indices."""
    kept = range(min(len(raw_obs["neighbors"]), max_neighbors))
    if order == "sorted":
        return kept
    if order == "shuffled":
        return rng.permutation(len(kept)).tolist()

    neighbors = raw_obs["neighbors"]
    # Reset supplies all player ranks. Each wilderness pocket gets a fresh rank.
    return sorted(
        kept,
        key=lambda i: (
            rng.random()
            if neighbors[i]["kind"] == "wilderness"
            else player_ranks[neighbors[i]["id"]]
        ),
    )


def build_observation(raw_obs: Observation, state: FeatureState) -> ObservationArrays:
    """Build features and apply the same selection and order to both target masks."""
    units = Counter(unit["type"] for unit in raw_obs["units"])
    tick = raw_obs["tick"]
    progress = min(tick / state.max_ticks, 1) if state.max_ticks else tick / (tick + 1000)
    own_troops = log1p(raw_obs["myTroops"])
    own_gold = log1p(raw_obs["myGold"])
    human = state.observation == "human"
    self_features = np.array(
        (
            raw_obs["territoryPct"],
            own_troops,
            own_gold,
            log1p(raw_obs["incomingAttacks"]),
            log1p(raw_obs["outgoingAttacks"]),
            *(log1p(units[unit]) for unit in UNIT_TYPES),
            raw_obs["hasSilo"],
            raw_obs["hasPort"],
            raw_obs["hasSAM"],
            log1p(raw_obs["numWarships"]),
            log1p(raw_obs["numNukes"]),
            progress,
            *(raw_obs["lastBuildResult"] == result for result in _BUILD_RESULTS),
            raw_obs["lastActionSucceeded"],
            log1p(len(raw_obs["neighbors"])),
            *(_human_self(raw_obs) if human else ()),
        ),
        dtype=np.float32,
    )
    neighbors = np.zeros(
        (state.max_neighbors, feature_sizes(state.observation)[1]), dtype=np.float32
    )
    neighbor_mask = np.zeros(state.max_neighbors, dtype=np.int8)
    neighbor_mask[: len(state.neighbor_indices)] = 1
    land_mask = np.zeros(state.max_neighbors, dtype=np.int8)
    sea_mask = np.zeros(state.max_neighbors, dtype=np.int8)
    land_available = sea_available = 0
    for row, raw_index in enumerate(state.neighbor_indices):
        neighbor = raw_obs["neighbors"][raw_index]
        troops = log1p(neighbor["troops"])
        neighbors[row] = (
            neighbor["tiles"] / raw_obs["totalMapTiles"],
            troops,
            min(8, max(-8, troops - own_troops)),
            neighbor["relation"],
            neighbor["isLandNeighbor"],
            neighbor["distance"],
            log1p(neighbor["borderLength"]),
            *_KIND_FEATURES[neighbor["kind"]],
            *(_human_neighbor(neighbor, own_gold) if human else ()),
        )
        land_mask[row] = land = raw_obs["landTargetMask"][raw_index]
        sea_mask[row] = sea = raw_obs["seaTargetMask"][raw_index]
        land_available |= land
        sea_available |= sea

    action_mask = np.asarray(raw_obs["actionMask"], dtype=np.int8)
    if not land_available:
        action_mask[LAND_ACTION] = 0
    if not sea_available:
        action_mask[list(SEA_ACTIONS)] = 0
    return {
        "self": self_features,
        "neighbors": neighbors,
        "neighbor_mask": neighbor_mask,
        "action_mask": action_mask,
        "land_target_mask": land_mask,
        "sea_target_mask": sea_mask,
    }


def decode_action(
    action: object,
    ordered_ids: Sequence[str],
    raw_obs: Observation,
    *,
    max_neighbors: int | None = None,
    info: dict[str, bool] | None = None,
) -> Action:
    """Decode to a bridge action and optionally write the invalid flag into step info.

    Targetless actions ignore the target slot, including padding. Pass
    max_neighbors to check the full MultiDiscrete bounds on that slot.
    """
    if info is not None:
        info["invalid_action"] = True
    if not isinstance(action, (np.ndarray, list, tuple)):
        return {"type": "noop"}
    try:
        kind, target, bucket = (index(value) for value in action)
    except (TypeError, ValueError):
        return {"type": "noop"}
    if not (
        0 <= kind < NUM_ACTIONS
        and raw_obs["actionMask"][kind]
        and target >= 0
        and (max_neighbors is None or target < max_neighbors)
        and 0 <= bucket < len(TROOP_FRACTIONS)
    ):
        return {"type": "noop"}

    decoded = _ACTIONS[kind].copy()
    if kind == LAND_ACTION or kind in SEA_ACTIONS:
        if target >= len(ordered_ids):
            return {"type": "noop"}
        target_id = ordered_ids[target]
        mask = raw_obs["landTargetMask"] if kind == LAND_ACTION else raw_obs["seaTargetMask"]
        for neighbor, allowed in zip(raw_obs["neighbors"], mask, strict=False):
            if neighbor["id"] == target_id and allowed:
                break
        else:
            return {"type": "noop"}
        decoded["targetPlayerId"] = target_id
        if kind in (LAND_ACTION, 2):
            decoded["troopFraction"] = TROOP_FRACTIONS[bucket]
    if info is not None:
        info["invalid_action"] = False
    return decoded


def encode_demonstration(
    action: Action, ordered_ids: Sequence[str], observation: ObservationArrays
) -> tuple[int, int, int] | None:
    """Encode an expert action if the pre-step policy view can select it."""
    template = {
        key: value
        for key, value in action.items()
        if key not in ("targetPlayerId", "troopFraction")
    }
    try:
        kind = next(i for i, candidate in enumerate(_ACTIONS) if candidate == template)
        if not observation["action_mask"][kind]:
            return None
        target = bucket = 0
        if kind == LAND_ACTION or kind in SEA_ACTIONS:
            target_id = action.get("targetPlayerId")
            if target_id is None:
                return None
            target = ordered_ids.index(target_id)
            mask = "land_target_mask" if kind == LAND_ACTION else "sea_target_mask"
            if not observation[mask][target]:
                return None
        if kind in (LAND_ACTION, 2):
            fraction = action.get("troopFraction")
            if fraction is None:
                return None
            bucket = TROOP_FRACTIONS.index(fraction)
    except (StopIteration, ValueError):
        return None
    return kind, target, bucket
