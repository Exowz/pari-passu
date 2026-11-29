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

All feature arrays are float32. Masks are int8 with values 0 and 1.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import log1p
from operator import index

import numpy as np
from numpy.typing import NDArray

from ofrl.env.bridge import Action, Observation
from ofrl.env.config import NeighborOrder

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
SELF_FEATURES = 34
NEIGHBOR_FEATURES = 11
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


@dataclass(frozen=True, slots=True)
class FeatureState:
    max_neighbors: int
    max_ticks: int | None
    neighbor_indices: Sequence[int]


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
    self_features = np.array(
        (
            raw_obs["territoryPct"],
            own_troops,
            log1p(raw_obs["myGold"]),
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
        ),
        dtype=np.float32,
    )
    neighbors = np.zeros((state.max_neighbors, NEIGHBOR_FEATURES), dtype=np.float32)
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
