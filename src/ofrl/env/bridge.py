"""Typed JSON-lines client for the local headless OpenFront bridge."""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

HARNESS = Path(__file__).resolve().parents[3] / "vendor" / "openfront-rl"
PROTOCOL = "pari-passu/1"

type ActionType = Literal[
    "noop",
    "attack",
    "boat_attack",
    "retreat",
    "build",
    "launch_nuke",
    "move_warship",
    "upgrade",
    "delete_unit",
]
type Outcome = Literal["win", "loss", "timeout"]
type PlayerKind = Literal["agent", "nation", "tribe", "wilderness"]


class RewardWeights(TypedDict, total=False):
    win: float
    death: float
    kill: float
    territory: float


class TestNukeConfig(TypedDict):
    nation: int
    type: Literal["atomBomb", "hydrogenBomb", "mirv"]


class DemonstratorConfig(TypedDict):
    difficulty: Literal["Easy", "Medium", "Hard", "Impossible"]


class ResetConfig(TypedDict, total=False):
    map: str
    numAgents: int
    numNations: int
    numTribes: int
    difficulty: str
    potentialAlpha: float
    rewardWeights: RewardWeights
    maxTicks: int
    seed: int
    recordPath: str
    recordEveryTicks: int
    testNuke: TestNukeConfig
    demonstrator: DemonstratorConfig


class Action(TypedDict):
    type: ActionType

    targetPlayerId: NotRequired[str]
    troopFraction: NotRequired[float]
    unitType: NotRequired[str]
    nukeType: NotRequired[str]


class PlayerObservation(TypedDict):
    id: str
    name: str
    tiles: int
    troops: float
    alive: bool


class UnitLevels(TypedDict):
    city: int
    factory: int
    port: int
    missileSilo: int
    samLauncher: int
    warship: int
    defensePost: int


class NukeThreat(TypedDict):
    count: int
    ticksToImpact: int | None


class IncomingNukes(TypedDict):
    atomBomb: NukeThreat
    hydrogenBomb: NukeThreat
    mirv: NukeThreat


class Neighbor(PlayerObservation):
    relation: float
    isLandNeighbor: bool
    distance: float
    kind: PlayerKind
    borderLength: int
    gold: int
    maxTroops: float
    attackingTroops: float
    isAllied: bool
    unitLevels: UnitLevels


class PlayerSummary(PlayerObservation):
    isUs: bool


class UnitObservation(TypedDict):
    type: str
    tile: int
    x: int
    y: int


class BorderTile(TypedDict):
    ref: int
    x: int
    y: int


class Observation(TypedDict):
    tick: int
    alive: bool
    myTiles: int
    myTroops: float
    myGold: int
    maxTroops: float
    attackingTroops: float
    incomingNukes: IncomingNukes
    mapWidth: int
    mapHeight: int
    neighbors: list[Neighbor]
    units: list[UnitObservation]
    borderTiles: list[BorderTile]
    incomingAttacks: int
    outgoingAttacks: int
    allPlayers: list[PlayerSummary]
    totalMapTiles: int
    territoryPct: float
    hasSilo: bool
    hasPort: bool
    hasSAM: bool
    numWarships: int
    numNukes: int
    lastBuildResult: str
    lastActionSucceeded: bool
    actionMask: list[bool]
    landTargetMask: list[int]
    seaTargetMask: list[int]


class RewardComponents(TypedDict):
    killCredit: float
    deathPenalty: float
    winnerBonus: float
    potentialShaping: float


class GameInfo(TypedDict):
    anyAgentBeatBots: bool
    numAgentsAliveAtEnd: int
    tickCount: int
    winner: str | None
    outcome: list[Outcome | None]


class GameResponse(TypedDict):
    obs: list[Observation]
    rewards: list[float]
    rewardComponents: list[RewardComponents]
    dones: list[bool]
    terminated: list[bool]
    truncated: list[bool]
    gameDone: bool
    gameInfo: GameInfo


class LastAction(TypedDict):
    type: ActionType
    targetId: str | None
    troopFraction: float | None
    unitType: str | None
    succeeded: bool
    troopsSent: float


class EpisodeStats(TypedDict):
    actionCounts: dict[ActionType, int]
    successfulBuildCounts: dict[str, int]
    totalTroopsSent: float
    peakTerritoryShare: float
    ticksSurvived: int
    kills: int
    finalGold: int


class Decision(TypedDict):
    execution: str
    action: Action


class Demonstration(TypedDict):
    decisions: list[Decision]
    untranslated: dict[str, int]


class StepResponse(GameResponse):
    lastAction: list[LastAction]

    demonstration: NotRequired[Demonstration]
    episodeStats: NotRequired[list[EpisodeStats]]


class Bridge:
    """One local engine process, with one game active at a time."""

    def __init__(self, *, _test_nuke: bool = False) -> None:
        # A file lets stderr grow without filling a pipe and blocking the child.
        self._logs = tempfile.TemporaryDirectory(prefix="ofrl-")
        self._stderr = Path(self._logs.name) / "stderr.log"
        command = ["node", "--no-deprecation", "--import", "tsx", "../../engine/env_server.ts"]
        if _test_nuke:
            command.append("--test-nuke")
        try:
            with self._stderr.open("wb") as stderr:
                self._process = subprocess.Popen(
                    command,
                    cwd=HARNESS,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stderr,
                    # Terminal SIGINT belongs to the learner. Closing stdin also
                    # stops Node if its worker exits without calling close().
                    start_new_session=True,
                    encoding="utf-8",
                    bufsize=1,
                )
        except OSError as error:
            self._logs.cleanup()
            raise RuntimeError(f"Could not start OpenFront bridge in {HARNESS}: {error}") from error
        self._closed = False
        try:
            self.ready = self._read_response()
            if self.ready.get("status") != "ready" or self.ready.get("protocol") != PROTOCOL:
                raise RuntimeError(f"Unexpected OpenFront ready message: {self.ready}")
        except BaseException:
            self.close()
            raise

    def _process_error(self) -> RuntimeError:
        with suppress(subprocess.TimeoutExpired):
            self._process.wait(timeout=0.5)
        with self._stderr.open("rb") as stderr:
            size = stderr.seek(0, 2)
            stderr.seek(max(0, size - 2000))
            tail = stderr.read().decode("utf-8", errors="replace").strip()
        status = self._process.returncode
        return RuntimeError(f"OpenFront bridge stopped responding (exit status {status}).\n{tail}")

    def _read_response(self) -> dict[str, Any]:
        assert self._process.stdout is not None
        line = self._process.stdout.readline()
        if not line:
            raise self._process_error()
        try:
            response = json.loads(line)
        except ValueError as error:
            raise RuntimeError(f"Invalid OpenFront bridge response: {line[:200]}") from error
        if not isinstance(response, dict):
            raise RuntimeError(f"Expected an OpenFront response object: {line[:200]}")
        if "error" in response:
            raise RuntimeError(f"OpenFront bridge: {response['error']}")
        return response

    def _send(self, message: dict[str, object]) -> None:
        assert self._process.stdin is not None
        self._process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        self._process.stdin.flush()

    def _request(self, message: dict[str, object]) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("OpenFront bridge is closed")
        try:
            self._send(message)
        except OSError as error:
            raise self._process_error() from error
        return self._read_response()

    def reset(self, config: ResetConfig) -> GameResponse:
        if "recordPath" in config:
            config = {**config, "recordPath": str(Path(config["recordPath"]).absolute())}
        return cast(GameResponse, self._request({"cmd": "reset", "config": config}))

    def step(self, actions: Sequence[Action], ticks_per_step: int = 10) -> StepResponse:
        return cast(
            StepResponse,
            self._request(
                {"cmd": "step", "actions": list(actions), "ticksPerStep": ticks_per_step}
            ),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        assert self._process.stdin is not None
        assert self._process.stdout is not None
        try:
            with suppress(OSError):
                self._send({"cmd": "close"})
            with suppress(OSError):
                self._process.stdin.close()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        finally:
            self._process.stdout.close()
            self._logs.cleanup()

    def __enter__(self) -> Bridge:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


_BUILD = {
    4: "city",
    5: "factory",
    6: "defense_post",
    7: "port",
    8: "sam_launcher",
    9: "missile_silo",
    10: "warship",
}
_NUKE = {11: "atom_bomb", 12: "hydrogen_bomb", 13: "mirv"}


def random_action(obs: Observation, rng: random.Random) -> Action:
    """Sample an allowed action type, then a target from its full mask."""
    action = rng.choice([i for i, allowed in enumerate(obs["actionMask"]) if allowed])
    if action in (1, 2, 11, 12, 13, 14):
        mask = obs["landTargetMask"] if action == 1 else obs["seaTargetMask"]
        index = rng.choice([i for i, allowed in enumerate(mask) if allowed])
        target = obs["neighbors"][index]["id"]
        if action in (1, 2):
            return {
                "type": "attack" if action == 1 else "boat_attack",
                "targetPlayerId": target,
                "troopFraction": rng.choice((0.2, 0.4, 0.6, 0.8, 1.0)),
            }
        if action in _NUKE:
            return {"type": "launch_nuke", "targetPlayerId": target, "nukeType": _NUKE[action]}
        return {"type": "move_warship", "targetPlayerId": target}
    if action in _BUILD:
        return {"type": "build", "unitType": _BUILD[action]}
    if action == 3:
        return {"type": "retreat"}
    if action == 15:
        return {"type": "upgrade"}
    if action == 16:
        return {"type": "delete_unit"}
    return {"type": "noop"}
