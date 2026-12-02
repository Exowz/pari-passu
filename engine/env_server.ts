/**
 * Headless OpenFront bridge. Adapted from vendor/openfront-rl/rl/env_server.ts
 * (AGPL-3.0). Run from the harness with node --import tsx.
 */
import { randomInt } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";
import { GameEnv, ServerConfig } from "../vendor/openfront-rl/src/core/configuration/Config";
import { DefaultConfig } from "../vendor/openfront-rl/src/core/configuration/DefaultConfig";
import { AttackExecution } from "../vendor/openfront-rl/src/core/execution/AttackExecution";
import { ConstructionExecution } from "../vendor/openfront-rl/src/core/execution/ConstructionExecution";
import { DeleteUnitExecution } from "../vendor/openfront-rl/src/core/execution/DeleteUnitExecution";
import { MirvExecution } from "../vendor/openfront-rl/src/core/execution/MIRVExecution";
import { MoveWarshipExecution } from "../vendor/openfront-rl/src/core/execution/MoveWarshipExecution";
import { NationExecution } from "../vendor/openfront-rl/src/core/execution/NationExecution";
import { NukeExecution } from "../vendor/openfront-rl/src/core/execution/NukeExecution";
import { RetreatExecution } from "../vendor/openfront-rl/src/core/execution/RetreatExecution";
import { SpawnExecution } from "../vendor/openfront-rl/src/core/execution/SpawnExecution";
import { TransportShipExecution } from "../vendor/openfront-rl/src/core/execution/TransportShipExecution";
import { UpgradeStructureExecution } from "../vendor/openfront-rl/src/core/execution/UpgradeStructureExecution";
import { WinCheckExecution } from "../vendor/openfront-rl/src/core/execution/WinCheckExecution";
import {
  Cell,
  Difficulty,
  Execution,
  isDifficulty,
  Game,
  GameMapSize,
  GameMapType,
  GameMode,
  GameType,
  Nation,
  Player,
  PlayerInfo,
  PlayerType,
  UnitType,
} from "../vendor/openfront-rl/src/core/game/Game";
import { createGame, GameImpl } from "../vendor/openfront-rl/src/core/game/GameImpl";
import { GameUpdateType } from "../vendor/openfront-rl/src/core/game/GameUpdates";
import { TileRef } from "../vendor/openfront-rl/src/core/game/GameMap";
import {
  genTerrainFromBin,
  Nation as ManifestNation,
  MapManifest,
} from "../vendor/openfront-rl/src/core/game/TerrainMapLoader";
import { UserSettings } from "../vendor/openfront-rl/src/core/game/UserSettings";
import { GameConfig } from "../vendor/openfront-rl/src/core/Schemas";

import { PseudoRandom } from "../vendor/openfront-rl/src/core/PseudoRandom";
import { OtherUnitType } from "../vendor/openfront-rl/src/core/StatsSchemas";
import type { DistanceBasedBezierCurve } from "../vendor/openfront-rl/src/core/utilities/Line";

const repositoryRoot = fileURLToPath(new URL("../", import.meta.url));
const harness = path.join(repositoryRoot, "vendor/openfront-rl");
const protocol = "pari-passu/1";

// ---------- Minimal ServerConfig stub (same pattern as TestServerConfig) ----------

class RLServerConfig implements ServerConfig {
  turnstileSiteKey() {
    return "";
  }
  turnstileSecretKey() {
    return "";
  }
  apiKey() {
    return "";
  }
  allowedFlares() {
    return undefined;
  }
  stripePublishableKey() {
    return "";
  }
  domain() {
    return "";
  }
  subdomain() {
    return "";
  }
  jwtAudience() {
    return "";
  }
  jwtIssuer() {
    return "";
  }
  async jwkPublicKey(): Promise<never> {
    throw new Error("Public keys are unavailable in headless games");
  }
  otelEnabled() {
    return false;
  }
  otelEndpoint() {
    return "";
  }
  otelAuthHeader() {
    return "";
  }
  turnIntervalMs() {
    return 100;
  }
  gameCreationRate() {
    return 0;
  }
  numWorkers() {
    return 1;
  }
  workerIndex() {
    return 0;
  }
  workerPath() {
    return "";
  }
  workerPort() {
    return 0;
  }
  workerPortByIndex() {
    return 0;
  }
  env() {
    return GameEnv.Dev;
  }
  adminToken() {
    return "";
  }
  adminHeader() {
    return "";
  }
  gitCommit() {
    return "rl";
  }
}

// ---------- Per-agent state ----------

type PlayerKind = "tribe" | "nation" | "agent";
type Outcome = "win" | "loss" | "timeout";

const LEVEL_KEYS = {
  [UnitType.City]: "city",
  [UnitType.Factory]: "factory",
  [UnitType.Port]: "port",
  [UnitType.MissileSilo]: "missileSilo",
  [UnitType.SAMLauncher]: "samLauncher",
  [UnitType.Warship]: "warship",
  [UnitType.DefensePost]: "defensePost",
} as const;
const LEVEL_TYPES = Object.keys(LEVEL_KEYS) as (keyof typeof LEVEL_KEYS)[];
type UnitLevels = Record<(typeof LEVEL_KEYS)[keyof typeof LEVEL_KEYS], number>;

const ZERO_LEVELS: Readonly<UnitLevels> = {
  city: 0,
  factory: 0,
  port: 0,
  missileSilo: 0,
  samLauncher: 0,
  warship: 0,
  defensePost: 0,
};

interface NukeThreat {
  count: number;
  ticksToImpact: number | null;
}

interface IncomingNukes {
  atomBomb: NukeThreat;
  hydrogenBomb: NukeThreat;
  mirv: NukeThreat;
}

interface Neighbor {
  id: string;
  name: string;
  tiles: number;
  troops: number;
  alive: boolean;
  relation: number;
  isLandNeighbor: boolean;
  distance: number;
  kind: PlayerKind | "wilderness";
  borderLength: number;
  // Public hover-panel gold balance, capacity and committed attack troops.
  gold: number;
  maxTroops: number;
  attackingTroops: number;
  // Whether this neighbour is allied with the observing agent.
  isAllied: boolean;
  // Finished structure and warship levels, matching PlayerView.totalUnitLevels.
  unitLevels: UnitLevels;
}

// Self also receives maxTroops and attackingTroops as above, plus incomingNukes.
// Each threat reports the number of live inbound projectiles of its type and
// the shortest remaining flight, in ticks (null when absent). The MIRV carrier
// flight ends at separation and individual warheads are a distinct unit type.
function emptyIncomingNukes(): IncomingNukes {
  return {
    atomBomb: { count: 0, ticksToImpact: null },
    hydrogenBomb: { count: 0, ticksToImpact: null },
    mirv: { count: 0, ticksToImpact: null },
  };
}

function attackingTroops(player: Player): number {
  return player.outgoingAttacks().reduce((sum, attack) => sum + attack.troops(), 0);
}

function unitLevels(player: Player): UnitLevels {
  const levels = { ...ZERO_LEVELS };
  for (const unit of player.units(...LEVEL_TYPES)) {
    if (!unit.isUnderConstruction()) {
      const type = unit.type() as keyof typeof LEVEL_KEYS;
      levels[LEVEL_KEYS[type]] += unit.level();
    }
  }
  return levels;
}

const curveLengths = new WeakMap<DistanceBasedBezierCurve, number>();

function remainingFlightTicks(curve: DistanceBasedBezierCurve, speed: number): number {
  let length = curveLengths.get(curve);
  if (length === undefined) {
    length = 0;
    const points = curve.getAllPoints();
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1];
      const b = points[i];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      length += Math.sqrt(dx * dx + dy * dy);
    }
    curveLengths.set(curve, length);
  }
  // PathFinder completes when the travelled distance strictly exceeds the path.
  const elapsed = Math.round(curve["totalDistance"] / speed);
  return Math.max(1, Math.floor(length / speed) + 1 - elapsed);
}

function incomingNukes(game: Game, player: Player): IncomingNukes {
  const threats = emptyIncomingNukes();
  if (!(game instanceof GameImpl)) return threats;
  for (const execution of game.executions()) {
    if (!(execution instanceof NukeExecution || execution instanceof MirvExecution)) continue;
    if (!execution.isActive()) continue;
    // Read flight state from the pinned core. Only report launched, visible
    // projectiles targeting territory currently owned by the observing player.
    const unit = execution instanceof NukeExecution ? execution.getNuke() : execution["nuke"];
    const target = unit?.targetTile();
    if (!unit?.isActive() || target === undefined || game.owner(target) !== player) continue;
    const type = unit.type();
    const threat = type === UnitType.AtomBomb
      ? threats.atomBomb
      : type === UnitType.HydrogenBomb
        ? threats.hydrogenBomb
        : type === UnitType.MIRV
          ? threats.mirv
          : null;
    if (!threat) continue;
    const finder = execution["pathFinder"];
    // NukeExecution publishes its trajectory on launch and moves on the
    // following tick, when the live curve is created. Preview it without mutation.
    const curve = finder["curve"] ?? finder["createCurve"](unit.tile(), target);
    const eta = remainingFlightTicks(curve, execution["speed"]);
    threat.count++;
    threat.ticksToImpact = Math.min(threat.ticksToImpact ?? eta, eta);
  }
  return threats;
}

interface LastAction {
  type: RLAction["type"];
  targetId: string | null;
  troopFraction: number | null;
  unitType: string | null;
  // Whether the command was accepted. Attacks also confirm the actual dispatch.
  succeeded: boolean;
  troopsSent: number;
}

interface AgentState {
  id: string;
  player: Player | null;
  prevAliveOpponents: number;
  prevTerritoryPct: number;
  lastBuildResult: "success" | "invalid_tile" | "no_tile" | "no_port" | "none";
  wildernessBorderCache: Map<string, TileRef[]>;
  cachedWilderness: Neighbor[];
  wildernessLastTick: number;
  cachedOurCentroids: Array<{ x: number; y: number }>;
  ourCentroidsLastTick: number;
  diedOnTick: number | null;
  lastAction: LastAction;
  actionCounts: Partial<Record<RLAction["type"], number>>;
  builtUnits: Partial<Record<OtherUnitType, number>>;
  totalTroopsSent: number;
  peakTiles: number;
  kills: Set<string>;
}

function playerKind(player: Player): PlayerKind {
  switch (player.type()) {
    case PlayerType.Bot: return "tribe";
    case PlayerType.Nation: return "nation";
    default: return "agent";
  }
}

let game: Game | null = null;
let agents: AgentState[] = [];
let agentById = new Map<string, AgentState>();
let opponents: Player[] = [];
let tickCount = 0;
let totalTiles = 0;
let numOpponentsAtStart = 0;
let rewardWeights: RewardWeights;
let maxTicks = Infinity;
let rng: PseudoRandom;
let anyAgentBeatBots = false;
let finalResponse: ReturnType<typeof stepResponse> | null = null;
let replay: Replay | null = null;
const WILDERNESS_RECOMPUTE_INTERVAL = 10;
const OUR_CENTROIDS_RECOMPUTE_INTERVAL = 50;

// ---------- Helper: Load map ----------

async function loadMap(mapName: string) {
  const mapsDirs = [
    path.join(harness, "tests/testdata/maps"),
    path.join(harness, "resources/maps"),
  ];
  let mapDir = "";
  for (const dir of mapsDirs) {
    const candidate = path.join(dir, mapName);
    if (fs.existsSync(candidate)) {
      mapDir = candidate;
      break;
    }
  }
  if (!mapDir) {
    const allMaps = mapsDirs.flatMap((d) =>
      fs.existsSync(d) ? fs.readdirSync(d) : [],
    );
    throw new Error(
      `Map not found: ${mapName}. Available: ${allMaps.join(", ")}`,
    );
  }

  const mapBin = fs.readFileSync(path.join(mapDir, "map.bin"));
  const miniMapBin = fs.readFileSync(path.join(mapDir, "map4x.bin"));
  const manifest = JSON.parse(
    fs.readFileSync(path.join(mapDir, "manifest.json"), "utf8"),
  ) as MapManifest;

  const gameMap = await genTerrainFromBin(manifest.map, mapBin);
  const miniGameMap = await genTerrainFromBin(manifest.map4x, miniMapBin);
  return { gameMap, miniGameMap, manifestNations: manifest.nations ?? [] };
}

// ---------- Zombie observation (for dead agents) ----------

function zombieObservation() {
  const width = game?.width() ?? 0;
  const height = game?.height() ?? 0;
  return {
    tick: tickCount,
    alive: false,
    myTiles: 0,
    myTroops: 0,
    myGold: 0,
    maxTroops: 0,
    attackingTroops: 0,
    incomingNukes: emptyIncomingNukes(),
    mapWidth: width,
    mapHeight: height,
    neighbors: [] as Neighbor[],
    units: [],
    borderTiles: [],
    incomingAttacks: 0,
    outgoingAttacks: 0,
    allPlayers: [],
    totalMapTiles: width * height,
    territoryPct: 0,
    hasSilo: false,
    hasPort: false,
    hasSAM: false,
    numWarships: 0,
    numNukes: 0,
    lastBuildResult: "none",
    lastActionSucceeded: false,
    // Action mask: only NOOP valid
    actionMask: [
      true,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
      false,
    ],
    landTargetMask: [] as number[],
    seaTargetMask: [] as number[],
  };
}

// ---------- Observation extraction (per agent) ----------

function getObservation(agent: AgentState) {
  if (!game || !agent.player || !agent.player.isAlive()) {
    return zombieObservation();
  }
  const rlPlayer = agent.player;

  const width = game.width();
  const height = game.height();

  const myTiles = rlPlayer.numTilesOwned();
  const myTroops = rlPlayer.troops();
  const myGold = Number(rlPlayer.gold());
  const alive = rlPlayer.isAlive();

  // Count each of our border tiles once per adjacent owner. Reuse the
  // same traversal to find unowned land when refreshing the wilderness cache.
  const borderSet = rlPlayer.borderTiles();
  const refreshWilderness =
    tickCount - agent.wildernessLastTick >= WILDERNESS_RECOMPUTE_INTERVAL;
  const fringeToOurBorder = refreshWilderness ? new Map<TileRef, TileRef[]>() : null;
  const borderLengths = new Map<number, number>();
  const lastContact = new Map<number, TileRef>();
  const myId = rlPlayer.smallID();
  let hasCoast = false;
  for (const tile of borderSet) {
    for (const adjacent of game.neighbors(tile)) {
      const owner = game.ownerID(adjacent);
      if (owner === myId) continue;
      if (owner !== 0) {
        if (lastContact.get(owner) !== tile) {
          lastContact.set(owner, tile);
          borderLengths.set(owner, (borderLengths.get(owner) ?? 0) + 1);
        }
      } else if (!hasCoast || fringeToOurBorder) {
        if (!game.isLand(adjacent)) {
          hasCoast = true;
        } else if (fringeToOurBorder) {
          const border = fringeToOurBorder.get(adjacent);
          if (border) border.push(tile);
          else fringeToOurBorder.set(adjacent, [tile]);
        }
      }
    }
  }

  const neighbors: Neighbor[] = [];
  for (const player of game.players()) {
    if (player === rlPlayer) continue;
    const borderLength = borderLengths.get(player.smallID()) ?? 0;
    neighbors.push({
      id: player.id(),
      name: player.name(),
      tiles: player.numTilesOwned(),
      troops: player.troops(),
      alive: true,
      relation: rlPlayer.relation(player),
      isLandNeighbor: borderLength > 0,
      distance: 1,
      kind: playerKind(player),
      borderLength,
      gold: Number(player.gold()),
      maxTroops: game.config().maxTroops(player),
      attackingTroops: attackingTroops(player),
      isAllied: rlPlayer.isAlliedWith(player),
      unitLevels: unitLevels(player),
    });
  }

  if (fringeToOurBorder) {
    agent.wildernessLastTick = tickCount;
    const newBorderCache = new Map<string, TileRef[]>();
    const newNeighbors: Neighbor[] = [];
    const visited = new Set<TileRef>();
    let ccIndex = 0;
    const SIZE_EST_DEPTH = 3;

    for (const seed of fringeToOurBorder.keys()) {
      if (visited.has(seed)) continue;
      visited.add(seed);

      const ccFringe: TileRef[] = [seed];
      const queue: TileRef[] = [seed];
      const ourBorderSet = new Set<TileRef>();

      while (queue.length > 0) {
        const curr = queue.pop()!;
        for (const bt of fringeToOurBorder.get(curr) || []) {
          ourBorderSet.add(bt);
        }
        for (const n of game.neighbors(curr)) {
          if (!visited.has(n) && fringeToOurBorder.has(n)) {
            visited.add(n);
            ccFringe.push(n);
            queue.push(n);
          }
        }
      }

      const sizeVisited = new Set<TileRef>(ccFringe);
      let frontier = ccFringe;
      for (let d = 0; d < SIZE_EST_DEPTH; d++) {
        const nextFrontier: TileRef[] = [];
        for (const t of frontier) {
          for (const n of game.neighbors(t)) {
            if (!sizeVisited.has(n) && game.isLand(n) && !game.hasOwner(n)) {
              sizeVisited.add(n);
              nextFrontier.push(n);
            }
          }
        }
        frontier = nextFrontier;
      }

      // Wilderness CC IDs are per-agent-scoped so they don't collide between
      // agents (each agent has its own wildernessBorderCache).
      const ccId = `wilderness_${agent.id}_${ccIndex++}`;
      newBorderCache.set(ccId, Array.from(ourBorderSet));

      newNeighbors.push({
        id: ccId,
        name: "Wilderness",
        tiles: sizeVisited.size,
        troops: 0,
        alive: true,
        relation: 0,
        isLandNeighbor: true,
        distance: 0,
        kind: "wilderness",
        borderLength: ourBorderSet.size,
        gold: 0,
        maxTroops: 0,
        attackingTroops: 0,
        isAllied: false,
        unitLevels: ZERO_LEVELS,
      });
    }

    agent.cachedWilderness = newNeighbors;
    agent.wildernessBorderCache = newBorderCache;
  }

  for (const neighbor of agent.cachedWilderness) neighbors.push(neighbor);

  // ---- Our territory CC centroids (per-agent cache) ----
  if (
    tickCount - agent.ourCentroidsLastTick >=
    OUR_CENTROIDS_RECOMPUTE_INTERVAL
  ) {
    agent.ourCentroidsLastTick = tickCount;
    const ourBorder = rlPlayer.borderTiles();
    agent.cachedOurCentroids = [];
    if (ourBorder.size > 0) {
      const borderSet = ourBorder;
      const visited = new Set<TileRef>();
      const myId = game.ownerID(ourBorder.values().next().value!);
      for (const seed of ourBorder) {
        if (visited.has(seed)) continue;
        visited.add(seed);
        let sx = 0;
        let sy = 0;
        let count = 0;
        const queue: TileRef[] = [seed];
        while (queue.length > 0) {
          const curr = queue.pop()!;
          sx += game.x(curr);
          sy += game.y(curr);
          count++;
          for (const adj of game.neighbors(curr)) {
            if (visited.has(adj)) continue;
            if (borderSet.has(adj)) {
              visited.add(adj);
              queue.push(adj);
            } else if (game.ownerID(adj) === myId) {
              for (const adj2 of game.neighbors(adj)) {
                if (!visited.has(adj2) && borderSet.has(adj2)) {
                  visited.add(adj2);
                  queue.push(adj2);
                }
              }
            }
          }
        }
        agent.cachedOurCentroids.push({ x: sx / count, y: sy / count });
      }
    }
  }

  // Distance to each non-wilderness neighbor
  const mapDiag = width + height;
  for (const nb of neighbors) {
    if (nb.kind === "wilderness") continue;
    const opponent = game.player(nb.id);
    if (!opponent) continue;
    const theirBorder = opponent.borderTiles();
    if (theirBorder.size === 0 || agent.cachedOurCentroids.length === 0)
      continue;
    let minDist = mapDiag;
    for (const t of theirBorder) {
      const tx = game.x(t);
      const ty = game.y(t);
      for (const c of agent.cachedOurCentroids) {
        const d = Math.abs(tx - c.x) + Math.abs(ty - c.y);
        if (d < minDist) minDist = d;
      }
    }
    nb.distance = minDist / mapDiag;
  }

  neighbors.sort((a, b) => {
    if (a.isLandNeighbor !== b.isLandNeighbor) return a.isLandNeighbor ? -1 : 1;
    return b.tiles - a.tiles;
  });

  // Our units
  const units = rlPlayer.units().map((u) => ({
    type: u.type(),
    tile: u.tile(),
    x: game!.x(u.tile()),
    y: game!.y(u.tile()),
  }));

  // Preserve the upstream cap on the tile sample, independent of target masks.
  const borderTilesArr: { x: number; y: number; ref: TileRef }[] = [];
  for (const t of borderSet) {
    if (borderTilesArr.length > 200) break;
    borderTilesArr.push({ x: game.x(t), y: game.y(t), ref: t });
  }

  // Incoming/outgoing attacks
  const incoming = rlPlayer.incomingAttacks().length;
  const outgoing = rlPlayer.outgoingAttacks().length;

  // All players summary
  const allPlayers = game.players().map((p) => ({
    id: p.id(),
    name: p.name(),
    tiles: p.numTilesOwned(),
    troops: p.troops(),
    alive: p.isAlive(),
    isUs: p.id() === rlPlayer.id(),
  }));

  // Unit type counts
  const hasSilo = units.some((u) => u.type === UnitType.MissileSilo);
  const hasPort = units.some((u) => u.type === UnitType.Port);
  const hasSAM = units.some((u) => u.type === UnitType.SAMLauncher);
  const numWarships = units.filter((u) => u.type === UnitType.Warship).length;
  const numNukes = units.filter(
    (u) =>
      u.type === UnitType.AtomBomb ||
      u.type === UnitType.HydrogenBomb ||
      u.type === UnitType.MIRV,
  ).length;

  // Affordability flags tell the model what it can actually build right now
  // Uses canBuild on a random border tile as a proxy (checks gold + unit constraints)
  const sampleTile =
    borderTilesArr.length > 0
      ? borderTilesArr[rng.nextInt(0, borderTilesArr.length)].ref
      : null;
  const canAffordCity =
    sampleTile !== null &&
    rlPlayer.canBuild(UnitType.City, sampleTile) !== false;
  const canAffordDefense =
    sampleTile !== null &&
    rlPlayer.canBuild(UnitType.DefensePost, sampleTile) !== false;
  const canAffordFactory =
    sampleTile !== null &&
    rlPlayer.canBuild(UnitType.Factory, sampleTile) !== false;
  const canAffordPort =
    sampleTile !== null &&
    rlPlayer.canBuild(UnitType.Port, sampleTile) !== false;
  const canAffordSilo =
    sampleTile !== null &&
    rlPlayer.canBuild(UnitType.MissileSilo, sampleTile) !== false;
  const canAffordSAM =
    sampleTile !== null &&
    rlPlayer.canBuild(UnitType.SAMLauncher, sampleTile) !== false;
  const canAffordWarship =
    sampleTile !== null &&
    rlPlayer.canBuild(UnitType.Warship, sampleTile) !== false;

  // Nuke affordability (need silo + gold)
  const canAffordAtom = hasSilo && myGold >= 750_000;
  const canAffordHBomb = hasSilo && myGold >= 5_000_000;
  const canAffordMIRV = hasSilo && myGold >= 10_000_000;

  const hasTroops = myTroops > 10;
  const hasOutgoingAttacks = outgoing > 0;
  const hasUnits = units.length > 0;
  const canDelete = hasUnits && rlPlayer.canDeleteUnit();

  // Per-target masks: which neighbors are valid targets for land vs sea actions
  const landTargetMask: number[] = [];
  const seaTargetMask: number[] = [];
  const canReachBySea = hasCoast || hasPort;
  for (const neighbor of neighbors) {
    const wilderness = neighbor.kind === "wilderness";
    const notAllied = wilderness || !rlPlayer.isAlliedWith(game.player(neighbor.id));
    landTargetMask.push(Number(neighbor.isLandNeighbor && notAllied));
    seaTargetMask.push(Number(!wilderness && notAllied && canReachBySea));
  }
  const hasAttackableNeighbor = landTargetMask.some((v) => v === 1);
  const hasAttackableBySeaNeighbor = seaTargetMask.some((v) => v === 1);

  // Action mask: 17 booleans, true = action is valid right now
  // Indices match env.py action IDs exactly
  const actionMask = [
    true, // 0: NOOP
    hasAttackableNeighbor && hasTroops, // 1: ATTACK
    hasAttackableBySeaNeighbor && hasTroops, // 2: BOAT_ATTACK
    hasOutgoingAttacks, // 3: RETREAT
    canAffordCity, // 4: BUILD_CITY
    canAffordFactory, // 5: BUILD_FACTORY
    canAffordDefense, // 6: BUILD_DEFENSE
    canAffordPort && hasCoast, // 7: BUILD_PORT
    canAffordSAM, // 8: BUILD_SAM
    canAffordSilo, // 9: BUILD_SILO
    canAffordWarship && hasPort, // 10: BUILD_WARSHIP
    canAffordAtom && hasAttackableBySeaNeighbor, // 11: LAUNCH_ATOM
    canAffordHBomb && hasAttackableBySeaNeighbor, // 12: LAUNCH_HBOMB
    canAffordMIRV && hasAttackableBySeaNeighbor, // 13: LAUNCH_MIRV
    numWarships > 0 && hasAttackableBySeaNeighbor, // 14: MOVE_WARSHIP
    hasUnits && myGold >= 50_000, // 15: UPGRADE
    canDelete, // 16: DELETE_UNIT
  ];

  return {
    tick: tickCount,
    alive,
    myTiles,
    myTroops,
    myGold,
    maxTroops: game.config().maxTroops(rlPlayer),
    attackingTroops: attackingTroops(rlPlayer),
    incomingNukes: incomingNukes(game, rlPlayer),
    mapWidth: width,
    mapHeight: height,
    neighbors,
    units,
    borderTiles: borderTilesArr,
    incomingAttacks: incoming,
    outgoingAttacks: outgoing,
    allPlayers,
    totalMapTiles: width * height,
    territoryPct: myTiles / (width * height),
    hasSilo,
    hasPort,
    hasSAM,
    numWarships,
    numNukes,
    lastBuildResult: agent.lastBuildResult,
    lastActionSucceeded: agent.lastAction.succeeded,
    actionMask,
    landTargetMask,
    seaTargetMask,
  };
}

// ---------- Reward calculation (per agent) ----------

interface RewardComponents {
  killCredit: number;
  deathPenalty: number;
  winnerBonus: number;
  potentialShaping: number;
}

function emptyReward(): RewardComponents {
  return { killCredit: 0, deathPenalty: 0, winnerBonus: 0, potentialShaping: 0 };
}

function calculateReward(
  agent: AgentState,
  outcome: Outcome | null,
  alivePlayers: number,
  stepStart: number,
): RewardComponents {
  const components = emptyReward();
  if (agent.diedOnTick !== null && agent.diedOnTick <= stepStart) return components;

  const alive = agent.diedOnTick === null;
  const aliveOpponents = alivePlayers - Number(alive);
  const newlyDead = agent.prevAliveOpponents - aliveOpponents;
  if (newlyDead > 0) {
    components.killCredit = rewardWeights.kill * newlyDead / numOpponentsAtStart;
  }
  agent.prevAliveOpponents = aliveOpponents;

  if (!alive) {
    components.deathPenalty = rewardWeights.death;
  } else {
    const currentPct = agent.player!.numTilesOwned() / totalTiles;
    components.potentialShaping =
      rewardWeights.territory * (currentPct - agent.prevTerritoryPct);
    agent.prevTerritoryPct = currentPct;
    if (outcome === "win") components.winnerBonus = rewardWeights.win;
  }
  return components;
}

// ---------- Action execution ----------

interface RLAction {
  type:
    | "attack"
    | "boat_attack"
    | "retreat"
    | "build"
    | "launch_nuke"
    | "move_warship"
    | "upgrade"
    | "delete_unit"
    | "noop";
  targetPlayerId?: string;
  troopFraction?: number;
  unitType?: string;
  nukeType?: string;
}

function findClosestBorderTile(
  agent: AgentState,
  target: Player,
): TileRef | null {
  if (!game || !agent.player) return null;
  const borderArr = Array.from(agent.player.borderTiles());
  if (borderArr.length === 0) return null;
  const targetTiles = Array.from(target.borderTiles());
  if (targetTiles.length === 0) return null;

  const targetCenter = targetTiles[Math.floor(targetTiles.length / 2)];
  let bestTile = borderArr[0];
  let bestDist = Infinity;
  for (const bt of borderArr) {
    const d = game.manhattanDist(bt, targetCenter);
    if (d < bestDist) {
      bestDist = d;
      bestTile = bt;
    }
  }
  return bestTile;
}

/**
 * Pick the best tile for building a given unit type, relative to this agent's
 * territory.
 */
function pickBuildTile(agent: AgentState, unitType: UnitType): TileRef | null {
  if (!game || !agent.player) return null;
  const rlPlayer = agent.player;

  const borders = Array.from(rlPlayer.borderTiles());
  if (borders.length === 0) return null;

  const enemyBorders: TileRef[] = [];
  for (const n of rlPlayer.neighbors()) {
    if (n.isPlayer()) {
      const nb = Array.from((n as Player).borderTiles());
      for (let i = 0; i < Math.min(nb.length, 50); i++) {
        enemyBorders.push(nb[i]);
      }
    }
  }

  const scored = borders.map((t) => {
    let minEnemyDist = Infinity;
    for (const eb of enemyBorders) {
      const d = game!.manhattanDist(t, eb);
      if (d < minEnemyDist) minEnemyDist = d;
    }
    if (minEnemyDist === Infinity) {
      const cx = game!.width() / 2;
      const cy = game!.height() / 2;
      const tx = game!.x(t);
      const ty = game!.y(t);
      minEnemyDist = Math.abs(tx - cx) + Math.abs(ty - cy);
    }
    return { tile: t, dist: minEnemyDist };
  });

  scored.sort((a, b) => a.dist - b.dist);

  switch (unitType) {
    case UnitType.City:
    case UnitType.Factory: {
      const safeTiles = scored.slice(Math.floor(scored.length * 0.8));
      if (safeTiles.length === 0)
        return scored[scored.length - 1]?.tile ?? null;
      return safeTiles[rng.nextInt(0, safeTiles.length)].tile;
    }

    case UnitType.DefensePost:
    case UnitType.SAMLauncher: {
      const lo = Math.floor(scored.length * 0.2);
      const hi = Math.floor(scored.length * 0.4);
      const defTiles = scored.slice(lo, Math.max(hi, lo + 1));
      if (defTiles.length === 0)
        return scored[Math.floor(scored.length * 0.3)]?.tile ?? null;
      return defTiles[rng.nextInt(0, defTiles.length)].tile;
    }

    case UnitType.MissileSilo: {
      const lo = Math.floor(scored.length * 0.4);
      const hi = Math.floor(scored.length * 0.6);
      const siloTiles = scored.slice(lo, Math.max(hi, lo + 1));
      if (siloTiles.length === 0)
        return scored[Math.floor(scored.length * 0.5)]?.tile ?? null;
      return siloTiles[rng.nextInt(0, siloTiles.length)].tile;
    }

    case UnitType.Port: {
      const shuffled = rng.shuffleArray(scored);
      for (const s of shuffled.slice(0, 20)) {
        if (rlPlayer.canBuild(unitType, s.tile) !== false) {
          return s.tile;
        }
      }
      return scored[0]?.tile ?? null;
    }

    default:
      return borders[rng.nextInt(0, borders.length)];
  }
}

const buildUnits: Readonly<Record<string, OtherUnitType | undefined>> = {
  city: UnitType.City,
  factory: UnitType.Factory,
  port: UnitType.Port,
  defense_post: UnitType.DefensePost,
  sam_launcher: UnitType.SAMLauncher,
  missile_silo: UnitType.MissileSilo,
  warship: UnitType.Warship,
};

const nukeUnits: Readonly<Record<string,
  UnitType.AtomBomb | UnitType.HydrogenBomb | UnitType.MIRV | undefined
>> = {
  atom_bomb: UnitType.AtomBomb,
  hydrogen_bomb: UnitType.HydrogenBomb,
  mirv: UnitType.MIRV,
};

interface Demonstration {
  decisions: { execution: string; action: RLAction }[];
  untranslated: Record<string, number>;
}

function emptyDemonstration(): Demonstration {
  return { decisions: [], untranslated: {} };
}

// Keep the demonstrator's difficulty local to its behavior and intercept only
// executions it schedules. The real game still initializes and runs each one.
class Demonstrator extends NationExecution {
  private sourceGame: Game | null = null;
  private started = false;

  constructor(
    gameId: string,
    player: PlayerInfo,
    private readonly difficulty: Difficulty,
    private readonly capture: (execution: Execution) => void,
  ) {
    super(gameId, new Nation(undefined, player));
  }

  override init(game: Game) {
    this.sourceGame = game;
  }

  private start(game: Game) {
    const config = game.config();
    const settings = { ...config.gameConfig(), difficulty: this.difficulty };
    const localConfig = Object.create(config) as typeof config;
    localConfig.gameConfig = () => settings;
    const capture = this.capture;
    super.init(new Proxy(game, {
      get(target, key, receiver) {
        if (key === "config") return () => localConfig;
        if (key === "addExecution") return (execution: Execution) => {
          capture(execution);
          target.addExecution(execution);
        };
        const value = Reflect.get(target, key, receiver);
        return typeof value === "function" ? value.bind(target) : value;
      },
    }));
  }

  override tick(ticks: number) {
    // SpawnExecution already placed the human player.
    if (!this.sourceGame || this.sourceGame.inSpawnPhase()) return;
    if (!this.started) {
      this.start(this.sourceGame);
      this.started = true;
    }
    super.tick(ticks);
  }
}

const troopFractions = [0.2, 0.4, 0.6, 0.8, 1.0] as const;

function troopBucket(amount: number, player: Player): number {
  const ratio = amount / player.troops();
  return troopFractions.reduce((best, fraction) =>
    Math.abs(fraction - ratio) < Math.abs(best - ratio) ? fraction : best,
  );
}

// These constructor fields are private in the pinned engine. Read them
// before init, when they still describe the requested action.
function translateDecision(
  execution: Execution,
  player: Player,
  currentGame: Game,
  neighbors: readonly Neighbor[],
): RLAction | undefined {
  const targetAt = (tile: TileRef) => currentGame.owner(tile).id();
  const targeted = (action: RLAction, target: string | null) =>
    target !== null && neighbors.some((neighbor) => neighbor.id === target)
      ? { ...action, targetPlayerId: target }
      : undefined;
  if (execution instanceof AttackExecution) {
    const { startTroops } = execution as unknown as { startTroops: number | null };
    if (startTroops === null) return;
    let target = execution.targetID();
    if (target === currentGame.terraNullius().id() || target === null) {
      // The nation expands into unclaimed land without selecting a pocket.
      const pockets = neighbors.filter((neighbor) => neighbor.kind === "wilderness");
      if (pockets.length !== 1) return;
      target = pockets[0].id;
    }
    return targeted({ type: "attack", troopFraction: troopBucket(startTroops, player) }, target);
  }
  if (execution instanceof TransportShipExecution) {
    const { ref, troops } = execution as unknown as { ref: TileRef; troops: number };
    return targeted({ type: "boat_attack", troopFraction: troopBucket(troops, player) }, targetAt(ref));
  }
  if (execution instanceof ConstructionExecution) {
    const { constructionType, tile } = execution as unknown as {
      constructionType: UnitType;
      tile: TileRef;
    };
    const unitType = Object.keys(buildUnits).find((key) => buildUnits[key] === constructionType);
    if (unitType) return { type: "build", unitType };
    const nukeType = Object.keys(nukeUnits).find((key) => nukeUnits[key] === constructionType);
    if (nukeType) return targeted({ type: "launch_nuke", nukeType }, targetAt(tile));
  }
  if (execution instanceof RetreatExecution) return { type: "retreat" };
  if (execution instanceof UpgradeStructureExecution) return { type: "upgrade" };
  if (execution instanceof DeleteUnitExecution) return { type: "delete_unit" };
  if (execution instanceof MoveWarshipExecution) {
    const { position } = execution as unknown as { position: TileRef };
    return targeted({ type: "move_warship" }, targetAt(position));
  }
  if (execution instanceof MirvExecution) {
    const { dst } = execution as unknown as { dst: TileRef };
    return targeted({ type: "launch_nuke", nukeType: "mirv" }, targetAt(dst));
  }
  if (execution instanceof NukeExecution) {
    const { dst, nukeType: unit } = execution as unknown as { dst: TileRef; nukeType: UnitType };
    const nukeType = Object.keys(nukeUnits).find((key) => nukeUnits[key] === unit);
    if (nukeType) return targeted({ type: "launch_nuke", nukeType }, targetAt(dst));
  }
}

let demonstration: Demonstration | null = null;
let demonstratorNeighbors: readonly Neighbor[] = [];

function captureDecision(execution: Execution) {
  const agent = agents[0];
  if (!demonstration || !game || !agent?.player) return;
  const name = execution.constructor.name;
  const action = translateDecision(execution, agent.player, game, demonstratorNeighbors);
  if (!action) {
    demonstration.untranslated[name] = (demonstration.untranslated[name] ?? 0) + 1;
    return;
  }
  const lastAction = describeAction(action);
  if (!demonstration.decisions.length) {
    agent.lastAction = lastAction;
    if (action.type === "build") agent.lastBuildResult = "success";
  }
  if (action.type === "attack" || action.type === "boat_attack") {
    trackAttack(execution, agent, agent.player, lastAction);
  } else {
    lastAction.succeeded = true;
  }
  agent.actionCounts[action.type] = (agent.actionCounts[action.type] ?? 0) + 1;
  demonstration.decisions.push({ execution: name, action });
}

function describeAction(action: RLAction): LastAction {
  const attack = action.type === "attack" || action.type === "boat_attack";
  return {
    type: action.type,
    targetId: action.targetPlayerId ?? null,
    troopFraction: attack ? Math.max(0.1, Math.min(1, action.troopFraction ?? 0.5)) : null,
    unitType: action.type === "launch_nuke" ? action.nukeType ?? null : action.unitType ?? null,
    succeeded: false,
    troopsSent: 0,
  };
}

// Both attack executions deduct troops in init, after the engine's validation.
// Measure only that deduction, excluding combat, troop growth and boat landings.
function trackAttack(
  execution: Execution, agent: AgentState, player: Player, action = agent.lastAction,
) {
  const init = execution.init.bind(execution);
  execution.init = (g, ticks) => {
    const before = player.troops();
    init(g, ticks);
    action.troopsSent = before - player.troops();
    action.succeeded = action.troopsSent > 0;
    agent.totalTroopsSent += action.troopsSent;
  };
  return execution;
}

function executeAction(agent: AgentState, action: RLAction) {
  agent.lastAction = describeAction(action);
  agent.lastBuildResult = "none";
  if (!game || !agent.player?.isAlive()) return;
  const rlPlayer = agent.player;
  agent.actionCounts[action.type] = (agent.actionCounts[action.type] ?? 0) + 1;

  switch (action.type) {
    case "attack": {
      if (!action.targetPlayerId) break;

      const fraction = agent.lastAction.troopFraction!;
      const troops = Math.floor(rlPlayer.troops() * fraction);
      if (troops < 10) break;

      if (action.targetPlayerId.startsWith("wilderness_")) {
        const borderTiles = agent.wildernessBorderCache.get(
          action.targetPlayerId,
        );
        if (!borderTiles || borderTiles.length === 0) break;
        const sourceTile = borderTiles[rng.nextInt(0, borderTiles.length)];
        game.addExecution(
          trackAttack(new AttackExecution(troops, rlPlayer, null, sourceTile, true), agent, rlPlayer),
        );
      } else {
        if (!game.hasPlayer(action.targetPlayerId)) break;
        const target = game.player(action.targetPlayerId);
        if (!target.isAlive()) break;
        const tile = findClosestBorderTile(agent, target);
        if (tile === null) break;
        game.addExecution(
          trackAttack(new AttackExecution(troops, rlPlayer, target.id(), tile, true), agent, rlPlayer),
        );
      }
      break;
    }

    case "boat_attack": {
      if (!action.targetPlayerId || !game.hasPlayer(action.targetPlayerId))
        break;
      const target = game.player(action.targetPlayerId);
      if (!target.isAlive()) break;

      const fraction = agent.lastAction.troopFraction!;
      const troops = Math.floor(rlPlayer.troops() * fraction);
      if (troops < 10) break;

      const ports = rlPlayer.units().filter((u) => u.type() === UnitType.Port);
      if (ports.length === 0) break;

      const targetBorder = Array.from(target.borderTiles());
      if (targetBorder.length === 0) break;
      const dst = targetBorder[Math.floor(targetBorder.length / 2)];

      game.addExecution(trackAttack(new TransportShipExecution(rlPlayer, dst, troops), agent, rlPlayer));
      break;
    }

    case "retreat": {
      const attacks = rlPlayer.outgoingAttacks();
      if (attacks.length === 0) break;
      const attack = attacks[attacks.length - 1];
      if (!attack.retreating()) {
        game.addExecution(new RetreatExecution(rlPlayer, attack.id()));
        agent.lastAction.succeeded = true;
      }
      break;
    }

    case "build": {
      if (!action.unitType) break;
      const ut = buildUnits[action.unitType];
      if (!ut) break;

      if (ut === UnitType.Warship) {
        const ports = rlPlayer
          .units()
          .filter((u) => u.type() === UnitType.Port);
        if (ports.length === 0) {
          agent.lastBuildResult = "no_port";
          break;
        }
        const canBuild = rlPlayer.canBuild(ut, ports[0].tile());
        if (canBuild !== false) {
          game.addExecution(new ConstructionExecution(rlPlayer, ut, canBuild));
          agent.lastBuildResult = "success";
          agent.lastAction.succeeded = true;
        } else {
          agent.lastBuildResult = "invalid_tile";
        }
        break;
      }

      const tile = pickBuildTile(agent, ut);
      if (tile === null) {
        agent.lastBuildResult = "no_tile";
        break;
      }

      const canBuild = rlPlayer.canBuild(ut, tile);
      if (canBuild !== false) {
        game.addExecution(new ConstructionExecution(rlPlayer, ut, canBuild));
        agent.lastBuildResult = "success";
        agent.lastAction.succeeded = true;
      } else {
        agent.lastBuildResult = "invalid_tile";
      }
      break;
    }

    case "launch_nuke": {
      if (!action.targetPlayerId || !game.hasPlayer(action.targetPlayerId))
        break;
      if (!action.nukeType) break;
      const target = game.player(action.targetPlayerId);
      if (!target.isAlive()) break;

      const nukeUt = nukeUnits[action.nukeType];
      if (!nukeUt) break;

      const silos = rlPlayer
        .units()
        .filter((u) => u.type() === UnitType.MissileSilo);
      if (silos.length === 0) break;

      const targetTiles = Array.from(target.borderTiles());
      if (targetTiles.length === 0) break;
      const dst = targetTiles[Math.floor(targetTiles.length / 2)];
      if (rlPlayer.canBuild(nukeUt, dst) === false) break;

      game.addExecution(
        nukeUt === UnitType.MIRV
          ? new MirvExecution(rlPlayer, dst)
          : new NukeExecution(nukeUt, rlPlayer, dst, silos[0].tile()),
      );
      agent.lastAction.succeeded = true;
      break;
    }

    case "move_warship": {
      if (!action.targetPlayerId || !game.hasPlayer(action.targetPlayerId))
        break;
      const target = game.player(action.targetPlayerId);

      const warships = rlPlayer
        .units()
        .filter((u) => u.type() === UnitType.Warship);
      if (!warships[0]?.isActive()) break;

      const targetTiles = Array.from(target.borderTiles());
      if (targetTiles.length === 0) break;
      const dst = targetTiles[Math.floor(targetTiles.length / 2)];

      agent.lastAction.unitType = "warship";
      game.addExecution(
        new MoveWarshipExecution(rlPlayer, warships[0].id(), dst),
      );
      agent.lastAction.succeeded = true;
      break;
    }

    case "upgrade": {
      const units = rlPlayer.units();
      for (const u of units) {
        if (rlPlayer.canUpgradeUnit(u)) {
          agent.lastAction.unitType = u.type();
          game.addExecution(new UpgradeStructureExecution(rlPlayer, u.id()));
          agent.lastAction.succeeded = true;
          break;
        }
      }
      break;
    }

    case "delete_unit": {
      const units = rlPlayer.units();
      if (units.length === 0) break;
      const unit = units[units.length - 1];
      agent.lastAction.unitType = unit.type();
      if (rlPlayer.canDeleteUnit() && game.isLand(unit.tile()) && game.owner(unit.tile()) === rlPlayer) {
        game.addExecution(new DeleteUnitExecution(rlPlayer, unit.id()));
        agent.lastAction.succeeded = true;
      }
      break;
    }

    case "noop":
    default:
      agent.lastAction.succeeded = true;
      break;
  }
}

// ---------- Reset: Create new game ----------

interface RewardWeights {
  win: number;
  death: number;
  kill: number;
  territory: number;
}

const TEST_NUKES = {
  atomBomb: UnitType.AtomBomb,
  hydrogenBomb: UnitType.HydrogenBomb,
  mirv: UnitType.MIRV,
} as const;

interface ResetConfig {
  map?: string;
  numAgents?: number;
  numNations?: number;
  numTribes?: number;
  difficulty?: string;
  potentialAlpha?: number;
  rewardWeights?: Partial<RewardWeights>;
  maxTicks?: number;
  seed?: number;
  recordPath?: string;
  recordEveryTicks?: number;
  demonstrator?: { difficulty: Difficulty };
  testNuke?: { nation: number; type: keyof typeof TEST_NUKES };
}

// Replay raster arrays use row-major [value, runLength] pairs. Owner IDs
// are one-based indices into the header's players array.
function encodeTiles(size: number, valueAt: (tile: TileRef) => number) {
  const runs: [number, number][] = [];
  for (let tile = 0; tile < size; tile++) {
    const value = valueAt(tile);
    const current = runs[runs.length - 1];
    if (current?.[0] === value) current[1]++;
    else runs.push([value, 1]);
  }
  return runs;
}

class Replay {
  private readonly fd: number;
  private readonly ownerIndices: Map<number, number>;
  private readonly players: Player[];
  readonly everyTicks: number;

  constructor(
    private readonly game: Game,
    recordPath: string,
    map: string,
    seed: number,
    config: ResetConfig,
  ) {
    this.everyTicks = config.recordEveryTicks ?? 10;
    this.players = game.allPlayers();
    this.ownerIndices = new Map(this.players.map((p, i) => [p.smallID(), i + 1]));
    const width = game.width();
    const height = game.height();
    const header = {
      type: "header",
      map,
      width,
      height,
      seed,
      config,
      players: this.players.map((p) => ({ id: p.id(), name: p.name(), kind: playerKind(p) })),
      landMask: encodeTiles(width * height, (tile) => Number(game.isLand(tile))),
    };
    fs.mkdirSync(path.dirname(recordPath), { recursive: true });
    this.fd = fs.openSync(recordPath, "w");
    try {
      this.write(header);
      this.snapshot(0);
    } catch (error) {
      this.close();
      throw error;
    }
  }

  private write(record: object) {
    fs.writeFileSync(this.fd, JSON.stringify(record) + "\n");
  }

  snapshot(tick: number) {
    this.write({
      type: "snapshot",
      tick,
      players: this.players.map((p) => ({
        id: p.id(),
        tiles: p.numTilesOwned(),
        troops: p.troops(),
        gold: Number(p.gold()),
        alive: p.isAlive(),
      })),
      ownership: encodeTiles(this.game.width() * this.game.height(),
        (tile) => this.ownerIndices.get(this.game.ownerID(tile)) ?? 0,
      ),
    });
  }

  action(tick: number, agentId: string, action: LastAction) {
    const { type: actionType, ...details } = action;
    this.write({ type: "action", tick, agentId, actionType, ...details });
  }

  close() {
    fs.closeSync(this.fd);
  }
}

function closeReplay() {
  const recording = replay;
  replay = null;
  recording?.close();
}

function positiveInteger(value: number, name: string) {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${name} must be a positive integer`);
  }
  return value;
}

async function resetGame(config: ResetConfig = {}) {
  const demoDifficulty = config.demonstrator?.difficulty;
  if (config.demonstrator !== undefined && !isDifficulty(demoDifficulty)) {
    throw new Error("demonstrator requires a supported difficulty");
  }
  demonstration = demoDifficulty === undefined ? null : emptyDemonstration();
  demonstratorNeighbors = [];
  const testNuke = config.testNuke;
  if (testNuke !== undefined) {
    if (!process.argv.includes("--test-nuke")) {
      throw new Error("testNuke requires the explicit --test-nuke bridge flag");
    }
    if (
      !testNuke ||
      !Number.isSafeInteger(testNuke.nation) ||
      testNuke.nation < 0 ||
      !Object.prototype.hasOwnProperty.call(TEST_NUKES, testNuke.type)
    ) {
      throw new Error("testNuke requires a nation index and a supported nuke type");
    }
  }
  const mapName = config.map || "plains";
  const seed = config.seed ?? randomInt(2 ** 32);
  if (!Number.isSafeInteger(seed)) throw new Error("seed must be an integer");
  const tickLimit = config.maxTicks === undefined
    ? Infinity
    : positiveInteger(config.maxTicks, "maxTicks");
  if (config.recordPath !== undefined) {
    positiveInteger(config.recordEveryTicks ?? 10, "recordEveryTicks");
  }
  const numAgents = Math.max(1, config.numAgents ?? 1);
  const numNations = Math.max(0, config.numNations ?? 0);
  const numTribes = Math.max(0, config.numTribes ?? 0);
  const difficulty = isDifficulty(config.difficulty) ? config.difficulty : Difficulty.Medium;
  closeReplay();
  finalResponse = null;
  game = null;
  tickCount = 0;
  anyAgentBeatBots = false;
  maxTicks = tickLimit;
  rewardWeights = {
    win: config.rewardWeights?.win ?? 1,
    death: config.rewardWeights?.death ?? -1,
    kill: config.rewardWeights?.kill ?? 1,
    territory: config.rewardWeights?.territory ?? config.potentialAlpha ?? 100,
  };
  rng = new PseudoRandom(seed);
  // SpawnExecution and NationExecution derive their PRNG seeds from this ID.
  const gameId = `rl-training-${seed}`;

  const { gameMap, miniGameMap, manifestNations } = await loadMap(mapName);

  const gameConfig: GameConfig = {
    gameMap: GameMapType.Asia, // placeholder, unused for headless
    gameMapSize: GameMapSize.Normal,
    gameMode: GameMode.FFA,
    gameType: GameType.Singleplayer,
    difficulty,
    nations: "default",
    donateGold: false,
    donateTroops: false,
    bots: 0,
    infiniteGold: false,
    infiniteTroops: false,
    instantBuild: false,
    randomSpawn: false,
    // The nuke fixture launches as soon as spawn completes.
    ...(testNuke === undefined ? {} : { spawnImmunityDuration: 0 }),
  };

  const serverConfig = new RLServerConfig();
  const cfgObj = new DefaultConfig(
    serverConfig,
    gameConfig,
    new UserSettings(),
    false,
  );

  // RL agents (PlayerType.Human, eligible for engine's winner check)
  const humans: PlayerInfo[] = [];
  for (let i = 0; i < numAgents; i++) {
    humans.push(
      new PlayerInfo(`RLAgent${i}`, PlayerType.Human, null, `rl_agent_${i}`),
    );
  }

  // Nations: random sample of manifest nations (fallback to synthetic spawn
  // locations if manifest has fewer entries than requested)
  const chosenManifest: ManifestNation[] = rng.shuffleArray(manifestNations).slice(0, numNations);
  const nations: Nation[] = [];
  for (let i = 0; i < chosenManifest.length; i++) {
    const mn = chosenManifest[i];
    nations.push(
      new Nation(
        new Cell(mn.coordinates[0], mn.coordinates[1]),
        new PlayerInfo(mn.name, PlayerType.Nation, null, `nation_${i}`),
      ),
    );
  }
  // If numNations > manifest count, add extra nations without fixed spawn
  // cells (NationExecution will spawn them randomly).
  for (let i = chosenManifest.length; i < numNations; i++) {
    nations.push(
      new Nation(
        undefined,
        new PlayerInfo(`Nation${i}`, PlayerType.Nation, null, `nation_${i}`),
      ),
    );
  }

  game = createGame([...humans], nations, gameMap, miniGameMap, cfgObj);

  // Spawn RL agents
  for (const h of humans) {
    game.addExecution(new SpawnExecution(gameId, h));
  }

  if (demoDifficulty !== undefined) {
    game.addExecution(new Demonstrator(gameId, humans[0], demoDifficulty, captureDecision));
  }

  // Register Nation behaviors (each NationExecution will emit its own
  // SpawnExecution during the spawn phase).
  for (const n of nations) {
    game.addExecution(new NationExecution(gameId, n));
  }

  // Spawn tribes (PlayerType.Bot, simple AI)
  for (let i = 0; i < numTribes; i++) {
    const tribe = new PlayerInfo(
      `Tribe${i}`,
      PlayerType.Bot,
      null,
      `tribe_${i}`,
    );
    game.addExecution(new SpawnExecution(gameId, tribe));
  }

  game.addExecution(new WinCheckExecution());

  // Run spawn phase
  let spawnTicks = 0;
  while (game.inSpawnPhase() && spawnTicks < 500) {
    game.executeNextTick();
    spawnTicks++;
  }

  if (testNuke !== undefined) {
    const id = `nation_${testNuke.nation}`;
    if (!game.hasPlayer(id)) throw new Error(`No spawned test nation: ${id}`);
    const nation = game.player(id);
    const target = game.player(humans[0].id);
    const sourceTile = nation.borderTiles().values().next().value;
    const targetTile = target.borderTiles().values().next().value;
    if (sourceTile === undefined || targetTile === undefined) {
      throw new Error("The test nation and agent must own territory");
    }
    const type = TEST_NUKES[testNuke.type];
    const silo = UnitType.MissileSilo;
    nation.addGold(game.unitInfo(silo).cost(game, nation));
    nation.buildUnit(silo, sourceTile, {});
    nation.addGold(game.unitInfo(type).cost(game, nation));
    game.addExecution(
      type === UnitType.MIRV
        ? new MirvExecution(nation, targetTile)
        : new NukeExecution(type, nation, targetTile, sourceTile),
    );
  }

  totalTiles = game.width() * game.height();
  const players = game.allPlayers();
  const alivePlayers = game.players().length;
  opponents = players.filter((p) => p.type() !== PlayerType.Human);
  numOpponentsAtStart = Math.max(
    1,
    opponents.filter((player) => player.isAlive()).length + numAgents - 1,
  );

  agents = humans.map(({ id }) => {
    const player = game!.hasPlayer(id) ? game!.player(id) : null;
    const peakTiles = player?.numTilesOwned() ?? 0;
    return {
      id,
      player,
      prevAliveOpponents: alivePlayers - Number(player?.isAlive() ?? false),
      prevTerritoryPct: peakTiles / totalTiles,
      lastBuildResult: "none",
      wildernessBorderCache: new Map(),
      cachedWilderness: [],
      wildernessLastTick: -Infinity,
      cachedOurCentroids: [],
      ourCentroidsLastTick: -Infinity,
      diedOnTick: null,
      lastAction: describeAction({ type: "noop" }),
      actionCounts: {},
      builtUnits: {},
      totalTroopsSent: 0,
      peakTiles,
      kills: new Set(),
    };
  });
  agentById = new Map(agents.map((agent) => [agent.id, agent]));
  // Engine statistics omit players without client IDs. Count build events
  // before the stats collector filters out these local headless players.
  const stats = game.stats();
  const unitBuild = stats.unitBuild.bind(stats);
  stats.unitBuild = (player, unit) => {
    unitBuild(player, unit);
    const agent = agentById.get(player.id());
    if (agent) agent.builtUnits[unit] = (agent.builtUnits[unit] ?? 0) + 1;
  };
  if (config.recordPath !== undefined) {
    const recordPath = path.resolve(repositoryRoot, config.recordPath);
    replay = new Replay(game, recordPath, mapName, seed, config);
  }

  return {
    obs: observeAgents(),
    rewards: agents.map(() => 0),
    rewardComponents: agents.map(emptyReward),
    dones: agents.map(() => false),
    terminated: agents.map(() => false),
    truncated: agents.map(() => false),
    gameDone: false,
    gameInfo: {
      anyAgentBeatBots,
      numAgentsAliveAtEnd: agents.filter((a) => a.player?.isAlive()).length,
      tickCount,
      winner: null,
      outcome: agents.map(() => null),
    },
  };
}

function observeAgents() {
  const obs = agents.map(getObservation);
  if (demonstration) demonstratorNeighbors = obs[0].neighbors;
  return obs;
}

function getEpisodeStats(agent: AgentState) {
  const successfulBuildCounts: Record<string, number> = {};
  for (const [name, unit] of Object.entries(buildUnits)) {
    const count = unit && agent.builtUnits[unit];
    if (count) successfulBuildCounts[name] = count;
  }
  return {
    actionCounts: agent.actionCounts,
    successfulBuildCounts,
    totalTroopsSent: agent.totalTroopsSent,
    peakTerritoryShare: agent.peakTiles / totalTiles,
    ticksSurvived: agent.diedOnTick ?? tickCount,
    kills: agent.kills.size,
    finalGold: Number(agent.player?.gold() ?? 0n),
  };
}

function stepResponse(
  gameDone: boolean,
  timedOut: boolean,
  winner: Player | string | null,
  numAgentsAlive: number,
  alivePlayers: number,
  stepStart: number,
) {
  const winnerId = winner && typeof winner !== "string" ? winner.id() : null;
  const outcome: (Outcome | null)[] = agents.map((agent) => {
    if (agent.diedOnTick !== null) return "loss";
    if (!gameDone) return null;
    if (timedOut) return "timeout";
    return agent.id === winnerId ? "win" : "loss";
  });
  const rewardComponents = agents.map((agent, i) =>
    calculateReward(agent, outcome[i], alivePlayers, stepStart),
  );
  return {
    obs: observeAgents(),
    rewards: rewardComponents.map(({ killCredit, deathPenalty, winnerBonus, potentialShaping }) =>
      killCredit + deathPenalty + winnerBonus + potentialShaping,
    ),
    rewardComponents,
    // Preserve upstream's game-aligned dones for callers that use zombie frames.
    dones: agents.map(() => gameDone),
    terminated: outcome.map((result) => result === "win" || result === "loss"),
    truncated: outcome.map((result) => result === "timeout"),
    gameDone,
    gameInfo: {
      anyAgentBeatBots,
      numAgentsAliveAtEnd: numAgentsAlive,
      tickCount,
      winner: winner && typeof winner !== "string" ? winner.name() : winner,
      outcome,
    },
    lastAction: agents.map((agent) => agent.lastAction),
    ...(demonstration ? { demonstration } : {}),
    ...(gameDone || (agents.length > 1 && outcome[0] === "loss")
      ? { episodeStats: agents.map(getEpisodeStats) }
      : {}),
  };
}

// ---------- Step: advance game N ticks ----------

function stepGame(actions: RLAction[], ticksPerStep: number) {
  if (!game) throw new Error("No game; send reset before step");
  if (finalResponse) {
    return {
      ...finalResponse,
      rewards: agents.map(() => 0),
      ...(demonstration ? { demonstration: emptyDemonstration() } : {}),
      rewardComponents: agents.map(emptyReward),
    };
  }
  positiveInteger(ticksPerStep, "ticksPerStep");

  const stepStart = tickCount;
  const acted = replay ? agents.filter((agent) => agent.player?.isAlive()) : null;
  if (demonstration) demonstration = emptyDemonstration();
  agents.forEach((agent, i) => {
    if (demonstration && i === 0) {
      agent.lastAction = { ...describeAction({ type: "noop" }), succeeded: true };
      agent.lastBuildResult = "none";
    } else {
      executeAction(agent, actions[i] ?? { type: "noop" });
    }
  });

  let winner: Player | string | null = null;
  let numAgentsAlive = 0;
  let numOpponentsAlive = 0;
  let naturalEnd = false;
  for (let t = 0; t < ticksPerStep; t++) {
    const updates = game.executeNextTick();
    tickCount++;
    for (const conquest of updates[GameUpdateType.ConquestEvent]) {
      if (!game.player(conquest.conqueredId).isAlive()) {
        agentById.get(conquest.conquerorId)?.kills.add(conquest.conqueredId);
      }
    }

    numAgentsAlive = 0;
    for (const agent of agents) {
      if (agent.player?.isAlive()) {
        numAgentsAlive++;
        agent.peakTiles = Math.max(agent.peakTiles, agent.player.numTilesOwned());
      } else {
        agent.diedOnTick ??= tickCount;
      }
    }
    numOpponentsAlive = 0;
    for (const player of opponents) {
      if (player.isAlive()) numOpponentsAlive++;
    }

    if (replay) {
      // Attacks have run init, so the record includes the actual troops sent.
      if (t === 0 && acted) {
        for (const agent of acted) replay.action(stepStart, agent.id, agent.lastAction);
      }
      if (tickCount % replay.everyTicks === 0) replay.snapshot(tickCount);
    }

    winner = game.getWinner();
    if (numOpponentsAlive === 0 && numAgentsAlive > 0) anyAgentBeatBots = true;
    naturalEnd = numAgentsAlive === 0 || winner !== null ||
      (numOpponentsAlive === 0 && numAgentsAlive === 1);
    if (naturalEnd || tickCount >= maxTicks) break;
  }

  if (demonstration && !demonstration.decisions.length &&
      !Object.keys(demonstration.untranslated).length) {
    agents[0].actionCounts.noop = (agents[0].actionCounts.noop ?? 0) + 1;
  }
  const timedOut = !naturalEnd && tickCount >= maxTicks;
  const gameDone = naturalEnd || timedOut;
  if (naturalEnd && numOpponentsAlive === 0 && numAgentsAlive === 1) {
    winner = agents.find((agent) => agent.player?.isAlive())?.player ?? null;
  }
  const response = stepResponse(
    gameDone, timedOut, winner, numAgentsAlive, numAgentsAlive + numOpponentsAlive, stepStart,
  );
  if (gameDone) {
    finalResponse = response;
    closeReplay();
  }
  return response;
}

// ---------- Main: JSON-line protocol over stdin/stdout ----------

type Request =
  | { cmd: "reset"; config?: ResetConfig }
  | { cmd: "step"; actions?: RLAction[]; ticksPerStep?: number }
  | { cmd: "close" };

async function main() {
  console.debug = () => {};
  console.warn = () => {};
  console.log = () => {};

  const rl = readline.createInterface({ input: process.stdin });
  function send(obj: object) {
    process.stdout.write(JSON.stringify(obj) + "\n");
  }

  send({ status: "ready", protocol });
  try {
    for await (const line of rl) {
      try {
        const msg: Request = JSON.parse(line);
        switch (msg.cmd) {
          case "reset":
            send(await resetGame(msg.config));
            break;
          case "step":
            send(stepGame(msg.actions ?? [], msg.ticksPerStep ?? 10));
            break;
          case "close":
            closeReplay();
            send({ status: "closed" });
            return;
          default:
            send({ error: "Unknown command" });
        }
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        process.stderr.write(`[env_server] ${error instanceof Error ? error.stack : message}\n`);
        send({ error: message });
      }
    }
  } finally {
    rl.close();
    closeReplay();
  }
}

void main();
