"""Render recorded replays to an animated GIF (or MP4 when ffmpeg is installed).

Usage:
    python scripts/render_replay.py replays/glpe/game-027.jsonl --out results/videos/glpe_27.gif
    python scripts/render_replay.py replays/glpe/game-027.jsonl replays/mlp_sorted/game-027.jsonl \\
        --titles GLPE "MLP, sorted order" --out results/videos/game_027_glpe_vs_mlp.gif

Reads the JSON Lines files written by `scripts/record_replays.py` (header, a snapshot every 10
ticks, action lines). Each snapshot's run-length encoded `ownership` is decoded into a
width x height grid of owners (0 for nobody, otherwise 1 + the player's index in the header) and
drawn with our agent in one strong colour, the nations in mid tones and the tribes in light
tones. Several replays are drawn side by side and aligned on the game tick, so two agents on the
same game index (same engine seed) can be compared; a game that ends first holds its last frame
with its outcome. Below each map, the agent's share of the land over time.
"""

import argparse
import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import ListedColormap
from numpy.typing import NDArray

WATER = "#bcd3ea"
EMPTY_LAND = "#efede6"
AGENT = "#eb6834"
NATIONS = ("#2a78d6", "#1baf7a", "#6250d6", "#e87ba4", "#008300", "#eda100")
TRIBES = ("#b3b1a9", "#c9c7c0", "#9f9d95")
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
WIN_SHARE = 0.8


@dataclass
class Replay:
    title: str
    width: int
    height: int
    land: NDArray[np.bool_]
    kinds: list[str]
    names: list[str]
    ticks: list[int]
    grids: list[NDArray[np.int32]]
    agent_share: list[float]
    agent_alive: list[bool]
    max_ticks: int


def _field(value: Any) -> Any:
    """Header and snapshot fields are JSON, or a Python literal for nested values."""
    if isinstance(value, str) and value[:1] in "[{(":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return ast.literal_eval(value)
    return value


def decode(runs: list[list[int]], size: int) -> NDArray[np.int32]:
    """Expand `[value, count]` pairs into a flat array of `size` values."""
    values = np.array([run[0] for run in runs], dtype=np.int32)
    counts = np.array([run[1] for run in runs], dtype=np.int64)
    flat = np.repeat(values, counts)
    if flat.size != size:
        raise ValueError(f"run-length data covers {flat.size} tiles, expected {size}")
    return flat


def load(path: Path, title: str) -> Replay:
    header: dict[str, Any] | None = None
    ticks: list[int] = []
    grids: list[NDArray[np.int32]] = []
    shares: list[float] = []
    alive: list[bool] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["type"] == "header":
            header = record
        elif record["type"] == "snapshot":
            if header is None:
                raise ValueError(f"{path}: snapshot before the header")
            size = int(header["width"]) * int(header["height"])
            grid = decode(_field(record["ownership"]), size)
            players = _field(record["players"])
            ticks.append(int(record["tick"]))
            grids.append(grid.reshape(int(header["height"]), int(header["width"])))
            agent = next(p for p in players if str(p["id"]).startswith("rl_agent"))
            shares.append(float(agent["tiles"]))
            alive.append(bool(agent["alive"]))
    if header is None or not grids:
        raise ValueError(f"{path}: no header or no snapshot")
    width, height = int(header["width"]), int(header["height"])
    land = decode(_field(header["landMask"]), width * height).reshape(height, width) > 0
    players = _field(header["players"])
    config = _field(header.get("config", "{}"))
    land_tiles = max(int(land.sum()), 1)
    return Replay(
        title=title,
        width=width,
        height=height,
        land=land,
        kinds=[str(p["kind"]) for p in players],
        names=[str(p["name"]) for p in players],
        ticks=ticks,
        grids=grids,
        agent_share=[tiles / land_tiles for tiles in shares],
        agent_alive=alive,
        max_ticks=int(config.get("maxTicks", 0)) if isinstance(config, dict) else 0,
    )


def colormap(replay: Replay) -> ListedColormap:
    """Index 0 is empty land, index 1 + i is player i; water is drawn underneath."""
    colours = [EMPTY_LAND]
    nation = 0
    tribe = 0
    for kind in replay.kinds:
        if kind == "agent":
            colours.append(AGENT)
        elif kind == "nation":
            colours.append(NATIONS[nation % len(NATIONS)])
            nation += 1
        else:
            colours.append(TRIBES[tribe % len(TRIBES)])
            tribe += 1
    return ListedColormap(colours)


def outcome(replay: Replay) -> str:
    if not replay.agent_alive[-1]:
        return "Eliminated"
    if replay.agent_share[-1] >= WIN_SHARE - 0.01:
        return "Won"
    if replay.max_ticks and replay.ticks[-1] >= replay.max_ticks - 10:
        return "Time limit"
    return "Lost"


def render(replays: list[Replay], out: Path, fps: int, every: int, dpi: int) -> int:
    ticks = sorted({tick for replay in replays for tick in replay.ticks})[::every]
    last_tick = max(replay.ticks[-1] for replay in replays)
    if ticks[-1] != last_tick:
        ticks.append(last_tick)
    columns = len(replays)
    figure = plt.figure(figsize=(4.2 * columns, 5.4), facecolor=SURFACE)
    grid = figure.add_gridspec(2, columns, height_ratios=[4, 1], hspace=0.25, wspace=0.12)
    images = []
    labels = []
    markers = []
    for column, replay in enumerate(replays):
        map_axis = figure.add_subplot(grid[0, column])
        map_axis.imshow(
            np.where(replay.land, 0, 1), cmap=ListedColormap([EMPTY_LAND, WATER]), vmin=0, vmax=1
        )
        cmap = colormap(replay)
        masked = np.ma.masked_where(~replay.land, replay.grids[0])
        images.append(
            map_axis.imshow(masked, cmap=cmap, vmin=0, vmax=cmap.N - 1, interpolation="nearest")
        )
        map_axis.set_axis_off()
        map_axis.set_title(replay.title, fontsize=13, fontweight="bold", color=INK, loc="left")
        labels.append(
            map_axis.text(
                0.0,
                -0.04,
                "",
                transform=map_axis.transAxes,
                va="top",
                fontsize=10,
                color=INK_SECONDARY,
            )
        )
        share_axis = figure.add_subplot(grid[1, column], facecolor=SURFACE)
        share_axis.plot(replay.ticks, 100 * np.array(replay.agent_share), color=AGENT, linewidth=2)
        share_axis.axhline(100 * WIN_SHARE, color=INK_SECONDARY, linewidth=0.8, linestyle=":")
        share_axis.set_xlim(0, last_tick)
        share_axis.set_ylim(0, 100)
        share_axis.set_yticks([0, 40, 80], ["0%", "40%", "80%"], fontsize=8)
        share_axis.tick_params(axis="x", labelsize=8, colors=INK_SECONDARY)
        share_axis.tick_params(axis="y", colors=INK_SECONDARY, length=0)
        for side in ("top", "right"):
            share_axis.spines[side].set_visible(False)
        share_axis.set_ylabel("Agent's land", fontsize=8, color=INK_SECONDARY)
        markers.append(share_axis.axvline(0, color=INK, linewidth=1))
    figure.text(
        0.01,
        0.005,
        "Orange: our agent. Other colours: nations."
        "\nGreys: tribes. Dotted line: 80% of the land wins.",
        fontsize=8,
        color=INK_SECONDARY,
    )

    def frame(tick: int) -> list[Any]:
        for replay, image, label, marker in zip(replays, images, labels, markers, strict=True):
            index = int(np.searchsorted(replay.ticks, tick, side="right")) - 1
            index = min(max(index, 0), len(replay.ticks) - 1)
            image.set_data(np.ma.masked_where(~replay.land, replay.grids[index]))
            shown = replay.ticks[index]
            text = f"Tick {shown}   land {100 * replay.agent_share[index]:.0f}%"
            if tick >= replay.ticks[-1]:
                text += f"   {outcome(replay)}"
            label.set_text(text)
            marker.set_xdata([shown, shown])
        return [*images, *labels, *markers]

    # Hold the last frame for two seconds so the outcome can be read.
    frames = ticks + [ticks[-1]] * (2 * fps)
    movie = animation.FuncAnimation(figure, frame, frames=frames, blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".mp4":
        movie.save(out, writer=animation.FFMpegWriter(fps=fps), dpi=dpi)
    else:
        movie.save(out, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(figure)
    return len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render recorded replays to a GIF or MP4.")
    parser.add_argument(
        "replays", type=Path, nargs="+", help="JSON Lines files, drawn side by side"
    )
    parser.add_argument("--titles", nargs="+", default=None, help="one title per replay")
    parser.add_argument("--out", type=Path, required=True, help=".gif, or .mp4 with ffmpeg")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--every", type=int, default=1, help="keep one snapshot in N")
    parser.add_argument("--dpi", type=int, default=100)
    args = parser.parse_args()
    titles = args.titles or [path.parent.name for path in args.replays]
    if len(titles) != len(args.replays):
        raise SystemExit("give one title per replay")
    replays = [load(path, title) for path, title in zip(args.replays, titles, strict=True)]
    frames = render(replays, args.out, args.fps, args.every, args.dpi)
    for replay in replays:
        print(f"{replay.title}: {outcome(replay)} at tick {replay.ticks[-1]}")
    print(f"{frames} frames -> {args.out}")


if __name__ == "__main__":
    main()
