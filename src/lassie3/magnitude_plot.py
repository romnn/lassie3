"""Figure of `lassie3 magnitudes`: one row per scale."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lassie3.magnitude import MAD_TO_SIGMA, Result, compare

INK, MUTED, GRID = "#222222", "#666666", "#e4e4e4"
#: Catalogs in fixed order; the marker carries the identity as well.
CATALOGS = (("#1f6feb", "o"), ("#b26a00", "D"), ("#2e7d5b", "^"))


def plot(result: Result, catalogs: dict[str, list[dict]], title: str, path: Path) -> Path:
    """Left: against the catalogs. Middle: number of events. Right: station residuals, nearest station on top."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    rows = len(result.scales)
    figure, axes = plt.subplots(rows, 3, figsize=(15, 4.3 * rows + 0.8), squeeze=False, layout="constrained")
    for row, scale in zip(axes, result.scales):
        own = np.array([m[0] for m in result.magnitudes[scale.name] if m[0] is not None])
        _against_catalogs(row[0], result, catalogs, scale.name)
        _frequencies(row[1], own, len(result.events))
        _stations(row[2], result, scale.name)
        row[0].set_title(f"{scale.name}: against the catalog", loc="left", fontsize=12)
        for axis in row:
            axis.grid(color=GRID, lw=0.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"Magnitudes, {title}", x=0.01, ha="left", fontsize=14)
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def _against_catalogs(axis, result: Result, catalogs: dict, scale: str) -> None:
    # A catalog keeps its colour in every row, whatever number of events it shares with a scale.
    shown = [(name, pairs, style) for (name, entries), style in zip(catalogs.items(), CATALOGS)
             if len(pairs := compare(result, entries, scale)) >= 5]
    if not shown:
        axis.text(0.5, 0.5, "no catalog with common events", transform=axis.transAxes, ha="center", color=MUTED)
        return
    for name, pairs, (colour, marker) in shown:
        difference = pairs[:, 1] - pairs[:, 0]
        spread = MAD_TO_SIGMA * np.median(np.abs(difference - np.median(difference)))
        axis.scatter(pairs[:, 0], pairs[:, 1], s=40, c=colour, marker=marker, edgecolors="white", linewidths=0.8, zorder=3,
                     label=f"{name}: {len(pairs)} events, {np.median(difference):+.2f} ± {spread:.2f}")
    values = np.concatenate([pairs for _, pairs, _ in shown])
    low, high = values.min() - 0.2, values.max() + 0.2
    axis.plot((low, high), (low, high), color=MUTED, lw=1, zorder=1)
    axis.set(xlim=(low, high), ylim=(low, high), xlabel="catalog magnitude", ylabel="own magnitude", aspect="equal")
    axis.legend(frameon=False, loc="upper left", fontsize=9)


def _frequencies(axis, own: np.ndarray, total: int) -> None:
    axis.set_title(f"{own.size} of {total} events with a magnitude", loc="left", fontsize=12)
    if own.size == 0:
        return
    edges = np.arange(np.floor(own.min() * 5) / 5, own.max() + 0.21, 0.2)
    axis.hist(own, bins=edges, color="#1f6feb", edgecolor="white", linewidth=1.5, zorder=3, label="per 0.2 magnitude units")
    levels = np.sort(own)
    axis.step(levels, np.arange(own.size, 0, -1), where="pre", color=INK, lw=2, zorder=4, label="this magnitude or larger")
    axis.set(yscale="log", xlabel="own magnitude", ylabel="number of events")
    axis.set_ylim(0.8, None)
    axis.legend(frameon=False, loc="upper right", fontsize=9)


def _stations(axis, result: Result, scale: str) -> None:
    axis.set_title("Station minus event magnitude", loc="left", fontsize=12)
    residuals = result.residuals(scale)
    if not residuals:
        return
    distances = {}
    for reading in result.readings:
        if result.used(reading, scale) and result.magnitudes[scale][reading.event][0] is not None:
            distances.setdefault(reading.station, []).append(float(np.hypot(reading.epicentral_km, reading.depth_km)))
    order = sorted(residuals, key=lambda station: np.median(distances[station]), reverse=True)
    axis.axvline(0, color=MUTED, lw=1, zorder=1)
    for y, station in enumerate(order):
        values = residuals[station]
        axis.scatter(values, np.full(values.size, y), s=60, marker="|", c="#9db8dc", linewidths=1, zorder=2)
        axis.scatter([np.median(values)], [y], s=60, c="#1f6feb", edgecolors="white", linewidths=1.2, zorder=4)
    axis.set_yticks(range(len(order)), [f"{name.split('.')[1]}, {np.median(distances[name]):.0f} km" for name in order])
    axis.set(xlabel="magnitude units (dot: median)", xlim=(-1.2, 1.2))
