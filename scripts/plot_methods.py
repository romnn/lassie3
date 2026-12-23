"""Figure for `compare_methods.py`: where each method puts the reference events, and at what false alarm cost.

    uv run python scripts/plot_methods.py          # Lassie runs on the 2 km grid
    uv run python scripts/plot_methods.py --1km    # locations from the 1 km runs
"""

import sys
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyrocko import orthodrome as od

from compare_methods import BASE, METHODS, REFERENCE, SHIFTED, saved
from lassie3.compare import read_qseek
from lassie3.reference import nearest

FINE = "--1km" in sys.argv
LABELS = {
    "classic": "Lassie, original signals",
    "phasenet": "Lassie + PhaseNet",
    "combined": "Lassie, combined signal",
    "qseek": "Qseek",
}
COLORS = {"classic": "#c1440e", "phasenet": "#00897b", "combined": "#7b1fa2", "qseek": "#1f6feb"}
MARKERS = {"classic": "o", "phasenet": "s", "combined": "D", "qseek": "^"}
INK, MUTED, GRID = "#222222", "#666666", "#e4e4e4"
MAX_FALSE = 40


def offsets(events):
    """Kilometres north and east of the mean reference epicentre, and depth."""
    lat0, lon0 = (np.mean([e[key] for e in REFERENCE]) for key in ("lat", "lon"))
    place = [(e["lat"], e["lon"], e["depth"]) if isinstance(e, dict) else (e.lat, e.lon, e.depth)
             for e in events]
    return np.array([(*(v / 1e3 for v in od.latlon_to_ne(lat0, lon0, lat, lon)), depth / 1e3)
                     for lat, lon, depth in place])


def main() -> None:
    runs = {name: (saved(BASE, real), saved(SHIFTED, shifted))
            for name, (real, shifted) in METHODS.items()}
    qseek, qseek_false = read_qseek(BASE), read_qseek(SHIFTED)

    located, spacing = {}, {}
    for name, (real, _) in runs.items():
        fine = saved(replace(BASE, grid=replace(BASE.grid, lassie_spacing=1000.0)), f"{name}-1km") if FINE else None
        run = fine or real
        located[name] = run.detect(run.level(20))
        spacing[name] = "1 km grid" if fine else "2 km grid"
    located["qseek"], spacing["qseek"] = qseek, "octree"

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(16, 15), facecolor="white")
    grid = fig.add_gridspec(3, 4, height_ratios=(1, 1, 1.05), hspace=0.32, wspace=0.22,
                            left=0.055, right=0.985, top=0.9, bottom=0.055)
    reference = offsets(REFERENCE)
    for column, name in enumerate(LABELS):
        matches = [nearest(located[name], event) for event in REFERENCE]
        pairs = [(r, m) for r, m in zip(reference, matches) if m]
        places = offsets([m for _, m in pairs])
        for row, (vertical, label) in enumerate(((0, "north [km]"), (2, "depth [km]"))):
            axis = fig.add_subplot(grid[row, column])
            for (r, _), p in zip(pairs, places):
                axis.plot((r[1], p[1]), (r[vertical], p[vertical]), color=COLORS[name], lw=1, alpha=0.5, zorder=2)
            axis.scatter(places[:, 1], places[:, vertical], s=75, c=COLORS[name], marker=MARKERS[name],
                         edgecolors="white", linewidths=1.2, zorder=4)
            axis.scatter(reference[:, 1], reference[:, vertical], s=60, c=INK, marker="+", linewidths=1.4, zorder=5)
            if name != "qseek":  # only Lassie's locations can share a grid node
                nodes, counts = np.unique(places.round(3), axis=0, return_counts=True)
                seen = {}
                for node, count in zip(nodes, counts):
                    key = (node[1], node[vertical])
                    seen[key] = seen.get(key, 0) + count
                for (x, y), count in seen.items():
                    axis.annotate(f"×{count}", (x, y), xytext=(8, 5), textcoords="offset points", fontsize=10)
            axis.set_xlim(-4, 4)
            axis.set_ylim((-4, 4) if vertical == 0 else (15, 0))
            axis.set_xlabel("east [km]")
            if column == 0:
                axis.set_ylabel(label)
            axis.grid(color=GRID, lw=0.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            if row == 0:
                axis.set_title(f"{LABELS[name]}\n{spacing[name]}", fontsize=12, loc="left", color=INK)

    axis = fig.add_subplot(grid[2, :2])
    for name in LABELS:
        if name == "qseek":
            real, false = (np.sort([e.strength for e in ev])[::-1] for ev in (qseek, qseek_false))
            curve = [(n, int((real > false[n]).sum())) for n in range(MAX_FALSE + 1)]
        else:
            run, shifted = runs[name]
            levels = np.linspace(run.level(20), shifted.maximum + 1e-6, 45)
            points = {}
            for level in levels:
                n = len(shifted.detect(level))
                if n <= MAX_FALSE:
                    points[n] = max(points.get(n, 0), len(run.detect(level)))
            curve = sorted(points.items())
        x, y = np.array(curve).T
        axis.plot(x, y, color=COLORS[name], lw=2, marker=MARKERS[name], ms=8, mec="white", mew=1,
                  markevery=max(1, len(x) // 6), label=LABELS[name])
    axis.set_xlim(-0.5, MAX_FALSE)
    axis.set_ylim(0)
    axis.set_xlabel("detections on the time-shifted day (false alarms)")
    axis.set_ylabel("detections on the real day")
    axis.set_title("Detections against false alarms (Lassie: 2 km grid)", fontsize=12, loc="left")
    axis.grid(color=GRID, lw=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right", fontsize=10.5)

    axis = fig.add_subplot(grid[2, 2:])
    ticks = []
    for row, name in enumerate(LABELS):
        if name == "qseek":
            strengths = np.array([nearest(qseek, e).strength for e in REFERENCE])
            strongest = max(e.strength for e in qseek_false)
        else:
            run, shifted = runs[name]
            events = run.detect(run.level(20))
            strengths = np.array([m.strength for e in REFERENCE if (m := nearest(events, e))]) - run.median
            strongest = shifted.maximum - run.median
        ratio = strengths / strongest
        axis.scatter(ratio, np.full(ratio.size, row), s=75, c=COLORS[name], marker=MARKERS[name],
                     edgecolors="white", linewidths=1.2, zorder=3)
        ticks.append(f"{LABELS[name]}\n{(ratio > 1).sum()} of {len(REFERENCE)} above")
    axis.axvline(1, color=INK, lw=1.4, ls="--", zorder=2)
    axis.annotate("strongest false alarm", (1, -0.45), xytext=(6, 0), textcoords="offset points", va="center")
    axis.set_yticks(range(len(ticks)), ticks, color=INK)
    axis.set_ylim(len(ticks) - 0.5, -0.7)
    axis.set_xlim(0)
    axis.set_xlabel("strength of each reference event / strongest false alarm")
    axis.set_title("How clearly the 13 reference events stand out", fontsize=12, loc="left")
    axis.grid(axis="x", color=GRID, lw=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    box = axis.get_position()
    axis.set_position([box.x0 + 0.085, box.y0, box.width - 0.085, box.height])

    fig.suptitle("ICDP Eger 2024-03-20: characteristic function and search method, 9 stations, no station terms",
                 x=0.055, ha="left", fontsize=15)
    fig.text(0.055, 0.943, "Crosses: the 13 ISC reference events. Coloured markers: the matching detections. "
             "×n: events placed on the same grid node.", color=MUTED, fontsize=11)
    out = BASE.results_dir / f"comparison-methods-{BASE.run_name}{'-1km' if FINE else ''}.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
