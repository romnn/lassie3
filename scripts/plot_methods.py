"""Figures for `compare_methods.py`: where each method puts the reference events, and at what false alarm cost.

    uv run python scripts/plot_methods.py           # original, PhaseNet and combined signals, 2 km grid
    uv run python scripts/plot_methods.py 1km       # the same with locations from the 1 km runs
    uv run python scripts/plot_methods.py octree    # PhaseNet and station terms: fixed grids, octree, Qseek
    uv run python scripts/plot_methods.py octree 2024-03-21     # another day; methods without runs are left out
    uv run python scripts/plot_methods.py octree strongest      # octree run searched with --lassie-peaks strongest
"""

import sys
from dataclasses import dataclass, replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyrocko import orthodrome as od

from compare_methods import BASE, REFERENCE, SHIFTED, saved
from lassie3.compare import read_qseek
from lassie3.reference import nearest



@dataclass(frozen=True)
class Method:
    label: str
    search: str
    color: str
    marker: str
    #: Tag of the run the locations are taken from.
    located: str
    #: Tags on the real and the shifted day for the false alarm panels.
    counted: tuple[str, str] | None = None
    qseek: bool = False
    #: Whether its search is a fixed grid, on whose nodes events coincide.
    fixed: bool = True


ORIGINAL = Method("Lassie, original signals", "2 km grid", "#c1440e", "o", "", ("", "classic"))
PHASENET = Method("Lassie + PhaseNet", "2 km grid", "#00897b", "s", "phasenet", ("phasenet", "phasenet"))
COMBINED = Method("Lassie, combined signal", "2 km grid", "#7b1fa2", "D", "combined", ("combined", "combined"))
QSEEK = Method("Qseek", "octree, 2.5 km refined to 312 m", "#1f6feb", "^", "", ("", ""), qseek=True, fixed=False)
FIGURES = {
    "": ("characteristic function and search method, 9 stations, no station terms",
         (ORIGINAL, PHASENET, COMBINED, QSEEK)),
    "1km": ("characteristic function and search method, 9 stations, no station terms", (
        ORIGINAL,
        replace(PHASENET, search="1 km grid", located="phasenet-1km"),
        replace(COMBINED, search="1 km grid", located="combined-1km"),
        QSEEK,
    )),
    "octree": ("fixed grid against octree, PhaseNet with station terms, 9 stations", (
        Method("Lassie, 2 km grid", "7,436 nodes", "#00897b", "s", "phasenet-ssst", ("phasenet-ssst", "phasenet-ssst")),
        Method("Lassie, 1 km grid", "54,621 nodes", "#00897b", "o", "phasenet-1km-ssst"),
        Method("Lassie, octree", "2 km refined to 250 m", "#b26a00", "D", "phasenet-ssst-octree",
               ("phasenet-ssst-octree", "phasenet-ssst-octree"), fixed=False),
        replace(QSEEK, located="ssst", counted=("ssst", "ssst")),
    )),
}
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
    figure = next((word for word in sys.argv[1:] if word in FIGURES), "")
    title, methods = FIGURES[figure]
    methods = [m for m in methods if m.qseek or saved(BASE, m.located) is not None]
    rules = {"lassie": "Lassie's peak rule", "strongest": "strongest first"}
    methods = [m if m.qseek or m.fixed else
               replace(m, search=f"{m.search}, {rules[saved(BASE, m.located).rule]}") for m in methods]
    columns = max(2, len(methods))

    located, counted = {}, {}
    for method in methods:
        if method.qseek:
            located[method] = read_qseek(replace(BASE, tag=method.located))
            counted[method] = [read_qseek(replace(where, tag=tag))
                               for where, tag in zip((BASE, SHIFTED), method.counted)]
            continue
        run = saved(BASE, method.located)
        located[method] = run.detect(run.level(20))
        if method.counted:
            counted[method] = [saved(where, tag) for where, tag in zip((BASE, SHIFTED), method.counted)]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(16 if columns > 2 else 13, 15), facecolor="white")
    grid = fig.add_gridspec(3, columns, height_ratios=(1, 1, 1.05), hspace=0.32, wspace=0.22,
                            left=0.055, right=0.985, top=0.9, bottom=0.055)
    reference = offsets(REFERENCE)
    for column, method in enumerate(methods):
        matches = [nearest(located[method], event) for event in REFERENCE]
        pairs = [(r, m) for r, m in zip(reference, matches) if m]
        places = offsets([m for _, m in pairs])
        for row, (vertical, label) in enumerate(((0, "north [km]"), (2, "depth [km]"))):
            axis = fig.add_subplot(grid[row, column])
            for (r, _), p in zip(pairs, places):
                axis.plot((r[1], p[1]), (r[vertical], p[vertical]), color=method.color, lw=1, alpha=0.5, zorder=2)
            axis.scatter(places[:, 1], places[:, vertical], s=75, c=method.color, marker=method.marker,
                         edgecolors="white", linewidths=1.2, zorder=4)
            axis.scatter(reference[:, 1], reference[:, vertical], s=60, c=INK, marker="+", linewidths=1.4, zorder=5)
            if method.fixed:
                nodes, counts = np.unique(places.round(3), axis=0, return_counts=True)
                seen = {}
                for node, count in zip(nodes, counts):
                    key = (node[1], node[vertical])
                    seen[key] = seen.get(key, 0) + count
                for (x, y), count in seen.items():
                    axis.annotate(f"×{count}", (x, y), xytext=(8, 5), textcoords="offset points", fontsize=10)
            half, deepest, shallowest = (2.5, 12, 7) if figure == "octree" else (4, 15, 0)
            axis.set_xlim(-half, half)
            axis.set_ylim((-half, half) if vertical == 0 else (deepest, shallowest))
            axis.set_xlabel("east [km]")
            if column == 0:
                axis.set_ylabel(label)
            axis.grid(color=GRID, lw=0.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            if row == 0:
                axis.set_title(f"{method.label}\n{method.search}", fontsize=12, loc="left", color=INK)

    axis = fig.add_subplot(grid[2, : columns // 2])
    for method in counted:
        if method.qseek:
            real, false = (np.sort([e.strength for e in events])[::-1] for events in counted[method])
            curve = [(n, int((real > false[n]).sum())) for n in range(MAX_FALSE + 1)]
        else:
            run, shifted = counted[method]
            levels = np.linspace(run.level(20), shifted.maximum + 1e-6, 45)
            points = {}
            for level in levels:
                n = len(shifted.detect(level))
                if n <= MAX_FALSE:
                    points[n] = max(points.get(n, 0), len(run.detect(level)))
            curve = sorted(points.items())
        x, y = np.array(curve).T
        axis.plot(x, y, color=method.color, lw=2, marker=method.marker, ms=8, mec="white", mew=1,
                  markevery=max(1, len(x) // 6), label=method.label)
    axis.set_xlim(-0.5, MAX_FALSE)
    axis.set_ylim(0)
    axis.set_xlabel("detections on the time-shifted day (false alarms)")
    axis.set_ylabel("detections on the real day")
    scope = " (Lassie: 2 km grid)" if figure != "octree" else ""
    axis.set_title(f"Detections against false alarms{scope}", fontsize=12, loc="left")
    axis.grid(color=GRID, lw=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right", fontsize=10.5)

    axis = fig.add_subplot(grid[2, columns // 2 :])
    ticks = []
    for row, method in enumerate(counted):
        if method.qseek:
            real, false = counted[method]
            strengths = np.array([nearest(real, e).strength for e in REFERENCE])
            strongest = max(e.strength for e in false)
        else:
            run, shifted = counted[method]
            events = run.detect(run.level(20))
            strengths = np.array([m.strength for e in REFERENCE if (m := nearest(events, e))]) - run.median
            strongest = shifted.maximum - run.median
        ratio = strengths / strongest
        axis.scatter(ratio, np.full(ratio.size, row), s=75, c=method.color, marker=method.marker,
                     edgecolors="white", linewidths=1.2, zorder=3)
        ticks.append(f"{method.label}\n{(ratio > 1).sum()} of {len(REFERENCE)} above")
    axis.axvline(1, color=INK, lw=1.4, ls="--", zorder=2)
    axis.annotate("strongest false alarm", (1, -0.45), xytext=(6, 0), textcoords="offset points", va="center")
    axis.set_yticks(range(len(ticks)), ticks, color=INK)
    axis.set_ylim(len(ticks) - 0.5, -0.7)
    axis.set_xlim(0)
    axis.set_xlabel("strength of each reference event / strongest false alarm")
    axis.set_title(f"How clearly the {len(REFERENCE)} reference events stand out", fontsize=12, loc="left")
    axis.grid(axis="x", color=GRID, lw=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    box = axis.get_position()
    axis.set_position([box.x0 + 0.085, box.y0, box.width - 0.085, box.height])

    fig.suptitle(f"ICDP Eger {BASE.day_str}: {title}",
                 x=0.055, ha="left", fontsize=15)
    fig.text(0.055, 0.943, f"Crosses: the {len(REFERENCE)} ISC reference events. Coloured markers: the matching detections. "
             "×n: events placed on the same grid node.", color=MUTED, fontsize=11)
    out = BASE.results_dir / f"comparison-methods-{BASE.run_name}{'-' + figure if figure else ''}.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
