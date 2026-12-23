"""Compare Lassie's characteristic functions, their combination and Qseek.

Accuracy is measured against the ISC events of the day, reliability by what
each method still reports on the time-shifted day of `shift_stations.py`.
Expects the runs listed in the README section "PhaseNet inside Lassie".

    uv run python scripts/compare_methods.py
"""

from collections import Counter
from dataclasses import replace

import numpy as np

from lassie3.compare import read_qseek
from lassie3.redetect import SavedRun
from lassie3.reference import accuracy, load, nearest, recall
from lassie3.settings import RESULTS_DIR, RunSettings

BASE = RunSettings()
SHIFTED = replace(BASE, results_dir=RESULTS_DIR / "shifted")
REFERENCE = load(BASE)

#: Tag of the low-threshold run on the real day, tag of its twin on the shifted day.
METHODS = {
    "classic": ("classic-low", "classic"),
    "phasenet": ("phasenet", "phasenet"),
    "combined": ("combined", "combined"),
}
VARIANTS = ("phasenet-ssst", "combined-ssst", "phasenet-1km", "combined-1km",
            "phasenet-1km-ssst", "combined-1km-ssst")
FALSE_ALARMS = (0, 1, 5, 20)

#: Both detectors must report an event within this many seconds to confirm it.
CONFIRMATION = 3.0


def saved(settings: RunSettings, tag: str) -> SavedRun | None:
    settings = replace(settings, tag=tag)
    if not (settings.run_dir("lassie") / f"{settings.run_name}.turd" / "inputs.json").exists():
        return None
    return SavedRun(settings)


def header(title: str) -> None:
    print(f"\n### {title}\n")
    print("| | detections | supported | false | ±0.5 / 1 / 5 s | median t / epi / z | mean t / epi / z "
          "| bias N / E | matched depths |")
    print("|---|---:|---:|---:|---|---|---|---|---|")


def row(name: str, events: list, false: list | None, depths: bool = True) -> None:
    fit = accuracy(events, REFERENCE)
    found = " / ".join(str(recall(events, REFERENCE, t)["recovered"]) for t in (0.5, 1.0, 5.0))

    def three(kind: str) -> str:
        if not fit["matched"]:
            return "–"
        return (f"{fit[f'origin_time_{kind}_s']:.3f} s / {fit[f'epicentre_{kind}_km']:.2f} km"
                f" / {fit[f'depth_{kind}_km']:.2f} km")

    matches = [nearest(events, event) for event in REFERENCE]
    nodes = Counter(round(match.depth / 1e3) for match in matches if match)
    print(f"| {name} | {len(events)} | {sum(e.is_well_constrained() for e in events)} "
          f"| {'–' if false is None else len(false)} | {found} | {three('median')} | {three('mean')} "
          f"| {fit.get('bias_north_km', 0):+.2f} / {fit.get('bias_east_km', 0):+.2f} km "
          f"| {', '.join(f'{z} km ×{n}' for z, n in sorted(nodes.items())) if depths else '–'} |")


def confirmed(events: list, others: list) -> list:
    """The events another method also reports; time and place stay their own."""
    times = np.array([other.time.timestamp() for other in others])
    return [e for e in events
            if times.size and np.abs(times - e.time.timestamp()).min() <= CONFIRMATION]


def main() -> None:
    runs = {name: (saved(BASE, real), saved(SHIFTED, shifted))
            for name, (real, shifted) in METHODS.items()}
    runs = {name: pair for name, pair in runs.items() if None not in pair}
    qseek, qseek_false = read_qseek(BASE), read_qseek(SHIFTED)

    def above(events, level):
        return [e for e in events if e.strength >= level]

    def supported(events):
        return [e for e in events if e.is_well_constrained()]

    header("Same rule: median + k MAD of the real day's image function")
    for name, (real, shifted) in runs.items():
        for k in (20, 30, 40, 60):
            row(f"{name}, {k} MAD", real.detect(real.level(k)), shifted.detect(real.level(k)))
    row("qseek, all", qseek, qseek_false, depths=False)
    row("qseek, supported", supported(qseek), supported(qseek_false), depths=False)

    for allowed in FALSE_ALARMS:
        header(f"Threshold leaving at most {allowed} detections on the shifted day")
        for name, (real, shifted) in runs.items():
            level = shifted.threshold_for(allowed)
            row(f"{name} ≥ {level:.2f}", real.detect(level), shifted.detect(level))
        strengths = sorted((e.strength for e in qseek_false), reverse=True)
        level = float(np.nextafter(strengths[allowed], np.inf))
        row(f"qseek ≥ {level:.2f}", above(qseek, level), above(qseek_false, level), depths=False)

    if {"classic", "phasenet"} <= set(runs):
        header(f"Reported by both classic and phasenet within {CONFIRMATION:g} s, phasenet location")
        for k in (30, 20, 15):
            real, false = (
                confirmed(runs["phasenet"][i].detect(runs["phasenet"][0].level(k)),
                          runs["classic"][i].detect(runs["classic"][0].level(k)))
                for i in (0, 1)
            )
            row(f"both, {k} MAD", real, false)

    header("Grid and station terms, 40 MAD")
    for name, (real, _) in runs.items():
        row(f"{name}, 2 km", real.detect(real.level(40)), None)
    for tag in VARIANTS:
        if (run := saved(BASE, tag)) is not None:
            row(tag, run.detect(run.level(40)), None)
    ssst = read_qseek(replace(BASE, tag="ssst"))
    row("qseek, supported", supported(qseek), None, depths=False)
    row("qseek-ssst, supported", supported(ssst), None, depths=False)

    print("\n### Reference events against the strongest false alarm\n")
    print("| | weakest event | strongest false | ratio above the median | events above all false alarms |")
    print("|---|---:|---:|---:|---:|")
    for name, (real, shifted) in runs.items():
        events = real.detect(real.level(20))
        strengths = [match.strength for e in REFERENCE if (match := nearest(events, e))]
        ratio = (min(strengths) - real.median) / (shifted.maximum - real.median)
        print(f"| {name} | {min(strengths):.2f} | {shifted.maximum:.2f} | {ratio:.2f} "
              f"| {sum(s > shifted.maximum for s in strengths)}/{len(REFERENCE)} |")
    strengths = [nearest(qseek, e).strength for e in REFERENCE]
    strongest = max(e.strength for e in qseek_false)
    print(f"| qseek | {min(strengths):.2f} | {strongest:.2f} | {min(strengths) / strongest:.2f} "
          f"| {sum(s > strongest for s in strengths)}/{len(REFERENCE)} |")


if __name__ == "__main__":
    main()
